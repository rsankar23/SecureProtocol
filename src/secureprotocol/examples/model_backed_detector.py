"""Example adapter for an application-supplied external-model client.

This module deliberately defines only a small protocol. The embedding application
owns model selection, authentication, transport, retries, and network policy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
from typing import Protocol

from secureprotocol.errors import ModelValidationError
from secureprotocol.models import Finding, FindingCategory, FindingSeverity
from secureprotocol.payload import BoundedPayloadView


@dataclass(frozen=True, slots=True)
class ExternalModelRequest:
    """Transport-neutral request passed to the application-owned client."""

    operation_id: str
    canonical_payload: str
    truncated: bool
    truncation_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ExternalModelDetection:
    """Transport-neutral detection returned by the application-owned client."""

    category: str
    severity: str
    evidence: str | None = None


class ExternalModelClient(Protocol):
    """Minimal client contract implemented by the embedding application."""

    async def detect(
        self,
        request: ExternalModelRequest,
    ) -> Sequence[ExternalModelDetection]:
        """Return normalized model detections for one bounded request."""


class ExternalModelInjectionDetector:
    """Structurally adapt an application-owned client to ``InjectionDetector``.

    Configure deadlines with ``DetectorBinding`` and execute this detector through
    ``run_detector``. Cancellation is not intercepted, so it propagates to the
    application client and can stop its in-flight work.
    """

    def __init__(
        self,
        client: ExternalModelClient,
        *,
        detector_id: str,
        version: str,
    ) -> None:
        if not callable(getattr(client, "detect", None)):
            raise ModelValidationError("client must provide an async detect method")
        self._client = client
        self.detector_id = _non_empty(detector_id, "detector_id")
        self.version = _non_empty(version, "version")

    async def inspect(
        self,
        payload: BoundedPayloadView,
        *,
        operation_id: str,
    ) -> tuple[Finding, ...]:
        if not isinstance(payload, BoundedPayloadView):
            raise ModelValidationError("payload must be a BoundedPayloadView")
        operation_id = _non_empty(operation_id, "operation_id")
        canonical_payload = payload.canonical_bytes().decode("utf-8")
        request = ExternalModelRequest(
            operation_id=operation_id,
            canonical_payload=canonical_payload,
            truncated=payload.truncated,
            truncation_reasons=tuple(reason.value for reason in payload.truncation_reasons),
        )

        detections = await self._client.detect(request)
        if isinstance(detections, (str, bytes)) or not isinstance(detections, Sequence):
            raise ModelValidationError("external model detections must be a sequence")

        payload_digest = hashlib.sha256(payload.canonical_bytes()).hexdigest()
        findings: list[Finding] = []
        for index, detection in enumerate(detections):
            if not isinstance(detection, ExternalModelDetection):
                raise ModelValidationError(
                    "external model detections must contain ExternalModelDetection values"
                )
            try:
                category = FindingCategory(detection.category)
            except (TypeError, ValueError) as exc:
                raise ModelValidationError(
                    "external model returned an unsupported finding category"
                ) from exc
            try:
                severity = FindingSeverity(detection.severity)
            except (TypeError, ValueError) as exc:
                raise ModelValidationError(
                    "external model returned an unsupported finding severity"
                ) from exc
            evidence_digest = (
                hashlib.sha256(detection.evidence.encode("utf-8")).hexdigest()
                if detection.evidence is not None
                else payload_digest
            )
            findings.append(
                Finding(
                    finding_id=_finding_id(
                        operation_id=operation_id,
                        detector_id=self.detector_id,
                        detector_version=self.version,
                        category=category,
                        severity=severity,
                        evidence_digest=evidence_digest,
                        ordinal=index,
                    ),
                    operation_id=operation_id,
                    detector_id=self.detector_id,
                    detector_version=self.version,
                    category=category,
                    severity=severity,
                    evidence_digest=evidence_digest,
                )
            )
        return tuple(findings)


def _finding_id(
    *,
    operation_id: str,
    detector_id: str,
    detector_version: str,
    category: FindingCategory,
    severity: FindingSeverity,
    evidence_digest: str,
    ordinal: int,
) -> str:
    identity = "\x00".join(
        (
            operation_id,
            detector_id,
            detector_version,
            category.value,
            severity.value,
            evidence_digest,
            str(ordinal),
        )
    )
    return "finding-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _non_empty(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ModelValidationError(
            f"{field_name} must be a non-empty string without NUL bytes"
        )
    return value


__all__ = [
    "ExternalModelClient",
    "ExternalModelDetection",
    "ExternalModelInjectionDetector",
    "ExternalModelRequest",
]
