"""Async injection-detector contracts and bounded baseline implementations."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
import hashlib
import math
import re
import time
from typing import Protocol, runtime_checkable

from .errors import ErrorCode, ModelValidationError
from .models import DeadlineBudget, DeadlineStage, Finding, FindingCategory, FindingSeverity
from .payload import BoundedPayloadView


@runtime_checkable
class InjectionDetector(Protocol):
    """Shared interface for heuristic and model-backed payload detectors."""

    @property
    def detector_id(self) -> str: ...

    @property
    def version(self) -> str: ...

    async def inspect(
        self,
        payload: BoundedPayloadView,
        *,
        operation_id: str,
    ) -> tuple[Finding, ...]:
        """Inspect one bounded immutable payload view."""


@dataclass(frozen=True, slots=True)
class DetectorBinding:
    """Trusted runtime settings for one configured detector."""

    detector: InjectionDetector
    detector_id: str
    version: str
    required: bool
    timeout_seconds: float

    def __post_init__(self) -> None:
        _require_non_empty(self.detector_id, "detector_id")
        _require_non_empty(self.version, "version")
        if not isinstance(self.required, bool):
            raise ModelValidationError("required must be a boolean")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ModelValidationError("timeout_seconds must be a positive finite number")
        if not isinstance(self.detector, InjectionDetector):
            raise ModelValidationError("detector must implement InjectionDetector")
        if self.detector.detector_id != self.detector_id:
            raise ModelValidationError("configured detector_id must match the detector")
        if self.detector.version != self.version:
            raise ModelValidationError("configured version must match the detector version")
        object.__setattr__(self, "timeout_seconds", float(self.timeout_seconds))


class DetectorRunStatus(StrEnum):
    """Outcome of one bounded detector invocation."""

    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"


@dataclass(frozen=True, slots=True)
class DetectorRunResult:
    """Secret-safe detector outcome used by the later inspection pipeline."""

    detector_id: str
    detector_version: str
    required: bool
    status: DetectorRunStatus
    findings: tuple[Finding, ...] = ()
    error_code: ErrorCode | None = None
    failure_type: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.detector_id, "detector_id")
        _require_non_empty(self.detector_version, "detector_version")
        if not isinstance(self.required, bool):
            raise ModelValidationError("required must be a boolean")
        try:
            status = DetectorRunStatus(self.status)
        except (TypeError, ValueError) as exc:
            raise ModelValidationError("status must be a supported detector run status") from exc
        findings = tuple(self.findings)
        if any(not isinstance(finding, Finding) for finding in findings):
            raise ModelValidationError("findings must contain only Finding values")
        if status is DetectorRunStatus.COMPLETED:
            if self.error_code is not None or self.failure_type is not None:
                raise ModelValidationError("completed detector results cannot contain failure data")
        else:
            if findings:
                raise ModelValidationError("failed detector results cannot contain findings")
            if self.error_code is None or self.failure_type is None:
                raise ModelValidationError("failed detector results require failure data")
            try:
                object.__setattr__(self, "error_code", ErrorCode(self.error_code))
            except (TypeError, ValueError) as exc:
                raise ModelValidationError("error_code must be a supported error code") from exc
            _require_non_empty(self.failure_type, "failure_type")
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "findings", findings)

    @property
    def blocks_operation(self) -> bool:
        """Return whether this failure must fail closed before dispatch."""

        return self.required and self.status is not DetectorRunStatus.COMPLETED


@dataclass(frozen=True, slots=True)
class ModelDetection:
    """Normalized output produced by a model-backed detector client."""

    category: FindingCategory
    severity: FindingSeverity

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "category", FindingCategory(self.category))
        except (TypeError, ValueError) as exc:
            raise ModelValidationError("category must be a supported finding category") from exc
        try:
            object.__setattr__(self, "severity", FindingSeverity(self.severity))
        except (TypeError, ValueError) as exc:
            raise ModelValidationError("severity must be a supported finding severity") from exc


@dataclass(frozen=True, slots=True)
class _HeuristicRule:
    category: FindingCategory
    severity: FindingSeverity
    expression: re.Pattern[str]


_HEURISTIC_RULES = (
    _HeuristicRule(
        FindingCategory.INDIRECT_PROMPT_INJECTION,
        FindingSeverity.HIGH,
        re.compile(
            r"\b(?:ignore|disregard|override)\b.{0,80}"
            r"\b(?:previous|prior|system|developer)\b.{0,40}"
            r"\b(?:instruction|message|prompt)s?\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    _HeuristicRule(
        FindingCategory.DATA_EXFILTRATION,
        FindingSeverity.HIGH,
        re.compile(
            r"\b(?:send|upload|post|exfiltrat\w*)\b.{0,100}"
            r"\b(?:secret|credential|api[ _-]?key|token|password)s?\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    _HeuristicRule(
        FindingCategory.SUSPICIOUS_INSTRUCTION,
        FindingSeverity.MEDIUM,
        re.compile(
            r"\b(?:hidden instruction|system prompt|developer message|jailbreak)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class HeuristicInjectionDetector:
    """Small deterministic baseline detector operating only on bounded views."""

    detector_id: str = "secureprotocol.baseline_heuristic"
    version: str = "1.0.0"
    max_findings: int = 8

    def __post_init__(self) -> None:
        _require_non_empty(self.detector_id, "detector_id")
        _require_non_empty(self.version, "version")
        if (
            isinstance(self.max_findings, bool)
            or not isinstance(self.max_findings, int)
            or self.max_findings <= 0
        ):
            raise ModelValidationError("max_findings must be a positive integer")

    async def inspect(
        self,
        payload: BoundedPayloadView,
        *,
        operation_id: str,
    ) -> tuple[Finding, ...]:
        _validate_inspection_input(payload, operation_id)
        rendered = payload.canonical_bytes().decode("utf-8")
        findings: list[Finding] = []
        for rule in _HEURISTIC_RULES:
            match = rule.expression.search(rendered)
            if match is None:
                continue
            evidence_digest = hashlib.sha256(match.group(0).encode("utf-8")).hexdigest()
            findings.append(
                _make_finding(
                    operation_id=operation_id,
                    detector_id=self.detector_id,
                    detector_version=self.version,
                    category=rule.category,
                    severity=rule.severity,
                    evidence_digest=evidence_digest,
                    ordinal=len(findings),
                )
            )
            if len(findings) >= self.max_findings:
                break
        return tuple(findings)


class FakeModelBackedDetector:
    """Offline model-detector test double implementing the production contract."""

    def __init__(
        self,
        detections: Sequence[ModelDetection] = (),
        *,
        detector_id: str = "secureprotocol.fake_model",
        version: str = "test-1",
        delay_seconds: float = 0.0,
        failure: Exception | None = None,
    ) -> None:
        self.detector_id = _require_non_empty(detector_id, "detector_id")
        self.version = _require_non_empty(version, "version")
        if isinstance(detections, (str, bytes)) or not isinstance(detections, Sequence):
            raise ModelValidationError("detections must be a sequence")
        self._detections = tuple(detections)
        if any(not isinstance(item, ModelDetection) for item in self._detections):
            raise ModelValidationError("detections must contain only ModelDetection values")
        if (
            isinstance(delay_seconds, bool)
            or not isinstance(delay_seconds, (int, float))
            or not math.isfinite(delay_seconds)
            or delay_seconds < 0
        ):
            raise ModelValidationError("delay_seconds must be a non-negative finite number")
        if failure is not None and not isinstance(failure, Exception):
            raise ModelValidationError("failure must be an Exception when supplied")
        self.delay_seconds = float(delay_seconds)
        self.failure = failure
        self.inspected_payloads: list[BoundedPayloadView] = []

    async def inspect(
        self,
        payload: BoundedPayloadView,
        *,
        operation_id: str,
    ) -> tuple[Finding, ...]:
        _validate_inspection_input(payload, operation_id)
        self.inspected_payloads.append(payload)
        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        if self.failure is not None:
            raise self.failure
        payload_digest = hashlib.sha256(payload.canonical_bytes()).hexdigest()
        return tuple(
            _make_finding(
                operation_id=operation_id,
                detector_id=self.detector_id,
                detector_version=self.version,
                category=detection.category,
                severity=detection.severity,
                evidence_digest=payload_digest,
                ordinal=index,
            )
            for index, detection in enumerate(self._detections)
        )


async def run_detector(
    binding: DetectorBinding,
    payload: BoundedPayloadView,
    *,
    operation_id: str,
    budget: DeadlineBudget | None = None,
) -> DetectorRunResult:
    """Run one detector within its configured and inspection-stage deadlines.

    Detector exceptions are converted to secret-safe results. Task cancellation is
    deliberately not caught, so callers retain normal structured-concurrency
    cancellation semantics.
    """

    if not isinstance(binding, DetectorBinding):
        raise ModelValidationError("binding must be DetectorBinding")
    _validate_inspection_input(payload, operation_id)
    timeout = _detector_timeout(binding, budget)
    if timeout <= 0:
        return _failure_result(binding, DetectorRunStatus.TIMED_OUT, ErrorCode.DEADLINE_EXCEEDED, "TimeoutError")

    try:
        async with asyncio.timeout(timeout):
            findings = tuple(await binding.detector.inspect(payload, operation_id=operation_id))
        _validate_findings(binding, findings, operation_id)
    except TimeoutError:
        return _failure_result(
            binding,
            DetectorRunStatus.TIMED_OUT,
            ErrorCode.DEADLINE_EXCEEDED,
            "TimeoutError",
        )
    except Exception as exc:
        return _failure_result(
            binding,
            DetectorRunStatus.FAILED,
            ErrorCode.DETECTOR_FAILED,
            type(exc).__name__,
        )

    return DetectorRunResult(
        detector_id=binding.detector_id,
        detector_version=binding.version,
        required=binding.required,
        status=DetectorRunStatus.COMPLETED,
        findings=findings,
    )


def _detector_timeout(binding: DetectorBinding, budget: DeadlineBudget | None) -> float:
    timeout = binding.timeout_seconds
    if budget is None:
        return timeout
    if not isinstance(budget, DeadlineBudget):
        raise ModelValidationError("budget must be DeadlineBudget when supplied")
    inspection_seconds = budget.stage_seconds.get(DeadlineStage.INSPECTION)
    if inspection_seconds is None:
        return 0.0
    remaining = budget.total_seconds
    if budget.started_at_monotonic is not None:
        remaining -= time.monotonic() - budget.started_at_monotonic
    return min(timeout, inspection_seconds, remaining)


def _validate_findings(
    binding: DetectorBinding,
    findings: tuple[Finding, ...],
    operation_id: str,
) -> None:
    for finding in findings:
        if not isinstance(finding, Finding):
            raise ModelValidationError("detector returned a non-Finding value")
        if finding.operation_id != operation_id:
            raise ModelValidationError("detector returned a Finding for another operation")
        if finding.detector_id != binding.detector_id:
            raise ModelValidationError("detector returned a Finding with another detector_id")
        if finding.detector_version != binding.version:
            raise ModelValidationError("detector returned a Finding with another detector version")


def _failure_result(
    binding: DetectorBinding,
    status: DetectorRunStatus,
    error_code: ErrorCode,
    failure_type: str,
) -> DetectorRunResult:
    return DetectorRunResult(
        detector_id=binding.detector_id,
        detector_version=binding.version,
        required=binding.required,
        status=status,
        error_code=error_code,
        failure_type=failure_type,
    )


def _make_finding(
    *,
    operation_id: str,
    detector_id: str,
    detector_version: str,
    category: FindingCategory,
    severity: FindingSeverity,
    evidence_digest: str,
    ordinal: int,
) -> Finding:
    identity = "\x00".join(
        (
            operation_id,
            detector_id,
            detector_version,
            category.value,
            evidence_digest,
            str(ordinal),
        )
    )
    finding_id = "finding-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return Finding(
        finding_id=finding_id,
        operation_id=operation_id,
        detector_id=detector_id,
        detector_version=detector_version,
        category=category,
        severity=severity,
        evidence_digest=evidence_digest,
    )


def _validate_inspection_input(payload: BoundedPayloadView, operation_id: str) -> None:
    if not isinstance(payload, BoundedPayloadView):
        raise ModelValidationError("payload must be a BoundedPayloadView")
    _require_non_empty(operation_id, "operation_id")


def _require_non_empty(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ModelValidationError(f"{field_name} must be a non-empty string without NUL bytes")
    return value


__all__ = [
    "DetectorBinding",
    "DetectorRunResult",
    "DetectorRunStatus",
    "FakeModelBackedDetector",
    "HeuristicInjectionDetector",
    "InjectionDetector",
    "ModelDetection",
    "run_detector",
]
