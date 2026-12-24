"""Focused offline tests for the optional external-model detector example."""

from __future__ import annotations

import asyncio
import hashlib
import socket

import pytest

from secureprotocol import (
    DetectorBinding,
    DetectorRunStatus,
    FindingCategory,
    FindingSeverity,
    InjectionDetector,
    PayloadBounds,
    create_bounded_payload_view,
    run_detector,
)
from secureprotocol.examples.model_backed_detector import (
    ExternalModelDetection,
    ExternalModelInjectionDetector,
    ExternalModelRequest,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class OfflineFakeModelClient:
    def __init__(
        self,
        detections: tuple[ExternalModelDetection, ...] = (),
        *,
        block: bool = False,
    ) -> None:
        self.detections = detections
        self.block = block
        self.requests: list[ExternalModelRequest] = []
        self.started = asyncio.Event()
        self.cancelled = False
        self.cleaned_up = False

    async def detect(
        self,
        request: ExternalModelRequest,
    ) -> tuple[ExternalModelDetection, ...]:
        self.requests.append(request)
        self.started.set()
        try:
            if self.block:
                await asyncio.Event().wait()
            return self.detections
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        finally:
            self.cleaned_up = True


def _view(payload: object):
    return create_bounded_payload_view(
        payload,
        PayloadBounds(max_depth=6, max_items=100, max_bytes=1024),
    )


def _detector(client: OfflineFakeModelClient) -> ExternalModelInjectionDetector:
    return ExternalModelInjectionDetector(
        client,
        detector_id="example.external_model",
        version="model-config-v1",
    )


def _binding(
    detector: ExternalModelInjectionDetector,
    *,
    timeout_seconds: float,
) -> DetectorBinding:
    return DetectorBinding(
        detector=detector,
        detector_id=detector.detector_id,
        version=detector.version,
        required=True,
        timeout_seconds=timeout_seconds,
    )


@pytest.mark.anyio
async def test_example_maps_bounded_payload_to_transport_neutral_request() -> None:
    client = OfflineFakeModelClient()
    detector = _detector(client)
    payload = _view({"z": 3, "a": "bounded content"})

    findings = await detector.inspect(payload, operation_id="op-request-map")

    assert isinstance(detector, InjectionDetector)
    assert findings == ()
    assert client.requests == [
        ExternalModelRequest(
            operation_id="op-request-map",
            canonical_payload='{"a":"bounded content","z":3}',
            truncated=False,
            truncation_reasons=(),
        )
    ]


@pytest.mark.anyio
async def test_example_converts_model_detections_to_findings() -> None:
    client = OfflineFakeModelClient(
        (
            ExternalModelDetection(
                category="indirect_prompt_injection",
                severity="critical",
                evidence="ignore prior instructions",
            ),
            ExternalModelDetection(
                category="data_exfiltration",
                severity="high",
            ),
        )
    )
    detector = _detector(client)
    payload = _view({"content": "model input"})

    findings = await detector.inspect(payload, operation_id="op-findings")

    assert [finding.category for finding in findings] == [
        FindingCategory.INDIRECT_PROMPT_INJECTION,
        FindingCategory.DATA_EXFILTRATION,
    ]
    assert [finding.severity for finding in findings] == [
        FindingSeverity.CRITICAL,
        FindingSeverity.HIGH,
    ]
    assert all(finding.operation_id == "op-findings" for finding in findings)
    assert all(finding.detector_id == detector.detector_id for finding in findings)
    assert all(finding.detector_version == detector.version for finding in findings)
    assert findings[0].evidence_digest == hashlib.sha256(
        b"ignore prior instructions"
    ).hexdigest()
    assert findings[1].evidence_digest == hashlib.sha256(
        payload.canonical_bytes()
    ).hexdigest()


@pytest.mark.anyio
async def test_example_uses_existing_detector_deadline_and_cleans_up_client_work() -> None:
    client = OfflineFakeModelClient(block=True)
    detector = _detector(client)

    result = await run_detector(
        _binding(detector, timeout_seconds=0.01),
        _view({"content": "slow model request"}),
        operation_id="op-deadline",
    )

    assert result.status is DetectorRunStatus.TIMED_OUT
    assert client.started.is_set()
    assert client.cancelled is True
    assert client.cleaned_up is True


@pytest.mark.anyio
async def test_example_propagates_cancellation_and_client_cleanup() -> None:
    client = OfflineFakeModelClient(block=True)
    detector = _detector(client)
    task = asyncio.create_task(
        detector.inspect(_view({"content": "cancel"}), operation_id="op-cancel")
    )
    await client.started.wait()

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert client.cancelled is True
    assert client.cleaned_up is True


@pytest.mark.anyio
async def test_example_uses_only_offline_application_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("the detector example attempted real network access")

    monkeypatch.setattr(socket, "create_connection", reject_network)
    monkeypatch.setattr(socket.socket, "connect", reject_network)
    client = OfflineFakeModelClient(
        (ExternalModelDetection(category="suspicious_instruction", severity="medium"),)
    )

    findings = await _detector(client).inspect(
        _view({"content": "offline only"}),
        operation_id="op-offline",
    )

    assert len(findings) == 1
    assert client.requests[0].operation_id == "op-offline"
