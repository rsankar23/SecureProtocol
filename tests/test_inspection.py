"""Focused unit tests for bounded inspection orchestration."""

from __future__ import annotations

import pytest

from secureprotocol import (
    DetectorBinding,
    FakeModelBackedDetector,
    InspectionPipeline,
    OversizedPayloadPolicy,
    PayloadBounds,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _binding(
    detector: FakeModelBackedDetector, *, required: bool = True
) -> DetectorBinding:
    return DetectorBinding(
        detector=detector,
        detector_id=detector.detector_id,
        version=detector.version,
        required=required,
        timeout_seconds=1,
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("policy", "blocked", "approval_required", "detector_calls"),
    [
        (OversizedPayloadPolicy.DENY, True, False, 0),
        (OversizedPayloadPolicy.REQUIRE_APPROVAL, False, True, 0),
        (OversizedPayloadPolicy.TRUNCATE, False, False, 1),
    ],
)
async def test_oversized_payload_policy_is_explicit(
    policy: OversizedPayloadPolicy,
    blocked: bool,
    approval_required: bool,
    detector_calls: int,
) -> None:
    detector = FakeModelBackedDetector()
    pipeline = InspectionPipeline(
        (_binding(detector),), detector_concurrency_limit=1
    )

    report = await pipeline.inspect(
        {"content": "x" * 200},
        operation_id="op-oversized",
        bounds=PayloadBounds(max_depth=4, max_items=20, max_bytes=48),
        oversized_policy=policy,
    )

    assert report.truncated is True
    assert report.blocked is blocked
    assert report.approval_required is approval_required
    assert len(detector.inspected_payloads) == detector_calls


@pytest.mark.anyio
async def test_only_required_detector_failure_blocks_inspection() -> None:
    required = FakeModelBackedDetector(
        detector_id="required",
        failure=RuntimeError("required failed"),
    )
    optional = FakeModelBackedDetector(
        detector_id="optional",
        failure=RuntimeError("optional failed"),
    )

    optional_report = await InspectionPipeline(
        (_binding(optional, required=False),), detector_concurrency_limit=1
    ).inspect(
        {"content": "safe"},
        operation_id="op-optional",
        bounds=PayloadBounds(max_depth=4, max_items=20, max_bytes=256),
        oversized_policy=OversizedPayloadPolicy.DENY,
    )
    required_report = await InspectionPipeline(
        (_binding(required),), detector_concurrency_limit=1
    ).inspect(
        {"content": "safe"},
        operation_id="op-required",
        bounds=PayloadBounds(max_depth=4, max_items=20, max_bytes=256),
        oversized_policy=OversizedPayloadPolicy.DENY,
    )

    assert optional_report.blocked is False
    assert optional_report.required_detector_failed is False
    assert required_report.blocked is True
    assert required_report.required_detector_failed is True
