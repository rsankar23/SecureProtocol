"""Task 11.2 tests for bounded detector scheduling."""

from __future__ import annotations

import asyncio

import pytest

from secureprotocol import (
    BackpressureError,
    DetectorBinding,
    InspectionPipeline,
    ModelValidationError,
    OversizedPayloadPolicy,
    PayloadBounds,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class _TrackingDetector:
    def __init__(
        self,
        detector_id: str,
        *,
        release: Event | asyncio.Event | None = None,
        started: Event | asyncio.Event | None = None,
        started_order: list[str] | None = None,
        counts: dict[str, int] | None = None,
    ) -> None:
        self.detector_id = detector_id
        self.version = "test-v1"
        self._release = release
        self._started = started
        self._started_order = started_order
        self._counts = counts

    async def inspect(self, payload: object, *, operation_id: str) -> tuple[object, ...]:
        del payload
        if self._counts is not None:
            self._counts["active"] += 1
            self._counts["maximum"] = max(self._counts["maximum"], self._counts["active"])
        if self._started_order is not None:
            self._started_order.append(operation_id)
        if self._started is not None:
            self._started.set()
        if self._release is not None:
            if isinstance(self._release, asyncio.Event):
                await self._release.wait()
            else:
                await asyncio.to_thread(self._release.wait)
        if self._counts is not None:
            self._counts["active"] -= 1
        return ()


def _binding(detector: _TrackingDetector) -> DetectorBinding:
    return DetectorBinding(
        detector=detector,
        detector_id=detector.detector_id,
        version=detector.version,
        required=True,
        timeout_seconds=5,
    )


async def _inspect(pipeline: InspectionPipeline, operation_id: str) -> None:
    await pipeline.inspect(
        {"content": "safe"},
        operation_id=operation_id,
        bounds=PayloadBounds(max_depth=3, max_items=5, max_bytes=128),
        oversized_policy=OversizedPayloadPolicy.DENY,
    )


def test_configured_detector_requires_an_explicit_concurrency_limit() -> None:
    """**Validates: Requirements 17.4**"""
    detector = _TrackingDetector("required-limit")

    with pytest.raises(ModelValidationError, match="detector_concurrency_limit"):
        InspectionPipeline((_binding(detector),))


@pytest.mark.anyio
async def test_independent_detectors_overlap_without_exceeding_configured_cap() -> None:
    """**Validates: Requirements 17.4**"""
    release = asyncio.Event()
    started = asyncio.Event()
    counts = {"active": 0, "maximum": 0}
    pipeline = InspectionPipeline(
        tuple(
            _binding(
                _TrackingDetector(
                    f"detector-{index}",
                    release=release,
                    started=started,
                    counts=counts,
                )
            )
            for index in range(4)
        ),
        detector_concurrency_limit=2,
        detector_queue_limit=2,
    )

    inspection = asyncio.create_task(_inspect(pipeline, "overlap"))
    await asyncio.wait_for(started.wait(), timeout=1)
    for _ in range(100):
        if counts["active"] == 2:
            break
        await asyncio.sleep(0.01)

    assert counts["active"] == 2
    assert counts["maximum"] == 2
    assert pipeline.active_detector_count == 2
    assert pipeline.waiting_detector_count == 0
    release.set()
    await asyncio.wait_for(inspection, timeout=1)
    assert counts == {"active": 0, "maximum": 2}


@pytest.mark.anyio
async def test_detector_admission_applies_backpressure_and_cleans_cancelled_waiters() -> None:
    """**Validates: Requirements 17.5**"""
    release = asyncio.Event()
    first_started = asyncio.Event()
    detector = _TrackingDetector("bounded", release=release, started=first_started)
    pipeline = InspectionPipeline(
        (_binding(detector),), detector_concurrency_limit=1, detector_queue_limit=1
    )

    active = asyncio.create_task(_inspect(pipeline, "active"))
    await asyncio.wait_for(first_started.wait(), timeout=1)
    queued_task = asyncio.create_task(_inspect(pipeline, "queued"))
    for _ in range(100):
        if pipeline.waiting_detector_count == 1:
            break
        await asyncio.sleep(0.01)
    assert pipeline.waiting_detector_count == 1

    with pytest.raises(BackpressureError, match="detector_queue_full"):
        await _inspect(pipeline, "rejected")

    queued_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued_task
    assert pipeline.waiting_detector_count == 0
    release.set()
    await asyncio.wait_for(active, timeout=1)
    assert pipeline.active_detector_count == 0


@pytest.mark.anyio
async def test_detector_waiters_start_in_arrival_order_without_internal_task_growth() -> None:
    """**Validates: Requirements 17.5**"""
    release = asyncio.Event()
    started = asyncio.Event()
    order: list[str] = []
    detector = _TrackingDetector("fair", release=release, started=started, started_order=order)
    pipeline = InspectionPipeline(
        (_binding(detector),), detector_concurrency_limit=1, detector_queue_limit=2
    )

    active = asyncio.create_task(_inspect(pipeline, "first"))
    await asyncio.wait_for(started.wait(), timeout=1)
    second_task = asyncio.create_task(_inspect(pipeline, "second"))
    third_task = asyncio.create_task(_inspect(pipeline, "third"))
    await asyncio.sleep(0)
    assert pipeline.waiting_detector_count <= 2

    release.set()
    await asyncio.wait_for(asyncio.gather(active, second_task, third_task), timeout=1)
    assert order == ["first", "second", "third"]
    assert pipeline.active_detector_count == 0
    assert pipeline.waiting_detector_count == 0


@pytest.mark.anyio
async def test_detector_waiting_preserves_event_loop_heartbeats() -> None:
    """Detector admission yields while capacity is unavailable.

    **Validates: Requirements 17.5, 17.6**
    """
    release = asyncio.Event()
    started = asyncio.Event()
    pipeline = InspectionPipeline(
        (_binding(_TrackingDetector("heartbeat", release=release, started=started)),),
        detector_concurrency_limit=1,
        detector_queue_limit=1,
    )

    active = asyncio.create_task(_inspect(pipeline, "active"))
    await asyncio.wait_for(started.wait(), timeout=1)
    waiting = asyncio.create_task(_inspect(pipeline, "waiting"))
    for _ in range(100):
        if pipeline.waiting_detector_count == 1:
            break
        await asyncio.sleep(0.01)
    assert pipeline.waiting_detector_count == 1

    heartbeat = False

    async def advance_heartbeat() -> None:
        nonlocal heartbeat
        await asyncio.sleep(0)
        heartbeat = True

    await asyncio.wait_for(advance_heartbeat(), timeout=0.1)
    assert heartbeat
    release.set()
    await asyncio.wait_for(asyncio.gather(active, waiting), timeout=1)


@pytest.mark.anyio
async def test_large_detector_configuration_uses_only_bounded_worker_tasks() -> None:
    """A detector list cannot create one pending task per configured detector.

    **Validates: Requirements 17.4, 17.5**
    """
    release = asyncio.Event()
    started = asyncio.Event()
    counts = {"active": 0, "maximum": 0}
    pipeline = InspectionPipeline(
        tuple(
            _binding(
                _TrackingDetector(
                    f"detector-{index}",
                    release=release,
                    started=started,
                    counts=counts,
                )
            )
            for index in range(128)
        ),
        detector_concurrency_limit=2,
        detector_queue_limit=2,
    )
    task_count_before = len(asyncio.all_tasks())

    inspection = asyncio.create_task(_inspect(pipeline, "many-detectors"))
    await asyncio.wait_for(started.wait(), timeout=1)
    await asyncio.sleep(0)

    pending_tasks = len([task for task in asyncio.all_tasks() if not task.done()])
    assert counts["active"] == 2
    assert pending_tasks <= task_count_before + 4

    release.set()
    await asyncio.wait_for(inspection, timeout=2)
    assert counts == {"active": 0, "maximum": 2}
