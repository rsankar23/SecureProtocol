"""Bounded request and response inspection orchestration."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .detector import DetectorBinding, DetectorRunResult, run_detector
from .errors import BackpressureError, ModelValidationError
from .models import DeadlineBudget, Finding
from .payload import (
    BoundedPayloadView,
    PayloadBounds,
    TruncationReason,
    create_bounded_payload_view,
)


class OversizedPayloadPolicy(StrEnum):
    """Explicit action for payloads that exceed inspection bounds."""

    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"
    TRUNCATE = "truncate"


class _DetectorConcurrencyLimiter:
    """Fair, bounded admission for detector work owned by one pipeline."""

    def __init__(self, *, limit: int, queue_limit: int) -> None:
        self._limit = limit
        self._queue_limit = queue_limit
        self._active = 0
        self._waiters: deque[asyncio.Future[None]] = deque()
        self._lock = asyncio.Lock()

    @property
    def active_count(self) -> int:
        return self._active

    @property
    def waiting_count(self) -> int:
        return len(self._waiters)

    async def acquire(self) -> None:
        """Acquire one slot in FIFO order or reject a full bounded queue."""

        async with self._lock:
            if self._active < self._limit and not self._waiters:
                self._active += 1
                return
            if len(self._waiters) >= self._queue_limit:
                raise BackpressureError("detector_queue_full")
            waiter = asyncio.get_running_loop().create_future()
            self._waiters.append(waiter)

        try:
            await waiter
        except asyncio.CancelledError:
            async with self._lock:
                if waiter.done() and not waiter.cancelled():
                    # A release granted this slot immediately before cancellation.
                    self._release_locked()
                else:
                    waiter.cancel()
                    with_context = self._discard_cancelled_waiters_locked()
                    del with_context
            raise

    async def release(self) -> None:
        async with self._lock:
            self._release_locked()

    def _release_locked(self) -> None:
        while self._waiters:
            waiter = self._waiters.popleft()
            if waiter.cancelled():
                continue
            if not waiter.done():
                waiter.set_result(None)
                return
        if self._active <= 0:
            raise RuntimeError("detector concurrency slot was released without acquisition")
        self._active -= 1

    def _discard_cancelled_waiters_locked(self) -> None:
        if self._waiters:
            self._waiters = deque(waiter for waiter in self._waiters if not waiter.cancelled())


@dataclass(frozen=True, slots=True)
class InspectionReport:
    """Secret-safe result of inspecting one bounded payload copy."""

    view: BoundedPayloadView
    detector_results: tuple[DetectorRunResult, ...]
    findings: tuple[Finding, ...]
    oversized_policy: OversizedPayloadPolicy
    blocked: bool = False
    approval_required: bool = False
    required_detector_failed: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.view, BoundedPayloadView):
            raise ModelValidationError("view must be a BoundedPayloadView")
        if any(not isinstance(result, DetectorRunResult) for result in self.detector_results):
            raise ModelValidationError(
                "detector_results must contain DetectorRunResult values"
            )
        if any(not isinstance(finding, Finding) for finding in self.findings):
            raise ModelValidationError("findings must contain Finding values")
        try:
            object.__setattr__(
                self,
                "oversized_policy",
                OversizedPayloadPolicy(self.oversized_policy),
            )
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                "oversized_policy must be a supported policy"
            ) from exc
        for field_name in (
            "blocked",
            "approval_required",
            "required_detector_failed",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise ModelValidationError(f"{field_name} must be a boolean")
        if self.blocked and self.approval_required:
            raise ModelValidationError(
                "an inspection cannot be both denied and approval-required"
            )

    @property
    def truncated(self) -> bool:
        return self.view.truncated

    @property
    def truncation_reasons(self) -> tuple[TruncationReason, ...]:
        return self.view.truncation_reasons


class InspectionPipeline:
    """Run configured detectors with mandatory bounded concurrent admission."""

    def __init__(
        self,
        detector_bindings: Sequence[DetectorBinding] = (),
        *,
        detector_concurrency_limit: int | None = None,
        detector_queue_limit: int | None = None,
    ) -> None:
        if isinstance(detector_bindings, (str, bytes)) or not isinstance(
            detector_bindings, Sequence
        ):
            raise ModelValidationError("detector_bindings must be a sequence")
        bindings = tuple(detector_bindings)
        if any(not isinstance(binding, DetectorBinding) for binding in bindings):
            raise ModelValidationError(
                "detector_bindings must contain DetectorBinding values"
            )
        identities = [(binding.detector_id, binding.version) for binding in bindings]
        if len(set(identities)) != len(identities):
            raise ModelValidationError("detector bindings must have unique identities")
        if bindings and detector_concurrency_limit is None:
            raise ModelValidationError(
                "detector_concurrency_limit is required when detectors are configured"
            )
        if not bindings:
            if detector_concurrency_limit is not None or detector_queue_limit is not None:
                raise ModelValidationError("detector limits require configured detectors")
            self._limiter: _DetectorConcurrencyLimiter | None = None
        else:
            if (
                isinstance(detector_concurrency_limit, bool)
                or not isinstance(detector_concurrency_limit, int)
                or detector_concurrency_limit <= 0
            ):
                raise ModelValidationError("detector_concurrency_limit must be a positive integer")
            if detector_queue_limit is None:
                detector_queue_limit = detector_concurrency_limit
            if (
                isinstance(detector_queue_limit, bool)
                or not isinstance(detector_queue_limit, int)
                or detector_queue_limit < 0
            ):
                raise ModelValidationError("detector_queue_limit must be a non-negative integer")
            self._limiter = _DetectorConcurrencyLimiter(
                limit=detector_concurrency_limit,
                queue_limit=detector_queue_limit,
            )
        self._bindings = bindings
        self._detector_concurrency_limit = detector_concurrency_limit
        self._detector_queue_limit = detector_queue_limit

    @property
    def detector_bindings(self) -> tuple[DetectorBinding, ...]:
        return self._bindings

    @property
    def detector_concurrency_limit(self) -> int | None:
        """Return the configured global detector execution cap."""

        return self._detector_concurrency_limit

    @property
    def active_detector_count(self) -> int:
        """Return detector work currently holding a pipeline execution slot."""

        return 0 if self._limiter is None else self._limiter.active_count

    @property
    def waiting_detector_count(self) -> int:
        """Return bounded detector work awaiting a pipeline execution slot."""

        return 0 if self._limiter is None else self._limiter.waiting_count

    async def inspect(
        self,
        payload: Any,
        *,
        operation_id: str,
        bounds: PayloadBounds,
        oversized_policy: OversizedPayloadPolicy,
        deadline_budget: DeadlineBudget | None = None,
    ) -> InspectionReport:
        """Inspect a bounded copy and apply explicit oversized behavior."""

        try:
            policy = OversizedPayloadPolicy(oversized_policy)
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                "oversized_policy must be a supported policy"
            ) from exc
        view = create_bounded_payload_view(payload, bounds)
        if view.truncated and policy is OversizedPayloadPolicy.DENY:
            return InspectionReport(
                view=view,
                detector_results=(),
                findings=(),
                oversized_policy=policy,
                blocked=True,
            )
        if view.truncated and policy is OversizedPayloadPolicy.REQUIRE_APPROVAL:
            return InspectionReport(
                view=view,
                detector_results=(),
                findings=(),
                oversized_policy=policy,
                approval_required=True,
            )

        results = await self._run_all_bounded(
            view=view,
            operation_id=operation_id,
            deadline_budget=deadline_budget,
        )
        findings = tuple(finding for result in results for finding in result.findings)
        required_failure = any(result.blocks_operation for result in results)
        return InspectionReport(
            view=view,
            detector_results=tuple(results),
            findings=findings,
            oversized_policy=policy,
            blocked=required_failure,
            required_detector_failed=required_failure,
        )

    async def _run_all_bounded(
        self,
        *,
        view: BoundedPayloadView,
        operation_id: str,
        deadline_budget: DeadlineBudget | None,
    ) -> tuple[DetectorRunResult, ...]:
        """Run configured detectors with a bounded number of worker tasks.

        Scheduling one coroutine per detector lets a large trusted detector
        configuration create an equally large number of pending tasks before
        admission control runs.  This worker loop limits task creation to the
        configured detector cap while the shared FIFO limiter still controls
        concurrent work and bounded waiting across inspection calls.
        """

        if not self._bindings:
            return ()
        limit = self._detector_concurrency_limit
        if limit is None:
            raise RuntimeError("detector execution requires a configured concurrency limit")

        results: list[DetectorRunResult | None] = [None] * len(self._bindings)
        next_index = 0

        async def worker() -> None:
            nonlocal next_index
            while next_index < len(self._bindings):
                index = next_index
                next_index += 1
                results[index] = await self._run_bounded(
                    self._bindings[index],
                    view,
                    operation_id,
                    deadline_budget,
                )

        workers = tuple(
            asyncio.create_task(worker())
            for _ in range(min(limit, len(self._bindings)))
        )
        try:
            await asyncio.gather(*workers)
        except BaseException:
            for task in workers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            raise

        if any(result is None for result in results):
            raise RuntimeError("detector worker completed without a result")
        return tuple(result for result in results if result is not None)

    async def _run_bounded(
        self,
        binding: DetectorBinding,
        view: BoundedPayloadView,
        operation_id: str,
        deadline_budget: DeadlineBudget | None,
    ) -> DetectorRunResult:
        limiter = self._limiter
        if limiter is None:
            raise RuntimeError("detector execution requires a configured concurrency limit")
        await limiter.acquire()
        try:
            return await run_detector(
                binding,
                view,
                operation_id=operation_id,
                budget=deadline_budget,
            )
        finally:
            await limiter.release()


__all__ = [
    "InspectionPipeline",
    "InspectionReport",
    "OversizedPayloadPolicy",
]
