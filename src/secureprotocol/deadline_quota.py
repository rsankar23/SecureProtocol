"""Deadline allocation and bounded-resource admission controls.

This module intentionally does not dispatch work.  It assigns operation budgets and
provides the bounded admission points that request-pipeline integration uses.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import math
import time
from typing import AsyncIterator, Protocol

from .errors import BackpressureError, DeadlineExceededError, ModelValidationError
from .models import DeadlineBudget, DeadlineStage, QuotaLimits


class MonotonicClock(Protocol):
    """Process-local elapsed-time source that never follows wall-clock changes."""

    def monotonic(self) -> float:
        """Return seconds from a monotonic time source."""


class SystemMonotonicClock:
    """Default clock backed by :func:`time.monotonic`."""

    def monotonic(self) -> float:
        return time.monotonic()


@dataclass(frozen=True, slots=True)
class StageDeadline:
    """The bounded execution window allocated to one operation stage."""

    stage: DeadlineStage
    allocated_seconds: float
    deadline_monotonic: float


class DeadlineAndQuotaManager:
    """Allocate monotonic deadlines and reject resource-bound overruns.

    Operation admission waits only while there is capacity in the configured
    queue.  Once that queue is full, the manager raises ``BackpressureError``
    with a stable, resource-specific message.  Callers may cancel their own
    queued wait or use a stage deadline to bound it further.
    """

    OPERATION_QUEUE_FULL = "operation_queue_full"
    CONCURRENT_SESSION_LIMIT_REACHED = "concurrent_session_limit_reached"
    PAYLOAD_LIMIT_REACHED = "payload_limit_reached"
    FINDING_LIMIT_REACHED = "finding_limit_reached"
    AUDIT_EVENT_LIMIT_REACHED = "audit_event_limit_reached"
    JOURNAL_LIMIT_REACHED = "journal_limit_reached"

    def __init__(
        self,
        *,
        quotas: QuotaLimits,
        deadline_budget: DeadlineBudget,
        clock: MonotonicClock | None = None,
    ) -> None:
        if not isinstance(quotas, QuotaLimits):
            raise ModelValidationError("quotas must be QuotaLimits")
        if not isinstance(deadline_budget, DeadlineBudget):
            raise ModelValidationError("deadline_budget must be DeadlineBudget")
        if set(deadline_budget.stage_seconds) != set(DeadlineStage):
            raise ModelValidationError("deadline_budget must allocate every deadline stage")
        if clock is None:
            clock = SystemMonotonicClock()
        if not callable(getattr(clock, "monotonic", None)):
            raise ModelValidationError("clock must provide a monotonic method")

        self._quotas = quotas
        self._deadline_template = deadline_budget
        self._clock = clock
        self._operation_condition = asyncio.Condition()
        self._active_operations: set[str] = set()
        self._queued_operations = 0
        self._active_sessions: set[str] = set()
        self._finding_counts: dict[str, int] = {}
        self._audit_event_counts: dict[str, int] = {}

    @property
    def quotas(self) -> QuotaLimits:
        """Return the immutable limits enforced by this manager."""

        return self._quotas

    @property
    def deadline_template(self) -> DeadlineBudget:
        """Return the immutable template used for newly admitted operations."""

        return self._deadline_template

    @property
    def active_operation_count(self) -> int:
        """Return the number of admitted operations."""

        return len(self._active_operations)

    @property
    def queued_operation_count(self) -> int:
        """Return the number of operations waiting for a concurrency slot."""

        return self._queued_operations

    @property
    def active_session_count(self) -> int:
        """Return the number of admitted sessions."""

        return len(self._active_sessions)

    def allocate_budget(self, budget: DeadlineBudget | None = None) -> DeadlineBudget:
        """Start a fresh end-to-end budget at the current monotonic time."""

        template = budget or self._deadline_template
        if not isinstance(template, DeadlineBudget):
            raise ModelValidationError("budget must be DeadlineBudget")
        if set(template.stage_seconds) != set(DeadlineStage):
            raise ModelValidationError("budget must allocate every deadline stage")
        if template.started_at_monotonic is not None:
            return template
        return DeadlineBudget(
            total_seconds=template.total_seconds,
            stage_seconds=template.stage_seconds,
            started_at_monotonic=self._now(),
        )

    def remaining_seconds(self, budget: DeadlineBudget) -> float:
        """Return non-negative end-to-end time remaining using only monotonic time."""

        if not isinstance(budget, DeadlineBudget):
            raise ModelValidationError("budget must be DeadlineBudget")
        if budget.started_at_monotonic is None:
            raise ModelValidationError("budget must be allocated before it is used")
        return max(0.0, budget.total_seconds - (self._now() - budget.started_at_monotonic))

    def start_stage(self, budget: DeadlineBudget, stage: DeadlineStage) -> StageDeadline:
        """Reserve a configured stage window or reject it before it starts."""

        if not isinstance(budget, DeadlineBudget):
            raise ModelValidationError("budget must be DeadlineBudget")
        if budget.started_at_monotonic is None:
            raise ModelValidationError("budget must be allocated before it is used")
        if not isinstance(stage, DeadlineStage):
            try:
                stage = DeadlineStage(stage)
            except (TypeError, ValueError) as exc:
                raise ModelValidationError("stage must be DeadlineStage") from exc
        if stage not in budget.stage_seconds:
            raise ModelValidationError(f"budget does not allocate the {stage.value} stage")

        now = self._now()
        remaining = max(0.0, budget.total_seconds - (now - budget.started_at_monotonic))
        allocation = budget.stage_seconds[stage]
        if remaining < allocation:
            raise DeadlineExceededError(
                f"insufficient_deadline_budget_for_{stage.value}",
            )
        return StageDeadline(
            stage=stage,
            allocated_seconds=allocation,
            deadline_monotonic=now + allocation,
        )

    async def acquire_session(self, session_id: str) -> None:
        """Admit a session unless the concurrent-session bound is reached."""

        self._validate_identifier(session_id, "session_id")
        if session_id in self._active_sessions:
            raise ModelValidationError("session_id is already admitted")
        if len(self._active_sessions) >= self._quotas.max_concurrent_sessions:
            raise BackpressureError(self.CONCURRENT_SESSION_LIMIT_REACHED)
        self._active_sessions.add(session_id)

    async def release_session(self, session_id: str) -> None:
        """Release a previously admitted session."""

        self._validate_identifier(session_id, "session_id")
        if session_id not in self._active_sessions:
            raise ModelValidationError("session_id is not admitted")
        self._active_sessions.remove(session_id)

    @asynccontextmanager
    async def session(self, session_id: str) -> AsyncIterator[None]:
        """Scope session admission so release occurs on success or failure."""

        await self.acquire_session(session_id)
        try:
            yield
        finally:
            await self.release_session(session_id)

    async def acquire_operation(
        self,
        operation_id: str,
        *,
        budget: DeadlineBudget | None = None,
    ) -> DeadlineBudget:
        """Admit one operation with bounded waiting and one end-to-end budget."""

        self._validate_identifier(operation_id, "operation_id")
        allocated = self.allocate_budget(budget)
        async with self._operation_condition:
            if operation_id in self._active_operations:
                raise ModelValidationError("operation_id is already admitted")
            if len(self._active_operations) >= self._quotas.max_concurrent_operations:
                if self._queued_operations >= self._quotas.max_queue_size:
                    raise BackpressureError(self.OPERATION_QUEUE_FULL)
                self._queued_operations += 1
                try:
                    remaining = self.remaining_seconds(allocated)
                    if remaining <= 0:
                        raise DeadlineExceededError("operation_queue_deadline_exceeded")
                    try:
                        await asyncio.wait_for(
                            self._operation_condition.wait_for(
                                lambda: len(self._active_operations)
                                < self._quotas.max_concurrent_operations
                            ),
                            timeout=remaining,
                        )
                    except TimeoutError as exc:
                        raise DeadlineExceededError(
                            "operation_queue_deadline_exceeded"
                        ) from exc
                finally:
                    self._queued_operations -= 1
            self._active_operations.add(operation_id)

        return allocated

    async def release_operation(self, operation_id: str) -> None:
        """Release operation concurrency and its per-operation counters."""

        self._validate_identifier(operation_id, "operation_id")
        async with self._operation_condition:
            if operation_id not in self._active_operations:
                raise ModelValidationError("operation_id is not admitted")
            self._active_operations.remove(operation_id)
            self._finding_counts.pop(operation_id, None)
            self._audit_event_counts.pop(operation_id, None)
            self._operation_condition.notify(1)

    @asynccontextmanager
    async def operation(
        self,
        operation_id: str,
        *,
        budget: DeadlineBudget | None = None,
    ) -> AsyncIterator[DeadlineBudget]:
        """Scope operation admission and clean up all operation counters."""

        allocated = await self.acquire_operation(operation_id, budget=budget)
        try:
            yield allocated
        finally:
            await self.release_operation(operation_id)

    def enforce_payload_bytes(self, payload_bytes: int) -> None:
        """Reject a Payload that exceeds the configured byte limit."""

        self._enforce_nonnegative_integer(payload_bytes, "payload_bytes")
        if payload_bytes > self._quotas.max_payload_bytes:
            raise BackpressureError(self.PAYLOAD_LIMIT_REACHED)

    def record_finding(self, operation_id: str) -> int:
        """Record one Finding and return its one-based count for the operation."""

        return self._record_limited(
            operation_id,
            self._finding_counts,
            self._quotas.max_findings_per_operation,
            self.FINDING_LIMIT_REACHED,
        )

    def record_audit_event(self, operation_id: str) -> int:
        """Record one Audit_Event and return its one-based count for the operation."""

        return self._record_limited(
            operation_id,
            self._audit_event_counts,
            self._quotas.max_audit_events_per_operation,
            self.AUDIT_EVENT_LIMIT_REACHED,
        )

    def enforce_journal_bytes(self, journal_bytes: int) -> None:
        """Reject new work when the configured journal-storage bound is exceeded."""

        self._enforce_nonnegative_integer(journal_bytes, "journal_bytes")
        if journal_bytes > self._quotas.max_journal_bytes:
            raise BackpressureError(self.JOURNAL_LIMIT_REACHED)

    def _record_limited(
        self,
        operation_id: str,
        counts: dict[str, int],
        maximum: int,
        reason: str,
    ) -> int:
        self._validate_identifier(operation_id, "operation_id")
        next_count = counts.get(operation_id, 0) + 1
        if next_count > maximum:
            raise BackpressureError(reason)
        counts[operation_id] = next_count
        return next_count

    def _now(self) -> float:
        value = self._clock.monotonic()
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ModelValidationError("clock.monotonic() must return a finite number")
        return float(value)

    @staticmethod
    def _validate_identifier(value: str, name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ModelValidationError(f"{name} must be a non-empty string")

    @staticmethod
    def _enforce_nonnegative_integer(value: int, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ModelValidationError(f"{name} must be a non-negative integer")


__all__ = [
    "DeadlineAndQuotaManager",
    "MonotonicClock",
    "StageDeadline",
    "SystemMonotonicClock",
]
