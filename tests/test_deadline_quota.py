"""Focused tests for deadline allocation and quota admission."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest
from hypothesis import given, settings, strategies as st

from secureprotocol import (
    BackpressureError,
    DeadlineAndQuotaManager,
    DeadlineBudget,
    DeadlineExceededError,
    DeadlineStage,
    ErrorCode,
    QuotaLimits,
)


@dataclass
class FakeClock:
    monotonic_seconds: float = 100.0
    wall_clock_seconds: float = 1_700_000_000.0

    def monotonic(self) -> float:
        return self.monotonic_seconds


def _budget(*, total_seconds: float = 5.0, stage_seconds: float = 1.0) -> DeadlineBudget:
    return DeadlineBudget(
        total_seconds=total_seconds,
        stage_seconds={stage: stage_seconds for stage in DeadlineStage},
    )


def _quotas(
    *,
    limit: int = 2,
    operations: int | None = None,
    queue: int | None = None,
) -> QuotaLimits:
    return QuotaLimits(
        max_concurrent_sessions=limit,
        max_concurrent_operations=operations or limit,
        max_payload_bytes=limit,
        max_findings_per_operation=limit,
        max_audit_events_per_operation=limit,
        max_queue_size=queue or limit,
        max_journal_bytes=limit,
    )


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def test_allocates_end_to_end_and_stage_deadlines_from_a_monotonic_clock() -> None:
    clock = FakeClock()
    manager = DeadlineAndQuotaManager(
        quotas=_quotas(), deadline_budget=_budget(), clock=clock
    )

    allocated = manager.allocate_budget()
    policy = manager.start_stage(allocated, DeadlineStage.POLICY)
    clock.monotonic_seconds += 0.25

    assert allocated.started_at_monotonic == 100.0
    assert allocated.stage_seconds == _budget().stage_seconds
    assert policy.allocated_seconds == 1.0
    assert policy.deadline_monotonic == 101.0
    assert manager.remaining_seconds(allocated) == 4.75


def test_backward_wall_clock_change_does_not_extend_remaining_time() -> None:
    clock = FakeClock()
    manager = DeadlineAndQuotaManager(
        quotas=_quotas(), deadline_budget=_budget(total_seconds=2.0), clock=clock
    )
    allocated = manager.allocate_budget()

    clock.wall_clock_seconds -= 86_400
    clock.monotonic_seconds += 0.5

    assert manager.remaining_seconds(allocated) == 1.5


def test_rejects_a_stage_before_start_when_its_full_budget_no_longer_fits() -> None:
    clock = FakeClock()
    manager = DeadlineAndQuotaManager(
        quotas=_quotas(), deadline_budget=_budget(total_seconds=2.0), clock=clock
    )
    allocated = manager.allocate_budget()
    clock.monotonic_seconds += 1.1

    with pytest.raises(DeadlineExceededError, match="insufficient_deadline_budget_for_dispatch"):
        manager.start_stage(allocated, DeadlineStage.DISPATCH)


@pytest.mark.parametrize("limit", tuple(range(1, 5)))
def test_generated_quota_limits_admit_exact_boundaries_and_reject_next_item(limit: int) -> None:
    manager = DeadlineAndQuotaManager(
        quotas=_quotas(limit=limit), deadline_budget=_budget(), clock=FakeClock()
    )

    manager.enforce_payload_bytes(limit)
    manager.enforce_journal_bytes(limit)
    for expected_count in range(1, limit + 1):
        assert manager.record_finding("operation-1") == expected_count
        assert manager.record_audit_event("operation-1") == expected_count

    for action, reason in (
        (lambda: manager.enforce_payload_bytes(limit + 1), manager.PAYLOAD_LIMIT_REACHED),
        (lambda: manager.enforce_journal_bytes(limit + 1), manager.JOURNAL_LIMIT_REACHED),
        (lambda: manager.record_finding("operation-1"), manager.FINDING_LIMIT_REACHED),
        (lambda: manager.record_audit_event("operation-1"), manager.AUDIT_EVENT_LIMIT_REACHED),
    ):
        with pytest.raises(BackpressureError) as exc_info:
            action()
        assert exc_info.value.code is ErrorCode.BACKPRESSURE
        assert str(exc_info.value) == reason


@pytest.mark.anyio
async def test_session_and_operation_concurrency_use_bounded_queue_and_stable_backpressure() -> None:
    manager = DeadlineAndQuotaManager(
        quotas=_quotas(limit=1, operations=1, queue=1),
        deadline_budget=_budget(),
        clock=FakeClock(),
    )

    await manager.acquire_session("session-1")
    with pytest.raises(BackpressureError) as session_error:
        await manager.acquire_session("session-2")
    assert session_error.value.code is ErrorCode.BACKPRESSURE
    assert str(session_error.value) == manager.CONCURRENT_SESSION_LIMIT_REACHED
    await manager.release_session("session-1")
    await manager.acquire_session("session-2")

    await manager.acquire_operation("operation-1")
    queued = asyncio.create_task(manager.acquire_operation("operation-2"))
    await asyncio.sleep(0)
    assert manager.queued_operation_count == 1

    with pytest.raises(BackpressureError) as operation_error:
        await manager.acquire_operation("operation-3")
    assert operation_error.value.code is ErrorCode.BACKPRESSURE
    assert str(operation_error.value) == manager.OPERATION_QUEUE_FULL

    await manager.release_operation("operation-1")
    await queued
    assert manager.active_operation_count == 1
    await manager.release_operation("operation-2")
    await manager.release_session("session-2")


@st.composite
def _deadline_quota_cases(draw: st.DrawFn) -> dict[str, object]:
    """Generate valid budgets, nondecreasing clock traces, and quota states."""

    total_seconds = draw(st.integers(min_value=1, max_value=30))
    stage_seconds = {
        stage: draw(st.integers(min_value=1, max_value=total_seconds))
        for stage in DeadlineStage
    }
    quotas = QuotaLimits(
        max_concurrent_sessions=draw(st.integers(min_value=1, max_value=8)),
        max_concurrent_operations=draw(st.integers(min_value=1, max_value=8)),
        max_payload_bytes=draw(st.integers(min_value=1, max_value=64)),
        max_findings_per_operation=draw(st.integers(min_value=1, max_value=8)),
        max_audit_events_per_operation=draw(st.integers(min_value=1, max_value=8)),
        max_queue_size=draw(st.integers(min_value=1, max_value=8)),
        max_journal_bytes=draw(st.integers(min_value=1, max_value=64)),
    )
    return {
        "total_seconds": total_seconds,
        "stage_seconds": stage_seconds,
        "clock_trace": draw(
            st.lists(
                st.integers(min_value=0, max_value=total_seconds),
                min_size=len(DeadlineStage),
                max_size=12,
            )
        ),
        "quotas": quotas,
        "payload_bytes": draw(
            st.integers(min_value=0, max_value=quotas.max_payload_bytes + 4)
        ),
        "journal_bytes": draw(
            st.integers(min_value=0, max_value=quotas.max_journal_bytes + 4)
        ),
        "finding_attempts": draw(
            st.integers(min_value=0, max_value=quotas.max_findings_per_operation + 4)
        ),
        "audit_attempts": draw(
            st.integers(min_value=0, max_value=quotas.max_audit_events_per_operation + 4)
        ),
    }


@given(case=_deadline_quota_cases())
@settings(max_examples=100, deadline=None)
def test_property_24_deadlines_and_quotas_never_admit_unaffordable_work(
    case: dict[str, object],
) -> None:
    """**Validates: Requirements 17.1, 17.2, 17.3, 17.7**"""

    total_seconds = case["total_seconds"]
    stage_seconds = case["stage_seconds"]
    clock_trace = case["clock_trace"]
    quotas = case["quotas"]
    payload_bytes = case["payload_bytes"]
    journal_bytes = case["journal_bytes"]
    finding_attempts = case["finding_attempts"]
    audit_attempts = case["audit_attempts"]

    assert isinstance(total_seconds, int)
    assert isinstance(stage_seconds, dict)
    assert isinstance(clock_trace, list)
    assert isinstance(quotas, QuotaLimits)
    assert isinstance(payload_bytes, int)
    assert isinstance(journal_bytes, int)
    assert isinstance(finding_attempts, int)
    assert isinstance(audit_attempts, int)

    clock = FakeClock()
    manager = DeadlineAndQuotaManager(
        quotas=quotas,
        deadline_budget=DeadlineBudget(
            total_seconds=total_seconds,
            stage_seconds=stage_seconds,
        ),
        clock=clock,
    )
    budget = manager.allocate_budget()
    previous_remaining = budget.total_seconds

    for index, elapsed_seconds in enumerate(clock_trace):
        clock.monotonic_seconds += elapsed_seconds
        remaining = manager.remaining_seconds(budget)
        expected_remaining = max(
            0.0,
            budget.total_seconds - (clock.monotonic_seconds - budget.started_at_monotonic),
        )
        assert remaining == expected_remaining
        assert 0.0 <= remaining <= previous_remaining
        previous_remaining = remaining

        stage = tuple(DeadlineStage)[index % len(DeadlineStage)]
        allocation = budget.stage_seconds[stage]
        if remaining >= allocation:
            deadline = manager.start_stage(budget, stage)
            assert deadline.allocated_seconds == allocation
            assert deadline.deadline_monotonic == clock.monotonic_seconds + allocation
        else:
            with pytest.raises(DeadlineExceededError):
                manager.start_stage(budget, stage)

    for value, limit, enforce in (
        (payload_bytes, quotas.max_payload_bytes, manager.enforce_payload_bytes),
        (journal_bytes, quotas.max_journal_bytes, manager.enforce_journal_bytes),
    ):
        if value <= limit:
            enforce(value)
        else:
            with pytest.raises(BackpressureError):
                enforce(value)

    for attempts, limit, record in (
        (finding_attempts, quotas.max_findings_per_operation, manager.record_finding),
        (audit_attempts, quotas.max_audit_events_per_operation, manager.record_audit_event),
    ):
        for count in range(1, attempts + 1):
            if count <= limit:
                assert record("property-24-operation") == count
            else:
                with pytest.raises(BackpressureError):
                    record("property-24-operation")
