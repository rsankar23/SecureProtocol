"""Approval binding and single-use approval state-machine tests."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from secureprotocol import (
    ApprovalBinding,
    ApprovalDeniedError,
    ApprovalExpiredError,
    ApprovalStateMachine,
    ApprovalStatus,
    DispatchStatus,
    OperationClass,
    StaleApprovalError,
    TransactionStateError,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class MutableClock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def _binding(*, approval_id: str = "approval-1", expires_at: datetime | None = None) -> ApprovalBinding:
    return ApprovalBinding(
        approval_id=approval_id,
        transaction_id="transaction-1",
        server_id="server-identity-1",
        operation="call_tool:transfer_funds",
        canonical_argument_digest="a" * 64,
        operation_class=OperationClass.IRREVERSIBLE_EXTERNAL,
        grant_id="grant-1",
        policy_version="policy-v1",
        effect_contract_version="effects-v1",
        configuration_version="snapshot-v1",
        session_risk_digest="b" * 64,
        expires_at=expires_at or datetime(2025, 1, 1, 12, 5, tzinfo=timezone.utc),
    )


@pytest.mark.anyio
async def test_approval_state_machine_covers_reviewer_and_dispatch_transitions() -> None:
    """An approved binding has one dispatch attempt and remains consumed afterwards.

    **Validates: Requirements 6.3, 6.14**
    """
    clock = MutableClock(datetime(2025, 1, 1, 12, tzinfo=timezone.utc))
    machine = ApprovalStateMachine(clock=clock)
    binding = _binding()

    assert (await machine.create(binding)).status is ApprovalStatus.PENDING
    approved = await machine.approve(
        binding.approval_id, reviewer_id="reviewer-1", reviewer_reason="reviewed"
    )
    assert approved.status is ApprovalStatus.APPROVED
    assert approved.reviewer_id == "reviewer-1"
    consumed = await machine.consume(binding.approval_id, current=binding)
    assert consumed.status is ApprovalStatus.CONSUMED
    assert consumed.dispatch_status is DispatchStatus.NOT_ATTEMPTED

    dispatched = await machine.mark_dispatched(binding.approval_id)
    assert dispatched.status is ApprovalStatus.CONSUMED
    assert dispatched.dispatch_status is DispatchStatus.DISPATCHED
    with pytest.raises(TransactionStateError, match="dispatch result"):
        await machine.mark_dispatched(binding.approval_id)

    denied_binding = _binding(approval_id="denied")
    await machine.create(denied_binding)
    denied = await machine.deny(denied_binding.approval_id, reviewer_id="reviewer-2")
    assert denied.status is ApprovalStatus.DENIED
    with pytest.raises(ApprovalDeniedError):
        await machine.consume(denied_binding.approval_id, current=denied_binding)


@pytest.mark.anyio
async def test_expiration_is_terminal_for_pending_and_approved_approvals() -> None:
    """Approval expiration prevents late reviewer decisions and consumption.

    **Validates: Requirements 6.3**
    """
    clock = MutableClock(datetime(2025, 1, 1, 12, tzinfo=timezone.utc))
    machine = ApprovalStateMachine(clock=clock)
    pending = _binding(approval_id="pending", expires_at=clock.now + timedelta(seconds=1))
    approved = _binding(approval_id="approved", expires_at=clock.now + timedelta(seconds=1))
    await machine.create(pending)
    await machine.create(approved)
    await machine.approve(approved.approval_id, reviewer_id="reviewer")
    clock.now += timedelta(seconds=1)

    assert (await machine.snapshot(pending.approval_id)).status is ApprovalStatus.EXPIRED
    assert (await machine.snapshot(approved.approval_id)).status is ApprovalStatus.EXPIRED
    with pytest.raises(ApprovalExpiredError):
        await machine.approve(pending.approval_id, reviewer_id="late-reviewer")
    with pytest.raises(ApprovalExpiredError):
        await machine.consume(approved.approval_id, current=approved)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("field_name", "replacement"),
    (
        ("transaction_id", "transaction-2"),
        ("server_id", "server-identity-2"),
        ("operation", "call_tool:other_operation"),
        ("canonical_argument_digest", "c" * 64),
        ("operation_class", OperationClass.COMPENSATABLE_EXTERNAL),
        ("grant_id", "grant-2"),
        ("policy_version", "policy-v2"),
        ("effect_contract_version", "effects-v2"),
        ("configuration_version", "snapshot-v2"),
        ("session_risk_digest", "d" * 64),
        ("expires_at", datetime(2025, 1, 1, 12, 4, tzinfo=timezone.utc)),
    ),
)
async def test_any_bound_field_change_voids_approved_request(
    field_name: str, replacement: object
) -> None:
    """Every security-relevant binding dimension must match before consumption.

    **Validates: Requirements 5.5, 6.2, 6.6, 6.12**
    """
    machine = ApprovalStateMachine(clock=lambda: datetime(2025, 1, 1, 12, tzinfo=timezone.utc))
    binding = _binding()
    await machine.create(binding)
    await machine.approve(binding.approval_id, reviewer_id="reviewer")
    current = replace(binding, **{field_name: replacement})

    with pytest.raises(StaleApprovalError):
        await machine.consume(binding.approval_id, current=current)

    voided = await machine.snapshot(binding.approval_id)
    assert voided.status is ApprovalStatus.VOIDED
    assert voided.voided_fields == frozenset({field_name})
    with pytest.raises(TransactionStateError, match="only approved"):
        await machine.consume(binding.approval_id, current=binding)


@pytest.mark.anyio
async def test_risk_change_voids_approval_before_dispatch() -> None:
    """A changed Session_Risk_Digest cannot dispatch under a previous approval.

    **Validates: Requirements 5.5, 6.12**
    """
    machine = ApprovalStateMachine(clock=lambda: datetime(2025, 1, 1, 12, tzinfo=timezone.utc))
    binding = _binding()
    await machine.create(binding)
    await machine.approve(binding.approval_id, reviewer_id="reviewer")

    with pytest.raises(StaleApprovalError):
        await machine.consume(
            binding.approval_id,
            current=replace(binding, session_risk_digest="e" * 64),
        )
    assert (await machine.snapshot(binding.approval_id)).voided_fields == {
        "session_risk_digest"
    }


@pytest.mark.anyio
async def test_configuration_change_voids_approval_before_dispatch() -> None:
    """A newer trusted configuration snapshot needs fresh reviewer approval.

    **Validates: Requirements 6.12**
    """
    machine = ApprovalStateMachine(clock=lambda: datetime(2025, 1, 1, 12, tzinfo=timezone.utc))
    binding = _binding()
    await machine.create(binding)
    await machine.approve(binding.approval_id, reviewer_id="reviewer")

    with pytest.raises(StaleApprovalError):
        await machine.consume(
            binding.approval_id,
            current=replace(binding, configuration_version="snapshot-v2"),
        )
    assert (await machine.snapshot(binding.approval_id)).status is ApprovalStatus.VOIDED


@pytest.mark.anyio
async def test_concurrent_consumption_allows_exactly_one_consumer() -> None:
    """The async state lock prevents an approval from authorizing two attempts.

    **Validates: Requirements 6.3**
    """
    machine = ApprovalStateMachine(clock=lambda: datetime(2025, 1, 1, 12, tzinfo=timezone.utc))
    binding = _binding()
    await machine.create(binding)
    await machine.approve(binding.approval_id, reviewer_id="reviewer")

    results = await asyncio.gather(
        *(machine.consume(binding.approval_id, current=binding) for _ in range(12)),
        return_exceptions=True,
    )

    assert sum(result.status is ApprovalStatus.CONSUMED for result in results if not isinstance(result, Exception)) == 1
    assert sum(isinstance(result, TransactionStateError) for result in results) == 11
    assert (await machine.snapshot(binding.approval_id)).status is ApprovalStatus.CONSUMED


@pytest.mark.anyio
async def test_proven_later_failure_leaves_approval_consumed_and_nonreusable() -> None:
    """A post-consumption failure cannot refund the authorization for another call.

    **Validates: Requirements 6.3, 6.14**
    """
    machine = ApprovalStateMachine(clock=lambda: datetime(2025, 1, 1, 12, tzinfo=timezone.utc))
    binding = _binding()
    await machine.create(binding)
    await machine.approve(binding.approval_id, reviewer_id="reviewer")
    await machine.consume(binding.approval_id, current=binding)

    not_dispatched = await machine.mark_not_dispatched(binding.approval_id)
    assert not_dispatched.status is ApprovalStatus.CONSUMED
    assert not_dispatched.dispatch_status is DispatchStatus.NOT_DISPATCHED
    with pytest.raises(TransactionStateError, match="only approved"):
        await machine.consume(binding.approval_id, current=binding)
    with pytest.raises(TransactionStateError, match="dispatch result"):
        await machine.mark_dispatched(binding.approval_id)


@pytest.mark.anyio
async def test_unknown_dispatch_outcome_also_preserves_consumed_status() -> None:
    """Ambiguity after consumption cannot make an approval reusable.

    **Validates: Requirements 6.3, 6.14**
    """
    machine = ApprovalStateMachine(clock=lambda: datetime(2025, 1, 1, 12, tzinfo=timezone.utc))
    binding = _binding()
    await machine.create(binding)
    await machine.approve(binding.approval_id, reviewer_id="reviewer")
    await machine.consume(binding.approval_id, current=binding)

    unknown = await machine.mark_unknown(binding.approval_id)
    assert unknown.status is ApprovalStatus.CONSUMED
    assert unknown.dispatch_status is DispatchStatus.UNKNOWN
