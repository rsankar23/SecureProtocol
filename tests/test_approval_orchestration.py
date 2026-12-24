"""Durable pre-execution human approval orchestration tests."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3

import pytest

from secureprotocol import (
    ApprovalBinding,
    ApprovalDecision,
    ApprovalDeniedError,
    ApprovalExpiredError,
    ApprovalOrchestrator,
    ApprovalReviewDecision,
    ApprovalReviewRequest,
    ApprovalStateMachine,
    ApprovalStatus,
    AuditEvent,
    AuditEventType,
    DispatchStatus,
    EscalationService,
    KeyPurpose,
    OperationClass,
    StaleApprovalError,
    TransactionCoordinator,
    TransactionJournal,
)

_KEY = b"approval-orchestration-integrity-key-0001"


class StaticKeyProvider:
    async def get_key(self, purpose: KeyPurpose) -> bytes:
        assert purpose is KeyPurpose.AUDIT_INTEGRITY
        return _KEY


class DecisionHandler:
    def __init__(self, decision: ApprovalDecision) -> None:
        self._decision = decision
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.block = False

    async def review_approval(self, request: ApprovalReviewRequest) -> ApprovalReviewDecision:
        self.started.set()
        if self.block:
            await self.release.wait()
        return ApprovalReviewDecision(
            decision=self._decision,
            reviewer_id="reviewer-1",
            reason="reviewed request",
        )

    async def review_reconciliation(self, request: object) -> object:
        raise AssertionError("not used")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def journal(tmp_path: Path) -> TransactionJournal:
    result = await TransactionJournal.open(
        tmp_path / "approval.sqlite",
        providers=__import__("secureprotocol").SecurityProviderAccess(
            key_provider=StaticKeyProvider()
        ),
    )
    try:
        yield result
    finally:
        await result.close()


async def _operation(journal: TransactionJournal, transaction_id: str = "tx"):
    coordinator = TransactionCoordinator(journal)
    transaction = await coordinator.begin(transaction_id)
    return transaction, await transaction.operation("operation")


def _binding(*, transaction_id: str = "tx", approval_id: str = "approval-1") -> ApprovalBinding:
    return ApprovalBinding(
        approval_id=approval_id,
        transaction_id=transaction_id,
        server_id="server-v1",
        operation="call_tool:transfer",
        canonical_argument_digest="a" * 64,
        operation_class=OperationClass.IRREVERSIBLE_EXTERNAL,
        grant_id="grant-v1",
        policy_version="policy-v1",
        effect_contract_version="effects-v1",
        configuration_version="config-v1",
        session_risk_digest="b" * 64,
        expires_at=datetime.now(timezone.utc) + timedelta(seconds=5),
    )


def _request(binding: ApprovalBinding) -> ApprovalReviewRequest:
    return ApprovalReviewRequest(
        binding=binding,
        decision_reasons=("policy requires review",),
        recovery_limitations=("external effect may be irreversible",),
    )


def _audit(transaction_id: str) -> AuditEvent:
    return AuditEvent(
        event_id="approval-dispatch-audit",
        session_id="session-1",
        transaction_id=transaction_id,
        operation_id="operation",
        timestamp=datetime.now(timezone.utc),
        event_type=AuditEventType.DISPATCH,
        reason_code="dispatch_authorized",
        metadata={"operation_kind": "call_tool"},
    )


async def _approved_orchestrator(
    journal: TransactionJournal, binding: ApprovalBinding, operation: object
) -> ApprovalOrchestrator:
    handler = DecisionHandler(ApprovalDecision.APPROVE)
    orchestrator = ApprovalOrchestrator(
        journal,
        escalation_service=EscalationService(handler),
        state_machine=ApprovalStateMachine(),
        handoff_bound_seconds=0.5,
    )
    await orchestrator.request_and_persist(
        binding=binding, review_request=_request(binding), operation=operation  # type: ignore[arg-type]
    )
    return orchestrator


@pytest.mark.anyio
async def test_approved_request_is_durable_and_consumed_only_by_atomic_pre_dispatch(
    journal: TransactionJournal,
) -> None:
    """An approved review grants exactly one durable pre-dispatch transition.

    **Validates: Requirements 6.1, 6.3, 6.11, 6.14**
    """
    transaction, operation = await _operation(journal)
    binding = _binding()
    orchestrator = await _approved_orchestrator(journal, binding, operation)

    prepared = await orchestrator.consume_in_pre_dispatch(
        binding=binding,
        operation=operation,
        current_binding=lambda: binding,
        intent_id="intent-1",
        grant_id="grant-v1",
        remaining_calls=9,
        audit_event=_audit(transaction.transaction_id),
    )

    assert prepared.state.value == "intent_recorded"
    assert (await orchestrator.snapshot(binding.approval_id)).status is ApprovalStatus.CONSUMED
    with sqlite3.connect(journal.path) as connection:
        row = connection.execute(
            "SELECT status, metadata_json FROM approvals WHERE approval_id = ?", (binding.approval_id,)
        ).fetchone()
    assert row is not None and row[0] == "consumed"
    assert '"reviewer_id":"reviewer-1"' in row[1]
    assert '"canonical_argument_digest":"' in row[1]


@pytest.mark.anyio
async def test_denial_missing_handler_and_expiration_never_reach_pre_dispatch(
    journal: TransactionJournal,
) -> None:
    """Every unavailable reviewer path fails closed before intent persistence.

    **Validates: Requirements 6.4, 6.5, 16.7**
    """
    _, denied_operation = await _operation(journal, "denied-tx")
    denied_binding = _binding(transaction_id="denied-tx", approval_id="denied")
    denied = ApprovalOrchestrator(
        journal, escalation_service=EscalationService(DecisionHandler(ApprovalDecision.DENY))
    )
    with pytest.raises(ApprovalDeniedError):
        await denied.request_and_persist(
            binding=denied_binding, review_request=_request(denied_binding), operation=denied_operation
        )
    assert (await denied.snapshot("denied")).status is ApprovalStatus.DENIED

    _, missing_operation = await _operation(journal, "missing-tx")
    missing_binding = _binding(transaction_id="missing-tx", approval_id="missing")
    missing = ApprovalOrchestrator(journal, escalation_service=None)
    with pytest.raises(Exception, match="no escalation handler"):
        await missing.request_and_persist(
            binding=missing_binding, review_request=_request(missing_binding), operation=missing_operation
        )
    assert (await missing.snapshot("missing")).status is ApprovalStatus.PENDING

    _, expired_operation = await _operation(journal, "expired-tx")
    expired_binding = replace(
        _binding(transaction_id="expired-tx", approval_id="expired"),
        expires_at=datetime.now(timezone.utc) + timedelta(milliseconds=20),
    )
    slow_handler = DecisionHandler(ApprovalDecision.APPROVE)
    slow_handler.block = True
    expired = ApprovalOrchestrator(journal, escalation_service=EscalationService(slow_handler))
    with pytest.raises(ApprovalExpiredError):
        await expired.request_and_persist(
            binding=expired_binding, review_request=_request(expired_binding), operation=expired_operation
        )
    slow_handler.release.set()
    assert (await expired.snapshot("expired")).status is ApprovalStatus.EXPIRED


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("field_name", "replacement"),
    (
        ("transaction_id", "other-tx"),
        ("server_id", "server-v2"),
        ("operation", "call_tool:other"),
        ("canonical_argument_digest", "c" * 64),
        ("operation_class", OperationClass.COMPENSATABLE_EXTERNAL),
        ("grant_id", "grant-v2"),
        ("policy_version", "policy-v2"),
        ("effect_contract_version", "effects-v2"),
        ("configuration_version", "config-v2"),
        ("session_risk_digest", "d" * 64),
        ("expires_at", datetime.now(timezone.utc) + timedelta(minutes=10)),
    ),
)
async def test_argument_and_every_bound_context_change_voids_approval(
    journal: TransactionJournal, field_name: str, replacement: object
) -> None:
    """Fresh policy, grant, config, and risk state cannot reuse a prior decision.

    **Validates: Requirements 6.6, 6.10, 6.11, 6.12**
    """
    transaction, operation = await _operation(journal)
    binding = _binding(approval_id=f"mutated-{field_name}")
    orchestrator = await _approved_orchestrator(journal, binding, operation)

    with pytest.raises(StaleApprovalError):
        await orchestrator.consume_in_pre_dispatch(
            binding=binding,
            operation=operation,
            current_binding=lambda: replace(binding, **{field_name: replacement}),
            intent_id=f"intent-{field_name}",
            grant_id="grant-v1",
            remaining_calls=9,
            audit_event=_audit(transaction.transaction_id),
        )

    snapshot = await orchestrator.snapshot(binding.approval_id)
    assert snapshot.status is ApprovalStatus.VOIDED
    assert snapshot.voided_fields == frozenset({field_name})
    with sqlite3.connect(journal.path) as connection:
        assert connection.execute(
            "SELECT status FROM approvals WHERE approval_id = ?", (binding.approval_id,)
        ).fetchone() == ("voided",)
        assert connection.execute(
            "SELECT count(*) FROM operation_intents WHERE transaction_id = ?", (transaction.transaction_id,)
        ).fetchone() == (0,)


@pytest.mark.anyio
async def test_consumed_approval_stays_consumed_when_dispatch_is_proven_not_started(
    journal: TransactionJournal,
) -> None:
    """A failure after atomic consumption cannot refund authorization.

    **Validates: Requirements 6.3, 6.14**
    """
    transaction, operation = await _operation(journal)
    binding = _binding(approval_id="not-dispatched")
    orchestrator = await _approved_orchestrator(journal, binding, operation)
    await orchestrator.consume_in_pre_dispatch(
        binding=binding,
        operation=operation,
        current_binding=lambda: binding,
        intent_id="intent-not-dispatched",
        grant_id="grant-v1",
        remaining_calls=9,
        audit_event=_audit(transaction.transaction_id),
    )

    result = await orchestrator.mark_not_dispatched(binding.approval_id)
    assert result.status is ApprovalStatus.CONSUMED
    assert result.dispatch_status is DispatchStatus.NOT_DISPATCHED
    assert (await orchestrator.snapshot(binding.approval_id)).status is ApprovalStatus.CONSUMED


@pytest.mark.anyio
async def test_concurrent_consumption_allows_one_atomic_intent_and_no_invalid_dispatch(
    journal: TransactionJournal,
) -> None:
    """Concurrent callers cannot consume a bound approval twice.

    **Validates: Requirements 6.3, 6.10, 6.14**
    """
    transaction, operation = await _operation(journal)
    binding = _binding(approval_id="concurrent")
    orchestrator = await _approved_orchestrator(journal, binding, operation)

    async def consume() -> object:
        return await orchestrator.consume_in_pre_dispatch(
            binding=binding,
            operation=operation,
            current_binding=lambda: binding,
            intent_id="intent-concurrent",
            grant_id="grant-v1",
            remaining_calls=9,
            audit_event=_audit(transaction.transaction_id),
        )

    results = await asyncio.gather(consume(), consume(), return_exceptions=True)
    assert sum(not isinstance(result, Exception) for result in results) == 1
    assert sum(isinstance(result, Exception) for result in results) == 1
    with sqlite3.connect(journal.path) as connection:
        assert connection.execute(
            "SELECT count(*) FROM operation_intents WHERE transaction_id = ?", (transaction.transaction_id,)
        ).fetchone() == (1,)
    assert (await orchestrator.snapshot(binding.approval_id)).status is ApprovalStatus.CONSUMED


@pytest.mark.anyio
async def test_human_wait_releases_transaction_lock_for_unrelated_reads(
    journal: TransactionJournal,
) -> None:
    """The bounded handoff finishes before a blocking human review begins.

    **Validates: Requirements 6.1, 16.7**
    """
    transaction, operation = await _operation(journal)
    binding = _binding(approval_id="handoff")
    handler = DecisionHandler(ApprovalDecision.APPROVE)
    handler.block = True
    orchestrator = ApprovalOrchestrator(
        journal,
        escalation_service=EscalationService(handler),
        handoff_bound_seconds=0.1,
    )
    waiting = asyncio.create_task(
        orchestrator.request_and_persist(
            binding=binding, review_request=_request(binding), operation=operation
        )
    )
    await asyncio.wait_for(handler.started.wait(), timeout=0.5)

    snapshot = await asyncio.wait_for(transaction.snapshot(), timeout=0.1)
    assert snapshot.state.value == "awaiting_human"
    assert "approval:operation" in snapshot.pending_reasons

    handler.release.set()
    assert (await waiting).status is ApprovalStatus.APPROVED
