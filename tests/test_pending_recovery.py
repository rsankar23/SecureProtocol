from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3

import pytest

from secureprotocol import (
    ApprovalBinding,
    ApprovalOrchestrator,
    ApprovalRequiredError,
    ApprovalReviewRequest,
    AuditEvent,
    AuditEventType,
    KeyPurpose,
    OperationClass,
    OperationState,
    OutcomeStatus,
    SecurityProviderAccess,
    TransactionCoordinator,
    TransactionJournal,
    TransactionState,
    TransactionStateError,
)

_KEY = b"pending-recovery-integrity-key-material-0001"


class StaticKeyProvider:
    async def get_key(self, purpose: KeyPurpose) -> bytes:
        assert purpose is KeyPurpose.AUDIT_INTEGRITY
        return _KEY


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _providers() -> SecurityProviderAccess:
    return SecurityProviderAccess(key_provider=StaticKeyProvider())


def _audit(transaction_id: str, operation_id: str) -> AuditEvent:
    return AuditEvent(
        event_id=f"dispatch-{operation_id}",
        session_id="session-1",
        transaction_id=transaction_id,
        operation_id=operation_id,
        timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
        event_type=AuditEventType.DISPATCH,
        reason_code="dispatch_authorized",
        metadata={"operation_kind": "call_tool"},
    )


def _approval(transaction_id: str) -> ApprovalBinding:
    return ApprovalBinding(
        approval_id="approval-pending",
        transaction_id=transaction_id,
        server_id="server-1",
        operation="call_tool:transfer",
        canonical_argument_digest="a" * 64,
        operation_class=OperationClass.IRREVERSIBLE_EXTERNAL,
        grant_id="grant-1",
        policy_version="policy-1",
        effect_contract_version="effects-1",
        configuration_version="config-1",
        session_risk_digest="b" * 64,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
    )


def _review_request(binding: ApprovalBinding) -> ApprovalReviewRequest:
    return ApprovalReviewRequest(
        binding=binding,
        decision_reasons=("review required",),
        recovery_limitations=("external effect",),
    )


async def _unknown_operation(
    coordinator: TransactionCoordinator, *, transaction_id: str, operation_id: str = "transfer"
) -> None:
    transaction = await coordinator.begin(transaction_id)
    operation = await transaction.operation(operation_id)
    await operation.ready()
    await operation.persist_pre_dispatch(
        intent_id=f"intent-{operation_id}",
        grant_id="grant-1",
        remaining_calls=1,
        audit_event=_audit(transaction_id, operation_id),
    )
    await operation.dispatched()
    await operation.outcome_unknown()
    await operation.record_outcome(
        outcome_id=f"outcome-{operation_id}",
        status=OutcomeStatus.UNKNOWN,
        reason_code="response_lost",
        reconciliation_case_id=f"case-{operation_id}",
    )


@pytest.mark.anyio
async def test_restart_restores_pending_approval_and_blocks_only_dependent_steps(tmp_path: Path) -> None:
    """A durable approval blocker survives restart without dispatching work.

    **Validates: Requirements 7.1, 7.2, 7.3**
    """
    path = tmp_path / "pending-approval.sqlite"
    journal = await TransactionJournal.open(path, providers=_providers())
    coordinator = TransactionCoordinator(journal)
    transaction = await coordinator.begin("approval-tx")
    operation = await transaction.operation("transfer")
    binding = _approval(transaction.transaction_id)
    approvals = ApprovalOrchestrator(journal, escalation_service=None)

    with pytest.raises(ApprovalRequiredError, match="no escalation handler"):
        await approvals.request_and_persist(
            binding=binding,
            review_request=_review_request(binding),
            operation=operation,
        )
    await journal.close()

    reopened = await TransactionJournal.open(path, providers=_providers())
    recovered = await TransactionCoordinator.recover(reopened)
    snapshot = await recovered.snapshot("approval-tx")
    assert snapshot.state is TransactionState.AWAITING_HUMAN
    assert snapshot.operations["transfer"].state is OperationState.AWAITING_APPROVAL
    assert snapshot.pending_reasons == frozenset({"approval:transfer"})

    with pytest.raises(TransactionStateError, match="dependencies are not resolved"):
        await recovered.propose_operation("approval-tx", "dependent-write", depends_on=("transfer",))
    independent = await recovered.propose_operation("approval-tx", "independent-read")
    assert (await independent.ready()).state is OperationState.READY
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT count(*) FROM operation_intents").fetchone() == (0,)
    await reopened.close()


@pytest.mark.anyio
async def test_pending_reconciliation_recovery_keeps_dependency_graph_blocked_and_allows_reads(
    tmp_path: Path,
) -> None:
    """Unresolved ambiguity blocks its graph descendants, not independent reads.

    **Validates: Requirements 7.1, 7.2, 7.3**
    """
    path = tmp_path / "pending-reconciliation.sqlite"
    journal = await TransactionJournal.open(path, providers=_providers())
    coordinator = TransactionCoordinator(journal)
    await _unknown_operation(coordinator, transaction_id="reconciliation-tx")
    await journal.close()

    reopened = await TransactionJournal.open(path, providers=_providers())
    recovered = await TransactionCoordinator.recover(reopened)
    snapshot = await recovered.snapshot("reconciliation-tx")
    assert snapshot.state is TransactionState.AWAITING_HUMAN
    assert snapshot.pending_reasons == frozenset({"reconciliation:transfer"})

    with pytest.raises(TransactionStateError, match="dependencies are not resolved"):
        await recovered.propose_operation(
            "reconciliation-tx", "dependent-compensation", depends_on=("transfer",)
        )
    independent = await recovered.propose_operation("reconciliation-tx", "independent-read")
    assert (await independent.ready()).state is OperationState.READY
    await reopened.close()


@pytest.mark.anyio
async def test_recorded_reconciliation_resolution_resumes_once_without_replaying_original_intent(
    tmp_path: Path,
) -> None:
    """Only a stored resolution clears the restart blocker; recovery never dispatches.

    **Validates: Requirements 7.1, 7.2, 7.3**
    """
    path = tmp_path / "resolved-reconciliation.sqlite"
    journal = await TransactionJournal.open(path, providers=_providers())
    coordinator = TransactionCoordinator(journal)
    await _unknown_operation(coordinator, transaction_id="resolved-tx")
    await journal.resolve_reconciliation_case(
        case_id="case-transfer",
        action_id="recorded-resolution",
        action="mark_complete",
        reviewer_id="reviewer-1",
    )
    await journal.close()

    for _ in range(2):
        reopened = await TransactionJournal.open(path, providers=_providers())
        recovered = await TransactionCoordinator.recover(reopened)
        snapshot = await recovered.snapshot("resolved-tx")
        assert snapshot.state is TransactionState.ACTIVE
        assert snapshot.pending_reasons == frozenset()
        resumed = await recovered.propose_operation(
            "resolved-tx", "permitted-follow-up", depends_on=("transfer",)
        )
        assert (await resumed.ready()).state is OperationState.READY
        await reopened.close()

    with sqlite3.connect(path) as connection:
        assert connection.execute(
            "SELECT count(*) FROM operation_intents WHERE intent_id = 'intent-transfer'"
        ).fetchone() == (1,)
        assert connection.execute(
            "SELECT count(*) FROM operation_outcomes WHERE intent_id = 'intent-transfer'"
        ).fetchone() == (1,)
        assert connection.execute(
            "SELECT count(*) FROM reconciliation_cases WHERE case_id = 'case-transfer'"
        ).fetchone() == (1,)
