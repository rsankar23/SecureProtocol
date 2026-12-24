"""Durable reconciliation-case and safe follow-up action tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3

import pytest

from secureprotocol import (
    ApprovalBinding,
    ApprovalDecision,
    ApprovalOrchestrator,
    ApprovalReviewDecision,
    ApprovalReviewRequest,
    AuditEvent,
    AuditEventType,
    DecisionOutcome,
    EffectContract,
    EscalationService,
    JournalError,
    KeyPurpose,
    OperationClass,
    OperationKind,
    OperationRequest,
    OutcomeStatus,
    PolicyDeniedError,
    PolicyEngine,
    ReconciliationAction,
    ReconciliationOrchestrator,
    SecurityProviderAccess,
    TransactionCoordinator,
    TransactionJournal,
)

_KEY = b"reconciliation-journal-integrity-key-0001"


class StaticKeyProvider:
    async def get_key(self, purpose: KeyPurpose) -> bytes:
        assert purpose is KeyPurpose.AUDIT_INTEGRITY
        return _KEY


class ApprovingHandler:
    async def review_approval(self, request: ApprovalReviewRequest) -> ApprovalReviewDecision:
        return ApprovalReviewDecision(
            decision=ApprovalDecision.APPROVE,
            reviewer_id="reviewer-1",
            reason="recovery operation reviewed",
        )

    async def review_reconciliation(self, request: object) -> object:
        raise AssertionError("not used")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def journal(tmp_path: Path) -> TransactionJournal:
    result = await TransactionJournal.open(
        tmp_path / "reconciliation.sqlite",
        providers=SecurityProviderAccess(key_provider=StaticKeyProvider()),
    )
    try:
        yield result
    finally:
        await result.close()


def _contracts(*, check_requires_approval: bool = False) -> dict[str, EffectContract]:
    return {
        "transfer": EffectContract(
            operation="transfer",
            version="effects-v1",
            operation_class=OperationClass.COMPENSATABLE_EXTERNAL,
            status_check_operation="check_transfer",
            compensation_operation="refund_transfer",
        ),
        "check_transfer": EffectContract(
            operation="check_transfer",
            version="effects-v1",
            operation_class=OperationClass.READ_ONLY,
            requires_approval=check_requires_approval,
        ),
        "refund_transfer": EffectContract(
            operation="refund_transfer",
            version="effects-v1",
            operation_class=OperationClass.COMPENSATABLE_EXTERNAL,
        ),
    }


def _policy(decision: str = "allow") -> PolicyEngine:
    return PolicyEngine(
        {
            "version": "policy-v1",
            "rules": [
                {
                    "rule_id": "recovery-action",
                    "decision": decision,
                    "operations": ["call_tool"],
                    "names": ["check_transfer", "refund_transfer"],
                }
            ],
        }
    )


def _audit(transaction_id: str, operation_id: str) -> AuditEvent:
    return AuditEvent(
        event_id=f"audit-{operation_id}",
        session_id="session-1",
        transaction_id=transaction_id,
        operation_id=operation_id,
        timestamp=datetime.now(timezone.utc),
        event_type=AuditEventType.DISPATCH,
        reason_code="reconciliation_dispatch_authorized",
        metadata={"operation_kind": "call_tool"},
    )


async def _unknown_case(journal: TransactionJournal) -> tuple[TransactionCoordinator, str, str]:
    coordinator = TransactionCoordinator(journal)
    transaction = await coordinator.begin("tx-1")
    operation = await transaction.operation("original-operation")
    await operation.ready()
    await operation.persist_pre_dispatch(
        intent_id="original-intent",
        grant_id="grant-1",
        remaining_calls=9,
        audit_event=_audit(transaction.transaction_id, operation.operation_id),
    )
    await operation.dispatched()
    await operation.outcome_unknown()
    await operation.record_outcome(
        outcome_id="original-outcome",
        status=OutcomeStatus.UNKNOWN,
        reason_code="response_lost",
        reconciliation_case_id="case-1",
    )
    return coordinator, transaction.transaction_id, "case-1"


def _request(transaction_id: str, operation_id: str = "reconciliation-status-check") -> OperationRequest:
    return OperationRequest(
        operation_id=operation_id,
        session_id="session-1",
        server_id="server-1",
        kind=OperationKind.CALL_TOOL,
        name="check_transfer",
        arguments={},
        transaction_id=transaction_id,
    )


@pytest.mark.anyio
async def test_local_resolution_preserves_immutable_unknown_facts(journal: TransactionJournal) -> None:
    """A reviewer resolution is appended without changing the original unknown result.

    **Validates: Requirements 7.4, 7.5, 7.7, 7.11**
    """
    _, _, case_id = await _unknown_case(journal)
    reconciliation = ReconciliationOrchestrator(
        journal, policy=_policy(), effect_contracts=_contracts()
    )

    selection = await reconciliation.select_action(
        case_id,
        source_operation="transfer",
        action=ReconciliationAction.MARK_COMPLETE,
    )
    resolved = await reconciliation.resolve_local_action(
        selection, action_id="action-1", reviewer_id="reviewer-1"
    )

    assert resolved.status == "resolved"
    assert resolved.original_outcome.status is OutcomeStatus.UNKNOWN
    assert resolved.original_outcome.outcome_id == "original-outcome"
    with sqlite3.connect(journal.path) as connection:
        assert connection.execute(
            "SELECT status FROM operation_outcomes WHERE outcome_id = 'original-outcome'"
        ).fetchone() == ("unknown",)
        assert connection.execute(
            "SELECT count(*) FROM recovery_actions WHERE case_id = 'case-1'"
        ).fetchone() == (1,)


@pytest.mark.anyio
async def test_reconciliation_rejects_actions_outside_current_contract_or_policy(
    journal: TransactionJournal,
) -> None:
    """A reviewer cannot turn a case into an unconfigured or policy-denied operation.

    **Validates: Requirements 7.9**
    """
    _, transaction_id, case_id = await _unknown_case(journal)
    safe = ReconciliationOrchestrator(journal, policy=_policy(), effect_contracts=_contracts())

    with pytest.raises(JournalError, match="does not match"):
        await safe.select_action(
            case_id,
            source_operation="transfer",
            action=ReconciliationAction.STATUS_CHECK,
            request=OperationRequest(
                operation_id="wrong-target",
                session_id="session-1",
                server_id="server-1",
                kind=OperationKind.CALL_TOOL,
                name="refund_transfer",
                transaction_id=transaction_id,
            ),
        )

    denied = ReconciliationOrchestrator(
        journal, policy=_policy("deny"), effect_contracts=_contracts()
    )
    with pytest.raises(PolicyDeniedError):
        await denied.select_action(
            case_id,
            source_operation="transfer",
            action=ReconciliationAction.STATUS_CHECK,
            request=_request(transaction_id),
        )


@pytest.mark.anyio
async def test_duplicate_resolution_is_rejected_without_a_second_action(journal: TransactionJournal) -> None:
    """Only the first durable reviewer resolution is accepted.

    **Validates: Requirements 7.7**
    """
    _, _, case_id = await _unknown_case(journal)
    reconciliation = ReconciliationOrchestrator(
        journal, policy=_policy(), effect_contracts=_contracts()
    )
    selection = await reconciliation.select_action(
        case_id, source_operation="transfer", action=ReconciliationAction.ABORT
    )
    await reconciliation.resolve_local_action(selection, action_id="action-1", reviewer_id="reviewer-1")

    with pytest.raises(JournalError, match="already resolved"):
        await reconciliation.resolve_local_action(
            selection, action_id="action-2", reviewer_id="reviewer-2"
        )
    with sqlite3.connect(journal.path) as connection:
        assert connection.execute("SELECT count(*) FROM recovery_actions").fetchone() == (1,)


@pytest.mark.anyio
async def test_allowed_new_side_effect_creates_distinct_operation_and_intent(
    journal: TransactionJournal,
) -> None:
    """A permitted status check is durable new work rather than a retry of unknown work.

    **Validates: Requirements 7.6, 7.7, 7.10, 7.11**
    """
    coordinator, transaction_id, case_id = await _unknown_case(journal)
    reconciliation = ReconciliationOrchestrator(
        journal, policy=_policy(), effect_contracts=_contracts()
    )
    selection = await reconciliation.select_action(
        case_id,
        source_operation="transfer",
        action=ReconciliationAction.STATUS_CHECK,
        request=_request(transaction_id),
    )
    assert selection.decision is not None and selection.decision.outcome is DecisionOutcome.ALLOW

    operation = await reconciliation.prepare_new_operation(
        selection,
        coordinator=coordinator,
        intent_id="status-check-intent",
        grant_id="grant-1",
        remaining_calls=8,
        audit_event=_audit(transaction_id, "reconciliation-status-check"),
        action_id="action-1",
        reviewer_id="reviewer-1",
    )

    assert (await coordinator.snapshot(transaction_id)).operations[operation.operation_id].state.value == "intent_recorded"
    resolved = await journal.get_reconciliation_case(case_id)
    assert resolved.original_outcome.status is OutcomeStatus.UNKNOWN
    assert resolved.metadata["resolution"]["next_intent_id"] == "status-check-intent"
    with sqlite3.connect(journal.path) as connection:
        assert connection.execute("SELECT count(*) FROM operation_intents").fetchone() == (2,)
        assert connection.execute(
            "SELECT status FROM operation_outcomes WHERE outcome_id = 'original-outcome'"
        ).fetchone() == ("unknown",)


@pytest.mark.anyio
async def test_new_side_effect_requires_and_consumes_a_fresh_approval(
    journal: TransactionJournal,
) -> None:
    """Current approval policy produces a fresh approval for the new operation only.

    **Validates: Requirements 7.9, 7.10**
    """
    coordinator, transaction_id, case_id = await _unknown_case(journal)
    reconciliation = ReconciliationOrchestrator(
        journal,
        policy=_policy("require_approval"),
        effect_contracts=_contracts(),
    )
    request = _request(transaction_id, "approved-status-check")
    selection = await reconciliation.select_action(
        case_id,
        source_operation="transfer",
        action=ReconciliationAction.STATUS_CHECK,
        request=request,
    )
    assert selection.requires_approval
    binding = ApprovalBinding(
        approval_id="reconciliation-approval",
        transaction_id=transaction_id,
        server_id="server-1",
        operation="call_tool:check_transfer",
        canonical_argument_digest="a" * 64,
        operation_class=OperationClass.READ_ONLY,
        grant_id="grant-1",
        policy_version="policy-v1",
        effect_contract_version="effects-v1",
        configuration_version="config-v1",
        session_risk_digest="b" * 64,
        expires_at=datetime.now(timezone.utc) + timedelta(seconds=5),
    )
    review = ApprovalReviewRequest(
        binding=binding,
        decision_reasons=("policy requires approval",),
        recovery_limitations=("status may still be unavailable",),
    )
    approvals = ApprovalOrchestrator(
        journal, escalation_service=EscalationService(ApprovingHandler())
    )

    await reconciliation.prepare_new_operation(
        selection,
        coordinator=coordinator,
        intent_id="approved-status-intent",
        grant_id="grant-1",
        remaining_calls=8,
        audit_event=_audit(transaction_id, request.operation_id),
        action_id="action-approved",
        reviewer_id="reviewer-1",
        approval_orchestrator=approvals,
        approval_binding=binding,
        approval_review_request=review,
        current_binding=lambda: binding,
    )

    assert (await approvals.snapshot(binding.approval_id)).status.value == "consumed"
    with sqlite3.connect(journal.path) as connection:
        assert connection.execute(
            "SELECT approval_id FROM approvals WHERE approval_id = ?", (binding.approval_id,)
        ).fetchone() == (binding.approval_id,)
        assert connection.execute(
            "SELECT status FROM operation_outcomes WHERE outcome_id = 'original-outcome'"
        ).fetchone() == ("unknown",)


@pytest.mark.anyio
async def test_idempotent_external_resolution_persists_a_stable_retry_key(
    journal: TransactionJournal,
) -> None:
    """A permitted idempotent recovery operation records an opaque stable key.

    **Validates: Requirements 7.10, 13.8, 13.9**
    """
    coordinator, transaction_id, case_id = await _unknown_case(journal)
    contracts = _contracts()
    contracts["refund_transfer"] = EffectContract(
        operation="refund_transfer",
        version="effects-v1",
        operation_class=OperationClass.COMPENSATABLE_EXTERNAL,
        idempotent=True,
    )
    reconciliation = ReconciliationOrchestrator(
        journal, policy=_policy(), effect_contracts=contracts
    )
    request = OperationRequest(
        operation_id="idempotent-refund",
        session_id="session-1",
        server_id="server-1",
        kind=OperationKind.CALL_TOOL,
        name="refund_transfer",
        arguments={"transfer_id": "transfer-1"},
        transaction_id=transaction_id,
    )
    selection = await reconciliation.select_action(
        case_id,
        source_operation="transfer",
        action=ReconciliationAction.COMPENSATE,
        request=request,
    )

    assert selection.idempotency_key is not None
    assert selection.idempotency_key.startswith("sp-")
    await reconciliation.prepare_new_operation(
        selection,
        coordinator=coordinator,
        intent_id="idempotent-refund-intent",
        grant_id="grant-1",
        remaining_calls=8,
        audit_event=_audit(transaction_id, request.operation_id),
        action_id="idempotent-refund-action",
        reviewer_id="reviewer-1",
    )

    with sqlite3.connect(journal.path) as connection:
        metadata_json = connection.execute(
            "SELECT metadata_json FROM operation_intents WHERE intent_id = ?",
            ("idempotent-refund-intent",),
        ).fetchone()
    assert metadata_json is not None
    assert selection.idempotency_key in metadata_json[0]
