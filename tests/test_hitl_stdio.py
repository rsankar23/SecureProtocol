"""End-to-end HITL workflows against the instrumented local stdio MCP server."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import sys
from typing import Literal

import pytest

from secureprotocol import (
    ApprovalBinding,
    ApprovalDecision,
    ApprovalOrchestrator,
    ApprovalRequiredError,
    ApprovalReviewDecision,
    ApprovalReviewRequest,
    ApprovalStatus,
    AuditEvent,
    AuditEventType,
    DeadlineBudget,
    DeadlineStage,
    DispatchCertainty,
    EffectContract,
    EscalationService,
    KeyPurpose,
    LaunchPolicy,
    LaunchSpec,
    MCPAdapterError,
    MCPRequestCancelledError,
    OperationClass,
    OperationKind,
    OperationRequest,
    OutcomeStatus,
    PolicyEngine,
    ReconciliationAction,
    ReconciliationOrchestrator,
    ReconciliationReviewDecision,
    SecurityProviderAccess,
    StaleApprovalError,
    StdioMCPAdapter,
    TransactionCoordinator,
    TransactionJournal,
    TransactionState,
    TransactionStateError,
)

_KEY = b"hitl-stdio-journal-integrity-key-material-0001"


class StaticKeyProvider:
    async def get_key(self, purpose: KeyPurpose) -> bytes:
        assert purpose is KeyPurpose.AUDIT_INTEGRITY
        return _KEY


class RecordingHandler:
    def __init__(
        self,
        *,
        approval: ApprovalDecision = ApprovalDecision.APPROVE,
        reconciliation_action: str = "mark_complete",
        block_approval: bool = False,
    ) -> None:
        self.approval = approval
        self.reconciliation_action = reconciliation_action
        self.block_approval = block_approval
        self.approval_requests: list[ApprovalReviewRequest] = []
        self.reconciliation_requests: list[object] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def review_approval(self, request: ApprovalReviewRequest) -> ApprovalReviewDecision:
        self.approval_requests.append(request)
        self.started.set()
        if self.block_approval:
            await self.release.wait()
        return ApprovalReviewDecision(
            decision=self.approval,
            reviewer_id="hitl-reviewer",
            reason="reviewed through stdio integration",
        )

    async def review_reconciliation(self, request: object) -> ReconciliationReviewDecision:
        self.reconciliation_requests.append(request)
        return ReconciliationReviewDecision(
            reviewer_id="reconciliation-reviewer",
            action=self.reconciliation_action,
            reason="resolved through stdio integration",
        )


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _providers() -> SecurityProviderAccess:
    return SecurityProviderAccess(key_provider=StaticKeyProvider())


def _adapter(
    tmp_path: Path, *, dispatch_seconds: float = 1.0
) -> tuple[StdioMCPAdapter, Path]:
    fixture = Path(__file__).parent / "fixtures" / "mcp_contract_server.py"
    receipts = tmp_path / "stdio-receipts.txt"
    environment = {"MCP_CONTRACT_RECEIPTS": str(receipts)}
    arguments = (str(fixture),)
    spec = LaunchSpec(
        executable=sys.executable,
        arguments=arguments,
        working_directory=str(tmp_path),
        allowed_environment_names=tuple(environment),
        max_runtime_seconds=10,
        max_message_bytes=1_048_576,
    )
    policy = LaunchPolicy(
        allowed_executables=(sys.executable,),
        allowed_working_directories=(str(tmp_path),),
        allowed_argument_vectors=(arguments,),
    )
    budget = DeadlineBudget(
        total_seconds=dispatch_seconds * 2,
        stage_seconds={
            DeadlineStage.DISPATCH: dispatch_seconds,
            DeadlineStage.RESPONSE: dispatch_seconds,
        },
    )
    return StdioMCPAdapter(spec, policy, budget, environment=environment), receipts


def _receipts(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


async def _wait_for_receipt(path: Path, name: str) -> None:
    for _ in range(100):
        if name in _receipts(path):
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"server did not record {name!r}")


def _binding(
    transaction_id: str,
    approval_id: str,
    *,
    server_id: str,
    operation: str = "call_tool:echo",
) -> ApprovalBinding:
    return ApprovalBinding(
        approval_id=approval_id,
        transaction_id=transaction_id,
        server_id=server_id,
        operation=operation,
        canonical_argument_digest="a" * 64,
        operation_class=OperationClass.IRREVERSIBLE_EXTERNAL,
        grant_id="hitl-grant",
        policy_version="hitl-policy-v1",
        effect_contract_version="hitl-effects-v1",
        configuration_version="hitl-config-v1",
        session_risk_digest="b" * 64,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
    )


def _review(binding: ApprovalBinding) -> ApprovalReviewRequest:
    return ApprovalReviewRequest(
        binding=binding,
        decision_reasons=("irreversible operation requires human approval",),
        recovery_limitations=("the external outcome can become ambiguous",),
    )


def _audit(transaction_id: str, operation_id: str) -> AuditEvent:
    return AuditEvent(
        event_id=f"dispatch-{operation_id}",
        session_id="hitl-stdio-session",
        transaction_id=transaction_id,
        operation_id=operation_id,
        timestamp=datetime.now(timezone.utc),
        event_type=AuditEventType.DISPATCH,
        reason_code="human_approval_consumed",
        metadata={"operation_kind": "call_tool"},
    )


async def _approved_operation(
    journal: TransactionJournal,
    coordinator: TransactionCoordinator,
    adapter: StdioMCPAdapter,
    *,
    transaction_id: str,
    operation_id: str,
    handler: RecordingHandler,
    consume: bool = True,
) -> tuple[ApprovalOrchestrator, ApprovalBinding, object, object]:
    transaction = await coordinator.begin(transaction_id)
    operation = await transaction.operation(operation_id)
    binding = _binding(transaction_id, f"approval-{operation_id}", server_id=adapter.server_identity.digest)
    approvals = ApprovalOrchestrator(journal, escalation_service=EscalationService(handler))
    await approvals.request_and_persist(binding=binding, review_request=_review(binding), operation=operation)
    if consume:
        await approvals.consume_in_pre_dispatch(
            binding=binding,
            operation=operation,
            current_binding=lambda: binding,
            intent_id=f"intent-{operation_id}",
            grant_id="hitl-grant",
            remaining_calls=9,
            audit_event=_audit(transaction_id, operation_id),
        )
    return approvals, binding, transaction, operation


@pytest.mark.anyio
async def test_approved_stdio_dispatch_is_single_use_and_audited(tmp_path: Path) -> None:
    """One approved request permits exactly one live stdio dispatch.

    **Validates: Requirements 6.3, 6.8**
    """
    journal = await TransactionJournal.open(tmp_path / "approved.sqlite", providers=_providers())
    adapter, receipts = _adapter(tmp_path)
    handler = RecordingHandler()
    try:
        async with adapter:
            coordinator = TransactionCoordinator(journal)
            approvals, binding, transaction, operation = await _approved_operation(
                journal, coordinator, adapter, transaction_id="approved-tx", operation_id="echo", handler=handler
            )
            await approvals.mark_dispatched(binding.approval_id)
            result = await adapter.call_tool("echo", {"value": "approved"}, operation_id="echo")
            await operation.dispatched()  # type: ignore[union-attr]
            await operation.succeed()  # type: ignore[union-attr]
            await operation.record_outcome(  # type: ignore[union-attr]
                outcome_id="outcome-echo", status=OutcomeStatus.SUCCEEDED, reason_code="server_completed"
            )
            await operation.release()  # type: ignore[union-attr]
            assert result.content[0].data["text"] == "echo:approved"

            with pytest.raises(TransactionStateError, match="only approved approval can be consumed"):
                await approvals.consume_in_pre_dispatch(
                    binding=binding,
                    operation=operation,  # type: ignore[arg-type]
                    current_binding=lambda: binding,
                    intent_id="reused-intent",
                    grant_id="hitl-grant",
                    remaining_calls=8,
                    audit_event=_audit("approved-tx", "echo"),
                )
            assert await transaction.commit() is TransactionState.COMMITTED  # type: ignore[union-attr]

        assert _receipts(receipts) == ["echo"]
        assert len(handler.approval_requests) == 1
        assert (await approvals.snapshot(binding.approval_id)).status is ApprovalStatus.CONSUMED
        events = await journal.audit_events()
        assert [(event.event_type, event.reason_code) for event in events] == [
            (AuditEventType.DISPATCH, "human_approval_consumed")
        ]
        with sqlite3.connect(journal.path) as connection:
            assert connection.execute("SELECT status FROM approvals").fetchone() == ("consumed",)
            assert connection.execute("SELECT count(*) FROM operation_intents").fetchone() == (1,)
    finally:
        await journal.close()


@pytest.mark.anyio
async def test_stale_missing_and_waiting_approval_keep_stdio_and_locks_responsive(tmp_path: Path) -> None:
    """Invalid approval paths do not contact the server or starve unrelated work.

    **Validates: Requirements 6.5, 6.8**
    """
    journal = await TransactionJournal.open(tmp_path / "blocked.sqlite", providers=_providers())
    adapter, receipts = _adapter(tmp_path)
    try:
        async with adapter:
            coordinator = TransactionCoordinator(journal)
            stale_handler = RecordingHandler()
            approvals, binding, _, operation = await _approved_operation(
                journal, coordinator, adapter, transaction_id="stale-tx", operation_id="stale-echo", handler=stale_handler, consume=False
            )
            with pytest.raises(StaleApprovalError):
                await approvals.consume_in_pre_dispatch(
                    binding=binding,
                    operation=operation,  # type: ignore[arg-type]
                    current_binding=lambda: replace(binding, canonical_argument_digest="c" * 64),
                    intent_id="stale-intent",
                    grant_id="hitl-grant",
                    remaining_calls=9,
                    audit_event=_audit("stale-tx", "stale-echo"),
                )
            assert (await approvals.snapshot(binding.approval_id)).status is ApprovalStatus.VOIDED

            missing_transaction = await coordinator.begin("missing-tx")
            missing_operation = await missing_transaction.operation("missing-echo")
            missing_binding = _binding(
                "missing-tx", "missing-handler", server_id=adapter.server_identity.digest
            )
            with pytest.raises(ApprovalRequiredError, match="no escalation handler"):
                await ApprovalOrchestrator(journal, escalation_service=None).request_and_persist(
                    binding=missing_binding,
                    review_request=_review(missing_binding),
                    operation=missing_operation,
                )

            waiting_transaction = await coordinator.begin("waiting-tx")
            waiting_operation = await waiting_transaction.operation("waiting-echo")
            waiting_binding = _binding(
                "waiting-tx", "waiting-handler", server_id=adapter.server_identity.digest
            )
            waiting_handler = RecordingHandler(block_approval=True)
            waiting = asyncio.create_task(
                ApprovalOrchestrator(journal, escalation_service=EscalationService(waiting_handler)).request_and_persist(
                    binding=waiting_binding,
                    review_request=_review(waiting_binding),
                    operation=waiting_operation,
                )
            )
            await asyncio.wait_for(waiting_handler.started.wait(), timeout=0.5)
            assert (await asyncio.wait_for(waiting_transaction.snapshot(), timeout=0.1)).state is TransactionState.AWAITING_HUMAN
            independent = await asyncio.wait_for(coordinator.begin("independent-tx"), timeout=0.1)
            assert (await independent.snapshot()).state is TransactionState.ACTIVE
            await asyncio.wait_for(adapter.list_tools(), timeout=0.5)
            waiting_handler.release.set()
            assert (await waiting).status is ApprovalStatus.APPROVED

        assert _receipts(receipts) == []
        with sqlite3.connect(journal.path) as connection:
            assert connection.execute("SELECT status FROM approvals WHERE approval_id = 'approval-stale-echo'").fetchone() == ("voided",)
            assert connection.execute("SELECT status FROM approvals WHERE approval_id = 'missing-handler'").fetchone() == ("pending",)
            assert connection.execute("SELECT count(*) FROM operation_intents").fetchone() == (0,)
    finally:
        await journal.close()


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ("timeout", "cancellation"))
async def test_post_dispatch_timeout_and_cancellation_stay_unknown_across_restart(
    tmp_path: Path, mode: Literal["timeout", "cancellation"]
) -> None:
    """A received slow stdio call becomes durable ambiguity, never a retry.

    **Validates: Requirements 7.1, 7.2, 7.4, 7.6**
    """
    path = tmp_path / f"{mode}.sqlite"
    journal = await TransactionJournal.open(path, providers=_providers())
    adapter, receipts = _adapter(tmp_path)
    handler = RecordingHandler()
    approval_id = f"approval-{mode}"
    try:
        async with adapter:
            coordinator = TransactionCoordinator(journal)
            approvals, binding, _, operation = await _approved_operation(
                journal, coordinator, adapter, transaction_id=f"{mode}-tx", operation_id=mode, handler=handler
            )
            assert binding.approval_id == approval_id
            if mode == "timeout":
                deadline = DeadlineBudget(
                    total_seconds=0.16,
                    stage_seconds={DeadlineStage.DISPATCH: 0.08, DeadlineStage.RESPONSE: 0.08},
                )
                with pytest.raises(MCPAdapterError) as captured:
                    await adapter.call_tool(
                        "slow", {"delay_seconds": 1}, operation_id=mode, deadline_budget=deadline
                    )
                assert captured.value.dispatch_certainty is DispatchCertainty.MAY_HAVE_DISPATCHED
            else:
                call = asyncio.create_task(adapter.call_tool("slow", {"delay_seconds": 1}, operation_id=mode))
                await _wait_for_receipt(receipts, "slow")
                call.cancel()
                with pytest.raises(MCPRequestCancelledError) as captured:
                    await call
                assert captured.value.dispatch_certainty is DispatchCertainty.MAY_HAVE_DISPATCHED
            await operation.classify_cancellation(  # type: ignore[union-attr]
                outcome_id=f"outcome-{mode}",
                dispatch_proven_not_started=False,
                reason_code=f"{mode}_after_dispatch",
                reconciliation_case_id=f"case-{mode}",
            )
            assert (await approvals.mark_unknown(binding.approval_id)).dispatch_status.value == "unknown"
            assert (await coordinator.snapshot(f"{mode}-tx")).state is TransactionState.AWAITING_HUMAN

        assert _receipts(receipts) == ["slow"]
        assert (await approvals.snapshot(binding.approval_id)).status is ApprovalStatus.CONSUMED
        await journal.close()
        reopened = await TransactionJournal.open(path, providers=_providers())
        recovered = await TransactionCoordinator.recover(reopened)
        snapshot = await recovered.snapshot(f"{mode}-tx")
        assert snapshot.state is TransactionState.AWAITING_HUMAN
        assert snapshot.operations[mode].outcome is not None
        assert snapshot.operations[mode].outcome.status is OutcomeStatus.UNKNOWN
        assert (await reopened.get_reconciliation_case(f"case-{mode}")).status == "pending"
        with sqlite3.connect(path) as connection:
            assert connection.execute("SELECT count(*) FROM operation_intents").fetchone() == (1,)
            assert connection.execute("SELECT count(*) FROM operation_outcomes").fetchone() == (1,)
            assert connection.execute("SELECT count(*) FROM audit_events").fetchone() == (1,)
        await reopened.close()
    finally:
        if not journal.path.exists():
            return
        try:
            await journal.close()
        except Exception:
            pass


@pytest.mark.anyio
async def test_human_reconciliation_preserves_ambiguous_stdio_outcome_and_commits_resolution(
    tmp_path: Path,
) -> None:
    """A reviewer resolves a lost stdio response without rewriting or replaying it.

    **Validates: Requirements 7.4, 7.6, 7.7, 7.10**
    """
    journal = await TransactionJournal.open(tmp_path / "reconcile.sqlite", providers=_providers())
    adapter, receipts = _adapter(tmp_path)
    handler = RecordingHandler(reconciliation_action="mark_complete")
    try:
        async with adapter:
            coordinator = TransactionCoordinator(journal)
            approvals, binding, transaction, operation = await _approved_operation(
                journal, coordinator, adapter, transaction_id="reconcile-tx", operation_id="disconnect", handler=handler
            )
            with pytest.raises(MCPAdapterError) as captured:
                await adapter.call_tool("disconnect", operation_id="disconnect")
            assert captured.value.dispatch_certainty is DispatchCertainty.MAY_HAVE_DISPATCHED
            await operation.classify_cancellation(  # type: ignore[union-attr]
                outcome_id="disconnect-outcome",
                dispatch_proven_not_started=False,
                reason_code="response_lost",
                reconciliation_case_id="disconnect-case",
            )
            await approvals.mark_unknown(binding.approval_id)

        contracts = {
            "disconnect": EffectContract(
                operation="disconnect",
                version="effects-v1",
                operation_class=OperationClass.IRREVERSIBLE_EXTERNAL,
                requires_approval=True,
            )
        }
        reconciliation = ReconciliationOrchestrator(
            journal,
            policy=PolicyEngine({"version": "policy-v1", "rules": []}),
            effect_contracts=contracts,
            escalation_service=EscalationService(handler),
        )
        case, action, reviewer_id = await reconciliation.review(
            "disconnect-case", source_operation="disconnect", summary="stdio response was lost"
        )
        assert action == ReconciliationAction.MARK_COMPLETE.value
        selection = await reconciliation.select_action(
            case.case_id, source_operation="disconnect", action=action
        )
        resolved = await reconciliation.resolve_local_action(
            selection, action_id="human-resolution", reviewer_id=reviewer_id or "missing"
        )
        await coordinator.resolve_pending("reconcile-tx", "reconciliation:disconnect")
        assert await transaction.commit() is TransactionState.COMMITTED  # type: ignore[union-attr]

        assert _receipts(receipts) == ["disconnect"]
        assert len(handler.approval_requests) == 1
        assert len(handler.reconciliation_requests) == 1
        assert resolved.status == "resolved"
        assert resolved.original_outcome.status is OutcomeStatus.UNKNOWN
        assert (await journal.get_reconciliation_case("disconnect-case")).original_outcome.status is OutcomeStatus.UNKNOWN
        with sqlite3.connect(journal.path) as connection:
            assert connection.execute("SELECT status FROM operation_outcomes").fetchone() == ("unknown",)
            assert connection.execute("SELECT status FROM reconciliation_cases").fetchone() == ("resolved",)
            assert connection.execute("SELECT status FROM recovery_actions").fetchone() == ("completed",)
    finally:
        await journal.close()
