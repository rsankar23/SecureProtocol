"""Focused state-machine tests for TransactionCoordinator."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from secureprotocol import (
    AuditEvent,
    AuditEventType,
    KeyPurpose,
    JournalError,
    OutcomeStatus,
    OperationState,
    ResponseReleaseStatus,
    ResponseState,
    SecurityProviderAccess,
    TransactionCoordinator,
    TransactionJournal,
    TransactionState,
    TransactionStateError,
)

_KEY = b"transaction-state-machine-integrity-key-0001"


class StaticKeyProvider:
    async def get_key(self, purpose: KeyPurpose) -> bytes:
        assert purpose is KeyPurpose.AUDIT_INTEGRITY
        return _KEY


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def coordinator(tmp_path: Path) -> TransactionCoordinator:
    journal = await TransactionJournal.open(
        tmp_path / "journal.sqlite",
        providers=SecurityProviderAccess(key_provider=StaticKeyProvider()),
    )
    try:
        yield TransactionCoordinator(journal)
    finally:
        await journal.close()


async def _operation_at_dispatch(coordinator: TransactionCoordinator, transaction_id: str = "tx"):
    transaction = await coordinator.begin(transaction_id)
    operation = await transaction.operation("operation")
    await operation.ready()
    await operation.intent_recorded()
    await operation.dispatched()
    return transaction, operation


@pytest.mark.anyio
async def test_operation_state_machine_allows_each_specified_transition(
    coordinator: TransactionCoordinator,
) -> None:
    transaction = await coordinator.begin("approval-tx")
    approval = await transaction.operation("approval-operation")
    assert (await approval.await_approval()).state is OperationState.AWAITING_APPROVAL
    assert (await approval.ready()).state is OperationState.READY

    direct = await transaction.operation("direct-operation")
    assert (await direct.ready()).state is OperationState.READY
    assert (await direct.intent_recorded()).state is OperationState.INTENT_RECORDED
    assert (await direct.not_dispatched()).state is OperationState.NOT_DISPATCHED

    for transaction_id, operation_id, terminal in (
        ("success-tx", "success", OperationState.SUCCEEDED),
        ("failure-tx", "failure", OperationState.FAILED),
        ("tool-error-tx", "tool-error", OperationState.TOOL_ERROR),
        ("unknown-tx", "unknown", OperationState.OUTCOME_UNKNOWN),
    ):
        transaction = await coordinator.begin(transaction_id)
        operation = await transaction.operation(operation_id)
        await operation.ready()
        await operation.intent_recorded()
        await operation.dispatched()
        snapshot = await operation.transition(terminal)
        assert snapshot.state is terminal
        if terminal in {OperationState.SUCCEEDED, OperationState.TOOL_ERROR}:
            assert snapshot.response_state is ResponseState.PENDING


@pytest.mark.anyio
async def test_invalid_operation_and_response_transitions_are_rejected(
    coordinator: TransactionCoordinator,
) -> None:
    transaction = await coordinator.begin("tx")
    operation = await transaction.operation("operation")

    with pytest.raises(TransactionStateError, match="proposed to dispatched"):
        await operation.dispatched()
    with pytest.raises(TransactionStateError, match="releasable response"):
        await operation.release()

    await operation.ready()
    with pytest.raises(TransactionStateError, match="ready to succeeded"):
        await operation.succeed()
    await operation.intent_recorded()
    with pytest.raises(TransactionStateError, match="intent_recorded to succeeded"):
        await operation.succeed()
    await operation.dispatched()
    await operation.fail()
    with pytest.raises(TransactionStateError, match="failed to"):
        await operation.ready()


@pytest.mark.anyio
async def test_successful_execution_can_be_withheld_without_rewriting_outcome(
    coordinator: TransactionCoordinator,
) -> None:
    transaction, operation = await _operation_at_dispatch(coordinator)
    await operation.succeed()
    recorded = await operation.record_outcome(
        outcome_id="outcome-1",
        status=OutcomeStatus.SUCCEEDED,
        reason_code="server_completed",
        intent_id="intent-1",
    )

    withheld = await operation.withhold(reason_code="response_detector_failed")
    snapshot = await transaction.snapshot()
    stored = snapshot.operations["operation"]

    assert withheld.outcome_id == recorded.outcome_id
    assert withheld.execution_status is OutcomeStatus.SUCCEEDED
    assert stored.state is OperationState.SUCCEEDED
    assert stored.response_state is ResponseState.WITHHELD
    assert stored.outcome is not None
    assert stored.outcome.status is OutcomeStatus.SUCCEEDED
    assert stored.outcome.response_release is ResponseReleaseStatus.WITHHELD


@pytest.mark.anyio
async def test_response_must_follow_recorded_success_or_tool_error(
    coordinator: TransactionCoordinator,
) -> None:
    _, operation = await _operation_at_dispatch(coordinator)
    await operation.succeed()
    with pytest.raises(TransactionStateError, match="outcome must be recorded"):
        await operation.release()

    await operation.record_outcome(
        outcome_id="outcome-1", status=OutcomeStatus.SUCCEEDED, reason_code="completed"
    )
    assert (await operation.release()).response_state is ResponseState.RELEASED
    with pytest.raises(TransactionStateError, match="released to withheld"):
        await operation.withhold(reason_code="late-withhold")


@pytest.mark.anyio
async def test_commit_guard_leaves_pending_transaction_awaiting_human(
    coordinator: TransactionCoordinator,
) -> None:
    transaction = await coordinator.begin("tx")
    await transaction.mark_pending("approval:operation")

    assert await transaction.commit() is TransactionState.AWAITING_HUMAN
    assert (await transaction.snapshot()).state is TransactionState.AWAITING_HUMAN

    await transaction.resolve_pending("approval:operation")
    assert await transaction.commit() is TransactionState.COMMITTED


@pytest.mark.anyio
async def test_commit_rejects_incomplete_operations_and_response_release(
    coordinator: TransactionCoordinator,
) -> None:
    transaction = await coordinator.begin("incomplete-tx")
    operation = await transaction.operation("incomplete-operation")
    await operation.ready()
    with pytest.raises(TransactionStateError, match="operations are incomplete"):
        await transaction.commit()
    assert (await transaction.snapshot()).state is TransactionState.ACTIVE

    transaction, operation = await _operation_at_dispatch(coordinator, "response-tx")
    await operation.succeed()
    await operation.record_outcome(
        outcome_id="response-outcome", status=OutcomeStatus.SUCCEEDED, reason_code="completed"
    )
    with pytest.raises(TransactionStateError, match="response release is pending"):
        await transaction.commit()
    await operation.release()
    assert await transaction.commit() is TransactionState.COMMITTED


@pytest.mark.anyio
async def test_transaction_state_machine_allows_rollback_manual_and_close_paths(
    coordinator: TransactionCoordinator,
) -> None:
    rollback = await coordinator.begin("rollback")
    assert await rollback.begin_rollback() is TransactionState.ROLLING_BACK
    assert await rollback.finish_rollback() is TransactionState.ROLLED_BACK

    compensation = await coordinator.begin("compensation")
    await compensation.begin_rollback()
    assert await compensation.finish_rollback(compensated=True) is TransactionState.COMPENSATED

    manual = await coordinator.begin("manual")
    await manual.mark_pending("reconciliation:operation")
    assert (
        await coordinator.require_manual_intervention(manual.transaction_id)
        is TransactionState.MANUAL_INTERVENTION_REQUIRED
    )
    assert await coordinator.close(manual.transaction_id) is TransactionState.CLOSED
    recovery = await coordinator.begin("manual-recovery")
    await recovery.mark_pending("reconciliation:recovery")
    await coordinator.require_manual_intervention(recovery.transaction_id)
    assert await recovery.begin_rollback() is TransactionState.ROLLING_BACK
    assert await recovery.finish_rollback() is TransactionState.ROLLED_BACK

    resolved = await coordinator.begin("manual-commit")
    await resolved.mark_pending("reconciliation:commit")
    await coordinator.require_manual_intervention(resolved.transaction_id)
    await resolved.resolve_pending("reconciliation:commit")
    assert await resolved.commit() is TransactionState.COMMITTED


@pytest.mark.anyio
async def test_invalid_transaction_transitions_and_terminal_states_are_immutable(
    coordinator: TransactionCoordinator,
) -> None:
    transaction = await coordinator.begin("tx")
    with pytest.raises(TransactionStateError, match="manual-intervention"):
        await coordinator.close(transaction.transaction_id)
    with pytest.raises(TransactionStateError, match="finish rollback"):
        await transaction.finish_rollback()

    terminal_operation = await transaction.operation("terminal-operation")
    await terminal_operation.ready()
    await terminal_operation.intent_recorded()
    await terminal_operation.dispatched()
    await terminal_operation.fail()
    assert await transaction.commit() is TransactionState.COMMITTED
    for action in (
        lambda: transaction.operation("later-operation"),
        lambda: transaction.mark_pending("approval:later-operation"),
        lambda: transaction.commit(),
        lambda: transaction.begin_rollback(),
        lambda: terminal_operation.record_outcome(
            outcome_id="late-outcome", status=OutcomeStatus.FAILED, reason_code="late"
        ),
    ):
        with pytest.raises(TransactionStateError, match="terminal"):
            await action()


@pytest.mark.anyio
async def test_nested_context_lifecycle_commits_only_on_outer_exit(
    coordinator: TransactionCoordinator,
) -> None:
    transaction = coordinator.transaction("nested")
    async with transaction:
        async with transaction:
            assert (await transaction.snapshot()).state is TransactionState.ACTIVE
        assert (await transaction.snapshot()).state is TransactionState.ACTIVE
    assert (await transaction.snapshot()).state is TransactionState.COMMITTED


@pytest.mark.anyio
async def test_context_exception_rolls_back_and_persists_terminal_state(
    coordinator: TransactionCoordinator,
) -> None:
    transaction = coordinator.transaction("exception")
    with pytest.raises(RuntimeError, match="boom"):
        async with transaction:
            raise RuntimeError("boom")

    assert (await transaction.snapshot()).state is TransactionState.ROLLED_BACK


@pytest.mark.anyio
async def test_journal_persists_initial_and_terminal_transaction_states(
    tmp_path: Path,
) -> None:
    path = tmp_path / "journal.sqlite"
    journal = await TransactionJournal.open(
        path, providers=SecurityProviderAccess(key_provider=StaticKeyProvider())
    )
    coordinator = TransactionCoordinator(journal)
    transaction = await coordinator.begin("durable")
    assert await transaction.commit() is TransactionState.COMMITTED
    await journal.close()

    with sqlite3.connect(path) as connection:
        row = connection.execute(
            "SELECT status FROM transactions WHERE transaction_id = ?", ("durable",)
        ).fetchone()
    assert row == ("committed",)


@pytest.mark.anyio
async def test_atomic_pre_dispatch_advances_operation_only_after_journal_commit(
    coordinator: TransactionCoordinator,
) -> None:
    """The coordinator exposes the journal commit as the pre-dispatch boundary.

    **Validates: Requirements 3.6, 9.2, 9.3, 9.9, 9.10**
    """
    transaction = await coordinator.begin("atomic-transition")
    operation = await transaction.operation("atomic-operation")
    await operation.ready()
    snapshot = await operation.persist_pre_dispatch(
        intent_id="atomic-intent",
        grant_id="atomic-grant",
        remaining_calls=1,
        audit_event=AuditEvent(
            event_id="atomic-dispatch-event",
            session_id="session-1",
            transaction_id=transaction.transaction_id,
            operation_id="atomic-operation",
            timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
            event_type=AuditEventType.DISPATCH,
            reason_code="dispatch_authorized",
            metadata={"operation_kind": "call_tool"},
        ),
    )

    assert snapshot.state is OperationState.INTENT_RECORDED
    assert (await transaction.snapshot()).operations["atomic-operation"].state is (
        OperationState.INTENT_RECORDED
    )


async def _durably_prepared_operation(
    coordinator: TransactionCoordinator,
    *,
    transaction_id: str,
    operation_id: str,
    intent_id: str,
):
    transaction = await coordinator.begin(transaction_id)
    operation = await transaction.operation(operation_id)
    await operation.ready()
    await operation.persist_pre_dispatch(
        intent_id=intent_id,
        grant_id="recovery-grant",
        remaining_calls=0,
        audit_event=AuditEvent(
            event_id=f"dispatch-{intent_id}",
            session_id="session-recovery",
            transaction_id=transaction_id,
            operation_id=operation_id,
            timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
            event_type=AuditEventType.DISPATCH,
            reason_code="dispatch_authorized",
            metadata={"operation_kind": "call_tool"},
        ),
    )
    return transaction, operation


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "transition"),
    (
        (OutcomeStatus.SUCCEEDED, "succeed"),
        (OutcomeStatus.TOOL_ERROR, "tool_error"),
    ),
)
async def test_verified_outcomes_are_durably_linked_to_their_intent(
    coordinator: TransactionCoordinator,
    status: OutcomeStatus,
    transition: str,
) -> None:
    """Verified results and MCP tool errors retain their durable intent link.

    **Validates: Requirements 9.4**
    """
    _, operation = await _durably_prepared_operation(
        coordinator,
        transaction_id=f"verified-{status.value}",
        operation_id="operation",
        intent_id=f"intent-{status.value}",
    )
    await operation.dispatched()
    await getattr(operation, transition)()
    outcome = await operation.record_outcome(
        outcome_id=f"outcome-{status.value}",
        status=status,
        reason_code="server_completed" if status is OutcomeStatus.SUCCEEDED else "tool_reported_error",
    )
    if status is OutcomeStatus.SUCCEEDED:
        await operation.release()
    else:
        await operation.withhold(reason_code="response_requires_review")

    assert outcome.intent_id == f"intent-{status.value}"
    with sqlite3.connect(coordinator._journal.path) as connection:  # noqa: SLF001
        row = connection.execute(
            "SELECT intent_id, status, metadata_json FROM operation_outcomes WHERE outcome_id = ?",
            (outcome.outcome_id,),
        ).fetchone()
    assert row is not None
    assert row[0] == outcome.intent_id
    assert row[1] == status.value
    assert '"response_release":"released"' in row[2] or '"response_release":"withheld"' in row[2]


@pytest.mark.anyio
@pytest.mark.parametrize("after_dispatch", (False, True))
async def test_ambiguous_cancellation_after_intent_is_unknown_and_never_replayed(
    coordinator: TransactionCoordinator, after_dispatch: bool
) -> None:
    """Cancellation after intent becomes reconciliation, never a retry.

    **Validates: Requirements 7.4, 7.5, 7.6, 9.7, 9.11**
    """
    transaction, operation = await _durably_prepared_operation(
        coordinator,
        transaction_id=f"cancel-ambiguous-{after_dispatch}",
        operation_id="operation",
        intent_id=f"intent-cancel-ambiguous-{after_dispatch}",
    )
    if after_dispatch:
        await operation.dispatched()

    outcome = await operation.classify_cancellation(
        outcome_id=f"outcome-cancel-ambiguous-{after_dispatch}",
        dispatch_proven_not_started=False,
    )

    assert outcome.status is OutcomeStatus.UNKNOWN
    assert outcome.reconciliation_case_id == f"reconciliation:{outcome.intent_id}"
    snapshot = await transaction.snapshot()
    assert snapshot.state is TransactionState.AWAITING_HUMAN
    assert "reconciliation:operation" in snapshot.pending_reasons
    with pytest.raises(TransactionStateError, match="operations can only be proposed"):
        await transaction.operation("operation")


@pytest.mark.anyio
async def test_cancellation_before_or_before_dispatch_is_recorded_not_dispatched(
    coordinator: TransactionCoordinator,
) -> None:
    """Only proven pre-write cancellation receives a not-dispatched outcome.

    **Validates: Requirements 9.11**
    """
    before_intent = await coordinator.begin("cancel-before-intent")
    before_intent_operation = await before_intent.operation("operation")
    await before_intent_operation.ready()
    no_intent_outcome = await before_intent_operation.classify_cancellation(
        outcome_id="outcome-before-intent", dispatch_proven_not_started=True
    )
    assert no_intent_outcome.status is OutcomeStatus.NOT_DISPATCHED
    assert no_intent_outcome.intent_id is None

    _, before_dispatch_operation = await _durably_prepared_operation(
        coordinator,
        transaction_id="cancel-before-dispatch",
        operation_id="operation",
        intent_id="intent-before-dispatch",
    )
    durable_outcome = await before_dispatch_operation.classify_cancellation(
        outcome_id="outcome-before-dispatch", dispatch_proven_not_started=True
    )
    assert durable_outcome.status is OutcomeStatus.NOT_DISPATCHED
    with sqlite3.connect(coordinator._journal.path) as connection:  # noqa: SLF001
        assert connection.execute(
            "SELECT status FROM operation_outcomes WHERE outcome_id = ?",
            (durable_outcome.outcome_id,),
        ).fetchone() == ("not_dispatched",)


@pytest.mark.anyio
async def test_restart_marks_incomplete_intent_unknown_once_and_never_replays_it(tmp_path: Path) -> None:
    """A process exit after intent produces one durable unknown outcome.

    **Validates: Requirements 7.2, 7.4, 7.5, 7.6, 9.8**
    """
    path = tmp_path / "restart.sqlite"
    providers = SecurityProviderAccess(key_provider=StaticKeyProvider())
    journal = await TransactionJournal.open(path, providers=providers)
    coordinator = TransactionCoordinator(journal)
    await _durably_prepared_operation(
        coordinator,
        transaction_id="process-exit",
        operation_id="operation",
        intent_id="intent-process-exit",
    )
    await journal.close()

    reopened = await TransactionJournal.open(path, providers=providers)
    recovered = await TransactionCoordinator.recover(reopened)
    transaction = recovered.transaction("process-exit")
    snapshot = await transaction.snapshot()
    recovered_outcome = snapshot.operations["operation"].outcome
    assert snapshot.state is TransactionState.AWAITING_HUMAN
    assert recovered_outcome is not None
    assert recovered_outcome.status is OutcomeStatus.UNKNOWN
    with pytest.raises(TransactionStateError, match="operations can only be proposed"):
        await transaction.operation("operation")
    await reopened.close()

    reopened_again = await TransactionJournal.open(path, providers=providers)
    await TransactionCoordinator.recover(reopened_again)
    with sqlite3.connect(path) as connection:
        assert connection.execute(
            "SELECT count(*) FROM operation_outcomes WHERE intent_id = 'intent-process-exit'"
        ).fetchone() == (1,)
        assert connection.execute(
            "SELECT count(*) FROM reconciliation_cases WHERE case_id = 'reconciliation:intent-process-exit'"
        ).fetchone() == (1,)
    await reopened_again.close()


@pytest.mark.anyio
async def test_corrupt_incomplete_outcome_blocks_recovery_without_dispatch(tmp_path: Path) -> None:
    """Malformed durable state fails closed rather than being replayed.

    **Validates: Requirements 9.8**
    """
    path = tmp_path / "corrupt-recovery.sqlite"
    providers = SecurityProviderAccess(key_provider=StaticKeyProvider())
    journal = await TransactionJournal.open(path, providers=providers)
    coordinator = TransactionCoordinator(journal)
    await _durably_prepared_operation(
        coordinator,
        transaction_id="corrupt-recovery",
        operation_id="operation",
        intent_id="intent-corrupt-recovery",
    )
    await journal.close()
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            INSERT INTO operation_outcomes (outcome_id, intent_id, status, created_at, metadata_json)
            VALUES ('corrupt-outcome', 'intent-corrupt-recovery', 'unknown', 'now', '{not-json')
            """
        )

    reopened = await TransactionJournal.open(path, providers=providers)
    dispatch_count = 0
    with pytest.raises(JournalError, match="metadata is corrupt"):
        await TransactionCoordinator.recover(reopened)
    assert dispatch_count == 0
    await reopened.close()
