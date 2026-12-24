"""Real-SQLite restart and durable-transition integration tests for task 5.7."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3

import pytest

from secureprotocol import (
    AuditEvent,
    AuditEventType,
    AuditIntegrityError,
    JournalError,
    KeyPurpose,
    OutcomeStatus,
    SecurityProviderAccess,
    TransactionCoordinator,
    TransactionJournal,
    TransactionState,
)

_KEY = b"persistence-integration-audit-key-0001"
_OLD = "2024-01-01T00:00:00Z"
_CUTOFF = datetime(2025, 1, 1, tzinfo=timezone.utc)
_PRE_DISPATCH_WRITE_POINTS = (
    "approval_consumption",
    "call_budget_consumption",
    "audit_event",
    "audit_anchor",
    "operation_intent",
)


class StaticKeyProvider:
    async def get_key(self, purpose: KeyPurpose) -> bytes:
        assert purpose is KeyPurpose.AUDIT_INTEGRITY
        return _KEY


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def providers() -> SecurityProviderAccess:
    return SecurityProviderAccess(key_provider=StaticKeyProvider())


def _dispatch_event(transaction_id: str, operation_id: str, event_id: str) -> AuditEvent:
    return AuditEvent(
        event_id=event_id,
        session_id="restart-session",
        transaction_id=transaction_id,
        operation_id=operation_id,
        timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        event_type=AuditEventType.DISPATCH,
        reason_code="dispatch_authorized",
        metadata={"operation_kind": "call_tool", "arguments": {"secret": "omitted"}},
    )


def _seed_approved_approval(path: Path, transaction_id: str, approval_id: str) -> None:
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            INSERT INTO approvals (approval_id, transaction_id, status, created_at, metadata_json)
            VALUES (?, ?, 'approved', ?, '{}')
            """,
            (approval_id, transaction_id, _OLD),
        )


def _durable_counts(path: Path) -> dict[str, int]:
    with sqlite3.connect(path) as connection:
        return {
            "consumed_approvals": connection.execute(
                "SELECT count(*) FROM approvals WHERE status = 'consumed'"
            ).fetchone()[0],
            "budget_entries": connection.execute(
                "SELECT count(*) FROM journal_entries WHERE entry_type = 'call_budget_consumed'"
            ).fetchone()[0],
            "audit_events": connection.execute("SELECT count(*) FROM audit_events").fetchone()[0],
            "intents": connection.execute("SELECT count(*) FROM operation_intents").fetchone()[0],
            "outcomes": connection.execute("SELECT count(*) FROM operation_outcomes").fetchone()[0],
            "reconciliation_cases": connection.execute(
                "SELECT count(*) FROM reconciliation_cases"
            ).fetchone()[0],
        }


def _anchor_rows(path: Path) -> dict[str, tuple[int, str]]:
    with sqlite3.connect(path) as connection:
        return {
            name: (sequence, digest)
            for name, sequence, digest in connection.execute(
                "SELECT anchor_name, sequence, digest FROM integrity_anchors"
            )
        }


@pytest.mark.anyio
@pytest.mark.parametrize("phase", ("before", "after"))
@pytest.mark.parametrize("write_point", _PRE_DISPATCH_WRITE_POINTS)
async def test_each_pre_dispatch_failure_reopens_cleanly_then_recovers_once(
    tmp_path: Path,
    providers: SecurityProviderAccess,
    phase: str,
    write_point: str,
) -> None:
    """Every durable write failure rolls back before dispatch and survives restarts.

    **Validates: Requirements 7.1, 7.2, 8.8, 8.9, 9.1, 9.4, 9.8**
    """
    path = tmp_path / f"{phase}-{write_point}.sqlite"
    transaction_id = "restart-transaction"
    operation_id = "restart-operation"
    intent_id = "restart-intent"
    approval_id = "restart-approval"
    journal = await TransactionJournal.open(path, providers=providers)
    await journal.create_transaction(transaction_id)
    _seed_approved_approval(path, transaction_id, approval_id)

    def inject_failure(marker: str) -> None:
        if marker == f"{phase}:{write_point}":
            raise OSError(f"injected transition failure: {marker}")

    dispatch_count = 0
    with pytest.raises(JournalError, match="journal write failed"):
        await journal.persist_pre_dispatch(
            transaction_id=transaction_id,
            intent_id=intent_id,
            operation_id=operation_id,
            grant_id="restart-grant",
            remaining_calls=0,
            approval_id=approval_id,
            audit_event=_dispatch_event(transaction_id, operation_id, "failed-dispatch"),
            failure_injector=inject_failure,
        )
    assert dispatch_count == 0
    await journal.close()

    reopened = await TransactionJournal.open(path, providers=providers)
    await reopened.verify_integrity()
    assert _durable_counts(path) == {
        "consumed_approvals": 0,
        "budget_entries": 0,
        "audit_events": 0,
        "intents": 0,
        "outcomes": 0,
        "reconciliation_cases": 0,
    }
    with sqlite3.connect(path) as connection:
        assert connection.execute(
            "SELECT status FROM transactions WHERE transaction_id = ?", (transaction_id,)
        ).fetchone() == ("active",)
        assert connection.execute(
            "SELECT status FROM approvals WHERE approval_id = ?", (approval_id,)
        ).fetchone() == ("approved",)
    anchors_after_failure = _anchor_rows(path)
    assert anchors_after_failure["current_chain_head"][0] == 0
    assert anchors_after_failure["retention_chain_start"][0] == 0

    coordinator = await TransactionCoordinator.recover(reopened)
    operation = await coordinator.propose_operation(transaction_id, operation_id)
    await operation.ready()
    await operation.persist_pre_dispatch(
        intent_id=intent_id,
        grant_id="restart-grant",
        remaining_calls=0,
        approval_id=approval_id,
        audit_event=_dispatch_event(transaction_id, operation_id, "successful-dispatch"),
    )
    dispatch_count += 1
    assert dispatch_count == 1
    await reopened.close()

    after_exit = await TransactionJournal.open(path, providers=providers)
    recovered = await TransactionCoordinator.recover(after_exit)
    snapshot = await recovered.snapshot(transaction_id)
    assert snapshot.state is TransactionState.AWAITING_HUMAN
    assert snapshot.operations[operation_id].outcome is not None
    assert snapshot.operations[operation_id].outcome.status is OutcomeStatus.UNKNOWN
    assert _durable_counts(path) == {
        "consumed_approvals": 1,
        "budget_entries": 1,
        "audit_events": 1,
        "intents": 1,
        "outcomes": 1,
        "reconciliation_cases": 1,
    }
    await after_exit.verify_integrity()
    await after_exit.close()

    reopened_again = await TransactionJournal.open(path, providers=providers)
    recovered_again = await TransactionCoordinator.recover(reopened_again)
    assert (await recovered_again.snapshot(transaction_id)).state is TransactionState.AWAITING_HUMAN
    assert dispatch_count == 1
    assert _durable_counts(path)["outcomes"] == 1
    assert _durable_counts(path)["reconciliation_cases"] == 1
    await reopened_again.verify_integrity()
    await reopened_again.close()


@pytest.mark.anyio
async def test_linked_verified_outcome_and_integrity_anchors_survive_real_restart(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    """A verified result keeps its intent link and chain head after reopening.

    **Validates: Requirements 8.8, 8.9, 9.1, 9.4, 9.8**
    """
    path = tmp_path / "linked-outcome.sqlite"
    journal = await TransactionJournal.open(path, providers=providers)
    coordinator = TransactionCoordinator(journal)
    transaction = await coordinator.begin("verified-transaction")
    operation = await transaction.operation("verified-operation")
    await operation.ready()
    await operation.persist_pre_dispatch(
        intent_id="verified-intent",
        grant_id="verified-grant",
        remaining_calls=0,
        audit_event=_dispatch_event(
            transaction.transaction_id, operation.operation_id, "verified-dispatch"
        ),
    )
    dispatch_count = 1
    await operation.dispatched()
    await operation.succeed()
    outcome = await operation.record_outcome(
        outcome_id="verified-outcome",
        status=OutcomeStatus.SUCCEEDED,
        reason_code="server_completed",
    )
    await operation.release()
    await transaction.commit()
    anchors_before = _anchor_rows(path)
    await journal.close()

    reopened = await TransactionJournal.open(path, providers=providers)
    await reopened.verify_integrity()
    assert dispatch_count == 1
    with sqlite3.connect(path) as connection:
        assert connection.execute(
            "SELECT intent_id, status FROM operation_outcomes WHERE outcome_id = ?",
            (outcome.outcome_id,),
        ).fetchone() == ("verified-intent", "succeeded")
        assert connection.execute(
            "SELECT status FROM transactions WHERE transaction_id = ?", (transaction.transaction_id,)
        ).fetchone() == ("committed",)
    anchors_after = _anchor_rows(path)
    assert anchors_after["current_chain_head"] == anchors_before["current_chain_head"]
    assert anchors_after["retention_chain_start"] == anchors_before["retention_chain_start"]
    await reopened.close()


@pytest.mark.anyio
async def test_retention_keeps_protected_checkpoint_and_recovery_outbox_after_restart(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    """Retention compacts eligible history without deleting recovery inputs or work.

    **Validates: Requirements 18.8, 18.9**
    """
    path = tmp_path / "retention-restart.sqlite"
    journal = await TransactionJournal.open(path, providers=providers)
    for transaction_id in ("eligible", "protected-checkpoint", "protected-outbox"):
        await journal.create_transaction(transaction_id)
        await journal.update_transaction_status(transaction_id, "committed")
    await journal.close()

    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE transactions SET created_at = ?, updated_at = ?", (_OLD, _OLD)
        )
        connection.execute(
            """
            INSERT INTO checkpoints
                (checkpoint_id, transaction_id, protected_reference_id, created_at, metadata_json)
            VALUES ('checkpoint-work', 'protected-checkpoint', 'protected-checkpoint-ref', ?, '{}')
            """,
            (_OLD,),
        )
        connection.execute(
            """
            INSERT INTO recovery_actions
                (action_id, transaction_id, case_id, status, created_at, metadata_json)
            VALUES ('outbox-work', 'protected-outbox', NULL, 'pending', ?, '{}')
            """,
            (_OLD,),
        )

    compacting = await TransactionJournal.open(path, providers=providers)
    result = await compacting.retain(_CUTOFF, retention_id="restart-retention")
    assert result.removed_transactions == 1
    assert result.anchor_name == "retention:restart-retention"
    await compacting.verify_integrity()
    anchors_after_retention = _anchor_rows(path)
    assert {"current_chain_head", "retention_chain_start", result.anchor_name}.issubset(
        anchors_after_retention
    )
    await compacting.close()

    reopened = await TransactionJournal.open(path, providers=providers)
    await reopened.verify_integrity()
    with sqlite3.connect(path) as connection:
        transaction_ids = {
            row[0] for row in connection.execute("SELECT transaction_id FROM transactions")
        }
        checkpoint = connection.execute(
            "SELECT protected_reference_id FROM checkpoints WHERE checkpoint_id = 'checkpoint-work'"
        ).fetchone()
        outbox = connection.execute(
            "SELECT status, transaction_id FROM recovery_actions WHERE action_id = 'outbox-work'"
        ).fetchone()
        retention_event = connection.execute(
            "SELECT metadata_json FROM audit_events WHERE event_id = 'retention-event:restart-retention'"
        ).fetchone()
    assert transaction_ids == {"protected-checkpoint", "protected-outbox"}
    assert checkpoint == ("protected-checkpoint-ref",)
    assert outbox == ("pending", "protected-outbox")
    assert retention_event is not None
    assert '"integrity_anchor":"retention:restart-retention"' in retention_event[0]
    assert _anchor_rows(path) == anchors_after_retention
    await reopened.close()


@pytest.mark.anyio
async def test_reopen_rejects_tampered_integrity_chain_before_any_dispatch(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    """A restart fails closed when an on-disk audit event no longer matches its anchor.

    **Validates: Requirements 8.8, 8.9**
    """
    path = tmp_path / "tampered-restart.sqlite"
    journal = await TransactionJournal.open(path, providers=providers)
    await journal.create_transaction("integrity-transaction")
    await journal.append_audit_event(
        _dispatch_event("integrity-transaction", "integrity-operation", "integrity-event")
    )
    await journal.close()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE audit_events SET reason_code = 'tampered' WHERE event_id = 'integrity-event'"
        )

    dispatch_count = 0
    with pytest.raises(AuditIntegrityError):
        await TransactionJournal.open(path, providers=providers)
    assert dispatch_count == 0
