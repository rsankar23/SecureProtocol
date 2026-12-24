"""End-to-end durable Agent-state recovery tests for task 7.4."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3

import pytest

from secureprotocol import (
    AuditEvent,
    AuditEventType,
    InMemoryStateAdapter,
    JournalError,
    KeyPurpose,
    OutcomeStatus,
    ProtectedDataKind,
    ProtectedDataReference,
    RecoveryRequiredError,
    SecurityProviderAccess,
    StateVersionConflictError,
    TransactionCoordinator,
    TransactionJournal,
    TransactionState,
    TransactionStateError,
)

_KEY = b"agent-state-recovery-integration-key-0001"


class StaticKeyProvider:
    async def get_key(self, purpose: KeyPurpose) -> bytes:
        assert purpose is KeyPurpose.AUDIT_INTEGRITY
        return _KEY


class MemoryProtectedStorage:
    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}
        self.references: list[ProtectedDataReference] = []

    async def store(
        self,
        data: bytes,
        *,
        kind: ProtectedDataKind,
        retention_until: datetime | None = None,
    ) -> ProtectedDataReference:
        reference = ProtectedDataReference(
            reference_id=f"checkpoint-ref-{len(self.references)}",
            kind=kind,
            retention_until=retention_until,
        )
        self.values[reference.reference_id] = bytes(data)
        self.references.append(reference)
        return reference

    async def retrieve(self, reference: ProtectedDataReference) -> bytes:
        return self.values[reference.reference_id]

    async def delete(self, reference: ProtectedDataReference) -> None:
        del self.values[reference.reference_id]


class FailingProtectedStorage:
    async def store(
        self,
        data: bytes,
        *,
        kind: ProtectedDataKind,
        retention_until: datetime | None = None,
    ) -> ProtectedDataReference:
        raise RuntimeError("protected storage unavailable")

    async def retrieve(self, reference: ProtectedDataReference) -> bytes:
        raise RuntimeError("protected storage unavailable")

    async def delete(self, reference: ProtectedDataReference) -> None:
        raise RuntimeError("protected storage unavailable")


class FakeExternalDispatcher:
    """Records a side effect only after its durable intent exists."""

    def __init__(self) -> None:
        self.count = 0

    async def dispatch(self) -> None:
        self.count += 1


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _providers(storage: MemoryProtectedStorage | FailingProtectedStorage | None = None) -> SecurityProviderAccess:
    return SecurityProviderAccess(key_provider=StaticKeyProvider(), protected_storage=storage)


def _audit_event(transaction_id: str, operation_id: str) -> AuditEvent:
    return AuditEvent(
        event_id=f"dispatch-event:{operation_id}",
        session_id="agent-state-recovery-session",
        transaction_id=transaction_id,
        operation_id=operation_id,
        timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
        event_type=AuditEventType.DISPATCH,
        reason_code="dispatch_authorized",
        metadata={"operation_kind": "call_tool"},
    )


@pytest.mark.anyio
async def test_commit_preserves_durable_protected_checkpoint_and_restores_it_after_restart(
    tmp_path: Path,
) -> None:
    """A committed stateful transaction retains an opaque, restart-readable checkpoint.

    **Validates: Requirements 10.1, 10.6**
    """
    path = tmp_path / "committed-state.sqlite"
    protected_storage = MemoryProtectedStorage()
    providers = _providers(protected_storage)
    journal = await TransactionJournal.open(path, providers=providers)
    coordinator = TransactionCoordinator(journal)
    adapter = InMemoryStateAdapter(
        {"phase": "before", "api_key": b"checkpoint-secret"},
        protected_secret_fields=("api_key",),
        security_providers=providers,
    )
    dispatcher = FakeExternalDispatcher()

    transaction = await coordinator.begin("commit-state")
    checkpoint = await transaction.capture_checkpoint(
        checkpoint_id="commit-checkpoint", state_adapter=adapter
    )
    await adapter.set_state({"phase": "committed", "api_key": b"rotated-secret"})
    operation = await transaction.operation("commit-write")
    await operation.ready()
    await operation.persist_pre_dispatch(
        intent_id="commit-intent",
        grant_id="commit-grant",
        remaining_calls=0,
        audit_event=_audit_event(transaction.transaction_id, operation.operation_id),
        checkpoint_id="commit-checkpoint",
    )
    await dispatcher.dispatch()
    await operation.dispatched()
    await operation.succeed()
    await operation.record_outcome(
        outcome_id="commit-outcome",
        status=OutcomeStatus.SUCCEEDED,
        reason_code="external_completed",
    )
    await operation.release()
    assert await transaction.commit() is TransactionState.COMMITTED
    assert dispatcher.count == 1
    assert adapter.state == {"phase": "committed", "api_key": b"rotated-secret"}
    assert checkpoint.state == {"phase": "before"}
    assert set(checkpoint.protected_secrets) == {"api_key"}

    with sqlite3.connect(path) as connection:
        checkpoint_row = connection.execute(
            "SELECT protected_reference_id, metadata_json FROM checkpoints WHERE checkpoint_id = ?",
            ("commit-checkpoint",),
        ).fetchone()
        intent_row = connection.execute(
            "SELECT metadata_json FROM operation_intents WHERE intent_id = ?", ("commit-intent",)
        ).fetchone()
        budget_rows = connection.execute(
            "SELECT count(*) FROM journal_entries WHERE entry_type = 'call_budget_consumed'"
        ).fetchone()
    assert checkpoint_row is not None
    assert checkpoint_row[0] == "checkpoint-ref-0"
    assert "checkpoint-secret" not in checkpoint_row[1]
    assert '"reference_id":"checkpoint-ref-0"' in checkpoint_row[1]
    assert intent_row is not None and '"checkpoint_id":"commit-checkpoint"' in intent_row[0]
    assert budget_rows == (1,)
    await journal.close()

    reopened = await TransactionJournal.open(path, providers=providers)
    await reopened.verify_integrity()
    with sqlite3.connect(path) as connection:
        assert connection.execute(
            "SELECT status FROM transactions WHERE transaction_id = ?", ("commit-state",)
        ).fetchone() == ("committed",)
    reloaded_checkpoint = await reopened.get_checkpoint("commit-checkpoint")
    assert reloaded_checkpoint.checkpoint == checkpoint

    restored_adapter = InMemoryStateAdapter(
        {"phase": "temporary"},
        protected_secret_fields=("api_key",),
        security_providers=providers,
    )
    assert await restored_adapter.restore(
        reloaded_checkpoint.checkpoint, expected_version=reloaded_checkpoint.checkpoint.version
    ) == 1
    assert restored_adapter.state == {"phase": "before", "api_key": b"checkpoint-secret"}
    assert dispatcher.count == 1
    await reopened.close()


@pytest.mark.anyio
async def test_rollback_restores_unchanged_checkpoint_without_external_dispatch(tmp_path: Path) -> None:
    """Rollback can restore a conflict-free checkpoint and leaves no external intent.

    **Validates: Requirements 10.2**
    """
    path = tmp_path / "rollback-state.sqlite"
    journal = await TransactionJournal.open(path, providers=_providers())
    coordinator = TransactionCoordinator(journal)
    adapter = InMemoryStateAdapter({"phase": "before", "items": ["draft"]})
    dispatcher = FakeExternalDispatcher()

    transaction = await coordinator.begin("rollback-state")
    checkpoint = await transaction.capture_checkpoint(
        checkpoint_id="rollback-checkpoint", state_adapter=adapter
    )
    assert await transaction.begin_rollback() is TransactionState.ROLLING_BACK
    assert await transaction.restore_checkpoint(
        checkpoint_id="rollback-checkpoint", state_adapter=adapter
    ) == 1
    assert adapter.state == {"phase": "before", "items": ["draft"]}
    assert await transaction.finish_rollback() is TransactionState.ROLLED_BACK
    assert dispatcher.count == 0

    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT count(*) FROM checkpoints").fetchone() == (1,)
        assert connection.execute("SELECT count(*) FROM operation_intents").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM reconciliation_cases").fetchone() == (0,)
    assert (await journal.get_checkpoint("rollback-checkpoint")).checkpoint == checkpoint
    await journal.close()


@pytest.mark.anyio
async def test_conflict_and_protected_restore_failure_create_durable_reconciliation_on_restart(
    tmp_path: Path,
) -> None:
    """Conflicts and protected-data failures preserve state and block dispatch after reopening.

    **Validates: Requirements 7.8, 10.3, 10.4**
    """
    path = tmp_path / "restore-failures.sqlite"
    protected_storage = MemoryProtectedStorage()
    providers = _providers(protected_storage)
    journal = await TransactionJournal.open(path, providers=providers)
    coordinator = TransactionCoordinator(journal)
    dispatcher = FakeExternalDispatcher()

    conflict_adapter = InMemoryStateAdapter({"phase": "before"})
    conflict = await coordinator.begin("conflict-state")
    await conflict.capture_checkpoint(checkpoint_id="conflict-checkpoint", state_adapter=conflict_adapter)
    await conflict_adapter.set_state({"phase": "concurrent-change"})
    with pytest.raises(StateVersionConflictError):
        await conflict.restore_checkpoint(checkpoint_id="conflict-checkpoint", state_adapter=conflict_adapter)
    assert conflict_adapter.state == {"phase": "concurrent-change"}

    restore_adapter = InMemoryStateAdapter(
        {"phase": "before", "api_key": b"protected-secret"},
        protected_secret_fields=("api_key",),
        security_providers=providers,
    )
    failed_restore = await coordinator.begin("protected-restore-failure")
    checkpoint = await failed_restore.capture_checkpoint(
        checkpoint_id="protected-failure-checkpoint", state_adapter=restore_adapter
    )
    protected_reference = checkpoint.protected_secrets["api_key"]
    await protected_storage.delete(protected_reference)
    with pytest.raises(RecoveryRequiredError, match="Protected storage"):
        await failed_restore.restore_checkpoint(
            checkpoint_id="protected-failure-checkpoint", state_adapter=restore_adapter
        )
    assert restore_adapter.state == {"phase": "before", "api_key": b"protected-secret"}

    for transaction, operation_id, checkpoint_id in (
        (conflict, "conflict-write", "conflict-checkpoint"),
        (failed_restore, "protected-write", "protected-failure-checkpoint"),
    ):
        operation = await transaction.operation(operation_id)
        await operation.ready()
        with pytest.raises(TransactionStateError, match="checkpoint reconciliation blocks dependent dispatch"):
            await operation.persist_pre_dispatch(
                intent_id=f"blocked:{operation_id}",
                grant_id="blocked-grant",
                remaining_calls=0,
                audit_event=_audit_event(transaction.transaction_id, operation_id),
                checkpoint_id=checkpoint_id,
            )
    assert dispatcher.count == 0

    with sqlite3.connect(path) as connection:
        reconciliation_rows = connection.execute(
            "SELECT transaction_id, status, metadata_json FROM reconciliation_cases ORDER BY transaction_id"
        ).fetchall()
        checkpoint_rows = connection.execute(
            "SELECT checkpoint_id, protected_reference_id FROM checkpoints ORDER BY checkpoint_id"
        ).fetchall()
        assert connection.execute("SELECT count(*) FROM operation_intents").fetchone() == (0,)
    assert [(row[0], row[1]) for row in reconciliation_rows] == [
        ("conflict-state", "pending"),
        ("protected-restore-failure", "pending"),
    ]
    assert all('"kind":"checkpoint_restore"' in row[2] for row in reconciliation_rows)
    assert checkpoint_rows == [
        ("conflict-checkpoint", None),
        ("protected-failure-checkpoint", protected_reference.reference_id),
    ]
    await journal.close()

    reopened = await TransactionJournal.open(path, providers=providers)
    await reopened.verify_integrity()
    recovered = await TransactionCoordinator.recover(reopened)
    for transaction_id, checkpoint_id in (
        ("conflict-state", "conflict-checkpoint"),
        ("protected-restore-failure", "protected-failure-checkpoint"),
    ):
        snapshot = await recovered.snapshot(transaction_id)
        assert snapshot.state is TransactionState.AWAITING_HUMAN
        assert snapshot.pending_reasons == frozenset(
            {f"checkpoint_reconciliation:reconciliation:checkpoint:{checkpoint_id}"}
        )
    assert dispatcher.count == 0
    await reopened.close()


@pytest.mark.anyio
async def test_capture_failure_leaves_no_checkpoint_intent_or_external_dispatch(tmp_path: Path) -> None:
    """Capture failure fails closed before a protected state mutation can dispatch.

    **Validates: Requirements 10.5, 10.6**
    """
    path = tmp_path / "capture-failure.sqlite"
    providers = _providers(FailingProtectedStorage())
    journal = await TransactionJournal.open(path, providers=providers)
    coordinator = TransactionCoordinator(journal)
    adapter = InMemoryStateAdapter(
        {"api_key": b"capture-secret"},
        protected_secret_fields=("api_key",),
        security_providers=providers,
    )
    dispatcher = FakeExternalDispatcher()
    transaction = await coordinator.begin("capture-failure")
    operation = await transaction.operation("dependent-write")
    await operation.ready()

    with pytest.raises(RecoveryRequiredError, match="Protected storage"):
        await transaction.capture_checkpoint(checkpoint_id="failed-checkpoint", state_adapter=adapter)
    with pytest.raises(JournalError, match="checkpoint does not exist"):
        await operation.persist_pre_dispatch(
            intent_id="blocked-intent",
            grant_id="blocked-grant",
            remaining_calls=0,
            audit_event=_audit_event(transaction.transaction_id, operation.operation_id),
            checkpoint_id="failed-checkpoint",
        )
    assert dispatcher.count == 0
    assert adapter.state == {"api_key": b"capture-secret"}
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT count(*) FROM checkpoints").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM operation_intents").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM reconciliation_cases").fetchone() == (0,)
    await journal.close()
