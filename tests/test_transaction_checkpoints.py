"""Focused transaction checkpoint integration tests."""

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
    RecoveryRequiredError,
    SecurityProviderAccess,
    StateVersionConflictError,
    TransactionCoordinator,
    TransactionJournal,
    TransactionState,
    TransactionStateError,
)
from secureprotocol.providers import ProtectedDataKind, ProtectedDataReference

_KEY = b"transaction-checkpoint-integrity-key-0001"


class StaticKeyProvider:
    async def get_key(self, purpose: KeyPurpose) -> bytes:
        assert purpose is KeyPurpose.AUDIT_INTEGRITY
        return _KEY


class TrackingStateAdapter(InMemoryStateAdapter):
    def __init__(self, *args: object, events: list[str], **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._events = events

    async def capture(self):  # type: ignore[no-untyped-def]
        self._events.append("capture")
        return await super().capture()

    async def set_state(self, state: object):  # type: ignore[no-untyped-def]
        self._events.append("mutate")
        assert isinstance(state, dict)
        return await super().set_state(state)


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


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _providers() -> SecurityProviderAccess:
    return SecurityProviderAccess(key_provider=StaticKeyProvider())


def _audit(transaction_id: str, operation_id: str) -> AuditEvent:
    return AuditEvent(
        event_id=f"dispatch-{operation_id}",
        session_id="session-checkpoint",
        transaction_id=transaction_id,
        operation_id=operation_id,
        timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
        event_type=AuditEventType.DISPATCH,
        reason_code="dispatch_authorized",
        metadata={"operation_kind": "call_tool"},
    )


async def _ready_operation(coordinator: TransactionCoordinator, transaction_id: str, operation_id: str):
    transaction = await coordinator.begin(transaction_id)
    operation = await transaction.operation(operation_id)
    await operation.ready()
    return transaction, operation


@pytest.mark.anyio
async def test_checkpoint_is_durable_before_mutation_and_dependent_intent(tmp_path: Path) -> None:
    """Capturing precedes mutation and the durable intent names that checkpoint.

    **Validates: Requirements 10.3, 10.5**
    """
    journal = await TransactionJournal.open(tmp_path / "checkpoint.sqlite", providers=_providers())
    coordinator = TransactionCoordinator(journal)
    events: list[str] = []
    adapter = TrackingStateAdapter({"step": "before"}, events=events)
    transaction, operation = await _ready_operation(coordinator, "checkpoint-tx", "external-write")

    checkpoint = await transaction.capture_checkpoint(checkpoint_id="checkpoint-1", state_adapter=adapter)
    await adapter.set_state({"step": "after"})
    await operation.persist_pre_dispatch(
        intent_id="intent-1",
        grant_id="grant-1",
        remaining_calls=1,
        audit_event=_audit(transaction.transaction_id, operation.operation_id),
        checkpoint_id="checkpoint-1",
    )

    assert events == ["capture", "mutate"]
    assert checkpoint.state == {"step": "before"}
    with sqlite3.connect(journal.path) as connection:
        checkpoint_metadata = connection.execute(
            "SELECT metadata_json FROM checkpoints WHERE checkpoint_id = 'checkpoint-1'"
        ).fetchone()
        intent_metadata = connection.execute(
            "SELECT metadata_json FROM operation_intents WHERE intent_id = 'intent-1'"
        ).fetchone()
    assert checkpoint_metadata is not None and '"step":"before"' in checkpoint_metadata[0]
    assert intent_metadata is not None and '"checkpoint_id":"checkpoint-1"' in intent_metadata[0]
    await journal.close()


@pytest.mark.anyio
async def test_capture_failure_from_protected_storage_blocks_dependent_dispatch(tmp_path: Path) -> None:
    """A failed checkpoint capture leaves no intent for a dependent side effect.

    **Validates: Requirements 10.5, 18.5**
    """
    journal = await TransactionJournal.open(tmp_path / "protected-failure.sqlite", providers=_providers())
    coordinator = TransactionCoordinator(journal)
    adapter = InMemoryStateAdapter(
        {"api_key": b"secret"},
        protected_secret_fields=("api_key",),
        security_providers=SecurityProviderAccess(protected_storage=FailingProtectedStorage()),
    )
    transaction, operation = await _ready_operation(coordinator, "capture-failure", "dependent-write")
    dispatches = 0

    with pytest.raises(RecoveryRequiredError, match="[Pp]rotected storage"):
        await transaction.capture_checkpoint(checkpoint_id="checkpoint-failed", state_adapter=adapter)
    with pytest.raises(JournalError, match="checkpoint does not exist"):
        await operation.persist_pre_dispatch(
            intent_id="would-dispatch",
            grant_id="grant-1",
            remaining_calls=1,
            audit_event=_audit(transaction.transaction_id, operation.operation_id),
            checkpoint_id="checkpoint-failed",
        )
    assert dispatches == 0
    with sqlite3.connect(journal.path) as connection:
        assert connection.execute("SELECT count(*) FROM checkpoints").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM operation_intents").fetchone() == (0,)
    await journal.close()


@pytest.mark.anyio
async def test_version_conflict_preserves_current_state_and_creates_durable_case(tmp_path: Path) -> None:
    """Conflict restoration never overwrites newer state and blocks further dispatch.

    **Validates: Requirements 7.8, 10.3, 10.4**
    """
    journal = await TransactionJournal.open(tmp_path / "restore-conflict.sqlite", providers=_providers())
    coordinator = TransactionCoordinator(journal)
    adapter = InMemoryStateAdapter({"step": "before"})
    transaction, operation = await _ready_operation(coordinator, "restore-conflict", "dependent-write")
    await transaction.capture_checkpoint(checkpoint_id="checkpoint-conflict", state_adapter=adapter)
    await adapter.set_state({"step": "newer"})

    with pytest.raises(StateVersionConflictError):
        await transaction.restore_checkpoint(checkpoint_id="checkpoint-conflict", state_adapter=adapter)

    assert adapter.state == {"step": "newer"}
    assert (await transaction.snapshot()).state is TransactionState.AWAITING_HUMAN
    assert (await transaction.snapshot()).pending_reasons == frozenset(
        {"checkpoint_reconciliation:reconciliation:checkpoint:checkpoint-conflict"}
    )
    with pytest.raises(TransactionStateError, match="checkpoint reconciliation blocks dependent dispatch"):
        await operation.persist_pre_dispatch(
            intent_id="blocked-intent",
            grant_id="grant-1",
            remaining_calls=1,
            audit_event=_audit(transaction.transaction_id, operation.operation_id),
            checkpoint_id="checkpoint-conflict",
        )
    with sqlite3.connect(journal.path) as connection:
        row = connection.execute(
            "SELECT status, metadata_json FROM reconciliation_cases WHERE case_id = ?",
            ("reconciliation:checkpoint:checkpoint-conflict",),
        ).fetchone()
        assert connection.execute("SELECT count(*) FROM operation_intents").fetchone() == (0,)
    assert row is not None
    assert row[0] == "pending"
    assert '"kind":"checkpoint_restore"' in row[1]
    await journal.close()


@pytest.mark.anyio
async def test_checkpoint_reconciliation_survives_restart_and_continues_to_block_dispatch(
    tmp_path: Path,
) -> None:
    """A failed restore remains a durable human-resolution blocker after restart.

    **Validates: Requirements 7.8, 10.4**
    """
    path = tmp_path / "checkpoint-restart.sqlite"
    journal = await TransactionJournal.open(path, providers=_providers())
    coordinator = TransactionCoordinator(journal)
    adapter = InMemoryStateAdapter({"step": "before"})
    transaction = await coordinator.begin("restart-tx")
    await transaction.capture_checkpoint(checkpoint_id="checkpoint-restart", state_adapter=adapter)
    await adapter.set_state({"step": "newer"})
    with pytest.raises(StateVersionConflictError):
        await transaction.restore_checkpoint(checkpoint_id="checkpoint-restart", state_adapter=adapter)
    await journal.close()

    reopened = await TransactionJournal.open(path, providers=_providers())
    recovered = await TransactionCoordinator.recover(reopened)
    snapshot = await recovered.snapshot("restart-tx")
    assert snapshot.state is TransactionState.AWAITING_HUMAN
    assert snapshot.pending_reasons == frozenset(
        {"checkpoint_reconciliation:reconciliation:checkpoint:checkpoint-restart"}
    )
    operation = await recovered.propose_operation("restart-tx", "blocked-after-restart")
    await operation.ready()
    with pytest.raises(TransactionStateError, match="checkpoint reconciliation blocks dependent dispatch"):
        await operation.persist_pre_dispatch(
            intent_id="restart-blocked-intent",
            grant_id="grant-1",
            remaining_calls=1,
            audit_event=_audit("restart-tx", "blocked-after-restart"),
            checkpoint_id="checkpoint-restart",
        )
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT count(*) FROM operation_intents").fetchone() == (0,)
        assert connection.execute(
            "SELECT count(*) FROM reconciliation_cases WHERE case_id = ?",
            ("reconciliation:checkpoint:checkpoint-restart",),
        ).fetchone() == (1,)
    await recovered.resolve_checkpoint_reconciliation(
        "restart-tx",
        checkpoint_id="checkpoint-restart",
        action_id="checkpoint-resolution",
        reviewer_id="reviewer-1",
        reviewer_reason="state was reconciled manually",
    )
    assert (await recovered.snapshot("restart-tx")).state is TransactionState.ACTIVE
    await reopened.close()

    resolved = await TransactionJournal.open(path, providers=_providers())
    reloaded = await TransactionCoordinator.recover(resolved)
    assert (await reloaded.snapshot("restart-tx")).state is TransactionState.ACTIVE
    await resolved.close()
