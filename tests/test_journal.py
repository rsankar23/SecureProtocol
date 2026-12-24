"""Focused persistence tests for the restricted TransactionJournal."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import stat

import pytest

from secureprotocol import (
    AuditEvent,
    AuditEventType,
    AuditIntegrityError,
    JournalError,
    KeyPurpose,
    SecurityProviderAccess,
    TransactionJournal,
)

_KEY = b"journal-audit-integrity-key-material-0001"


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


def _event(index: int, *, transaction_id: str | None = None) -> AuditEvent:
    return AuditEvent(
        event_id=f"event-{index}",
        session_id="session-1",
        transaction_id=transaction_id,
        operation_id=f"operation-{index}",
        timestamp=datetime(2025, 1, 1, 0, 0, index, tzinfo=timezone.utc),
        event_type=AuditEventType.DECISION,
        reason_code="policy_allow",
        metadata={"index": index},
    )


@pytest.mark.anyio
async def test_open_creates_restricted_wal_schema_with_all_required_tables(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    path = tmp_path / "journal.sqlite"
    journal = await TransactionJournal.open(path, providers=providers)

    assert await journal.schema_version() == 2
    await journal.close()

    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with sqlite3.connect(path) as connection:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        assert {
            "transactions",
            "journal_entries",
            "operation_intents",
            "operation_outcomes",
            "approvals",
            "reconciliation_cases",
            "checkpoints",
            "recovery_actions",
            "audit_events",
            "integrity_anchors",
            "retention_runs",
            "sequence_allocations",
        }.issubset(tables)
        assert connection.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        connection.execute("PRAGMA foreign_keys = ON")
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1


@pytest.mark.anyio
async def test_open_migrates_existing_empty_version_zero_database(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    path = tmp_path / "journal.sqlite"
    with sqlite3.connect(path):
        pass
    os.chmod(path, 0o600)

    journal = await TransactionJournal.open(path, providers=providers)
    assert await journal.schema_version() == 2
    await journal.close()


@pytest.mark.anyio
async def test_rejects_symlinked_database_and_unsafe_parent(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    target = tmp_path / "target.sqlite"
    link = tmp_path / "journal-link.sqlite"
    target.touch(mode=0o600)
    link.symlink_to(target)

    with pytest.raises(JournalError):
        await TransactionJournal.open(link, providers=providers)

    unsafe_parent = tmp_path / "unsafe"
    unsafe_parent.mkdir(mode=0o700)
    os.chmod(unsafe_parent, 0o777)
    try:
        with pytest.raises(JournalError):
            await TransactionJournal.open(unsafe_parent / "journal.sqlite", providers=providers)
    finally:
        os.chmod(unsafe_parent, 0o700)


@pytest.mark.anyio
async def test_foreign_keys_and_failed_writes_roll_back(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    path = tmp_path / "journal.sqlite"
    journal = await TransactionJournal.open(path, providers=providers)
    await journal.create_transaction("transaction-1")
    with pytest.raises(JournalError):
        await journal.create_transaction("transaction-1")
    await journal.close()

    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO operation_intents
                    (intent_id, transaction_id, operation_id, created_at)
                VALUES ('intent-1', 'missing-transaction', 'op-1', 'now')
                """
            )
        assert connection.execute("SELECT count(*) FROM transactions").fetchone()[0] == 1


@pytest.mark.anyio
async def test_concurrent_sequence_allocation_is_unique_and_contiguous(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    journal = await TransactionJournal.open(tmp_path / "journal.sqlite", providers=providers)
    values = await asyncio.gather(*(journal.allocate_sequence() for _ in range(40)))

    assert sorted(values) == list(range(1, 41))
    await journal.close()


@pytest.mark.anyio
async def test_startup_verifies_valid_chain_and_detects_tampering(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    path = tmp_path / "journal.sqlite"
    journal = await TransactionJournal.open(path, providers=providers)
    await journal.append_audit_event(_event(1))
    await journal.append_audit_event(_event(2))
    await journal.close()

    valid = await TransactionJournal.open(path, providers=providers)
    await valid.close()

    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE audit_events SET reason_code = 'tampered' WHERE sequence = 1")

    with pytest.raises(AuditIntegrityError):
        await TransactionJournal.open(path, providers=providers)


@pytest.mark.anyio
async def test_audit_persistence_excludes_marked_raw_secrets_by_default(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    secret = "raw-secret-value-must-not-persist"
    path = tmp_path / "journal.sqlite"
    journal = await TransactionJournal.open(path, providers=providers)
    stored = await journal.append_audit_event(
        AuditEvent(
            event_id="secret-event",
            session_id="session-1",
            timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
            event_type=AuditEventType.DECISION,
            reason_code="policy_allow",
            metadata={
                "arguments": {"password": secret},
                "payload": secret,
                "credential": secret,
                "nested": {"key_material": secret, "safe": "kept"},
            },
        )
    )
    await journal.close()

    assert "arguments" not in stored.metadata
    assert "payload" not in stored.metadata
    assert stored.metadata["credential"] == "[REDACTED]"
    assert "key_material" not in stored.metadata["nested"]
    assert stored.metadata["nested"]["safe"] == "kept"
    assert secret not in path.read_text(errors="ignore")


_PRE_DISPATCH_WRITE_POINTS = (
    "approval_consumption",
    "call_budget_consumption",
    "audit_event",
    "audit_anchor",
    "operation_intent",
)


def _seed_approved_approval(path: Path, *, transaction_id: str, approval_id: str) -> None:
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            INSERT INTO approvals
                (approval_id, transaction_id, status, created_at, metadata_json)
            VALUES (?, ?, 'approved', ?, '{}')
            """,
            (approval_id, transaction_id, "2025-01-01T00:00:00Z"),
        )


def _pre_dispatch_event(*, transaction_id: str, operation_id: str) -> AuditEvent:
    return AuditEvent(
        event_id=f"dispatch-event-{operation_id}",
        session_id="session-1",
        transaction_id=transaction_id,
        operation_id=operation_id,
        timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
        event_type=AuditEventType.DISPATCH,
        reason_code="dispatch_authorized",
        metadata={"operation_kind": "call_tool", "arguments": {"secret": "omitted"}},
    )


def _pre_dispatch_counts(path: Path) -> dict[str, int]:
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
        }


@pytest.mark.anyio
@pytest.mark.parametrize("phase", ("before", "after"))
@pytest.mark.parametrize("write_point", _PRE_DISPATCH_WRITE_POINTS)
async def test_atomic_pre_dispatch_rolls_back_every_injected_write_boundary(
    tmp_path: Path,
    providers: SecurityProviderAccess,
    phase: str,
    write_point: str,
) -> None:
    """Failures leave approval, budget, audit, and intent records all absent.

    **Validates: Requirements 3.6, 3.7, 9.2, 9.3, 9.9, 9.10**
    """
    path = tmp_path / f"{phase}-{write_point}.sqlite"
    transaction_id = "transaction-atomic"
    operation_id = "operation-atomic"
    approval_id = "approval-atomic"
    journal = await TransactionJournal.open(path, providers=providers)
    await journal.create_transaction(transaction_id)
    _seed_approved_approval(path, transaction_id=transaction_id, approval_id=approval_id)
    failure_marker = f"{phase}:{write_point}"
    dispatch_count = 0

    def inject_failure(marker: str) -> None:
        if marker == failure_marker:
            raise OSError(f"injected persistence failure at {marker}")

    async def persist_then_dispatch() -> None:
        nonlocal dispatch_count
        await journal.persist_pre_dispatch(
            transaction_id=transaction_id,
            intent_id="intent-atomic",
            operation_id=operation_id,
            grant_id="grant-atomic",
            remaining_calls=2,
            approval_id=approval_id,
            audit_event=_pre_dispatch_event(
                transaction_id=transaction_id, operation_id=operation_id
            ),
            failure_injector=inject_failure,
        )
        dispatch_count += 1

    with pytest.raises(JournalError, match="journal write failed"):
        await persist_then_dispatch()

    assert dispatch_count == 0
    assert _pre_dispatch_counts(path) == {
        "consumed_approvals": 0,
        "budget_entries": 0,
        "audit_events": 0,
        "intents": 0,
    }
    await journal.close()


@pytest.mark.anyio
async def test_atomic_pre_dispatch_commits_all_records_before_dispatch(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    """The dispatcher is eligible only after every required record commits.

    **Validates: Requirements 3.6, 9.2, 9.3, 9.9, 9.10**
    """
    path = tmp_path / "complete.sqlite"
    transaction_id = "transaction-complete"
    operation_id = "operation-complete"
    approval_id = "approval-complete"
    journal = await TransactionJournal.open(path, providers=providers)
    await journal.create_transaction(transaction_id)
    _seed_approved_approval(path, transaction_id=transaction_id, approval_id=approval_id)
    dispatch_count = 0

    sealed = await journal.persist_pre_dispatch(
        transaction_id=transaction_id,
        intent_id="intent-complete",
        operation_id=operation_id,
        grant_id="grant-complete",
        remaining_calls=0,
        approval_id=approval_id,
        audit_event=_pre_dispatch_event(
            transaction_id=transaction_id, operation_id=operation_id
        ),
        intent_metadata={"effect_contract_version": "v1", "arguments": {"never": "stored"}},
    )
    dispatch_count += 1

    assert sealed.sequence == 1
    assert dispatch_count == 1
    assert _pre_dispatch_counts(path) == {
        "consumed_approvals": 1,
        "budget_entries": 1,
        "audit_events": 1,
        "intents": 1,
    }
    await journal.verify_integrity()
    await journal.close()

    with sqlite3.connect(path) as connection:
        intent_metadata = connection.execute(
            "SELECT metadata_json FROM operation_intents WHERE intent_id = 'intent-complete'"
        ).fetchone()[0]
        audit_metadata = connection.execute(
            "SELECT metadata_json FROM audit_events WHERE event_id = ?",
            (sealed.event_id,),
        ).fetchone()[0]
    assert "arguments" not in intent_metadata
    assert "arguments" not in audit_metadata


_OLD = "2024-01-01T00:00:00Z"
_CUTOFF = datetime(2025, 1, 1, tzinfo=timezone.utc)


def _seed_terminal_transaction(path: Path, transaction_id: str) -> None:
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            INSERT INTO transactions (transaction_id, status, created_at, updated_at)
            VALUES (?, 'committed', ?, ?)
            """,
            (transaction_id, _OLD, _OLD),
        )


def _transaction_ids(path: Path) -> set[str]:
    with sqlite3.connect(path) as connection:
        return {row[0] for row in connection.execute("SELECT transaction_id FROM transactions")}


@pytest.mark.anyio
async def test_retention_removes_only_provably_complete_old_transaction_records(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    """Eligible terminal history is compacted and range metadata is durable.

    **Validates: Requirements 18.6, 18.7, 18.8**
    """
    path = tmp_path / "retention.sqlite"
    journal = await TransactionJournal.open(path, providers=providers)
    _seed_terminal_transaction(path, "eligible")

    result = await journal.retain(_CUTOFF, retention_id="eligible-run")

    assert result.removed_transactions == 1
    assert result.removed_records == 1
    assert result.anchor_name == "retention:eligible-run"
    assert _transaction_ids(path) == set()
    events = await journal.audit_events()
    assert len(events) == 1
    assert events[0].event_type is AuditEventType.RETENTION
    assert events[0].metadata["removed_transactions"] == 1
    assert events[0].metadata["integrity_anchor"] == "retention:eligible-run"
    await journal.verify_integrity()
    await journal.close()


@pytest.mark.anyio
async def test_retention_keeps_uncertain_and_all_recovery_protected_record_classes(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    """Unresolved, unknown, checkpoint, and recovery data are never guessed away.

    **Validates: Requirements 18.6, 18.7**
    """
    path = tmp_path / "protected-retention.sqlite"
    journal = await TransactionJournal.open(path, providers=providers)
    protected = {
        "incomplete",
        "pending-approval",
        "pending-case",
        "checkpoint",
        "recovery-action",
        "unknown-outcome",
        "uncertain-timestamp",
    }
    with sqlite3.connect(path) as connection:
        connection.executemany(
            """
            INSERT INTO transactions (transaction_id, status, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            [
                ("incomplete", "active", _OLD, _OLD),
                ("pending-approval", "committed", _OLD, _OLD),
                ("pending-case", "committed", _OLD, _OLD),
                ("checkpoint", "committed", _OLD, _OLD),
                ("recovery-action", "committed", _OLD, _OLD),
                ("unknown-outcome", "committed", _OLD, _OLD),
                ("uncertain-timestamp", "committed", "not-a-timestamp", _OLD),
            ],
        )
        connection.execute(
            """
            INSERT INTO approvals (approval_id, transaction_id, status, created_at, metadata_json)
            VALUES ('approval', 'pending-approval', 'pending', ?, '{}')
            """,
            (_OLD,),
        )
        connection.execute(
            """
            INSERT INTO reconciliation_cases (case_id, transaction_id, status, created_at, metadata_json)
            VALUES ('case', 'pending-case', 'pending', ?, '{}')
            """,
            (_OLD,),
        )
        connection.execute(
            """
            INSERT INTO checkpoints
                (checkpoint_id, transaction_id, protected_reference_id, created_at, metadata_json)
            VALUES ('checkpoint', 'checkpoint', 'protected-reference', ?, '{}')
            """,
            (_OLD,),
        )
        connection.execute(
            """
            INSERT INTO recovery_actions (action_id, transaction_id, case_id, status, created_at, metadata_json)
            VALUES ('action', 'recovery-action', NULL, 'pending', ?, '{}')
            """,
            (_OLD,),
        )
        connection.execute(
            """
            INSERT INTO operation_intents
                (intent_id, transaction_id, operation_id, created_at, metadata_json)
            VALUES ('unknown-intent', 'unknown-outcome', 'operation', ?, '{}')
            """,
            (_OLD,),
        )
        connection.execute(
            """
            INSERT INTO operation_outcomes
                (outcome_id, intent_id, status, created_at, metadata_json)
            VALUES ('unknown-outcome', 'unknown-intent', 'unknown', ?, '{}')
            """,
            (_OLD,),
        )

    result = await journal.retain(_CUTOFF, retention_id="protected-run")

    assert result.removed_records == 0
    assert _transaction_ids(path) == protected
    await journal.verify_integrity()
    await journal.close()


@pytest.mark.anyio
async def test_retention_compacts_an_audit_prefix_and_preserves_anchor_continuity(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    """A retention start anchor allows chain verification after prefix removal.

    **Validates: Requirements 18.6, 18.8**
    """
    path = tmp_path / "anchor-continuity.sqlite"
    journal = await TransactionJournal.open(path, providers=providers)
    await journal.append_audit_event(_event(1))
    await journal.append_audit_event(_event(2))

    result = await journal.retain(
        datetime(2025, 1, 2, tzinfo=timezone.utc), retention_id="anchor-run"
    )
    await journal.append_audit_event(_event(3))
    await journal.verify_integrity()
    await journal.close()

    assert result.removed_audit_events == 2
    assert (result.audit_sequence_start, result.audit_sequence_end) == (1, 2)
    with sqlite3.connect(path) as connection:
        anchor_names = {
            row[0] for row in connection.execute("SELECT anchor_name FROM integrity_anchors")
        }
        sequences = [
            row[0] for row in connection.execute("SELECT sequence FROM audit_events ORDER BY sequence")
        ]
    assert {"current_chain_head", "retention_chain_start", "retention:anchor-run"}.issubset(
        anchor_names
    )
    assert sequences == [3, 4]

    reopened = await TransactionJournal.open(path, providers=providers)
    await reopened.verify_integrity()
    await reopened.close()


@pytest.mark.anyio
async def test_repeated_retention_is_idempotent_after_history_is_compacted(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    """A second run records no duplicate deletion or replacement anchor."""
    path = tmp_path / "repeated-retention.sqlite"
    journal = await TransactionJournal.open(path, providers=providers)
    _seed_terminal_transaction(path, "eligible")

    first = await journal.retain(_CUTOFF, retention_id="first")
    event_count_after_first = len(await journal.audit_events())
    second = await journal.retain(_CUTOFF, retention_id="second")

    assert first.removed_records == 1
    assert second.removed_records == 0
    assert second.anchor_name is None
    assert len(await journal.audit_events()) == event_count_after_first
    await journal.verify_integrity()
    await journal.close()


@pytest.mark.anyio
async def test_storage_limit_blocks_new_side_effecting_work_but_allows_recovery_and_retention(
    tmp_path: Path, providers: SecurityProviderAccess
) -> None:
    """Storage backpressure blocks intent creation without starving safe recovery.

    **Validates: Requirements 17.7, 18.9**
    """
    path = tmp_path / "storage-limit.sqlite"
    initial = await TransactionJournal.open(path, providers=providers)
    await initial.create_transaction("incomplete")
    await initial.persist_pre_dispatch(
        transaction_id="incomplete",
        intent_id="incomplete-intent",
        operation_id="operation",
        grant_id="grant",
        remaining_calls=0,
        audit_event=_pre_dispatch_event(transaction_id="incomplete", operation_id="operation"),
    )
    await initial.create_transaction("old-terminal")
    await initial.update_transaction_status("old-terminal", "committed")
    await initial.close()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE transactions SET created_at = ?, updated_at = ? WHERE transaction_id = 'old-terminal'",
            (_OLD, _OLD),
        )

    wal_path = Path(f"{path}-wal")
    limit = path.stat().st_size + (wal_path.stat().st_size if wal_path.exists() else 0)
    journal = await TransactionJournal.open(
        path, providers=providers, max_storage_bytes=limit
    )
    await journal.create_transaction("new-side-effect")
    with pytest.raises(JournalError, match="storage limit"):
        await journal.persist_pre_dispatch(
            transaction_id="new-side-effect",
            intent_id="blocked-intent",
            operation_id="blocked-operation",
            grant_id="grant",
            remaining_calls=0,
            audit_event=_pre_dispatch_event(
                transaction_id="new-side-effect", operation_id="blocked-operation"
            ),
        )

    recovered = await journal.recover_incomplete_transactions()
    retained = await journal.retain(_CUTOFF, retention_id="storage-recovery-run")

    assert recovered[0].operations[0].outcome.status.value == "unknown"
    assert retained.removed_transactions == 1
    assert "new-side-effect" in _transaction_ids(path)
    await journal.close()
