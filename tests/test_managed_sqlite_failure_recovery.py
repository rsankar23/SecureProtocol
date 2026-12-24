"""Failure-recording tests for managed SQLite recovery initiation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from secureprotocol import (
    JournalError,
    KeyPurpose,
    ManagedSQLiteAdapter,
    ManagedSQLiteExecutionError,
    SecurityProviderAccess,
    TransactionJournal,
)

_KEY = b"managed-sqlite-failure-recovery-test-key"
_JOURNAL_BOUNDARIES = tuple(
    f"{phase}:{write_point}"
    for phase in ("before", "after")
    for write_point in (
        "managed_sqlite_failure",
        "managed_sqlite_rollback_state",
        "managed_sqlite_recovery_outbox",
    )
)


class StaticKeyProvider:
    async def get_key(self, purpose: KeyPurpose) -> bytes:
        assert purpose is KeyPurpose.AUDIT_INTEGRITY
        return _KEY


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _providers() -> SecurityProviderAccess:
    return SecurityProviderAccess(key_provider=StaticKeyProvider())


def _create_database(path: Path) -> None:
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE records (id INTEGER PRIMARY KEY, value TEXT NOT NULL UNIQUE)"
        )


def _records(path: Path) -> list[tuple[int, str]]:
    with sqlite3.connect(path) as connection:
        return list(connection.execute("SELECT id, value FROM records ORDER BY id"))


def _failure_state(path: Path, transaction_id: str) -> tuple[int, int, str]:
    with sqlite3.connect(path) as connection:
        failure_count = connection.execute(
            "SELECT count(*) FROM journal_entries WHERE entry_type = 'managed_sqlite_failure'"
        ).fetchone()[0]
        outbox_count = connection.execute(
            "SELECT count(*) FROM recovery_actions WHERE transaction_id = ?", (transaction_id,)
        ).fetchone()[0]
        status = connection.execute(
            "SELECT status FROM transactions WHERE transaction_id = ?", (transaction_id,)
        ).fetchone()[0]
    return int(failure_count), int(outbox_count), str(status)


@pytest.mark.anyio
async def test_statement_failure_records_failure_rollback_state_and_outbox_before_rollback(
    tmp_path: Path,
) -> None:
    """A managed statement failure leaves durable recovery work before local rollback.

    **Validates: Requirements 11.4**
    """
    database = tmp_path / "managed.sqlite"
    journal_path = tmp_path / "journal.sqlite"
    transaction_id = "managed-failure"
    _create_database(database)
    journal = await TransactionJournal.open(journal_path, providers=_providers())
    await journal.create_transaction(transaction_id)
    adapter = ManagedSQLiteAdapter(
        database,
        journal=journal,
        statements={"insert": "INSERT INTO records (id, value) VALUES (?, ?)"},
    )

    transaction = await adapter.begin(transaction_id)
    await transaction.execute("insert", (1, "first"))
    with pytest.raises(ManagedSQLiteExecutionError) as captured:
        await transaction.execute("insert", (1, "duplicate"))

    assert isinstance(captured.value.__cause__, sqlite3.IntegrityError)
    assert _records(database) == []
    assert not transaction.active
    assert _failure_state(journal_path, transaction_id) == (1, 1, "rolling_back")
    with sqlite3.connect(journal_path) as connection:
        action = connection.execute(
            "SELECT status, metadata_json FROM recovery_actions WHERE transaction_id = ?",
            (transaction_id,),
        ).fetchone()
    assert action is not None
    assert action[0] == "pending"
    assert '"kind":"managed_sqlite_rollback"' in action[1]
    assert "duplicate" not in action[1]
    await journal.close()


@pytest.mark.anyio
@pytest.mark.parametrize("failure_marker", _JOURNAL_BOUNDARIES)
async def test_failure_and_outbox_are_all_or_nothing_at_each_journal_boundary(
    tmp_path: Path,
    failure_marker: str,
) -> None:
    """Every failure-recording boundary rolls back all journal recovery records.

    The adapter rolls back the managed database in ``finally`` even when the
    journal transaction fails, so the durable failure and outbox work appear
    together or neither is visible.

    **Validates: Requirements 11.4**
    """
    database = tmp_path / "managed.sqlite"
    journal_path = tmp_path / "journal.sqlite"
    transaction_id = "boundary-failure"
    _create_database(database)
    journal = await TransactionJournal.open(journal_path, providers=_providers())
    await journal.create_transaction(transaction_id)

    def inject_failure(marker: str) -> None:
        if marker == failure_marker:
            raise OSError(f"injected journal failure at {marker}")

    adapter = ManagedSQLiteAdapter(
        database,
        journal=journal,
        failure_record_injector=inject_failure,
        statements={"insert": "INSERT INTO records (id, value) VALUES (?, ?)"},
    )
    transaction = await adapter.begin(transaction_id)
    await transaction.execute("insert", (1, "first"))

    with pytest.raises(JournalError, match="journal write failed"):
        await transaction.execute("insert", (1, "duplicate"))

    assert _records(database) == []
    assert not transaction.active
    assert _failure_state(journal_path, transaction_id) == (0, 0, "active")
    await journal.close()


@pytest.mark.anyio
async def test_cross_database_failure_recovery_survives_journal_and_database_restart(
    tmp_path: Path,
) -> None:
    """A durable failure outbox remains paired with a rolled-back database after restart.

    **Validates: Requirements 11.1, 11.2, 11.3, 11.4, 11.5**
    """
    database = tmp_path / "managed.sqlite"
    journal_path = tmp_path / "journal.sqlite"
    transaction_id = "cross-database-failure"
    _create_database(database)
    journal = await TransactionJournal.open(journal_path, providers=_providers())
    await journal.create_transaction(transaction_id)
    adapter = ManagedSQLiteAdapter(
        database,
        journal=journal,
        statements={"insert": "INSERT INTO records (id, value) VALUES (?, ?)"},
    )

    transaction = await adapter.begin(transaction_id)
    await transaction.execute("insert", (1, "before-failure"))
    with pytest.raises(ManagedSQLiteExecutionError):
        await transaction.execute("insert", (1, "duplicate"))

    assert _records(database) == []
    assert _failure_state(journal_path, transaction_id) == (1, 1, "rolling_back")
    await journal.close()

    reopened = await TransactionJournal.open(journal_path, providers=_providers())
    try:
        await reopened.verify_integrity()
        recovered = await reopened.recover_incomplete_transactions()
        assert [(item.transaction_id, item.status) for item in recovered] == [
            (transaction_id, "rolling_back")
        ]
        assert _records(database) == []
        assert _failure_state(journal_path, transaction_id) == (1, 1, "rolling_back")

        restarted_adapter = ManagedSQLiteAdapter(
            database,
            statements={"insert": "INSERT INTO records (id, value) VALUES (?, ?)"},
        )
        try:
            restarted = await restarted_adapter.begin("post-restart")
            await restarted.execute("insert", (2, "after-restart"))
            assert _records(database) == []
            await restarted.commit()
            assert _records(database) == [(2, "after-restart")]
        finally:
            await restarted_adapter.close()
    finally:
        await reopened.close()
