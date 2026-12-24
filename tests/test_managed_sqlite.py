"""Focused behavior tests for the Managed_SQLite adapter."""

from __future__ import annotations

import asyncio
import inspect
import sqlite3
from pathlib import Path

import pytest

from secureprotocol import (
    ManagedSQLiteAdapter,
    ManagedSQLiteExecutionError,
    TransactionStateError,
)


@pytest.fixture
def database(tmp_path: Path) -> Path:
    path = tmp_path / "managed.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE records (id INTEGER PRIMARY KEY, value TEXT NOT NULL UNIQUE)"
        )
    return path


@pytest.fixture
def adapter(database: Path) -> ManagedSQLiteAdapter:
    return ManagedSQLiteAdapter(
        database,
        statements={
            "insert": "INSERT INTO records (id, value) VALUES (?, ?)",
            "get": "SELECT id, value FROM records WHERE id = ?",
            "count": "SELECT count(*) AS total FROM records",
        },
    )


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _values(database: Path) -> list[tuple[int, str]]:
    with sqlite3.connect(database) as connection:
        return list(connection.execute("SELECT id, value FROM records ORDER BY id"))


@pytest.mark.anyio
async def test_uncommitted_changes_are_isolated_then_commit_atomically(
    adapter: ManagedSQLiteAdapter, database: Path
) -> None:
    """**Validates: Requirements 11.1, 11.3**"""
    transaction = await adapter.begin("commit")
    await transaction.execute("insert", (1, "one"))
    await transaction.execute("insert", (2, "two"))

    assert _values(database) == []

    await transaction.commit()
    assert _values(database) == [(1, "one"), (2, "two")]
    assert not transaction.active


@pytest.mark.anyio
async def test_rollback_discards_all_transaction_scoped_changes(
    adapter: ManagedSQLiteAdapter, database: Path
) -> None:
    """**Validates: Requirements 11.1, 11.2**"""
    transaction = await adapter.begin("rollback")
    await transaction.execute("insert", (1, "discarded"))
    await transaction.execute("insert", (2, "also-discarded"))

    await transaction.rollback()
    assert _values(database) == []
    assert not transaction.active


@pytest.mark.anyio
async def test_context_exception_rolls_back_changes(
    adapter: ManagedSQLiteAdapter, database: Path
) -> None:
    """**Validates: Requirements 11.2**"""
    with pytest.raises(RuntimeError, match="abort"):
        async with adapter.transaction("exception") as transaction:
            await transaction.execute("insert", (1, "discarded"))
            raise RuntimeError("abort")

    assert _values(database) == []


@pytest.mark.anyio
async def test_statement_failure_rolls_back_prior_changes(
    adapter: ManagedSQLiteAdapter, database: Path
) -> None:
    """**Validates: Requirements 11.2**"""
    transaction = await adapter.begin("failed-statement")
    await transaction.execute("insert", (1, "first"))

    with pytest.raises(ManagedSQLiteExecutionError) as captured:
        await transaction.execute("insert", (1, "duplicate"))

    assert isinstance(captured.value.__cause__, sqlite3.IntegrityError)
    assert _values(database) == []
    assert not transaction.active


@pytest.mark.anyio
async def test_concurrent_transactions_have_dedicated_connections_and_independent_ownership(
    adapter: ManagedSQLiteAdapter, database: Path
) -> None:
    """**Validates: Requirements 11.1**"""
    first = await adapter.begin("first")
    second = await adapter.begin("second")
    assert first.connection_id is not None
    assert second.connection_id is not None
    assert first.connection_id != second.connection_id

    await first.execute("insert", (1, "first"))
    await first.commit()

    # The second dedicated connection started before the first committed but
    # has no uncommitted write or shared state to publish.
    assert (await second.execute("get", (1,))).rows == ((1, "first"),)
    await second.rollback()
    assert _values(database) == [(1, "first")]


@pytest.mark.anyio
async def test_concurrent_contexts_serialize_writes_without_sharing_connections(
    adapter: ManagedSQLiteAdapter, database: Path
) -> None:
    """**Validates: Requirements 11.1, 11.3**"""

    async def write(transaction_id: str, record_id: int) -> None:
        async with adapter.transaction(transaction_id) as transaction:
            await transaction.execute("insert", (record_id, transaction_id))

    await asyncio.gather(write("one", 1), write("two", 2))
    assert _values(database) == [(1, "one"), (2, "two")]


@pytest.mark.anyio
async def test_malicious_values_are_bound_as_data_and_traces_exclude_values(
    adapter: ManagedSQLiteAdapter, database: Path
) -> None:
    """**Validates: Requirements 11.5**"""
    malicious = "x'); DROP TABLE records; --"
    transaction = await adapter.begin("bound-values")
    await transaction.execute("insert", (1, malicious))
    assert transaction.traces[0].statement_id == "insert"
    assert transaction.traces[0].parameter_count == 2
    assert malicious not in repr(transaction.traces)
    await transaction.commit()

    assert _values(database) == [(1, malicious)]
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT count(*) FROM records").fetchone() == (1,)


@pytest.mark.anyio
async def test_unknown_statement_and_invalid_parameters_never_execute(
    adapter: ManagedSQLiteAdapter, database: Path
) -> None:
    """**Validates: Requirements 11.5, 11.6**"""
    transaction = await adapter.begin("invalid-input")
    with pytest.raises(TransactionStateError, match="not registered"):
        await transaction.execute("INSERT INTO records VALUES (1, 'model text')")
    with pytest.raises(TypeError, match="sequence"):
        await transaction.execute("insert", "model text")
    await transaction.rollback()
    assert _values(database) == []


def test_public_api_has_no_unrestricted_statement_or_connection_escape_hatch(
    adapter: ManagedSQLiteAdapter,
) -> None:
    """**Validates: Requirements 11.6**"""
    transaction = adapter.transaction("api-restrictions")
    public_adapter_methods = {name for name in dir(adapter) if not name.startswith("_")}
    public_transaction_methods = {name for name in dir(transaction) if not name.startswith("_")}

    assert "execute_sql" not in public_adapter_methods | public_transaction_methods
    assert "executescript" not in public_adapter_methods | public_transaction_methods
    assert "connection" not in public_adapter_methods | public_transaction_methods
    assert tuple(inspect.signature(transaction.execute).parameters) == (
        "statement_id",
        "parameters",
    )
    with pytest.raises(ValueError, match="exactly one statement"):
        adapter.register_statement("multiple", "SELECT 1; DROP TABLE records")
    with pytest.raises(ValueError, match="SELECT, INSERT, UPDATE, or DELETE"):
        adapter.register_statement("pragma", "PRAGMA foreign_keys = OFF")
