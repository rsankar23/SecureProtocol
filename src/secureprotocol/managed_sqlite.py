"""Transaction-scoped, parameter-bound access to application-managed SQLite databases.

SQL text is registered by trusted application code when constructing an adapter.
Calls made during a transaction identify a registered statement and provide values
only.  The public transaction API deliberately has no ``execute_sql`` or raw
connection escape hatch.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

from .errors import TransactionStateError
from .journal import TransactionJournal

_SQLITE_VALUE = str | bytes | int | float | None
_ALLOWED_STATEMENT_PREFIXES = ("SELECT", "INSERT", "UPDATE", "DELETE")


@dataclass(frozen=True, slots=True)
class ManagedSQLiteTrace:
    """Secret-safe record of one registered statement execution.

    Bound values are intentionally not retained.  The trace proves which trusted
    statement ran and how many values SQLite received without becoming a store of
    model-supplied data.
    """

    statement_id: str
    parameter_count: int


@dataclass(frozen=True, slots=True)
class ManagedSQLiteResult:
    """Result of one registered SQLite statement."""

    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    rowcount: int


class ManagedSQLiteExecutionError(TransactionStateError):
    """A managed SQLite statement failed and its transaction was rolled back."""


class ManagedSQLiteAdapter:
    """Own SQLite connections and transactions for managed database changes.

    ``statements`` is trusted, application-owned configuration.  It must map a
    stable statement identifier to one data statement.  A model-facing caller can
    invoke only :meth:`ManagedSQLiteTransaction.execute` with a registered
    identifier and bound values; it cannot supply SQLite statement text.
    """

    def __init__(
        self,
        database: str | PathLike[str],
        *,
        statements: Mapping[str, str] | None = None,
        journal: TransactionJournal | None = None,
        failure_record_injector: Callable[[str], None] | None = None,
        timeout_seconds: float = 5.0,
    ) -> None:
        if not isinstance(database, (str, PathLike)):
            raise TypeError("database must be a path")
        if journal is not None and not isinstance(journal, TransactionJournal):
            raise TypeError("journal must be a TransactionJournal when supplied")
        if failure_record_injector is not None and not callable(failure_record_injector):
            raise TypeError("failure_record_injector must be callable when supplied")
        if not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool):
            raise TypeError("timeout_seconds must be a positive number")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive number")

        self._database = Path(database)
        self._failure_record_injector = failure_record_injector
        self._journal = journal
        self._timeout_seconds = float(timeout_seconds)
        self._statements: dict[str, str] = {}
        self._transactions: dict[str, ManagedSQLiteTransaction] = {}
        self._lock = asyncio.Lock()
        if statements is not None:
            for statement_id, statement in statements.items():
                self.register_statement(statement_id, statement)

    @property
    def database(self) -> Path:
        """Return the application-managed database path."""

        return self._database

    @property
    def statement_ids(self) -> frozenset[str]:
        """Return registered trusted statement identifiers."""

        return frozenset(self._statements)

    def register_statement(self, statement_id: str, statement: str) -> None:
        """Register one trusted, single data statement.

        This setup API is for application configuration, never model-provided
        content.  Runtime calls use only its identifier and bound values.
        """

        _identifier(statement_id, "statement_id")
        if not isinstance(statement, str) or not statement.strip():
            raise ValueError("statement must be a non-empty string")
        normalized = statement.strip()
        if ";" in normalized:
            raise ValueError("registered statements must contain exactly one statement")
        if not normalized.upper().startswith(_ALLOWED_STATEMENT_PREFIXES):
            raise ValueError("registered statements must be SELECT, INSERT, UPDATE, or DELETE")
        if statement_id in self._statements:
            raise ValueError("statement_id is already registered")
        self._statements[statement_id] = normalized

    async def begin(self, transaction_id: str) -> "ManagedSQLiteTransaction":
        """Open a dedicated connection and begin one managed SQLite transaction."""

        _identifier(transaction_id, "transaction_id")
        transaction = ManagedSQLiteTransaction(self, transaction_id, None)
        await self._begin_transaction(transaction)
        return transaction

    async def _begin_transaction(self, transaction: "ManagedSQLiteTransaction") -> None:
        """Attach a dedicated connection to one adapter-owned transaction object."""

        async with self._lock:
            if transaction.transaction_id in self._transactions:
                raise TransactionStateError("managed SQLite transaction_id is already active")
            connection = await asyncio.to_thread(self._open_connection)
            transaction._connection = connection
            transaction._active = True
            self._transactions[transaction.transaction_id] = transaction

    def transaction(self, transaction_id: str) -> "ManagedSQLiteTransaction":
        """Return an async context that begins and closes one managed transaction."""

        _identifier(transaction_id, "transaction_id")
        return ManagedSQLiteTransaction(self, transaction_id, None)

    async def close(self) -> None:
        """Roll back and close every active adapter-owned connection."""

        async with self._lock:
            transactions = tuple(self._transactions.values())
            self._transactions.clear()
            for transaction in transactions:
                transaction._active = False
            await asyncio.gather(
                *(asyncio.to_thread(_rollback_and_close, transaction._connection) for transaction in transactions),
                return_exceptions=True,
            )

    def _open_connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self._database,
            isolation_level=None,
            check_same_thread=False,
            timeout=self._timeout_seconds,
        )
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute(f"PRAGMA busy_timeout = {int(self._timeout_seconds * 1000)}")
            connection.execute("BEGIN")
            return connection
        except BaseException:
            connection.close()
            raise

    async def _execute(
        self,
        transaction: "ManagedSQLiteTransaction",
        statement_id: str,
        parameters: tuple[_SQLITE_VALUE, ...],
    ) -> ManagedSQLiteResult:
        _identifier(statement_id, "statement_id")
        try:
            statement = self._statements[statement_id]
        except KeyError as exc:
            raise TransactionStateError("managed SQLite statement is not registered") from exc

        async with transaction._operation_lock:
            await self._verify_active_owner(transaction)
            try:
                result = await asyncio.to_thread(_execute_bound, transaction._connection, statement, parameters)
            except sqlite3.Error as exc:
                await self._record_failure_and_rollback(
                    transaction,
                    reason_code="managed_sqlite_statement_failed",
                )
                raise ManagedSQLiteExecutionError(
                    "managed SQLite statement failed and transaction was rolled back"
                ) from exc
            transaction._traces.append(
                ManagedSQLiteTrace(statement_id=statement_id, parameter_count=len(parameters))
            )
            return result

    async def _commit(self, transaction: "ManagedSQLiteTransaction") -> None:
        async with transaction._operation_lock:
            await self._verify_active_owner(transaction)
            try:
                await asyncio.to_thread(transaction._connection.commit)
            except sqlite3.Error as exc:
                await self._record_failure_and_rollback(
                    transaction,
                    reason_code="managed_sqlite_commit_failed",
                )
                raise ManagedSQLiteExecutionError(
                    "managed SQLite commit failed and transaction was rolled back"
                ) from exc
            await asyncio.to_thread(transaction._connection.close)
            await self._deactivate(transaction)

    async def _rollback(self, transaction: "ManagedSQLiteTransaction") -> None:
        async with transaction._operation_lock:
            await self._verify_active_owner(transaction)
            await self._rollback_owned(transaction)

    async def _rollback_owned(self, transaction: "ManagedSQLiteTransaction") -> None:
        await asyncio.to_thread(_rollback_and_close, transaction._connection)
        await self._deactivate(transaction)

    async def _record_failure_and_rollback(
        self,
        transaction: "ManagedSQLiteTransaction",
        *,
        reason_code: str,
    ) -> None:
        """Durably initiate recovery before discarding managed database changes."""

        try:
            if self._journal is not None:
                await self._journal.record_managed_sqlite_failure(
                    transaction_id=transaction.transaction_id,
                    failure_id=f"managed_sqlite_failure:{transaction.transaction_id}",
                    recovery_action_id=f"managed_sqlite_recovery:{transaction.transaction_id}",
                    reason_code=reason_code,
                    failure_injector=self._failure_record_injector,
                )
        finally:
            await self._rollback_owned(transaction)

    async def _deactivate(self, transaction: "ManagedSQLiteTransaction") -> None:
        async with self._lock:
            transaction._active = False
            self._transactions.pop(transaction.transaction_id, None)

    async def _verify_active_owner(self, transaction: "ManagedSQLiteTransaction") -> None:
        async with self._lock:
            self._verify_owner(transaction)

    def _verify_owner(self, transaction: "ManagedSQLiteTransaction") -> None:
        if transaction._adapter is not self:
            raise TransactionStateError("managed SQLite transaction belongs to another adapter")
        if not transaction._active or self._transactions.get(transaction.transaction_id) is not transaction:
            raise TransactionStateError("managed SQLite transaction is not active")


class ManagedSQLiteTransaction:
    """A transaction with an adapter-owned dedicated connection.

    The connection is private.  Use :meth:`execute` with a registered statement
    identifier, then :meth:`commit` or :meth:`rollback`.
    """

    def __init__(
        self,
        adapter: ManagedSQLiteAdapter,
        transaction_id: str,
        connection: sqlite3.Connection | None,
    ) -> None:
        self._adapter = adapter
        self.transaction_id = transaction_id
        self._connection = connection
        self._active = connection is not None
        self._operation_lock = asyncio.Lock()
        self._traces: list[ManagedSQLiteTrace] = []

    @property
    def active(self) -> bool:
        """Whether this transaction owns an active SQLite connection."""

        return self._active

    @property
    def connection_id(self) -> int | None:
        """Return an opaque identifier for ownership diagnostics, not a connection."""

        return id(self._connection) if self._connection is not None else None

    @property
    def traces(self) -> tuple[ManagedSQLiteTrace, ...]:
        """Return secret-safe statement and parameter-count traces."""

        return tuple(self._traces)

    async def __aenter__(self) -> "ManagedSQLiteTransaction":
        if not self._active:
            await self._adapter._begin_transaction(self)
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        if not self._active:
            return False
        if exc_type is None:
            await self.commit()
        else:
            await self.rollback()
        return False

    async def execute(
        self,
        statement_id: str,
        parameters: Sequence[_SQLITE_VALUE] = (),
    ) -> ManagedSQLiteResult:
        """Run a trusted registered statement with SQLite-bound values only."""

        if isinstance(parameters, (str, bytes, bytearray, memoryview)) or not isinstance(parameters, Sequence):
            raise TypeError("parameters must be a sequence of SQLite values")
        bound = tuple(parameters)
        for value in bound:
            if not _is_sqlite_value(value):
                raise TypeError("parameters contain an unsupported SQLite value")
        return await self._adapter._execute(self, statement_id, bound)

    async def commit(self) -> None:
        """Atomically commit all changes made through this transaction."""

        await self._adapter._commit(self)

    async def rollback(self) -> None:
        """Discard all uncommitted changes made through this transaction."""

        await self._adapter._rollback(self)


def _execute_bound(
    connection: sqlite3.Connection,
    statement: str,
    parameters: tuple[_SQLITE_VALUE, ...],
) -> ManagedSQLiteResult:
    cursor = connection.execute(statement, parameters)
    columns = tuple(column[0] for column in cursor.description) if cursor.description else ()
    rows = tuple(tuple(row) for row in cursor.fetchall()) if cursor.description else ()
    return ManagedSQLiteResult(columns=columns, rows=rows, rowcount=cursor.rowcount)


def _rollback_and_close(connection: sqlite3.Connection | None) -> None:
    if connection is None:
        return
    try:
        connection.rollback()
    except sqlite3.Error:
        pass
    finally:
        connection.close()


def _identifier(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _is_sqlite_value(value: object) -> bool:
    return value is None or isinstance(value, (str, bytes, int, float))


__all__ = [
    "ManagedSQLiteAdapter",
    "ManagedSQLiteExecutionError",
    "ManagedSQLiteResult",
    "ManagedSQLiteTrace",
    "ManagedSQLiteTransaction",
]
