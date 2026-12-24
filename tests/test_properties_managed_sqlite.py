"""Property coverage for atomic Managed_SQLite transactions."""

from __future__ import annotations

import anyio
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

from hypothesis import given, settings, strategies as st

from secureprotocol import ManagedSQLiteAdapter


_OPERATION_VALUES = st.lists(
    st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=64),
    min_size=1,
    max_size=8,
    unique=True,
)


def _rows(path: Path) -> list[tuple[int, str]]:
    with sqlite3.connect(path) as connection:
        return list(connection.execute("SELECT id, value FROM records ORDER BY id"))


@given(
    values=_OPERATION_VALUES,
    preexisting_count=st.integers(min_value=0, max_value=4),
    commit=st.booleans(),
)
@settings(max_examples=100, deadline=None)
def test_property_17_managed_sqlite_transactions_are_atomic(
    values: list[str], preexisting_count: int, commit: bool
) -> None:
    """Generated bound writes remain invisible until commit or vanish on rollback.

    **Validates: Requirements 11.1, 11.2, 11.3, 11.5**
    """

    async def scenario(path: Path) -> None:
        initial_rows = [
            (-index, f"preexisting-{index}")
            for index in range(preexisting_count, 0, -1)
        ]
        inserted_rows = list(enumerate(values, start=1))
        with sqlite3.connect(path) as connection:
            connection.execute(
                "CREATE TABLE records (id INTEGER PRIMARY KEY, value TEXT NOT NULL UNIQUE)"
            )
            connection.executemany("INSERT INTO records (id, value) VALUES (?, ?)", initial_rows)

        adapter = ManagedSQLiteAdapter(
            path,
            statements={"insert": "INSERT INTO records (id, value) VALUES (?, ?)"},
        )
        transaction = await adapter.begin("property-atomic")
        try:
            for record in inserted_rows:
                await transaction.execute("insert", record)
                # A separate connection never sees a prefix of this transaction.
                assert _rows(path) == initial_rows

            if commit:
                await transaction.commit()
                assert _rows(path) == initial_rows + inserted_rows
            else:
                await transaction.rollback()
                assert _rows(path) == initial_rows
            assert not transaction.active
            assert tuple(trace.parameter_count for trace in transaction.traces) == (2,) * len(values)
        finally:
            await adapter.close()

    with TemporaryDirectory(dir=Path.cwd()) as directory:
        anyio.run(scenario, Path(directory) / "managed.sqlite")
