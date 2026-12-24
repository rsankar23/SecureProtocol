"""Hypothesis properties for durable journal and transaction invariants."""

from __future__ import annotations

import anyio
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from typing import Callable

import pytest
from hypothesis import given, settings, strategies as st

from secureprotocol import (
    AuditEvent,
    AuditEventType,
    JournalError,
    KeyPurpose,
    OperationOutcome,
    OutcomeStatus,
    SecurityProviderAccess,
    TransactionCoordinator,
    TransactionJournal,
    TransactionState,
)

_KEY = b"journal-property-integrity-key-material-0001"
_OLD = "2024-01-01T00:00:00Z"
_CUTOFF = datetime(2025, 1, 1, tzinfo=timezone.utc)
_WRITE_POINTS = (
    "approval_consumption",
    "call_budget_consumption",
    "audit_event",
    "audit_anchor",
    "operation_intent",
)
_PROTECTED_RECORD_KINDS = (
    "incomplete",
    "pending_approval",
    "pending_case",
    "checkpoint",
    "recovery_action",
    "unknown_outcome",
    "uncertain_timestamp",
)


class StaticKeyProvider:
    async def get_key(self, purpose: KeyPurpose) -> bytes:
        assert purpose is KeyPurpose.AUDIT_INTEGRITY
        return _KEY


def _providers() -> SecurityProviderAccess:
    return SecurityProviderAccess(key_provider=StaticKeyProvider())


def _dispatch_event(transaction_id: str, operation_id: str) -> AuditEvent:
    return AuditEvent(
        event_id=f"event-{operation_id}",
        session_id="property-session",
        transaction_id=transaction_id,
        operation_id=operation_id,
        timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        event_type=AuditEventType.DISPATCH,
        reason_code="dispatch_authorized",
        metadata={"operation_kind": "call_tool"},
    )


def _pre_dispatch_counts(path: Path) -> dict[str, int]:
    with sqlite3.connect(path) as connection:
        return {
            "approvals": connection.execute(
                "SELECT count(*) FROM approvals WHERE status = 'consumed'"
            ).fetchone()[0],
            "budget": connection.execute(
                "SELECT count(*) FROM journal_entries "
                "WHERE entry_type = 'call_budget_consumed'"
            ).fetchone()[0],
            "audit": connection.execute("SELECT count(*) FROM audit_events").fetchone()[0],
            "intent": connection.execute("SELECT count(*) FROM operation_intents").fetchone()[0],
        }


def _seed_approved_approval(path: Path, transaction_id: str, approval_id: str) -> None:
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            INSERT INTO approvals (approval_id, transaction_id, status, created_at, metadata_json)
            VALUES (?, ?, 'approved', ?, '{}')
            """,
            (approval_id, transaction_id, _OLD),
        )


@given(initial_calls=st.integers(min_value=1, max_value=30))
@settings(max_examples=100, deadline=None)
def test_property_3_budget_consumption_is_durable_and_never_refunded_by_ambiguity(
    initial_calls: int,
) -> None:
    """**Validates: Requirements 3.6, 3.7, 9.9, 9.10**"""

    async def scenario(path: Path) -> None:
        journal = await TransactionJournal.open(path, providers=_providers())
        transaction_id = "property-budget-transaction"
        operation_id = "property-budget-operation"
        intent_id = "property-budget-intent"
        dispatched: list[str] = []
        try:
            await journal.create_transaction(transaction_id)
            await journal.persist_pre_dispatch(
                transaction_id=transaction_id,
                intent_id=intent_id,
                operation_id=operation_id,
                grant_id="property-grant",
                remaining_calls=initial_calls - 1,
                audit_event=_dispatch_event(transaction_id, operation_id),
            )

            # Dispatch becomes eligible only after the durable budget entry exists.
            assert _pre_dispatch_counts(path)["budget"] == 1
            dispatched.append(operation_id)

            await journal.record_operation_outcome(
                OperationOutcome(
                    outcome_id="property-budget-unknown-outcome",
                    operation_id=operation_id,
                    status=OutcomeStatus.UNKNOWN,
                    reason_code="response_lost",
                    intent_id=intent_id,
                    reconciliation_case_id="property-budget-reconciliation",
                )
            )
            with sqlite3.connect(path) as connection:
                remaining = connection.execute(
                    "SELECT metadata_json FROM journal_entries "
                    "WHERE entry_type = 'call_budget_consumed'"
                ).fetchone()[0]
                refunds = connection.execute(
                    "SELECT count(*) FROM journal_entries WHERE entry_type LIKE '%refund%'"
                ).fetchone()[0]

            assert dispatched == [operation_id]
            assert f'"remaining_calls":{initial_calls - 1}' in remaining
            assert refunds == 0
            assert _pre_dispatch_counts(path)["budget"] == 1
        finally:
            await journal.close()

    with TemporaryDirectory(dir=Path.cwd()) as directory:
        anyio.run(scenario, Path(directory) / "journal.sqlite")


@given(
    failure_marker=st.sampled_from(
        (None,)
        + tuple(
            f"{phase}:{write_point}"
            for phase in ("before", "after")
            for write_point in _WRITE_POINTS
        )
    )
)
@settings(max_examples=100, deadline=None)
def test_property_14_pre_dispatch_security_state_is_atomic(
    failure_marker: str | None,
) -> None:
    """**Validates: Requirements 9.2, 9.3, 9.9, 9.10**"""

    async def scenario(path: Path) -> None:
        journal = await TransactionJournal.open(path, providers=_providers())
        transaction_id = "property-atomic-transaction"
        operation_id = "property-atomic-operation"
        approval_id = "property-atomic-approval"
        dispatches: list[str] = []
        try:
            await journal.create_transaction(transaction_id)
            _seed_approved_approval(path, transaction_id, approval_id)

            def inject_failure(marker: str) -> None:
                if marker == failure_marker:
                    raise OSError(f"injected failure at {marker}")

            if failure_marker is None:
                await journal.persist_pre_dispatch(
                    transaction_id=transaction_id,
                    intent_id="property-atomic-intent",
                    operation_id=operation_id,
                    grant_id="property-grant",
                    remaining_calls=0,
                    approval_id=approval_id,
                    audit_event=_dispatch_event(transaction_id, operation_id),
                    failure_injector=inject_failure,
                )
                dispatches.append(operation_id)
                assert _pre_dispatch_counts(path) == {
                    "approvals": 1,
                    "budget": 1,
                    "audit": 1,
                    "intent": 1,
                }
            else:
                with pytest.raises(JournalError, match="journal write failed"):
                    await journal.persist_pre_dispatch(
                        transaction_id=transaction_id,
                        intent_id="property-atomic-intent",
                        operation_id=operation_id,
                        grant_id="property-grant",
                        remaining_calls=0,
                        approval_id=approval_id,
                        audit_event=_dispatch_event(transaction_id, operation_id),
                        failure_injector=inject_failure,
                    )
                assert _pre_dispatch_counts(path) == {
                    "approvals": 0,
                    "budget": 0,
                    "audit": 0,
                    "intent": 0,
                }

            assert dispatches == ([operation_id] if failure_marker is None else [])
        finally:
            await journal.close()

    with TemporaryDirectory(dir=Path.cwd()) as directory:
        anyio.run(scenario, Path(directory) / "journal.sqlite")


@given(
    unresolved=st.sets(
        st.sampled_from(("approval:operation", "reconciliation:operation")),
        max_size=2,
    )
)
@settings(max_examples=100, deadline=None)
def test_property_15_commit_is_gated_by_unresolved_human_state(
    unresolved: set[str],
) -> None:
    """**Validates: Requirements 9.5, 9.6**"""

    async def scenario(path: Path) -> None:
        journal = await TransactionJournal.open(path, providers=_providers())
        try:
            coordinator = TransactionCoordinator(journal)
            transaction = await coordinator.begin("property-commit-transaction")
            for reason in unresolved:
                await transaction.mark_pending(reason)

            result = await transaction.commit()
            snapshot = await transaction.snapshot()
            if unresolved:
                assert result is TransactionState.AWAITING_HUMAN
                assert snapshot.state is TransactionState.AWAITING_HUMAN
                assert snapshot.pending_reasons == frozenset(unresolved)
            else:
                assert result is TransactionState.COMMITTED
                assert snapshot.state is TransactionState.COMMITTED
        finally:
            await journal.close()

    with TemporaryDirectory(dir=Path.cwd()) as directory:
        anyio.run(scenario, Path(directory) / "journal.sqlite")


def _seed_retention_records(path: Path, protected: set[str]) -> set[str]:
    expected_ids = {"eligible"}
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            INSERT INTO transactions (transaction_id, status, created_at, updated_at)
            VALUES ('eligible', 'committed', ?, ?)
            """,
            (_OLD, _OLD),
        )
        for record_kind in protected:
            transaction_id = f"protected-{record_kind}"
            expected_ids.add(transaction_id)
            status = "active" if record_kind == "incomplete" else "committed"
            created_at = "not-a-timestamp" if record_kind == "uncertain_timestamp" else _OLD
            connection.execute(
                """
                INSERT INTO transactions (transaction_id, status, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (transaction_id, status, created_at, _OLD),
            )
            if record_kind == "pending_approval":
                connection.execute(
                    """
                    INSERT INTO approvals (approval_id, transaction_id, status, created_at, metadata_json)
                    VALUES (?, ?, 'pending', ?, '{}')
                    """,
                    (f"approval-{record_kind}", transaction_id, _OLD),
                )
            elif record_kind == "pending_case":
                connection.execute(
                    """
                    INSERT INTO reconciliation_cases
                        (case_id, transaction_id, status, created_at, metadata_json)
                    VALUES (?, ?, 'pending', ?, '{}')
                    """,
                    (f"case-{record_kind}", transaction_id, _OLD),
                )
            elif record_kind == "checkpoint":
                connection.execute(
                    """
                    INSERT INTO checkpoints
                        (checkpoint_id, transaction_id, protected_reference_id, created_at, metadata_json)
                    VALUES (?, ?, 'protected-reference', ?, '{}')
                    """,
                    (f"checkpoint-{record_kind}", transaction_id, _OLD),
                )
            elif record_kind == "recovery_action":
                connection.execute(
                    """
                    INSERT INTO recovery_actions
                        (action_id, transaction_id, case_id, status, created_at, metadata_json)
                    VALUES (?, ?, NULL, 'pending', ?, '{}')
                    """,
                    (f"action-{record_kind}", transaction_id, _OLD),
                )
            elif record_kind == "unknown_outcome":
                intent_id = f"intent-{record_kind}"
                connection.execute(
                    """
                    INSERT INTO operation_intents
                        (intent_id, transaction_id, operation_id, created_at, metadata_json)
                    VALUES (?, ?, 'operation', ?, '{}')
                    """,
                    (intent_id, transaction_id, _OLD),
                )
                connection.execute(
                    """
                    INSERT INTO operation_outcomes
                        (outcome_id, intent_id, status, created_at, metadata_json)
                    VALUES (?, ?, 'unknown', ?, '{}')
                    """,
                    (f"outcome-{record_kind}", intent_id, _OLD),
                )
    return expected_ids


def _journal_text(path: Path) -> str:
    return "".join(
        candidate.read_text(errors="ignore")
        for candidate in (path, Path(f"{path}-wal"), Path(f"{path}-shm"))
        if candidate.exists()
    )


@given(
    linked_path=st.booleans(),
    protected=st.sets(st.sampled_from(_PROTECTED_RECORD_KINDS)),
    secret_suffix=st.integers(min_value=0, max_value=10**9),
)
@settings(max_examples=100, deadline=None)
def test_property_26_journal_safety_and_retention_preserve_protected_state(
    linked_path: bool,
    protected: set[str],
    secret_suffix: int,
) -> None:
    """**Validates: Requirements 18.2, 18.3, 18.6, 18.7**"""

    async def scenario(root: Path) -> None:
        path = root / "journal.sqlite"
        if linked_path:
            target = root / "target.sqlite"
            target.touch(mode=0o600)
            path.symlink_to(target)
            with pytest.raises(JournalError):
                await TransactionJournal.open(path, providers=_providers())
            return

        journal = await TransactionJournal.open(path, providers=_providers())
        secret = f"raw-secret-{secret_suffix}"
        try:
            expected_ids = _seed_retention_records(path, protected)
            await journal.append_audit_event(
                AuditEvent(
                    event_id="property-secret-event",
                    session_id="property-session",
                    timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
                    event_type=AuditEventType.DECISION,
                    reason_code="policy_allow",
                    metadata={
                        "payload": secret,
                        "arguments": {"credential": secret},
                        "key_material": secret,
                    },
                )
            )
            assert secret not in _journal_text(path)

            result = await journal.retain(_CUTOFF, retention_id="property-retention")
            with sqlite3.connect(path) as connection:
                remaining_ids = {
                    row[0] for row in connection.execute("SELECT transaction_id FROM transactions")
                }

            assert "eligible" not in remaining_ids
            assert remaining_ids == expected_ids - {"eligible"}
            assert result.removed_transactions == 1
            await journal.verify_integrity()
        finally:
            await journal.close()

    with TemporaryDirectory(dir=Path.cwd()) as directory:
        root = Path(directory)
        os.chmod(root, 0o700)
        anyio.run(scenario, root)
