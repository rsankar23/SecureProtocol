"""Restricted local SQLite storage for SecureProtocol transactions and auditing.

The journal deliberately stores only durable identifiers, state, and already-redacted
metadata. It never accepts raw operation arguments, payloads, credentials, or key
material. Audit events are sealed with a caller-provided key obtained transiently
from :class:`SecurityProviderAccess`; the key is neither stored in this database
nor retained by the journal object.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import sqlite3
import stat
from types import MappingProxyType
from threading import RLock
from typing import Any, TypeVar
from uuid import uuid4

from .approval import ApprovalBinding, ApprovalStatus
from .audit import _safe_metadata
from .audit_integrity import (
    AuditChainHead,
    AuditIntegrityAnchor,
    create_audit_integrity_anchor,
    seal_audit_event,
    verify_audit_chain,
)
from .errors import JournalError, ModelValidationError
from .models import AuditEvent, AuditEventType, OperationOutcome, OutcomeStatus
from .providers import KeyPurpose, SecurityProviderAccess
from .state import Checkpoint

_SCHEMA_VERSION = 2
_CURRENT_ANCHOR_NAME = "current_chain_head"
_RETENTION_START_ANCHOR_NAME = "retention_chain_start"
_SEQUENCE_NAME = "journal_entry"
_SQLITE_WRITE_RESERVATION_BYTES = 4_096
_T = TypeVar("_T")
_TERMINAL_TRANSACTION_STATUSES = frozenset({"committed", "rolled_back", "compensated", "closed"})
_TERMINAL_APPROVAL_STATUSES = frozenset({"consumed", "denied", "expired", "voided"})
_TERMINAL_RECONCILIATION_STATUSES = frozenset({"resolved", "closed"})


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    """A durable checkpoint metadata record with no inline secret values."""

    checkpoint_id: str
    transaction_id: str
    checkpoint: Checkpoint


@dataclass(frozen=True, slots=True)
class RecoveredOperation:
    """One durable intent and its terminal execution outcome after recovery."""

    intent_id: str
    operation_id: str
    outcome: OperationOutcome
    dependencies: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ReconciliationCaseRecord:
    """Immutable durable facts and state for one reconciliation case."""

    case_id: str
    transaction_id: str
    status: str
    original_outcome: OperationOutcome
    metadata: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class RecoveredPendingCase:
    """One durable unresolved approval or reconciliation blocker."""

    kind: str
    record_id: str
    operation_id: str | None


@dataclass(frozen=True, slots=True)
class RecoveredTransaction:
    """A nonterminal transaction reconstructed without replaying its intents."""

    transaction_id: str
    status: str
    operations: tuple[RecoveredOperation, ...]
    pending_cases: tuple[RecoveredPendingCase, ...] = ()


@dataclass(frozen=True, slots=True)
class RetentionResult:
    """Durable summary of one conservative journal retention run."""

    retention_id: str
    cutoff: datetime
    removed_transactions: int
    removed_audit_events: int
    removed_records: int
    audit_sequence_start: int | None
    audit_sequence_end: int | None
    anchor_name: str | None


class TransactionJournal:
    """A current-user-only SQLite transaction journal.

    Instances are created with :meth:`open`, which validates the path, enables
    SQLite foreign keys and WAL mode, migrates the schema, and verifies the
    persisted audit chain before returning. Public writes run in short SQLite
    transactions and do not expose a raw SQL interface to callers.
    """

    __slots__ = ("_connection", "_lock", "_max_storage_bytes", "_path", "_providers")

    def __init__(
        self,
        *,
        connection: sqlite3.Connection,
        path: Path,
        providers: SecurityProviderAccess,
        max_storage_bytes: int | None,
    ) -> None:
        self._connection = connection
        self._lock = RLock()
        self._max_storage_bytes = max_storage_bytes
        self._path = path
        self._providers = providers

    def __repr__(self) -> str:
        return f"TransactionJournal(path={str(self._path)!r})"

    @property
    def path(self) -> Path:
        """Return the validated journal path without opening a database handle."""

        return self._path

    @property
    def max_storage_bytes(self) -> int | None:
        """Return the configured storage ceiling for new side-effecting work."""

        return self._max_storage_bytes

    async def storage_bytes(self) -> int:
        """Return durable SQLite and WAL bytes used by this journal."""

        return await asyncio.to_thread(_journal_storage_bytes, self._path)

    @classmethod
    async def open(
        cls,
        path: str | os.PathLike[str],
        *,
        providers: SecurityProviderAccess,
        max_storage_bytes: int | None = None,
    ) -> "TransactionJournal":
        """Open a journal only after verifying its keyed audit integrity chain.

        Missing or invalid audit key material fails before a journal is returned.
        This prevents callers from treating a journal with unverifiable history as
        usable for side-effecting work.
        """

        if not isinstance(providers, SecurityProviderAccess):
            raise TypeError("providers must be a SecurityProviderAccess")
        if max_storage_bytes is not None:
            if isinstance(max_storage_bytes, bool) or not isinstance(max_storage_bytes, int):
                raise ModelValidationError("max_storage_bytes must be a positive integer when supplied")
            if max_storage_bytes <= 0:
                raise ModelValidationError("max_storage_bytes must be a positive integer when supplied")
        key = await providers.get_key(KeyPurpose.AUDIT_INTEGRITY)
        return await asyncio.to_thread(
            cls._open_verified, path, providers, key, max_storage_bytes
        )

    @classmethod
    def _open_verified(
        cls,
        raw_path: str | os.PathLike[str],
        providers: SecurityProviderAccess,
        key: bytes,
        max_storage_bytes: int | None,
    ) -> "TransactionJournal":
        path = _validated_journal_path(raw_path)
        connection: sqlite3.Connection | None = None
        try:
            connection = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
            connection.row_factory = sqlite3.Row
            os.chmod(path, 0o600)
            _validate_regular_owned_file(path)
            _configure_connection(connection)
            _migrate(connection, key)
            _verify_persisted_chain(connection, key)
            return cls(
                connection=connection,
                path=path,
                providers=providers,
                max_storage_bytes=max_storage_bytes,
            )
        except Exception:
            if connection is not None:
                connection.close()
            raise

    async def close(self) -> None:
        """Close the SQLite connection without blocking the caller's event loop."""

        await asyncio.to_thread(self._close)

    def _close(self) -> None:
        with self._lock:
            self._connection.close()

    async def create_transaction(self, transaction_id: str, *, status: str = "active") -> None:
        """Persist a unique transaction's initial state."""

        _identifier(transaction_id, "transaction_id")
        _identifier(status, "status")
        await asyncio.to_thread(self._create_transaction, transaction_id, status)

    def _create_transaction(self, transaction_id: str, status: str) -> None:
        now = _utc_now()
        self._write(
            lambda connection: connection.execute(
                """
                INSERT INTO transactions (transaction_id, status, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (transaction_id, status, now, now),
            )
        )

    async def create_approval(
        self, binding: ApprovalBinding, *, operation_id: str | None = None
    ) -> None:
        """Durably create a pending, exact approval request.

        ``operation_id`` links the pending request to a coordinator operation so
        restart recovery can block only its dependent work. It is an identifier,
        never raw operation arguments or reviewer display content.
        """

        if not isinstance(binding, ApprovalBinding):
            raise TypeError("binding must be an ApprovalBinding")
        if operation_id is not None:
            _identifier(operation_id, "operation_id")
        metadata = {
            "server_id": binding.server_id,
            "operation": binding.operation,
            "canonical_argument_digest": binding.canonical_argument_digest,
            "operation_class": binding.operation_class.value,
            "grant_id": binding.grant_id,
            "policy_version": binding.policy_version,
            "effect_contract_version": binding.effect_contract_version,
            "configuration_version": binding.configuration_version,
            "session_risk_digest": binding.session_risk_digest,
            "expires_at": binding.expires_at.isoformat(),
        }
        if operation_id is not None:
            metadata["operation_id"] = operation_id
        await asyncio.to_thread(self._create_approval, binding, metadata)

    def _create_approval(self, binding: ApprovalBinding, metadata: Mapping[str, Any]) -> None:
        def operation(connection: sqlite3.Connection) -> None:
            try:
                connection.execute(
                    """
                    INSERT INTO approvals
                        (approval_id, transaction_id, status, created_at, metadata_json)
                    VALUES (?, ?, 'pending', ?, ?)
                    """,
                    (
                        binding.approval_id,
                        binding.transaction_id,
                        _utc_now(),
                        json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise JournalError("approval identifier is already persisted") from exc

        self._write(operation)

    async def record_approval_decision(
        self,
        approval_id: str,
        *,
        approved: bool,
        reviewer_id: str,
        reviewer_reason: str | None,
        decided_at: datetime,
    ) -> None:
        """Persist one handler-attributed approval or denial decision."""

        _identifier(approval_id, "approval_id")
        _identifier(reviewer_id, "reviewer_id")
        if reviewer_reason is not None:
            _identifier(reviewer_reason, "reviewer_reason")
        if not isinstance(decided_at, datetime) or decided_at.tzinfo is None:
            raise ModelValidationError("decided_at must be a timezone-aware datetime")
        status = "approved" if approved else "denied"
        await asyncio.to_thread(
            self._record_approval_transition,
            approval_id,
            status,
            {
                "reviewer_id": reviewer_id,
                "reviewer_reason": reviewer_reason,
                "decided_at": decided_at.astimezone(timezone.utc).isoformat(),
            },
            ("pending",),
        )

    async def expire_approval(self, approval_id: str) -> None:
        """Persist terminal expiry for an unconsumed approval."""

        _identifier(approval_id, "approval_id")
        await asyncio.to_thread(
            self._record_approval_transition,
            approval_id,
            "expired",
            {},
            ("pending", "approved", "expired"),
        )

    async def void_approval(self, approval_id: str, *, changed_fields: frozenset[str]) -> None:
        """Persist stale-context invalidation before any dispatch can occur."""

        _identifier(approval_id, "approval_id")
        if not changed_fields or any(not isinstance(field, str) or not field for field in changed_fields):
            raise ModelValidationError("changed_fields must contain binding field names")
        await asyncio.to_thread(
            self._record_approval_transition,
            approval_id,
            "voided",
            {"voided_fields": sorted(changed_fields)},
            ("pending", "approved"),
        )

    def _record_approval_transition(
        self,
        approval_id: str,
        status: str,
        additions: Mapping[str, Any],
        allowed_current: tuple[str, ...],
    ) -> None:
        def operation(connection: sqlite3.Connection) -> None:
            row = connection.execute(
                "SELECT metadata_json FROM approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
            if row is None:
                raise JournalError("approval does not exist")
            metadata = _metadata_object(row[0], "approval")
            metadata.update(additions)
            placeholders = ", ".join("?" for _ in allowed_current)
            result = connection.execute(
                f"UPDATE approvals SET status = ?, metadata_json = ? WHERE approval_id = ? "
                f"AND status IN ({placeholders})",
                (
                    status,
                    json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
                    approval_id,
                    *allowed_current,
                ),
            )
            if result.rowcount != 1:
                raise JournalError("approval is not in a transitionable state")

        self._write(operation)

    async def update_transaction_status(self, transaction_id: str, status: str) -> None:
        """Persist a known transaction's lifecycle state without exposing SQL."""

        _identifier(transaction_id, "transaction_id")
        _identifier(status, "status")
        await asyncio.to_thread(self._update_transaction_status, transaction_id, status)

    def _update_transaction_status(self, transaction_id: str, status: str) -> None:
        now = _utc_now()

        def operation(connection: sqlite3.Connection) -> None:
            cursor = connection.execute(
                """
                UPDATE transactions SET status = ?, updated_at = ?
                WHERE transaction_id = ?
                """,
                (status, now, transaction_id),
            )
            if cursor.rowcount != 1:
                raise JournalError("transaction does not exist")

        self._write(operation)

    async def persist_checkpoint(
        self,
        *,
        checkpoint_id: str,
        transaction_id: str,
        checkpoint: Checkpoint,
    ) -> CheckpointRecord:
        """Persist safe checkpoint metadata before a dependent state mutation.

        Protected secret values stay in the application-owned protected store;
        the journal receives only their opaque references.
        """

        _identifier(checkpoint_id, "checkpoint_id")
        _identifier(transaction_id, "transaction_id")
        if not isinstance(checkpoint, Checkpoint):
            raise TypeError("checkpoint must be a Checkpoint")
        return await asyncio.to_thread(
            self._persist_checkpoint, checkpoint_id, transaction_id, checkpoint
        )

    def _persist_checkpoint(
        self, checkpoint_id: str, transaction_id: str, checkpoint: Checkpoint
    ) -> CheckpointRecord:
        metadata = {"checkpoint": checkpoint.to_dict()}
        references = tuple(checkpoint.protected_secrets.values())
        protected_reference_id = references[0].reference_id if len(references) == 1 else None

        def operation(connection: sqlite3.Connection) -> CheckpointRecord:
            transaction = connection.execute(
                "SELECT transaction_id FROM transactions WHERE transaction_id = ?", (transaction_id,)
            ).fetchone()
            if transaction is None:
                raise JournalError("checkpoint references an unknown transaction")
            connection.execute(
                """
                INSERT INTO checkpoints
                    (checkpoint_id, transaction_id, protected_reference_id, created_at, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    checkpoint_id,
                    transaction_id,
                    protected_reference_id,
                    _utc_now(),
                    json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
                ),
            )
            return CheckpointRecord(
                checkpoint_id=checkpoint_id, transaction_id=transaction_id, checkpoint=checkpoint
            )

        return self._write(operation)

    async def get_checkpoint(self, checkpoint_id: str) -> CheckpointRecord:
        """Load one durable checkpoint and validate its complete metadata."""

        _identifier(checkpoint_id, "checkpoint_id")
        return await asyncio.to_thread(self._get_checkpoint, checkpoint_id)

    def _get_checkpoint(self, checkpoint_id: str) -> CheckpointRecord:
        def operation(connection: sqlite3.Connection) -> CheckpointRecord:
            row = connection.execute(
                "SELECT transaction_id, metadata_json FROM checkpoints WHERE checkpoint_id = ?",
                (checkpoint_id,),
            ).fetchone()
            if row is None:
                raise JournalError("checkpoint does not exist")
            metadata = _metadata_object(row["metadata_json"], "checkpoint")
            raw_checkpoint = metadata.get("checkpoint")
            if not isinstance(raw_checkpoint, Mapping):
                raise JournalError("checkpoint metadata is invalid")
            try:
                checkpoint = Checkpoint.from_dict(raw_checkpoint)
            except ModelValidationError as exc:
                raise JournalError("checkpoint metadata is invalid") from exc
            return CheckpointRecord(
                checkpoint_id=checkpoint_id,
                transaction_id=str(row["transaction_id"]),
                checkpoint=checkpoint,
            )

        return self._write(operation)

    async def create_checkpoint_restore_case(
        self,
        *,
        case_id: str,
        transaction_id: str,
        checkpoint_id: str,
        reason_code: str,
    ) -> None:
        """Durably escalate a failed checkpoint restoration for human review."""

        for value, field_name in (
            (case_id, "case_id"),
            (transaction_id, "transaction_id"),
            (checkpoint_id, "checkpoint_id"),
            (reason_code, "reason_code"),
        ):
            _identifier(value, field_name)
        await asyncio.to_thread(
            self._create_checkpoint_restore_case,
            case_id,
            transaction_id,
            checkpoint_id,
            reason_code,
        )

    def _create_checkpoint_restore_case(
        self,
        case_id: str,
        transaction_id: str,
        checkpoint_id: str,
        reason_code: str,
    ) -> None:
        def operation(connection: sqlite3.Connection) -> None:
            checkpoint = connection.execute(
                "SELECT transaction_id FROM checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)
            ).fetchone()
            if checkpoint is None or str(checkpoint["transaction_id"]) != transaction_id:
                raise JournalError("checkpoint reconciliation references an unknown transaction checkpoint")
            connection.execute(
                """
                INSERT OR IGNORE INTO reconciliation_cases
                    (case_id, transaction_id, status, created_at, metadata_json)
                VALUES (?, ?, 'pending', ?, ?)
                """,
                (
                    case_id,
                    transaction_id,
                    _utc_now(),
                    json.dumps(
                        {
                            "kind": "checkpoint_restore",
                            "checkpoint_id": checkpoint_id,
                            "reason_code": reason_code,
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    ),
                ),
            )

        self._write(operation)

    async def resolve_checkpoint_restore_case(
        self,
        *,
        case_id: str,
        action_id: str,
        reviewer_id: str,
        reviewer_reason: str | None = None,
    ) -> None:
        """Record a human resolution for a failed local checkpoint restore.

        This resolution does not claim that the earlier restore succeeded; it
        only closes the durable blocker after the reviewer selects the next
        local recovery step outside the original failed attempt.
        """

        for value, field_name in (
            (case_id, "case_id"),
            (action_id, "action_id"),
            (reviewer_id, "reviewer_id"),
        ):
            _identifier(value, field_name)
        if reviewer_reason is not None:
            _identifier(reviewer_reason, "reviewer_reason")
        await asyncio.to_thread(
            self._resolve_checkpoint_restore_case,
            case_id,
            action_id,
            reviewer_id,
            reviewer_reason,
        )

    def _resolve_checkpoint_restore_case(
        self, case_id: str, action_id: str, reviewer_id: str, reviewer_reason: str | None
    ) -> None:
        def operation(connection: sqlite3.Connection) -> None:
            case = connection.execute(
                "SELECT transaction_id, status, metadata_json FROM reconciliation_cases WHERE case_id = ?",
                (case_id,),
            ).fetchone()
            if case is None:
                raise JournalError("checkpoint reconciliation case does not exist")
            if case["status"] != "pending":
                raise JournalError("checkpoint reconciliation case is already resolved")
            metadata = _metadata_object(case["metadata_json"], "checkpoint reconciliation case")
            if metadata.get("kind") != "checkpoint_restore":
                raise JournalError("reconciliation case is not a checkpoint restore case")
            resolution = {
                "action": "manual_checkpoint_reconciliation",
                "reviewer_id": reviewer_id,
                "reviewer_reason": reviewer_reason,
                "resolved_at": _utc_now(),
            }
            metadata["resolution"] = resolution
            connection.execute(
                "UPDATE reconciliation_cases SET status = 'resolved', metadata_json = ? WHERE case_id = ?",
                (json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), sort_keys=True), case_id),
            )
            connection.execute(
                """INSERT INTO recovery_actions
                    (action_id, transaction_id, case_id, status, created_at, metadata_json)
                VALUES (?, ?, ?, 'completed', ?, ?)""",
                (
                    action_id,
                    case["transaction_id"],
                    case_id,
                    _utc_now(),
                    json.dumps(resolution, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
                ),
            )

        self._write(operation)

    async def create_workspace_conflict_case(
        self,
        *,
        case_id: str,
        transaction_id: str,
        reason_code: str,
    ) -> None:
        """Persist a workspace conflict without allowing automatic overwrite."""

        for value, field_name in (
            (case_id, "case_id"),
            (transaction_id, "transaction_id"),
            (reason_code, "reason_code"),
        ):
            _identifier(value, field_name)
        await asyncio.to_thread(
            self._create_workspace_conflict_case, case_id, transaction_id, reason_code
        )

    def _create_workspace_conflict_case(
        self, case_id: str, transaction_id: str, reason_code: str
    ) -> None:
        def operation(connection: sqlite3.Connection) -> None:
            transaction = connection.execute(
                "SELECT 1 FROM transactions WHERE transaction_id = ?", (transaction_id,)
            ).fetchone()
            if transaction is None:
                raise JournalError("workspace reconciliation references an unknown transaction")
            connection.execute(
                """
                INSERT OR IGNORE INTO reconciliation_cases
                    (case_id, transaction_id, status, created_at, metadata_json)
                VALUES (?, ?, 'pending', ?, ?)
                """,
                (
                    case_id,
                    transaction_id,
                    _utc_now(),
                    json.dumps(
                        {"kind": "workspace_conflict", "reason_code": reason_code},
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    ),
                ),
            )

        self._write(operation)

    async def record_managed_sqlite_failure(
        self,
        *,
        transaction_id: str,
        failure_id: str,
        recovery_action_id: str,
        reason_code: str,
        failure_injector: Callable[[str], None] | None = None,
    ) -> None:
        """Atomically prepare recovery before a managed SQLite rollback.

        The durable failure entry, transaction rollback state, and pending
        recovery action are one journal transaction.  Callers invoke this before
        rolling back the separate application-managed SQLite connection.  If any
        journal write fails, none of these records becomes visible.

        ``failure_injector`` is a failure-injection seam for focused tests.  It
        receives ``before:<write>`` and ``after:<write>`` markers.
        """

        for value, field_name in (
            (transaction_id, "transaction_id"),
            (failure_id, "failure_id"),
            (recovery_action_id, "recovery_action_id"),
            (reason_code, "reason_code"),
        ):
            _identifier(value, field_name)
        if failure_injector is not None and not callable(failure_injector):
            raise TypeError("failure_injector must be callable")
        await asyncio.to_thread(
            self._record_managed_sqlite_failure,
            transaction_id,
            failure_id,
            recovery_action_id,
            reason_code,
            failure_injector,
        )

    def _record_managed_sqlite_failure(
        self,
        transaction_id: str,
        failure_id: str,
        recovery_action_id: str,
        reason_code: str,
        failure_injector: Callable[[str], None] | None,
    ) -> None:
        def write(
            connection: sqlite3.Connection,
            point: str,
            statement: str,
            parameters: tuple[object, ...],
        ) -> sqlite3.Cursor:
            if failure_injector is not None:
                failure_injector(f"before:{point}")
            cursor = connection.execute(statement, parameters)
            if failure_injector is not None:
                failure_injector(f"after:{point}")
            return cursor

        def operation(connection: sqlite3.Connection) -> None:
            transaction = connection.execute(
                "SELECT status FROM transactions WHERE transaction_id = ?", (transaction_id,)
            ).fetchone()
            if transaction is None:
                raise JournalError("managed SQLite failure references an unknown transaction")
            if str(transaction["status"]) not in {"active", "rolling_back"}:
                raise JournalError("managed SQLite failure cannot initiate rollback from this transaction state")

            now = _utc_now()
            write(
                connection,
                "managed_sqlite_failure",
                """
                INSERT INTO journal_entries
                    (transaction_id, entry_type, created_at, metadata_json)
                VALUES (?, 'managed_sqlite_failure', ?, ?)
                """,
                (
                    transaction_id,
                    now,
                    json.dumps(
                        {"failure_id": failure_id, "reason_code": reason_code},
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    ),
                ),
            )
            write(
                connection,
                "managed_sqlite_rollback_state",
                """
                UPDATE transactions SET status = 'rolling_back', updated_at = ?
                WHERE transaction_id = ?
                """,
                (now, transaction_id),
            )
            write(
                connection,
                "managed_sqlite_recovery_outbox",
                """
                INSERT INTO recovery_actions
                    (action_id, transaction_id, case_id, status, created_at, metadata_json)
                VALUES (?, ?, NULL, 'pending', ?, ?)
                """,
                (
                    recovery_action_id,
                    transaction_id,
                    now,
                    json.dumps(
                        {
                            "failure_id": failure_id,
                            "kind": "managed_sqlite_rollback",
                            "reason_code": reason_code,
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    ),
                ),
            )

        self._write(operation)

    async def allocate_sequence(self, *, name: str = _SEQUENCE_NAME) -> int:
        """Allocate a durable monotonically increasing sequence atomically."""

        _identifier(name, "sequence name")
        return await asyncio.to_thread(self._allocate_sequence, name)

    def _allocate_sequence(self, name: str) -> int:
        def operation(connection: sqlite3.Connection) -> int:
            row = connection.execute(
                "SELECT next_value FROM sequence_allocations WHERE name = ?", (name,)
            ).fetchone()
            if row is None:
                value = 1
                connection.execute(
                    "INSERT INTO sequence_allocations (name, next_value) VALUES (?, ?)",
                    (name, 2),
                )
                return value
            value = int(row["next_value"])
            connection.execute(
                "UPDATE sequence_allocations SET next_value = ? WHERE name = ?",
                (value + 1, name),
            )
            return value

        return self._write(operation)

    async def append_audit_event(self, event: AuditEvent) -> AuditEvent:
        """Redact, seal, and atomically persist an audit event and new head anchor."""

        if not isinstance(event, AuditEvent):
            raise TypeError("event must be an AuditEvent")
        key = await self._providers.get_key(KeyPurpose.AUDIT_INTEGRITY)
        return await asyncio.to_thread(self._append_audit_event, event, key)

    def _append_audit_event(self, event: AuditEvent, key: bytes) -> AuditEvent:
        safe_event = replace(event, metadata=_safe_metadata(event.metadata))

        def operation(connection: sqlite3.Connection) -> AuditEvent:
            anchor = _read_current_anchor(connection)
            if anchor is None:
                raise JournalError("journal integrity anchor is missing")
            head = anchor.head
            sealed = seal_audit_event(safe_event, key=key, previous=head)
            connection.execute(
                """
                INSERT INTO audit_events (
                    event_id, session_id, transaction_id, operation_id, timestamp,
                    event_type, reason_code, sequence, previous_digest, current_digest,
                    payload_digest, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                _audit_event_values(sealed),
            )
            new_anchor = create_audit_integrity_anchor(
                AuditChainHead.from_event(sealed), key=key
            )
            connection.execute(
                """
                UPDATE integrity_anchors
                SET sequence = ?, digest = ?, anchor_digest = ?, created_at = ?
                WHERE anchor_name = ?
                """,
                (
                    new_anchor.sequence,
                    new_anchor.digest,
                    new_anchor.anchor_digest,
                    _utc_now(),
                    _CURRENT_ANCHOR_NAME,
                ),
            )
            return sealed

        return self._write(operation)

    async def persist_pre_dispatch(
        self,
        *,
        transaction_id: str,
        intent_id: str,
        operation_id: str,
        grant_id: str,
        remaining_calls: int,
        audit_event: AuditEvent,
        approval_id: str | None = None,
        intent_metadata: Mapping[str, Any] | None = None,
        failure_injector: Callable[[str], None] | None = None,
    ) -> AuditEvent:
        """Persist all mandatory side-effecting dispatch records together.

        The transaction consumes an existing approved approval when supplied,
        records one Call_Budget unit, seals required dispatch audit metadata, and
        creates the intent.  A failure at any write boundary rolls every record
        back, so callers must dispatch only after this method returns.

        ``failure_injector`` exists solely to exercise SQLite rollback boundaries
        in failure-injection tests.  It receives ``before:<write>`` and
        ``after:<write>`` markers and must raise to simulate a write failure.
        """

        for value, field_name in (
            (transaction_id, "transaction_id"),
            (intent_id, "intent_id"),
            (operation_id, "operation_id"),
            (grant_id, "grant_id"),
        ):
            _identifier(value, field_name)
        if approval_id is not None:
            _identifier(approval_id, "approval_id")
        if isinstance(remaining_calls, bool) or not isinstance(remaining_calls, int):
            raise ModelValidationError("remaining_calls must be a non-negative integer")
        if remaining_calls < 0:
            raise ModelValidationError("remaining_calls must be a non-negative integer")
        if not isinstance(audit_event, AuditEvent):
            raise TypeError("audit_event must be an AuditEvent")
        if audit_event.event_type is not AuditEventType.DISPATCH:
            raise ModelValidationError("pre-dispatch audit event must have dispatch type")
        if audit_event.transaction_id != transaction_id:
            raise ModelValidationError("audit event transaction_id must match the intent")
        if audit_event.operation_id != operation_id:
            raise ModelValidationError("audit event operation_id must match the intent")
        if failure_injector is not None and not callable(failure_injector):
            raise TypeError("failure_injector must be callable")

        key = await self._providers.get_key(KeyPurpose.AUDIT_INTEGRITY)
        return await asyncio.to_thread(
            self._persist_pre_dispatch,
            transaction_id,
            intent_id,
            operation_id,
            grant_id,
            remaining_calls,
            audit_event,
            approval_id,
            _safe_metadata(intent_metadata),
            key,
            failure_injector,
        )

    def _persist_pre_dispatch(
        self,
        transaction_id: str,
        intent_id: str,
        operation_id: str,
        grant_id: str,
        remaining_calls: int,
        audit_event: AuditEvent,
        approval_id: str | None,
        intent_metadata: Mapping[str, Any],
        key: bytes,
        failure_injector: Callable[[str], None] | None,
    ) -> AuditEvent:
        safe_event = replace(audit_event, metadata=_safe_metadata(audit_event.metadata))
        safe_intent_metadata = dict(intent_metadata)
        safe_intent_metadata.update(
            {
                "grant_id": grant_id,
                "approval_id": approval_id,
                "remaining_calls": remaining_calls,
            }
        )

        def write(
            connection: sqlite3.Connection,
            point: str,
            statement: str,
            parameters: tuple[object, ...],
        ) -> sqlite3.Cursor:
            if failure_injector is not None:
                failure_injector(f"before:{point}")
            cursor = connection.execute(statement, parameters)
            if failure_injector is not None:
                failure_injector(f"after:{point}")
            return cursor

        def operation(connection: sqlite3.Connection) -> AuditEvent:
            self._ensure_side_effecting_capacity()
            if approval_id is not None:
                approval = write(
                    connection,
                    "approval_consumption",
                    """
                    UPDATE approvals SET status = 'consumed'
                    WHERE approval_id = ? AND transaction_id = ? AND status = 'approved'
                    """,
                    (approval_id, transaction_id),
                )
                if approval.rowcount != 1:
                    raise JournalError("approved approval does not exist or is not consumable")

            write(
                connection,
                "call_budget_consumption",
                """
                INSERT INTO journal_entries
                    (transaction_id, entry_type, created_at, metadata_json)
                VALUES (?, 'call_budget_consumed', ?, ?)
                """,
                (
                    transaction_id,
                    _utc_now(),
                    json.dumps(
                        {
                            "grant_id": grant_id,
                            "operation_id": operation_id,
                            "remaining_calls": remaining_calls,
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    ),
                ),
            )

            anchor = _read_current_anchor(connection)
            if anchor is None:
                raise JournalError("journal integrity anchor is missing")
            sealed = seal_audit_event(safe_event, key=key, previous=anchor.head)
            write(
                connection,
                "audit_event",
                """
                INSERT INTO audit_events (
                    event_id, session_id, transaction_id, operation_id, timestamp,
                    event_type, reason_code, sequence, previous_digest, current_digest,
                    payload_digest, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                _audit_event_values(sealed),
            )
            new_anchor = create_audit_integrity_anchor(
                AuditChainHead.from_event(sealed), key=key
            )
            write(
                connection,
                "audit_anchor",
                """
                UPDATE integrity_anchors
                SET sequence = ?, digest = ?, anchor_digest = ?, created_at = ?
                WHERE anchor_name = ?
                """,
                (
                    new_anchor.sequence,
                    new_anchor.digest,
                    new_anchor.anchor_digest,
                    _utc_now(),
                    _CURRENT_ANCHOR_NAME,
                ),
            )
            write(
                connection,
                "operation_intent",
                """
                INSERT INTO operation_intents
                    (intent_id, transaction_id, operation_id, created_at, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    intent_id,
                    transaction_id,
                    operation_id,
                    _utc_now(),
                    json.dumps(
                        safe_intent_metadata,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    ),
                ),
            )
            return sealed

        return self._write(operation)

    async def record_operation_outcome(
        self,
        outcome: OperationOutcome,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Append one verified terminal outcome linked to its durable intent.

        Unknown outcomes also create a durable pending reconciliation case and
        move the transaction to ``awaiting_human``.  The method never changes
        an existing execution outcome, which makes a second dispatch attempt
        impossible to represent as a retry of the original intent.
        """

        if not isinstance(outcome, OperationOutcome):
            raise TypeError("outcome must be an OperationOutcome")
        if outcome.intent_id is None:
            raise ModelValidationError("a durable operation outcome requires an intent_id")
        safe_metadata = _safe_metadata(metadata)
        await asyncio.to_thread(self._record_operation_outcome, outcome, safe_metadata)

    def _record_operation_outcome(
        self, outcome: OperationOutcome, metadata: Mapping[str, Any]
    ) -> None:
        assert outcome.intent_id is not None

        def operation(connection: sqlite3.Connection) -> None:
            intent = connection.execute(
                """
                SELECT transaction_id, operation_id FROM operation_intents
                WHERE intent_id = ?
                """,
                (outcome.intent_id,),
            ).fetchone()
            if intent is None:
                raise JournalError("operation outcome references an unknown intent")
            if str(intent["operation_id"]) != outcome.operation_id:
                raise JournalError("operation outcome does not match the intent operation")
            existing = connection.execute(
                "SELECT outcome_id FROM operation_outcomes WHERE intent_id = ?",
                (outcome.intent_id,),
            ).fetchone()
            if existing is not None:
                raise JournalError("an execution outcome is already recorded for this intent")

            durable_metadata = dict(metadata)
            durable_metadata["outcome"] = outcome.to_dict()
            connection.execute(
                """
                INSERT INTO operation_outcomes
                    (outcome_id, intent_id, status, created_at, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    outcome.outcome_id,
                    outcome.intent_id,
                    outcome.status.value,
                    _utc_now(),
                    json.dumps(
                        durable_metadata,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    ),
                ),
            )
            if outcome.status is OutcomeStatus.UNKNOWN:
                assert outcome.reconciliation_case_id is not None
                case = connection.execute(
                    """
                    SELECT transaction_id, status FROM reconciliation_cases WHERE case_id = ?
                    """,
                    (outcome.reconciliation_case_id,),
                ).fetchone()
                if case is None:
                    connection.execute(
                        """
                        INSERT INTO reconciliation_cases
                            (case_id, transaction_id, status, created_at, metadata_json)
                        VALUES (?, ?, 'pending', ?, ?)
                        """,
                        (
                            outcome.reconciliation_case_id,
                            intent["transaction_id"],
                            _utc_now(),
                            json.dumps(
                                {
                                    "intent_id": outcome.intent_id,
                                    "operation_id": outcome.operation_id,
                                    "outcome_id": outcome.outcome_id,
                                    "reason_code": outcome.reason_code,
                                },
                                ensure_ascii=False,
                                separators=(",", ":"),
                                sort_keys=True,
                            ),
                        ),
                    )
                elif case["transaction_id"] != intent["transaction_id"] or case["status"] != "pending":
                    raise JournalError("reconciliation case conflicts with the unknown outcome")
                connection.execute(
                    """
                    UPDATE transactions SET status = 'awaiting_human', updated_at = ?
                    WHERE transaction_id = ?
                    """,
                    (_utc_now(), intent["transaction_id"]),
                )

        self._write(operation)

    async def update_outcome_response_release(self, outcome: OperationOutcome) -> None:
        """Persist response release separately without changing execution status."""

        if not isinstance(outcome, OperationOutcome):
            raise TypeError("outcome must be an OperationOutcome")
        if outcome.intent_id is None:
            return
        await asyncio.to_thread(self._update_outcome_response_release, outcome)

    def _update_outcome_response_release(self, outcome: OperationOutcome) -> None:
        assert outcome.intent_id is not None

        def operation(connection: sqlite3.Connection) -> None:
            row = connection.execute(
                """
                SELECT metadata_json FROM operation_outcomes
                WHERE outcome_id = ? AND intent_id = ? AND status = ?
                """,
                (outcome.outcome_id, outcome.intent_id, outcome.status.value),
            ).fetchone()
            if row is None:
                raise JournalError("operation outcome does not exist for response release")
            metadata = _metadata_object(row["metadata_json"], "operation outcome")
            stored = _outcome_from_metadata(metadata)
            if (
                stored.operation_id != outcome.operation_id
                or stored.reason_code != outcome.reason_code
                or stored.reconciliation_case_id != outcome.reconciliation_case_id
            ):
                raise JournalError("response release cannot alter execution outcome")
            metadata["outcome"] = outcome.to_dict()
            connection.execute(
                "UPDATE operation_outcomes SET metadata_json = ? WHERE outcome_id = ?",
                (
                    json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
                    outcome.outcome_id,
                ),
            )

        self._write(operation)

    async def get_reconciliation_case(self, case_id: str) -> ReconciliationCaseRecord:
        """Load a case with its original unknown outcome kept as immutable fact."""

        _identifier(case_id, "case_id")
        return await asyncio.to_thread(self._get_reconciliation_case, case_id)

    def _get_reconciliation_case(self, case_id: str) -> ReconciliationCaseRecord:
        def operation(connection: sqlite3.Connection) -> ReconciliationCaseRecord:
            case = connection.execute(
                """
                SELECT case_id, transaction_id, status, metadata_json
                FROM reconciliation_cases WHERE case_id = ?
                """,
                (case_id,),
            ).fetchone()
            if case is None:
                raise JournalError("reconciliation case does not exist")
            metadata = _metadata_object(case["metadata_json"], "reconciliation case")
            intent_id = _identifier(metadata.get("intent_id"), "reconciliation case intent_id")
            outcome = connection.execute(
                """
                SELECT metadata_json FROM operation_outcomes
                WHERE intent_id = ? AND status = 'unknown'
                """,
                (intent_id,),
            ).fetchone()
            if outcome is None:
                raise JournalError("reconciliation case has no original unknown outcome")
            original_outcome = _outcome_from_metadata(
                _metadata_object(outcome["metadata_json"], "operation outcome")
            )
            if original_outcome.status is not OutcomeStatus.UNKNOWN:
                raise JournalError("reconciliation case original outcome is not unknown")
            if original_outcome.reconciliation_case_id != case_id:
                raise JournalError("reconciliation case does not match original outcome")
            return ReconciliationCaseRecord(
                case_id=str(case["case_id"]),
                transaction_id=str(case["transaction_id"]),
                status=str(case["status"]),
                original_outcome=original_outcome,
                metadata=MappingProxyType(dict(metadata)),
            )

        return self._write(operation)

    async def resolve_reconciliation_case(
        self,
        *,
        case_id: str,
        action_id: str,
        action: str,
        reviewer_id: str,
        reviewer_reason: str | None = None,
        next_operation_id: str | None = None,
        next_intent_id: str | None = None,
        approval_id: str | None = None,
    ) -> ReconciliationCaseRecord:
        """Append one reviewer resolution without changing the original outcome.

        A side-effecting resolution records the distinct operation and intent that
        follow it. Repeated or competing resolution attempts fail instead of
        overwriting the first reviewer decision.
        """

        for value, name in (
            (case_id, "case_id"),
            (action_id, "action_id"),
            (action, "action"),
            (reviewer_id, "reviewer_id"),
        ):
            _identifier(value, name)
        for value, name in (
            (next_operation_id, "next_operation_id"),
            (next_intent_id, "next_intent_id"),
            (approval_id, "approval_id"),
        ):
            if value is not None:
                _identifier(value, name)
        if (next_operation_id is None) != (next_intent_id is None):
            raise ModelValidationError(
                "next_operation_id and next_intent_id must be supplied together"
            )
        if reviewer_reason is not None:
            _identifier(reviewer_reason, "reviewer_reason")
        return await asyncio.to_thread(
            self._resolve_reconciliation_case,
            case_id,
            action_id,
            action,
            reviewer_id,
            reviewer_reason,
            next_operation_id,
            next_intent_id,
            approval_id,
        )

    def _resolve_reconciliation_case(
        self,
        case_id: str,
        action_id: str,
        action: str,
        reviewer_id: str,
        reviewer_reason: str | None,
        next_operation_id: str | None,
        next_intent_id: str | None,
        approval_id: str | None,
    ) -> ReconciliationCaseRecord:
        def operation(connection: sqlite3.Connection) -> ReconciliationCaseRecord:
            case = connection.execute(
                """SELECT transaction_id, status, metadata_json
                FROM reconciliation_cases WHERE case_id = ?""",
                (case_id,),
            ).fetchone()
            if case is None:
                raise JournalError("reconciliation case does not exist")
            if case["status"] != "pending":
                raise JournalError("reconciliation case is already resolved")
            metadata = _metadata_object(case["metadata_json"], "reconciliation case")
            intent_id = _identifier(metadata.get("intent_id"), "reconciliation case intent_id")
            original = connection.execute(
                "SELECT metadata_json FROM operation_outcomes WHERE intent_id = ? AND status = 'unknown'",
                (intent_id,),
            ).fetchone()
            if original is None:
                raise JournalError("reconciliation case has no original unknown outcome")
            original_outcome = _outcome_from_metadata(
                _metadata_object(original["metadata_json"], "operation outcome")
            )
            if original_outcome.reconciliation_case_id != case_id:
                raise JournalError("reconciliation case does not match original outcome")
            resolution = {
                "action": action,
                "reviewer_id": reviewer_id,
                "reviewer_reason": reviewer_reason,
                "next_operation_id": next_operation_id,
                "next_intent_id": next_intent_id,
                "approval_id": approval_id,
                "resolved_at": _utc_now(),
            }
            # Keep immutable unknown facts at their original keys and attach a
            # distinct resolution record rather than rewriting the outcome.
            metadata["resolution"] = resolution
            connection.execute(
                "UPDATE reconciliation_cases SET status = 'resolved', metadata_json = ? WHERE case_id = ?",
                (json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), sort_keys=True), case_id),
            )
            connection.execute(
                """INSERT INTO recovery_actions
                    (action_id, transaction_id, case_id, status, created_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    action_id,
                    case["transaction_id"],
                    case_id,
                    "prepared" if next_intent_id is not None else "completed",
                    _utc_now(),
                    json.dumps(resolution, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
                ),
            )
            return ReconciliationCaseRecord(
                case_id=case_id,
                transaction_id=str(case["transaction_id"]),
                status="resolved",
                original_outcome=original_outcome,
                metadata=MappingProxyType(dict(metadata)),
            )

        return self._write(operation)

    async def recover_incomplete_transactions(self) -> tuple[RecoveredTransaction, ...]:
        """Reload incomplete state and classify every missing outcome as unknown.

        A persisted intent proves that pre-dispatch state committed.  A process
        exit cannot prove that its request was not written, so recovery records
        an unknown outcome and pending reconciliation instead of replaying it.
        Repeated recovery observes the appended outcome and is therefore
        idempotent.
        """

        return await asyncio.to_thread(self._recover_incomplete_transactions)

    def _recover_incomplete_transactions(self) -> tuple[RecoveredTransaction, ...]:
        def operation(connection: sqlite3.Connection) -> tuple[RecoveredTransaction, ...]:
            transactions = connection.execute(
                "SELECT transaction_id, status FROM transactions ORDER BY created_at, transaction_id"
            ).fetchall()
            recovered: list[RecoveredTransaction] = []
            for transaction in transactions:
                transaction_id = str(transaction["transaction_id"])
                status = str(transaction["status"])
                if status in _TERMINAL_TRANSACTION_STATUSES:
                    continue
                intents = connection.execute(
                    """
                    SELECT intent_id, operation_id, metadata_json FROM operation_intents
                    WHERE transaction_id = ? ORDER BY created_at, intent_id
                    """,
                    (transaction_id,),
                ).fetchall()
                seen_operation_ids: set[str] = set()
                operations: list[RecoveredOperation] = []
                for intent in intents:
                    intent_id = str(intent["intent_id"])
                    operation_id = str(intent["operation_id"])
                    if operation_id in seen_operation_ids:
                        raise JournalError("incomplete transaction has duplicate operation intents")
                    seen_operation_ids.add(operation_id)
                    outcomes = connection.execute(
                        """
                        SELECT outcome_id, status, metadata_json FROM operation_outcomes
                        WHERE intent_id = ? ORDER BY created_at, outcome_id
                        """,
                        (intent_id,),
                    ).fetchall()
                    if len(outcomes) > 1:
                        raise JournalError("intent has multiple execution outcomes")
                    if not outcomes:
                        outcome = OperationOutcome(
                            outcome_id=f"recovery-outcome:{intent_id}",
                            operation_id=operation_id,
                            status=OutcomeStatus.UNKNOWN,
                            reason_code="process_exit_after_intent",
                            response_release="not_applicable",
                            intent_id=intent_id,
                            reconciliation_case_id=f"reconciliation:{intent_id}",
                        )
                        self._insert_recovered_unknown(connection, transaction_id, outcome)
                    else:
                        outcome = _outcome_from_metadata(
                            _metadata_object(outcomes[0]["metadata_json"], "operation outcome")
                        )
                        if (
                            outcome.outcome_id != outcomes[0]["outcome_id"]
                            or outcome.intent_id != intent_id
                            or outcome.operation_id != operation_id
                            or outcome.status.value != outcomes[0]["status"]
                        ):
                            raise JournalError("operation outcome record is inconsistent with its intent")
                    intent_metadata = _metadata_object(intent["metadata_json"], "operation intent")
                    dependencies_value = intent_metadata.get("depends_on", [])
                    if not isinstance(dependencies_value, list) or any(
                        not isinstance(dependency, str) or not dependency
                        for dependency in dependencies_value
                    ):
                        raise JournalError("operation intent dependencies are invalid")
                    dependencies = tuple(dependencies_value)
                    if len(set(dependencies)) != len(dependencies) or operation_id in dependencies:
                        raise JournalError("operation intent dependencies are invalid")
                    operations.append(
                        RecoveredOperation(
                            intent_id=intent_id,
                            operation_id=operation_id,
                            outcome=outcome,
                            dependencies=dependencies,
                        )
                    )

                pending_cases: list[RecoveredPendingCase] = []
                approvals = connection.execute(
                    """
                    SELECT approval_id, metadata_json FROM approvals
                    WHERE transaction_id = ? AND status IN ('pending', 'approved')
                    ORDER BY created_at, approval_id
                    """,
                    (transaction_id,),
                ).fetchall()
                for approval in approvals:
                    metadata = _metadata_object(approval["metadata_json"], "approval")
                    operation_id = metadata.get("operation_id")
                    if operation_id is not None:
                        operation_id = _identifier(operation_id, "approval operation_id")
                    pending_cases.append(
                        RecoveredPendingCase(
                            kind="approval",
                            record_id=str(approval["approval_id"]),
                            operation_id=operation_id,
                        )
                    )
                cases = connection.execute(
                    """
                    SELECT case_id, metadata_json FROM reconciliation_cases
                    WHERE transaction_id = ? AND status = 'pending'
                    ORDER BY created_at, case_id
                    """,
                    (transaction_id,),
                ).fetchall()
                for case in cases:
                    metadata = _metadata_object(case["metadata_json"], "reconciliation case")
                    if metadata.get("kind") == "checkpoint_restore":
                        checkpoint_id = _identifier(
                            metadata.get("checkpoint_id"), "checkpoint reconciliation checkpoint_id"
                        )
                        pending_cases.append(
                            RecoveredPendingCase(
                                kind="checkpoint_reconciliation",
                                record_id=str(case["case_id"]),
                                operation_id=None,
                            )
                        )
                        # Confirm the durable case still points at a retained checkpoint.
                        checkpoint = connection.execute(
                            "SELECT checkpoint_id FROM checkpoints WHERE checkpoint_id = ?",
                            (checkpoint_id,),
                        ).fetchone()
                        if checkpoint is None:
                            raise JournalError("checkpoint reconciliation has no checkpoint")
                        continue
                    pending_cases.append(
                        RecoveredPendingCase(
                            kind="reconciliation",
                            record_id=str(case["case_id"]),
                            operation_id=_identifier(
                                metadata.get("operation_id"), "reconciliation case operation_id"
                            ),
                        )
                    )

                # A resolved case is the only durable evidence that its unknown
                # outcome may stop blocking recovery.  Unknown outcomes themselves
                # remain append-only facts and are never replayed.
                if pending_cases:
                    recovered_status = "awaiting_human"
                elif status == "awaiting_human":
                    recovered_status = "active"
                else:
                    recovered_status = status
                if recovered_status != status:
                    connection.execute(
                        """
                        UPDATE transactions SET status = ?, updated_at = ? WHERE transaction_id = ?
                        """,
                        (recovered_status, _utc_now(), transaction_id),
                    )
                recovered.append(
                    RecoveredTransaction(
                        transaction_id=transaction_id,
                        status=recovered_status,
                        operations=tuple(operations),
                        pending_cases=tuple(pending_cases),
                    )
                )
            return tuple(recovered)

        return self._write(operation)

    @staticmethod
    def _insert_recovered_unknown(
        connection: sqlite3.Connection, transaction_id: str, outcome: OperationOutcome
    ) -> None:
        assert outcome.intent_id is not None
        assert outcome.reconciliation_case_id is not None
        connection.execute(
            """
            INSERT INTO operation_outcomes
                (outcome_id, intent_id, status, created_at, metadata_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                outcome.outcome_id,
                outcome.intent_id,
                outcome.status.value,
                _utc_now(),
                json.dumps(
                    {"outcome": outcome.to_dict()},
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ),
            ),
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO reconciliation_cases
                (case_id, transaction_id, status, created_at, metadata_json)
            VALUES (?, ?, 'pending', ?, ?)
            """,
            (
                outcome.reconciliation_case_id,
                transaction_id,
                _utc_now(),
                json.dumps(
                    {
                        "intent_id": outcome.intent_id,
                        "operation_id": outcome.operation_id,
                        "outcome_id": outcome.outcome_id,
                        "reason_code": outcome.reason_code,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ),
            ),
        )

    async def retain(
        self,
        before: datetime,
        *,
        session_id: str = "journal-retention",
        retention_id: str | None = None,
    ) -> RetentionResult:
        """Remove only provably obsolete history and preserve recovery state.

        An unresolved or malformed record is retained. Retention and recovery do
        not consume the side-effecting storage allowance, so a full journal can
        still be compacted and recovered safely.
        """

        if not isinstance(before, datetime) or before.tzinfo is None or before.utcoffset() is None:
            raise ModelValidationError("retention cutoff must be timezone-aware")
        _identifier(session_id, "session_id")
        resolved_retention_id = retention_id or f"retention:{uuid4()}"
        _identifier(resolved_retention_id, "retention_id")
        key = await self._providers.get_key(KeyPurpose.AUDIT_INTEGRITY)
        cutoff = before.astimezone(timezone.utc)
        return await asyncio.to_thread(
            self._retain,
            cutoff,
            session_id,
            resolved_retention_id,
            key,
        )

    def _retain(
        self,
        cutoff: datetime,
        session_id: str,
        retention_id: str,
        key: bytes,
    ) -> RetentionResult:
        cutoff_text = cutoff.isoformat().replace("+00:00", "Z")

        def operation(connection: sqlite3.Connection) -> RetentionResult:
            candidate_ids = _eligible_transaction_ids(connection, cutoff)
            candidate_ids, removable_events = _stable_retention_candidates(
                connection, cutoff, candidate_ids
            )
            event_rows = _audit_rows_for_ids(connection, removable_events)
            anchor_name: str | None = None
            anchor_head: AuditChainHead | None = None
            if event_rows:
                last = event_rows[-1]
                anchor_head = AuditChainHead(
                    sequence=int(last["sequence"]), digest=str(last["current_digest"])
                )
            elif candidate_ids:
                current = _read_current_anchor(connection)
                if current is None:
                    raise JournalError("journal integrity anchor is missing")
                anchor_head = current.head

            removed_records = 0
            if removable_events:
                placeholders = ", ".join("?" for _ in removable_events)
                cursor = connection.execute(
                    f"DELETE FROM audit_events WHERE event_id IN ({placeholders})",
                    tuple(removable_events),
                )
                removed_records += cursor.rowcount
            for transaction_id in sorted(candidate_ids):
                removed_records += _delete_transaction_records(connection, transaction_id)

            if removed_records:
                assert anchor_head is not None
                anchor_name = f"retention:{retention_id}"
                anchor = create_audit_integrity_anchor(anchor_head, key=key)
                connection.execute(
                    """
                    INSERT INTO integrity_anchors
                        (anchor_name, sequence, digest, anchor_digest, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        anchor_name,
                        anchor.sequence,
                        anchor.digest,
                        anchor.anchor_digest,
                        _utc_now(),
                    ),
                )
                if event_rows:
                    connection.execute(
                        """
                        UPDATE integrity_anchors
                        SET sequence = ?, digest = ?, anchor_digest = ?, created_at = ?
                        WHERE anchor_name = ?
                        """,
                        (
                            anchor.sequence,
                            anchor.digest,
                            anchor.anchor_digest,
                            _utc_now(),
                            _RETENTION_START_ANCHOR_NAME,
                        ),
                    )

            audit_start = int(event_rows[0]["sequence"]) if event_rows else None
            audit_end = int(event_rows[-1]["sequence"]) if event_rows else None
            metadata = {
                "cutoff": cutoff_text,
                "removed_transactions": len(candidate_ids),
                "removed_audit_events": len(removable_events),
                "removed_records": removed_records,
                "audit_sequence_start": audit_start,
                "audit_sequence_end": audit_end,
                "integrity_anchor": anchor_name,
            }
            connection.execute(
                """
                INSERT INTO retention_runs (retention_id, started_at, completed_at, metadata_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    retention_id,
                    _utc_now(),
                    _utc_now(),
                    json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
                ),
            )

            if removed_records:
                current = _read_current_anchor(connection)
                if current is None:
                    raise JournalError("journal integrity anchor is missing")
                event = AuditEvent(
                    event_id=f"retention-event:{retention_id}",
                    session_id=session_id,
                    timestamp=datetime.now(timezone.utc),
                    event_type=AuditEventType.RETENTION,
                    reason_code="retention_completed",
                    metadata=metadata,
                )
                sealed = seal_audit_event(event, key=key, previous=current.head)
                connection.execute(
                    """
                    INSERT INTO audit_events (
                        event_id, session_id, transaction_id, operation_id, timestamp,
                        event_type, reason_code, sequence, previous_digest, current_digest,
                        payload_digest, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    _audit_event_values(sealed),
                )
                new_current = create_audit_integrity_anchor(
                    AuditChainHead.from_event(sealed), key=key
                )
                connection.execute(
                    """
                    UPDATE integrity_anchors
                    SET sequence = ?, digest = ?, anchor_digest = ?, created_at = ?
                    WHERE anchor_name = ?
                    """,
                    (
                        new_current.sequence,
                        new_current.digest,
                        new_current.anchor_digest,
                        _utc_now(),
                        _CURRENT_ANCHOR_NAME,
                    ),
                )

            return RetentionResult(
                retention_id=retention_id,
                cutoff=cutoff,
                removed_transactions=len(candidate_ids),
                removed_audit_events=len(removable_events),
                removed_records=removed_records,
                audit_sequence_start=audit_start,
                audit_sequence_end=audit_end,
                anchor_name=anchor_name,
            )

        return self._write(operation)

    async def verify_integrity(self) -> None:
        """Verify the persisted audit chain and its current keyed anchor."""

        key = await self._providers.get_key(KeyPurpose.AUDIT_INTEGRITY)
        await asyncio.to_thread(self._verify_integrity, key)

    def _verify_integrity(self, key: bytes) -> None:
        with self._lock:
            _verify_persisted_chain(self._connection, key)

    async def audit_events(self) -> tuple[AuditEvent, ...]:
        """Return persisted, redacted audit events in chain order."""

        return await asyncio.to_thread(self._audit_events)

    def _audit_events(self) -> tuple[AuditEvent, ...]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM audit_events ORDER BY sequence ASC"
            ).fetchall()
        return tuple(_audit_event_from_row(row) for row in rows)

    async def schema_version(self) -> int:
        """Return the SQLite schema version for migration diagnostics."""

        return await asyncio.to_thread(self._schema_version)

    def _schema_version(self) -> int:
        with self._lock:
            return int(self._connection.execute("PRAGMA user_version").fetchone()[0])

    def _ensure_side_effecting_capacity(self) -> None:
        if self._max_storage_bytes is None:
            return
        used = _journal_storage_bytes(self._path)
        if used + _SQLITE_WRITE_RESERVATION_BYTES > self._max_storage_bytes:
            raise JournalError(
                "journal storage limit blocks new side-effecting work; recovery and retention remain available"
            )

    def _write(self, operation: Callable[[sqlite3.Connection], _T]) -> _T:
        with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                result = operation(self._connection)
                self._connection.execute("COMMIT")
                return result
            except Exception as exc:
                try:
                    self._connection.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                if isinstance(exc, JournalError):
                    raise
                raise JournalError("journal write failed") from exc


def _journal_storage_bytes(path: Path) -> int:
    total = 0
    for candidate in (path, Path(f"{path}-wal")):
        try:
            total += candidate.stat().st_size
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise JournalError("journal storage usage cannot be inspected") from exc
    return total


def _eligible_transaction_ids(connection: sqlite3.Connection, cutoff: datetime) -> set[str]:
    candidates: set[str] = set()
    transactions = connection.execute(
        "SELECT transaction_id, status, created_at, updated_at FROM transactions"
    ).fetchall()
    for transaction in transactions:
        transaction_id = str(transaction["transaction_id"])
        if str(transaction["status"]) not in _TERMINAL_TRANSACTION_STATUSES:
            continue
        if not _timestamp_at_or_before(transaction["created_at"], cutoff) or not _timestamp_at_or_before(
            transaction["updated_at"], cutoff
        ):
            continue
        if not _transaction_records_are_retainable(connection, transaction_id, cutoff):
            continue
        candidates.add(transaction_id)
    return candidates


def _transaction_records_are_retainable(
    connection: sqlite3.Connection, transaction_id: str, cutoff: datetime
) -> bool:
    approval_rows = connection.execute(
        "SELECT status, created_at FROM approvals WHERE transaction_id = ?", (transaction_id,)
    ).fetchall()
    if any(
        str(row["status"]) not in _TERMINAL_APPROVAL_STATUSES
        or not _timestamp_at_or_before(row["created_at"], cutoff)
        for row in approval_rows
    ):
        return False

    reconciliation_rows = connection.execute(
        "SELECT status, created_at FROM reconciliation_cases WHERE transaction_id = ?", (transaction_id,)
    ).fetchall()
    if any(
        str(row["status"]) not in _TERMINAL_RECONCILIATION_STATUSES
        or not _timestamp_at_or_before(row["created_at"], cutoff)
        for row in reconciliation_rows
    ):
        return False

    # Checkpoints and recovery actions may hold the only route to safe recovery.
    # Their presence is intentionally treated as uncertainty rather than guessed away.
    for table in ("checkpoints", "recovery_actions"):
        if connection.execute(
            f"SELECT 1 FROM {table} WHERE transaction_id = ? LIMIT 1", (transaction_id,)
        ).fetchone() is not None:
            return False

    entries = connection.execute(
        "SELECT created_at FROM journal_entries WHERE transaction_id = ?", (transaction_id,)
    ).fetchall()
    if any(not _timestamp_at_or_before(row["created_at"], cutoff) for row in entries):
        return False

    intents = connection.execute(
        "SELECT intent_id, created_at FROM operation_intents WHERE transaction_id = ?", (transaction_id,)
    ).fetchall()
    for intent in intents:
        if not _timestamp_at_or_before(intent["created_at"], cutoff):
            return False
        outcomes = connection.execute(
            "SELECT status, created_at FROM operation_outcomes WHERE intent_id = ?",
            (intent["intent_id"],),
        ).fetchall()
        if len(outcomes) != 1:
            return False
        outcome = outcomes[0]
        if str(outcome["status"]) == OutcomeStatus.UNKNOWN.value or not _timestamp_at_or_before(
            outcome["created_at"], cutoff
        ):
            return False
    return True


def _stable_retention_candidates(
    connection: sqlite3.Connection, cutoff: datetime, candidates: set[str]
) -> tuple[set[str], tuple[str, ...]]:
    """Find a removable audit prefix and transactions whose audit history fits it."""

    while True:
        removable_events = _removable_audit_prefix(connection, cutoff, candidates)
        event_ids = set(removable_events)
        retained_candidates = {
            transaction_id
            for transaction_id in candidates
            if all(
                str(row["event_id"]) in event_ids
                for row in connection.execute(
                    "SELECT event_id FROM audit_events WHERE transaction_id = ?", (transaction_id,)
                )
            )
        }
        if retained_candidates == candidates:
            return candidates, removable_events
        candidates = retained_candidates


def _removable_audit_prefix(
    connection: sqlite3.Connection, cutoff: datetime, candidate_ids: set[str]
) -> tuple[str, ...]:
    result: list[str] = []
    rows = connection.execute(
        "SELECT event_id, transaction_id, timestamp FROM audit_events ORDER BY sequence ASC"
    ).fetchall()
    for row in rows:
        transaction_id = row["transaction_id"]
        if not _timestamp_at_or_before(row["timestamp"], cutoff):
            break
        if transaction_id is not None and str(transaction_id) not in candidate_ids:
            break
        result.append(str(row["event_id"]))
    return tuple(result)


def _audit_rows_for_ids(
    connection: sqlite3.Connection, event_ids: tuple[str, ...]
) -> tuple[sqlite3.Row, ...]:
    if not event_ids:
        return ()
    placeholders = ", ".join("?" for _ in event_ids)
    return tuple(
        connection.execute(
            f"SELECT * FROM audit_events WHERE event_id IN ({placeholders}) ORDER BY sequence ASC",
            event_ids,
        ).fetchall()
    )


def _delete_transaction_records(connection: sqlite3.Connection, transaction_id: str) -> int:
    removed = 0
    intent_ids = tuple(
        str(row["intent_id"])
        for row in connection.execute(
            "SELECT intent_id FROM operation_intents WHERE transaction_id = ?", (transaction_id,)
        )
    )
    if intent_ids:
        placeholders = ", ".join("?" for _ in intent_ids)
        removed += connection.execute(
            f"DELETE FROM operation_outcomes WHERE intent_id IN ({placeholders})", intent_ids
        ).rowcount
    for table in (
        "journal_entries",
        "approvals",
        "recovery_actions",
        "reconciliation_cases",
        "checkpoints",
        "operation_intents",
    ):
        removed += connection.execute(
            f"DELETE FROM {table} WHERE transaction_id = ?", (transaction_id,)
        ).rowcount
    removed += connection.execute(
        "DELETE FROM transactions WHERE transaction_id = ?", (transaction_id,)
    ).rowcount
    return removed


def _timestamp_at_or_before(value: object, cutoff: datetime) -> bool:
    try:
        timestamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return False
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        return False
    return timestamp.astimezone(timezone.utc) <= cutoff
def _validated_journal_path(value: str | os.PathLike[str]) -> Path:
    try:
        raw_path = os.fspath(value)
    except TypeError as exc:
        raise ModelValidationError("journal path must be a filesystem path") from exc
    if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
        raise ModelValidationError("journal path must be a non-empty filesystem path")

    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path = Path(os.path.abspath(path))
    if path.name in {"", ".", ".."}:
        raise JournalError("journal path must name a database file")

    _validate_parent_chain(path.parent)
    if path.exists() or path.is_symlink():
        _validate_regular_owned_file(path)
    return path


def _validate_parent_chain(parent: Path) -> None:
    if not parent.exists() or not parent.is_dir():
        raise JournalError("journal parent directory must already exist")

    # ``Path.parents`` includes trusted system ancestors such as ``/``. They must
    # not be writable by group/other, but need not be owned by the current user.
    for candidate in (parent, *parent.parents):
        try:
            info = os.lstat(candidate)
        except OSError as exc:
            raise JournalError("journal parent directory cannot be inspected") from exc
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise JournalError("journal path cannot traverse a symbolic link")
        if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise JournalError("journal parent directory has unsafe permissions")

    if hasattr(os, "geteuid") and os.lstat(parent).st_uid != os.geteuid():
        raise JournalError("journal parent directory must belong to the current user")


def _validate_regular_owned_file(path: Path) -> None:
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise JournalError("journal database cannot be inspected") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise JournalError("journal database must be a regular file")
    if info.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise JournalError("journal database has unsafe permissions")
    if hasattr(os, "geteuid") and info.st_uid != os.geteuid():
        raise JournalError("journal database must belong to the current user")


def _configure_connection(connection: sqlite3.Connection) -> None:
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = FULL")


def _migrate(connection: sqlite3.Connection, key: bytes) -> None:
    version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    if version > _SCHEMA_VERSION:
        raise JournalError("journal schema version is newer than this library")
    if version == 0:
        _create_schema_v1(connection, key)
        version = 1
    if version == 1:
        _migrate_v1_to_v2(connection, key)
    if int(connection.execute("PRAGMA user_version").fetchone()[0]) != _SCHEMA_VERSION:
        raise JournalError("journal schema migration did not complete")


def _migrate_v1_to_v2(connection: sqlite3.Connection, key: bytes) -> None:
    try:
        connection.execute("BEGIN IMMEDIATE")
        genesis = create_audit_integrity_anchor(AuditChainHead.genesis(), key=key)
        connection.execute(
            """
            INSERT OR IGNORE INTO integrity_anchors
                (anchor_name, sequence, digest, anchor_digest, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                _RETENTION_START_ANCHOR_NAME,
                genesis.sequence,
                genesis.digest,
                genesis.anchor_digest,
                _utc_now(),
            ),
        )
        connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise


def _create_schema_v1(connection: sqlite3.Connection, key: bytes) -> None:
    try:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                transaction_id TEXT PRIMARY KEY NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS journal_entries (
                entry_id INTEGER PRIMARY KEY,
                transaction_id TEXT REFERENCES transactions(transaction_id),
                entry_type TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS operation_intents (
                intent_id TEXT PRIMARY KEY NOT NULL,
                transaction_id TEXT NOT NULL REFERENCES transactions(transaction_id),
                operation_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS operation_outcomes (
                outcome_id TEXT PRIMARY KEY NOT NULL,
                intent_id TEXT NOT NULL REFERENCES operation_intents(intent_id),
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS approvals (
                approval_id TEXT PRIMARY KEY NOT NULL,
                transaction_id TEXT NOT NULL REFERENCES transactions(transaction_id),
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS reconciliation_cases (
                case_id TEXT PRIMARY KEY NOT NULL,
                transaction_id TEXT NOT NULL REFERENCES transactions(transaction_id),
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS checkpoints (
                checkpoint_id TEXT PRIMARY KEY NOT NULL,
                transaction_id TEXT NOT NULL REFERENCES transactions(transaction_id),
                protected_reference_id TEXT,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS recovery_actions (
                action_id TEXT PRIMARY KEY NOT NULL,
                transaction_id TEXT NOT NULL REFERENCES transactions(transaction_id),
                case_id TEXT REFERENCES reconciliation_cases(case_id),
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS audit_events (
                event_id TEXT PRIMARY KEY NOT NULL,
                session_id TEXT NOT NULL,
                transaction_id TEXT REFERENCES transactions(transaction_id),
                operation_id TEXT,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                reason_code TEXT NOT NULL,
                sequence INTEGER NOT NULL UNIQUE CHECK(sequence >= 1),
                previous_digest TEXT NOT NULL,
                current_digest TEXT NOT NULL UNIQUE,
                payload_digest TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS integrity_anchors (
                anchor_name TEXT PRIMARY KEY NOT NULL,
                sequence INTEGER NOT NULL CHECK(sequence >= 0),
                digest TEXT NOT NULL,
                anchor_digest TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS retention_runs (
                retention_id TEXT PRIMARY KEY NOT NULL,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS sequence_allocations (
                name TEXT PRIMARY KEY NOT NULL,
                next_value INTEGER NOT NULL CHECK(next_value >= 1)
            );
            """
        )
        connection.execute("BEGIN IMMEDIATE")
        anchor = create_audit_integrity_anchor(AuditChainHead.genesis(), key=key)
        connection.execute(
            """
            INSERT OR IGNORE INTO integrity_anchors
                (anchor_name, sequence, digest, anchor_digest, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                _CURRENT_ANCHOR_NAME,
                anchor.sequence,
                anchor.digest,
                anchor.anchor_digest,
                _utc_now(),
            ),
        )
        connection.execute("PRAGMA user_version = 1")
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise


def _verify_persisted_chain(connection: sqlite3.Connection, key: bytes) -> None:
    with connection:
        anchor = _read_current_anchor(connection)
        start = _read_anchor(connection, _RETENTION_START_ANCHOR_NAME)
        if anchor is None or start is None:
            raise JournalError("journal integrity anchor is missing")
        events = tuple(
            _audit_event_from_row(row)
            for row in connection.execute("SELECT * FROM audit_events ORDER BY sequence ASC")
        )
    verify_audit_chain(events, key=key, start=start, expected_head=anchor)


def _read_current_anchor(connection: sqlite3.Connection) -> AuditIntegrityAnchor | None:
    return _read_anchor(connection, _CURRENT_ANCHOR_NAME)


def _read_anchor(connection: sqlite3.Connection, anchor_name: str) -> AuditIntegrityAnchor | None:
    row = connection.execute(
        """
        SELECT sequence, digest, anchor_digest
        FROM integrity_anchors WHERE anchor_name = ?
        """,
        (anchor_name,),
    ).fetchone()
    if row is None:
        return None
    return AuditIntegrityAnchor(
        sequence=int(row["sequence"]),
        digest=str(row["digest"]),
        anchor_digest=str(row["anchor_digest"]),
    )


def _audit_event_values(event: AuditEvent) -> tuple[object, ...]:
    if event.sequence is None or event.previous_digest is None or event.current_digest is None:
        raise ModelValidationError("audit event must be integrity sealed")
    return (
        event.event_id,
        event.session_id,
        event.transaction_id,
        event.operation_id,
        event.timestamp.isoformat().replace("+00:00", "Z"),
        event.event_type.value,
        event.reason_code,
        event.sequence,
        event.previous_digest,
        event.current_digest,
        event.payload_digest,
        json.dumps(
            event.to_dict()["metadata"],
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ),
    )


def _audit_event_from_row(row: sqlite3.Row) -> AuditEvent:
    return AuditEvent.from_dict(
        {
            "event_id": row["event_id"],
            "session_id": row["session_id"],
            "transaction_id": row["transaction_id"],
            "operation_id": row["operation_id"],
            "timestamp": row["timestamp"],
            "event_type": row["event_type"],
            "reason_code": row["reason_code"],
            "sequence": row["sequence"],
            "previous_digest": row["previous_digest"],
            "current_digest": row["current_digest"],
            "payload_digest": row["payload_digest"],
            "metadata": json.loads(row["metadata_json"]),
        }
    )


def _metadata_object(value: object, record_name: str) -> dict[str, Any]:
    try:
        parsed = json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise JournalError(f"{record_name} metadata is corrupt") from exc
    if not isinstance(parsed, dict):
        raise JournalError(f"{record_name} metadata must be an object")
    return parsed


def _outcome_from_metadata(metadata: Mapping[str, Any]) -> OperationOutcome:
    raw_outcome = metadata.get("outcome")
    if not isinstance(raw_outcome, Mapping):
        raise JournalError("operation outcome metadata is corrupt")
    try:
        return OperationOutcome.from_dict(raw_outcome)
    except (ModelValidationError, TypeError, ValueError) as exc:
        raise JournalError("operation outcome metadata is corrupt") from exc


def _identifier(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ModelValidationError(f"{field_name} must be a non-empty string")
    return value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


__all__ = [
    "CheckpointRecord",
    "ReconciliationCaseRecord",
    "RecoveredOperation",
    "RecoveredPendingCase",
    "RecoveredTransaction",
    "RetentionResult",
    "TransactionJournal",
]
