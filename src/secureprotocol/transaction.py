"""Transaction lifecycle coordination with explicit, fail-closed state machines.

This module owns in-process transaction, operation, and response-release transitions.
It persists the initial transaction record and every transaction-level state change through
:class:`TransactionJournal`; intent, outcome, approval, and reconciliation records are
added by the later lifecycle stages that own those durable records.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Mapping
from uuid import uuid4

from .errors import JournalError, RecoveryRequiredError, TransactionStateError
from .journal import RecoveredTransaction, TransactionJournal
from .models import (
    AuditEvent,
    OperationOutcome,
    OutcomeStatus,
    ResponseReleaseStatus,
    WithheldResult,
)
from .state import Checkpoint, StateAdapter


class TransactionState(StrEnum):
    """Durable lifecycle state of a transaction."""

    ACTIVE = "active"
    AWAITING_HUMAN = "awaiting_human"
    COMMITTING = "committing"
    COMMITTED = "committed"
    ROLLING_BACK = "rolling_back"
    ROLLED_BACK = "rolled_back"
    COMPENSATED = "compensated"
    MANUAL_INTERVENTION_REQUIRED = "manual_intervention_required"
    CLOSED = "closed"


class OperationState(StrEnum):
    """Execution lifecycle state of one mediated operation."""

    PROPOSED = "proposed"
    READY = "ready"
    AWAITING_APPROVAL = "awaiting_approval"
    INTENT_RECORDED = "intent_recorded"
    DISPATCHED = "dispatched"
    NOT_DISPATCHED = "not_dispatched"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TOOL_ERROR = "tool_error"
    OUTCOME_UNKNOWN = "outcome_unknown"


class ResponseState(StrEnum):
    """Response-release state, independent from the execution outcome."""

    NOT_APPLICABLE = "not_applicable"
    PENDING = "pending"
    RELEASED = "released"
    WITHHELD = "withheld"


_TERMINAL_TRANSACTION_STATES = frozenset(
    {
        TransactionState.COMMITTED,
        TransactionState.ROLLED_BACK,
        TransactionState.COMPENSATED,
        TransactionState.CLOSED,
    }
)
_TERMINAL_OPERATION_STATES = frozenset(
    {
        OperationState.NOT_DISPATCHED,
        OperationState.SUCCEEDED,
        OperationState.FAILED,
        OperationState.TOOL_ERROR,
        OperationState.OUTCOME_UNKNOWN,
    }
)
_OPERATION_TRANSITIONS: Mapping[OperationState, frozenset[OperationState]] = {
    OperationState.PROPOSED: frozenset({OperationState.READY, OperationState.AWAITING_APPROVAL}),
    OperationState.AWAITING_APPROVAL: frozenset({OperationState.READY}),
    OperationState.READY: frozenset({OperationState.INTENT_RECORDED}),
    OperationState.INTENT_RECORDED: frozenset(
        {OperationState.DISPATCHED, OperationState.NOT_DISPATCHED}
    ),
    OperationState.DISPATCHED: frozenset(
        {
            OperationState.SUCCEEDED,
            OperationState.FAILED,
            OperationState.TOOL_ERROR,
            OperationState.OUTCOME_UNKNOWN,
        }
    ),
}


@dataclass(frozen=True, slots=True)
class OperationSnapshot:
    """Immutable view of an operation's state within a transaction."""

    operation_id: str
    state: OperationState
    response_state: ResponseState
    outcome: OperationOutcome | None
    dependencies: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class TransactionSnapshot:
    """Immutable view of a coordinator-managed transaction."""

    transaction_id: str
    state: TransactionState
    pending_reasons: frozenset[str]
    operations: Mapping[str, OperationSnapshot]

    @property
    def terminal(self) -> bool:
        return self.state in _TERMINAL_TRANSACTION_STATES


@dataclass(slots=True)
class _OperationRecord:
    state: OperationState = OperationState.PROPOSED
    response_state: ResponseState = ResponseState.NOT_APPLICABLE
    outcome: OperationOutcome | None = None
    intent_id: str | None = None
    dependencies: frozenset[str] = frozenset()


@dataclass(slots=True)
class _TransactionRecord:
    state: TransactionState
    pending_reasons: set[str]
    operations: dict[str, _OperationRecord]
    context_depth: int = 0


class TransactionCoordinator:
    """Serialize lifecycle transitions and guard commit against unresolved work.

    The coordinator does not perform dispatch. Callers move an operation to
    :attr:`OperationState.INTENT_RECORDED` only after the corresponding durable
    pre-dispatch work has completed. This keeps lifecycle transitions explicit and
    prevents a response-release decision from rewriting execution history.
    """

    def __init__(self, journal: TransactionJournal) -> None:
        if not isinstance(journal, TransactionJournal):
            raise TypeError("journal must be a TransactionJournal")
        self._journal = journal
        self._lock = asyncio.Lock()
        self._transactions: dict[str, _TransactionRecord] = {}

    @classmethod
    async def recover(cls, journal: TransactionJournal) -> TransactionCoordinator:
        """Rebuild nonterminal transactions from durable state without dispatching.

        Recovery delegates ambiguity classification to the journal and only
        reconstructs snapshots.  It never invokes an adapter or retries an
        intent whose outcome was unknown at shutdown.
        """

        coordinator = cls(journal)
        await coordinator.reload_incomplete()
        return coordinator

    async def reload_incomplete(self) -> tuple[TransactionSnapshot, ...]:
        """Load incomplete durable transactions into this coordinator once."""

        recovered = await self._journal.recover_incomplete_transactions()
        async with self._lock:
            for transaction in recovered:
                if transaction.transaction_id in self._transactions:
                    raise TransactionStateError("transaction is already managed by this coordinator")
                self._transactions[transaction.transaction_id] = self._record_from_recovery(
                    transaction
                )
            return tuple(
                self._snapshot_from_record(transaction.transaction_id, record)
                for transaction in recovered
                for record in (self._transactions[transaction.transaction_id],)
            )

    def transaction(self, transaction_id: str | None = None) -> TransactionContext:
        """Return an async transaction context, creating its durable record on entry."""

        return TransactionContext(self, transaction_id or str(uuid4()))

    async def begin(self, transaction_id: str | None = None) -> TransactionContext:
        """Create and durably record a new active transaction."""

        context = self.transaction(transaction_id)
        await context.start()
        return context

    async def snapshot(self, transaction_id: str) -> TransactionSnapshot:
        """Return a consistent immutable view of a known transaction."""

        async with self._lock:
            record = self._record(transaction_id)
            return TransactionSnapshot(
                transaction_id=transaction_id,
                state=record.state,
                pending_reasons=frozenset(record.pending_reasons),
                operations=MappingProxyType(
                    {
                        operation_id: OperationSnapshot(
                            operation_id=operation_id,
                            state=operation.state,
                            response_state=operation.response_state,
                            outcome=operation.outcome,
                            dependencies=operation.dependencies,
                        )
                        for operation_id, operation in record.operations.items()
                    }
                ),
            )

    async def capture_checkpoint(
        self,
        transaction_id: str,
        *,
        checkpoint_id: str,
        state_adapter: StateAdapter,
    ) -> Checkpoint:
        """Capture and durably record state before its first transaction mutation.

        A dependent pre-dispatch intent may name this checkpoint only after both
        capture and journal persistence succeed.  This ordering leaves no path
        from a failed protected-storage capture to an external dispatch.
        """

        _identifier(transaction_id, "transaction_id")
        _identifier(checkpoint_id, "checkpoint_id")
        if not isinstance(state_adapter, StateAdapter):
            raise TypeError("state_adapter must implement StateAdapter")
        async with self._lock:
            record = self._record(transaction_id)
            self._require_nonterminal(record, transaction_id)
            try:
                await self._journal.get_checkpoint(checkpoint_id)
            except JournalError as exc:
                if str(exc) != "checkpoint does not exist":
                    raise
            else:
                raise TransactionStateError("checkpoint_id is already registered")
            checkpoint = await state_adapter.capture()
            await self._journal.persist_checkpoint(
                checkpoint_id=checkpoint_id,
                transaction_id=transaction_id,
                checkpoint=checkpoint,
            )
            return checkpoint

    async def restore_checkpoint(
        self,
        transaction_id: str,
        *,
        checkpoint_id: str,
        state_adapter: StateAdapter,
    ) -> int:
        """Restore a checkpoint or durably block recovery for human reconciliation."""

        _identifier(transaction_id, "transaction_id")
        _identifier(checkpoint_id, "checkpoint_id")
        if not isinstance(state_adapter, StateAdapter):
            raise TypeError("state_adapter must implement StateAdapter")
        record = await self._journal.get_checkpoint(checkpoint_id)
        if record.transaction_id != transaction_id:
            raise TransactionStateError("checkpoint does not belong to this transaction")
        try:
            return await state_adapter.restore(
                record.checkpoint, expected_version=record.checkpoint.version
            )
        except Exception as exc:
            case_id = f"reconciliation:checkpoint:{checkpoint_id}"
            try:
                await self._journal.create_checkpoint_restore_case(
                    case_id=case_id,
                    transaction_id=transaction_id,
                    checkpoint_id=checkpoint_id,
                    reason_code="checkpoint_restore_failed",
                )
                await self.mark_pending(transaction_id, f"checkpoint_reconciliation:{case_id}")
            except Exception as persistence_error:
                raise RecoveryRequiredError(
                    "checkpoint restoration failed and reconciliation could not be persisted"
                ) from persistence_error
            raise exc

    async def resolve_checkpoint_reconciliation(
        self,
        transaction_id: str,
        *,
        checkpoint_id: str,
        action_id: str,
        reviewer_id: str,
        reviewer_reason: str | None = None,
    ) -> None:
        """Durably resolve a human-reviewed checkpoint restore failure."""

        _identifier(transaction_id, "transaction_id")
        _identifier(checkpoint_id, "checkpoint_id")
        case_id = f"reconciliation:checkpoint:{checkpoint_id}"
        await self._journal.resolve_checkpoint_restore_case(
            case_id=case_id,
            action_id=action_id,
            reviewer_id=reviewer_id,
            reviewer_reason=reviewer_reason,
        )
        await self.resolve_pending(transaction_id, f"checkpoint_reconciliation:{case_id}")

    async def propose_operation(
        self,
        transaction_id: str,
        operation_id: str,
        *,
        depends_on: tuple[str, ...] | list[str] | frozenset[str] = (),
    ) -> OperationContext:
        """Register one operation when its declared dependencies are clear.

        A pending approval or reconciliation blocks only operations that depend
        on it.  Independent read work may continue while the transaction awaits
        a human, but no dependency edge can bypass a durable pending case.
        """

        _identifier(transaction_id, "transaction_id")
        _identifier(operation_id, "operation_id")
        dependencies = frozenset(depends_on)
        if len(dependencies) != len(depends_on) or operation_id in dependencies:
            raise TransactionStateError("operation dependencies must be unique and cannot include itself")
        for dependency in dependencies:
            _identifier(dependency, "operation dependency")
        async with self._lock:
            record = self._record(transaction_id)
            self._require_nonterminal(record, transaction_id)
            if record.state not in {TransactionState.ACTIVE, TransactionState.AWAITING_HUMAN}:
                raise TransactionStateError("operations can only be proposed by an active transaction")
            if operation_id in record.operations:
                if record.state is TransactionState.AWAITING_HUMAN:
                    raise TransactionStateError("operations can only be proposed by an active transaction")
                raise TransactionStateError("operation_id is already registered in this transaction")
            blocked = [
                dependency
                for dependency in dependencies
                if dependency not in record.operations
                or record.operations[dependency].state not in _TERMINAL_OPERATION_STATES
                or any(
                    reason in {f"approval:{dependency}", f"reconciliation:{dependency}"}
                    for reason in record.pending_reasons
                )
            ]
            if blocked:
                raise TransactionStateError("operation dependencies are not resolved")
            record.operations[operation_id] = _OperationRecord(dependencies=dependencies)
        return OperationContext(self, transaction_id, operation_id)

    async def persist_pre_dispatch(
        self,
        transaction_id: str,
        operation_id: str,
        *,
        intent_id: str,
        grant_id: str,
        remaining_calls: int,
        audit_event: AuditEvent,
        approval_id: str | None = None,
        intent_metadata: Mapping[str, object] | None = None,
        checkpoint_id: str | None = None,
    ) -> OperationSnapshot:
        """Durably prepare a ready operation for dispatch exactly once.

        This delegates the approval, Call_Budget, audit, and intent writes to the
        journal's single SQLite transaction.  The in-memory lifecycle advances to
        ``intent_recorded`` only after that transaction commits, which gives
        dispatchers one explicit safe boundary to check before server contact.
        """

        async with self._lock:
            record = self._record(transaction_id)
            self._require_nonterminal(record, transaction_id)
            operation = self._operation(record, operation_id)
            if operation.state is not OperationState.READY:
                raise TransactionStateError(
                    "pre-dispatch persistence requires a ready operation"
                )
            if any(reason.startswith("checkpoint_reconciliation:") for reason in record.pending_reasons):
                raise TransactionStateError("checkpoint reconciliation blocks dependent dispatch")
            if checkpoint_id is not None:
                _identifier(checkpoint_id, "checkpoint_id")
                checkpoint = await self._journal.get_checkpoint(checkpoint_id)
                if checkpoint.transaction_id != transaction_id:
                    raise TransactionStateError("checkpoint does not belong to this transaction")
            persisted_metadata = dict(intent_metadata or {})
            existing_dependencies = persisted_metadata.get("depends_on")
            dependency_list = sorted(operation.dependencies)
            if existing_dependencies is not None and existing_dependencies != dependency_list:
                raise TransactionStateError("intent metadata dependencies do not match operation dependencies")
            persisted_metadata["depends_on"] = dependency_list
            if checkpoint_id is not None:
                persisted_metadata["checkpoint_id"] = checkpoint_id
            await self._journal.persist_pre_dispatch(
                transaction_id=transaction_id,
                intent_id=intent_id,
                operation_id=operation_id,
                grant_id=grant_id,
                remaining_calls=remaining_calls,
                audit_event=audit_event,
                approval_id=approval_id,
                intent_metadata=persisted_metadata,
            )
            operation.intent_id = intent_id
            operation.state = OperationState.INTENT_RECORDED
            return self._operation_snapshot(operation_id, operation)

    async def transition_operation(
        self, transaction_id: str, operation_id: str, target: OperationState
    ) -> OperationSnapshot:
        """Move an operation through its explicit execution state graph."""

        try:
            target = OperationState(target)
        except (TypeError, ValueError) as exc:
            raise TransactionStateError("target must be a supported operation state") from exc
        async with self._lock:
            record = self._record(transaction_id)
            self._require_nonterminal(record, transaction_id)
            operation = self._operation(record, operation_id)
            allowed = _OPERATION_TRANSITIONS.get(operation.state, frozenset())
            if target not in allowed:
                raise TransactionStateError(
                    f"operation transition from {operation.state.value} to {target.value} is invalid"
                )
            operation.state = target
            if target in {OperationState.SUCCEEDED, OperationState.TOOL_ERROR}:
                operation.response_state = ResponseState.PENDING
            if target is OperationState.AWAITING_APPROVAL:
                record.pending_reasons.add(f"approval:{operation_id}")
                await self._set_state(record, transaction_id, TransactionState.AWAITING_HUMAN)
            elif operation.state is OperationState.READY:
                record.pending_reasons.discard(f"approval:{operation_id}")
                await self._return_active_if_resolved(record, transaction_id)
            elif target is OperationState.OUTCOME_UNKNOWN:
                record.pending_reasons.add(f"reconciliation:{operation_id}")
                await self._set_state(record, transaction_id, TransactionState.AWAITING_HUMAN)
            return self._operation_snapshot(operation_id, operation)

    async def record_outcome(
        self,
        transaction_id: str,
        operation_id: str,
        *,
        outcome_id: str,
        status: OutcomeStatus,
        reason_code: str,
        intent_id: str | None = None,
        reconciliation_case_id: str | None = None,
    ) -> OperationOutcome:
        """Record a terminal execution outcome after the corresponding state transition."""

        target = _state_for_outcome(status)
        async with self._lock:
            record = self._record(transaction_id)
            self._require_nonterminal(record, transaction_id)
            operation = self._operation(record, operation_id)
            if operation.state is not target:
                raise TransactionStateError(
                    "recorded outcome must match the operation's current terminal execution state"
                )
            if operation.outcome is not None:
                raise TransactionStateError("operation outcome is immutable once recorded")
            if operation.intent_id is not None and intent_id not in {None, operation.intent_id}:
                raise TransactionStateError("outcome intent_id does not match the recorded operation intent")
            resolved_intent_id = operation.intent_id if operation.intent_id is not None else intent_id
            response_release = _response_release(operation.response_state)
            outcome = OperationOutcome(
                outcome_id=outcome_id,
                operation_id=operation_id,
                status=status,
                reason_code=reason_code,
                response_release=response_release,
                intent_id=resolved_intent_id,
                reconciliation_case_id=reconciliation_case_id,
            )
            if operation.intent_id is not None:
                await self._journal.record_operation_outcome(outcome)
            operation.outcome = outcome
            return outcome

    async def classify_cancellation(
        self,
        transaction_id: str,
        operation_id: str,
        *,
        outcome_id: str,
        dispatch_proven_not_started: bool,
        reason_code: str = "operation_cancelled",
        reconciliation_case_id: str | None = None,
    ) -> OperationOutcome:
        """Record cancellation as not-dispatched only when that fact is proven.

        Once an intent exists, cancellation is ambiguous unless the adapter can
        prove no request write began.  Ambiguous cancellation creates a durable
        unknown outcome and reconciliation case; it never refunds or replays the
        original intent.
        """

        if not isinstance(dispatch_proven_not_started, bool):
            raise TypeError("dispatch_proven_not_started must be a boolean")
        async with self._lock:
            record = self._record(transaction_id)
            self._require_nonterminal(record, transaction_id)
            operation = self._operation(record, operation_id)
            if operation.state is OperationState.READY:
                if not dispatch_proven_not_started:
                    raise TransactionStateError("cancellation before intent must be proven not dispatched")
                operation.state = OperationState.NOT_DISPATCHED
            elif operation.state in {OperationState.INTENT_RECORDED, OperationState.DISPATCHED}:
                operation.state = (
                    OperationState.NOT_DISPATCHED
                    if dispatch_proven_not_started
                    else OperationState.OUTCOME_UNKNOWN
                )
            else:
                raise TransactionStateError("cancellation is not valid for the operation's current state")
            if operation.state is OperationState.OUTCOME_UNKNOWN:
                if operation.intent_id is None:
                    raise TransactionStateError("ambiguous cancellation requires a recorded intent")
                case_id = reconciliation_case_id or f"reconciliation:{operation.intent_id}"
                record.pending_reasons.add(f"reconciliation:{operation_id}")
                await self._set_state(record, transaction_id, TransactionState.AWAITING_HUMAN)
                status = OutcomeStatus.UNKNOWN
            else:
                case_id = None
                status = OutcomeStatus.NOT_DISPATCHED
            outcome = OperationOutcome(
                outcome_id=outcome_id,
                operation_id=operation_id,
                status=status,
                reason_code=reason_code,
                response_release=ResponseReleaseStatus.NOT_APPLICABLE,
                intent_id=operation.intent_id,
                reconciliation_case_id=case_id,
            )
            if operation.intent_id is not None:
                await self._journal.record_operation_outcome(outcome)
            operation.outcome = outcome
            return outcome

    async def transition_response(
        self, transaction_id: str, operation_id: str, target: ResponseState
    ) -> OperationSnapshot:
        """Release or withhold a completed response without changing its outcome."""

        try:
            target = ResponseState(target)
        except (TypeError, ValueError) as exc:
            raise TransactionStateError("target must be a supported response state") from exc
        async with self._lock:
            record = self._record(transaction_id)
            self._require_nonterminal(record, transaction_id)
            operation = self._operation(record, operation_id)
            if operation.state not in {OperationState.SUCCEEDED, OperationState.TOOL_ERROR}:
                raise TransactionStateError("only successful or tool-error operations have a releasable response")
            if operation.response_state is not ResponseState.PENDING or target not in {
                ResponseState.RELEASED,
                ResponseState.WITHHELD,
            }:
                raise TransactionStateError(
                    f"response transition from {operation.response_state.value} to {target.value} is invalid"
                )
            if operation.outcome is None:
                raise TransactionStateError("an execution outcome must be recorded before response handling")
            operation.response_state = target
            operation.outcome = OperationOutcome(
                outcome_id=operation.outcome.outcome_id,
                operation_id=operation.outcome.operation_id,
                status=operation.outcome.status,
                reason_code=operation.outcome.reason_code,
                response_release=_response_release(target),
                intent_id=operation.outcome.intent_id,
                reconciliation_case_id=operation.outcome.reconciliation_case_id,
            )
            if operation.intent_id is not None:
                await self._journal.update_outcome_response_release(operation.outcome)
            return self._operation_snapshot(operation_id, operation)

    async def withhold_result(
        self, transaction_id: str, operation_id: str, *, reason_code: str
    ) -> WithheldResult:
        """Withhold a completed response while preserving its successful execution outcome."""

        snapshot = await self.transition_response(
            transaction_id, operation_id, ResponseState.WITHHELD
        )
        assert snapshot.outcome is not None
        return WithheldResult(
            operation_id=operation_id,
            outcome_id=snapshot.outcome.outcome_id,
            execution_status=snapshot.outcome.status,
            reason_code=reason_code,
            reconciliation_case_id=snapshot.outcome.reconciliation_case_id,
        )

    async def mark_pending(self, transaction_id: str, reason: str) -> None:
        """Place a transaction in a generic human-resolution pending state."""

        _identifier(reason, "pending reason")
        async with self._lock:
            record = self._record(transaction_id)
            self._require_nonterminal(record, transaction_id)
            record.pending_reasons.add(reason)
            await self._set_state(record, transaction_id, TransactionState.AWAITING_HUMAN)

    async def resolve_pending(self, transaction_id: str, reason: str) -> None:
        """Clear one resolved pending reason and reactivate when no cases remain."""

        async with self._lock:
            record = self._record(transaction_id)
            self._require_nonterminal(record, transaction_id)
            if reason not in record.pending_reasons:
                raise TransactionStateError("pending reason is not registered for this transaction")
            record.pending_reasons.remove(reason)
            await self._return_active_if_resolved(record, transaction_id)

    async def commit(self, transaction_id: str) -> TransactionState:
        """Commit only when all operations are complete and no case remains pending."""

        async with self._lock:
            record = self._record(transaction_id)
            self._require_nonterminal(record, transaction_id)
            if record.state is TransactionState.AWAITING_HUMAN and record.pending_reasons:
                return record.state
            if record.state is TransactionState.MANUAL_INTERVENTION_REQUIRED:
                if record.pending_reasons:
                    raise TransactionStateError(
                        "manual-intervention transaction cannot commit with unresolved work"
                    )
            elif record.state is not TransactionState.ACTIVE:
                raise TransactionStateError("only an active transaction can begin commit")
            await self._set_state(record, transaction_id, TransactionState.COMMITTING)
            if record.pending_reasons:
                await self._set_state(record, transaction_id, TransactionState.AWAITING_HUMAN)
                return record.state
            incomplete = [
                operation_id
                for operation_id, operation in record.operations.items()
                if operation.state not in _TERMINAL_OPERATION_STATES
            ]
            if incomplete:
                await self._set_state(record, transaction_id, TransactionState.ACTIVE)
                raise TransactionStateError("cannot commit while operations are incomplete")
            unhandled_responses = [
                operation_id
                for operation_id, operation in record.operations.items()
                if operation.response_state is ResponseState.PENDING
            ]
            if unhandled_responses:
                await self._set_state(record, transaction_id, TransactionState.ACTIVE)
                raise TransactionStateError("cannot commit while response release is pending")
            await self._set_state(record, transaction_id, TransactionState.COMMITTED)
            return record.state

    async def begin_rollback(self, transaction_id: str) -> TransactionState:
        """Enter rollback from an active, pending, or manually managed transaction."""

        async with self._lock:
            record = self._record(transaction_id)
            self._require_nonterminal(record, transaction_id)
            if record.state not in {
                TransactionState.ACTIVE,
                TransactionState.AWAITING_HUMAN,
                TransactionState.MANUAL_INTERVENTION_REQUIRED,
            }:
                raise TransactionStateError("transaction cannot begin rollback from its current state")
            await self._set_state(record, transaction_id, TransactionState.ROLLING_BACK)
            return record.state

    async def finish_rollback(self, transaction_id: str, *, compensated: bool = False) -> TransactionState:
        """Finish rollback with its accurate terminal outcome label."""

        async with self._lock:
            record = self._record(transaction_id)
            if record.state is not TransactionState.ROLLING_BACK:
                raise TransactionStateError("only a rolling-back transaction can finish rollback")
            target = TransactionState.COMPENSATED if compensated else TransactionState.ROLLED_BACK
            await self._set_state(record, transaction_id, target)
            return record.state

    async def require_manual_intervention(self, transaction_id: str) -> TransactionState:
        """Escalate an unresolved human-pending transaction to manual intervention."""

        async with self._lock:
            record = self._record(transaction_id)
            self._require_nonterminal(record, transaction_id)
            if record.state is not TransactionState.AWAITING_HUMAN:
                raise TransactionStateError("manual intervention requires a human-pending transaction")
            await self._set_state(record, transaction_id, TransactionState.MANUAL_INTERVENTION_REQUIRED)
            return record.state

    async def close(self, transaction_id: str) -> TransactionState:
        """Close a manually resolved transaction without claiming commit or rollback."""

        async with self._lock:
            record = self._record(transaction_id)
            self._require_nonterminal(record, transaction_id)
            if record.state is not TransactionState.MANUAL_INTERVENTION_REQUIRED:
                raise TransactionStateError("only manual-intervention transactions can be closed")
            await self._set_state(record, transaction_id, TransactionState.CLOSED)
            return record.state

    async def _ensure_transaction(self, transaction_id: str) -> None:
        async with self._lock:
            record = self._transactions.get(transaction_id)
            if record is None:
                await self._journal.create_transaction(transaction_id, status=TransactionState.ACTIVE.value)
                record = _TransactionRecord(
                    state=TransactionState.ACTIVE, pending_reasons=set(), operations={}
                )
                self._transactions[transaction_id] = record
            self._require_nonterminal(record, transaction_id)

    async def _enter_context(self, transaction_id: str) -> None:
        async with self._lock:
            record = self._record(transaction_id)
            self._require_nonterminal(record, transaction_id)
            record.context_depth += 1

    async def _exit_context(self, transaction_id: str, exc_type: object | None) -> None:
        async with self._lock:
            record = self._record(transaction_id)
            if record.context_depth < 1:
                raise TransactionStateError("transaction context was not entered")
            record.context_depth -= 1
            outermost = record.context_depth == 0
            terminal = record.state in _TERMINAL_TRANSACTION_STATES
        if not outermost or terminal:
            return
        if exc_type is not None:
            await self.begin_rollback(transaction_id)
            await self.finish_rollback(transaction_id)
        else:
            snapshot = await self.snapshot(transaction_id)
            if snapshot.state is TransactionState.ACTIVE:
                await self.commit(transaction_id)

    async def _set_state(
        self, record: _TransactionRecord, transaction_id: str, target: TransactionState
    ) -> None:
        if record.state is target:
            return
        await self._journal.update_transaction_status(transaction_id, target.value)
        record.state = target

    async def _return_active_if_resolved(
        self, record: _TransactionRecord, transaction_id: str
    ) -> None:
        if not record.pending_reasons and record.state is TransactionState.AWAITING_HUMAN:
            await self._set_state(record, transaction_id, TransactionState.ACTIVE)

    @staticmethod
    def _record_from_recovery(recovered: RecoveredTransaction) -> _TransactionRecord:
        try:
            state = TransactionState(recovered.status)
        except ValueError as exc:
            raise TransactionStateError("recovered transaction has an invalid state") from exc
        operations: dict[str, _OperationRecord] = {}
        pending_reasons: set[str] = set()
        for recovered_operation in recovered.operations:
            outcome = recovered_operation.outcome
            operation = _OperationRecord(
                state=_state_for_outcome(outcome.status),
                response_state=ResponseState(outcome.response_release.value),
                outcome=outcome,
                intent_id=recovered_operation.intent_id,
                dependencies=frozenset(recovered_operation.dependencies),
            )
            operations[recovered_operation.operation_id] = operation
        for pending_case in recovered.pending_cases:
            operation_id = pending_case.operation_id
            if pending_case.kind == "checkpoint_reconciliation":
                pending_reasons.add(f"checkpoint_reconciliation:{pending_case.record_id}")
                continue
            reason = f"{pending_case.kind}:{operation_id or pending_case.record_id}"
            pending_reasons.add(reason)
            if operation_id is None:
                continue
            existing = operations.get(operation_id)
            pending_state = (
                OperationState.AWAITING_APPROVAL
                if pending_case.kind == "approval"
                else OperationState.OUTCOME_UNKNOWN
            )
            if existing is None:
                operations[operation_id] = _OperationRecord(state=pending_state)
            elif pending_case.kind == "approval" and existing.state is not OperationState.AWAITING_APPROVAL:
                raise TransactionStateError("pending approval conflicts with recovered operation state")
            elif pending_case.kind == "reconciliation" and existing.state is not OperationState.OUTCOME_UNKNOWN:
                raise TransactionStateError("pending reconciliation conflicts with recovered operation state")
        if pending_reasons and state is not TransactionState.AWAITING_HUMAN:
            raise TransactionStateError("unresolved recovered work must await human resolution")
        return _TransactionRecord(state=state, pending_reasons=pending_reasons, operations=operations)

    @staticmethod
    def _snapshot_from_record(
        transaction_id: str, record: _TransactionRecord
    ) -> TransactionSnapshot:
        return TransactionSnapshot(
            transaction_id=transaction_id,
            state=record.state,
            pending_reasons=frozenset(record.pending_reasons),
            operations=MappingProxyType(
                {
                    operation_id: TransactionCoordinator._operation_snapshot(operation_id, operation)
                    for operation_id, operation in record.operations.items()
                }
            ),
        )

    def _record(self, transaction_id: str) -> _TransactionRecord:
        _identifier(transaction_id, "transaction_id")
        try:
            return self._transactions[transaction_id]
        except KeyError as exc:
            raise TransactionStateError("transaction is not managed by this coordinator") from exc

    @staticmethod
    def _operation(record: _TransactionRecord, operation_id: str) -> _OperationRecord:
        _identifier(operation_id, "operation_id")
        try:
            return record.operations[operation_id]
        except KeyError as exc:
            raise TransactionStateError("operation is not registered in this transaction") from exc

    @staticmethod
    def _require_nonterminal(record: _TransactionRecord, transaction_id: str) -> None:
        if record.state in _TERMINAL_TRANSACTION_STATES:
            raise TransactionStateError(
                f"transaction {transaction_id} is terminal and cannot be modified"
            )

    @staticmethod
    def _operation_snapshot(operation_id: str, operation: _OperationRecord) -> OperationSnapshot:
        return OperationSnapshot(
            operation_id=operation_id,
            state=operation.state,
            response_state=operation.response_state,
            outcome=operation.outcome,
            dependencies=operation.dependencies,
        )


class TransactionContext:
    """Async context facade for one coordinator-managed transaction."""

    def __init__(self, coordinator: TransactionCoordinator, transaction_id: str) -> None:
        self._coordinator = coordinator
        self.transaction_id = _identifier(transaction_id, "transaction_id")
        self._started = False

    async def start(self) -> TransactionContext:
        """Durably create the transaction if this context has not started yet."""

        if not self._started:
            await self._coordinator._ensure_transaction(self.transaction_id)
            self._started = True
        return self

    async def __aenter__(self) -> TransactionContext:
        await self.start()
        await self._coordinator._enter_context(self.transaction_id)
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        await self._coordinator._exit_context(self.transaction_id, exc_type)
        return False

    async def snapshot(self) -> TransactionSnapshot:
        return await self._coordinator.snapshot(self.transaction_id)

    async def capture_checkpoint(self, *, checkpoint_id: str, state_adapter: StateAdapter) -> Checkpoint:
        return await self._coordinator.capture_checkpoint(
            self.transaction_id, checkpoint_id=checkpoint_id, state_adapter=state_adapter
        )

    async def restore_checkpoint(self, *, checkpoint_id: str, state_adapter: StateAdapter) -> int:
        return await self._coordinator.restore_checkpoint(
            self.transaction_id, checkpoint_id=checkpoint_id, state_adapter=state_adapter
        )

    async def resolve_checkpoint_reconciliation(
        self,
        *,
        checkpoint_id: str,
        action_id: str,
        reviewer_id: str,
        reviewer_reason: str | None = None,
    ) -> None:
        await self._coordinator.resolve_checkpoint_reconciliation(
            self.transaction_id,
            checkpoint_id=checkpoint_id,
            action_id=action_id,
            reviewer_id=reviewer_id,
            reviewer_reason=reviewer_reason,
        )

    async def operation(self, operation_id: str) -> OperationContext:
        return await self._coordinator.propose_operation(self.transaction_id, operation_id)

    async def commit(self) -> TransactionState:
        return await self._coordinator.commit(self.transaction_id)

    async def begin_rollback(self) -> TransactionState:
        return await self._coordinator.begin_rollback(self.transaction_id)

    async def finish_rollback(self, *, compensated: bool = False) -> TransactionState:
        return await self._coordinator.finish_rollback(self.transaction_id, compensated=compensated)

    async def mark_pending(self, reason: str) -> None:
        await self._coordinator.mark_pending(self.transaction_id, reason)

    async def resolve_pending(self, reason: str) -> None:
        await self._coordinator.resolve_pending(self.transaction_id, reason)


class OperationContext:
    """Facade for legal state changes of one transaction operation."""

    def __init__(
        self, coordinator: TransactionCoordinator, transaction_id: str, operation_id: str
    ) -> None:
        self._coordinator = coordinator
        self.transaction_id = transaction_id
        self.operation_id = operation_id

    async def transition(self, target: OperationState) -> OperationSnapshot:
        return await self._coordinator.transition_operation(
            self.transaction_id, self.operation_id, target
        )

    async def ready(self) -> OperationSnapshot:
        return await self.transition(OperationState.READY)

    async def await_approval(self) -> OperationSnapshot:
        return await self.transition(OperationState.AWAITING_APPROVAL)

    async def persist_pre_dispatch(
        self,
        *,
        intent_id: str,
        grant_id: str,
        remaining_calls: int,
        audit_event: AuditEvent,
        approval_id: str | None = None,
        intent_metadata: Mapping[str, object] | None = None,
        checkpoint_id: str | None = None,
    ) -> OperationSnapshot:
        """Record atomic pre-dispatch state before the caller contacts the server."""

        return await self._coordinator.persist_pre_dispatch(
            self.transaction_id,
            self.operation_id,
            intent_id=intent_id,
            grant_id=grant_id,
            remaining_calls=remaining_calls,
            audit_event=audit_event,
            approval_id=approval_id,
            intent_metadata=intent_metadata,
            checkpoint_id=checkpoint_id,
        )

    async def intent_recorded(self) -> OperationSnapshot:
        return await self.transition(OperationState.INTENT_RECORDED)

    async def dispatched(self) -> OperationSnapshot:
        return await self.transition(OperationState.DISPATCHED)

    async def not_dispatched(self) -> OperationSnapshot:
        return await self.transition(OperationState.NOT_DISPATCHED)

    async def succeed(self) -> OperationSnapshot:
        return await self.transition(OperationState.SUCCEEDED)

    async def fail(self) -> OperationSnapshot:
        return await self.transition(OperationState.FAILED)

    async def tool_error(self) -> OperationSnapshot:
        return await self.transition(OperationState.TOOL_ERROR)

    async def outcome_unknown(self) -> OperationSnapshot:
        return await self.transition(OperationState.OUTCOME_UNKNOWN)

    async def classify_cancellation(
        self,
        *,
        outcome_id: str,
        dispatch_proven_not_started: bool,
        reason_code: str = "operation_cancelled",
        reconciliation_case_id: str | None = None,
    ) -> OperationOutcome:
        """Persist cancellation certainty without retrying the operation."""

        return await self._coordinator.classify_cancellation(
            self.transaction_id,
            self.operation_id,
            outcome_id=outcome_id,
            dispatch_proven_not_started=dispatch_proven_not_started,
            reason_code=reason_code,
            reconciliation_case_id=reconciliation_case_id,
        )

    async def record_outcome(
        self,
        *,
        outcome_id: str,
        status: OutcomeStatus,
        reason_code: str,
        intent_id: str | None = None,
        reconciliation_case_id: str | None = None,
    ) -> OperationOutcome:
        return await self._coordinator.record_outcome(
            self.transaction_id,
            self.operation_id,
            outcome_id=outcome_id,
            status=status,
            reason_code=reason_code,
            intent_id=intent_id,
            reconciliation_case_id=reconciliation_case_id,
        )

    async def release(self) -> OperationSnapshot:
        return await self._coordinator.transition_response(
            self.transaction_id, self.operation_id, ResponseState.RELEASED
        )

    async def withhold(self, *, reason_code: str) -> WithheldResult:
        return await self._coordinator.withhold_result(
            self.transaction_id, self.operation_id, reason_code=reason_code
        )


def _state_for_outcome(status: OutcomeStatus) -> OperationState:
    try:
        status = OutcomeStatus(status)
    except (TypeError, ValueError) as exc:
        raise TransactionStateError("status must be a supported operation outcome status") from exc
    return {
        OutcomeStatus.NOT_DISPATCHED: OperationState.NOT_DISPATCHED,
        OutcomeStatus.SUCCEEDED: OperationState.SUCCEEDED,
        OutcomeStatus.FAILED: OperationState.FAILED,
        OutcomeStatus.TOOL_ERROR: OperationState.TOOL_ERROR,
        OutcomeStatus.UNKNOWN: OperationState.OUTCOME_UNKNOWN,
    }[status]


def _response_release(state: ResponseState) -> ResponseReleaseStatus:
    return ResponseReleaseStatus(state.value)


def _identifier(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise TransactionStateError(f"{field_name} must be a non-empty string")
    return value


__all__ = [
    "OperationContext",
    "OperationSnapshot",
    "OperationState",
    "ResponseState",
    "TransactionContext",
    "TransactionCoordinator",
    "TransactionSnapshot",
    "TransactionState",
]
