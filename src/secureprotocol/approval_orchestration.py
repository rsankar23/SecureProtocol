"""Durable, fresh approval orchestration before MCP dispatch.

The orchestrator deliberately stops at the durable pre-dispatch boundary.  The
caller records whether the adapter actually started dispatch afterwards, so an
approval remains consumed even when a later failure proves no dispatch occurred.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Awaitable, TypeVar

from .approval import ApprovalBinding, ApprovalSnapshot, ApprovalStateMachine, ApprovalStatus
from .errors import ApprovalDeniedError, ApprovalExpiredError, ApprovalRequiredError, StaleApprovalError
from .escalation import (
    ApprovalDecision,
    ApprovalReviewRequest,
    EscalationService,
)
from .journal import TransactionJournal
from .models import AuditEvent
from .transaction import OperationContext, OperationSnapshot

_T = TypeVar("_T")
_CurrentBinding = Callable[[], ApprovalBinding | Awaitable[ApprovalBinding]]
_Clock = Callable[[], datetime]


class ApprovalOrchestrator:
    """Persist, obtain, and freshly validate one human approval.

    A transaction operation is moved to ``awaiting_approval`` before any handler
    call.  That transition completes within ``handoff_bound_seconds`` and its
    coordinator lock has already been released when the handler waits.  The
    approved journal row is consumed only by ``OperationContext.persist_pre_dispatch``
    in the same durable transaction as call budget, audit metadata, and intent.
    """

    def __init__(
        self,
        journal: TransactionJournal,
        *,
        escalation_service: EscalationService | None,
        state_machine: ApprovalStateMachine | None = None,
        handoff_bound_seconds: float = 1.0,
        clock: _Clock | None = None,
    ) -> None:
        if not isinstance(journal, TransactionJournal):
            raise TypeError("journal must be a TransactionJournal")
        if escalation_service is not None and not isinstance(escalation_service, EscalationService):
            raise TypeError("escalation_service must be an EscalationService or None")
        if state_machine is not None and not isinstance(state_machine, ApprovalStateMachine):
            raise TypeError("state_machine must be an ApprovalStateMachine")
        if isinstance(handoff_bound_seconds, bool) or not isinstance(handoff_bound_seconds, (int, float)):
            raise TypeError("handoff_bound_seconds must be a positive number")
        if handoff_bound_seconds <= 0:
            raise ValueError("handoff_bound_seconds must be a positive number")
        self._journal = journal
        self._escalation_service = escalation_service
        self._state_machine = state_machine or ApprovalStateMachine(clock=clock)
        self._handoff_bound_seconds = float(handoff_bound_seconds)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._locks: dict[str, asyncio.Lock] = {}
        self._locks_guard = asyncio.Lock()

    async def request_and_persist(
        self,
        *,
        binding: ApprovalBinding,
        review_request: ApprovalReviewRequest,
        operation: OperationContext,
    ) -> ApprovalSnapshot:
        """Create and persist one request, then wait for a handler decision.

        No transaction lock is held after the short handoff transition.  A missing
        handler leaves the durable request pending and fails closed.
        """

        self._validate_request(binding, review_request, operation)
        lock = await self._lock_for(binding.approval_id)
        async with lock:
            await self._state_machine.create(binding)
            await self._journal.create_approval(binding, operation_id=operation.operation_id)
            try:
                await asyncio.wait_for(operation.await_approval(), self._handoff_bound_seconds)
            except TimeoutError as exc:
                raise ApprovalRequiredError(
                    "approval handoff did not release the transaction lock in time",
                    correlation_id=binding.approval_id,
                ) from exc

        # The transaction coordinator lock from await_approval is released here.
        if self._escalation_service is None:
            raise ApprovalRequiredError(
                "no escalation handler is available for required approval",
                correlation_id=binding.approval_id,
            )

        try:
            decision = await asyncio.wait_for(
                self._escalation_service.review_approval(review_request),
                timeout=self._seconds_until(binding.expires_at),
            )
        except TimeoutError as exc:
            await self._expire(binding.approval_id)
            raise ApprovalExpiredError("approval has expired", correlation_id=binding.approval_id) from exc

        async with lock:
            if decision.decision is ApprovalDecision.APPROVE:
                snapshot = await self._state_machine.approve(
                    binding.approval_id,
                    reviewer_id=decision.reviewer_id,
                    reviewer_reason=decision.reason,
                )
            else:
                snapshot = await self._state_machine.deny(
                    binding.approval_id,
                    reviewer_id=decision.reviewer_id,
                    reviewer_reason=decision.reason,
                )
            await self._journal.record_approval_decision(
                binding.approval_id,
                approved=snapshot.status is ApprovalStatus.APPROVED,
                reviewer_id=decision.reviewer_id,
                reviewer_reason=decision.reason,
                decided_at=snapshot.decided_at or self._now(),
            )
            if snapshot.status is ApprovalStatus.DENIED:
                raise ApprovalDeniedError("approval was denied", correlation_id=binding.approval_id)
            return snapshot

    async def consume_in_pre_dispatch(
        self,
        *,
        binding: ApprovalBinding,
        operation: OperationContext,
        current_binding: _CurrentBinding,
        intent_id: str,
        grant_id: str,
        remaining_calls: int,
        audit_event: AuditEvent,
        intent_metadata: Mapping[str, object] | None = None,
    ) -> OperationSnapshot:
        """Freshly validate and atomically consume an approved request.

        A changed binding is voided and durable invalidation is recorded before
        this method raises.  A valid approval becomes consumed only after the
        journal's atomic pre-dispatch write commits.
        """

        if not isinstance(binding, ApprovalBinding):
            raise TypeError("binding must be an ApprovalBinding")
        if operation.transaction_id != binding.transaction_id:
            raise ValueError("operation transaction_id must match approval binding")
        if not callable(current_binding):
            raise TypeError("current_binding must be callable")
        lock = await self._lock_for(binding.approval_id)
        async with lock:
            current = await _resolve_current_binding(current_binding)
            try:
                await self._state_machine.validate(binding.approval_id, current=current)
            except StaleApprovalError:
                snapshot = await self._state_machine.snapshot(binding.approval_id)
                await self._journal.void_approval(
                    binding.approval_id, changed_fields=snapshot.voided_fields
                )
                raise
            except ApprovalExpiredError:
                await self._expire(binding.approval_id)
                raise

            # Resolving the pending transaction state is not authorization: the
            # following journal transaction remains the only consumption point.
            await operation.ready()
            prepared = await operation.persist_pre_dispatch(
                intent_id=intent_id,
                grant_id=grant_id,
                remaining_calls=remaining_calls,
                audit_event=audit_event,
                approval_id=binding.approval_id,
                intent_metadata=intent_metadata,
            )
            await self._state_machine.mark_consumed_after_persistence(binding.approval_id)
            return prepared

    async def mark_dispatched(self, approval_id: str) -> ApprovalSnapshot:
        """Record that the single authorized adapter dispatch attempt began."""

        return await self._state_machine.mark_dispatched(approval_id)

    async def mark_not_dispatched(self, approval_id: str) -> ApprovalSnapshot:
        """Record proven non-dispatch without restoring the consumed approval."""

        return await self._state_machine.mark_not_dispatched(approval_id)

    async def mark_unknown(self, approval_id: str) -> ApprovalSnapshot:
        """Record dispatch uncertainty without restoring the consumed approval."""

        return await self._state_machine.mark_unknown(approval_id)

    async def snapshot(self, approval_id: str) -> ApprovalSnapshot:
        """Return the current state and durably mirror expiration when needed."""

        snapshot = await self._state_machine.snapshot(approval_id)
        if snapshot.status is ApprovalStatus.EXPIRED:
            await self._journal.expire_approval(approval_id)
        return snapshot

    async def _expire(self, approval_id: str) -> None:
        snapshot = await self._state_machine.snapshot(approval_id)
        if snapshot.status is ApprovalStatus.EXPIRED:
            await self._journal.expire_approval(approval_id)

    async def _lock_for(self, approval_id: str) -> asyncio.Lock:
        async with self._locks_guard:
            return self._locks.setdefault(approval_id, asyncio.Lock())

    def _seconds_until(self, expires_at: datetime) -> float:
        remaining = (expires_at - self._now()).total_seconds()
        if remaining <= 0:
            return 0.000_001
        return remaining

    def _now(self) -> datetime:
        value = self._clock()
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise TypeError("clock must return a timezone-aware datetime")
        return value.astimezone(timezone.utc)

    @staticmethod
    def _validate_request(
        binding: ApprovalBinding, review_request: ApprovalReviewRequest, operation: OperationContext
    ) -> None:
        if not isinstance(binding, ApprovalBinding):
            raise TypeError("binding must be an ApprovalBinding")
        if not isinstance(review_request, ApprovalReviewRequest):
            raise TypeError("review_request must be an ApprovalReviewRequest")
        if not isinstance(operation, OperationContext):
            raise TypeError("operation must be an OperationContext")
        if review_request.binding != binding:
            raise ValueError("review request binding must match binding")
        if operation.transaction_id != binding.transaction_id:
            raise ValueError("operation transaction_id must match approval binding")


async def _resolve_current_binding(factory: _CurrentBinding) -> ApprovalBinding:
    value = factory()
    if inspect.isawaitable(value):
        value = await value
    if not isinstance(value, ApprovalBinding):
        raise TypeError("current_binding must return an ApprovalBinding")
    return value


__all__ = ["ApprovalOrchestrator"]
