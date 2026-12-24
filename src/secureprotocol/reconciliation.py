"""Durable reconciliation and safe follow-up operation selection.

A reconciliation case preserves an ambiguous execution outcome. A reviewer may
record a local conclusion, or choose a configured recovery operation. Recovery
operations are evaluated as new work: they receive a new operation ID, durable
intent, and a fresh approval when current policy or the target effect contract
requires one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Awaitable

from .approval import ApprovalBinding
from .approval_orchestration import ApprovalOrchestrator, _CurrentBinding
from .errors import JournalError, PolicyDeniedError
from .external_effects import (
    requires_fresh_approval,
    stable_idempotency_key,
    validate_fresh_approval_binding,
)
from .escalation import (
    ApprovalReviewRequest,
    EscalationService,
    ReconciliationReviewRequest,
)
from .journal import ReconciliationCaseRecord, TransactionJournal
from .models import AuditEvent, EffectContract, OperationRequest
from .policy import Decision, DecisionOutcome, PolicyEngine
from .transaction import OperationContext, TransactionCoordinator


class ReconciliationAction(StrEnum):
    """Reviewer actions supported by the initial external-effect contracts."""

    MARK_COMPLETE = "mark_complete"
    ABORT = "abort"
    STATUS_CHECK = "status_check"
    COMPENSATE = "compensate"


_SIDE_EFFECT_ACTIONS = frozenset(
    {ReconciliationAction.STATUS_CHECK, ReconciliationAction.COMPENSATE}
)


@dataclass(frozen=True, slots=True)
class ReconciliationSelection:
    """A current-policy-approved reviewer choice before dispatch preparation."""

    case: ReconciliationCaseRecord
    action: ReconciliationAction
    request: OperationRequest | None
    decision: Decision | None
    requires_approval: bool
    target_contract: EffectContract | None = None
    idempotency_key: str | None = None

    @property
    def is_new_side_effect(self) -> bool:
        return self.request is not None


class ReconciliationOrchestrator:
    """Restrict reconciliation choices and durably prepare follow-up work.

    The original unknown outcome is read from the journal, never supplied by a
    caller.  This prevents a reviewer resolution from substituting a successful
    or failed result for an ambiguous external effect.
    """

    def __init__(
        self,
        journal: TransactionJournal,
        *,
        policy: PolicyEngine,
        effect_contracts: Mapping[str, EffectContract],
        escalation_service: EscalationService | None = None,
    ) -> None:
        if not isinstance(journal, TransactionJournal):
            raise TypeError("journal must be a TransactionJournal")
        if not isinstance(policy, PolicyEngine):
            raise TypeError("policy must be a PolicyEngine")
        if escalation_service is not None and not isinstance(escalation_service, EscalationService):
            raise TypeError("escalation_service must be an EscalationService or None")
        contracts = dict(effect_contracts)
        if any(not isinstance(name, str) or not name for name in contracts):
            raise TypeError("effect contract keys must be non-empty strings")
        if any(not isinstance(contract, EffectContract) for contract in contracts.values()):
            raise TypeError("effect_contracts must contain EffectContract values")
        if any(contract.operation != name for name, contract in contracts.items()):
            raise ValueError("effect contract keys must match contract operations")
        self._journal = journal
        self._policy = policy
        self._contracts = contracts
        self._escalation_service = escalation_service

    async def allowed_actions(
        self, case_id: str, *, source_operation: str
    ) -> frozenset[ReconciliationAction]:
        """Return actions allowed by the current trusted source contract."""

        case = await self._journal.get_reconciliation_case(case_id)
        self._source_contract(source_operation)
        return self._actions_for_contract(self._source_contract(source_operation), case)

    async def review(
        self, case_id: str, *, source_operation: str, summary: str
    ) -> tuple[ReconciliationCaseRecord, str | None, str | None]:
        """Ask the trusted handler to choose from contract-limited actions.

        This method only obtains and attributes the human choice.  Call
        :meth:`select_action` with the current operation request before any
        side-effecting choice can be prepared.
        """

        if self._escalation_service is None:
            raise JournalError("no escalation handler is available for reconciliation")
        case = await self._journal.get_reconciliation_case(case_id)
        actions = await self.allowed_actions(case_id, source_operation=source_operation)
        decision = await self._escalation_service.review_reconciliation(
            ReconciliationReviewRequest(
                case_id=case.case_id,
                transaction_id=case.transaction_id,
                summary=summary,
                allowed_actions=frozenset(action.value for action in actions),
            )
        )
        return case, decision.action, decision.reviewer_id

    async def select_action(
        self,
        case_id: str,
        *,
        source_operation: str,
        action: ReconciliationAction | str,
        request: OperationRequest | None = None,
    ) -> ReconciliationSelection:
        """Intersect a reviewer action with current contracts and policy.

        Status checks and compensation must target the exact operation named by
        the source contract. The target operation also needs its own current
        effect contract, so a stale or unconfigured recovery action cannot gain
        authority through an older case.
        """

        case = await self._journal.get_reconciliation_case(case_id)
        try:
            action = ReconciliationAction(action)
        except (TypeError, ValueError) as exc:
            raise JournalError("reconciliation action is unsupported") from exc
        source_contract = self._source_contract(source_operation)
        allowed = self._actions_for_contract(source_contract, case)
        if action not in allowed:
            raise JournalError("reconciliation action is not permitted by the effect contract")

        if action not in _SIDE_EFFECT_ACTIONS:
            if request is not None:
                raise JournalError("local reconciliation actions cannot include an operation")
            return ReconciliationSelection(
                case=case,
                action=action,
                request=None,
                decision=None,
                requires_approval=False,
            )

        if not isinstance(request, OperationRequest):
            raise JournalError("side-effecting reconciliation action requires a new operation")
        if request.transaction_id != case.transaction_id:
            raise JournalError("new reconciliation operation must use the case transaction")
        expected_operation = (
            source_contract.status_check_operation
            if action is ReconciliationAction.STATUS_CHECK
            else source_contract.compensation_operation
        )
        if request.name != expected_operation:
            raise JournalError("reconciliation operation does not match the effect contract")
        try:
            target_contract = self._source_contract(request.name)
        except JournalError as exc:
            raise JournalError("reconciliation operation has no current effect contract") from exc
        decision = self._policy.evaluate(request)
        if decision.outcome is DecisionOutcome.DENY:
            raise PolicyDeniedError(
                "current policy denies the reconciliation operation",
                case_id=case.case_id,
                operation_id=request.operation_id,
            )
        return ReconciliationSelection(
            case=case,
            action=action,
            request=request,
            decision=decision,
            requires_approval=requires_fresh_approval(target_contract, decision.outcome),
            target_contract=target_contract,
            idempotency_key=stable_idempotency_key(request, target_contract),
        )

    async def resolve_local_action(
        self,
        selection: ReconciliationSelection,
        *,
        action_id: str,
        reviewer_id: str,
        reviewer_reason: str | None = None,
    ) -> ReconciliationCaseRecord:
        """Persist a non-side-effecting reviewer conclusion exactly once."""

        self._validate_selection(selection, require_side_effect=False)
        return await self._journal.resolve_reconciliation_case(
            case_id=selection.case.case_id,
            action_id=action_id,
            action=selection.action.value,
            reviewer_id=reviewer_id,
            reviewer_reason=reviewer_reason,
        )

    async def prepare_new_operation(
        self,
        selection: ReconciliationSelection,
        *,
        coordinator: TransactionCoordinator,
        intent_id: str,
        grant_id: str,
        remaining_calls: int,
        audit_event: AuditEvent,
        action_id: str,
        reviewer_id: str,
        reviewer_reason: str | None = None,
        approval_orchestrator: ApprovalOrchestrator | None = None,
        approval_binding: ApprovalBinding | None = None,
        approval_review_request: ApprovalReviewRequest | None = None,
        current_binding: _CurrentBinding | None = None,
    ) -> OperationContext:
        """Create a separate operation intent and required fresh approval.

        The pending reason for the original unknown operation is removed only
        long enough to register the new follow-up operation. If preparation
        fails, the original case remains pending and its unknown outcome remains
        unchanged. This method does not dispatch; callers dispatch only after it
        returns the newly prepared operation context.
        """

        self._validate_selection(selection, require_side_effect=True)
        if not isinstance(coordinator, TransactionCoordinator):
            raise TypeError("coordinator must be a TransactionCoordinator")
        assert selection.request is not None
        assert selection.target_contract is not None
        case = selection.case
        pending_reason = f"reconciliation:{case.original_outcome.operation_id}"
        intent_metadata: dict[str, str] = {"reconciliation_case_id": case.case_id}
        if selection.idempotency_key is not None:
            intent_metadata["idempotency_key"] = selection.idempotency_key
        await coordinator.resolve_pending(case.transaction_id, pending_reason)
        try:
            operation = await coordinator.propose_operation(
                case.transaction_id, selection.request.operation_id
            )
            if selection.requires_approval:
                if not all(
                    value is not None
                    for value in (
                        approval_orchestrator,
                        approval_binding,
                        approval_review_request,
                        current_binding,
                    )
                ):
                    raise JournalError("reconciliation operation requires a fresh approval")
                assert approval_orchestrator is not None
                assert approval_binding is not None
                assert approval_review_request is not None
                assert current_binding is not None
                validate_fresh_approval_binding(
                    approval_binding,
                    selection.request,
                    selection.target_contract,
                    required=True,
                )
                if approval_binding.transaction_id != case.transaction_id:
                    raise JournalError("approval binding transaction does not match reconciliation case")
                await approval_orchestrator.request_and_persist(
                    binding=approval_binding,
                    review_request=approval_review_request,
                    operation=operation,
                )
                await approval_orchestrator.consume_in_pre_dispatch(
                    binding=approval_binding,
                    operation=operation,
                    current_binding=current_binding,
                    intent_id=intent_id,
                    grant_id=grant_id,
                    remaining_calls=remaining_calls,
                    audit_event=audit_event,
                    intent_metadata=intent_metadata,
                )
                approval_id = approval_binding.approval_id
            else:
                await operation.ready()
                await operation.persist_pre_dispatch(
                    intent_id=intent_id,
                    grant_id=grant_id,
                    remaining_calls=remaining_calls,
                    audit_event=audit_event,
                    intent_metadata=intent_metadata,
                )
                approval_id = None
            await self._journal.resolve_reconciliation_case(
                case_id=case.case_id,
                action_id=action_id,
                action=selection.action.value,
                reviewer_id=reviewer_id,
                reviewer_reason=reviewer_reason,
                next_operation_id=selection.request.operation_id,
                next_intent_id=intent_id,
                approval_id=approval_id,
            )
            return operation
        except Exception:
            await coordinator.mark_pending(case.transaction_id, pending_reason)
            raise

    def _source_contract(self, operation: str | None) -> EffectContract:
        if not isinstance(operation, str) or not operation:
            raise JournalError("reconciliation source operation is invalid")
        try:
            return self._contracts[operation]
        except KeyError as exc:
            raise JournalError("reconciliation source has no current effect contract") from exc

    @staticmethod
    def _actions_for_contract(
        contract: EffectContract, case: ReconciliationCaseRecord
    ) -> frozenset[ReconciliationAction]:
        if case.status != "pending":
            return frozenset()
        actions = {ReconciliationAction.MARK_COMPLETE, ReconciliationAction.ABORT}
        if contract.status_check_operation is not None:
            actions.add(ReconciliationAction.STATUS_CHECK)
        if contract.compensation_operation is not None:
            actions.add(ReconciliationAction.COMPENSATE)
        return frozenset(actions)

    @staticmethod
    def _validate_selection(selection: ReconciliationSelection, *, require_side_effect: bool) -> None:
        if not isinstance(selection, ReconciliationSelection):
            raise TypeError("selection must be a ReconciliationSelection")
        if selection.case.status != "pending":
            raise JournalError("reconciliation case is already resolved")
        if require_side_effect != selection.is_new_side_effect:
            if require_side_effect:
                raise JournalError("reconciliation selection has no new side effect")
            raise JournalError("side-effecting reconciliation selections require preparation")


__all__ = [
    "ReconciliationAction",
    "ReconciliationOrchestrator",
    "ReconciliationSelection",
]
