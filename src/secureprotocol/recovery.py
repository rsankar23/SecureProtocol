"""Dependency-aware compensation planning for completed external effects.

Compensation deliberately describes a new, policy-controlled external operation.
It is not represented as a rollback: a successful configured action is reported as
``compensated`` and never as a guarantee that the original remote state returned.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from .audit import AuditRecorder
from .errors import RecoveryRequiredError
from .models import AuditEventType, EffectContract, JsonValue, OperationClass, OperationKind, OperationRequest
from .payload import canonical_serialize
from .policy import DecisionOutcome, PolicyEngine
from .providers import ProtectedDataKind, ProtectedDataReference, SecurityProviderAccess


class CompensationExecution(StrEnum):
    """Certainty reported by the application-owned compensation dispatcher."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    AMBIGUOUS = "ambiguous"


class CompensationOutcome(StrEnum):
    """Exact per-action outcomes; only ``compensated`` asserts completion."""

    COMPENSATED = "compensated"
    FAILED = "failed"
    AMBIGUOUS = "ambiguous"
    DENIED = "denied"
    MISSING_DATA = "missing_data"
    PROTECTED_STORAGE_FAILURE = "protected_storage_failure"
    AUDIT_FAILURE = "audit_failure"
    BLOCKED = "blocked"


class RecoveryOutcome(StrEnum):
    """Exact transaction-level recovery labels."""

    COMPENSATED = "compensated"
    ROLLED_BACK = "rolled_back"
    RECONCILIATION_REQUIRED = "reconciliation_required"


@dataclass(frozen=True, slots=True)
class Compensation:
    """One completed operation and its declared compensation inputs.

    ``compensation_data`` is transient and is removed by
    :meth:`RecoveryPlanner.persist_compensation_data` after it has been placed
    in application-provided protected storage.  The opaque reference is the
    only recovery input retained in a plan or suitable for journal metadata.
    """

    source_operation_id: str
    transaction_id: str
    session_id: str
    server_id: str
    contract: EffectContract
    completion_index: int
    compensation_data: Mapping[str, JsonValue] = field(default_factory=dict)
    protected_data: ProtectedDataReference | None = None

    def __post_init__(self) -> None:
        for name in ("source_operation_id", "transaction_id", "session_id", "server_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or "\x00" in value:
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.contract, EffectContract):
            raise TypeError("contract must be an EffectContract")
        if isinstance(self.completion_index, bool) or not isinstance(self.completion_index, int):
            raise ValueError("completion_index must be an integer")
        if self.completion_index < 0:
            raise ValueError("completion_index must be non-negative")
        if not isinstance(self.compensation_data, Mapping):
            raise TypeError("compensation_data must be a mapping")
        # canonical serialization validates JSON compatibility without retaining
        # a mutable caller-owned mapping.
        canonical_serialize(dict(self.compensation_data))
        object.__setattr__(self, "compensation_data", MappingProxyType(dict(self.compensation_data)))
        if self.protected_data is not None:
            if not isinstance(self.protected_data, ProtectedDataReference):
                raise TypeError("protected_data must be a ProtectedDataReference or None")
            if self.protected_data.kind is not ProtectedDataKind.COMPENSATION:
                raise ValueError("protected_data must reference compensation storage")

    @property
    def compensation_operation(self) -> str | None:
        return self.contract.compensation_operation

    @property
    def action_id(self) -> str:
        return f"compensation:{self.source_operation_id}"


@dataclass(frozen=True, slots=True)
class LocalCleanup:
    """Local cleanup eligible to run only when graph dependencies prove safety."""

    cleanup_id: str
    dependencies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.cleanup_id, str) or not self.cleanup_id.strip() or "\x00" in self.cleanup_id:
            raise ValueError("cleanup_id must be a non-empty string")
        if isinstance(self.dependencies, str):
            raise TypeError("dependencies must be a sequence of action identifiers")
        dependencies = tuple(self.dependencies)
        if any(not isinstance(item, str) or not item.strip() for item in dependencies):
            raise ValueError("dependencies must contain non-empty action identifiers")
        if len(set(dependencies)) != len(dependencies):
            raise ValueError("dependencies must not contain duplicates")
        object.__setattr__(self, "dependencies", dependencies)

    @property
    def action_id(self) -> str:
        return f"cleanup:{self.cleanup_id}"


@dataclass(frozen=True, slots=True)
class RecoveryPlan:
    """A validated recovery graph ordered from dependencies to dependents."""

    compensations: tuple[Compensation, ...]
    cleanup: tuple[LocalCleanup, ...]
    ordered_action_ids: tuple[str, ...]
    dependencies: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class CompensationResult:
    """One compensation outcome without exposing protected input data."""

    source_operation_id: str
    outcome: CompensationOutcome
    reason_code: str
    protected_data: ProtectedDataReference | None


@dataclass(frozen=True, slots=True)
class RecoveryResult:
    """The recovery result with exact external-versus-local outcome labels."""

    outcome: RecoveryOutcome
    compensations: tuple[CompensationResult, ...]
    completed_cleanup_ids: tuple[str, ...]
    reconciliation_required: bool


CompensationDispatcher = Callable[[Compensation, bytes], Awaitable[CompensationExecution | str]]
CleanupRunner = Callable[[LocalCleanup], Awaitable[None]]
ReconciliationReporter = Callable[[CompensationResult], Awaitable[None]]


class RecoveryPlanner:
    """Plan and execute safe Compensation with dependency-aware stopping rules."""

    def __init__(
        self,
        *,
        security_providers: SecurityProviderAccess,
        policy: PolicyEngine,
        audit: AuditRecorder,
        dispatcher: CompensationDispatcher,
        reconciliation_reporter: ReconciliationReporter | None = None,
    ) -> None:
        if not isinstance(security_providers, SecurityProviderAccess):
            raise TypeError("security_providers must be a SecurityProviderAccess")
        if not isinstance(policy, PolicyEngine):
            raise TypeError("policy must be a PolicyEngine")
        if not isinstance(audit, AuditRecorder):
            raise TypeError("audit must be an AuditRecorder")
        if not callable(dispatcher):
            raise TypeError("dispatcher must be callable")
        if reconciliation_reporter is not None and not callable(reconciliation_reporter):
            raise TypeError("reconciliation_reporter must be callable or None")
        self._providers = security_providers
        self._policy = policy
        self._audit = audit
        self._dispatcher = dispatcher
        self._reconciliation_reporter = reconciliation_reporter

    async def persist_compensation_data(self, compensation: Compensation) -> Compensation:
        """Persist all required inputs before callers discard their local state."""

        if not isinstance(compensation, Compensation):
            raise TypeError("compensation must be a Compensation")
        required = compensation.contract.protected_compensation_fields
        if compensation.protected_data is not None:
            return compensation
        missing = [field for field in required if field not in compensation.compensation_data]
        if missing:
            raise RecoveryRequiredError("required compensation data is missing")
        if compensation.contract.compensation_operation is None:
            raise RecoveryRequiredError("completed operation has no configured compensation")
        try:
            reference = await self._providers.store_protected(
                canonical_serialize(dict(compensation.compensation_data)),
                kind=ProtectedDataKind.COMPENSATION,
            )
        except RecoveryRequiredError:
            raise
        return replace(
            compensation,
            compensation_data={},
            protected_data=reference,
        )

    def build_plan(
        self,
        compensations: Iterable[Compensation],
        *,
        cleanup: Iterable[LocalCleanup] = (),
    ) -> RecoveryPlan:
        """Build an acyclic graph with reverse-completion order as its default.

        Explicit recovery dependencies always win over the default ordering.
        A dependency named by an effect contract applies to every completed
        matching source operation in this plan.
        """

        items = tuple(compensations)
        local_cleanup = tuple(cleanup)
        if isinstance(compensations, (str, bytes)) or isinstance(cleanup, (str, bytes)):
            raise TypeError("recovery actions must be iterable action values")
        if any(not isinstance(item, Compensation) for item in items):
            raise TypeError("compensations must contain Compensation values")
        if any(not isinstance(item, LocalCleanup) for item in local_cleanup):
            raise TypeError("cleanup must contain LocalCleanup values")
        action_ids = [item.action_id for item in items] + [item.action_id for item in local_cleanup]
        if len(set(action_ids)) != len(action_ids):
            raise ValueError("recovery action identifiers must be unique")

        by_operation: dict[str, list[str]] = {}
        for item in items:
            by_operation.setdefault(item.contract.operation, []).append(item.action_id)
        dependencies: dict[str, set[str]] = {item.action_id: set() for item in items}
        for item in items:
            for operation in item.contract.recovery_dependencies:
                dependencies[item.action_id].update(by_operation.get(operation, ()))
            dependencies[item.action_id].discard(item.action_id)
        for item in local_cleanup:
            dependencies[item.action_id] = set(item.dependencies)
            unknown = dependencies[item.action_id].difference(action_ids)
            if unknown:
                raise ValueError("cleanup dependency is not part of this recovery plan")

        ordered = self._topological_order(items, local_cleanup, dependencies)
        frozen = MappingProxyType({key: tuple(sorted(value)) for key, value in dependencies.items()})
        return RecoveryPlan(items, local_cleanup, ordered, frozen)

    async def execute(
        self,
        plan: RecoveryPlan,
        *,
        cleanup_runner: CleanupRunner | None = None,
    ) -> RecoveryResult:
        """Run Compensation until an unsafe result, then only safe local cleanup.

        A denied, failed, ambiguous, missing-data, or protected-storage failure
        creates a reconciliation report and prevents every dependent action.
        Independent local cleanup may still proceed; no further external
        Compensation is automatically dispatched after the first blocked result.
        """

        if not isinstance(plan, RecoveryPlan):
            raise TypeError("plan must be a RecoveryPlan")
        if cleanup_runner is not None and not callable(cleanup_runner):
            raise TypeError("cleanup_runner must be callable or None")

        by_id = {item.action_id: item for item in plan.compensations}
        cleanup_by_id = {item.action_id: item for item in plan.cleanup}
        persisted: dict[str, Compensation] = {}
        results: list[CompensationResult] = []
        blocked: set[str] = set()

        # Protection happens before any local recovery work can discard data.
        for item in plan.compensations:
            try:
                persisted[item.action_id] = await self.persist_compensation_data(item)
            except RecoveryRequiredError as exc:
                outcome = (
                    CompensationOutcome.MISSING_DATA
                    if "missing" in str(exc).lower() or "configured compensation" in str(exc).lower()
                    else CompensationOutcome.PROTECTED_STORAGE_FAILURE
                )
                result = CompensationResult(item.source_operation_id, outcome, outcome.value, None)
                results.append(result)
                blocked.add(item.action_id)
                await self._report_reconciliation(result)

        completed: set[str] = set()
        cleanup_completed: list[str] = []
        external_stopped = bool(blocked)
        for action_id in plan.ordered_action_ids:
            dependencies = set(plan.dependencies[action_id])
            if dependencies & blocked:
                blocked.add(action_id)
                continue
            if action_id in by_id:
                if external_stopped:
                    blocked.add(action_id)
                    continue
                item = persisted.get(action_id)
                if item is None:
                    blocked.add(action_id)
                    continue
                result = await self._execute_compensation(item)
                results.append(result)
                if result.outcome is CompensationOutcome.COMPENSATED:
                    completed.add(action_id)
                    continue
                blocked.add(action_id)
                external_stopped = True
                await self._report_reconciliation(result)
                continue

            # Once a Compensation has stopped, only local actions proven not to
            # depend on its failed node are eligible. Topological ordering and
            # the blocked intersection check establish that proof.
            if action_id in cleanup_by_id and cleanup_runner is not None:
                await cleanup_runner(cleanup_by_id[action_id])
                cleanup_completed.append(cleanup_by_id[action_id].cleanup_id)
                completed.add(action_id)

        reconciliation_required = bool(blocked)
        if reconciliation_required:
            outcome = RecoveryOutcome.RECONCILIATION_REQUIRED
        elif plan.compensations:
            outcome = RecoveryOutcome.COMPENSATED
        else:
            outcome = RecoveryOutcome.ROLLED_BACK
        return RecoveryResult(outcome, tuple(results), tuple(cleanup_completed), reconciliation_required)

    async def _execute_compensation(self, item: Compensation) -> CompensationResult:
        assert item.protected_data is not None
        operation = item.compensation_operation
        assert operation is not None
        request = OperationRequest(
            operation_id=item.action_id,
            session_id=item.session_id,
            server_id=item.server_id,
            kind=OperationKind.CALL_TOOL,
            name=operation,
            arguments={"source_operation_id": item.source_operation_id},
            transaction_id=item.transaction_id,
        )
        decision = self._policy.evaluate(request)
        if not await self._audit_event(item, "compensation_policy_evaluated", decision.outcome.value):
            return CompensationResult(item.source_operation_id, CompensationOutcome.AUDIT_FAILURE, "compensation_audit_failed", item.protected_data)
        if decision.outcome is not DecisionOutcome.ALLOW:
            await self._audit_event(item, "compensation_policy_denied", decision.reason_code.value)
            return CompensationResult(item.source_operation_id, CompensationOutcome.DENIED, "compensation_policy_denied", item.protected_data)
        try:
            data = await self._providers.retrieve_protected(item.protected_data)
        except RecoveryRequiredError:
            return CompensationResult(item.source_operation_id, CompensationOutcome.PROTECTED_STORAGE_FAILURE, "compensation_data_unavailable", item.protected_data)
        try:
            execution = CompensationExecution(await self._dispatcher(item, data))
        except ValueError:
            execution = CompensationExecution.AMBIGUOUS
        except Exception:
            execution = CompensationExecution.FAILED
        outcome = {
            CompensationExecution.SUCCEEDED: CompensationOutcome.COMPENSATED,
            CompensationExecution.FAILED: CompensationOutcome.FAILED,
            CompensationExecution.AMBIGUOUS: CompensationOutcome.AMBIGUOUS,
        }[execution]
        await self._audit_event(item, f"compensation_{outcome.value}", outcome.value)
        return CompensationResult(item.source_operation_id, outcome, f"compensation_{outcome.value}", item.protected_data)

    async def _audit_event(self, item: Compensation, reason_code: str, outcome: str) -> bool:
        emission = await self._audit.record(
            session_id=item.session_id,
            transaction_id=item.transaction_id,
            operation_id=item.action_id,
            event_type=AuditEventType.RECOVERY,
            reason_code=reason_code,
            metadata={
                "source_operation_id": item.source_operation_id,
                "compensation_operation": item.compensation_operation or "",
                "outcome": outcome,
            },
        )
        return emission.required_sinks_succeeded

    async def _report_reconciliation(self, result: CompensationResult) -> None:
        if self._reconciliation_reporter is not None:
            await self._reconciliation_reporter(result)

    @staticmethod
    def _topological_order(
        compensations: Sequence[Compensation],
        cleanup: Sequence[LocalCleanup],
        dependencies: Mapping[str, set[str]],
    ) -> tuple[str, ...]:
        dependents: dict[str, set[str]] = {action_id: set() for action_id in dependencies}
        remaining = {action_id: set(values) for action_id, values in dependencies.items()}
        for action_id, values in remaining.items():
            for dependency in values:
                dependents[dependency].add(action_id)
        completion_index = {item.action_id: item.completion_index for item in compensations}
        # Explicit dependencies define safety. Among ready nodes, highest
        # completion index implements reverse external completion by default.
        ready = [action_id for action_id, values in remaining.items() if not values]
        ordered: list[str] = []
        while ready:
            ready.sort(key=lambda action_id: (completion_index.get(action_id, -1), action_id), reverse=True)
            current = ready.pop(0)
            ordered.append(current)
            for dependent in sorted(dependents[current]):
                remaining[dependent].remove(current)
                if not remaining[dependent]:
                    ready.append(dependent)
        if len(ordered) != len(dependencies):
            raise ValueError("recovery dependencies contain a cycle")
        return tuple(ordered)


__all__ = [
    "Compensation",
    "CompensationDispatcher",
    "CompensationExecution",
    "CompensationOutcome",
    "CompensationResult",
    "LocalCleanup",
    "RecoveryOutcome",
    "RecoveryPlan",
    "RecoveryPlanner",
    "RecoveryResult",
]
