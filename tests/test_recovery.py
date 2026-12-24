"""Unit coverage for dependency-aware external compensation recovery."""

from __future__ import annotations

from datetime import datetime

import pytest

from secureprotocol import (
    AuditRecorder,
    Compensation,
    CompensationExecution,
    CompensationOutcome,
    EffectContract,
    InMemoryAuditSink,
    LocalCleanup,
    OperationClass,
    PolicyEngine,
    ProtectedDataKind,
    ProtectedDataReference,
    RecoveryOutcome,
    RecoveryPlanner,
    SecurityProviderAccess,
)


class MemoryProtectedStorage:
    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}
        self.store_calls = 0

    async def store(
        self, data: bytes, *, kind: ProtectedDataKind, retention_until: datetime | None = None
    ) -> ProtectedDataReference:
        self.store_calls += 1
        reference = ProtectedDataReference(f"compensation-{self.store_calls}", kind, retention_until)
        self.values[reference.reference_id] = bytes(data)
        return reference

    async def retrieve(self, reference: ProtectedDataReference) -> bytes:
        return self.values[reference.reference_id]

    async def delete(self, reference: ProtectedDataReference) -> None:
        del self.values[reference.reference_id]


class FailingProtectedStorage(MemoryProtectedStorage):
    async def store(
        self, data: bytes, *, kind: ProtectedDataKind, retention_until: datetime | None = None
    ) -> ProtectedDataReference:
        raise RuntimeError("protected storage unavailable")


def _contract(operation: str, *, dependencies: tuple[str, ...] = (), fields: tuple[str, ...] = ("remote_id",)) -> EffectContract:
    return EffectContract(
        operation=operation,
        version="effects-v1",
        operation_class=OperationClass.COMPENSATABLE_EXTERNAL,
        compensation_operation="undo",
        protected_compensation_fields=fields,
        recovery_dependencies=dependencies,
    )


def _compensation(
    operation: str,
    index: int,
    *,
    dependencies: tuple[str, ...] = (),
    data: dict[str, object] | None = None,
) -> Compensation:
    return Compensation(
        source_operation_id=f"{operation}-{index}",
        transaction_id="transaction-1",
        session_id="session-1",
        server_id="server-1",
        contract=_contract(operation, dependencies=dependencies),
        completion_index=index,
        compensation_data={"remote_id": operation} if data is None else data,
    )


def _policy(*, allow: bool = True) -> PolicyEngine:
    rules: list[dict[str, object]] = []
    if allow:
        rules.append({"rule_id": "allow-undo", "decision": "allow", "names": ["undo"]})
    return PolicyEngine({"version": "policy-v1", "rules": rules})


def _planner(
    *,
    storage: MemoryProtectedStorage | None = None,
    allow: bool = True,
    execution: CompensationExecution = CompensationExecution.SUCCEEDED,
    calls: list[str] | None = None,
    reports: list[CompensationOutcome] | None = None,
    audit_sink: InMemoryAuditSink | None = None,
) -> tuple[RecoveryPlanner, MemoryProtectedStorage, InMemoryAuditSink]:
    resolved_storage = storage or MemoryProtectedStorage()
    sink = audit_sink or InMemoryAuditSink()

    async def dispatch(compensation: Compensation, protected_data: bytes) -> CompensationExecution:
        assert protected_data
        if calls is not None:
            calls.append(compensation.source_operation_id)
        return execution

    async def report(result: object) -> None:
        if reports is not None:
            reports.append(result.outcome)  # type: ignore[attr-defined]

    return (
        RecoveryPlanner(
            security_providers=SecurityProviderAccess(protected_storage=resolved_storage),
            policy=_policy(allow=allow),
            audit=AuditRecorder(sinks=(sink,)),
            dispatcher=dispatch,
            reconciliation_reporter=report,
        ),
        resolved_storage,
        sink,
    )


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_default_plan_compensates_in_reverse_completion_order_and_uses_exact_label() -> None:
    """Default recovery is reverse completion and reports compensation, not rollback.

    **Validates: Requirements 13.4, 13.7, 13.10, 13.12**
    """
    calls: list[str] = []
    planner, storage, audit = _planner(calls=calls)
    plan = planner.build_plan((_compensation("first", 0), _compensation("second", 1)))

    assert plan.ordered_action_ids == ("compensation:second-1", "compensation:first-0")
    result = await planner.execute(plan)

    assert calls == ["second-1", "first-0"]
    assert result.outcome is RecoveryOutcome.COMPENSATED
    assert [item.outcome for item in result.compensations] == [
        CompensationOutcome.COMPENSATED,
        CompensationOutcome.COMPENSATED,
    ]
    assert storage.store_calls == 2
    assert {event.event_type.value for event in audit.events} == {"recovery"}
    assert all("remote_id" not in event.metadata for event in audit.events)


@pytest.mark.anyio
async def test_explicit_dependencies_override_default_reverse_order() -> None:
    """An explicit prerequisite runs before a later completed dependent effect.

    **Validates: Requirements 13.4**
    """
    calls: list[str] = []
    planner, _, _ = _planner(calls=calls)
    first = _compensation("first", 0)
    second = _compensation("second", 1, dependencies=("first",))

    plan = planner.build_plan((first, second))
    await planner.execute(plan)

    assert plan.ordered_action_ids == ("compensation:first-0", "compensation:second-1")
    assert calls == ["first-0", "second-1"]


def test_recovery_graph_cycles_are_rejected_before_recovery_starts() -> None:
    """Cycles cannot produce a guessed compensation order.

    **Validates: Requirements 13.4**
    """
    planner, _, _ = _planner()
    first = _compensation("first", 0, dependencies=("second",))
    second = _compensation("second", 1, dependencies=("first",))

    with pytest.raises(ValueError, match="cycle"):
        planner.build_plan((first, second))


@pytest.mark.anyio
async def test_missing_compensation_data_stops_external_recovery_and_reports_reconciliation() -> None:
    """Required data missing before local discard blocks compensation without dispatch.

    **Validates: Requirements 13.5, 13.12, 13.13**
    """
    calls: list[str] = []
    reports: list[CompensationOutcome] = []
    planner, storage, _ = _planner(calls=calls, reports=reports)
    missing = _compensation("transfer", 0, data={})

    result = await planner.execute(planner.build_plan((missing,)))

    assert calls == []
    assert storage.store_calls == 0
    assert result.outcome is RecoveryOutcome.RECONCILIATION_REQUIRED
    assert len(result.compensations) == 1
    assert result.compensations[0].outcome is CompensationOutcome.MISSING_DATA
    assert reports == [CompensationOutcome.MISSING_DATA]


@pytest.mark.anyio
async def test_protected_storage_failure_stops_progress_and_reports_reconciliation() -> None:
    """Required protected-data persistence fails closed before any compensation dispatch.

    **Validates: Requirements 13.13, 18.4, 18.5**
    """
    calls: list[str] = []
    reports: list[CompensationOutcome] = []
    planner, _, _ = _planner(storage=FailingProtectedStorage(), calls=calls, reports=reports)

    result = await planner.execute(planner.build_plan((_compensation("transfer", 0),)))

    assert calls == []
    assert result.outcome is RecoveryOutcome.RECONCILIATION_REQUIRED
    assert result.compensations[0].outcome is CompensationOutcome.PROTECTED_STORAGE_FAILURE
    assert reports == [CompensationOutcome.PROTECTED_STORAGE_FAILURE]


@pytest.mark.anyio
async def test_policy_denial_is_audited_and_stops_compensation() -> None:
    """Compensation remains a policy-controlled, audited external operation.

    **Validates: Requirements 13.6, 13.11**
    """
    calls: list[str] = []
    reports: list[CompensationOutcome] = []
    planner, _, audit = _planner(allow=False, calls=calls, reports=reports)

    result = await planner.execute(planner.build_plan((_compensation("transfer", 0),)))

    assert calls == []
    assert result.compensations[0].outcome is CompensationOutcome.DENIED
    assert result.compensations[0].reason_code == "compensation_policy_denied"
    assert reports == [CompensationOutcome.DENIED]
    assert [event.reason_code for event in audit.events] == [
        "compensation_policy_evaluated",
        "compensation_policy_denied",
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("execution", "expected"),
    [
        (CompensationExecution.FAILED, CompensationOutcome.FAILED),
        (CompensationExecution.AMBIGUOUS, CompensationOutcome.AMBIGUOUS),
    ],
)
async def test_failed_or_ambiguous_compensation_stops_and_requires_reconciliation(
    execution: CompensationExecution, expected: CompensationOutcome
) -> None:
    """A failed or uncertain compensation cannot permit further automatic effects.

    **Validates: Requirements 13.6, 13.7**
    """
    calls: list[str] = []
    reports: list[CompensationOutcome] = []
    planner, _, _ = _planner(execution=execution, calls=calls, reports=reports)
    plan = planner.build_plan((_compensation("first", 0), _compensation("second", 1)))

    result = await planner.execute(plan)

    assert calls == ["second-1"]
    assert result.outcome is RecoveryOutcome.RECONCILIATION_REQUIRED
    assert result.compensations[0].outcome is expected
    assert reports == [expected]


@pytest.mark.anyio
async def test_independent_local_cleanup_can_continue_after_blocked_compensation() -> None:
    """Only cleanup independent of the blocked external effect can continue.

    **Validates: Requirements 13.4, 13.6**
    """
    completed_cleanup: list[str] = []
    planner, _, _ = _planner(execution=CompensationExecution.FAILED)
    plan = planner.build_plan(
        (_compensation("transfer", 0),),
        cleanup=(LocalCleanup("discard-staged-files"),),
    )

    async def cleanup_runner(cleanup: LocalCleanup) -> None:
        completed_cleanup.append(cleanup.cleanup_id)

    result = await planner.execute(plan, cleanup_runner=cleanup_runner)

    assert result.outcome is RecoveryOutcome.RECONCILIATION_REQUIRED
    assert result.completed_cleanup_ids == ("discard-staged-files",)
    assert completed_cleanup == ["discard-staged-files"]


@pytest.mark.anyio
async def test_local_only_recovery_uses_exact_rolled_back_label() -> None:
    """No external Compensation is never mislabeled as compensated.

    **Validates: Requirements 13.10**
    """
    planner, _, _ = _planner()
    plan = planner.build_plan((), cleanup=(LocalCleanup("discard-workspace"),))
    completed: list[str] = []

    async def cleanup_runner(cleanup: LocalCleanup) -> None:
        completed.append(cleanup.cleanup_id)

    result = await planner.execute(plan, cleanup_runner=cleanup_runner)

    assert result.outcome is RecoveryOutcome.ROLLED_BACK
    assert result.completed_cleanup_ids == ("discard-workspace",)
    assert completed == ["discard-workspace"]
