"""Hypothesis properties for fail-safe external-effect recovery controls."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import string

import anyio
import pytest
from hypothesis import given, settings, strategies as st

from secureprotocol import (
    ApprovalRequiredError,
    AuditRecorder,
    Compensation,
    CompensationExecution,
    CompensationOutcome,
    EffectContract,
    EffectContractRegistry,
    InMemoryAuditSink,
    OperationClass,
    OperationKind,
    OperationRequest,
    OutcomeStatus,
    PolicyEngine,
    ProtectedDataKind,
    ProtectedDataReference,
    RecoveryOutcome,
    RecoveryPlanner,
    SecurityProviderAccess,
    can_automatically_retry,
    canonical_serialize,
    stable_idempotency_key,
    validate_fresh_approval_binding,
)

_OPERATION_NAMES = st.text(
    alphabet=string.ascii_lowercase + string.digits + "_-",
    min_size=1,
    max_size=32,
)
_ARGUMENTS = st.dictionaries(
    keys=st.text(alphabet=string.ascii_lowercase, min_size=1, max_size=12),
    values=st.one_of(
        st.none(),
        st.booleans(),
        st.integers(min_value=-10_000, max_value=10_000),
        st.text(alphabet=string.ascii_letters + string.digits + " _-", max_size=32),
    ),
    max_size=4,
)


class _RecordingProtectedStorage:
    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}
        self.store_calls = 0

    async def store(
        self, data: bytes, *, kind: ProtectedDataKind, retention_until: datetime | None = None
    ) -> ProtectedDataReference:
        assert kind is ProtectedDataKind.COMPENSATION
        self.store_calls += 1
        reference = ProtectedDataReference(
            reference_id=f"compensation-{self.store_calls}",
            kind=kind,
            retention_until=retention_until,
        )
        self.values[reference.reference_id] = bytes(data)
        return reference

    async def retrieve(self, reference: ProtectedDataReference) -> bytes:
        return self.values[reference.reference_id]

    async def delete(self, reference: ProtectedDataReference) -> None:
        del self.values[reference.reference_id]


@st.composite
def _acyclic_recovery_graph(
    draw: st.DrawFn,
) -> tuple[tuple[int, ...], tuple[tuple[str, ...], ...]]:
    """Generate unique completion indexes and dependencies only on earlier nodes."""

    count = draw(st.integers(min_value=1, max_value=6))
    completion_indexes = draw(st.permutations(range(count)))
    dependencies: list[tuple[str, ...]] = []
    for index in range(count):
        included = draw(st.lists(st.booleans(), min_size=index, max_size=index))
        dependencies.append(
            tuple(f"operation-{previous}" for previous, enabled in enumerate(included) if enabled)
        )
    return completion_indexes, tuple(dependencies)


@given(operation=_OPERATION_NAMES)
@settings(max_examples=100, deadline=None)
def test_property_19_unclassified_external_operations_fail_safe(operation: str) -> None:
    """**Validates: Requirements 13.2, 13.3**"""

    registry = EffectContractRegistry((), version="effects-v1")
    contract = registry.resolve(operation)
    request = OperationRequest(
        operation_id="unclassified-operation",
        session_id="property-session",
        server_id="property-server",
        kind=OperationKind.CALL_TOOL,
        name=operation,
        arguments={},
        transaction_id="property-transaction",
    )
    dispatches: list[str] = []

    assert contract.operation_class is OperationClass.IRREVERSIBLE_EXTERNAL
    assert contract.requires_approval is True
    def dispatch_after_approval_validation() -> None:
        validate_fresh_approval_binding(None, request, contract)
        dispatches.append(request.operation_id)

    with pytest.raises(ApprovalRequiredError):
        dispatch_after_approval_validation()
    assert dispatches == []


@given(graph=_acyclic_recovery_graph())
@settings(max_examples=100, deadline=None)
def test_property_20_recovery_obeys_dependencies_and_preserves_compensation_data(
    graph: tuple[tuple[int, ...], tuple[tuple[str, ...], ...]],
) -> None:
    """**Validates: Requirements 13.4, 13.12**"""

    completion_indexes, dependencies = graph

    async def scenario() -> None:
        storage = _RecordingProtectedStorage()
        dispatched: list[str] = []
        expected_data: dict[str, bytes] = {}

        async def dispatch(compensation: Compensation, protected_data: bytes) -> CompensationExecution:
            assert compensation.protected_data is not None
            assert compensation.compensation_data == {}
            assert storage.store_calls == len(completion_indexes)
            assert protected_data == storage.values[compensation.protected_data.reference_id]
            dispatched.append(compensation.action_id)
            return CompensationExecution.SUCCEEDED

        planner = RecoveryPlanner(
            security_providers=SecurityProviderAccess(protected_storage=storage),
            policy=PolicyEngine(
                {
                    "version": "policy-v1",
                    "rules": [
                        {
                            "rule_id": "allow-compensation",
                            "decision": "allow",
                            "names": ["undo"],
                        }
                    ],
                }
            ),
            audit=AuditRecorder(sinks=(InMemoryAuditSink(),)),
            dispatcher=dispatch,
        )
        compensations = tuple(
            Compensation(
                source_operation_id=f"source-{index}",
                transaction_id="property-transaction",
                session_id="property-session",
                server_id="property-server",
                contract=EffectContract(
                    operation=f"operation-{index}",
                    version="effects-v1",
                    operation_class=OperationClass.COMPENSATABLE_EXTERNAL,
                    compensation_operation="undo",
                    protected_compensation_fields=("remote_id",),
                    recovery_dependencies=dependencies[index],
                ),
                completion_index=completion_indexes[index],
                compensation_data={"remote_id": f"remote-{index}"},
            )
            for index in range(len(completion_indexes))
        )
        expected_data = {
            item.source_operation_id: canonical_serialize(dict(item.compensation_data))
            for item in compensations
        }

        plan = planner.build_plan(compensations)
        positions = {action_id: position for position, action_id in enumerate(plan.ordered_action_ids)}
        for action_id, prerequisites in plan.dependencies.items():
            assert all(positions[prerequisite] < positions[action_id] for prerequisite in prerequisites)

        independent_plan = planner.build_plan(
            tuple(
                replace(
                    item,
                    contract=replace(item.contract, recovery_dependencies=()),
                )
                for item in compensations
            )
        )
        assert independent_plan.ordered_action_ids == tuple(
            item.action_id
            for item in sorted(compensations, key=lambda item: item.completion_index, reverse=True)
        )

        result = await planner.execute(plan)

        assert dispatched == list(plan.ordered_action_ids)
        assert result.outcome is RecoveryOutcome.COMPENSATED
        assert all(item.outcome is CompensationOutcome.COMPENSATED for item in result.compensations)
        assert storage.store_calls == len(compensations)
        assert set(storage.values.values()) == set(expected_data.values())

    anyio.run(scenario)


@given(
    idempotent=st.booleans(),
    arguments=_ARGUMENTS,
    outcomes=st.lists(
        st.sampled_from((OutcomeStatus.FAILED, OutcomeStatus.UNKNOWN)), min_size=1, max_size=6
    ),
)
@settings(max_examples=100, deadline=None)
def test_property_21_permitted_retries_reuse_one_idempotency_key(
    idempotent: bool,
    arguments: dict[str, object],
    outcomes: list[OutcomeStatus],
) -> None:
    """**Validates: Requirements 13.8, 13.9**"""

    contract = EffectContract(
        operation="retry-operation",
        version="effects-v1",
        operation_class=OperationClass.COMPENSATABLE_EXTERNAL,
        idempotent=idempotent,
    )
    requests = [
        OperationRequest(
            operation_id=f"attempt-{attempt}",
            session_id="property-session",
            server_id="property-server",
            kind=OperationKind.CALL_TOOL,
            name="retry-operation",
            arguments=arguments,
            transaction_id="property-transaction",
        )
        for attempt in range(len(outcomes) + 1)
    ]
    initial_key = stable_idempotency_key(requests[0], contract)
    automatic_retry_keys: list[str | None] = []

    for attempt, outcome in enumerate(outcomes):
        if not can_automatically_retry(contract, outcome):
            break
        automatic_retry_keys.append(stable_idempotency_key(requests[attempt + 1], contract))

    if idempotent:
        assert initial_key is not None
        assert all(key == initial_key for key in automatic_retry_keys)
        assert all(key is not None for key in automatic_retry_keys)
    else:
        assert initial_key is None
        assert automatic_retry_keys == []
        assert all(not can_automatically_retry(contract, outcome) for outcome in outcomes)
