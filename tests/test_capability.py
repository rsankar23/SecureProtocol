"""Focused tests for monotonic capability attenuation and call budgets."""

from __future__ import annotations

import asyncio
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from hypothesis import given, settings, strategies as st

from secureprotocol import (
    ArgumentConstraints,
    CallBudget,
    CapabilityAttenuation,
    CapabilityDeniedError,
    CapabilityGrant,
    CapabilityManager,
    ExactConstraint,
    FiniteSetConstraint,
    OperationKind,
    OperationPermission,
    OperationRequest,
    RangeConstraint,
    RiskAttenuationRule,
)

_NOW = datetime(2030, 1, 1, tzinfo=timezone.utc)
_READ = OperationPermission(OperationKind.CALL_TOOL, "read_note")
_WRITE = OperationPermission(OperationKind.CALL_TOOL, "write_note")


class MutableClock:
    def __init__(self, now: datetime = _NOW) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def _constraints(
    modes: tuple[str, ...] = ("safe", "review"),
    *,
    maximum: int = 10,
) -> ArgumentConstraints:
    return ArgumentConstraints(
        properties={
            "mode": FiniteSetConstraint(modes),
            "count": RangeConstraint(minimum=1, maximum=maximum),
        },
        required=frozenset({"mode", "count"}),
        allow_extra=False,
    )


def _grant(
    *,
    grant_id: str = "root",
    operations: frozenset[OperationPermission] = frozenset({_READ, _WRITE}),
    constraints: ArgumentConstraints | None = None,
    expires_at: datetime = _NOW + timedelta(hours=1),
    budget: int = 3,
) -> CapabilityGrant:
    return CapabilityGrant(
        grant_id=grant_id,
        operations=operations,
        constraints=constraints or _constraints(),
        expires_at=expires_at,
        call_budget=CallBudget(budget),
    )


def _request(
    *,
    operation_id: str = "operation-1",
    name: str = "read_note",
    arguments: dict[str, Any] | None = None,
) -> OperationRequest:
    return OperationRequest(
        operation_id=operation_id,
        session_id="session-1",
        server_id="server-1",
        kind=OperationKind.CALL_TOOL,
        name=name,
        arguments=arguments or {"mode": "safe", "count": 2},
    )


def test_accepted_attenuation_intersects_every_grant_dimension() -> None:
    parent = _grant()
    child_constraints = ArgumentConstraints(
        properties={
            "mode": ExactConstraint("safe"),
            "count": RangeConstraint(minimum=2, maximum=4),
        },
        required=frozenset({"mode", "count"}),
        allow_extra=False,
    )
    child_expiration = _NOW + timedelta(minutes=15)

    child = CapabilityManager(clock=MutableClock()).attenuate(
        parent,
        CapabilityAttenuation(
            grant_id="child",
            operations=frozenset({_READ}),
            constraints=child_constraints,
            expires_at=child_expiration,
            call_budget=CallBudget(1),
        ),
    )

    assert child.parent_grant_id == "root"
    assert child.operations == frozenset({_READ})
    assert child.constraints is child_constraints
    assert child.expires_at == child_expiration
    assert child.call_budget == CallBudget(1)
    assert parent.operations == frozenset({_READ, _WRITE})
    with pytest.raises(FrozenInstanceError):
        child.grant_id = "changed"  # type: ignore[misc]
    with pytest.raises(TypeError):
        child.constraints.properties["mode"] = ExactConstraint("review")  # type: ignore[index]


@pytest.mark.parametrize(
    "attenuation",
    [
        CapabilityAttenuation(
            grant_id="extra-operation",
            operations=frozenset(
                {
                    _READ,
                    OperationPermission(OperationKind.GET_PROMPT, "summarize"),
                }
            ),
        ),
        CapabilityAttenuation(
            grant_id="wider-constraint",
            constraints=ArgumentConstraints(
                properties={
                    "mode": FiniteSetConstraint(("safe", "review", "unsafe")),
                    "count": RangeConstraint(minimum=1, maximum=10),
                },
                required=frozenset({"mode", "count"}),
                allow_extra=False,
            ),
        ),
        CapabilityAttenuation(
            grant_id="later-expiration",
            expires_at=_NOW + timedelta(hours=2),
        ),
        CapabilityAttenuation(grant_id="larger-budget", call_budget=CallBudget(4)),
    ],
    ids=["operation", "constraint", "expiration", "budget"],
)
def test_attenuation_rejects_every_form_of_expansion(
    attenuation: CapabilityAttenuation,
) -> None:
    with pytest.raises(CapabilityDeniedError):
        CapabilityManager(clock=MutableClock()).attenuate(_grant(), attenuation)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_expiration_is_valid_before_and_denied_at_exact_boundary() -> None:
    clock = MutableClock(_NOW + timedelta(seconds=59))
    grant = _grant(expires_at=_NOW + timedelta(minutes=1), budget=2)
    manager = CapabilityManager(clock=clock)

    reservation = await manager.reserve_call(grant, _request(operation_id="before"))
    assert reservation.remaining_calls == 1

    clock.now = grant.expires_at
    with pytest.raises(CapabilityDeniedError, match="expired"):
        await manager.reserve_call(grant, _request(operation_id="boundary"))
    assert await manager.remaining_calls(grant) == 1


@pytest.mark.anyio
async def test_exhausted_call_budget_denies_without_underflow() -> None:
    manager = CapabilityManager(clock=MutableClock())
    grant = _grant(budget=1)

    await manager.reserve_call(grant, _request(operation_id="first"))
    with pytest.raises(CapabilityDeniedError, match="exhausted"):
        await manager.reserve_call(grant, _request(operation_id="second"))

    assert await manager.remaining_calls(grant) == 0


@pytest.mark.anyio
async def test_concurrent_reservations_are_serialized() -> None:
    manager = CapabilityManager(clock=MutableClock())
    grant = _grant(budget=1)

    async def attempt(index: int) -> bool:
        try:
            await manager.reserve_call(
                grant, _request(operation_id=f"concurrent-{index}")
            )
        except CapabilityDeniedError:
            return False
        return True

    results = await asyncio.gather(*(attempt(index) for index in range(25)))

    assert results.count(True) == 1
    assert results.count(False) == 24
    assert await manager.remaining_calls(grant) == 0


@pytest.mark.anyio
async def test_risk_match_automatically_narrows_subsequent_operations() -> None:
    rule = RiskAttenuationRule(
        rule_id="injection-read-only",
        risk_tags=frozenset({"indirect-injection"}),
        attenuation=CapabilityAttenuation(
            grant_id="risk-child",
            operations=frozenset({_READ}),
            constraints=ArgumentConstraints(
                properties={
                    "mode": ExactConstraint("safe"),
                    "count": RangeConstraint(minimum=1, maximum=3),
                },
                required=frozenset({"mode", "count"}),
                allow_extra=False,
            ),
            call_budget=CallBudget(1),
        ),
    )
    manager = CapabilityManager(risk_rules=(rule,), clock=MutableClock())
    narrowed = manager.attenuate_for_risk(_grant(), {"indirect-injection"})

    assert narrowed.parent_grant_id == "root"
    assert narrowed.operations == frozenset({_READ})
    with pytest.raises(CapabilityDeniedError, match="outside"):
        await manager.reserve_call(narrowed, _request(name="write_note"))

    reservation = await manager.reserve_call(narrowed, _request(name="read_note"))
    assert reservation.grant_id == "risk-child"
    assert reservation.remaining_calls == 0
    assert await manager.remaining_calls(_grant()) == 2


@given(
    parent_operation_indexes=st.sets(
        st.integers(min_value=0, max_value=2), min_size=1
    ),
    requested_operation_indexes=st.sets(
        st.integers(min_value=0, max_value=2), min_size=1
    ),
    parent_modes=st.sets(st.integers(min_value=0, max_value=5), min_size=1),
    requested_modes=st.sets(st.integers(min_value=0, max_value=5), min_size=1),
    parent_expiration_minutes=st.integers(min_value=1, max_value=120),
    requested_expiration_minutes=st.integers(min_value=0, max_value=180),
    parent_budget=st.integers(min_value=0, max_value=10),
    requested_budget=st.integers(min_value=0, max_value=15),
)
@settings(max_examples=100, deadline=None)
def test_property_2_capability_attenuation_is_monotonically_restrictive(
    parent_operation_indexes: set[int],
    requested_operation_indexes: set[int],
    parent_modes: set[int],
    requested_modes: set[int],
    parent_expiration_minutes: int,
    requested_expiration_minutes: int,
    parent_budget: int,
    requested_budget: int,
) -> None:
    """Property 2: risk attenuation accepts only provable grant subsets.

    **Validates: Requirements 3.1, 3.2, 3.3, 3.4**
    """
    permission_universe = (
        OperationPermission(OperationKind.CALL_TOOL, "read_note"),
        OperationPermission(OperationKind.CALL_TOOL, "write_note"),
        OperationPermission(OperationKind.CALL_TOOL, "archive_note"),
    )
    parent_operations = frozenset(
        permission_universe[index] for index in parent_operation_indexes
    )
    requested_operations = frozenset(
        permission_universe[index] for index in requested_operation_indexes
    )
    parent_constraints = ArgumentConstraints(
        properties={"mode": FiniteSetConstraint(tuple(sorted(parent_modes)))},
        required=frozenset({"mode"}),
        allow_extra=False,
    )
    requested_constraints = ArgumentConstraints(
        properties={"mode": FiniteSetConstraint(tuple(sorted(requested_modes)))},
        required=frozenset({"mode"}),
        allow_extra=False,
    )
    parent = CapabilityGrant(
        grant_id="property-parent",
        operations=parent_operations,
        constraints=parent_constraints,
        expires_at=_NOW + timedelta(minutes=parent_expiration_minutes),
        call_budget=CallBudget(parent_budget),
    )
    attenuation = CapabilityAttenuation(
        grant_id="property-child",
        operations=requested_operations,
        constraints=requested_constraints,
        expires_at=_NOW + timedelta(minutes=requested_expiration_minutes),
        call_budget=CallBudget(requested_budget),
    )
    manager = CapabilityManager(
        risk_rules=(
            RiskAttenuationRule(
                rule_id="generated-risk-narrowing",
                risk_tags=frozenset({"generated-risk"}),
                attenuation=attenuation,
            ),
        ),
        clock=MutableClock(),
    )
    is_monotonic = (
        requested_operation_indexes.issubset(parent_operation_indexes)
        and requested_modes.issubset(parent_modes)
        and requested_expiration_minutes <= parent_expiration_minutes
        and requested_budget <= parent_budget
    )

    if not is_monotonic:
        with pytest.raises(CapabilityDeniedError):
            manager.attenuate_for_risk(parent, {"generated-risk"})
        return

    child = manager.attenuate_for_risk(parent, {"generated-risk"})
    assert child.parent_grant_id == parent.grant_id
    assert child.operations.issubset(parent.operations)
    assert child.constraints.is_subset_of(parent.constraints)
    assert child.expires_at <= parent.expires_at
    assert child.call_budget.limit <= parent.call_budget.limit

    selected_permission = next(iter(child.operations))
    request = _request(
        name=selected_permission.name or "read_note",
        arguments={"mode": min(requested_modes)},
    )
    if child.expires_at <= _NOW or child.call_budget.limit == 0:
        with pytest.raises(CapabilityDeniedError):
            asyncio.run(manager.reserve_call(child, request))
    else:
        reservation = asyncio.run(manager.reserve_call(child, request))
        assert reservation.remaining_calls < child.call_budget.limit
