"""Immutable capability grants with monotonic, in-memory attenuation.

Budget reservations are serialized in this module, but they are intentionally
not durable. The transaction journal adds durable pre-dispatch consumption in a
later integration task.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from types import MappingProxyType
from typing import Any, Protocol

from .errors import CapabilityDeniedError, ModelValidationError
from .models import JsonValue, OperationKind, OperationRequest

_NAMED_KINDS = {
    OperationKind.CALL_TOOL,
    OperationKind.READ_RESOURCE,
    OperationKind.GET_PROMPT,
}


def _non_empty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ModelValidationError(f"{name} must be a non-empty string")
    return value


def _aware_utc(value: Any, name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ModelValidationError(f"{name} must be a timezone-aware datetime")
    return value.astimezone(timezone.utc)


def _freeze_json(value: Any, name: str) -> JsonValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ModelValidationError(f"{name} must not contain non-finite numbers")
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, name) for item in value)
    if isinstance(value, Mapping):
        frozen: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ModelValidationError(f"{name} object keys must be strings")
            frozen[key] = _freeze_json(item, name)
        return MappingProxyType(frozen)
    raise ModelValidationError(f"{name} must contain only JSON-compatible values")


def _plain_json(value: JsonValue) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain_json(item) for item in value]
    return value


def _canonical(value: JsonValue) -> str:
    return json.dumps(
        _plain_json(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


class ValueConstraint(Protocol):
    """A declarative value set whose subset relation can be proven."""

    def matches(self, value: JsonValue) -> bool: ...

    def is_subset_of(self, other: ValueConstraint) -> bool: ...


@dataclass(frozen=True, slots=True)
class AnyConstraint:
    """Allow every JSON-compatible value."""

    def matches(self, value: JsonValue) -> bool:
        del value
        return True

    def is_subset_of(self, other: ValueConstraint) -> bool:
        return isinstance(other, AnyConstraint)


@dataclass(frozen=True, slots=True)
class ExactConstraint:
    """Allow exactly one JSON-compatible value."""

    value: JsonValue
    _key: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        value = _freeze_json(self.value, "exact constraint")
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "_key", _canonical(value))

    def matches(self, value: JsonValue) -> bool:
        try:
            return self._key == _canonical(_freeze_json(value, "value"))
        except ModelValidationError:
            return False

    def is_subset_of(self, other: ValueConstraint) -> bool:
        return other.matches(self.value)


@dataclass(frozen=True, slots=True)
class FiniteSetConstraint:
    """Allow a finite, non-empty set of JSON-compatible values."""

    values: tuple[JsonValue, ...]
    _keys: frozenset[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.values, (str, bytes)) or not isinstance(
            self.values, (list, tuple, frozenset, set)
        ):
            raise ModelValidationError("finite-set values must be a collection")
        values = tuple(_freeze_json(value, "finite-set constraint") for value in self.values)
        keys = frozenset(_canonical(value) for value in values)
        if not values:
            raise ModelValidationError("finite-set values must not be empty")
        if len(keys) != len(values):
            raise ModelValidationError("finite-set values must not contain duplicates")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "_keys", keys)

    def matches(self, value: JsonValue) -> bool:
        try:
            return _canonical(_freeze_json(value, "value")) in self._keys
        except ModelValidationError:
            return False

    def is_subset_of(self, other: ValueConstraint) -> bool:
        return all(other.matches(value) for value in self.values)


@dataclass(frozen=True, slots=True)
class RangeConstraint:
    """Allow finite numbers within inclusive bounds."""

    minimum: int | float | None = None
    maximum: int | float | None = None

    def __post_init__(self) -> None:
        for name in ("minimum", "maximum"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ModelValidationError(f"{name} must be a finite number when supplied")
        if self.minimum is None and self.maximum is None:
            raise ModelValidationError("range constraint requires at least one bound")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ModelValidationError("range minimum must not exceed maximum")

    def matches(self, value: JsonValue) -> bool:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not math.isfinite(value):
            return False
        return (self.minimum is None or value >= self.minimum) and (
            self.maximum is None or value <= self.maximum
        )

    def is_subset_of(self, other: ValueConstraint) -> bool:
        if isinstance(other, AnyConstraint):
            return True
        if not isinstance(other, RangeConstraint):
            return False
        minimum_ok = other.minimum is None or (
            self.minimum is not None and self.minimum >= other.minimum
        )
        maximum_ok = other.maximum is None or (
            self.maximum is not None and self.maximum <= other.maximum
        )
        return minimum_ok and maximum_ok


@dataclass(frozen=True, slots=True)
class PathRootsConstraint:
    """Allow absolute paths contained by one of the declared roots."""

    roots: tuple[str, ...]

    def __post_init__(self) -> None:
        if isinstance(self.roots, str) or not isinstance(
            self.roots, (list, tuple, frozenset, set)
        ):
            raise ModelValidationError("path roots must be a collection")
        roots: list[str] = []
        for root in self.roots:
            root = _non_empty(root, "path root")
            if not os.path.isabs(root):
                raise ModelValidationError("path roots must be absolute")
            roots.append(os.path.normcase(os.path.realpath(root)))
        if not roots:
            raise ModelValidationError("path roots must not be empty")
        normalized = tuple(sorted(set(roots)))
        if len(normalized) != len(roots):
            raise ModelValidationError("path roots must not contain duplicates")
        object.__setattr__(self, "roots", normalized)

    def matches(self, value: JsonValue) -> bool:
        if not isinstance(value, str) or "\x00" in value or not os.path.isabs(value):
            return False
        candidate = os.path.normcase(os.path.realpath(value))
        return any(_path_is_within(candidate, root) for root in self.roots)

    def is_subset_of(self, other: ValueConstraint) -> bool:
        if isinstance(other, AnyConstraint):
            return True
        if not isinstance(other, PathRootsConstraint):
            return False
        return all(
            any(_path_is_within(root, parent_root) for parent_root in other.roots)
            for root in self.roots
        )


def _path_is_within(candidate: str, root: str) -> bool:
    try:
        return os.path.commonpath((candidate, root)) == root
    except ValueError:
        return False


@dataclass(frozen=True, slots=True)
class ArgumentConstraints:
    """Constraints over one operation's complete argument object."""

    properties: Mapping[str, ValueConstraint] = field(default_factory=dict)
    required: frozenset[str] = field(default_factory=frozenset)
    allow_extra: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.properties, Mapping):
            raise ModelValidationError("constraint properties must be a mapping")
        properties: dict[str, ValueConstraint] = {}
        for name, constraint in self.properties.items():
            name = _non_empty(name, "constraint property name")
            if not isinstance(
                constraint,
                (AnyConstraint, ExactConstraint, FiniteSetConstraint, RangeConstraint, PathRootsConstraint),
            ):
                raise ModelValidationError("constraint properties must use supported constraints")
            properties[name] = constraint
        if isinstance(self.required, str) or not isinstance(
            self.required, (set, frozenset, list, tuple)
        ):
            raise ModelValidationError("required arguments must be a collection")
        required = frozenset(_non_empty(name, "required argument") for name in self.required)
        if not required.issubset(properties):
            raise ModelValidationError("required arguments must have declared constraints")
        if not isinstance(self.allow_extra, bool):
            raise ModelValidationError("allow_extra must be a boolean")
        object.__setattr__(self, "properties", MappingProxyType(properties))
        object.__setattr__(self, "required", required)

    def matches(self, arguments: Mapping[str, JsonValue]) -> bool:
        if not isinstance(arguments, Mapping):
            return False
        if not self.required.issubset(arguments):
            return False
        if not self.allow_extra and any(name not in self.properties for name in arguments):
            return False
        return all(
            name not in arguments or constraint.matches(arguments[name])
            for name, constraint in self.properties.items()
        )

    def is_subset_of(self, parent: ArgumentConstraints) -> bool:
        """Return whether every argument object accepted here is accepted by parent."""

        if not isinstance(parent, ArgumentConstraints):
            return False
        if not parent.required.issubset(self.required):
            return False
        if not parent.allow_extra:
            if self.allow_extra:
                return False
            if any(name not in parent.properties for name in self.properties):
                return False
        for name, parent_constraint in parent.properties.items():
            child_constraint = self.properties.get(name)
            if child_constraint is None:
                if self.allow_extra:
                    return False
                continue
            if not child_constraint.is_subset_of(parent_constraint):
                return False
        return True

    def intersect(self, restriction: ArgumentConstraints) -> ArgumentConstraints:
        """Return a provable narrowing, rejecting an unprovable expansion."""

        if not restriction.is_subset_of(self):
            raise CapabilityDeniedError("requested argument constraints expand the parent grant")
        # Since restriction is proven to be a subset, its intersection with this
        # constraint set is exactly the restriction itself.
        return restriction


@dataclass(frozen=True, slots=True)
class OperationPermission:
    """One exact mediated operation permission."""

    kind: OperationKind
    name: str | None = None

    def __post_init__(self) -> None:
        try:
            kind = OperationKind(self.kind)
        except (TypeError, ValueError) as exc:
            raise ModelValidationError("permission kind is unsupported") from exc
        name = self.name
        if kind in _NAMED_KINDS:
            name = _non_empty(name, "permission name")
        elif name is not None:
            raise ModelValidationError(f"permission name is not allowed for {kind.value}")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "name", name)

    def matches(self, request: OperationRequest) -> bool:
        return self.kind is request.kind and self.name == request.name


@dataclass(frozen=True, slots=True)
class CallBudget:
    """An immutable upper bound on dispatch reservations."""

    limit: int

    def __post_init__(self) -> None:
        if isinstance(self.limit, bool) or not isinstance(self.limit, int) or self.limit < 0:
            raise ModelValidationError("call budget limit must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class CapabilityGrant:
    """An immutable set of permissions and restrictions."""

    grant_id: str
    operations: frozenset[OperationPermission]
    constraints: ArgumentConstraints
    expires_at: datetime
    call_budget: CallBudget
    parent_grant_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "grant_id", _non_empty(self.grant_id, "grant_id"))
        if isinstance(self.operations, (str, bytes)) or not isinstance(
            self.operations, (set, frozenset, list, tuple)
        ):
            raise ModelValidationError("operations must be a collection")
        operations = frozenset(self.operations)
        if not all(isinstance(operation, OperationPermission) for operation in operations):
            raise ModelValidationError("operations must contain only permissions")
        if not isinstance(self.constraints, ArgumentConstraints):
            raise ModelValidationError("constraints must be ArgumentConstraints")
        if isinstance(self.call_budget, int) and not isinstance(self.call_budget, bool):
            object.__setattr__(self, "call_budget", CallBudget(self.call_budget))
        if not isinstance(self.call_budget, CallBudget):
            raise ModelValidationError("call_budget must be CallBudget")
        object.__setattr__(self, "operations", operations)
        object.__setattr__(self, "expires_at", _aware_utc(self.expires_at, "expires_at"))
        if self.parent_grant_id is not None:
            object.__setattr__(
                self,
                "parent_grant_id",
                _non_empty(self.parent_grant_id, "parent_grant_id"),
            )
            if self.parent_grant_id == self.grant_id:
                raise ModelValidationError("a grant cannot be its own parent")


@dataclass(frozen=True, slots=True)
class CapabilityAttenuation:
    """Requested restrictions used to derive one child grant."""

    grant_id: str
    operations: frozenset[OperationPermission] | None = None
    constraints: ArgumentConstraints | None = None
    expires_at: datetime | None = None
    call_budget: CallBudget | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "grant_id", _non_empty(self.grant_id, "grant_id"))
        if self.operations is not None:
            if isinstance(self.operations, (str, bytes)) or not isinstance(
                self.operations, (set, frozenset, list, tuple)
            ):
                raise ModelValidationError("attenuation operations must be a collection")
            operations = frozenset(self.operations)
            if not all(isinstance(operation, OperationPermission) for operation in operations):
                raise ModelValidationError(
                    "attenuation operations must contain only permissions"
                )
            object.__setattr__(self, "operations", operations)
        if self.constraints is not None and not isinstance(
            self.constraints, ArgumentConstraints
        ):
            raise ModelValidationError("attenuation constraints must be ArgumentConstraints")
        if self.expires_at is not None:
            object.__setattr__(
                self, "expires_at", _aware_utc(self.expires_at, "expires_at")
            )
        if isinstance(self.call_budget, int) and not isinstance(self.call_budget, bool):
            object.__setattr__(self, "call_budget", CallBudget(self.call_budget))
        if self.call_budget is not None and not isinstance(self.call_budget, CallBudget):
            raise ModelValidationError("attenuation call_budget must be CallBudget")


@dataclass(frozen=True, slots=True)
class RiskAttenuationRule:
    """Apply an attenuation when all configured observed risk tags are present."""

    rule_id: str
    risk_tags: frozenset[str]
    attenuation: CapabilityAttenuation

    def __post_init__(self) -> None:
        object.__setattr__(self, "rule_id", _non_empty(self.rule_id, "rule_id"))
        if isinstance(self.risk_tags, str) or not isinstance(
            self.risk_tags, (set, frozenset, list, tuple)
        ):
            raise ModelValidationError("risk_tags must be a collection")
        tags = frozenset(_non_empty(tag, "risk tag") for tag in self.risk_tags)
        if not tags:
            raise ModelValidationError("risk_tags must not be empty")
        if not isinstance(self.attenuation, CapabilityAttenuation):
            raise ModelValidationError("attenuation must be CapabilityAttenuation")
        object.__setattr__(self, "risk_tags", tags)


@dataclass(frozen=True, slots=True)
class CallReservation:
    """Proof that one in-memory Call_Budget unit was consumed."""

    grant_id: str
    operation_id: str
    remaining_calls: int


class CapabilityManager:
    """Create monotonic child grants and serialize budget reservations."""

    def __init__(
        self,
        *,
        risk_rules: Sequence[RiskAttenuationRule] = (),
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if isinstance(risk_rules, (str, bytes)) or not isinstance(risk_rules, Sequence):
            raise ModelValidationError("risk_rules must be a sequence")
        rules = tuple(risk_rules)
        if not all(isinstance(rule, RiskAttenuationRule) for rule in rules):
            raise ModelValidationError("risk_rules must contain RiskAttenuationRule values")
        if len({rule.rule_id for rule in rules}) != len(rules):
            raise ModelValidationError("risk rule identifiers must be unique")
        self._risk_rules = rules
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._grants: dict[str, CapabilityGrant] = {}
        self._remaining: dict[str, int] = {}
        self._reservation_lock = asyncio.Lock()

    def register(self, grant: CapabilityGrant) -> CapabilityGrant:
        """Register a root grant or validate an externally supplied child."""

        if not isinstance(grant, CapabilityGrant):
            raise ModelValidationError("grant must be CapabilityGrant")
        existing = self._grants.get(grant.grant_id)
        if existing is not None:
            if existing != grant:
                raise CapabilityDeniedError("grant identifier is already registered")
            return existing
        if grant.parent_grant_id is not None:
            parent = self._require_grant(grant.parent_grant_id)
            self._assert_monotonic(parent, grant)
        self._grants[grant.grant_id] = grant
        self._remaining[grant.grant_id] = grant.call_budget.limit
        return grant

    def attenuate(
        self,
        parent: CapabilityGrant,
        request: CapabilityAttenuation,
    ) -> CapabilityGrant:
        """Derive and register a child after proving every dimension narrows."""

        if not isinstance(parent, CapabilityGrant) or not isinstance(
            request, CapabilityAttenuation
        ):
            raise ModelValidationError("attenuation requires a grant and request")
        self.register(parent)
        if self._is_expired(parent, self._now()):
            raise CapabilityDeniedError("an expired capability grant cannot be attenuated")
        operations = (
            parent.operations if request.operations is None else request.operations
        )
        if not operations.issubset(parent.operations):
            raise CapabilityDeniedError("requested operations expand the parent grant")
        constraints = (
            parent.constraints
            if request.constraints is None
            else parent.constraints.intersect(request.constraints)
        )
        expires_at = request.expires_at or parent.expires_at
        if expires_at > parent.expires_at:
            raise CapabilityDeniedError("requested expiration expands the parent grant")
        call_budget = request.call_budget or parent.call_budget
        if call_budget.limit > parent.call_budget.limit:
            raise CapabilityDeniedError("requested call budget expands the parent grant")
        child = CapabilityGrant(
            grant_id=request.grant_id,
            parent_grant_id=parent.grant_id,
            operations=operations,
            constraints=constraints,
            expires_at=expires_at,
            call_budget=call_budget,
        )
        return self.register(child)

    def attenuate_for_risk(
        self,
        grant: CapabilityGrant,
        observed_risk_tags: Iterable[str],
    ) -> CapabilityGrant:
        """Apply every matching risk rule in configured order."""

        tags = frozenset(_non_empty(tag, "observed risk tag") for tag in observed_risk_tags)
        current = grant
        self.register(current)
        for rule in self._risk_rules:
            if rule.risk_tags.issubset(tags):
                current = self.attenuate(current, rule.attenuation)
        return current

    async def reserve_call(
        self,
        grant: CapabilityGrant,
        request: OperationRequest,
    ) -> CallReservation:
        """Atomically authorize and consume one unit from a grant lineage."""

        if not isinstance(request, OperationRequest):
            raise ModelValidationError("request must be OperationRequest")
        async with self._reservation_lock:
            registered = self.register(grant)
            now = self._now()
            lineage = self._lineage(registered)
            for ancestor in lineage:
                self._assert_request_allowed(ancestor, request, now)
                if self._remaining[ancestor.grant_id] <= 0:
                    raise CapabilityDeniedError("capability call budget is exhausted")
            for ancestor in lineage:
                self._remaining[ancestor.grant_id] -= 1
            return CallReservation(
                grant_id=registered.grant_id,
                operation_id=request.operation_id,
                remaining_calls=min(
                    self._remaining[ancestor.grant_id] for ancestor in lineage
                ),
            )

    async def remaining_calls(self, grant: CapabilityGrant) -> int:
        """Return the effective remaining budget across the grant lineage."""

        async with self._reservation_lock:
            registered = self.register(grant)
            return min(
                self._remaining[ancestor.grant_id]
                for ancestor in self._lineage(registered)
            )

    def _assert_monotonic(
        self, parent: CapabilityGrant, child: CapabilityGrant
    ) -> None:
        if not child.operations.issubset(parent.operations):
            raise CapabilityDeniedError("child operations expand the parent grant")
        if not child.constraints.is_subset_of(parent.constraints):
            raise CapabilityDeniedError("child constraints expand the parent grant")
        if child.expires_at > parent.expires_at:
            raise CapabilityDeniedError("child expiration expands the parent grant")
        if child.call_budget.limit > parent.call_budget.limit:
            raise CapabilityDeniedError("child call budget expands the parent grant")

    def _assert_request_allowed(
        self,
        grant: CapabilityGrant,
        request: OperationRequest,
        now: datetime,
    ) -> None:
        if self._is_expired(grant, now):
            raise CapabilityDeniedError("capability grant is expired")
        if not any(permission.matches(request) for permission in grant.operations):
            raise CapabilityDeniedError("operation is outside the capability grant")
        if not grant.constraints.matches(request.arguments):
            raise CapabilityDeniedError("operation arguments violate the capability grant")

    def _lineage(self, grant: CapabilityGrant) -> tuple[CapabilityGrant, ...]:
        lineage = [grant]
        seen = {grant.grant_id}
        while lineage[-1].parent_grant_id is not None:
            parent = self._require_grant(lineage[-1].parent_grant_id)
            if parent.grant_id in seen:
                raise CapabilityDeniedError("capability grant lineage contains a cycle")
            seen.add(parent.grant_id)
            lineage.append(parent)
        return tuple(lineage)

    def _require_grant(self, grant_id: str) -> CapabilityGrant:
        try:
            return self._grants[grant_id]
        except KeyError as exc:
            raise CapabilityDeniedError("capability parent grant is not registered") from exc

    def _now(self) -> datetime:
        return _aware_utc(self._clock(), "capability clock")

    @staticmethod
    def _is_expired(grant: CapabilityGrant, now: datetime) -> bool:
        return now >= grant.expires_at


__all__ = [
    "AnyConstraint",
    "ArgumentConstraints",
    "CallBudget",
    "CallReservation",
    "CapabilityAttenuation",
    "CapabilityGrant",
    "CapabilityManager",
    "ExactConstraint",
    "FiniteSetConstraint",
    "OperationPermission",
    "PathRootsConstraint",
    "RangeConstraint",
    "RiskAttenuationRule",
    "ValueConstraint",
]
