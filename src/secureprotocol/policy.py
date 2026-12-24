"""Deterministic, default-deny policy evaluation.

Policy configuration is declarative JSON data. The engine deliberately accepts
no executable predicates, and MCP-provided metadata never contributes authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import json
import math
import os
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .models import JsonValue, OperationKind, OperationRequest

_DEFAULT_POLICY_VERSION = "default-deny-v1"


class DecisionOutcome(StrEnum):
    """Restrictive-first outcomes produced by local policy."""

    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"


class PolicyReasonCode(StrEnum):
    """Stable machine-readable reasons for policy decisions."""

    ALLOW = "policy_allow"
    EXPLICIT_DENY = "policy_explicit_deny"
    APPROVAL_REQUIRED = "policy_approval_required"
    TOXIC_TOOL_COMBINATION = "policy_toxic_tool_combination"
    DEFAULT_DENY = "policy_default_deny"
    NO_MATCHING_RULE = "policy_no_matching_rule"
    ARGUMENT_INVALID = "policy_argument_invalid"
    CONFIGURATION_INVALID = "policy_configuration_invalid"
    EVALUATION_ERROR = "policy_evaluation_error"


@dataclass(frozen=True, slots=True)
class Decision:
    """An immutable policy result bound to one policy version."""

    outcome: DecisionOutcome
    reason_code: PolicyReasonCode
    policy_version: str
    rule_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "outcome", DecisionOutcome(self.outcome))
            object.__setattr__(self, "reason_code", PolicyReasonCode(self.reason_code))
        except (TypeError, ValueError) as exc:
            raise ValueError("decision contains an unsupported value") from exc
        if not isinstance(self.policy_version, str) or not self.policy_version.strip():
            raise ValueError("policy_version must be a non-empty string")
        if isinstance(self.rule_ids, str) or not isinstance(self.rule_ids, (list, tuple)):
            raise ValueError("rule_ids must be a sequence of strings")
        rule_ids = tuple(self.rule_ids)
        if any(not isinstance(rule_id, str) or not rule_id.strip() for rule_id in rule_ids):
            raise ValueError("rule_ids must contain non-empty strings")
        if len(set(rule_ids)) != len(rule_ids):
            raise ValueError("rule_ids must not contain duplicates")
        object.__setattr__(self, "rule_ids", rule_ids)

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-compatible representation."""

        return {
            "outcome": self.outcome.value,
            "reason_code": self.reason_code.value,
            "policy_version": self.policy_version,
            "rule_ids": list(self.rule_ids),
        }


class _Constraint:
    def matches(self, value: JsonValue) -> bool:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class _ExactConstraint(_Constraint):
    expected_key: str

    def matches(self, value: JsonValue) -> bool:
        return _canonical_key(value) == self.expected_key


@dataclass(frozen=True, slots=True)
class _FiniteSetConstraint(_Constraint):
    allowed_keys: frozenset[str]

    def matches(self, value: JsonValue) -> bool:
        return _canonical_key(value) in self.allowed_keys


@dataclass(frozen=True, slots=True)
class _RangeConstraint(_Constraint):
    minimum: float | int | None
    maximum: float | int | None

    def matches(self, value: JsonValue) -> bool:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not math.isfinite(value):
            return False
        if self.minimum is not None and value < self.minimum:
            return False
        if self.maximum is not None and value > self.maximum:
            return False
        return True


@dataclass(frozen=True, slots=True)
class _PathRootsConstraint(_Constraint):
    roots: tuple[str, ...]

    def matches(self, value: JsonValue) -> bool:
        if not isinstance(value, str) or "\x00" in value or not os.path.isabs(value):
            return False
        candidate = _normalized_absolute_path(value)
        return any(_is_within(candidate, root) for root in self.roots)


@dataclass(frozen=True, slots=True)
class _IntersectionConstraint(_Constraint):
    constraints: tuple[_Constraint, ...]

    def matches(self, value: JsonValue) -> bool:
        return all(constraint.matches(value) for constraint in self.constraints)


@dataclass(frozen=True, slots=True)
class _ArgumentConstraints:
    properties: Mapping[str, _Constraint]
    required: frozenset[str]
    allow_extra: bool

    def matches(self, arguments: Mapping[str, JsonValue]) -> bool:
        if any(name not in arguments for name in self.required):
            return False
        if not self.allow_extra and any(name not in self.properties for name in arguments):
            return False
        return all(
            name not in arguments or constraint.matches(arguments[name])
            for name, constraint in self.properties.items()
        )


@dataclass(frozen=True, slots=True)
class _PolicyRule:
    rule_id: str
    outcome: DecisionOutcome
    operations: frozenset[OperationKind] | None
    names: frozenset[str] | None
    arguments: _ArgumentConstraints | None

    def targets(self, request: OperationRequest) -> bool:
        if self.operations is not None and request.kind not in self.operations:
            return False
        if self.names is not None and request.name not in self.names:
            return False
        return True

    def matches_arguments(self, request: OperationRequest) -> bool:
        return self.arguments is None or self.arguments.matches(request.arguments)


class PolicyEngine:
    """Compile and evaluate deterministic local policy.

    ``policy`` has the same ``version`` and ``rules`` shape stored in a
    :class:`ConfigurationSnapshot`. A missing policy produces Default_Deny.
    Invalid policy is retained as a fail-closed engine rather than raising into
    an operation pipeline.

    Rule fields are ``rule_id``, ``decision``, and optional ``operations``,
    ``names``, and ``arguments``. Argument constraints support ``exact``,
    ``one_of``, inclusive ``range``, normalized ``path_roots``, and ``all_of``
    intersections.
    """

    def __init__(self, policy: Mapping[str, Any] | None = None) -> None:
        self._policy_version = _DEFAULT_POLICY_VERSION
        self._rules: tuple[_PolicyRule, ...] = ()
        self._configuration_valid = True
        self._configured = policy is not None
        if policy is None:
            return
        try:
            self._policy_version, self._rules = _compile_policy(policy)
        except Exception:
            # Configuration diagnostics belong to the trusted configuration
            # loader. Policy decisions expose only a stable, secret-free code.
            self._configuration_valid = False

    @property
    def policy_version(self) -> str:
        """Return the immutable version attached to every decision."""

        return self._policy_version

    def evaluate(
        self,
        request: OperationRequest,
        *,
        mcp_schema: Mapping[str, Any] | None = None,
        mcp_metadata: object | None = None,
    ) -> Decision:
        """Evaluate one operation without granting authority to MCP metadata.

        A supported subset of an MCP input schema may narrow accepted arguments.
        Other MCP metadata, including annotations and descriptions, is never
        inspected and cannot add an allow rule or weaken a local constraint.
        Every unexpected evaluator failure returns Deny.
        """

        del mcp_metadata
        if not self._configuration_valid:
            return self._deny(PolicyReasonCode.CONFIGURATION_INVALID)
        if not isinstance(request, OperationRequest):
            return self._deny(PolicyReasonCode.ARGUMENT_INVALID)

        try:
            if mcp_schema is not None and not _schema_accepts_arguments(
                request.arguments, mcp_schema
            ):
                return self._deny(PolicyReasonCode.ARGUMENT_INVALID)

            targeted = tuple(rule for rule in self._rules if rule.targets(request))
            matched = tuple(
                rule for rule in targeted if self._rule_matches_arguments(rule, request)
            )
            if not matched:
                if targeted:
                    return self._deny(
                        PolicyReasonCode.ARGUMENT_INVALID,
                        tuple(sorted(rule.rule_id for rule in targeted)),
                    )
                reason = (
                    PolicyReasonCode.NO_MATCHING_RULE
                    if self._configured
                    else PolicyReasonCode.DEFAULT_DENY
                )
                return self._deny(reason)

            rule_ids = tuple(sorted(rule.rule_id for rule in matched))
            outcomes = {rule.outcome for rule in matched}
            if DecisionOutcome.DENY in outcomes:
                return self._deny(PolicyReasonCode.EXPLICIT_DENY, rule_ids)
            if DecisionOutcome.REQUIRE_APPROVAL in outcomes:
                return Decision(
                    outcome=DecisionOutcome.REQUIRE_APPROVAL,
                    reason_code=PolicyReasonCode.APPROVAL_REQUIRED,
                    policy_version=self._policy_version,
                    rule_ids=rule_ids,
                )
            return Decision(
                outcome=DecisionOutcome.ALLOW,
                reason_code=PolicyReasonCode.ALLOW,
                policy_version=self._policy_version,
                rule_ids=rule_ids,
            )
        except Exception:
            return self._deny(PolicyReasonCode.EVALUATION_ERROR)

    @staticmethod
    def _rule_matches_arguments(rule: _PolicyRule, request: OperationRequest) -> bool:
        return rule.matches_arguments(request)

    def _deny(
        self,
        reason_code: PolicyReasonCode,
        rule_ids: tuple[str, ...] = (),
    ) -> Decision:
        return Decision(
            outcome=DecisionOutcome.DENY,
            reason_code=reason_code,
            policy_version=self._policy_version,
            rule_ids=rule_ids,
        )


def _compile_policy(policy: Mapping[str, Any]) -> tuple[str, tuple[_PolicyRule, ...]]:
    section = _mapping_with_allowed_fields(policy, {"version", "rules"}, "policy")
    if set(section) != {"version", "rules"}:
        raise ValueError("policy requires version and rules")
    version = _non_empty_string(section["version"], "policy.version")
    raw_rules = section["rules"]
    if isinstance(raw_rules, (str, bytes)) or not isinstance(raw_rules, Sequence):
        raise ValueError("policy.rules must be an array")
    rules = tuple(_compile_rule(rule, index) for index, rule in enumerate(raw_rules))
    rule_ids = [rule.rule_id for rule in rules]
    if len(set(rule_ids)) != len(rule_ids):
        raise ValueError("policy rule identifiers must be unique")
    return version, rules


def _compile_rule(value: Any, index: int) -> _PolicyRule:
    name = f"policy.rules[{index}]"
    rule = _mapping_with_allowed_fields(
        value,
        {"rule_id", "decision", "operations", "names", "arguments"},
        name,
    )
    if "rule_id" not in rule or "decision" not in rule:
        raise ValueError(f"{name} requires rule_id and decision")
    rule_id = _non_empty_string(rule["rule_id"], f"{name}.rule_id")
    try:
        outcome = DecisionOutcome(rule["decision"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}.decision is unsupported") from exc

    operations: frozenset[OperationKind] | None = None
    if "operations" in rule:
        operation_values = _non_empty_sequence(rule["operations"], f"{name}.operations")
        try:
            operations = frozenset(OperationKind(item) for item in operation_values)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}.operations contains an unsupported operation") from exc
        if len(operations) != len(operation_values):
            raise ValueError(f"{name}.operations contains duplicates")

    names: frozenset[str] | None = None
    if "names" in rule:
        name_values = _non_empty_sequence(rule["names"], f"{name}.names")
        names = frozenset(
            _non_empty_string(item, f"{name}.names") for item in name_values
        )
        if len(names) != len(name_values):
            raise ValueError(f"{name}.names contains duplicates")

    arguments = None
    if "arguments" in rule:
        arguments = _compile_argument_constraints(rule["arguments"], f"{name}.arguments")
    return _PolicyRule(rule_id, outcome, operations, names, arguments)


def _compile_argument_constraints(value: Any, name: str) -> _ArgumentConstraints:
    data = _mapping_with_allowed_fields(
        value, {"properties", "required", "allow_extra"}, name
    )
    raw_properties = data.get("properties", {})
    if not isinstance(raw_properties, Mapping):
        raise ValueError(f"{name}.properties must be an object")
    properties: dict[str, _Constraint] = {}
    for argument_name, constraint in raw_properties.items():
        key = _non_empty_string(argument_name, f"{name}.properties key")
        properties[key] = _compile_constraint(constraint, f"{name}.properties.{key}")

    raw_required = data.get("required", ())
    if isinstance(raw_required, (str, bytes)) or not isinstance(raw_required, Sequence):
        raise ValueError(f"{name}.required must be an array")
    required_values = tuple(
        _non_empty_string(item, f"{name}.required") for item in raw_required
    )
    required = frozenset(required_values)
    if len(required) != len(required_values):
        raise ValueError(f"{name}.required contains duplicates")
    if not required.issubset(properties):
        raise ValueError(f"{name}.required must reference declared properties")

    allow_extra = data.get("allow_extra", True)
    if not isinstance(allow_extra, bool):
        raise ValueError(f"{name}.allow_extra must be a boolean")
    return _ArgumentConstraints(
        MappingProxyType(properties), required, allow_extra
    )


def _compile_constraint(value: Any, name: str) -> _Constraint:
    if not isinstance(value, Mapping) or len(value) != 1:
        raise ValueError(f"{name} must contain exactly one constraint type")
    kind, payload = next(iter(value.items()))
    if kind == "exact":
        return _ExactConstraint(_canonical_key(payload))
    if kind == "one_of":
        values = _non_empty_sequence(payload, f"{name}.one_of")
        keys = frozenset(_canonical_key(item) for item in values)
        if len(keys) != len(values):
            raise ValueError(f"{name}.one_of contains duplicates")
        return _FiniteSetConstraint(keys)
    if kind == "range":
        data = _mapping_with_allowed_fields(payload, {"minimum", "maximum"}, f"{name}.range")
        if not data:
            raise ValueError(f"{name}.range requires a bound")
        minimum = _finite_number_or_none(data.get("minimum"), f"{name}.range.minimum")
        maximum = _finite_number_or_none(data.get("maximum"), f"{name}.range.maximum")
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(f"{name}.range minimum exceeds maximum")
        return _RangeConstraint(minimum, maximum)
    if kind == "path_roots":
        roots = _non_empty_sequence(payload, f"{name}.path_roots")
        normalized: list[str] = []
        for root in roots:
            root_value = _non_empty_string(root, f"{name}.path_roots")
            if "\x00" in root_value or not os.path.isabs(root_value):
                raise ValueError(f"{name}.path_roots must contain absolute paths")
            normalized.append(_normalized_absolute_path(root_value))
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"{name}.path_roots contains duplicates")
        return _PathRootsConstraint(tuple(sorted(normalized)))
    if kind == "all_of":
        values = _non_empty_sequence(payload, f"{name}.all_of")
        return _IntersectionConstraint(
            tuple(
                _compile_constraint(item, f"{name}.all_of[{index}]")
                for index, item in enumerate(values)
            )
        )
    raise ValueError(f"{name} contains an unsupported constraint type")


def _schema_accepts_arguments(
    arguments: Mapping[str, JsonValue], schema: Mapping[str, Any]
) -> bool:
    if not isinstance(schema, Mapping):
        raise ValueError("MCP input schema must be an object")
    allowed_root = {
        "$id",
        "$schema",
        "title",
        "description",
        "type",
        "properties",
        "required",
        "additionalProperties",
    }
    unknown = set(schema) - allowed_root
    if unknown:
        raise ValueError("MCP input schema contains unsupported validation keywords")
    if schema.get("type", "object") != "object":
        return False
    properties = schema.get("properties", {})
    if not isinstance(properties, Mapping):
        raise ValueError("MCP input schema properties must be an object")
    required = schema.get("required", ())
    if isinstance(required, (str, bytes)) or not isinstance(required, Sequence):
        raise ValueError("MCP input schema required must be an array")
    required_names = tuple(
        _non_empty_string(item, "MCP input schema required") for item in required
    )
    if len(set(required_names)) != len(required_names):
        raise ValueError("MCP input schema required contains duplicates")
    if any(name not in arguments for name in required_names):
        return False

    additional = schema.get("additionalProperties", True)
    if not isinstance(additional, bool):
        raise ValueError("MCP input schema additionalProperties must be a boolean")
    if not additional and any(name not in properties for name in arguments):
        return False
    for name, property_schema in properties.items():
        _non_empty_string(name, "MCP input schema property name")
        if name in arguments and not _schema_accepts_value(arguments[name], property_schema):
            return False
    return True


def _schema_accepts_value(value: JsonValue, schema: Any) -> bool:
    if not isinstance(schema, Mapping):
        raise ValueError("MCP property schema must be an object")
    allowed = {
        "title",
        "description",
        "type",
        "enum",
        "const",
        "minimum",
        "maximum",
        "minLength",
        "maxLength",
    }
    if set(schema) - allowed:
        raise ValueError("MCP property schema contains unsupported validation keywords")
    declared_type = schema.get("type")
    if declared_type is not None and not _matches_json_type(value, declared_type):
        return False
    if "enum" in schema:
        enum_values = _non_empty_sequence(schema["enum"], "MCP property schema enum")
        if _canonical_key(value) not in {_canonical_key(item) for item in enum_values}:
            return False
    if "const" in schema and _canonical_key(value) != _canonical_key(schema["const"]):
        return False
    if "minimum" in schema or "maximum" in schema:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        minimum = _finite_number_or_none(schema.get("minimum"), "MCP property minimum")
        maximum = _finite_number_or_none(schema.get("maximum"), "MCP property maximum")
        if minimum is not None and value < minimum:
            return False
        if maximum is not None and value > maximum:
            return False
    if "minLength" in schema or "maxLength" in schema:
        if not isinstance(value, str):
            return False
        minimum_length = _non_negative_integer_or_none(
            schema.get("minLength"), "MCP property minLength"
        )
        maximum_length = _non_negative_integer_or_none(
            schema.get("maxLength"), "MCP property maxLength"
        )
        if minimum_length is not None and len(value) < minimum_length:
            return False
        if maximum_length is not None and len(value) > maximum_length:
            return False
    return True


def _matches_json_type(value: JsonValue, declared_type: Any) -> bool:
    if declared_type == "null":
        return value is None
    if declared_type == "boolean":
        return isinstance(value, bool)
    if declared_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if declared_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if declared_type == "string":
        return isinstance(value, str)
    if declared_type == "array":
        return isinstance(value, tuple)
    if declared_type == "object":
        return isinstance(value, Mapping)
    raise ValueError("MCP property schema contains an unsupported type")


def _mapping_with_allowed_fields(
    value: Any, allowed: set[str], name: str
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"{name} contains unknown fields")
    return value


def _non_empty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _non_empty_sequence(value: Any, name: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ValueError(f"{name} must be a non-empty array")
    return tuple(value)


def _finite_number_or_none(value: Any, name: str) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _non_negative_integer_or_none(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _canonical_key(value: Any) -> str:
    normalized = _normalize_json(value)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _normalize_json(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("constraint values must not contain non-finite numbers")
        return value
    if isinstance(value, (list, tuple)):
        return [_normalize_json(item) for item in value]
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("constraint object keys must be strings")
            normalized[key] = _normalize_json(item)
        return normalized
    raise ValueError("constraint values must be JSON-compatible")


def _normalized_absolute_path(value: str) -> str:
    return os.path.normcase(os.path.abspath(os.path.normpath(value)))


def _is_within(candidate: str, root: str) -> bool:
    try:
        return os.path.commonpath((candidate, root)) == root
    except ValueError:
        return False


__all__ = [
    "Decision",
    "DecisionOutcome",
    "PolicyEngine",
    "PolicyReasonCode",
]
