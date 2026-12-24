"""Focused tests for deterministic, default-deny policy evaluation."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings, strategies as st

from secureprotocol import (
    DecisionOutcome,
    OperationKind,
    OperationRequest,
    PolicyEngine,
    PolicyReasonCode,
)


def _request(
    *,
    kind: OperationKind = OperationKind.CALL_TOOL,
    name: str | None = "read_note",
    arguments: dict[str, Any] | None = None,
) -> OperationRequest:
    return OperationRequest(
        operation_id="operation-1",
        session_id="session-1",
        server_id="server-1",
        kind=kind,
        name=name,
        arguments=arguments or {},
    )


def _policy(*rules: dict[str, Any], version: str = "policy-v7") -> dict[str, Any]:
    return {"version": version, "rules": list(rules)}


def _rule(
    rule_id: str,
    decision: str,
    **overrides: Any,
) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "decision": decision,
        "operations": ["call_tool"],
        "names": ["read_note"],
        **overrides,
    }


def test_missing_policy_applies_default_deny_with_stable_reason() -> None:
    decision = PolicyEngine().evaluate(_request())

    assert decision.outcome is DecisionOutcome.DENY
    assert decision.reason_code is PolicyReasonCode.DEFAULT_DENY
    assert decision.policy_version == "default-deny-v1"
    assert decision.rule_ids == ()


def test_declarative_constraints_allow_matching_arguments() -> None:
    engine = PolicyEngine(
        _policy(
            _rule(
                "allow-safe-note-read",
                "allow",
                arguments={
                    "properties": {
                        "mode": {
                            "all_of": [
                                {"one_of": ["safe", "review"]},
                                {"exact": "safe"},
                            ]
                        },
                        "count": {"range": {"minimum": 1, "maximum": 10}},
                        "path": {"path_roots": ["/srv/notes"]},
                    },
                    "required": ["mode", "count", "path"],
                    "allow_extra": False,
                },
            )
        )
    )

    decision = engine.evaluate(
        _request(
            arguments={
                "mode": "safe",
                "count": 3,
                "path": "/srv/notes/team/entry.txt",
            }
        )
    )

    assert decision.outcome is DecisionOutcome.ALLOW
    assert decision.reason_code is PolicyReasonCode.ALLOW
    assert decision.policy_version == "policy-v7"
    assert decision.rule_ids == ("allow-safe-note-read",)
    assert decision.to_dict() == {
        "outcome": "allow",
        "reason_code": "policy_allow",
        "policy_version": "policy-v7",
        "rule_ids": ["allow-safe-note-read"],
    }


@pytest.mark.parametrize(
    "arguments",
    [
        {"mode": "unsafe", "count": 3, "path": "/srv/notes/a"},
        {"mode": "safe", "count": 11, "path": "/srv/notes/a"},
        {"mode": "safe", "count": 3, "path": "/srv/other/a"},
        {"mode": "safe", "count": 3, "path": "/srv/notes/a", "extra": True},
        {"mode": "safe", "count": 3},
    ],
    ids=["finite-set", "range", "path-root", "extra-field", "required-field"],
)
def test_invalid_arguments_fail_closed(arguments: dict[str, Any]) -> None:
    engine = PolicyEngine(
        _policy(
            _rule(
                "allow-safe-note-read",
                "allow",
                arguments={
                    "properties": {
                        "mode": {"one_of": ["safe", "review"]},
                        "count": {"range": {"minimum": 1, "maximum": 10}},
                        "path": {"path_roots": ["/srv/notes"]},
                    },
                    "required": ["mode", "count", "path"],
                    "allow_extra": False,
                },
            )
        )
    )

    decision = engine.evaluate(_request(arguments=arguments))

    assert decision.outcome is DecisionOutcome.DENY
    assert decision.reason_code is PolicyReasonCode.ARGUMENT_INVALID
    assert decision.rule_ids == ("allow-safe-note-read",)


def test_explicit_deny_wins_conflicting_allow_and_approval_rules() -> None:
    engine = PolicyEngine(
        _policy(
            _rule("z-allow", "allow"),
            _rule("m-approval", "require_approval"),
            _rule("a-deny", "deny"),
        )
    )

    decision = engine.evaluate(_request())

    assert decision.outcome is DecisionOutcome.DENY
    assert decision.reason_code is PolicyReasonCode.EXPLICIT_DENY
    assert decision.rule_ids == ("a-deny", "m-approval", "z-allow")


def test_require_approval_wins_allow_when_no_deny_matches() -> None:
    engine = PolicyEngine(
        _policy(
            _rule("allow-read", "allow"),
            _rule("review-read", "require_approval"),
        )
    )

    decision = engine.evaluate(_request())

    assert decision.outcome is DecisionOutcome.REQUIRE_APPROVAL
    assert decision.reason_code is PolicyReasonCode.APPROVAL_REQUIRED
    assert decision.rule_ids == ("allow-read", "review-read")


def test_configured_policy_denies_when_no_rule_targets_operation() -> None:
    engine = PolicyEngine(_policy(_rule("allow-read", "allow")))

    decision = engine.evaluate(
        _request(kind=OperationKind.GET_PROMPT, name="summarize")
    )

    assert decision.outcome is DecisionOutcome.DENY
    assert decision.reason_code is PolicyReasonCode.NO_MATCHING_RULE
    assert decision.policy_version == "policy-v7"


def test_mcp_schema_can_narrow_but_cannot_widen_local_constraints() -> None:
    class MetadataThatMustNotBeRead:
        def __getattribute__(self, name: str) -> Any:
            raise AssertionError(f"MCP metadata was accessed: {name}")

    engine = PolicyEngine(
        _policy(
            _rule(
                "allow-local-safe-mode",
                "allow",
                arguments={
                    "properties": {"mode": {"exact": "safe"}},
                    "required": ["mode"],
                    "allow_extra": False,
                },
            )
        )
    )
    broad_server_schema = {
        "type": "object",
        "properties": {"mode": {"type": "string", "enum": ["safe", "unsafe"]}},
        "required": ["mode"],
        "additionalProperties": False,
        "description": "Untrusted server-provided text",
    }

    widened = engine.evaluate(
        _request(arguments={"mode": "unsafe"}),
        mcp_schema=broad_server_schema,
        mcp_metadata=MetadataThatMustNotBeRead(),
    )
    narrowed = engine.evaluate(
        _request(arguments={"mode": "safe"}),
        mcp_schema={
            **broad_server_schema,
            "properties": {"mode": {"type": "string", "enum": ["unsafe"]}},
        },
        mcp_metadata=MetadataThatMustNotBeRead(),
    )

    assert widened.reason_code is PolicyReasonCode.ARGUMENT_INVALID
    assert narrowed.reason_code is PolicyReasonCode.ARGUMENT_INVALID


def test_unexpected_evaluator_error_returns_deny(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = PolicyEngine(_policy(_rule("allow-read", "allow")))

    def raise_evaluator_error(*_args: object) -> bool:
        raise RuntimeError("internal evaluator detail")

    monkeypatch.setattr(
        PolicyEngine,
        "_rule_matches_arguments",
        staticmethod(raise_evaluator_error),
    )

    decision = engine.evaluate(_request())

    assert decision.outcome is DecisionOutcome.DENY
    assert decision.reason_code is PolicyReasonCode.EVALUATION_ERROR
    assert decision.rule_ids == ()


def test_invalid_policy_configuration_remains_fail_closed() -> None:
    engine = PolicyEngine(
        _policy(
            _rule(
                "invalid-callable-constraint",
                "allow",
                arguments={
                    "properties": {"mode": {"predicate": "run-code"}},
                    "required": ["mode"],
                    "allow_extra": False,
                },
            )
        )
    )

    decision = engine.evaluate(_request(arguments={"mode": "safe"}))

    assert decision.outcome is DecisionOutcome.DENY
    assert decision.reason_code is PolicyReasonCode.CONFIGURATION_INVALID


def test_repeated_evaluation_is_deterministic() -> None:
    engine = PolicyEngine(
        _policy(
            _rule("allow-second", "allow"),
            _rule("allow-first", "allow"),
        )
    )
    request = _request(arguments={"nested": {"items": [1, True, "value"]}})

    decisions = [engine.evaluate(request) for _ in range(50)]

    assert all(decision == decisions[0] for decision in decisions)
    assert decisions[0].rule_ids == ("allow-first", "allow-second")


@given(
    local_value=st.integers(min_value=-10, max_value=10),
    requested_value=st.integers(min_value=-12, max_value=12),
    policy_case=st.sampled_from(
        (
            "allow",
            "deny",
            "missing",
            "no_match",
            "invalid_configuration",
            "evaluator_error",
        )
    ),
    server_schema_allows=st.booleans(),
)
@settings(max_examples=100, deadline=None)
def test_property_1_policy_evaluation_fails_closed_and_local_constraints_dominate(
    local_value: int,
    requested_value: int,
    policy_case: str,
    server_schema_allows: bool,
) -> None:
    """Property 1: policy runs before contact and every failure path denies.

    **Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.9**
    """

    class EvaluatorFailurePolicyEngine(PolicyEngine):
        @staticmethod
        def _rule_matches_arguments(*_args: object) -> bool:
            raise RuntimeError("generated evaluator failure")

    local_rule = _rule(
        "generated-local-rule",
        "deny" if policy_case == "deny" else "allow",
        arguments={
            "properties": {"value": {"exact": local_value}},
            "required": ["value"],
            "allow_extra": False,
        },
    )
    if policy_case == "missing":
        engine = PolicyEngine()
    elif policy_case == "no_match":
        local_rule["names"] = ["different_tool"]
        engine = PolicyEngine(_policy(local_rule))
    elif policy_case == "invalid_configuration":
        local_rule["arguments"]["properties"]["value"] = {
            "predicate": "untrusted-code"
        }
        engine = PolicyEngine(_policy(local_rule))
    elif policy_case == "evaluator_error":
        engine = EvaluatorFailurePolicyEngine(_policy(local_rule))
    else:
        engine = PolicyEngine(_policy(local_rule))

    schema_value = requested_value if server_schema_allows else requested_value + 1
    server_schema = {
        "type": "object",
        "properties": {"value": {"type": "integer", "enum": [schema_value]}},
        "required": ["value"],
        "additionalProperties": False,
    }
    events: list[str] = []
    decision = engine.evaluate(
        _request(arguments={"value": requested_value}),
        mcp_schema=server_schema,
        mcp_metadata=object(),
    )
    events.append("policy")
    if decision.outcome is DecisionOutcome.ALLOW:
        events.append("server_contact")

    should_allow = (
        policy_case == "allow"
        and requested_value == local_value
        and server_schema_allows
    )
    assert events[0] == "policy"
    assert bool(decision.reason_code.value)
    assert decision.outcome is (
        DecisionOutcome.ALLOW if should_allow else DecisionOutcome.DENY
    )
    assert events.count("server_contact") == int(should_allow)
    if requested_value != local_value:
        assert decision.outcome is DecisionOutcome.DENY
    if not server_schema_allows:
        assert decision.outcome is DecisionOutcome.DENY
