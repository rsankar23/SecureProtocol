"""Focused tests for bounded Session risk and toxic operation sequences."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from secureprotocol import (
    ArgumentConstraints,
    CallBudget,
    CapabilityAttenuation,
    CapabilityGrant,
    CapabilityManager,
    DecisionOutcome,
    Finding,
    FindingCategory,
    FindingSeverity,
    KeyPurpose,
    ModelValidationError,
    OperationKind,
    OperationPermission,
    PolicyReasonCode,
    SessionRiskEvent,
    SessionRiskTracker,
    ToxicSequenceStep,
    ToxicToolCombination,
)

_KEY = b"session-risk-test-key-material-32-bytes-minimum"


def _event(
    event_id: str,
    name: str,
    *,
    session_id: str = "session-1",
    operation_id: str | None = None,
    tags: frozenset[str] = frozenset(),
) -> SessionRiskEvent:
    return SessionRiskEvent(
        event_id=event_id,
        session_id=session_id,
        operation_id=operation_id or f"operation-{event_id}",
        operation_kind=OperationKind.CALL_TOOL,
        operation_name=name,
        tags=tags,
    )


def _rule(
    *,
    rule_id: str = "read-then-send",
    window: int = 3,
    decision: DecisionOutcome = DecisionOutcome.REQUIRE_APPROVAL,
    attenuation: CapabilityAttenuation | None = None,
) -> ToxicToolCombination:
    return ToxicToolCombination(
        rule_id=rule_id,
        sequence=(
            ToxicSequenceStep(operation_name="read_secret"),
            ToxicSequenceStep(operation_name="send_external"),
        ),
        max_event_window=window,
        decision=decision,
        attenuation=attenuation,
    )


def _finding(operation_id: str, *, finding_id: str = "finding-1") -> Finding:
    return Finding(
        finding_id=finding_id,
        operation_id=operation_id,
        detector_id="test.detector",
        detector_version="1",
        category=FindingCategory.INDIRECT_PROMPT_INJECTION,
        severity=FindingSeverity.HIGH,
    )


def test_ordered_sequence_creates_finding_with_contributing_event_ids() -> None:
    tracker = SessionRiskTracker(max_events_per_session=5, rules=(_rule(),))

    first = tracker.record_event(_event("event-1", "read_secret"))
    matched = tracker.record_event(_event("event-2", "send_external"))

    assert first.findings == ()
    assert first.decision is None
    assert len(matched.findings) == 1
    finding = matched.findings[0]
    assert finding.category is FindingCategory.TOXIC_TOOL_COMBINATION
    assert finding.operation_id == "operation-event-2"
    assert finding.contributing_event_ids == ("event-1", "event-2")
    assert tracker.findings("session-1", operation_id="operation-event-2") == (finding,)
    assert matched.decision is not None
    assert matched.decision.outcome is DecisionOutcome.REQUIRE_APPROVAL
    assert matched.decision.reason_code is PolicyReasonCode.TOXIC_TOOL_COMBINATION
    assert matched.decision.rule_ids == ("read-then-send",)


def test_reverse_or_incomplete_sequences_do_not_match() -> None:
    tracker = SessionRiskTracker(max_events_per_session=6, rules=(_rule(window=4),))

    assert tracker.record_event(_event("event-1", "send_external")).decision is None
    assert tracker.record_event(_event("event-2", "read_secret")).decision is None
    assert tracker.record_event(_event("event-3", "unrelated_tool")).decision is None

    assert tracker.findings("session-1") == ()


def test_sequence_match_is_limited_to_the_configured_event_window() -> None:
    tracker = SessionRiskTracker(max_events_per_session=6, rules=(_rule(window=3),))

    tracker.record_event(_event("event-1", "read_secret"))
    tracker.record_event(_event("event-2", "unrelated_one"))
    tracker.record_event(_event("event-3", "unrelated_two"))
    outside = tracker.record_event(_event("event-4", "send_external"))
    tracker.record_event(_event("event-5", "read_secret"))
    inside = tracker.record_event(_event("event-6", "send_external"))

    assert outside.decision is None
    assert inside.decision is not None
    assert inside.findings[0].contributing_event_ids == ("event-5", "event-6")


def test_sessions_are_isolated_during_sequence_evaluation() -> None:
    tracker = SessionRiskTracker(max_events_per_session=4, rules=(_rule(),))

    tracker.record_event(_event("event-a", "read_secret", session_id="session-a"))
    cross_session = tracker.record_event(
        _event("event-b", "send_external", session_id="session-b")
    )
    same_session = tracker.record_event(
        _event("event-c", "send_external", session_id="session-a")
    )

    assert cross_session.decision is None
    assert tracker.findings("session-b") == ()
    assert same_session.decision is not None
    assert same_session.findings[0].contributing_event_ids == ("event-a", "event-c")
    assert [event.event_id for event in tracker.events("session-a")] == [
        "event-a",
        "event-c",
    ]
    assert [event.event_id for event in tracker.events("session-b")] == ["event-b"]


def test_event_and_associated_finding_retention_is_bounded() -> None:
    tracker = SessionRiskTracker(max_events_per_session=2)
    first = _event("event-1", "read_secret")

    tracker.record_event(first, findings=(_finding(first.operation_id),))
    tracker.record_event(_event("event-2", "middle"))
    tracker.record_event(_event("event-3", "latest"))

    assert [event.event_id for event in tracker.events("session-1")] == [
        "event-2",
        "event-3",
    ]
    assert tracker.findings("session-1") == ()


def test_detector_findings_update_session_risk_and_keyed_digest() -> None:
    tracker = SessionRiskTracker(max_events_per_session=4)
    event = _event("event-1", "read_document")
    empty_digest = tracker.session_risk_digest("session-1", key=_KEY)

    tracker.record_event(event)
    event_digest = tracker.session_risk_digest("session-1", key=_KEY)
    tracker.associate_findings(
        "session-1",
        "event-1",
        (_finding(event.operation_id),),
    )
    finding_digest = tracker.session_risk_digest("session-1", key=_KEY)

    assert empty_digest.purpose is KeyPurpose.SESSION_RISK
    assert len(empty_digest.digest) == 64
    assert len({empty_digest.digest, event_digest.digest, finding_digest.digest}) == 3
    assert FindingCategory.INDIRECT_PROMPT_INJECTION.value in tracker.risk_tags(
        "session-1"
    )
    assert "severity:high" in tracker.risk_tags("session-1")
    assert tracker.findings("session-1") == (_finding(event.operation_id),)


def test_matched_sequence_applies_monotonic_capability_attenuation() -> None:
    read = OperationPermission(OperationKind.CALL_TOOL, "read_secret")
    send = OperationPermission(OperationKind.CALL_TOOL, "send_external")
    attenuation = CapabilityAttenuation(
        grant_id="sequence-child",
        operations=frozenset({read}),
        call_budget=CallBudget(1),
    )
    tracker = SessionRiskTracker(
        max_events_per_session=4,
        rules=(_rule(attenuation=attenuation),),
    )
    tracker.record_event(_event("event-1", "read_secret"))
    evaluation = tracker.record_event(_event("event-2", "send_external"))
    root = CapabilityGrant(
        grant_id="root",
        operations=frozenset({read, send}),
        constraints=ArgumentConstraints(properties={}, allow_extra=True),
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        call_budget=CallBudget(4),
    )

    child = evaluation.attenuate(CapabilityManager(), root)

    assert evaluation.attenuations == (attenuation,)
    assert child.parent_grant_id == "root"
    assert child.operations == frozenset({read})
    assert child.call_budget == CallBudget(1)


def test_deny_wins_when_multiple_toxic_rules_match_the_same_events() -> None:
    tracker = SessionRiskTracker(
        max_events_per_session=4,
        rules=(
            _rule(rule_id="approval-rule"),
            _rule(rule_id="deny-rule", decision=DecisionOutcome.DENY),
        ),
        policy_version="policy-risk-7",
    )
    tracker.record_event(_event("event-1", "read_secret"))

    evaluation = tracker.record_event(_event("event-2", "send_external"))

    assert len(evaluation.findings) == 2
    assert evaluation.decision is not None
    assert evaluation.decision.outcome is DecisionOutcome.DENY
    assert evaluation.decision.policy_version == "policy-risk-7"
    assert evaluation.decision.rule_ids == ("approval-rule", "deny-rule")


def test_only_recorded_events_can_contribute_to_a_sequence_finding() -> None:
    tracker = SessionRiskTracker(max_events_per_session=4, rules=(_rule(),))

    result = tracker.record_event(
        _event(
            "event-1",
            "send_external",
            tags=frozenset({"agent-mentioned-read_secret"}),
        )
    )

    assert result.decision is None
    assert result.findings == ()


def test_finding_must_belong_to_the_originating_operation() -> None:
    tracker = SessionRiskTracker(max_events_per_session=2)
    event = _event("event-1", "read_document")

    with pytest.raises(ModelValidationError, match="operation does not match"):
        tracker.record_event(event, findings=(_finding("another-operation"),))
