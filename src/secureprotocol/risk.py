"""Bounded Session risk state and observed toxic-operation sequences."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Iterable, Sequence
from uuid import uuid4

from .capability import (
    CapabilityAttenuation,
    CapabilityGrant,
    CapabilityManager,
)
from .errors import ModelValidationError
from .models import Finding, FindingCategory, FindingSeverity, OperationKind
from .payload import KeyedDigest, compute_keyed_digest, compute_provider_keyed_digest
from .policy import Decision, DecisionOutcome, PolicyReasonCode
from .providers import KeyPurpose, SecurityProviderAccess

_DETECTOR_ID = "secureprotocol.session-risk"


def _non_empty(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelValidationError(f"{field_name} must be a non-empty string")
    if "\x00" in value:
        raise ModelValidationError(f"{field_name} must not contain a NUL byte")
    return value


def _positive_integer(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ModelValidationError(f"{field_name} must be a positive integer")
    return value


def _string_set(value: object, field_name: str) -> frozenset[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (set, frozenset, list, tuple)):
        raise ModelValidationError(f"{field_name} must be a collection")
    return frozenset(_non_empty(item, field_name) for item in value)


@dataclass(frozen=True, slots=True)
class SessionRiskEvent:
    """One observed operation event retained in Session order."""

    event_id: str
    session_id: str
    operation_id: str
    operation_kind: OperationKind
    operation_name: str
    event_type: str = "observed"
    tags: frozenset[str] = field(default_factory=frozenset)
    finding_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in (
            "event_id",
            "session_id",
            "operation_id",
            "operation_name",
            "event_type",
        ):
            object.__setattr__(self, field_name, _non_empty(getattr(self, field_name), field_name))
        try:
            object.__setattr__(self, "operation_kind", OperationKind(self.operation_kind))
        except (TypeError, ValueError) as exc:
            raise ModelValidationError("operation_kind has an unsupported value") from exc
        object.__setattr__(self, "tags", _string_set(self.tags, "tags"))
        if isinstance(self.finding_ids, str) or not isinstance(self.finding_ids, (list, tuple)):
            raise ModelValidationError("finding_ids must be a sequence")
        finding_ids = tuple(_non_empty(value, "finding_ids") for value in self.finding_ids)
        if len(set(finding_ids)) != len(finding_ids):
            raise ModelValidationError("finding_ids must not contain duplicates")
        object.__setattr__(self, "finding_ids", finding_ids)


@dataclass(frozen=True, slots=True)
class ToxicSequenceStep:
    """A trusted matcher for one observed operation in a toxic sequence."""

    operation_kind: OperationKind | None = None
    operation_name: str | None = None
    event_type: str | None = None
    required_tags: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.operation_kind is not None:
            try:
                object.__setattr__(self, "operation_kind", OperationKind(self.operation_kind))
            except (TypeError, ValueError) as exc:
                raise ModelValidationError("operation_kind has an unsupported value") from exc
        if self.operation_name is not None:
            object.__setattr__(
                self, "operation_name", _non_empty(self.operation_name, "operation_name")
            )
        if self.event_type is not None:
            object.__setattr__(self, "event_type", _non_empty(self.event_type, "event_type"))
        object.__setattr__(
            self, "required_tags", _string_set(self.required_tags, "required_tags")
        )
        if (
            self.operation_kind is None
            and self.operation_name is None
            and self.event_type is None
            and not self.required_tags
        ):
            raise ModelValidationError("a toxic sequence step must contain a matcher")

    def matches(self, event: SessionRiskEvent, risk_tags: frozenset[str]) -> bool:
        return (
            (self.operation_kind is None or self.operation_kind is event.operation_kind)
            and (self.operation_name is None or self.operation_name == event.operation_name)
            and (self.event_type is None or self.event_type == event.event_type)
            and self.required_tags.issubset(event.tags | risk_tags)
        )


@dataclass(frozen=True, slots=True)
class ToxicToolCombination:
    """A restrictive rule over an ordered window of observed events."""

    rule_id: str
    sequence: tuple[ToxicSequenceStep, ...]
    max_event_window: int
    decision: DecisionOutcome
    severity: FindingSeverity = FindingSeverity.HIGH
    attenuation: CapabilityAttenuation | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "rule_id", _non_empty(self.rule_id, "rule_id"))
        if isinstance(self.sequence, (str, bytes)) or not isinstance(self.sequence, Sequence):
            raise ModelValidationError("sequence must be a sequence")
        sequence = tuple(self.sequence)
        if not sequence or not all(isinstance(step, ToxicSequenceStep) for step in sequence):
            raise ModelValidationError("sequence must contain ToxicSequenceStep values")
        object.__setattr__(self, "sequence", sequence)
        object.__setattr__(
            self, "max_event_window", _positive_integer(self.max_event_window, "max_event_window")
        )
        if self.max_event_window < len(sequence):
            raise ModelValidationError("max_event_window cannot be shorter than sequence")
        try:
            decision = DecisionOutcome(self.decision)
        except (TypeError, ValueError) as exc:
            raise ModelValidationError("decision has an unsupported value") from exc
        if decision not in {DecisionOutcome.DENY, DecisionOutcome.REQUIRE_APPROVAL}:
            raise ModelValidationError("toxic sequence decision must be restrictive")
        object.__setattr__(self, "decision", decision)
        try:
            object.__setattr__(self, "severity", FindingSeverity(self.severity))
        except (TypeError, ValueError) as exc:
            raise ModelValidationError("severity has an unsupported value") from exc
        if self.attenuation is not None and not isinstance(
            self.attenuation, CapabilityAttenuation
        ):
            raise ModelValidationError("attenuation must be CapabilityAttenuation")


@dataclass(frozen=True, slots=True)
class SessionRiskEvaluation:
    """New sequence findings and the restrictive action for one event."""

    findings: tuple[Finding, ...] = ()
    decision: Decision | None = None
    attenuations: tuple[CapabilityAttenuation, ...] = ()

    def attenuate(
        self,
        manager: CapabilityManager,
        grant: CapabilityGrant,
    ) -> CapabilityGrant:
        """Apply matched rule attenuations in deterministic configuration order."""

        if not isinstance(manager, CapabilityManager) or not isinstance(grant, CapabilityGrant):
            raise ModelValidationError("attenuation requires a capability manager and grant")
        current = grant
        for request in self.attenuations:
            current = manager.attenuate(current, request)
        return current


@dataclass(slots=True)
class _SessionState:
    events: deque[SessionRiskEvent]
    findings: dict[str, Finding]


class SessionRiskTracker:
    """Retain bounded Session-local risk and evaluate observed event sequences."""

    def __init__(
        self,
        *,
        max_events_per_session: int,
        rules: Sequence[ToxicToolCombination] = (),
        policy_version: str = "session-risk-v1",
        detector_version: str = "1",
        max_findings_per_event: int = 32,
    ) -> None:
        self._max_events = _positive_integer(
            max_events_per_session, "max_events_per_session"
        )
        self._max_findings_per_event = _positive_integer(
            max_findings_per_event, "max_findings_per_event"
        )
        if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
            raise ModelValidationError("rules must be a sequence")
        configured_rules = tuple(rules)
        if not all(isinstance(rule, ToxicToolCombination) for rule in configured_rules):
            raise ModelValidationError("rules must contain ToxicToolCombination values")
        if len({rule.rule_id for rule in configured_rules}) != len(configured_rules):
            raise ModelValidationError("toxic rule identifiers must be unique")
        if any(rule.max_event_window > self._max_events for rule in configured_rules):
            raise ModelValidationError("rule window exceeds the retained event bound")
        self._rules = configured_rules
        self._policy_version = _non_empty(policy_version, "policy_version")
        self._detector_version = _non_empty(detector_version, "detector_version")
        self._sessions: dict[str, _SessionState] = {}

    def record_event(
        self,
        event: SessionRiskEvent,
        *,
        findings: Iterable[Finding] = (),
    ) -> SessionRiskEvaluation:
        """Record one observed event and evaluate rules ending at that event."""

        if not isinstance(event, SessionRiskEvent):
            raise ModelValidationError("event must be SessionRiskEvent")
        if event.finding_ids:
            raise ModelValidationError("finding_ids are assigned by SessionRiskTracker")
        supplied_findings = self._validated_findings(event, findings)
        state = self._state(event.session_id)
        if any(existing.event_id == event.event_id for existing in state.events):
            raise ModelValidationError("event identifier is already retained in this Session")
        if any(finding.finding_id in state.findings for finding in supplied_findings):
            raise ModelValidationError("finding identifier is already retained")

        stored = replace(
            event,
            finding_ids=tuple(finding.finding_id for finding in supplied_findings),
        )
        state.events.append(stored)
        for finding in supplied_findings:
            state.findings[finding.finding_id] = finding
        self._evict_excess(state)

        sequence_findings: list[Finding] = []
        matched_rules: list[ToxicToolCombination] = []
        for rule in self._rules:
            contributing_ids = self._match_rule(state, rule)
            if contributing_ids is None:
                continue
            finding = Finding(
                finding_id=f"sequence-{uuid4().hex}",
                operation_id=event.operation_id,
                detector_id=_DETECTOR_ID,
                detector_version=self._detector_version,
                category=FindingCategory.TOXIC_TOOL_COMBINATION,
                severity=rule.severity,
                contributing_event_ids=contributing_ids,
            )
            sequence_findings.append(finding)
            matched_rules.append(rule)
            state.findings[finding.finding_id] = finding

        if sequence_findings:
            latest = state.events[-1]
            state.events[-1] = replace(
                latest,
                finding_ids=latest.finding_ids
                + tuple(finding.finding_id for finding in sequence_findings),
            )

        return SessionRiskEvaluation(
            findings=tuple(sequence_findings),
            decision=self._decision(matched_rules),
            attenuations=tuple(
                rule.attenuation
                for rule in matched_rules
                if rule.attenuation is not None
            ),
        )

    def associate_findings(
        self,
        session_id: str,
        event_id: str,
        findings: Iterable[Finding],
    ) -> None:
        """Associate detector findings with their retained originating event."""

        session_id = _non_empty(session_id, "session_id")
        event_id = _non_empty(event_id, "event_id")
        state = self._sessions.get(session_id)
        if state is None:
            raise ModelValidationError("Session has no retained risk events")
        index = next(
            (index for index, event in enumerate(state.events) if event.event_id == event_id),
            None,
        )
        if index is None:
            raise ModelValidationError("event is not retained in this Session")
        event = state.events[index]
        additions = self._validated_findings(event, findings)
        if len(event.finding_ids) + len(additions) > self._max_findings_per_event:
            raise ModelValidationError("findings exceed the per-event bound")
        if any(finding.finding_id in state.findings for finding in additions):
            raise ModelValidationError("finding identifier is already retained")
        for finding in additions:
            state.findings[finding.finding_id] = finding
        state.events[index] = replace(
            event,
            finding_ids=event.finding_ids
            + tuple(finding.finding_id for finding in additions),
        )

    def events(self, session_id: str) -> tuple[SessionRiskEvent, ...]:
        """Return the retained events for one Session in observed order."""

        state = self._sessions.get(_non_empty(session_id, "session_id"))
        return () if state is None else tuple(state.events)

    def findings(
        self,
        session_id: str,
        *,
        operation_id: str | None = None,
    ) -> tuple[Finding, ...]:
        """Return retained findings associated with one Session or operation."""

        state = self._sessions.get(_non_empty(session_id, "session_id"))
        if state is None:
            return ()
        values = tuple(state.findings.values())
        if operation_id is None:
            return values
        operation_id = _non_empty(operation_id, "operation_id")
        return tuple(value for value in values if value.operation_id == operation_id)

    def risk_tags(self, session_id: str) -> frozenset[str]:
        """Return trusted tags derived only from retained observed state."""

        state = self._sessions.get(_non_empty(session_id, "session_id"))
        if state is None:
            return frozenset()
        tags = {tag for event in state.events for tag in event.tags}
        for finding in state.findings.values():
            tags.add(finding.category.value)
            tags.add(f"severity:{finding.severity.value}")
        return frozenset(tags)

    def session_risk_digest(self, session_id: str, *, key: bytes) -> KeyedDigest:
        """Compute a keyed digest over the bounded, ordered Session risk state."""

        return compute_keyed_digest(
            self._digest_value(session_id),
            key=key,
            purpose=KeyPurpose.SESSION_RISK,
        )

    async def provider_session_risk_digest(
        self,
        session_id: str,
        *,
        providers: SecurityProviderAccess,
    ) -> KeyedDigest:
        """Compute a Session risk digest using application-supplied key material."""

        return await compute_provider_keyed_digest(
            self._digest_value(session_id),
            purpose=KeyPurpose.SESSION_RISK,
            providers=providers,
        )

    def _state(self, session_id: str) -> _SessionState:
        state = self._sessions.get(session_id)
        if state is None:
            state = _SessionState(events=deque(), findings={})
            self._sessions[session_id] = state
        return state

    def _validated_findings(
        self,
        event: SessionRiskEvent,
        findings: Iterable[Finding],
    ) -> tuple[Finding, ...]:
        if isinstance(findings, (str, bytes)):
            raise ModelValidationError("findings must be an iterable of Finding values")
        try:
            values = tuple(findings)
        except TypeError as exc:
            raise ModelValidationError("findings must be an iterable of Finding values") from exc
        if len(values) > self._max_findings_per_event:
            raise ModelValidationError("findings exceed the per-event bound")
        if not all(isinstance(finding, Finding) for finding in values):
            raise ModelValidationError("findings must contain Finding values")
        if any(finding.operation_id != event.operation_id for finding in values):
            raise ModelValidationError("finding operation does not match the event")
        identifiers = [finding.finding_id for finding in values]
        if len(set(identifiers)) != len(identifiers):
            raise ModelValidationError("finding identifiers must be unique")
        return values

    def _evict_excess(self, state: _SessionState) -> None:
        while len(state.events) > self._max_events:
            removed = state.events.popleft()
            for finding_id in removed.finding_ids:
                state.findings.pop(finding_id, None)

    def _match_rule(
        self,
        state: _SessionState,
        rule: ToxicToolCombination,
    ) -> tuple[str, ...] | None:
        candidates = tuple(state.events)[-rule.max_event_window :]
        if len(candidates) < len(rule.sequence):
            return None
        final_event = candidates[-1]
        if not rule.sequence[-1].matches(
            final_event, self._event_risk_tags(state, final_event)
        ):
            return None

        indexes = [len(candidates) - 1]
        cursor = len(candidates) - 2
        for step in reversed(rule.sequence[:-1]):
            while cursor >= 0:
                candidate = candidates[cursor]
                if step.matches(candidate, self._event_risk_tags(state, candidate)):
                    indexes.append(cursor)
                    cursor -= 1
                    break
                cursor -= 1
            else:
                return None
        return tuple(candidates[index].event_id for index in reversed(indexes))

    @staticmethod
    def _event_risk_tags(
        state: _SessionState,
        event: SessionRiskEvent,
    ) -> frozenset[str]:
        tags: set[str] = set()
        for finding_id in event.finding_ids:
            finding = state.findings.get(finding_id)
            if finding is not None:
                tags.add(finding.category.value)
                tags.add(f"severity:{finding.severity.value}")
        return frozenset(tags)

    def _decision(
        self,
        matched_rules: Sequence[ToxicToolCombination],
    ) -> Decision | None:
        if not matched_rules:
            return None
        outcome = (
            DecisionOutcome.DENY
            if any(rule.decision is DecisionOutcome.DENY for rule in matched_rules)
            else DecisionOutcome.REQUIRE_APPROVAL
        )
        return Decision(
            outcome=outcome,
            reason_code=PolicyReasonCode.TOXIC_TOOL_COMBINATION,
            policy_version=self._policy_version,
            rule_ids=tuple(sorted(rule.rule_id for rule in matched_rules)),
        )

    def _digest_value(self, session_id: str) -> dict[str, object]:
        session_id = _non_empty(session_id, "session_id")
        state = self._sessions.get(session_id)
        events = () if state is None else tuple(state.events)
        findings = {} if state is None else state.findings
        return {
            "session_id": session_id,
            "events": [
                {
                    "event_id": event.event_id,
                    "operation_id": event.operation_id,
                    "operation_kind": event.operation_kind.value,
                    "operation_name": event.operation_name,
                    "event_type": event.event_type,
                    "tags": sorted(event.tags),
                    "findings": [
                        findings[finding_id].to_dict()
                        for finding_id in event.finding_ids
                        if finding_id in findings
                    ],
                }
                for event in events
            ],
        }


__all__ = [
    "SessionRiskEvaluation",
    "SessionRiskEvent",
    "SessionRiskTracker",
    "ToxicSequenceStep",
    "ToxicToolCombination",
]
