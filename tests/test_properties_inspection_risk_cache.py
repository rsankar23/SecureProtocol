"""Property tests for bounded inspection, sequence risk, and cache isolation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Mapping

import anyio
from hypothesis import given, settings, strategies as st

from secureprotocol import (
    BoundedSessionCache,
    DecisionOutcome,
    DetectorBinding,
    FakeModelBackedDetector,
    FindingCategory,
    OperationKind,
    OversizedPayloadPolicy,
    PayloadBounds,
    SessionCacheKey,
    SessionRiskEvent,
    SessionRiskTracker,
    ToxicSequenceStep,
    ToxicToolCombination,
)
from secureprotocol.inspection import InspectionPipeline, InspectionReport

_RISK_KEY = b"property-6-session-risk-key-material-32-bytes"
_UNICODE_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",)),
    max_size=40,
)
_PAYLOAD_SCALARS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(2**31), max_value=2**31 - 1),
    _UNICODE_TEXT,
    st.binary(max_size=40),
)
_PAYLOADS = st.recursive(
    _PAYLOAD_SCALARS,
    lambda children: st.one_of(
        st.lists(children, max_size=5),
        st.dictionaries(_UNICODE_TEXT, children, max_size=5),
    ),
    max_leaves=25,
)


def _binding(detector: FakeModelBackedDetector) -> DetectorBinding:
    return DetectorBinding(
        detector=detector,
        detector_id=detector.detector_id,
        version=detector.version,
        required=True,
        timeout_seconds=1,
    )


def _inspect(
    pipeline: InspectionPipeline,
    payload: Any,
    bounds: PayloadBounds,
    policy: OversizedPayloadPolicy,
) -> InspectionReport:
    async def run() -> InspectionReport:
        return await pipeline.inspect(
            payload,
            operation_id="property-operation",
            bounds=bounds,
            oversized_policy=policy,
        )

    return anyio.run(run)


def _retained_depth(value: Any, depth: int = 0) -> int:
    if isinstance(value, Mapping):
        return max(
            ([_retained_depth(child, depth + 1) for child in value.values()] or [depth])
        )
    if isinstance(value, tuple):
        return max(([_retained_depth(child, depth + 1) for child in value] or [depth]))
    return depth


def _assert_deeply_immutable(value: Any) -> None:
    if isinstance(value, Mapping):
        assert isinstance(value, MappingProxyType)
        for child in value.values():
            _assert_deeply_immutable(child)
    elif isinstance(value, tuple):
        for child in value:
            _assert_deeply_immutable(child)


@given(
    payload=_PAYLOADS,
    max_depth=st.integers(min_value=0, max_value=5),
    max_items=st.integers(min_value=0, max_value=30),
    max_bytes=st.integers(min_value=4, max_value=512),
)
@settings(max_examples=100, deadline=None)
def test_property_4_inspection_is_bounded_and_non_mutating(
    payload: Any,
    max_depth: int,
    max_items: int,
    max_bytes: int,
) -> None:
    """**Validates: Requirements 4.1, 4.7**"""

    original = deepcopy(payload)
    detector = FakeModelBackedDetector()
    pipeline = InspectionPipeline((_binding(detector),), detector_concurrency_limit=1)
    bounds = PayloadBounds(
        max_depth=max_depth,
        max_items=max_items,
        max_bytes=max_bytes,
    )

    report = _inspect(
        pipeline,
        payload,
        bounds,
        OversizedPayloadPolicy.TRUNCATE,
    )

    assert payload == original
    assert detector.inspected_payloads == [report.view]
    detector_view = detector.inspected_payloads[0]
    assert detector_view.canonical_size_bytes <= max_bytes
    assert detector_view.retained_items <= max_items
    assert _retained_depth(detector_view.value) <= max_depth
    _assert_deeply_immutable(detector_view.value)


@given(
    max_bytes=st.integers(min_value=4, max_value=96),
    excess=st.integers(min_value=1, max_value=96),
    policy=st.sampled_from(tuple(OversizedPayloadPolicy)),
)
@settings(max_examples=100, deadline=None)
def test_property_5_oversized_payload_behavior_is_explicit(
    max_bytes: int,
    excess: int,
    policy: OversizedPayloadPolicy,
) -> None:
    """**Validates: Requirements 4.9**"""

    payload = {"content": "x" * (max_bytes + excess)}
    detector = FakeModelBackedDetector()
    pipeline = InspectionPipeline((_binding(detector),), detector_concurrency_limit=1)

    report = _inspect(
        pipeline,
        payload,
        PayloadBounds(max_depth=3, max_items=8, max_bytes=max_bytes),
        policy,
    )

    assert report.truncated is True
    if policy is OversizedPayloadPolicy.DENY:
        assert report.blocked is True
        assert report.approval_required is False
        assert detector.inspected_payloads == []
    elif policy is OversizedPayloadPolicy.REQUIRE_APPROVAL:
        assert report.blocked is False
        assert report.approval_required is True
        assert detector.inspected_payloads == []
    else:
        assert report.blocked is False
        assert report.approval_required is False
        assert detector.inspected_payloads == [report.view]
        assert report.view.canonical_size_bytes <= max_bytes


@given(
    token=st.integers(min_value=0, max_value=10**9),
    step_count=st.integers(min_value=2, max_value=5),
    decision=st.sampled_from(
        (DecisionOutcome.DENY, DecisionOutcome.REQUIRE_APPROVAL)
    ),
    data=st.data(),
)
@settings(max_examples=100, deadline=None)
def test_property_6_sequence_risk_is_restrictive_and_stales_approval(
    token: int,
    step_count: int,
    decision: DecisionOutcome,
    data: st.DataObject,
) -> None:
    """**Validates: Requirements 5.1, 5.2, 5.5**"""

    step_names = tuple(f"step-{token}-{index}" for index in range(step_count))
    gap_sizes = data.draw(
        st.lists(
            st.integers(min_value=0, max_value=2),
            min_size=step_count - 1,
            max_size=step_count - 1,
        ),
        label="unrelated events between toxic sequence steps",
    )
    event_names: list[str] = []
    expected_contributors: list[str] = []
    for index, step_name in enumerate(step_names):
        event_names.append(step_name)
        expected_contributors.append(f"event-{len(event_names) - 1}")
        if index < len(gap_sizes):
            event_names.extend(
                f"unrelated-{token}-{index}-{noise_index}"
                for noise_index in range(gap_sizes[index])
            )

    rule = ToxicToolCombination(
        rule_id=f"toxic-rule-{token}",
        sequence=tuple(
            ToxicSequenceStep(operation_name=step_name)
            for step_name in step_names
        ),
        max_event_window=len(event_names),
        decision=decision,
    )
    tracker = SessionRiskTracker(
        max_events_per_session=len(event_names),
        rules=(rule,),
    )
    events = tuple(
        SessionRiskEvent(
            event_id=f"event-{index}",
            session_id="property-session",
            operation_id=f"operation-{index}",
            operation_kind=OperationKind.CALL_TOOL,
            operation_name=operation_name,
        )
        for index, operation_name in enumerate(event_names)
    )

    for event in events[:-1]:
        tracker.record_event(event)
    approval_bound_risk_digest = tracker.session_risk_digest(
        "property-session",
        key=_RISK_KEY,
    )

    evaluation = tracker.record_event(events[-1])
    current_risk_digest = tracker.session_risk_digest(
        "property-session",
        key=_RISK_KEY,
    )

    assert len(evaluation.findings) == 1
    assert evaluation.findings[0].category is FindingCategory.TOXIC_TOOL_COMBINATION
    assert evaluation.findings[0].contributing_event_ids == tuple(
        expected_contributors
    )
    assert evaluation.decision is not None
    assert evaluation.decision.outcome is decision
    assert evaluation.decision.outcome in {
        DecisionOutcome.DENY,
        DecisionOutcome.REQUIRE_APPROVAL,
    }
    # An approval bound to the earlier digest cannot pass a fresh digest comparison.
    assert approval_bound_risk_digest != current_risk_digest


@given(
    server=st.integers(min_value=0, max_value=10**9),
    content=st.integers(min_value=0, max_value=10**9),
    detector=st.integers(min_value=0, max_value=10**9),
    policy=st.integers(min_value=0, max_value=10**9),
    snapshot=st.integers(min_value=0, max_value=10**9),
    changed_field=st.sampled_from(
        (
            "server_identity",
            "content_digest",
            "detector_version",
            "policy_version",
            "configuration_snapshot_version",
        )
    ),
    session=st.integers(min_value=0, max_value=10**9),
)
@settings(max_examples=100, deadline=None)
def test_property_25_cache_keys_prevent_stale_or_cross_session_sensitive_reuse(
    server: int,
    content: int,
    detector: int,
    policy: int,
    snapshot: int,
    changed_field: str,
    session: int,
) -> None:
    """**Validates: Requirements 17.11, 17.13**"""

    key = SessionCacheKey(
        server_identity=f"server-{server}",
        content_digest=f"content-{content}",
        detector_version=f"detector-{detector}",
        policy_version=f"policy-{policy}",
        configuration_snapshot_version=f"snapshot-{snapshot}",
    )
    changed_key = replace(
        key,
        **{changed_field: f"{getattr(key, changed_field)}-changed"},
    )
    owner_session = f"session-{session}"
    other_session = f"{owner_session}-other"
    cache = BoundedSessionCache[str](max_entries=4)

    cache.put(key, "sensitive-result", sensitive=True, session_id=owner_session)

    assert changed_key != key
    assert (
        cache.get(changed_key, sensitive=True, session_id=owner_session) is None
    )
    assert cache.get(key, sensitive=True, session_id=other_session) is None
    assert cache.get(key) is None
    assert (
        cache.get(key, sensitive=True, session_id=owner_session)
        == "sensitive-result"
    )
