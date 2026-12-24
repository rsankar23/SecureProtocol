"""Tests for keyed Audit_Event chain digests and integrity anchors."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from hypothesis import given, settings, strategies as st

from secureprotocol import (
    AUDIT_CHAIN_GENESIS_DIGEST,
    AuditChainHead,
    AuditEvent,
    AuditEventType,
    AuditIntegrityAnchor,
    AuditIntegrityChain,
    AuditIntegrityError,
    AuditIntegrityFailureReason,
    ErrorCode,
    KeyPurpose,
    KeyUnavailableError,
    ModelValidationError,
    SecurityProviderAccess,
    compute_audit_event_digest,
    create_audit_integrity_anchor,
    seal_audit_event,
    verify_audit_chain,
    verify_audit_integrity_anchor,
)

_KEY = b"audit-integrity-key-material-0001"
_OTHER_KEY = b"audit-integrity-key-material-0002"
_BASE_TIME = datetime(2025, 3, 4, 5, 6, 7, tzinfo=timezone.utc)


class StaticKeyProvider:
    def __init__(self, key: bytes) -> None:
        self._key = key
        self.requests: list[KeyPurpose] = []

    async def get_key(self, purpose: KeyPurpose) -> bytes:
        self.requests.append(purpose)
        return self._key


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _event(index: int) -> AuditEvent:
    return AuditEvent(
        event_id=f"event-{index}",
        session_id="session-1",
        transaction_id="transaction-1",
        operation_id=f"operation-{index}",
        timestamp=_BASE_TIME + timedelta(seconds=index),
        event_type=AuditEventType.DECISION,
        reason_code="policy_allow",
        metadata={"index": index, "tags": ["a", "b"]},
    )


def _chain(count: int, *, key: bytes = _KEY) -> list[AuditEvent]:
    events: list[AuditEvent] = []
    head = AuditChainHead.genesis()
    for index in range(1, count + 1):
        sealed = seal_audit_event(_event(index), key=key, previous=head)
        events.append(sealed)
        head = AuditChainHead.from_event(sealed)
    return events


def _assert_failure(
    excinfo: pytest.ExceptionInfo[AuditIntegrityError],
    reason: AuditIntegrityFailureReason,
    sequence: int,
) -> None:
    error = excinfo.value
    assert error.code is ErrorCode.AUDIT_INTEGRITY_FAILED
    assert error.reason == reason
    assert error.sequence == sequence
    assert _KEY.decode() not in str(error)
    assert _KEY.decode() not in repr(error.to_dict())


def test_sealed_chain_links_each_event_to_its_predecessor_and_verifies() -> None:
    events = _chain(4)

    assert [event.sequence for event in events] == [1, 2, 3, 4]
    assert events[0].previous_digest == AUDIT_CHAIN_GENESIS_DIGEST
    for previous, current in zip(events, events[1:]):
        assert current.previous_digest == previous.current_digest
    assert len({event.current_digest for event in events}) == 4
    assert events[2].current_digest == compute_audit_event_digest(
        _event(3), sequence=3, previous_digest=events[1].current_digest, key=_KEY
    )

    head = verify_audit_chain(events, key=_KEY, expected_head=AuditChainHead.from_event(events[-1]))
    assert head == AuditChainHead(sequence=4, digest=events[-1].current_digest)


def test_chain_survives_serialization_round_trip() -> None:
    events = [AuditEvent.from_dict(event.to_dict()) for event in _chain(3)]

    assert verify_audit_chain(events, key=_KEY).sequence == 3


def test_empty_chain_verifies_to_genesis() -> None:
    assert verify_audit_chain([], key=_KEY) == AuditChainHead.genesis()


def test_sealing_is_deterministic_and_rejects_already_sealed_events() -> None:
    first = seal_audit_event(_event(1), key=_KEY)
    assert seal_audit_event(_event(1), key=_KEY) == first

    with pytest.raises(ModelValidationError):
        seal_audit_event(first, key=_KEY)


# Removing the final event is a tail truncation; see the expected-head tests.
@pytest.mark.parametrize("removed_index", [0, 2, 3])
def test_deleted_event_is_detected(removed_index: int) -> None:
    events = _chain(5)
    del events[removed_index]

    with pytest.raises(AuditIntegrityError) as excinfo:
        verify_audit_chain(events, key=_KEY)

    _assert_failure(excinfo, AuditIntegrityFailureReason.SEQUENCE_MISMATCH, removed_index + 1)


def test_deleted_event_with_renumbered_successors_is_detected() -> None:
    events = _chain(4)
    del events[1]
    renumbered = [events[0]] + [
        replace(event, sequence=event.sequence - 1) for event in events[1:]
    ]

    with pytest.raises(AuditIntegrityError) as excinfo:
        verify_audit_chain(renumbered, key=_KEY)

    _assert_failure(excinfo, AuditIntegrityFailureReason.PREVIOUS_DIGEST_MISMATCH, 2)


def test_inserted_event_is_detected() -> None:
    events = _chain(3)
    forged_head = AuditChainHead.from_event(events[0])
    forged = seal_audit_event(_event(99), key=_OTHER_KEY, previous=forged_head)
    events.insert(1, forged)

    with pytest.raises(AuditIntegrityError) as excinfo:
        verify_audit_chain(events, key=_KEY)

    _assert_failure(excinfo, AuditIntegrityFailureReason.DIGEST_MISMATCH, 2)


def test_duplicated_event_is_detected() -> None:
    events = _chain(3)
    events.insert(2, events[1])

    with pytest.raises(AuditIntegrityError) as excinfo:
        verify_audit_chain(events, key=_KEY)

    _assert_failure(excinfo, AuditIntegrityFailureReason.SEQUENCE_MISMATCH, 3)


@pytest.mark.parametrize(
    "changes",
    [
        {"metadata": {"index": 2, "tags": ["a"]}},
        {"reason_code": "policy_deny"},
        {"event_type": AuditEventType.DISPATCH},
        {"timestamp": _BASE_TIME},
        {"session_id": "session-2"},
        {"transaction_id": None},
        {"payload_digest": "ab" * 32},
        {"current_digest": "cd" * 32},
    ],
)
def test_mutated_event_is_detected(changes: dict[str, object]) -> None:
    events = _chain(3)
    events[1] = replace(events[1], **changes)

    with pytest.raises(AuditIntegrityError) as excinfo:
        verify_audit_chain(events, key=_KEY)

    _assert_failure(excinfo, AuditIntegrityFailureReason.DIGEST_MISMATCH, 2)


def test_mutated_previous_digest_is_detected() -> None:
    events = _chain(3)
    events[2] = replace(events[2], previous_digest="ef" * 32)

    with pytest.raises(AuditIntegrityError) as excinfo:
        verify_audit_chain(events, key=_KEY)

    _assert_failure(excinfo, AuditIntegrityFailureReason.PREVIOUS_DIGEST_MISMATCH, 3)


def test_reordered_events_are_detected() -> None:
    events = _chain(4)
    events[1], events[2] = events[2], events[1]

    with pytest.raises(AuditIntegrityError) as excinfo:
        verify_audit_chain(events, key=_KEY)

    _assert_failure(excinfo, AuditIntegrityFailureReason.SEQUENCE_MISMATCH, 2)


def test_unsealed_event_is_detected() -> None:
    events = _chain(2)
    events.append(_event(3))

    with pytest.raises(AuditIntegrityError) as excinfo:
        verify_audit_chain(events, key=_KEY)

    _assert_failure(excinfo, AuditIntegrityFailureReason.UNSEALED_EVENT, 3)


def test_wrong_key_fails_verification() -> None:
    events = _chain(3)

    with pytest.raises(AuditIntegrityError) as excinfo:
        verify_audit_chain(events, key=_OTHER_KEY)

    _assert_failure(excinfo, AuditIntegrityFailureReason.DIGEST_MISMATCH, 1)


@pytest.mark.parametrize("key", [b"", b"short-key", "x" * 40, None])
def test_missing_or_invalid_raw_key_fails_closed(key: object) -> None:
    events = _chain(1)

    with pytest.raises(KeyUnavailableError) as verify_error:
        verify_audit_chain(events, key=key)  # type: ignore[arg-type]
    with pytest.raises(KeyUnavailableError):
        seal_audit_event(_event(1), key=key)  # type: ignore[arg-type]
    with pytest.raises(KeyUnavailableError):
        create_audit_integrity_anchor(AuditChainHead.genesis(), key=key)  # type: ignore[arg-type]

    assert verify_error.value.code is ErrorCode.KEY_UNAVAILABLE


def test_truncated_tail_is_detected_against_expected_head() -> None:
    events = _chain(5)
    expected = AuditChainHead.from_event(events[-1])

    with pytest.raises(AuditIntegrityError) as excinfo:
        verify_audit_chain(events[:3], key=_KEY, expected_head=expected)
    _assert_failure(excinfo, AuditIntegrityFailureReason.TRUNCATED_TAIL, 4)

    with pytest.raises(AuditIntegrityError) as empty_info:
        verify_audit_chain([], key=_KEY, expected_head=expected)
    _assert_failure(empty_info, AuditIntegrityFailureReason.TRUNCATED_TAIL, 1)

    # Without an expected head, a truncated prefix is still internally consistent.
    assert verify_audit_chain(events[:3], key=_KEY).sequence == 3


def test_truncated_tail_is_detected_against_expected_anchor() -> None:
    events = _chain(4)
    anchor = create_audit_integrity_anchor(AuditChainHead.from_event(events[-1]), key=_KEY)

    with pytest.raises(AuditIntegrityError) as excinfo:
        verify_audit_chain(events[:2], key=_KEY, expected_head=anchor)

    _assert_failure(excinfo, AuditIntegrityFailureReason.TRUNCATED_TAIL, 3)


def test_divergent_head_is_detected() -> None:
    events = _chain(3)
    expected = AuditChainHead(sequence=3, digest="12" * 32)

    with pytest.raises(AuditIntegrityError) as excinfo:
        verify_audit_chain(events, key=_KEY, expected_head=expected)

    _assert_failure(excinfo, AuditIntegrityFailureReason.HEAD_MISMATCH, 3)


def test_verification_resumes_from_anchor_after_prefix_removal() -> None:
    events = _chain(6)
    anchor = create_audit_integrity_anchor(AuditChainHead.from_event(events[2]), key=_KEY)
    restored = AuditIntegrityAnchor.from_dict(anchor.to_dict())

    verify_audit_integrity_anchor(restored, key=_KEY)
    head = verify_audit_chain(
        events[3:],
        key=_KEY,
        start=restored,
        expected_head=AuditChainHead.from_event(events[-1]),
    )
    assert head.sequence == 6

    # Removing an event immediately after the anchor is still detected.
    with pytest.raises(AuditIntegrityError) as excinfo:
        verify_audit_chain(events[4:], key=_KEY, start=restored)
    _assert_failure(excinfo, AuditIntegrityFailureReason.SEQUENCE_MISMATCH, 4)


@pytest.mark.parametrize(
    "changes",
    [{"sequence": 4}, {"digest": "34" * 32}, {"anchor_digest": "56" * 32}],
)
def test_tampered_anchor_is_rejected(changes: dict[str, object]) -> None:
    events = _chain(5)
    anchor = create_audit_integrity_anchor(AuditChainHead.from_event(events[2]), key=_KEY)
    tampered = replace(anchor, **changes)

    with pytest.raises(AuditIntegrityError) as direct:
        verify_audit_integrity_anchor(tampered, key=_KEY)
    assert direct.value.reason == AuditIntegrityFailureReason.ANCHOR_INVALID

    with pytest.raises(AuditIntegrityError) as excinfo:
        verify_audit_chain(events[3:], key=_KEY, start=tampered)
    assert excinfo.value.reason == AuditIntegrityFailureReason.ANCHOR_INVALID


def test_anchor_created_with_wrong_key_is_rejected() -> None:
    events = _chain(3)
    forged = create_audit_integrity_anchor(AuditChainHead.from_event(events[0]), key=_OTHER_KEY)

    with pytest.raises(AuditIntegrityError) as excinfo:
        verify_audit_chain(events[1:], key=_KEY, start=forged)

    _assert_failure(excinfo, AuditIntegrityFailureReason.ANCHOR_INVALID, 1)


def test_chain_models_reject_malformed_positions() -> None:
    with pytest.raises(ModelValidationError):
        AuditChainHead(sequence=-1, digest=AUDIT_CHAIN_GENESIS_DIGEST)
    with pytest.raises(ModelValidationError):
        AuditChainHead(sequence=True, digest=AUDIT_CHAIN_GENESIS_DIGEST)  # type: ignore[arg-type]
    with pytest.raises(ModelValidationError):
        AuditChainHead(sequence=1, digest="AB" * 32)
    with pytest.raises(ModelValidationError):
        AuditIntegrityAnchor.from_dict({"sequence": 1, "digest": "ab" * 32})
    with pytest.raises(ModelValidationError):
        AuditChainHead.from_event(_event(1))


@pytest.mark.anyio
async def test_provider_backed_chain_seals_and_verifies_without_retaining_key() -> None:
    provider = StaticKeyProvider(_KEY)
    chain = AuditIntegrityChain(SecurityProviderAccess(key_provider=provider))

    first = await chain.seal(_event(1))
    second = await chain.seal(_event(2), previous=AuditChainHead.from_event(first))
    anchor = await chain.create_anchor(AuditChainHead.from_event(first))
    await chain.verify_anchor(anchor)
    head = await chain.verify([second], start=anchor)

    assert head == AuditChainHead.from_event(second)
    assert verify_audit_chain([first, second], key=_KEY) == head
    assert set(provider.requests) == {KeyPurpose.AUDIT_INTEGRITY}
    assert _KEY.decode() not in repr(chain)
    assert not any(isinstance(value, bytes) for value in second.to_dict().values())


@pytest.mark.anyio
@pytest.mark.parametrize(
    "providers",
    [
        SecurityProviderAccess(),
        SecurityProviderAccess(key_provider=StaticKeyProvider(b"too-short")),
    ],
)
async def test_provider_backed_chain_fails_closed_when_key_is_missing(
    providers: SecurityProviderAccess,
) -> None:
    chain = AuditIntegrityChain(providers)
    events = _chain(2)

    with pytest.raises(KeyUnavailableError) as excinfo:
        await chain.verify(events)
    with pytest.raises(KeyUnavailableError):
        await chain.seal(_event(1))
    with pytest.raises(KeyUnavailableError):
        await chain.create_anchor(AuditChainHead.genesis())

    assert excinfo.value.code is ErrorCode.KEY_UNAVAILABLE


@pytest.mark.anyio
async def test_provider_backed_chain_detects_wrong_key() -> None:
    chain = AuditIntegrityChain(
        SecurityProviderAccess(key_provider=StaticKeyProvider(_OTHER_KEY))
    )

    with pytest.raises(AuditIntegrityError) as excinfo:
        await chain.verify(_chain(2))

    assert excinfo.value.reason == AuditIntegrityFailureReason.DIGEST_MISMATCH
    assert excinfo.value.code is ErrorCode.AUDIT_INTEGRITY_FAILED


_PROPERTY_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",)),
    max_size=24,
)
_PROPERTY_METADATA_VALUES = st.recursive(
    st.one_of(
        st.none(),
        st.booleans(),
        st.integers(min_value=-(2**31), max_value=2**31 - 1),
        _PROPERTY_TEXT,
    ),
    lambda children: st.one_of(
        st.lists(children, max_size=3),
        st.dictionaries(_PROPERTY_TEXT, children, max_size=3),
    ),
    max_leaves=12,
)
_PROPERTY_EVENT_SEQUENCES = st.lists(
    st.tuples(
        st.sampled_from(tuple(AuditEventType)),
        st.integers(min_value=-(2**31), max_value=2**31 - 1),
        st.dictionaries(_PROPERTY_TEXT, _PROPERTY_METADATA_VALUES, max_size=3),
    ),
    min_size=2,
    max_size=6,
)


def _all_protected_field_mutations(event: AuditEvent) -> tuple[AuditEvent, ...]:
    alternate_type = next(
        event_type for event_type in AuditEventType if event_type is not event.event_type
    )
    return (
        replace(event, event_id="tampered-event-id"),
        replace(event, session_id="tampered-session-id"),
        replace(event, timestamp=event.timestamp + timedelta(microseconds=1)),
        replace(event, event_type=alternate_type),
        replace(event, reason_code="tampered-reason"),
        replace(event, transaction_id="tampered-transaction-id"),
        replace(event, operation_id="tampered-operation-id"),
        replace(event, payload_digest="ab" * 32),
        replace(event, metadata={"tampered": True}),
        replace(event, sequence=event.sequence + 1),  # type: ignore[operator]
        replace(event, previous_digest="cd" * 32),
        replace(event, current_digest="ef" * 32),
    )


@given(
    event_sequence=_PROPERTY_EVENT_SEQUENCES,
    key=st.binary(min_size=32, max_size=64),
)
@settings(max_examples=100, deadline=None)
def test_property_13_keyed_audit_chains_detect_tampering(
    event_sequence: list[tuple[AuditEventType, int, dict[str, object]]],
    key: bytes,
) -> None:
    """**Validates: Requirements 8.7, 8.8**"""

    head = AuditChainHead.genesis()
    sealed_events: list[AuditEvent] = []
    for index, (event_type, token, generated_metadata) in enumerate(event_sequence):
        event = AuditEvent(
            event_id=f"event-{index}-{token}",
            session_id=f"session-{token}",
            transaction_id=f"transaction-{index}",
            operation_id=f"operation-{index}",
            timestamp=_BASE_TIME + timedelta(seconds=index),
            event_type=event_type,
            reason_code=f"reason-{index}",
            metadata={"token": token, "generated": generated_metadata},
        )
        sealed = seal_audit_event(event, key=key, previous=head)
        sealed_events.append(sealed)
        head = AuditChainHead.from_event(sealed)

    assert verify_audit_chain(sealed_events, key=key, expected_head=head) == head

    deleted = list(sealed_events)
    del deleted[len(deleted) // 2]
    with pytest.raises(AuditIntegrityError):
        verify_audit_chain(deleted, key=key, expected_head=head)

    inserted = list(sealed_events)
    inserted.insert(1, sealed_events[0])
    with pytest.raises(AuditIntegrityError):
        verify_audit_chain(inserted, key=key, expected_head=head)

    reordered = list(sealed_events)
    reordered[0], reordered[1] = reordered[1], reordered[0]
    with pytest.raises(AuditIntegrityError):
        verify_audit_chain(reordered, key=key, expected_head=head)

    for mutated in _all_protected_field_mutations(sealed_events[0]):
        tampered = [mutated, *sealed_events[1:]]
        with pytest.raises(AuditIntegrityError):
            verify_audit_chain(tampered, key=key, expected_head=head)
