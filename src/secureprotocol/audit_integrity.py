"""Keyed Audit_Event chain digests and integrity anchors.

These primitives are repository-neutral: they seal and verify ordered
``AuditEvent`` values and anchors without knowing where those values are stored.
Journal persistence and startup verification build on them separately.

Chain model
-----------
The chain starts at a genesis head with sequence ``0`` and an all-zero digest.
Each sealed event carries ``sequence = previous.sequence + 1``, the previous
head's digest, and a Keyed_Digest over the previous digest, the sequence number,
and the canonical event fields. An integrity anchor records one head
``(sequence, digest)`` plus a Keyed_Digest over that head so verification can
resume from it after older events are removed.

Key material is supplied per call and is never retained, logged, or included in
results, reprs, or exceptions.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import StrEnum
import hmac
import re
from typing import Any, Mapping, NoReturn

from .errors import AuditIntegrityError, KeyUnavailableError, ModelValidationError
from .models import AuditEvent
from .payload import compute_keyed_digest
from .providers import KeyPurpose, SecurityProviderAccess

_MINIMUM_KEY_BYTES = 32
_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_EVENT_DOMAIN = "secureprotocol.audit_event_chain.v1"
_ANCHOR_DOMAIN = "secureprotocol.audit_integrity_anchor.v1"
_CHAIN_FIELDS = frozenset({"sequence", "previous_digest", "current_digest"})

AUDIT_CHAIN_GENESIS_DIGEST = "0" * 64
"""Previous digest of the first event in a chain that has no anchor."""


class AuditIntegrityFailureReason(StrEnum):
    """Stable, secret-free labels describing why verification failed."""

    UNSEALED_EVENT = "unsealed_event"
    SEQUENCE_MISMATCH = "sequence_mismatch"
    PREVIOUS_DIGEST_MISMATCH = "previous_digest_mismatch"
    DIGEST_MISMATCH = "digest_mismatch"
    ANCHOR_INVALID = "anchor_invalid"
    TRUNCATED_TAIL = "truncated_tail"
    HEAD_MISMATCH = "head_mismatch"


@dataclass(frozen=True, slots=True)
class AuditChainHead:
    """A non-secret chain position: the last sequence and its chain digest."""

    sequence: int
    digest: str

    def __post_init__(self) -> None:
        _validate_position(self.sequence, self.digest)

    @classmethod
    def genesis(cls) -> AuditChainHead:
        """Return the head that precedes the first event of a new chain."""

        return cls(sequence=0, digest=AUDIT_CHAIN_GENESIS_DIGEST)

    @classmethod
    def from_event(cls, event: AuditEvent) -> AuditChainHead:
        """Return the head represented by one sealed event."""

        if not isinstance(event, AuditEvent):
            raise ModelValidationError("event must be an AuditEvent")
        if event.sequence is None or event.current_digest is None:
            raise ModelValidationError("event must be sealed")
        return cls(sequence=event.sequence, digest=event.current_digest)

    def to_dict(self) -> dict[str, Any]:
        return {"sequence": self.sequence, "digest": self.digest}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuditChainHead:
        if not isinstance(data, Mapping) or set(data) != {"sequence", "digest"}:
            raise ModelValidationError("AuditChainHead contains missing or unknown fields")
        return cls(sequence=data["sequence"], digest=data["digest"])


@dataclass(frozen=True, slots=True)
class AuditIntegrityAnchor:
    """A keyed record of one chain head used to resume verification.

    ``sequence`` and ``digest`` identify the last event covered by the anchor
    (or genesis). ``anchor_digest`` is a Keyed_Digest over that position, so an
    anchor cannot be fabricated or moved without the audit integrity key.
    """

    sequence: int
    digest: str
    anchor_digest: str

    def __post_init__(self) -> None:
        _validate_position(self.sequence, self.digest)
        if not isinstance(self.anchor_digest, str) or not _HEX_SHA256.fullmatch(
            self.anchor_digest
        ):
            raise ModelValidationError("anchor_digest must be a lowercase SHA-256 digest")

    @property
    def head(self) -> AuditChainHead:
        return AuditChainHead(sequence=self.sequence, digest=self.digest)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "digest": self.digest,
            "anchor_digest": self.anchor_digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuditIntegrityAnchor:
        if not isinstance(data, Mapping) or set(data) != {
            "sequence",
            "digest",
            "anchor_digest",
        }:
            raise ModelValidationError(
                "AuditIntegrityAnchor contains missing or unknown fields"
            )
        return cls(
            sequence=data["sequence"],
            digest=data["digest"],
            anchor_digest=data["anchor_digest"],
        )


def compute_audit_event_digest(
    event: AuditEvent,
    *,
    sequence: int,
    previous_digest: str,
    key: bytes,
) -> str:
    """Return the chain digest for ``event`` at ``sequence`` after ``previous_digest``.

    Existing chain fields on ``event`` are ignored; the explicit ``sequence`` and
    ``previous_digest`` arguments are bound instead.
    """

    if not isinstance(event, AuditEvent):
        raise ModelValidationError("event must be an AuditEvent")
    _validate_position(sequence, previous_digest, field_name="previous_digest")
    if sequence < 1:
        raise ModelValidationError("sealed event sequence must be at least 1")
    return _event_digest(event, sequence, previous_digest, _require_key(key))


def seal_audit_event(
    event: AuditEvent,
    *,
    key: bytes,
    previous: AuditChainHead | None = None,
) -> AuditEvent:
    """Return a copy of ``event`` linked to ``previous`` with a Keyed_Digest.

    ``previous`` defaults to the genesis head. Events that already carry any
    chain field are rejected so an event is never sealed twice.
    """

    if not isinstance(event, AuditEvent):
        raise ModelValidationError("event must be an AuditEvent")
    if any(getattr(event, name) is not None for name in _CHAIN_FIELDS):
        raise ModelValidationError("event is already sealed")
    head = AuditChainHead.genesis() if previous is None else previous
    if not isinstance(head, AuditChainHead):
        raise ModelValidationError("previous must be an AuditChainHead")
    resolved_key = _require_key(key)
    sequence = head.sequence + 1
    digest = _event_digest(event, sequence, head.digest, resolved_key)
    return replace(
        event,
        sequence=sequence,
        previous_digest=head.digest,
        current_digest=digest,
    )


def create_audit_integrity_anchor(
    head: AuditChainHead,
    *,
    key: bytes,
) -> AuditIntegrityAnchor:
    """Create a keyed anchor for ``head``."""

    if not isinstance(head, AuditChainHead):
        raise ModelValidationError("head must be an AuditChainHead")
    return AuditIntegrityAnchor(
        sequence=head.sequence,
        digest=head.digest,
        anchor_digest=_anchor_digest(head.sequence, head.digest, _require_key(key)),
    )


def verify_audit_integrity_anchor(anchor: AuditIntegrityAnchor, *, key: bytes) -> None:
    """Raise ``AuditIntegrityError`` unless ``anchor`` carries a valid keyed digest."""

    if not isinstance(anchor, AuditIntegrityAnchor):
        raise ModelValidationError("anchor must be an AuditIntegrityAnchor")
    _verify_anchor(anchor, _require_key(key))


def verify_audit_chain(
    events: Iterable[AuditEvent],
    *,
    key: bytes,
    start: AuditIntegrityAnchor | None = None,
    expected_head: AuditChainHead | AuditIntegrityAnchor | None = None,
) -> AuditChainHead:
    """Verify an ordered event sequence and return its verified head.

    Verification begins at genesis, or at ``start`` after checking its keyed
    digest. Each event must continue the sequence, link to the prior digest,
    and carry a matching Keyed_Digest, which detects deletion, insertion,
    mutation, reordering, and the wrong key. When ``expected_head`` is supplied,
    the verified head must equal it, which detects a truncated tail.
    """

    resolved_key = _require_key(key)
    if start is None:
        head = AuditChainHead.genesis()
    elif isinstance(start, AuditIntegrityAnchor):
        _verify_anchor(start, resolved_key)
        head = start.head
    else:
        raise ModelValidationError("start must be an AuditIntegrityAnchor")

    if expected_head is not None:
        if isinstance(expected_head, AuditIntegrityAnchor):
            _verify_anchor(expected_head, resolved_key)
            expected: AuditChainHead | None = expected_head.head
        elif isinstance(expected_head, AuditChainHead):
            expected = expected_head
        else:
            raise ModelValidationError(
                "expected_head must be an AuditChainHead or AuditIntegrityAnchor"
            )
    else:
        expected = None

    for event in events:
        if not isinstance(event, AuditEvent):
            raise ModelValidationError("events must contain only AuditEvent values")
        head = _verify_event(event, head, resolved_key)

    if expected is not None:
        if head.sequence < expected.sequence:
            _fail(AuditIntegrityFailureReason.TRUNCATED_TAIL, head.sequence + 1)
        if head.sequence != expected.sequence or not hmac.compare_digest(
            head.digest, expected.digest
        ):
            _fail(AuditIntegrityFailureReason.HEAD_MISMATCH, head.sequence)
    return head


class AuditIntegrityChain:
    """Provider-backed sealing and verification using application key material.

    Key bytes are requested from ``SecurityProviderAccess`` for each call and are
    never retained. Missing or invalid key material raises ``KeyUnavailableError``.
    """

    __slots__ = ("_providers",)

    def __init__(self, providers: SecurityProviderAccess) -> None:
        if not isinstance(providers, SecurityProviderAccess):
            raise ModelValidationError("providers must be SecurityProviderAccess")
        self._providers = providers

    def __repr__(self) -> str:
        return "AuditIntegrityChain()"

    async def seal(
        self,
        event: AuditEvent,
        *,
        previous: AuditChainHead | None = None,
    ) -> AuditEvent:
        return seal_audit_event(event, key=await self._key(), previous=previous)

    async def create_anchor(self, head: AuditChainHead) -> AuditIntegrityAnchor:
        return create_audit_integrity_anchor(head, key=await self._key())

    async def verify_anchor(self, anchor: AuditIntegrityAnchor) -> None:
        verify_audit_integrity_anchor(anchor, key=await self._key())

    async def verify(
        self,
        events: Iterable[AuditEvent],
        *,
        start: AuditIntegrityAnchor | None = None,
        expected_head: AuditChainHead | AuditIntegrityAnchor | None = None,
    ) -> AuditChainHead:
        return verify_audit_chain(
            events,
            key=await self._key(),
            start=start,
            expected_head=expected_head,
        )

    async def _key(self) -> bytes:
        return await self._providers.get_key(KeyPurpose.AUDIT_INTEGRITY)


def _verify_event(event: AuditEvent, head: AuditChainHead, key: bytes) -> AuditChainHead:
    expected_sequence = head.sequence + 1
    if event.sequence is None or event.previous_digest is None or event.current_digest is None:
        _fail(AuditIntegrityFailureReason.UNSEALED_EVENT, expected_sequence)
    if event.sequence != expected_sequence:
        _fail(AuditIntegrityFailureReason.SEQUENCE_MISMATCH, expected_sequence)
    if not hmac.compare_digest(event.previous_digest, head.digest):
        _fail(AuditIntegrityFailureReason.PREVIOUS_DIGEST_MISMATCH, expected_sequence)
    digest = _event_digest(event, expected_sequence, head.digest, key)
    if not hmac.compare_digest(event.current_digest, digest):
        _fail(AuditIntegrityFailureReason.DIGEST_MISMATCH, expected_sequence)
    return AuditChainHead(sequence=expected_sequence, digest=digest)


def _verify_anchor(anchor: AuditIntegrityAnchor, key: bytes) -> None:
    expected = _anchor_digest(anchor.sequence, anchor.digest, key)
    if not hmac.compare_digest(anchor.anchor_digest, expected):
        _fail(AuditIntegrityFailureReason.ANCHOR_INVALID, anchor.sequence)


def _event_digest(event: AuditEvent, sequence: int, previous_digest: str, key: bytes) -> str:
    fields = {
        name: value for name, value in event.to_dict().items() if name not in _CHAIN_FIELDS
    }
    value = {
        "domain": _EVENT_DOMAIN,
        "sequence": sequence,
        "previous_digest": previous_digest,
        "event": fields,
    }
    return compute_keyed_digest(value, key=key, purpose=KeyPurpose.AUDIT_INTEGRITY).digest


def _anchor_digest(sequence: int, digest: str, key: bytes) -> str:
    value = {"domain": _ANCHOR_DOMAIN, "sequence": sequence, "digest": digest}
    return compute_keyed_digest(value, key=key, purpose=KeyPurpose.AUDIT_INTEGRITY).digest


def _require_key(key: object) -> bytes:
    if not isinstance(key, bytes) or len(key) < _MINIMUM_KEY_BYTES:
        raise KeyUnavailableError("Required key material is unavailable")
    return key


def _validate_position(sequence: object, digest: object, *, field_name: str = "digest") -> None:
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
        raise ModelValidationError("sequence must be a non-negative integer")
    if not isinstance(digest, str) or not _HEX_SHA256.fullmatch(digest):
        raise ModelValidationError(f"{field_name} must be a lowercase SHA-256 digest")


def _fail(reason: AuditIntegrityFailureReason, sequence: int) -> NoReturn:
    raise AuditIntegrityError(
        f"Audit integrity verification failed: {reason.value}",
        reason=reason,
        sequence=sequence,
    )


__all__ = [
    "AUDIT_CHAIN_GENESIS_DIGEST",
    "AuditChainHead",
    "AuditIntegrityAnchor",
    "AuditIntegrityChain",
    "AuditIntegrityFailureReason",
    "compute_audit_event_digest",
    "create_audit_integrity_anchor",
    "seal_audit_event",
    "verify_audit_chain",
    "verify_audit_integrity_anchor",
]
