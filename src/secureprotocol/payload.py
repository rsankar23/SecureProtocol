"""Bounded immutable payload views and domain-separated keyed digests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
import hashlib
import hmac
import json
import math
import re
from types import MappingProxyType
from typing import Any, TypeAlias

from .errors import ModelValidationError
from .providers import KeyPurpose, SecurityProviderAccess

_MINIMUM_KEY_BYTES = 32
_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_OMIT = object()


class TruncationReason(StrEnum):
    """A bound that prevented the payload view from retaining all content."""

    DEPTH_LIMIT = "depth_limit"
    ITEM_LIMIT = "item_limit"
    BYTE_LIMIT = "byte_limit"


@dataclass(frozen=True, slots=True)
class PayloadBounds:
    """Limits applied while copying an untrusted payload for inspection.

    ``max_depth`` counts the root as depth zero. ``max_items`` is a total bound
    across retained mapping entries and sequence elements. ``max_bytes`` bounds
    the UTF-8 canonical serialization of the resulting view.
    """

    max_depth: int
    max_items: int
    max_bytes: int

    def __post_init__(self) -> None:
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise ModelValidationError("max_depth must be a non-negative integer")
        if self.max_depth < 0:
            raise ModelValidationError("max_depth must be a non-negative integer")
        if isinstance(self.max_items, bool) or not isinstance(self.max_items, int):
            raise ModelValidationError("max_items must be a non-negative integer")
        if self.max_items < 0:
            raise ModelValidationError("max_items must be a non-negative integer")
        if isinstance(self.max_bytes, bool) or not isinstance(self.max_bytes, int):
            raise ModelValidationError("max_bytes must be an integer of at least 4")
        if self.max_bytes < 4:
            raise ModelValidationError("max_bytes must be an integer of at least 4")


@dataclass(frozen=True, slots=True)
class BinaryMetadata:
    """Secret-free metadata used in place of raw binary payload content."""

    size_bytes: int
    sha256: str
    media_type: str = "application/octet-stream"

    def __post_init__(self) -> None:
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ModelValidationError("size_bytes must be a non-negative integer")
        if self.size_bytes < 0:
            raise ModelValidationError("size_bytes must be a non-negative integer")
        if not isinstance(self.sha256, str) or not _HEX_SHA256.fullmatch(self.sha256):
            raise ModelValidationError("sha256 must be a lowercase SHA-256 digest")
        if not isinstance(self.media_type, str) or not self.media_type.strip():
            raise ModelValidationError("media_type must be a non-empty string")
        if "\x00" in self.media_type:
            raise ModelValidationError("media_type must not contain a NUL byte")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "binary",
            "media_type": self.media_type,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


PayloadScalar: TypeAlias = None | bool | int | float | str | BinaryMetadata
PayloadViewValue: TypeAlias = (
    PayloadScalar | tuple["PayloadViewValue", ...] | Mapping[str, "PayloadViewValue"]
)


@dataclass(frozen=True, slots=True)
class BoundedPayloadView:
    """An immutable inspection copy with explicit truncation metadata."""

    value: PayloadViewValue
    truncated: bool
    truncation_reasons: tuple[TruncationReason, ...]
    canonical_size_bytes: int
    retained_items: int

    def __post_init__(self) -> None:
        reasons = tuple(TruncationReason(reason) for reason in self.truncation_reasons)
        if len(set(reasons)) != len(reasons):
            raise ModelValidationError("truncation_reasons must not contain duplicates")
        if self.truncated != bool(reasons):
            raise ModelValidationError("truncated must agree with truncation_reasons")
        if (
            isinstance(self.canonical_size_bytes, bool)
            or not isinstance(self.canonical_size_bytes, int)
            or self.canonical_size_bytes < 0
        ):
            raise ModelValidationError("canonical_size_bytes must be non-negative")
        if (
            isinstance(self.retained_items, bool)
            or not isinstance(self.retained_items, int)
            or self.retained_items < 0
        ):
            raise ModelValidationError("retained_items must be non-negative")
        object.__setattr__(self, "truncation_reasons", reasons)

    def canonical_bytes(self) -> bytes:
        """Serialize the retained value deterministically as UTF-8 JSON."""

        return canonical_serialize(self.value)


@dataclass(frozen=True, slots=True)
class KeyedDigest:
    """A non-secret keyed digest result with its domain-separation purpose."""

    purpose: KeyPurpose
    digest: str
    algorithm: str = "hmac-sha256"

    def __post_init__(self) -> None:
        try:
            purpose = KeyPurpose(self.purpose)
        except (TypeError, ValueError) as exc:
            raise ModelValidationError("purpose must be a supported key purpose") from exc
        if not isinstance(self.digest, str) or not _HEX_SHA256.fullmatch(self.digest):
            raise ModelValidationError("digest must be a lowercase SHA-256 digest")
        if self.algorithm != "hmac-sha256":
            raise ModelValidationError("algorithm must be hmac-sha256")
        object.__setattr__(self, "purpose", purpose)

    def to_dict(self) -> dict[str, str]:
        return {
            "purpose": self.purpose.value,
            "algorithm": self.algorithm,
            "digest": self.digest,
        }


@dataclass(slots=True)
class _CopyState:
    remaining_items: int
    reasons: set[TruncationReason]



def create_bounded_payload_view(
    payload: Any,
    bounds: PayloadBounds,
) -> BoundedPayloadView:
    """Create a deeply immutable bounded copy without mutating ``payload``."""

    if not isinstance(bounds, PayloadBounds):
        raise ModelValidationError("bounds must be PayloadBounds")

    state = _CopyState(remaining_items=bounds.max_items, reasons=set())
    copied = _copy_bounded(
        payload,
        depth=0,
        byte_budget=bounds.max_bytes,
        bounds=bounds,
        state=state,
        ancestors=set(),
    )
    if copied is _OMIT:
        state.reasons.add(TruncationReason.BYTE_LIMIT)
        copied = None

    serialized = canonical_serialize(copied)
    if len(serialized) > bounds.max_bytes:  # Defensive invariant guard.
        raise ModelValidationError("bounded payload exceeds max_bytes")
    ordered_reasons = tuple(reason for reason in TruncationReason if reason in state.reasons)
    return BoundedPayloadView(
        value=copied,
        truncated=bool(ordered_reasons),
        truncation_reasons=ordered_reasons,
        canonical_size_bytes=len(serialized),
        retained_items=bounds.max_items - state.remaining_items,
    )



def canonical_serialize(value: Any) -> bytes:
    """Return deterministic UTF-8 JSON for supported payload values.

    Mapping keys are sorted, Unicode text is preserved rather than ASCII-escaped,
    binary content is replaced by metadata, and ambiguous or unsupported values
    are rejected.
    """

    if isinstance(value, BoundedPayloadView):
        value = value.value
    plain = _canonical_plain(value, ancestors=set())
    try:
        rendered = json.dumps(
            plain,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ModelValidationError("payload contains unsupported values") from exc
    return rendered.encode("utf-8")



def compute_keyed_digest(
    value: Any,
    *,
    key: bytes,
    purpose: KeyPurpose,
) -> KeyedDigest:
    """Compute a domain-separated HMAC over canonical payload bytes."""

    try:
        resolved_purpose = KeyPurpose(purpose)
    except (TypeError, ValueError) as exc:
        raise ModelValidationError("purpose must be a supported key purpose") from exc
    if not isinstance(key, bytes) or len(key) < _MINIMUM_KEY_BYTES:
        raise ModelValidationError("key must contain at least 32 bytes")

    domain = b"secureprotocol:keyed-digest:v1\x00" + resolved_purpose.value.encode("ascii") + b"\x00"
    digest = hmac.new(key, domain + canonical_serialize(value), hashlib.sha256).hexdigest()
    return KeyedDigest(purpose=resolved_purpose, digest=digest)


async def compute_provider_keyed_digest(
    value: Any,
    *,
    purpose: KeyPurpose,
    providers: SecurityProviderAccess,
) -> KeyedDigest:
    """Retrieve application-owned key material and compute a keyed digest."""

    if not isinstance(providers, SecurityProviderAccess):
        raise ModelValidationError("providers must be SecurityProviderAccess")
    key = await providers.get_key(purpose)
    return compute_keyed_digest(value, key=key, purpose=purpose)


async def canonical_argument_digest(
    operation: str,
    arguments: Mapping[str, Any],
    *,
    providers: SecurityProviderAccess,
) -> KeyedDigest:
    """Bind one operation name and exact argument object to a keyed digest."""

    if not isinstance(operation, str) or not operation.strip() or "\x00" in operation:
        raise ModelValidationError("operation must be a non-empty string")
    if not isinstance(arguments, Mapping):
        raise ModelValidationError("arguments must be a mapping")
    return await compute_provider_keyed_digest(
        {"operation": operation, "arguments": arguments},
        purpose=KeyPurpose.CANONICAL_ARGUMENTS,
        providers=providers,
    )



def _copy_bounded(
    value: Any,
    *,
    depth: int,
    byte_budget: int,
    bounds: PayloadBounds,
    state: _CopyState,
    ancestors: set[int],
) -> PayloadViewValue | object:
    if value is None or isinstance(value, (bool, int, str)):
        return _bounded_scalar(value, byte_budget, state)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ModelValidationError("payload must not contain non-finite numbers")
        return _bounded_scalar(value, byte_budget, state)
    if isinstance(value, (bytes, bytearray, memoryview)):
        metadata = _binary_metadata(value)
        if len(canonical_serialize(metadata)) > byte_budget:
            state.reasons.add(TruncationReason.BYTE_LIMIT)
            return _OMIT
        return metadata
    if isinstance(value, Mapping):
        return _copy_mapping(
            value,
            depth=depth,
            byte_budget=byte_budget,
            bounds=bounds,
            state=state,
            ancestors=ancestors,
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return _copy_sequence(
            value,
            depth=depth,
            byte_budget=byte_budget,
            bounds=bounds,
            state=state,
            ancestors=ancestors,
        )
    raise ModelValidationError("payload must contain only supported JSON or binary values")



def _copy_mapping(
    value: Mapping[Any, Any],
    *,
    depth: int,
    byte_budget: int,
    bounds: PayloadBounds,
    state: _CopyState,
    ancestors: set[int],
) -> PayloadViewValue | object:
    if byte_budget < 2:
        state.reasons.add(TruncationReason.BYTE_LIMIT)
        return _OMIT
    keys = tuple(value.keys())
    if any(not isinstance(key, str) for key in keys):
        raise ModelValidationError("payload object keys must be strings")
    if value and depth >= bounds.max_depth:
        state.reasons.add(TruncationReason.DEPTH_LIMIT)
        return MappingProxyType({})

    identity = id(value)
    if identity in ancestors:
        raise ModelValidationError("payload must not contain reference cycles")
    ancestors.add(identity)
    result: dict[str, PayloadViewValue] = {}
    current_size = 2
    try:
        for key in sorted(keys):
            if state.remaining_items == 0:
                state.reasons.add(TruncationReason.ITEM_LIMIT)
                break
            key_size = len(_json_scalar_bytes(key))
            overhead = key_size + 1 + (1 if result else 0)
            child_budget = byte_budget - current_size - overhead
            if child_budget < 0:
                state.reasons.add(TruncationReason.BYTE_LIMIT)
                break

            state.remaining_items -= 1
            child = _copy_bounded(
                value[key],
                depth=depth + 1,
                byte_budget=child_budget,
                bounds=bounds,
                state=state,
                ancestors=ancestors,
            )
            if child is _OMIT:
                state.remaining_items += 1
                break
            child_size = len(canonical_serialize(child))
            result[key] = child
            current_size += overhead + child_size
    finally:
        ancestors.remove(identity)
    return MappingProxyType(result)



def _copy_sequence(
    value: Sequence[Any],
    *,
    depth: int,
    byte_budget: int,
    bounds: PayloadBounds,
    state: _CopyState,
    ancestors: set[int],
) -> PayloadViewValue | object:
    if byte_budget < 2:
        state.reasons.add(TruncationReason.BYTE_LIMIT)
        return _OMIT
    if value and depth >= bounds.max_depth:
        state.reasons.add(TruncationReason.DEPTH_LIMIT)
        return ()

    identity = id(value)
    if identity in ancestors:
        raise ModelValidationError("payload must not contain reference cycles")
    ancestors.add(identity)
    result: list[PayloadViewValue] = []
    current_size = 2
    try:
        for item in value:
            if state.remaining_items == 0:
                state.reasons.add(TruncationReason.ITEM_LIMIT)
                break
            overhead = 1 if result else 0
            child_budget = byte_budget - current_size - overhead
            if child_budget < 0:
                state.reasons.add(TruncationReason.BYTE_LIMIT)
                break

            state.remaining_items -= 1
            child = _copy_bounded(
                item,
                depth=depth + 1,
                byte_budget=child_budget,
                bounds=bounds,
                state=state,
                ancestors=ancestors,
            )
            if child is _OMIT:
                state.remaining_items += 1
                break
            child_size = len(canonical_serialize(child))
            result.append(child)
            current_size += overhead + child_size
    finally:
        ancestors.remove(identity)
    return tuple(result)



def _bounded_scalar(value: PayloadScalar, byte_budget: int, state: _CopyState) -> PayloadViewValue | object:
    rendered = _json_scalar_bytes(value)
    if len(rendered) <= byte_budget:
        return value
    state.reasons.add(TruncationReason.BYTE_LIMIT)
    if not isinstance(value, str) or byte_budget < 2:
        return _OMIT

    low = 0
    high = len(value)
    while low < high:
        midpoint = (low + high + 1) // 2
        if len(_json_scalar_bytes(value[:midpoint])) <= byte_budget:
            low = midpoint
        else:
            high = midpoint - 1
    return value[:low]



def _json_scalar_bytes(value: PayloadScalar) -> bytes:
    if isinstance(value, BinaryMetadata):
        return canonical_serialize(value)
    return json.dumps(
        value,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")



def _binary_metadata(value: bytes | bytearray | memoryview) -> BinaryMetadata:
    if isinstance(value, memoryview):
        raw = value.tobytes()
    else:
        raw = value
    return BinaryMetadata(size_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())



def _canonical_plain(value: Any, *, ancestors: set[int]) -> Any:
    if isinstance(value, BinaryMetadata):
        return value.to_dict()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ModelValidationError("payload must not contain non-finite numbers")
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return _binary_metadata(value).to_dict()
    if isinstance(value, Mapping):
        identity = id(value)
        if identity in ancestors:
            raise ModelValidationError("payload must not contain reference cycles")
        ancestors.add(identity)
        try:
            result: dict[str, Any] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ModelValidationError("payload object keys must be strings")
                result[key] = _canonical_plain(item, ancestors=ancestors)
            return result
        finally:
            ancestors.remove(identity)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        identity = id(value)
        if identity in ancestors:
            raise ModelValidationError("payload must not contain reference cycles")
        ancestors.add(identity)
        try:
            return [_canonical_plain(item, ancestors=ancestors) for item in value]
        finally:
            ancestors.remove(identity)
    raise ModelValidationError("payload must contain only supported JSON or binary values")


__all__ = [
    "BinaryMetadata",
    "BoundedPayloadView",
    "KeyedDigest",
    "PayloadBounds",
    "PayloadViewValue",
    "TruncationReason",
    "canonical_argument_digest",
    "canonical_serialize",
    "compute_keyed_digest",
    "compute_provider_keyed_digest",
    "create_bounded_payload_view",
]
