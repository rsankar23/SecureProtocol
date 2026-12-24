"""Focused tests for bounded payload views and keyed canonical digests."""

from __future__ import annotations

import hashlib
import json
from types import MappingProxyType
from typing import Any

import pytest

from secureprotocol import (
    BinaryMetadata,
    KeyPurpose,
    ModelValidationError,
    PayloadBounds,
    SecurityProviderAccess,
    TruncationReason,
    canonical_argument_digest,
    canonical_serialize,
    compute_keyed_digest,
    create_bounded_payload_view,
)

_KEY = b"payload-digest-test-key-material-0123456789"


class RecordingKeyProvider:
    def __init__(self) -> None:
        self.purposes: list[KeyPurpose] = []

    async def get_key(self, purpose: KeyPurpose) -> bytes:
        self.purposes.append(purpose)
        return _KEY


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def test_nested_depth_and_total_item_limits_are_explicit() -> None:
    depth_view = create_bounded_payload_view(
        {"outer": {"inner": {"value": "not retained"}}},
        PayloadBounds(max_depth=1, max_items=20, max_bytes=512),
    )
    item_view = create_bounded_payload_view(
        ["first", "second", "third"],
        PayloadBounds(max_depth=4, max_items=2, max_bytes=512),
    )

    assert depth_view.value == {"outer": {}}
    assert depth_view.truncated is True
    assert depth_view.truncation_reasons == (TruncationReason.DEPTH_LIMIT,)
    assert item_view.value == ("first", "second")
    assert item_view.retained_items == 2
    assert item_view.truncation_reasons == (TruncationReason.ITEM_LIMIT,)


def test_canonical_byte_limit_accepts_exact_boundary_and_marks_overflow() -> None:
    payload = {"message": "éclair"}
    exact_size = len(canonical_serialize(payload))

    exact = create_bounded_payload_view(
        payload,
        PayloadBounds(max_depth=4, max_items=10, max_bytes=exact_size),
    )
    bounded = create_bounded_payload_view(
        payload,
        PayloadBounds(max_depth=4, max_items=10, max_bytes=exact_size - 1),
    )

    assert exact.value == payload
    assert exact.truncated is False
    assert exact.canonical_size_bytes == exact_size
    assert bounded.truncated is True
    assert TruncationReason.BYTE_LIMIT in bounded.truncation_reasons
    assert bounded.canonical_size_bytes <= exact_size - 1


def test_binary_content_becomes_immutable_size_type_and_digest_metadata() -> None:
    binary = bytearray(b"\x00private-binary\xff")
    original = bytes(binary)

    view = create_bounded_payload_view(
        {"blob": binary},
        PayloadBounds(max_depth=3, max_items=10, max_bytes=512),
    )

    metadata = view.value["blob"]
    assert isinstance(metadata, BinaryMetadata)
    assert metadata.media_type == "application/octet-stream"
    assert metadata.size_bytes == len(original)
    assert metadata.sha256 == hashlib.sha256(original).hexdigest()
    assert original not in view.canonical_bytes()
    assert bytes(binary) == original


def test_unicode_is_preserved_in_an_immutable_independent_copy() -> None:
    payload: dict[str, Any] = {"greeting": "வணக்கம் 🌍", "items": ["café"]}
    view = create_bounded_payload_view(
        payload,
        PayloadBounds(max_depth=4, max_items=10, max_bytes=512),
    )

    payload["greeting"] = "changed"
    payload["items"].append("later")

    assert isinstance(view.value, MappingProxyType)
    assert view.value["greeting"] == "வணக்கம் 🌍"
    assert view.value["items"] == ("café",)
    assert "வணக்கம் 🌍" in view.canonical_bytes().decode("utf-8")
    with pytest.raises(TypeError):
        view.value["new"] = "value"  # type: ignore[index]


@pytest.mark.parametrize(
    "payload",
    [
        {"unsupported": object()},
        {1: "non-string key"},
        {"non_finite": float("nan")},
    ],
)
def test_unsupported_or_ambiguous_payload_values_are_rejected(payload: Any) -> None:
    bounds = PayloadBounds(max_depth=4, max_items=10, max_bytes=512)

    with pytest.raises(ModelValidationError):
        create_bounded_payload_view(payload, bounds)
    with pytest.raises(ModelValidationError):
        canonical_serialize(payload)


def test_canonical_serialization_is_independent_of_mapping_key_order() -> None:
    first = {"z": 1, "é": "unicode", "a": {"two": 2, "one": 1}}
    second = {"a": {"one": 1, "two": 2}, "é": "unicode", "z": 1}

    first_bytes = canonical_serialize(first)
    second_bytes = canonical_serialize(second)

    assert first_bytes == second_bytes
    assert first_bytes == json.dumps(
        first,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def test_keyed_digests_are_stable_keyed_and_domain_separated() -> None:
    first = compute_keyed_digest(
        {"b": 2, "a": 1},
        key=_KEY,
        purpose=KeyPurpose.CANONICAL_ARGUMENTS,
    )
    reordered = compute_keyed_digest(
        {"a": 1, "b": 2},
        key=_KEY,
        purpose=KeyPurpose.CANONICAL_ARGUMENTS,
    )
    different_key = compute_keyed_digest(
        {"a": 1, "b": 2},
        key=b"different-payload-digest-key-0123456789",
        purpose=KeyPurpose.CANONICAL_ARGUMENTS,
    )
    different_purpose = compute_keyed_digest(
        {"a": 1, "b": 2},
        key=_KEY,
        purpose=KeyPurpose.SESSION_RISK,
    )

    assert first == reordered
    assert first.digest != different_key.digest
    assert first.digest != different_purpose.digest
    assert _KEY.decode() not in repr(first)
    assert _KEY.decode() not in json.dumps(first.to_dict())


@pytest.mark.anyio
async def test_canonical_argument_digest_uses_application_key_provider() -> None:
    provider = RecordingKeyProvider()
    access = SecurityProviderAccess(key_provider=provider)

    first = await canonical_argument_digest(
        "payments.create",
        {"currency": "USD", "amount": 25},
        providers=access,
    )
    reordered = await canonical_argument_digest(
        "payments.create",
        {"amount": 25, "currency": "USD"},
        providers=access,
    )

    assert first == reordered
    assert first.purpose is KeyPurpose.CANONICAL_ARGUMENTS
    assert provider.purposes == [
        KeyPurpose.CANONICAL_ARGUMENTS,
        KeyPurpose.CANONICAL_ARGUMENTS,
    ]


def test_original_payload_is_unchanged_when_limits_truncate_nested_content() -> None:
    payload = {"items": [{"secret": "keep-original"}, {"later": True}]}
    before = json.loads(json.dumps(payload))

    view = create_bounded_payload_view(
        payload,
        PayloadBounds(max_depth=1, max_items=1, max_bytes=32),
    )

    assert payload == before
    assert view.truncated is True
    assert set(view.truncation_reasons) <= set(TruncationReason)
