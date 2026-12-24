"""Focused tests for the bounded, version-aware Session cache."""

from __future__ import annotations

from dataclasses import replace

import pytest

from secureprotocol import BoundedSessionCache, ModelValidationError, SessionCacheKey


def _key(
    *,
    server_identity: str = "server-a",
    content_digest: str = "content-a",
    detector_version: str = "detector-v1",
    policy_version: str = "policy-v1",
    configuration_snapshot_version: str = "snapshot-v1",
) -> SessionCacheKey:
    return SessionCacheKey(
        server_identity=server_identity,
        content_digest=content_digest,
        detector_version=detector_version,
        policy_version=policy_version,
        configuration_snapshot_version=configuration_snapshot_version,
    )


def test_cache_returns_hits_and_misses() -> None:
    cache = BoundedSessionCache[str](max_entries=2)
    key = _key()

    assert cache.get(key) is None

    cache.put(key, "inspection-result")

    assert cache.get(key) == "inspection-result"
    assert len(cache) == 1


@pytest.mark.parametrize(
    ("field_name", "changed_value"),
    [
        ("server_identity", "server-b"),
        ("content_digest", "content-b"),
        ("detector_version", "detector-v2"),
        ("policy_version", "policy-v2"),
        ("configuration_snapshot_version", "snapshot-v2"),
    ],
)
def test_every_security_dimension_participates_in_the_cache_key(
    field_name: str,
    changed_value: str,
) -> None:
    cache = BoundedSessionCache[str](max_entries=6)
    original = _key()
    changed = replace(original, **{field_name: changed_value})
    cache.put(original, "original")

    assert cache.get(changed) is None

    cache.put(changed, "changed")

    assert cache.get(original) == "original"
    assert cache.get(changed) == "changed"


def test_tool_list_change_invalidates_only_the_affected_server() -> None:
    cache = BoundedSessionCache[str](max_entries=3)
    first_server = _key(server_identity="server-a", content_digest="one")
    same_server = _key(server_identity="server-a", content_digest="two")
    other_server = _key(server_identity="server-b", content_digest="three")
    cache.put(first_server, "first")
    cache.put(same_server, "second", sensitive=True, session_id="session-a")
    cache.put(other_server, "third")

    removed = cache.invalidate_tool_list("server-a")

    assert removed == 2
    assert cache.get(first_server) is None
    assert cache.get(same_server, sensitive=True, session_id="session-a") is None
    assert cache.get(other_server) == "third"


def test_configuration_change_invalidates_entries_from_stale_snapshots() -> None:
    cache = BoundedSessionCache[str](max_entries=4)
    stale = _key(content_digest="stale", configuration_snapshot_version="snapshot-v1")
    current = _key(content_digest="current", configuration_snapshot_version="snapshot-v2")
    other_stale = _key(
        server_identity="server-b",
        content_digest="other-stale",
        configuration_snapshot_version="snapshot-v1",
    )
    cache.put(stale, "stale")
    cache.put(current, "current")
    cache.put(other_stale, "other-stale")

    removed = cache.invalidate_configuration("snapshot-v2")

    assert removed == 2
    assert cache.get(stale) is None
    assert cache.get(other_stale) is None
    assert cache.get(current) == "current"


def test_capacity_evicts_the_least_recently_used_entry() -> None:
    cache = BoundedSessionCache[str](max_entries=2)
    oldest = _key(content_digest="oldest")
    retained = _key(content_digest="retained")
    newest = _key(content_digest="newest")
    cache.put(oldest, "oldest")
    cache.put(retained, "retained")
    assert cache.get(oldest) == "oldest"

    cache.put(newest, "newest")

    assert len(cache) == 2
    assert cache.get(retained) is None
    assert cache.get(oldest) == "oldest"
    assert cache.get(newest) == "newest"


def test_sensitive_content_is_denied_across_sessions_and_public_scope() -> None:
    cache = BoundedSessionCache[str](max_entries=2)
    key = _key()
    cache.put(key, "sensitive-result", sensitive=True, session_id="session-a")

    assert cache.get(key, sensitive=True, session_id="session-a") == "sensitive-result"
    assert cache.get(key, sensitive=True, session_id="session-b") is None
    assert cache.get(key) is None


def test_sensitive_entries_require_an_explicit_session() -> None:
    cache = BoundedSessionCache[str](max_entries=1)

    with pytest.raises(ModelValidationError, match="session_id is required"):
        cache.put(_key(), "sensitive-result", sensitive=True)


def test_disabled_cache_never_retains_entries() -> None:
    cache = BoundedSessionCache[str](max_entries=1, enabled=False)
    key = _key()

    cache.put(key, "result")

    assert cache.get(key) is None
    assert len(cache) == 0
