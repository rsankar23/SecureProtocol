"""Bounded, version-aware caching with Session isolation for sensitive values."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from typing import Callable, Generic, TypeVar

from .errors import ModelValidationError

CacheValue = TypeVar("CacheValue")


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


@dataclass(frozen=True, slots=True)
class SessionCacheKey:
    """Every security-relevant dimension of one cache lookup."""

    server_identity: str
    content_digest: str
    detector_version: str
    policy_version: str
    configuration_snapshot_version: str

    def __post_init__(self) -> None:
        for field_name in (
            "server_identity",
            "content_digest",
            "detector_version",
            "policy_version",
            "configuration_snapshot_version",
        ):
            object.__setattr__(
                self,
                field_name,
                _non_empty(getattr(self, field_name), field_name),
            )


@dataclass(frozen=True, slots=True)
class _ScopedCacheKey:
    key: SessionCacheKey
    session_id: str | None


class BoundedSessionCache(Generic[CacheValue]):
    """A thread-safe least-recently-used cache with sensitive Session scopes.

    Non-sensitive entries may be reused across Sessions. Sensitive entries
    require a Session identifier for both writes and reads, and that identifier
    becomes part of the internal key. The global capacity bound includes both
    shared and Session-scoped entries.
    """

    def __init__(self, *, max_entries: int, enabled: bool = True) -> None:
        self._max_entries = _positive_integer(max_entries, "max_entries")
        if not isinstance(enabled, bool):
            raise ModelValidationError("enabled must be a boolean")
        self._enabled = enabled
        self._entries: OrderedDict[_ScopedCacheKey, CacheValue] = OrderedDict()
        self._lock = RLock()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(
        self,
        key: SessionCacheKey,
        *,
        sensitive: bool = False,
        session_id: str | None = None,
    ) -> CacheValue | None:
        """Return and refresh an entry, or return ``None`` for a cache miss."""

        scoped_key = self._scope(key, sensitive=sensitive, session_id=session_id)
        if not self._enabled:
            return None
        with self._lock:
            if scoped_key not in self._entries:
                return None
            self._entries.move_to_end(scoped_key)
            return self._entries[scoped_key]

    def put(
        self,
        key: SessionCacheKey,
        value: CacheValue,
        *,
        sensitive: bool = False,
        session_id: str | None = None,
    ) -> None:
        """Store an entry and evict least-recently-used entries over capacity."""

        scoped_key = self._scope(key, sensitive=sensitive, session_id=session_id)
        if not self._enabled:
            return
        with self._lock:
            self._entries[scoped_key] = value
            self._entries.move_to_end(scoped_key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def invalidate_tool_list(self, server_identity: str) -> int:
        """Remove entries affected by a server's tool-list change."""

        server_identity = _non_empty(server_identity, "server_identity")
        return self._remove_matching(
            lambda scoped: scoped.key.server_identity == server_identity
        )

    def invalidate_configuration(
        self,
        current_snapshot_version: str,
        *,
        server_identity: str | None = None,
    ) -> int:
        """Remove entries made under older relevant configuration snapshots.

        When ``server_identity`` is supplied, invalidation is restricted to that
        server. Otherwise all stale entries are removed.
        """

        current_snapshot_version = _non_empty(
            current_snapshot_version, "current_snapshot_version"
        )
        if server_identity is not None:
            server_identity = _non_empty(server_identity, "server_identity")
        return self._remove_matching(
            lambda scoped: (
                scoped.key.configuration_snapshot_version
                != current_snapshot_version
                and (
                    server_identity is None
                    or scoped.key.server_identity == server_identity
                )
            )
        )

    def clear_session(self, session_id: str) -> int:
        """Remove all sensitive entries belonging to one closed Session."""

        session_id = _non_empty(session_id, "session_id")
        return self._remove_matching(lambda scoped: scoped.session_id == session_id)

    def clear(self) -> int:
        """Remove all entries and return the number removed."""

        with self._lock:
            removed = len(self._entries)
            self._entries.clear()
            return removed

    @staticmethod
    def _scope(
        key: SessionCacheKey,
        *,
        sensitive: bool,
        session_id: str | None,
    ) -> _ScopedCacheKey:
        if not isinstance(key, SessionCacheKey):
            raise ModelValidationError("key must be SessionCacheKey")
        if not isinstance(sensitive, bool):
            raise ModelValidationError("sensitive must be a boolean")
        if sensitive:
            if session_id is None:
                raise ModelValidationError(
                    "session_id is required for sensitive cache entries"
                )
            return _ScopedCacheKey(key, _non_empty(session_id, "session_id"))
        return _ScopedCacheKey(key, None)

    def _remove_matching(self, predicate: Callable[[_ScopedCacheKey], bool]) -> int:
        with self._lock:
            selected = [key for key in self._entries if predicate(key)]
            for key in selected:
                del self._entries[key]
            return len(selected)
