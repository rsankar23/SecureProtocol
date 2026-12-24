"""Versioned application-state checkpoints.

The adapter contract deliberately keeps checkpointing independent from transaction
and journal orchestration.  A later coordinator can capture a checkpoint before
an Agent-state mutation and turn restore failures into reconciliation work.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
import json
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from .errors import ModelValidationError, RecoveryRequiredError, StateVersionConflictError
from .providers import (
    ProtectedDataKind,
    ProtectedDataReference,
    SecurityProviderAccess,
)

JsonScalar = None | bool | int | float | str
JsonValue = JsonScalar | tuple["JsonValue", ...] | Mapping[str, "JsonValue"]
StateValue = JsonValue | bytes


def _non_empty_name(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ModelValidationError(f"{field_name} must be a non-empty string")
    return value


def _version(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelValidationError(f"{field_name} must be a non-negative integer")
    return value


def _field_names(value: Iterable[str], field_name: str) -> frozenset[str]:
    if isinstance(value, str):
        raise ModelValidationError(f"{field_name} must be a collection of field names")
    try:
        names = frozenset(_non_empty_name(item, field_name) for item in value)
    except TypeError as exc:
        raise ModelValidationError(f"{field_name} must be a collection of field names") from exc
    return names


def _freeze_json(value: object, field_name: str) -> JsonValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ModelValidationError(f"{field_name} must not contain non-finite numbers")
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, field_name) for item in value)
    if isinstance(value, Mapping):
        frozen: dict[str, JsonValue] = {}
        for key, item in value.items():
            frozen[_non_empty_name(key, f"{field_name} keys")] = _freeze_json(item, field_name)
        return MappingProxyType(frozen)
    raise ModelValidationError(f"{field_name} must contain only JSON-compatible values")


def _freeze_state(
    value: Mapping[str, object],
    *,
    secret_fields: frozenset[str],
    field_name: str,
) -> Mapping[str, StateValue]:
    if not isinstance(value, Mapping):
        raise ModelValidationError(f"{field_name} must be a mapping")
    frozen: dict[str, StateValue] = {}
    for key, item in value.items():
        name = _non_empty_name(key, f"{field_name} keys")
        if name in secret_fields and isinstance(item, bytes):
            frozen[name] = bytes(item)
        else:
            frozen[name] = _freeze_json(item, f"{field_name}.{name}")
    return MappingProxyType(frozen)


def _thaw_json(value: JsonValue) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _thaw_state(value: Mapping[str, StateValue]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, item in value.items():
        result[key] = bytes(item) if isinstance(item, bytes) else _thaw_json(item)
    return result


def _serialize_secret(value: StateValue) -> bytes:
    if isinstance(value, bytes):
        return b"bytes:" + value
    return b"json:" + json.dumps(
        _thaw_json(value), ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def _deserialize_secret(value: bytes) -> StateValue:
    if value.startswith(b"bytes:"):
        return bytes(value[6:])
    if not value.startswith(b"json:"):
        raise RecoveryRequiredError("Protected checkpoint data is invalid")
    try:
        decoded = json.loads(value[5:].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise RecoveryRequiredError("Protected checkpoint data is invalid") from None
    return _freeze_json(decoded, "protected checkpoint data")


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """An immutable versioned state snapshot with opaque secret references.

    ``state`` never contains declared secret values.  ``protected_secrets``
    stores only application-provided opaque references, and
    ``excluded_secret_fields`` records fields intentionally omitted because the
    adapter did not declare protected storage for them.
    """

    version: int
    state: Mapping[str, JsonValue]
    protected_secrets: Mapping[str, ProtectedDataReference] = field(default_factory=dict)
    excluded_secret_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "version", _version(self.version, "version"))
        public_state = _freeze_state(self.state, secret_fields=frozenset(), field_name="state")
        object.__setattr__(self, "state", MappingProxyType(dict(public_state)))

        if not isinstance(self.protected_secrets, Mapping):
            raise ModelValidationError("protected_secrets must be a mapping")
        protected: dict[str, ProtectedDataReference] = {}
        for key, reference in self.protected_secrets.items():
            name = _non_empty_name(key, "protected_secrets keys")
            if not isinstance(reference, ProtectedDataReference):
                raise ModelValidationError("protected_secrets values must be protected-data references")
            if reference.kind is not ProtectedDataKind.CHECKPOINT:
                raise ModelValidationError("protected_secrets must reference checkpoint storage")
            protected[name] = reference
        object.__setattr__(self, "protected_secrets", MappingProxyType(protected))

        excluded = tuple(_non_empty_name(item, "excluded_secret_fields") for item in self.excluded_secret_fields)
        if len(set(excluded)) != len(excluded):
            raise ModelValidationError("excluded_secret_fields must not contain duplicates")
        object.__setattr__(self, "excluded_secret_fields", excluded)

        public_names = set(self.state)
        protected_names = set(protected)
        excluded_names = set(excluded)
        if public_names & protected_names or public_names & excluded_names or protected_names & excluded_names:
            raise ModelValidationError("checkpoint state and secret declarations must not overlap")

    def to_dict(self) -> dict[str, Any]:
        """Return journal-safe metadata without secret material."""

        return {
            "version": self.version,
            "state": _thaw_state(self.state),
            "protected_secrets": {
                name: reference.to_dict() for name, reference in self.protected_secrets.items()
            },
            "excluded_secret_fields": list(self.excluded_secret_fields),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> Checkpoint:
        """Restore checkpoint metadata while rejecting partial snapshots."""

        expected = {"version", "state", "protected_secrets", "excluded_secret_fields"}
        if not isinstance(value, Mapping) or set(value) != expected:
            raise ModelValidationError("serialized Checkpoint contains missing or unknown fields")
        protected_data = value["protected_secrets"]
        if not isinstance(protected_data, Mapping):
            raise ModelValidationError("protected_secrets must be a mapping")
        protected: dict[str, ProtectedDataReference] = {}
        for key, reference in protected_data.items():
            if not isinstance(reference, Mapping):
                raise ModelValidationError("protected_secrets values must be protected-data references")
            protected[_non_empty_name(key, "protected_secrets keys")] = ProtectedDataReference.from_dict(
                reference
            )
        return cls(
            version=value["version"],
            state=value["state"],
            protected_secrets=protected,
            excluded_secret_fields=value["excluded_secret_fields"],
        )


@runtime_checkable
class StateAdapter(Protocol):
    """Application-owned state adapter with compare-and-restore semantics."""

    @property
    def version(self) -> int:
        """Return the current state version."""

        ...

    @property
    def protected_secret_fields(self) -> frozenset[str]:
        """Return fields explicitly routed to protected storage."""

        ...

    async def capture(self) -> Checkpoint:
        """Capture an immutable checkpoint of the current state."""

        ...

    async def restore(self, checkpoint: Checkpoint, *, expected_version: int) -> int:
        """Restore ``checkpoint`` only when the expected version is current."""

        ...


class InMemoryStateAdapter:
    """Reference StateAdapter for small JSON-compatible Agent state.

    ``secret_fields`` are excluded from checkpoints by default.  Fields named
    in ``protected_secret_fields`` are an explicit declaration that their
    values must be placed in application-supplied ``ProtectedStorage``; these
    fields are never retained in checkpoint metadata.
    """

    def __init__(
        self,
        initial_state: Mapping[str, object] | None = None,
        *,
        secret_fields: Iterable[str] = (),
        protected_secret_fields: Iterable[str] = (),
        security_providers: SecurityProviderAccess | None = None,
        retention_until: datetime | None = None,
    ) -> None:
        protected = _field_names(protected_secret_fields, "protected_secret_fields")
        secret = _field_names(secret_fields, "secret_fields") | protected
        if retention_until is not None and (
            not isinstance(retention_until, datetime)
            or retention_until.tzinfo is None
            or retention_until.utcoffset() is None
        ):
            raise ModelValidationError("retention_until must be timezone-aware")
        self._secret_fields = secret
        self._protected_secret_fields = protected
        self._security_providers = security_providers or SecurityProviderAccess()
        self._retention_until = retention_until
        self._state = _freeze_state(
            initial_state or {}, secret_fields=self._secret_fields, field_name="initial_state"
        )
        self._version = 0
        self._lock = asyncio.Lock()

    @property
    def version(self) -> int:
        """Return the current monotonically increasing state version."""

        return self._version

    @property
    def protected_secret_fields(self) -> frozenset[str]:
        """Return explicitly protected secret-field declarations."""

        return self._protected_secret_fields

    @property
    def declares_protected_secret_storage(self) -> bool:
        """Whether this adapter declares any protected-secret routing."""

        return bool(self._protected_secret_fields)

    @property
    def state(self) -> dict[str, Any]:
        """Return a detached copy of current state for application use."""

        return _thaw_state(self._state)

    async def set_state(self, state: Mapping[str, object]) -> int:
        """Replace state and advance its version for test and reference use."""

        frozen = _freeze_state(state, secret_fields=self._secret_fields, field_name="state")
        async with self._lock:
            self._state = frozen
            self._version += 1
            return self._version

    async def capture(self) -> Checkpoint:
        """Capture current state, routing declared secrets outside checkpoint metadata."""

        async with self._lock:
            version = self._version
            state = self._state

        public_state: dict[str, JsonValue] = {}
        protected: dict[str, ProtectedDataReference] = {}
        excluded: list[str] = []
        for name, value in state.items():
            if name not in self._secret_fields:
                public_state[name] = value  # type: ignore[assignment]
            elif name in self._protected_secret_fields:
                protected[name] = await self._security_providers.store_protected(
                    _serialize_secret(value),
                    kind=ProtectedDataKind.CHECKPOINT,
                    retention_until=self._retention_until,
                )
            else:
                excluded.append(name)
        return Checkpoint(
            version=version,
            state=public_state,
            protected_secrets=protected,
            excluded_secret_fields=tuple(sorted(excluded)),
        )

    async def restore(self, checkpoint: Checkpoint, *, expected_version: int) -> int:
        """Restore a checkpoint without overwriting a newer state version.

        The expected version must be the checkpoint's captured version.  The
        check occurs immediately before replacing state, after protected data
        has been retrieved, so provider failures and conflicts leave current
        state untouched.
        """

        if not isinstance(checkpoint, Checkpoint):
            raise ModelValidationError("checkpoint must be a Checkpoint")
        expected = _version(expected_version, "expected_version")
        if expected != checkpoint.version:
            raise ModelValidationError("expected_version must equal checkpoint.version")
        if not set(checkpoint.protected_secrets).issubset(self._protected_secret_fields):
            raise RecoveryRequiredError("Checkpoint requires undeclared protected secret storage")
        if not set(checkpoint.excluded_secret_fields).issubset(self._secret_fields):
            raise RecoveryRequiredError("Checkpoint contains undeclared secret exclusions")
        if set(checkpoint.state) & self._secret_fields:
            raise RecoveryRequiredError("Checkpoint contains secret data in public state")

        restored_secrets: dict[str, StateValue] = {}
        for name, reference in checkpoint.protected_secrets.items():
            data = await self._security_providers.retrieve_protected(reference)
            restored_secrets[name] = _deserialize_secret(data)

        async with self._lock:
            if self._version != expected:
                raise StateVersionConflictError("Checkpoint restore version conflict")
            restored: dict[str, StateValue] = dict(checkpoint.state)
            restored.update(restored_secrets)
            for name in checkpoint.excluded_secret_fields:
                if name in self._state:
                    restored[name] = self._state[name]
            self._state = MappingProxyType(restored)
            self._version += 1
            return self._version


__all__ = ["Checkpoint", "InMemoryStateAdapter", "StateAdapter"]
