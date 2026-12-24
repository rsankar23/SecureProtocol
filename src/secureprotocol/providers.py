"""Application-supplied interfaces for keys and protected data.

SecureProtocol deliberately provides no filesystem or journal-backed default for
these contracts. Applications must select and configure storage appropriate for
their threat model.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Mapping, Protocol, runtime_checkable

from .errors import KeyUnavailableError, ModelValidationError, RecoveryRequiredError

_MINIMUM_KEY_BYTES = 32


class KeyPurpose(StrEnum):
    """Domain separation labels for SecureProtocol keyed digests."""

    CANONICAL_ARGUMENTS = "canonical_arguments"
    SESSION_RISK = "session_risk"
    AUDIT_INTEGRITY = "audit_integrity"


class ProtectedDataKind(StrEnum):
    """Sensitive data classes that must remain outside the journal."""

    CHECKPOINT = "checkpoint"
    COMPENSATION = "compensation"


@dataclass(frozen=True, slots=True)
class ProtectedDataReference:
    """Opaque, non-secret reference returned by application protected storage."""

    reference_id: str
    kind: ProtectedDataKind
    retention_until: datetime | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.reference_id, str) or not self.reference_id.strip():
            raise ModelValidationError("reference_id must be a non-empty string")
        if not isinstance(self.kind, ProtectedDataKind):
            try:
                object.__setattr__(self, "kind", ProtectedDataKind(self.kind))
            except (TypeError, ValueError) as exc:
                raise ModelValidationError("kind must be a supported protected-data kind") from exc
        if self.retention_until is not None:
            retention_until = self.retention_until
            if isinstance(retention_until, str):
                try:
                    retention_until = datetime.fromisoformat(
                        retention_until.replace("Z", "+00:00")
                    )
                except ValueError as exc:
                    raise ModelValidationError(
                        "retention_until must be an ISO-8601 timestamp"
                    ) from exc
            if (
                not isinstance(retention_until, datetime)
                or retention_until.tzinfo is None
                or retention_until.utcoffset() is None
            ):
                raise ModelValidationError("retention_until must be timezone-aware")
            object.__setattr__(self, "retention_until", retention_until.astimezone(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        """Return non-secret metadata suitable for journal persistence."""

        return {
            "reference_id": self.reference_id,
            "kind": self.kind.value,
            "retention_until": (
                self.retention_until.isoformat().replace("+00:00", "Z")
                if self.retention_until is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProtectedDataReference:
        """Restore a reference while rejecting missing or unknown fields."""

        expected = {"reference_id", "kind", "retention_until"}
        if set(data) != expected:
            raise ModelValidationError(
                "ProtectedDataReference contains missing or unknown fields"
            )
        return cls(
            reference_id=data["reference_id"],
            kind=data["kind"],
            retention_until=data["retention_until"],
        )


@runtime_checkable
class KeyProvider(Protocol):
    """Application-owned source of key material for keyed digests."""

    async def get_key(self, purpose: KeyPurpose) -> bytes:
        """Return key material for ``purpose`` without persisting it in SecureProtocol."""

        ...


@runtime_checkable
class ProtectedStorage(Protocol):
    """Application-owned storage for sensitive recovery data."""

    async def store(
        self,
        data: bytes,
        *,
        kind: ProtectedDataKind,
        retention_until: datetime | None = None,
    ) -> ProtectedDataReference:
        """Store protected bytes and return only an opaque reference."""

        ...

    async def retrieve(self, reference: ProtectedDataReference) -> bytes:
        """Retrieve bytes for an opaque protected-data reference."""

        ...

    async def delete(self, reference: ProtectedDataReference) -> None:
        """Delete protected bytes when their retention policy permits it."""

        ...


class SecurityProviderAccess:
    """Fail-closed access to optional application-supplied security providers.

    Provider exceptions are replaced with stable, secret-free public errors. Key
    bytes are returned to the caller but are never retained by this object.
    """

    __slots__ = ("_key_provider", "_protected_storage")

    def __init__(
        self,
        *,
        key_provider: KeyProvider | None = None,
        protected_storage: ProtectedStorage | None = None,
    ) -> None:
        self._key_provider = key_provider
        self._protected_storage = protected_storage

    def __repr__(self) -> str:
        return (
            "SecurityProviderAccess("
            f"key_provider_configured={self._key_provider is not None}, "
            f"protected_storage_configured={self._protected_storage is not None})"
        )

    async def get_key(self, purpose: KeyPurpose) -> bytes:
        """Retrieve and validate required key material without retaining it."""

        try:
            resolved_purpose = KeyPurpose(purpose)
        except (TypeError, ValueError):
            raise KeyUnavailableError("Required key material is unavailable") from None
        if self._key_provider is None:
            raise KeyUnavailableError("Required key material is unavailable")

        key = await _read_key_without_exception_leak(self._key_provider, resolved_purpose)
        if key is None or len(key) < _MINIMUM_KEY_BYTES:
            raise KeyUnavailableError("Required key material is unavailable")
        return key

    async def store_protected(
        self,
        data: bytes,
        *,
        kind: ProtectedDataKind,
        retention_until: datetime | None = None,
    ) -> ProtectedDataReference:
        """Store sensitive recovery data or fail without exposing the payload."""

        if not isinstance(data, bytes):
            raise RecoveryRequiredError("Protected storage is unavailable")
        try:
            resolved_kind = ProtectedDataKind(kind)
        except (TypeError, ValueError):
            raise RecoveryRequiredError("Protected storage is unavailable") from None
        if retention_until is not None and (
            not isinstance(retention_until, datetime)
            or retention_until.tzinfo is None
            or retention_until.utcoffset() is None
        ):
            raise RecoveryRequiredError("Protected storage is unavailable")
        storage = self._protected_storage
        if storage is None:
            raise RecoveryRequiredError("Protected storage is unavailable")

        reference = await _store_without_exception_leak(
            storage,
            data,
            kind=resolved_kind,
            retention_until=retention_until,
        )
        if not isinstance(reference, ProtectedDataReference) or reference.kind is not resolved_kind:
            raise RecoveryRequiredError("Protected storage is unavailable")
        return reference

    async def retrieve_protected(self, reference: ProtectedDataReference) -> bytes:
        """Retrieve sensitive recovery data or fail with a secret-free error."""

        storage = self._protected_storage
        if storage is None or not isinstance(reference, ProtectedDataReference):
            raise RecoveryRequiredError("Protected storage is unavailable")

        data = await _retrieve_without_exception_leak(storage, reference)
        if not isinstance(data, bytes):
            raise RecoveryRequiredError("Protected storage is unavailable")
        return data

    async def delete_protected(self, reference: ProtectedDataReference) -> None:
        """Delete sensitive recovery data through the configured provider."""

        storage = self._protected_storage
        if storage is None or not isinstance(reference, ProtectedDataReference):
            raise RecoveryRequiredError("Protected storage is unavailable")
        if not await _delete_without_exception_leak(storage, reference):
            raise RecoveryRequiredError("Protected storage is unavailable")


async def _read_key_without_exception_leak(
    provider: KeyProvider, purpose: KeyPurpose
) -> bytes | None:
    try:
        key = await provider.get_key(purpose)
    except Exception:
        return None
    return key if isinstance(key, bytes) else None


async def _store_without_exception_leak(
    storage: ProtectedStorage,
    data: bytes,
    *,
    kind: ProtectedDataKind,
    retention_until: datetime | None,
) -> ProtectedDataReference | None:
    try:
        return await storage.store(
            data,
            kind=kind,
            retention_until=retention_until,
        )
    except Exception:
        return None


async def _retrieve_without_exception_leak(
    storage: ProtectedStorage, reference: ProtectedDataReference
) -> bytes | None:
    try:
        return await storage.retrieve(reference)
    except Exception:
        return None


async def _delete_without_exception_leak(
    storage: ProtectedStorage, reference: ProtectedDataReference
) -> bool:
    try:
        await storage.delete(reference)
    except Exception:
        return False
    return True


__all__ = [
    "KeyProvider",
    "KeyPurpose",
    "ProtectedDataKind",
    "ProtectedDataReference",
    "ProtectedStorage",
    "SecurityProviderAccess",
]
