"""Focused tests for application-supplied key and protected-storage contracts."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import subprocess
import sys
import traceback

import pytest

from secureprotocol import (
    KeyProvider,
    KeyPurpose,
    KeyUnavailableError,
    ProtectedDataKind,
    ProtectedDataReference,
    ProtectedStorage,
    RecoveryRequiredError,
    SecurityProviderAccess,
)

_SECRET_KEY = b"key-material-that-must-never-leak-0123456789"


class FakeKeyProvider:
    def __init__(self, key: bytes = _SECRET_KEY) -> None:
        self.key = key
        self.requests: list[KeyPurpose] = []

    async def get_key(self, purpose: KeyPurpose) -> bytes:
        self.requests.append(purpose)
        return self.key


class MemoryProtectedStorage:
    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}

    async def store(
        self,
        data: bytes,
        *,
        kind: ProtectedDataKind,
        retention_until: datetime | None = None,
    ) -> ProtectedDataReference:
        reference_id = f"reference-{len(self.values)}"
        self.values[reference_id] = bytes(data)
        return ProtectedDataReference(reference_id, kind, retention_until)

    async def retrieve(self, reference: ProtectedDataReference) -> bytes:
        return self.values[reference.reference_id]

    async def delete(self, reference: ProtectedDataReference) -> None:
        del self.values[reference.reference_id]


class LeakingKeyProvider:
    async def get_key(self, purpose: KeyPurpose) -> bytes:
        raise RuntimeError(f"provider exposed {_SECRET_KEY.decode()}")


class LeakingProtectedStorage(MemoryProtectedStorage):
    async def store(
        self,
        data: bytes,
        *,
        kind: ProtectedDataKind,
        retention_until: datetime | None = None,
    ) -> ProtectedDataReference:
        raise RuntimeError(f"provider exposed {data.decode(errors='replace')}")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def test_fake_providers_satisfy_runtime_contracts() -> None:
    assert isinstance(FakeKeyProvider(), KeyProvider)
    assert isinstance(MemoryProtectedStorage(), ProtectedStorage)


@pytest.mark.anyio
async def test_key_provider_retrieves_purpose_specific_key_without_retaining_it() -> None:
    provider = FakeKeyProvider()
    access = SecurityProviderAccess(key_provider=provider)

    key = await access.get_key(KeyPurpose.AUDIT_INTEGRITY)

    assert key == _SECRET_KEY
    assert provider.requests == [KeyPurpose.AUDIT_INTEGRITY]
    assert not hasattr(access, "key")
    assert _SECRET_KEY.decode() not in repr(access)


@pytest.mark.anyio
async def test_protected_storage_round_trip_returns_only_opaque_metadata() -> None:
    storage = MemoryProtectedStorage()
    access = SecurityProviderAccess(protected_storage=storage)
    expires = datetime.now(timezone.utc) + timedelta(days=7)
    protected_data = b"checkpoint-secret"

    reference = await access.store_protected(
        protected_data,
        kind=ProtectedDataKind.CHECKPOINT,
        retention_until=expires,
    )

    assert reference.kind is ProtectedDataKind.CHECKPOINT
    assert await access.retrieve_protected(reference) == protected_data
    serialized = json.dumps(reference.to_dict())
    assert protected_data.decode() not in serialized
    assert ProtectedDataReference.from_dict(json.loads(serialized)) == reference

    await access.delete_protected(reference)
    assert storage.values == {}


@pytest.mark.anyio
async def test_missing_or_invalid_providers_fail_closed_with_stable_errors() -> None:
    access = SecurityProviderAccess()

    with pytest.raises(KeyUnavailableError) as missing_key:
        await access.get_key(KeyPurpose.CANONICAL_ARGUMENTS)
    assert missing_key.value.code.value == "key_unavailable"

    invalid_key_access = SecurityProviderAccess(key_provider=FakeKeyProvider(b"too-short"))
    with pytest.raises(KeyUnavailableError):
        await invalid_key_access.get_key(KeyPurpose.SESSION_RISK)

    with pytest.raises(RecoveryRequiredError) as missing_storage:
        await access.store_protected(
            b"must-not-be-persisted",
            kind=ProtectedDataKind.COMPENSATION,
        )
    assert missing_storage.value.code.value == "recovery_required"


@pytest.mark.anyio
async def test_provider_failures_do_not_leak_keys_or_protected_data(caplog: pytest.LogCaptureFixture) -> None:
    key_text = _SECRET_KEY.decode()
    key_access = SecurityProviderAccess(key_provider=LeakingKeyProvider())

    with pytest.raises(KeyUnavailableError) as key_failure:
        await key_access.get_key(KeyPurpose.AUDIT_INTEGRITY)

    protected_text = "protected-compensation-value"
    protected_access = SecurityProviderAccess(protected_storage=LeakingProtectedStorage())
    with pytest.raises(RecoveryRequiredError) as storage_failure:
        await protected_access.store_protected(
            protected_text.encode(),
            kind=ProtectedDataKind.COMPENSATION,
        )

    public_outputs = "\n".join(
        [
            str(key_failure.value),
            repr(key_failure.value),
            json.dumps(key_failure.value.to_dict()),
            "".join(traceback.format_exception(key_failure.value)),
            str(storage_failure.value),
            repr(storage_failure.value),
            json.dumps(storage_failure.value.to_dict()),
            "".join(traceback.format_exception(storage_failure.value)),
            caplog.text,
        ]
    )
    assert key_text not in public_outputs
    assert protected_text not in public_outputs
    assert key_failure.value.__context__ is None
    assert storage_failure.value.__context__ is None


@pytest.mark.anyio
async def test_key_retrieval_does_not_add_key_material_to_models_logs_or_child_environment(
    caplog: pytest.LogCaptureFixture,
) -> None:
    access = SecurityProviderAccess(key_provider=FakeKeyProvider())
    key = await access.get_key(KeyPurpose.SESSION_RISK)

    reference = ProtectedDataReference("checkpoint-1", ProtectedDataKind.CHECKPOINT)
    model_output = json.dumps(reference.to_dict())
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, os; print(json.dumps(dict(os.environ), sort_keys=True))",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=os.environ.copy(),
    )

    key_text = key.decode()
    assert key_text not in model_output
    assert key_text not in caplog.text
    assert key_text not in child.stdout
    assert all(value != key_text for value in os.environ.values())
