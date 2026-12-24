"""Focused tests for StateAdapter checkpoints."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import anyio
import json

import pytest
from hypothesis import given, settings, strategies as st

from secureprotocol import (
    Checkpoint,
    InMemoryStateAdapter,
    ModelValidationError,
    ProtectedDataKind,
    ProtectedDataReference,
    RecoveryRequiredError,
    SecurityProviderAccess,
    StateAdapter,
    StateVersionConflictError,
)


class MemoryProtectedStorage:
    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}
        self.calls: list[tuple[ProtectedDataKind, bytes, datetime | None]] = []

    async def store(
        self,
        data: bytes,
        *,
        kind: ProtectedDataKind,
        retention_until: datetime | None = None,
    ) -> ProtectedDataReference:
        reference_id = f"checkpoint-{len(self.values)}"
        self.values[reference_id] = bytes(data)
        self.calls.append((kind, bytes(data), retention_until))
        return ProtectedDataReference(reference_id, kind, retention_until)

    async def retrieve(self, reference: ProtectedDataReference) -> bytes:
        return self.values[reference.reference_id]

    async def delete(self, reference: ProtectedDataReference) -> None:
        del self.values[reference.reference_id]


class FailingProtectedStorage:
    async def store(
        self,
        data: bytes,
        *,
        kind: ProtectedDataKind,
        retention_until: datetime | None = None,
    ) -> ProtectedDataReference:
        raise RuntimeError("storage failure")

    async def retrieve(self, reference: ProtectedDataReference) -> bytes:
        raise RuntimeError("storage failure")

    async def delete(self, reference: ProtectedDataReference) -> None:
        raise RuntimeError("storage failure")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_checkpoint_round_trip_is_immutable_and_adapter_conforms_to_contract() -> None:
    adapter = InMemoryStateAdapter({"count": 1, "nested": {"items": ["a"]}})

    checkpoint = await adapter.capture()
    serialized = checkpoint.to_dict()

    assert isinstance(adapter, StateAdapter)
    assert Checkpoint.from_dict(json.loads(json.dumps(serialized))) == checkpoint
    with pytest.raises(TypeError):
        checkpoint.state["count"] = 2  # type: ignore[index]
    await adapter.set_state({"count": 2, "nested": {"items": ["changed"]}})
    assert checkpoint.state == {"count": 1, "nested": {"items": ("a",)}}


@pytest.mark.anyio
async def test_state_mutations_and_successful_restore_advance_versions() -> None:
    adapter = InMemoryStateAdapter({"status": "ready"})
    checkpoint = await adapter.capture()

    assert checkpoint.version == 0
    assert await adapter.restore(checkpoint, expected_version=checkpoint.version) == 1
    assert adapter.version == 1
    assert adapter.state == {"status": "ready"}
    assert await adapter.set_state({"status": "updated"}) == 2
    assert adapter.version == 2


@pytest.mark.anyio
async def test_restore_rejects_version_conflicts_without_overwriting_current_state() -> None:
    adapter = InMemoryStateAdapter({"step": "before"})
    checkpoint = await adapter.capture()
    await adapter.set_state({"step": "newer"})

    with pytest.raises(StateVersionConflictError) as conflict:
        await adapter.restore(checkpoint, expected_version=checkpoint.version)

    assert conflict.value.code.value == "recovery_required"
    assert adapter.state == {"step": "newer"}
    assert adapter.version == 1


def test_invalid_or_partial_checkpoint_snapshots_are_rejected() -> None:
    with pytest.raises(ModelValidationError):
        Checkpoint.from_dict({"version": 0})
    with pytest.raises(ModelValidationError):
        Checkpoint(version=-1, state={})
    with pytest.raises(ModelValidationError):
        Checkpoint(
            version=0,
            state={"public": "value"},
            excluded_secret_fields=("public",),
        )
    with pytest.raises(ModelValidationError):
        Checkpoint.from_dict(
            {
                "version": 0,
                "state": {},
                "protected_secrets": {"token": "not-a-reference"},
                "excluded_secret_fields": [],
            }
        )


@pytest.mark.anyio
async def test_unprotected_declared_secrets_are_excluded_from_checkpoint_metadata() -> None:
    secret = b"agent-key-material"
    adapter = InMemoryStateAdapter(
        {"task": "prepare", "api_key": secret}, secret_fields=("api_key",)
    )

    checkpoint = await adapter.capture()
    rendered = json.dumps(checkpoint.to_dict())

    assert checkpoint.state == {"task": "prepare"}
    assert checkpoint.protected_secrets == {}
    assert checkpoint.excluded_secret_fields == ("api_key",)
    assert secret.decode() not in rendered
    assert secret.decode() not in repr(checkpoint)


@pytest.mark.anyio
async def test_protected_secret_declarations_route_values_to_application_storage() -> None:
    storage = MemoryProtectedStorage()
    access = SecurityProviderAccess(protected_storage=storage)
    expiration = datetime.now(timezone.utc) + timedelta(days=1)
    secret = b"agent-key-material"
    adapter = InMemoryStateAdapter(
        {"task": "prepare", "api_key": secret},
        protected_secret_fields=("api_key",),
        security_providers=access,
        retention_until=expiration,
    )

    checkpoint = await adapter.capture()
    serialized = json.dumps(checkpoint.to_dict())

    assert adapter.declares_protected_secret_storage
    assert adapter.protected_secret_fields == frozenset({"api_key"})
    assert checkpoint.state == {"task": "prepare"}
    assert checkpoint.excluded_secret_fields == ()
    assert set(checkpoint.protected_secrets) == {"api_key"}
    assert storage.calls == [(ProtectedDataKind.CHECKPOINT, b"bytes:" + secret, expiration)]
    assert secret.decode() not in serialized

    restorer = InMemoryStateAdapter(
        {"task": "other"},
        protected_secret_fields=("api_key",),
        security_providers=access,
    )
    await restorer.restore(checkpoint, expected_version=0)
    assert restorer.state == {"task": "prepare", "api_key": secret}


@pytest.mark.anyio
async def test_missing_or_failing_protected_storage_fails_without_a_checkpoint_or_state_change() -> None:
    secret = b"do-not-leak"
    unavailable = InMemoryStateAdapter(
        {"api_key": secret}, protected_secret_fields=("api_key",)
    )
    failing = InMemoryStateAdapter(
        {"api_key": secret},
        protected_secret_fields=("api_key",),
        security_providers=SecurityProviderAccess(protected_storage=FailingProtectedStorage()),
    )

    with pytest.raises(RecoveryRequiredError) as unavailable_error:
        await unavailable.capture()
    with pytest.raises(RecoveryRequiredError) as failing_error:
        await failing.capture()

    assert secret.decode() not in str(unavailable_error.value)
    assert secret.decode() not in str(failing_error.value)
    assert unavailable.state == {"api_key": secret}
    assert failing.state == {"api_key": secret}


_state_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-10_000, max_value=10_000),
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", max_size=32),
)
_state_strategy = st.fixed_dictionaries(
    {
        "count": _state_scalars,
        "status": _state_scalars,
        "history": st.lists(_state_scalars, max_size=4),
    }
)


@given(
    checkpoint_state=_state_strategy,
    current_state=_state_strategy,
    checkpoint_version=st.integers(min_value=0, max_value=20),
    marked_secret=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyz0123456789",
        min_size=1,
        max_size=32,
    ),
)
@settings(max_examples=100, deadline=None)
def test_property_16_checkpoint_conflicts_preserve_current_state_and_exclude_unprotected_secrets(
    checkpoint_state: dict[str, object],
    current_state: dict[str, object],
    checkpoint_version: int,
    marked_secret: str,
) -> None:
    """**Validates: Requirements 10.3, 10.6**"""

    async def scenario() -> None:
        secret_name = "agent_key"
        secret = f"secret-{marked_secret}".encode("utf-8")
        adapter = InMemoryStateAdapter(
            {**checkpoint_state, secret_name: secret}, secret_fields=(secret_name,)
        )

        # Generate checkpoint versions through real state transitions before capture.
        for _ in range(checkpoint_version):
            await adapter.set_state({**checkpoint_state, secret_name: secret})
        checkpoint = await adapter.capture()

        assert checkpoint.version == checkpoint_version
        assert checkpoint.to_dict()["state"] == checkpoint_state
        assert checkpoint.protected_secrets == {}
        assert checkpoint.excluded_secret_fields == (secret_name,)
        checkpoint_metadata = json.dumps(checkpoint.to_dict())
        assert secret.decode("utf-8") not in checkpoint_metadata
        assert secret.decode("utf-8") not in repr(checkpoint)

        # A concurrent update moves the version forward. Restore must fail without
        # replacing either the current public state or the marked secret.
        current = {**current_state, secret_name: secret}
        await adapter.set_state(current)
        expected_current = adapter.state
        expected_version = adapter.version

        with pytest.raises(StateVersionConflictError):
            await adapter.restore(checkpoint, expected_version=checkpoint.version)

        assert adapter.version == expected_version
        assert adapter.state == expected_current

    anyio.run(scenario)
