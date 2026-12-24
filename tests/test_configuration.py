"""Focused tests for strict immutable configuration snapshots."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import re
from typing import Any, Callable

import pytest
from hypothesis import given, settings, strategies as st

from secureprotocol import (
    ConfigurationError,
    ConfigurationSnapshot,
    ConfigurationSnapshotManager,
    ErrorCode,
)


def _configuration() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "policy": {
            "version": "policy-v1",
            "rules": [{"rule_id": "allow-read", "decision": "allow"}],
        },
        "effect_contracts": {
            "version": "effects-v1",
            "contracts": [
                {
                    "operation": "read_note",
                    "version": "read-note-v1",
                    "operation_class": "read_only",
                    "idempotent": True,
                    "requires_approval": False,
                    "status_check_operation": None,
                    "compensation_operation": None,
                    "protected_compensation_fields": [],
                    "recovery_dependencies": [],
                }
            ],
        },
        "detectors": {
            "version": "detectors-v1",
            "detectors": [
                {
                    "detector_id": "heuristic",
                    "version": "1.0",
                    "required": True,
                    "timeout_seconds": 0.5,
                }
            ],
        },
        "redaction": {
            "version": "redaction-v1",
            "capture_payloads": False,
            "max_capture_bytes": 1024,
            "sensitive_fields": ["password", "token"],
        },
        "quota": {
            "version": "quota-v1",
            "max_concurrent_sessions": 2,
            "max_concurrent_operations": 8,
            "max_payload_bytes": 4096,
            "max_findings_per_operation": 10,
            "max_audit_events_per_operation": 20,
            "max_queue_size": 16,
            "max_journal_bytes": 1_000_000,
        },
        "cache": {
            "version": "cache-v1",
            "enabled": True,
            "max_entries": 128,
            "sensitive_session_only": True,
        },
        "launch": {
            "version": "launch-v1",
            "spec": {
                "executable": "/usr/bin/python3",
                "arguments": ["-m", "example_server"],
                "working_directory": "/tmp",
                "allowed_environment_names": ["PATH", "LANG"],
                "max_runtime_seconds": 30,
                "max_message_bytes": 4096,
                "max_stderr_bytes": 2048,
                "max_stderr_bytes_per_second": 512,
            },
            "policy": {
                "allowed_executables": ["/usr/bin/python3"],
                "allowed_working_directories": ["/tmp"],
                "allowed_argument_vectors": [["-m", "example_server"]],
            },
        },
        "latency": {
            "version": "latency-v1",
            "total_seconds": 10,
            "stage_seconds": {
                "policy": 1,
                "inspection": 2,
                "journal": 2,
                "dispatch": 5,
                "response": 2,
            },
        },
    }


def test_snapshot_is_deeply_immutable_and_copies_source_configuration() -> None:
    source = _configuration()
    snapshot = ConfigurationSnapshot.from_document(source)

    source["policy"]["rules"][0]["decision"] = "deny"
    source["redaction"]["sensitive_fields"].append("new-secret")

    assert snapshot.policy["rules"][0]["decision"] == "allow"
    assert snapshot.redaction["sensitive_fields"] == ("password", "token")
    assert set(snapshot.section_versions) == {
        "policy",
        "effect_contracts",
        "detectors",
        "redaction",
        "quota",
        "cache",
        "launch",
        "latency",
    }
    with pytest.raises(TypeError):
        snapshot.policy["version"] = "changed"  # type: ignore[index]
    with pytest.raises(TypeError):
        snapshot.policy["rules"][0]["decision"] = "changed"  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        snapshot.version = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    "change",
    [
        lambda document: document["policy"]["rules"].append(
            {"rule_id": "second", "decision": "deny"}
        ),
        lambda document: document["effect_contracts"]["contracts"][0].update(
            {"idempotent": False}
        ),
        lambda document: document["detectors"]["detectors"][0].update(
            {"required": False}
        ),
        lambda document: document["redaction"].update({"capture_payloads": True}),
        lambda document: document["quota"].update({"max_queue_size": 17}),
        lambda document: document["cache"].update({"max_entries": 129}),
        lambda document: document["launch"]["spec"].update(
            {"max_runtime_seconds": 31}
        ),
        lambda document: document["latency"].update({"total_seconds": 11}),
    ],
    ids=[
        "policy",
        "effect-contracts",
        "detectors",
        "redaction",
        "quota",
        "cache",
        "launch",
        "latency",
    ],
)
def test_every_relevant_section_change_creates_a_new_snapshot_version(
    change: Callable[[dict[str, Any]], None],
) -> None:
    original = ConfigurationSnapshot.from_document(_configuration())
    changed_document = _configuration()
    change(changed_document)

    changed = ConfigurationSnapshot.from_document(changed_document)

    assert changed.version != original.version
    assert original.policy["rules"][0]["decision"] == "allow"


def test_irrelevant_json_formatting_and_key_order_reuses_snapshot(
    tmp_path: Path,
) -> None:
    path = tmp_path / "configuration.json"
    document = _configuration()
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    manager = ConfigurationSnapshotManager()
    first = manager.reload_file(path)

    path.write_text(json.dumps(document, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    second = manager.reload_file(path)

    assert second is first
    assert second.version == first.version


def test_atomic_reload_keeps_prior_snapshot_diagnostic_only_after_failure(
    tmp_path: Path,
) -> None:
    path = tmp_path / "configuration.json"
    path.write_text(json.dumps(_configuration()), encoding="utf-8")
    manager = ConfigurationSnapshotManager()
    valid = manager.reload_file(path)

    path.write_text('{"schema_version": 1, "policy": ', encoding="utf-8")
    with pytest.raises(ConfigurationError, match="malformed JSON"):
        manager.reload_file(path)

    assert manager.last_valid is valid
    assert manager.fail_closed is True
    with pytest.raises(ConfigurationError) as captured:
        manager.capture_snapshot()
    assert captured.value.code is ErrorCode.CONFIGURATION_INVALID


@pytest.mark.parametrize(
    "partial_document",
    [
        {},
        {key: value for key, value in _configuration().items() if key != "latency"},
    ],
    ids=["empty-object", "missing-required-section"],
)
def test_partial_configuration_documents_are_rejected(
    partial_document: dict[str, Any],
    tmp_path: Path,
) -> None:
    path = tmp_path / "configuration.json"
    path.write_text(json.dumps(partial_document), encoding="utf-8")
    manager = ConfigurationSnapshotManager()

    with pytest.raises(ConfigurationError, match="missing required fields"):
        manager.reload_file(path)

    assert manager.last_valid is None
    assert manager.fail_closed is True


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda document: document.update({"unexpected": True}), "configuration contains unknown"),
        (
            lambda document: document["policy"].update({"unexpected": True}),
            "policy contains unknown",
        ),
        (
            lambda document: document["detectors"]["detectors"][0].update(
                {"unexpected": True}
            ),
            "detectors.detectors[0] contains unknown",
        ),
        (
            lambda document: document["launch"]["spec"].update({"shell": True}),
            "launch.spec contains unknown",
        ),
    ],
)
def test_unknown_fields_are_rejected_at_every_configuration_boundary(
    mutate: Callable[[dict[str, Any]], None], message: str
) -> None:
    document = _configuration()
    mutate(document)

    with pytest.raises(ConfigurationError, match=re.escape(message)):
        ConfigurationSnapshot.from_document(document)


def test_malformed_semantic_configuration_is_rejected() -> None:
    document = _configuration()
    document["latency"]["stage_seconds"]["dispatch"] = 20

    with pytest.raises(ConfigurationError, match="invalid deadline budgets"):
        ConfigurationSnapshot.from_document(document)


def test_duplicate_json_fields_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "configuration.json"
    serialized = json.dumps(_configuration())
    duplicate = serialized.replace(
        '"schema_version": 1,',
        '"schema_version": 1, "schema_version": 1,',
        1,
    )
    path.write_text(duplicate, encoding="utf-8")

    with pytest.raises(ConfigurationError, match="duplicate field: schema_version"):
        ConfigurationSnapshotManager().reload_file(path)


def test_manager_is_fail_closed_until_complete_valid_reload() -> None:
    manager = ConfigurationSnapshotManager()

    with pytest.raises(ConfigurationError, match="not been loaded"):
        manager.capture_snapshot()

    incomplete = _configuration()
    del incomplete["quota"]
    with pytest.raises(ConfigurationError):
        manager.load_document(incomplete)
    with pytest.raises(ConfigurationError):
        manager.capture_snapshot()

    recovered = manager.load_document(_configuration())

    assert manager.fail_closed is False
    assert manager.capture_snapshot() is recovered


def test_snapshot_serialization_returns_an_independent_complete_document() -> None:
    snapshot = ConfigurationSnapshot.from_document(_configuration())

    serialized = snapshot.to_dict()
    serialized["policy"]["rules"][0]["decision"] = "deny"

    assert serialized["snapshot_version"] == snapshot.version
    assert snapshot.policy["rules"][0]["decision"] == "allow"


@given(
    changed_section=st.sampled_from(
        (
            "policy",
            "effect_contracts",
            "detectors",
            "redaction",
            "quota",
            "cache",
            "launch",
            "latency",
        )
    ),
    version_suffix=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=16
    ),
    secret_suffix=st.text(
        alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=1, max_size=16
    ),
    output_channel=st.sampled_from(
        ("exception", "snapshot", "representation", "section_versions")
    ),
)
@settings(max_examples=100, deadline=None)
def test_property_23_configuration_is_immutable_versioned_and_key_safe(
    changed_section: str,
    version_suffix: str,
    secret_suffix: str,
    output_channel: str,
) -> None:
    """Property 23: snapshots stay immutable, versioned, and key-safe.

    **Validates: Requirements 16.1, 16.2, 16.3, 16.5**
    """
    source = _configuration()
    manager = ConfigurationSnapshotManager()
    original = manager.load_document(source)
    original_document = original.to_dict()

    changed_document = deepcopy(source)
    generated_version = f"generated-{changed_section}-{version_suffix}"
    changed_document[changed_section]["version"] = generated_version
    changed = manager.load_document(changed_document)

    assert changed.version != original.version
    assert original.to_dict() == original_document
    assert changed.section_versions[changed_section] == generated_version

    changed_document[changed_section]["version"] = "mutated-after-publication"
    exported = changed.to_dict()
    exported[changed_section]["version"] = "mutated-export"
    assert changed.section_versions[changed_section] == generated_version
    assert original.to_dict() == original_document

    key_material = f"__KEY_MATERIAL_{secret_suffix}__"
    invalid_document = deepcopy(source)
    invalid_document[changed_section]["key_material"] = key_material
    with pytest.raises(ConfigurationError) as invalid_error:
        manager.load_document(invalid_document)

    assert manager.fail_closed is True
    assert manager.last_valid is changed
    with pytest.raises(ConfigurationError) as capture_error:
        manager.capture_snapshot()

    channels = {
        "exception": f"{invalid_error.value} {capture_error.value}",
        "snapshot": json.dumps(manager.last_valid.to_dict(), sort_keys=True),
        "representation": repr(manager.last_valid),
        "section_versions": repr(dict(manager.last_valid.section_versions)),
    }
    assert key_material not in channels[output_channel]
    assert all(key_material not in value for value in channels.values())
