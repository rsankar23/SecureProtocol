"""Strict, immutable, and atomically published trusted configuration snapshots."""

from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import os
from pathlib import Path
from threading import RLock
from types import MappingProxyType
from typing import Any, Callable, Mapping

from .errors import ConfigurationError, SecureProtocolError
from .launch import LaunchPolicy
from .models import DeadlineBudget, DeadlineStage, EffectContract, LaunchSpec, QuotaLimits

_SCHEMA_VERSION = 1
_SECTION_NAMES = (
    "policy",
    "effect_contracts",
    "detectors",
    "redaction",
    "quota",
    "cache",
    "launch",
    "latency",
)
_ROOT_FIELDS = {"schema_version", *_SECTION_NAMES}


def _error(message: str) -> ConfigurationError:
    return ConfigurationError(message)


def _exact_fields(value: Any, expected: set[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _error(f"{name} must be an object")
    actual = set(value)
    missing = expected - actual
    unknown = actual - expected
    if missing:
        raise _error(f"{name} is missing required fields: {', '.join(sorted(missing))}")
    if unknown:
        raise _error(f"{name} contains unknown fields: {', '.join(sorted(unknown))}")
    return value


def _non_empty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise _error(f"{name} must be a non-empty string")
    return value


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise _error(f"{name} must be a boolean")
    return value


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise _error(f"{name} must be a positive integer")
    return value


def _string_list(value: Any, name: str) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise _error(f"{name} must be an array of strings")
    result = [_non_empty_string(item, name) for item in value]
    if len(set(result)) != len(result):
        raise _error(f"{name} must not contain duplicates")
    return result


def _json_copy(value: Any, name: str) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise _error(f"{name} must not contain non-finite numbers")
        return value
    if isinstance(value, (list, tuple)):
        return [_json_copy(item, name) for item in value]
    if isinstance(value, Mapping):
        copied: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise _error(f"{name} object keys must be strings")
            copied[key] = _json_copy(item, name)
        return copied
    raise _error(f"{name} must contain only JSON-compatible values")


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _version(section: Mapping[str, Any], name: str) -> str:
    return _non_empty_string(section["version"], f"{name}.version")


def _parse_policy(value: Any) -> dict[str, Any]:
    section = _exact_fields(value, {"version", "rules"}, "policy")
    rules = section["rules"]
    if isinstance(rules, (str, bytes)) or not isinstance(rules, (list, tuple)):
        raise _error("policy.rules must be an array")
    normalized_rules: list[dict[str, Any]] = []
    for index, rule in enumerate(rules):
        if not isinstance(rule, Mapping):
            raise _error(f"policy.rules[{index}] must be an object")
        normalized_rules.append(_json_copy(rule, f"policy.rules[{index}]"))
    return {"version": _version(section, "policy"), "rules": normalized_rules}


def _parse_effect_contracts(value: Any) -> dict[str, Any]:
    section = _exact_fields(value, {"version", "contracts"}, "effect_contracts")
    contracts = section["contracts"]
    if isinstance(contracts, (str, bytes)) or not isinstance(contracts, (list, tuple)):
        raise _error("effect_contracts.contracts must be an array")
    normalized: list[dict[str, Any]] = []
    operations: set[str] = set()
    for index, contract_data in enumerate(contracts):
        try:
            contract = EffectContract.from_dict(contract_data)
        except (SecureProtocolError, TypeError, ValueError) as exc:
            raise _error(f"effect_contracts.contracts[{index}] is invalid") from exc
        if contract.operation in operations:
            raise _error("effect_contracts.contracts contains duplicate operations")
        operations.add(contract.operation)
        normalized.append(contract.to_dict())
    return {"version": _version(section, "effect_contracts"), "contracts": normalized}


def _parse_detectors(value: Any) -> dict[str, Any]:
    section = _exact_fields(value, {"version", "detectors"}, "detectors")
    detectors = section["detectors"]
    if isinstance(detectors, (str, bytes)) or not isinstance(detectors, (list, tuple)):
        raise _error("detectors.detectors must be an array")
    expected = {"detector_id", "version", "required", "timeout_seconds"}
    normalized: list[dict[str, Any]] = []
    detector_ids: set[str] = set()
    for index, detector_data in enumerate(detectors):
        detector = _exact_fields(detector_data, expected, f"detectors.detectors[{index}]")
        detector_id = _non_empty_string(
            detector["detector_id"], f"detectors.detectors[{index}].detector_id"
        )
        if detector_id in detector_ids:
            raise _error("detectors.detectors contains duplicate detector_id values")
        detector_ids.add(detector_id)
        timeout = detector["timeout_seconds"]
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise _error(f"detectors.detectors[{index}].timeout_seconds must be positive")
        normalized.append(
            {
                "detector_id": detector_id,
                "version": _non_empty_string(
                    detector["version"], f"detectors.detectors[{index}].version"
                ),
                "required": _boolean(
                    detector["required"], f"detectors.detectors[{index}].required"
                ),
                "timeout_seconds": float(timeout),
            }
        )
    return {"version": _version(section, "detectors"), "detectors": normalized}


def _parse_redaction(value: Any) -> dict[str, Any]:
    expected = {"version", "capture_payloads", "max_capture_bytes", "sensitive_fields"}
    section = _exact_fields(value, expected, "redaction")
    return {
        "version": _version(section, "redaction"),
        "capture_payloads": _boolean(section["capture_payloads"], "redaction.capture_payloads"),
        "max_capture_bytes": _positive_integer(
            section["max_capture_bytes"], "redaction.max_capture_bytes"
        ),
        "sensitive_fields": _string_list(
            section["sensitive_fields"], "redaction.sensitive_fields"
        ),
    }


def _parse_quota(value: Any) -> dict[str, Any]:
    model_fields = {field.name for field in fields(QuotaLimits)}
    section = _exact_fields(value, {"version", *model_fields}, "quota")
    try:
        limits = QuotaLimits.from_dict({name: section[name] for name in model_fields})
    except (SecureProtocolError, TypeError, ValueError) as exc:
        raise _error("quota contains invalid limits") from exc
    return {"version": _version(section, "quota"), **limits.to_dict()}


def _parse_cache(value: Any) -> dict[str, Any]:
    expected = {"version", "enabled", "max_entries", "sensitive_session_only"}
    section = _exact_fields(value, expected, "cache")
    return {
        "version": _version(section, "cache"),
        "enabled": _boolean(section["enabled"], "cache.enabled"),
        "max_entries": _positive_integer(section["max_entries"], "cache.max_entries"),
        "sensitive_session_only": _boolean(
            section["sensitive_session_only"], "cache.sensitive_session_only"
        ),
    }


def _parse_launch(value: Any) -> dict[str, Any]:
    spec_fields = {field.name for field in fields(LaunchSpec)}
    policy_fields = {
        "allowed_executables",
        "allowed_working_directories",
        "allowed_argument_vectors",
    }
    section = _exact_fields(value, {"version", "spec", "policy"}, "launch")
    spec_data = _exact_fields(section["spec"], spec_fields, "launch.spec")
    policy_data = _exact_fields(section["policy"], policy_fields, "launch.policy")
    try:
        spec = LaunchSpec.from_dict(spec_data)
        policy = LaunchPolicy(
            allowed_executables=policy_data["allowed_executables"],
            allowed_working_directories=policy_data["allowed_working_directories"],
            allowed_argument_vectors=policy_data["allowed_argument_vectors"],
        )
    except (SecureProtocolError, TypeError, ValueError) as exc:
        raise _error("launch contains an invalid specification or policy") from exc
    return {
        "version": _version(section, "launch"),
        "spec": spec.to_dict(),
        "policy": {
            "allowed_executables": list(policy.allowed_executables),
            "allowed_working_directories": list(policy.allowed_working_directories),
            "allowed_argument_vectors": [list(vector) for vector in policy.allowed_argument_vectors],
        },
    }


def _parse_latency(value: Any) -> dict[str, Any]:
    section = _exact_fields(value, {"version", "total_seconds", "stage_seconds"}, "latency")
    stage_seconds = section["stage_seconds"]
    if not isinstance(stage_seconds, Mapping):
        raise _error("latency.stage_seconds must be an object")
    expected_stages = {stage.value for stage in DeadlineStage}
    _exact_fields(stage_seconds, expected_stages, "latency.stage_seconds")
    try:
        budget = DeadlineBudget(
            total_seconds=section["total_seconds"],
            stage_seconds=stage_seconds,
        )
    except (SecureProtocolError, TypeError, ValueError) as exc:
        raise _error("latency contains invalid deadline budgets") from exc
    normalized = budget.to_dict()
    return {
        "version": _version(section, "latency"),
        "total_seconds": normalized["total_seconds"],
        "stage_seconds": normalized["stage_seconds"],
    }


_SECTION_PARSERS: dict[str, Callable[[Any], dict[str, Any]]] = {
    "policy": _parse_policy,
    "effect_contracts": _parse_effect_contracts,
    "detectors": _parse_detectors,
    "redaction": _parse_redaction,
    "quota": _parse_quota,
    "cache": _parse_cache,
    "launch": _parse_launch,
    "latency": _parse_latency,
}


@dataclass(frozen=True, slots=True)
class ConfigurationSnapshot:
    """One deeply immutable, validated view of all trusted configuration."""

    version: str
    schema_version: int
    policy: Mapping[str, Any]
    effect_contracts: Mapping[str, Any]
    detectors: Mapping[str, Any]
    redaction: Mapping[str, Any]
    quota: Mapping[str, Any]
    cache: Mapping[str, Any]
    launch: Mapping[str, Any]
    latency: Mapping[str, Any]

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> ConfigurationSnapshot:
        """Strictly validate a complete configuration document."""

        root = _exact_fields(document, _ROOT_FIELDS, "configuration")
        if root["schema_version"] != _SCHEMA_VERSION:
            raise _error(f"configuration.schema_version must be {_SCHEMA_VERSION}")
        normalized: dict[str, Any] = {"schema_version": _SCHEMA_VERSION}
        for section_name in _SECTION_NAMES:
            normalized[section_name] = _SECTION_PARSERS[section_name](root[section_name])
        canonical = json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        snapshot_version = hashlib.sha256(canonical).hexdigest()
        frozen = {name: _freeze(normalized[name]) for name in _SECTION_NAMES}
        return cls(
            version=snapshot_version,
            schema_version=_SCHEMA_VERSION,
            **frozen,
        )

    @property
    def section_versions(self) -> Mapping[str, str]:
        """Return immutable component versions bound into this snapshot."""

        return MappingProxyType(
            {name: getattr(self, name)["version"] for name in _SECTION_NAMES}
        )

    def to_dict(self) -> dict[str, Any]:
        """Return an independent JSON-compatible representation."""

        return {
            "snapshot_version": self.version,
            "schema_version": self.schema_version,
            **{name: _thaw(getattr(self, name)) for name in _SECTION_NAMES},
        }


class ConfigurationSnapshotManager:
    """Atomically validate and publish configuration snapshots.

    A failed load never publishes a partial candidate. It marks the manager
    fail-closed until a complete valid document is loaded. The prior valid
    snapshot remains available only for diagnostics through ``last_valid``.
    """

    def __init__(self) -> None:
        self._lock = RLock()
        self._last_valid: ConfigurationSnapshot | None = None
        self._load_error: str | None = "configuration has not been loaded"

    @property
    def fail_closed(self) -> bool:
        with self._lock:
            return self._load_error is not None

    @property
    def last_valid(self) -> ConfigurationSnapshot | None:
        with self._lock:
            return self._last_valid

    def capture_snapshot(self) -> ConfigurationSnapshot:
        """Capture the current complete snapshot or deny while invalid."""

        with self._lock:
            if self._load_error is not None or self._last_valid is None:
                raise _error(self._load_error or "configuration is unavailable")
            return self._last_valid

    def load_document(self, document: Mapping[str, Any]) -> ConfigurationSnapshot:
        """Validate a complete document before atomically publishing it."""

        try:
            candidate = ConfigurationSnapshot.from_document(document)
        except ConfigurationError as exc:
            self._mark_invalid(str(exc))
            raise
        return self._publish(candidate)

    def reload_file(self, path: str | os.PathLike[str]) -> ConfigurationSnapshot:
        """Read one stable UTF-8 JSON file and atomically publish it."""

        try:
            raw = self._read_stable_bytes(Path(path))
            document = _decode_json_document(raw)
            candidate = ConfigurationSnapshot.from_document(document)
        except ConfigurationError as exc:
            self._mark_invalid(str(exc))
            raise
        return self._publish(candidate)

    def _publish(self, candidate: ConfigurationSnapshot) -> ConfigurationSnapshot:
        with self._lock:
            if self._last_valid is not None and self._last_valid.version == candidate.version:
                candidate = self._last_valid
            self._last_valid = candidate
            self._load_error = None
            return candidate

    def _mark_invalid(self, message: str) -> None:
        with self._lock:
            self._load_error = message

    @staticmethod
    def _read_stable_bytes(path: Path) -> bytes:
        try:
            with path.open("rb") as stream:
                before = os.fstat(stream.fileno())
                raw = stream.read()
                after = os.fstat(stream.fileno())
        except OSError as exc:
            raise _error("configuration file could not be read") from exc
        identity_before = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        if identity_before != identity_after or len(raw) != before.st_size:
            raise _error("configuration file changed or was only partially read")
        if not raw:
            raise _error("configuration file is empty")
        return raw


def _decode_json_document(raw: bytes) -> Mapping[str, Any]:
    def reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise _error(f"configuration contains duplicate field: {key}")
            result[key] = value
        return result

    try:
        text = raw.decode("utf-8")
        document = json.loads(
            text,
            object_pairs_hook=reject_duplicate_pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(
                _error(f"configuration contains invalid number: {value}")
            ),
        )
    except UnicodeDecodeError as exc:
        raise _error("configuration file must contain UTF-8 JSON") from exc
    except json.JSONDecodeError as exc:
        raise _error("configuration file contains malformed JSON") from exc
    if not isinstance(document, Mapping):
        raise _error("configuration document must be an object")
    return document


__all__ = ["ConfigurationSnapshot", "ConfigurationSnapshotManager"]
