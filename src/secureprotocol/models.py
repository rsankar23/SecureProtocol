"""Immutable core models shared across SecureProtocol components."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
import math
import re
from types import MappingProxyType
from typing import Any, Mapping, TypeVar

from .errors import ModelValidationError

JsonScalar = None | bool | int | float | str
JsonValue = JsonScalar | tuple["JsonValue", ...] | Mapping[str, "JsonValue"]

_ENVIRONMENT_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HEX_DIGEST = re.compile(r"^[0-9a-fA-F]+$")
EnumT = TypeVar("EnumT", bound=StrEnum)


def _invalid(message: str) -> ModelValidationError:
    return ModelValidationError(message)


def _non_empty(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"{field_name} must be a non-empty string")
    if "\x00" in value:
        raise _invalid(f"{field_name} must not contain a NUL byte")
    return value


def _optional_non_empty(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    return _non_empty(value, field_name)


def _positive(value: Any, field_name: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _invalid(f"{field_name} must be a positive number")
    if not math.isfinite(value) or value <= 0:
        raise _invalid(f"{field_name} must be a positive finite number")
    return value


def _non_negative_integer(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _invalid(f"{field_name} must be a non-negative integer")
    return value


def _enum(value: Any, enum_type: type[EnumT], field_name: str) -> EnumT:
    if isinstance(value, enum_type):
        return value
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        raise _invalid(f"{field_name} has an unsupported value") from exc


def _datetime(value: Any, field_name: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise _invalid(f"{field_name} must be an ISO-8601 timestamp") from exc
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise _invalid(f"{field_name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _string_tuple(value: Any, field_name: str, *, unique: bool = False) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise _invalid(f"{field_name} must be a sequence of strings")
    result = tuple(_non_empty(item, field_name) for item in value)
    if unique and len(set(result)) != len(result):
        raise _invalid(f"{field_name} must not contain duplicates")
    return result


def _freeze_json(value: Any, field_name: str = "value") -> JsonValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _invalid(f"{field_name} must not contain non-finite numbers")
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, field_name) for item in value)
    if isinstance(value, Mapping):
        frozen: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise _invalid(f"{field_name} object keys must be strings")
            frozen[key] = _freeze_json(item, field_name)
        return MappingProxyType(frozen)
    raise _invalid(f"{field_name} must contain only JSON-compatible values")


def _json_object(value: Any, field_name: str) -> Mapping[str, JsonValue]:
    frozen = _freeze_json(value, field_name)
    if not isinstance(frozen, Mapping):
        raise _invalid(f"{field_name} must be a JSON object")
    return frozen


def _thaw_json(value: JsonValue) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _exact_fields(data: Mapping[str, Any], expected: set[str], model_name: str) -> None:
    if not isinstance(data, Mapping) or set(data) != expected:
        raise _invalid(f"serialized {model_name} contains missing or unknown fields")


def _digest(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    value = _non_empty(value, field_name)
    if len(value) % 2 or not _HEX_DIGEST.fullmatch(value):
        raise _invalid(f"{field_name} must be an even-length hexadecimal digest")
    return value.lower()


class OperationKind(StrEnum):
    LIST_TOOLS = "list_tools"
    CALL_TOOL = "call_tool"
    LIST_RESOURCES = "list_resources"
    READ_RESOURCE = "read_resource"
    LIST_PROMPTS = "list_prompts"
    GET_PROMPT = "get_prompt"


@dataclass(frozen=True, slots=True)
class OperationRequest:
    operation_id: str
    session_id: str
    server_id: str
    kind: OperationKind
    name: str | None = None
    arguments: Mapping[str, JsonValue] = field(default_factory=dict)
    transaction_id: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("operation_id", "session_id", "server_id"):
            object.__setattr__(self, field_name, _non_empty(getattr(self, field_name), field_name))
        object.__setattr__(self, "kind", _enum(self.kind, OperationKind, "kind"))
        object.__setattr__(self, "name", _optional_non_empty(self.name, "name"))
        object.__setattr__(
            self, "transaction_id", _optional_non_empty(self.transaction_id, "transaction_id")
        )
        object.__setattr__(self, "arguments", _json_object(self.arguments, "arguments"))
        named_kinds = {OperationKind.CALL_TOOL, OperationKind.READ_RESOURCE, OperationKind.GET_PROMPT}
        if self.kind in named_kinds and self.name is None:
            raise _invalid(f"name is required for {self.kind.value}")
        if self.kind not in named_kinds and self.name is not None:
            raise _invalid(f"name is not permitted for {self.kind.value}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "session_id": self.session_id,
            "server_id": self.server_id,
            "kind": self.kind.value,
            "name": self.name,
            "arguments": _thaw_json(self.arguments),
            "transaction_id": self.transaction_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OperationRequest:
        _exact_fields(
            data,
            {"operation_id", "session_id", "server_id", "kind", "name", "arguments", "transaction_id"},
            "OperationRequest",
        )
        return cls(**data)


class OutcomeStatus(StrEnum):
    NOT_DISPATCHED = "not_dispatched"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TOOL_ERROR = "tool_error"
    UNKNOWN = "unknown"


class ResponseReleaseStatus(StrEnum):
    NOT_APPLICABLE = "not_applicable"
    PENDING = "pending"
    RELEASED = "released"
    WITHHELD = "withheld"


@dataclass(frozen=True, slots=True)
class OperationOutcome:
    outcome_id: str
    operation_id: str
    status: OutcomeStatus
    reason_code: str
    response_release: ResponseReleaseStatus = ResponseReleaseStatus.PENDING
    intent_id: str | None = None
    reconciliation_case_id: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("outcome_id", "operation_id", "reason_code"):
            object.__setattr__(self, field_name, _non_empty(getattr(self, field_name), field_name))
        object.__setattr__(self, "status", _enum(self.status, OutcomeStatus, "status"))
        object.__setattr__(
            self,
            "response_release",
            _enum(self.response_release, ResponseReleaseStatus, "response_release"),
        )
        object.__setattr__(self, "intent_id", _optional_non_empty(self.intent_id, "intent_id"))
        object.__setattr__(
            self,
            "reconciliation_case_id",
            _optional_non_empty(self.reconciliation_case_id, "reconciliation_case_id"),
        )
        if self.status is OutcomeStatus.UNKNOWN and self.reconciliation_case_id is None:
            raise _invalid("unknown outcomes require a reconciliation_case_id")
        if self.status is OutcomeStatus.NOT_DISPATCHED and self.response_release is not ResponseReleaseStatus.NOT_APPLICABLE:
            raise _invalid("not-dispatched outcomes cannot have a response release state")
        if self.response_release is ResponseReleaseStatus.WITHHELD and self.status not in {
            OutcomeStatus.SUCCEEDED,
            OutcomeStatus.TOOL_ERROR,
        }:
            raise _invalid("only successful or tool-error outcomes can have a withheld response")

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome_id": self.outcome_id,
            "operation_id": self.operation_id,
            "status": self.status.value,
            "reason_code": self.reason_code,
            "response_release": self.response_release.value,
            "intent_id": self.intent_id,
            "reconciliation_case_id": self.reconciliation_case_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OperationOutcome:
        _exact_fields(
            data,
            {
                "outcome_id",
                "operation_id",
                "status",
                "reason_code",
                "response_release",
                "intent_id",
                "reconciliation_case_id",
            },
            "OperationOutcome",
        )
        return cls(**data)


@dataclass(frozen=True, slots=True)
class WithheldResult:
    operation_id: str
    outcome_id: str
    execution_status: OutcomeStatus
    reason_code: str
    reconciliation_case_id: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("operation_id", "outcome_id", "reason_code"):
            object.__setattr__(self, field_name, _non_empty(getattr(self, field_name), field_name))
        object.__setattr__(self, "execution_status", _enum(self.execution_status, OutcomeStatus, "execution_status"))
        object.__setattr__(
            self,
            "reconciliation_case_id",
            _optional_non_empty(self.reconciliation_case_id, "reconciliation_case_id"),
        )
        if self.execution_status not in {OutcomeStatus.SUCCEEDED, OutcomeStatus.TOOL_ERROR}:
            raise _invalid("a withheld result must reference a successful or tool-error outcome")

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "outcome_id": self.outcome_id,
            "execution_status": self.execution_status.value,
            "reason_code": self.reason_code,
            "reconciliation_case_id": self.reconciliation_case_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WithheldResult:
        _exact_fields(
            data,
            {"operation_id", "outcome_id", "execution_status", "reason_code", "reconciliation_case_id"},
            "WithheldResult",
        )
        return cls(**data)


class FindingCategory(StrEnum):
    INDIRECT_PROMPT_INJECTION = "indirect_prompt_injection"
    SUSPICIOUS_INSTRUCTION = "suspicious_instruction"
    DATA_EXFILTRATION = "data_exfiltration"
    TOXIC_TOOL_COMBINATION = "toxic_tool_combination"


class FindingSeverity(StrEnum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass(frozen=True, slots=True)
class Finding:
    finding_id: str
    operation_id: str
    detector_id: str
    detector_version: str
    category: FindingCategory
    severity: FindingSeverity
    evidence_digest: str | None = None
    contributing_event_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("finding_id", "operation_id", "detector_id", "detector_version"):
            object.__setattr__(self, field_name, _non_empty(getattr(self, field_name), field_name))
        object.__setattr__(self, "category", _enum(self.category, FindingCategory, "category"))
        object.__setattr__(self, "severity", _enum(self.severity, FindingSeverity, "severity"))
        object.__setattr__(self, "evidence_digest", _digest(self.evidence_digest, "evidence_digest"))
        object.__setattr__(
            self,
            "contributing_event_ids",
            _string_tuple(self.contributing_event_ids, "contributing_event_ids", unique=True),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "operation_id": self.operation_id,
            "detector_id": self.detector_id,
            "detector_version": self.detector_version,
            "category": self.category.value,
            "severity": self.severity.value,
            "evidence_digest": self.evidence_digest,
            "contributing_event_ids": list(self.contributing_event_ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Finding:
        _exact_fields(
            data,
            {
                "finding_id",
                "operation_id",
                "detector_id",
                "detector_version",
                "category",
                "severity",
                "evidence_digest",
                "contributing_event_ids",
            },
            "Finding",
        )
        return cls(**data)


class OperationClass(StrEnum):
    READ_ONLY = "read_only"
    AGENT_STATE = "agent_state"
    MANAGED_SQLITE = "managed_sqlite"
    MANAGED_WORKSPACE = "managed_workspace"
    COMPENSATABLE_EXTERNAL = "compensatable_external"
    IRREVERSIBLE_EXTERNAL = "irreversible_external"


@dataclass(frozen=True, slots=True)
class EffectContract:
    operation: str
    version: str
    operation_class: OperationClass
    idempotent: bool = False
    requires_approval: bool = False
    status_check_operation: str | None = None
    compensation_operation: str | None = None
    protected_compensation_fields: tuple[str, ...] = ()
    recovery_dependencies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "operation", _non_empty(self.operation, "operation"))
        object.__setattr__(self, "version", _non_empty(self.version, "version"))
        object.__setattr__(
            self, "operation_class", _enum(self.operation_class, OperationClass, "operation_class")
        )
        if not isinstance(self.idempotent, bool) or not isinstance(self.requires_approval, bool):
            raise _invalid("idempotent and requires_approval must be booleans")
        object.__setattr__(
            self,
            "status_check_operation",
            _optional_non_empty(self.status_check_operation, "status_check_operation"),
        )
        object.__setattr__(
            self,
            "compensation_operation",
            _optional_non_empty(self.compensation_operation, "compensation_operation"),
        )
        object.__setattr__(
            self,
            "protected_compensation_fields",
            _string_tuple(
                self.protected_compensation_fields,
                "protected_compensation_fields",
                unique=True,
            ),
        )
        object.__setattr__(
            self,
            "recovery_dependencies",
            _string_tuple(self.recovery_dependencies, "recovery_dependencies", unique=True),
        )
        if self.operation_class is OperationClass.IRREVERSIBLE_EXTERNAL and not self.requires_approval:
            raise _invalid("irreversible external operations must require approval")

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "version": self.version,
            "operation_class": self.operation_class.value,
            "idempotent": self.idempotent,
            "requires_approval": self.requires_approval,
            "status_check_operation": self.status_check_operation,
            "compensation_operation": self.compensation_operation,
            "protected_compensation_fields": list(self.protected_compensation_fields),
            "recovery_dependencies": list(self.recovery_dependencies),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EffectContract:
        _exact_fields(
            data,
            {
                "operation",
                "version",
                "operation_class",
                "idempotent",
                "requires_approval",
                "status_check_operation",
                "compensation_operation",
                "protected_compensation_fields",
                "recovery_dependencies",
            },
            "EffectContract",
        )
        return cls(**data)


class AuditEventType(StrEnum):
    DECISION = "decision"
    INSPECTION = "inspection"
    DISPATCH = "dispatch"
    OUTCOME = "outcome"
    FINDING = "finding"
    APPROVAL = "approval"
    ATTENUATION = "attenuation"
    RECOVERY = "recovery"
    RETENTION = "retention"
    UNSUPPORTED_OPERATION = "unsupported_operation"
    CONTROL_FAILURE = "control_failure"


@dataclass(frozen=True, slots=True)
class AuditEvent:
    event_id: str
    session_id: str
    timestamp: datetime
    event_type: AuditEventType
    reason_code: str
    transaction_id: str | None = None
    operation_id: str | None = None
    sequence: int | None = None
    previous_digest: str | None = None
    current_digest: str | None = None
    payload_digest: str | None = None
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("event_id", "session_id", "reason_code"):
            object.__setattr__(self, field_name, _non_empty(getattr(self, field_name), field_name))
        object.__setattr__(self, "timestamp", _datetime(self.timestamp, "timestamp"))
        object.__setattr__(self, "event_type", _enum(self.event_type, AuditEventType, "event_type"))
        for field_name in ("transaction_id", "operation_id"):
            object.__setattr__(
                self, field_name, _optional_non_empty(getattr(self, field_name), field_name)
            )
        if self.sequence is not None:
            object.__setattr__(self, "sequence", _non_negative_integer(self.sequence, "sequence"))
        for field_name in ("previous_digest", "current_digest", "payload_digest"):
            object.__setattr__(self, field_name, _digest(getattr(self, field_name), field_name))
        object.__setattr__(self, "metadata", _json_object(self.metadata, "metadata"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "session_id": self.session_id,
            "timestamp": self.timestamp.isoformat().replace("+00:00", "Z"),
            "event_type": self.event_type.value,
            "reason_code": self.reason_code,
            "transaction_id": self.transaction_id,
            "operation_id": self.operation_id,
            "sequence": self.sequence,
            "previous_digest": self.previous_digest,
            "current_digest": self.current_digest,
            "payload_digest": self.payload_digest,
            "metadata": _thaw_json(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuditEvent:
        _exact_fields(
            data,
            {
                "event_id",
                "session_id",
                "timestamp",
                "event_type",
                "reason_code",
                "transaction_id",
                "operation_id",
                "sequence",
                "previous_digest",
                "current_digest",
                "payload_digest",
                "metadata",
            },
            "AuditEvent",
        )
        return cls(**data)


@dataclass(frozen=True, slots=True)
class LaunchSpec:
    executable: str
    arguments: tuple[str, ...] = ()
    working_directory: str | None = None
    allowed_environment_names: tuple[str, ...] = ()
    max_runtime_seconds: float = 60.0
    max_message_bytes: int = 1_048_576
    max_stderr_bytes: int = 65_536
    max_stderr_bytes_per_second: int = 16_384

    def __post_init__(self) -> None:
        object.__setattr__(self, "executable", _non_empty(self.executable, "executable"))
        object.__setattr__(self, "arguments", _string_tuple(self.arguments, "arguments"))
        object.__setattr__(
            self,
            "working_directory",
            _optional_non_empty(self.working_directory, "working_directory"),
        )
        environment_names = _string_tuple(
            self.allowed_environment_names, "allowed_environment_names", unique=True
        )
        if any(not _ENVIRONMENT_NAME.fullmatch(name) for name in environment_names):
            raise _invalid("allowed_environment_names contains an invalid environment name")
        object.__setattr__(self, "allowed_environment_names", environment_names)
        object.__setattr__(
            self, "max_runtime_seconds", float(_positive(self.max_runtime_seconds, "max_runtime_seconds"))
        )
        for field_name in (
            "max_message_bytes",
            "max_stderr_bytes",
            "max_stderr_bytes_per_second",
        ):
            value = _positive(getattr(self, field_name), field_name)
            if not isinstance(value, int):
                raise _invalid(f"{field_name} must be an integer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "executable": self.executable,
            "arguments": list(self.arguments),
            "working_directory": self.working_directory,
            "allowed_environment_names": list(self.allowed_environment_names),
            "max_runtime_seconds": self.max_runtime_seconds,
            "max_message_bytes": self.max_message_bytes,
            "max_stderr_bytes": self.max_stderr_bytes,
            "max_stderr_bytes_per_second": self.max_stderr_bytes_per_second,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LaunchSpec:
        _exact_fields(
            data,
            {
                "executable",
                "arguments",
                "working_directory",
                "allowed_environment_names",
                "max_runtime_seconds",
                "max_message_bytes",
                "max_stderr_bytes",
                "max_stderr_bytes_per_second",
            },
            "LaunchSpec",
        )
        return cls(**data)


@dataclass(frozen=True, slots=True)
class QuotaLimits:
    max_concurrent_sessions: int
    max_concurrent_operations: int
    max_payload_bytes: int
    max_findings_per_operation: int
    max_audit_events_per_operation: int
    max_queue_size: int
    max_journal_bytes: int

    def __post_init__(self) -> None:
        for field_name in self.__dataclass_fields__:
            value = _positive(getattr(self, field_name), field_name)
            if not isinstance(value, int):
                raise _invalid(f"{field_name} must be an integer")

    def to_dict(self) -> dict[str, Any]:
        return {field_name: getattr(self, field_name) for field_name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QuotaLimits:
        expected = set(cls.__dataclass_fields__)
        _exact_fields(data, expected, "QuotaLimits")
        return cls(**data)


class DeadlineStage(StrEnum):
    POLICY = "policy"
    INSPECTION = "inspection"
    JOURNAL = "journal"
    DISPATCH = "dispatch"
    RESPONSE = "response"


@dataclass(frozen=True, slots=True)
class DeadlineBudget:
    total_seconds: float
    stage_seconds: Mapping[DeadlineStage, float]
    started_at_monotonic: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "total_seconds", float(_positive(self.total_seconds, "total_seconds")))
        if not isinstance(self.stage_seconds, Mapping):
            raise _invalid("stage_seconds must be a mapping")
        stages: dict[DeadlineStage, float] = {}
        for key, value in self.stage_seconds.items():
            stage = _enum(key, DeadlineStage, "stage_seconds key")
            if stage in stages:
                raise _invalid("stage_seconds contains duplicate stages")
            seconds = float(_positive(value, f"stage_seconds.{stage.value}"))
            if seconds > self.total_seconds:
                raise _invalid("a stage budget must not exceed the total budget")
            stages[stage] = seconds
        if not stages:
            raise _invalid("stage_seconds must contain at least one stage budget")
        object.__setattr__(self, "stage_seconds", MappingProxyType(stages))
        if self.started_at_monotonic is not None:
            if isinstance(self.started_at_monotonic, bool) or not isinstance(
                self.started_at_monotonic, (int, float)
            ):
                raise _invalid("started_at_monotonic must be a non-negative finite number")
            if not math.isfinite(self.started_at_monotonic) or self.started_at_monotonic < 0:
                raise _invalid("started_at_monotonic must be a non-negative finite number")
            object.__setattr__(self, "started_at_monotonic", float(self.started_at_monotonic))

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_seconds": self.total_seconds,
            "stage_seconds": {
                stage.value: seconds for stage, seconds in self.stage_seconds.items()
            },
            "started_at_monotonic": self.started_at_monotonic,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DeadlineBudget:
        _exact_fields(
            data,
            {"total_seconds", "stage_seconds", "started_at_monotonic"},
            "DeadlineBudget",
        )
        return cls(**data)


__all__ = [
    "AuditEvent",
    "AuditEventType",
    "DeadlineBudget",
    "DeadlineStage",
    "EffectContract",
    "Finding",
    "FindingCategory",
    "FindingSeverity",
    "JsonScalar",
    "JsonValue",
    "LaunchSpec",
    "OperationClass",
    "OperationKind",
    "OperationOutcome",
    "OperationRequest",
    "OutcomeStatus",
    "QuotaLimits",
    "ResponseReleaseStatus",
    "WithheldResult",
]
