"""Stable public errors for SecureProtocol.

Error codes are serialized API values. Callers should branch on ``code`` rather
than exception messages, which remain human-readable diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar, Mapping


class ErrorCode(StrEnum):
    """Stable machine-readable codes exposed by public exceptions."""

    INVALID_MODEL = "invalid_model"
    UNSUPPORTED_OPERATION = "unsupported_operation"
    POLICY_DENIED = "policy_denied"
    CAPABILITY_DENIED = "capability_denied"
    APPROVAL_REQUIRED = "approval_required"
    APPROVAL_DENIED = "approval_denied"
    APPROVAL_EXPIRED = "approval_expired"
    STALE_APPROVAL = "stale_approval"
    DETECTOR_FAILED = "detector_failed"
    RESULT_WITHHELD = "result_withheld"
    OUTCOME_UNKNOWN = "outcome_unknown"
    CONFIGURATION_INVALID = "configuration_invalid"
    KEY_UNAVAILABLE = "key_unavailable"
    AUDIT_FAILED = "audit_failed"
    AUDIT_INTEGRITY_FAILED = "audit_integrity_failed"
    JOURNAL_FAILED = "journal_failed"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    BACKPRESSURE = "backpressure"
    LAUNCH_DENIED = "launch_denied"
    SERVER_FAILURE = "server_failure"
    RECOVERY_REQUIRED = "recovery_required"
    INVALID_TRANSACTION_STATE = "invalid_transaction_state"


@dataclass(frozen=True, slots=True)
class ErrorDetails:
    """Serializable, secret-free details for an Agent-facing failure."""

    code: ErrorCode
    message: str
    correlation_id: str | None = None
    operation_id: str | None = None
    case_id: str | None = None
    retryable: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.code, ErrorCode):
            try:
                object.__setattr__(self, "code", ErrorCode(self.code))
            except (TypeError, ValueError) as exc:
                raise ValueError("code must be a supported ErrorCode") from exc
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("message must be a non-empty string")
        for field_name in ("correlation_id", "operation_id", "case_id"):
            value = getattr(self, field_name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{field_name} must be a non-empty string when supplied")
        if not isinstance(self.retryable, bool):
            raise ValueError("retryable must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""

        return {
            "code": self.code.value,
            "message": self.message,
            "correlation_id": self.correlation_id,
            "operation_id": self.operation_id,
            "case_id": self.case_id,
            "retryable": self.retryable,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ErrorDetails:
        """Restore details while rejecting unknown serialized fields."""

        expected = {
            "code",
            "message",
            "correlation_id",
            "operation_id",
            "case_id",
            "retryable",
        }
        if set(data) != expected:
            raise ValueError("serialized error details contain missing or unknown fields")
        return cls(
            code=ErrorCode(data["code"]),
            message=data["message"],
            correlation_id=data["correlation_id"],
            operation_id=data["operation_id"],
            case_id=data["case_id"],
            retryable=data["retryable"],
        )


class SecureProtocolError(Exception):
    """Base exception carrying stable, serializable public details."""

    default_code: ClassVar[ErrorCode]

    def __init__(
        self,
        message: str,
        *,
        correlation_id: str | None = None,
        operation_id: str | None = None,
        case_id: str | None = None,
        retryable: bool = False,
        code: ErrorCode | None = None,
    ) -> None:
        resolved_code = code or self.default_code
        self.details = ErrorDetails(
            code=resolved_code,
            message=message,
            correlation_id=correlation_id,
            operation_id=operation_id,
            case_id=case_id,
            retryable=retryable,
        )
        super().__init__(message)

    @property
    def code(self) -> ErrorCode:
        """Return the stable machine-readable error code."""

        return self.details.code

    def to_dict(self) -> dict[str, Any]:
        """Return public error details without internal exception state."""

        return self.details.to_dict()


class ModelValidationError(SecureProtocolError, ValueError):
    default_code = ErrorCode.INVALID_MODEL


class UnsupportedOperationError(SecureProtocolError):
    default_code = ErrorCode.UNSUPPORTED_OPERATION


class PolicyDeniedError(SecureProtocolError):
    default_code = ErrorCode.POLICY_DENIED


class CapabilityDeniedError(SecureProtocolError):
    default_code = ErrorCode.CAPABILITY_DENIED


class ApprovalRequiredError(SecureProtocolError):
    default_code = ErrorCode.APPROVAL_REQUIRED


class ApprovalDeniedError(SecureProtocolError):
    default_code = ErrorCode.APPROVAL_DENIED


class ApprovalExpiredError(SecureProtocolError):
    default_code = ErrorCode.APPROVAL_EXPIRED


class StaleApprovalError(SecureProtocolError):
    default_code = ErrorCode.STALE_APPROVAL


class DetectorFailedError(SecureProtocolError):
    default_code = ErrorCode.DETECTOR_FAILED


class ResultWithheldError(SecureProtocolError):
    default_code = ErrorCode.RESULT_WITHHELD


class UnknownOutcomeError(SecureProtocolError):
    default_code = ErrorCode.OUTCOME_UNKNOWN


class ConfigurationError(SecureProtocolError):
    default_code = ErrorCode.CONFIGURATION_INVALID


class KeyUnavailableError(SecureProtocolError):
    default_code = ErrorCode.KEY_UNAVAILABLE


class JournalError(SecureProtocolError):
    """Durable journal path, schema, or write operation failed safely."""

    default_code = ErrorCode.JOURNAL_FAILED


class AuditWriteError(SecureProtocolError):
    """A required in-process audit sink failed before dispatch."""

    default_code = ErrorCode.AUDIT_FAILED


class TransactionStateError(SecureProtocolError):
    """An attempted transaction, operation, or response transition is invalid."""

    default_code = ErrorCode.INVALID_TRANSACTION_STATE


class AuditIntegrityError(SecureProtocolError):
    """Audit chain or integrity anchor verification failed.

    ``reason`` is a stable, secret-free failure label and ``sequence`` is the
    affected chain position when one is known.
    """

    default_code = ErrorCode.AUDIT_INTEGRITY_FAILED

    def __init__(
        self,
        message: str,
        *,
        reason: str | None = None,
        sequence: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(message, **kwargs)
        self.reason = reason
        self.sequence = sequence


class DeadlineExceededError(SecureProtocolError):
    default_code = ErrorCode.DEADLINE_EXCEEDED


class BackpressureError(SecureProtocolError):
    default_code = ErrorCode.BACKPRESSURE


class LaunchDeniedError(SecureProtocolError):
    default_code = ErrorCode.LAUNCH_DENIED


class RecoveryRequiredError(SecureProtocolError):
    default_code = ErrorCode.RECOVERY_REQUIRED


class StateVersionConflictError(RecoveryRequiredError):
    """A checkpoint cannot restore because Agent state advanced."""


__all__ = [
    "ApprovalDeniedError",
    "ApprovalExpiredError",
    "ApprovalRequiredError",
    "AuditIntegrityError",
    "AuditWriteError",
    "BackpressureError",
    "CapabilityDeniedError",
    "ConfigurationError",
    "DeadlineExceededError",
    "DetectorFailedError",
    "ErrorCode",
    "ErrorDetails",
    "KeyUnavailableError",
    "JournalError",
    "LaunchDeniedError",
    "ModelValidationError",
    "PolicyDeniedError",
    "RecoveryRequiredError",
    "ResultWithheldError",
    "SecureProtocolError",
    "StaleApprovalError",
    "StateVersionConflictError",
    "TransactionStateError",
    "UnknownOutcomeError",
    "UnsupportedOperationError",
]
