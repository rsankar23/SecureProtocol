"""Tests for stable Agent-facing error codes and serialization."""

import json

import pytest

from secureprotocol import (
    ErrorCode,
    ErrorDetails,
    ModelValidationError,
    PolicyDeniedError,
    ResultWithheldError,
    UnknownOutcomeError,
    UnsupportedOperationError,
)


def test_public_error_codes_are_stable_and_complete() -> None:
    assert {code.name: code.value for code in ErrorCode} == {
        "INVALID_MODEL": "invalid_model",
        "UNSUPPORTED_OPERATION": "unsupported_operation",
        "POLICY_DENIED": "policy_denied",
        "CAPABILITY_DENIED": "capability_denied",
        "APPROVAL_REQUIRED": "approval_required",
        "APPROVAL_DENIED": "approval_denied",
        "APPROVAL_EXPIRED": "approval_expired",
        "STALE_APPROVAL": "stale_approval",
        "DETECTOR_FAILED": "detector_failed",
        "RESULT_WITHHELD": "result_withheld",
        "OUTCOME_UNKNOWN": "outcome_unknown",
        "CONFIGURATION_INVALID": "configuration_invalid",
        "KEY_UNAVAILABLE": "key_unavailable",
        "AUDIT_FAILED": "audit_failed",
        "AUDIT_INTEGRITY_FAILED": "audit_integrity_failed",
        "JOURNAL_FAILED": "journal_failed",
        "DEADLINE_EXCEEDED": "deadline_exceeded",
        "BACKPRESSURE": "backpressure",
        "LAUNCH_DENIED": "launch_denied",
        "SERVER_FAILURE": "server_failure",
        "RECOVERY_REQUIRED": "recovery_required",
        "INVALID_TRANSACTION_STATE": "invalid_transaction_state",
    }


@pytest.mark.parametrize(
    "error_type, expected_code",
    [
        (ModelValidationError, ErrorCode.INVALID_MODEL),
        (UnsupportedOperationError, ErrorCode.UNSUPPORTED_OPERATION),
        (PolicyDeniedError, ErrorCode.POLICY_DENIED),
        (ResultWithheldError, ErrorCode.RESULT_WITHHELD),
        (UnknownOutcomeError, ErrorCode.OUTCOME_UNKNOWN),
    ],
)
def test_public_exceptions_expose_expected_code(error_type: type[Exception], expected_code: ErrorCode) -> None:
    error = error_type(  # type: ignore[call-arg]
        "safe diagnostic",
        correlation_id="correlation-1",
        operation_id="operation-1",
        case_id="case-1",
    )

    assert error.code is expected_code  # type: ignore[attr-defined]
    assert error.to_dict()["code"] == expected_code.value  # type: ignore[attr-defined]
    assert str(error) == "safe diagnostic"


def test_error_details_round_trip_through_json() -> None:
    details = ErrorDetails(
        code=ErrorCode.OUTCOME_UNKNOWN,
        message="The operation outcome could not be verified",
        correlation_id="correlation-1",
        operation_id="operation-1",
        case_id="case-1",
        retryable=False,
    )

    serialized = json.loads(json.dumps(details.to_dict()))

    assert ErrorDetails.from_dict(serialized) == details


def test_error_details_reject_unknown_code() -> None:
    with pytest.raises(ValueError, match="supported ErrorCode"):
        ErrorDetails(code="new_unstable_code", message="bad")  # type: ignore[arg-type]
