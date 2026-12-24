"""Focused tests for SecureProtocol's immutable core models."""

from datetime import datetime, timezone
import json
from typing import Any

import pytest

from secureprotocol import (
    AuditEvent,
    AuditEventType,
    DeadlineBudget,
    DeadlineStage,
    EffectContract,
    Finding,
    FindingCategory,
    FindingSeverity,
    LaunchSpec,
    ModelValidationError,
    OperationClass,
    OperationKind,
    OperationOutcome,
    OperationRequest,
    OutcomeStatus,
    QuotaLimits,
    ResponseReleaseStatus,
    WithheldResult,
)


@pytest.fixture
def core_models() -> list[Any]:
    return [
        OperationRequest(
            operation_id="op-1",
            session_id="session-1",
            server_id="server-1",
            kind=OperationKind.CALL_TOOL,
            name="send_message",
            arguments={"recipient": "alice", "parts": ["hello", 2]},
            transaction_id="tx-1",
        ),
        OperationOutcome(
            outcome_id="outcome-1",
            operation_id="op-1",
            status=OutcomeStatus.SUCCEEDED,
            reason_code="server_completed",
            response_release=ResponseReleaseStatus.RELEASED,
            intent_id="intent-1",
        ),
        WithheldResult(
            operation_id="op-2",
            outcome_id="outcome-2",
            execution_status=OutcomeStatus.TOOL_ERROR,
            reason_code="response_detector_failed",
        ),
        Finding(
            finding_id="finding-1",
            operation_id="op-1",
            detector_id="heuristic",
            detector_version="1.2.0",
            category=FindingCategory.INDIRECT_PROMPT_INJECTION,
            severity=FindingSeverity.HIGH,
            evidence_digest="ab12",
            contributing_event_ids=("event-1",),
        ),
        EffectContract(
            operation="send_message",
            version="contract-v1",
            operation_class=OperationClass.COMPENSATABLE_EXTERNAL,
            idempotent=True,
            requires_approval=True,
            status_check_operation="message_status",
            compensation_operation="delete_message",
            protected_compensation_fields=("message_id",),
            recovery_dependencies=("database-write",),
        ),
        AuditEvent(
            event_id="event-1",
            session_id="session-1",
            transaction_id="tx-1",
            operation_id="op-1",
            timestamp=datetime(2025, 1, 2, 3, 4, tzinfo=timezone.utc),
            event_type=AuditEventType.DECISION,
            reason_code="policy_allow",
            sequence=0,
            previous_digest="ab12",
            current_digest="cd34",
            payload_digest="ef56",
            metadata={"rule_ids": ["rule-1"], "allowed": True},
        ),
        LaunchSpec(
            executable="/usr/bin/python3",
            arguments=("-m", "example_server"),
            working_directory="/tmp",
            allowed_environment_names=("PATH", "LANG"),
            max_runtime_seconds=30,
            max_message_bytes=4096,
            max_stderr_bytes=2048,
            max_stderr_bytes_per_second=512,
        ),
        QuotaLimits(
            max_concurrent_sessions=2,
            max_concurrent_operations=8,
            max_payload_bytes=4096,
            max_findings_per_operation=10,
            max_audit_events_per_operation=20,
            max_queue_size=16,
            max_journal_bytes=1_000_000,
        ),
        DeadlineBudget(
            total_seconds=10,
            stage_seconds={
                DeadlineStage.POLICY: 1,
                DeadlineStage.INSPECTION: 2,
                DeadlineStage.DISPATCH: 5,
            },
            started_at_monotonic=12.5,
        ),
    ]


def test_all_core_models_round_trip_through_json(core_models: list[Any]) -> None:
    for model in core_models:
        serialized = json.loads(json.dumps(model.to_dict()))
        restored = type(model).from_dict(serialized)
        assert restored == model
        assert restored.to_dict() == model.to_dict()


def test_model_inputs_are_copied_into_immutable_views() -> None:
    arguments = {"nested": ["initial"]}
    operation = OperationRequest(
        operation_id="op-1",
        session_id="session-1",
        server_id="server-1",
        kind=OperationKind.CALL_TOOL,
        name="tool",
        arguments=arguments,
    )

    arguments["nested"].append("mutated")

    assert operation.to_dict()["arguments"] == {"nested": ["initial"]}
    with pytest.raises(TypeError):
        operation.arguments["new"] = "value"  # type: ignore[index]


def test_operation_enum_is_complete_for_supported_mcp_families() -> None:
    assert {item.value for item in OperationKind} == {
        "list_tools",
        "call_tool",
        "list_resources",
        "read_resource",
        "list_prompts",
        "get_prompt",
    }


def test_outcome_and_operation_class_enums_are_complete() -> None:
    assert {item.value for item in OutcomeStatus} == {
        "not_dispatched",
        "succeeded",
        "failed",
        "tool_error",
        "unknown",
    }
    assert {item.value for item in OperationClass} == {
        "read_only",
        "agent_state",
        "managed_sqlite",
        "managed_workspace",
        "compensatable_external",
        "irreversible_external",
    }


def test_unknown_outcome_requires_and_preserves_reconciliation_case() -> None:
    outcome = OperationOutcome(
        outcome_id="outcome-unknown",
        operation_id="op-1",
        status=OutcomeStatus.UNKNOWN,
        reason_code="response_lost",
        reconciliation_case_id="case-1",
    )

    assert outcome.status is OutcomeStatus.UNKNOWN
    assert outcome.reconciliation_case_id == "case-1"
    assert OperationOutcome.from_dict(outcome.to_dict()) == outcome

    with pytest.raises(ModelValidationError, match="reconciliation_case_id"):
        OperationOutcome(
            outcome_id="outcome-unknown",
            operation_id="op-1",
            status=OutcomeStatus.UNKNOWN,
            reason_code="response_lost",
        )


def test_withheld_result_references_outcome_without_exposing_payload() -> None:
    withheld = WithheldResult(
        operation_id="op-1",
        outcome_id="outcome-1",
        execution_status=OutcomeStatus.SUCCEEDED,
        reason_code="required_response_inspection_failed",
        reconciliation_case_id="case-1",
    )

    serialized = withheld.to_dict()

    assert serialized["outcome_id"] == "outcome-1"
    assert serialized["execution_status"] == "succeeded"
    assert "payload" not in serialized
    assert WithheldResult.from_dict(serialized) == withheld


@pytest.mark.parametrize(
    "factory, message",
    [
        (
            lambda: OperationRequest(
                operation_id="op-1",
                session_id="session-1",
                server_id="server-1",
                kind=OperationKind.CALL_TOOL,
            ),
            "name is required",
        ),
        (
            lambda: OperationRequest(
                operation_id="op-1",
                session_id="session-1",
                server_id="server-1",
                kind=OperationKind.LIST_TOOLS,
                arguments={"bad": object()},
            ),
            "JSON-compatible",
        ),
        (
            lambda: OperationOutcome(
                outcome_id="outcome-1",
                operation_id="op-1",
                status=OutcomeStatus.NOT_DISPATCHED,
                reason_code="denied",
            ),
            "cannot have a response release state",
        ),
        (
            lambda: WithheldResult(
                operation_id="op-1",
                outcome_id="outcome-1",
                execution_status=OutcomeStatus.UNKNOWN,
                reason_code="lost",
            ),
            "successful or tool-error",
        ),
        (
            lambda: Finding(
                finding_id="finding-1",
                operation_id="op-1",
                detector_id="detector",
                detector_version="1",
                category=FindingCategory.SUSPICIOUS_INSTRUCTION,
                severity=FindingSeverity.MEDIUM,
                evidence_digest="not-hex",
            ),
            "hexadecimal digest",
        ),
        (
            lambda: EffectContract(
                operation="payment",
                version="v1",
                operation_class=OperationClass.IRREVERSIBLE_EXTERNAL,
            ),
            "must require approval",
        ),
        (
            lambda: AuditEvent(
                event_id="event-1",
                session_id="session-1",
                timestamp=datetime(2025, 1, 1),
                event_type=AuditEventType.DECISION,
                reason_code="allow",
            ),
            "timezone-aware",
        ),
        (
            lambda: LaunchSpec(
                executable="python",
                allowed_environment_names=("INVALID-NAME",),
            ),
            "invalid environment name",
        ),
        (
            lambda: QuotaLimits(
                max_concurrent_sessions=0,
                max_concurrent_operations=1,
                max_payload_bytes=1,
                max_findings_per_operation=1,
                max_audit_events_per_operation=1,
                max_queue_size=1,
                max_journal_bytes=1,
            ),
            "positive",
        ),
        (
            lambda: DeadlineBudget(
                total_seconds=1,
                stage_seconds={DeadlineStage.DISPATCH: 2},
            ),
            "must not exceed",
        ),
    ],
)
def test_invalid_model_values_fail_with_stable_validation_error(factory: Any, message: str) -> None:
    with pytest.raises(ModelValidationError, match=message) as captured:
        factory()

    assert captured.value.code.value == "invalid_model"


def test_deserialization_rejects_unknown_fields() -> None:
    serialized = LaunchSpec(executable="python").to_dict()
    serialized["shell"] = True

    with pytest.raises(ModelValidationError, match="missing or unknown fields"):
        LaunchSpec.from_dict(serialized)
