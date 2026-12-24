"""Real-stdio integration tests for the mediated async client facade."""

from __future__ import annotations

import inspect
import os
import asyncio
import time
from datetime import datetime, timezone
from pathlib import Path
import socket
import sys
from typing import Any

import pytest

from secureprotocol import (
    ApprovalRequiredError,
    ApplicationAuditSink,
    ArgumentConstraints,
    AuditEvent,
    AuditEventType,
    AuditRecorder,
    AuditWriteError,
    BackpressureError,
    CallBudget,
    CapabilityAttenuation,
    CapabilityDeniedError,
    CapabilityGrant,
    CapabilityManager,
    ConfigurationError,
    ConfigurationSnapshotManager,
    DeadlineBudget,
    DeadlineAndQuotaManager,
    DeadlineExceededError,
    DeadlineStage,
    DecisionOutcome,
    DetectorBinding,
    DetectorFailedError,
    ErrorCode,
    ExactConstraint,
    FakeModelBackedDetector,
    InMemoryAuditSink,
    KeyPurpose,
    KeyUnavailableError,
    LaunchPolicy,
    LaunchSpec,
    MCPAdapterError,
    OperationKind,
    OperationPermission,
    OutcomeStatus,
    OversizedPayloadPolicy,
    PayloadBounds,
    PolicyDeniedError,
    QuotaLimits,
    ResponseReleaseStatus,
    SecureProtocolClient,
    SessionRiskTracker,
    ToxicSequenceStep,
    ToxicToolCombination,
    UnsupportedOperationError,
    WithheldResult,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


_VALID_KEY = b"client-integration-key-material-0123456789"


class FakeKeyProvider:
    def __init__(self, key: bytes) -> None:
        self.key = key
        self.requests: list[KeyPurpose] = []

    async def get_key(self, purpose: KeyPurpose) -> bytes:
        self.requests.append(purpose)
        return self.key


class SelectiveFailureDetector:
    detector_id = "tests.selective_failure"
    version = "1"

    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.inspected_payloads: list[Any] = []

    async def inspect(
        self, payload: Any, *, operation_id: str
    ) -> tuple[Any, ...]:
        self.inspected_payloads.append(payload)
        rendered = payload.canonical_bytes().decode("utf-8")
        if "block-request" in rendered:
            raise RuntimeError("request detector failed")
        if "echo:blocked-content" in rendered:
            assert self.outcomes[-1].operation_id == operation_id
            assert (
                self.outcomes[-1].response_release
                is ResponseReleaseStatus.PENDING
            )
            raise RuntimeError("response detector failed")
        return ()


def _binding(detector: Any, *, required: bool = True) -> DetectorBinding:
    return DetectorBinding(
        detector=detector,
        detector_id=detector.detector_id,
        version=detector.version,
        required=required,
        timeout_seconds=1,
    )


def _configuration(
    spec: LaunchSpec,
    launch_policy: LaunchPolicy,
    policy_rules: list[dict[str, Any]],
    detector_bindings: tuple[DetectorBinding, ...] = (),
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "policy": {"version": "client-policy-v1", "rules": policy_rules},
        "effect_contracts": {"version": "effects-v1", "contracts": []},
        "detectors": {
            "version": "detectors-v1",
            "detectors": [
                {
                    "detector_id": binding.detector_id,
                    "version": binding.version,
                    "required": binding.required,
                    "timeout_seconds": binding.timeout_seconds,
                }
                for binding in detector_bindings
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
            "enabled": False,
            "max_entries": 16,
            "sensitive_session_only": True,
        },
        "launch": {
            "version": "launch-v1",
            "spec": spec.to_dict(),
            "policy": {
                "allowed_executables": list(launch_policy.allowed_executables),
                "allowed_working_directories": list(
                    launch_policy.allowed_working_directories
                ),
                "allowed_argument_vectors": [
                    list(vector) for vector in launch_policy.allowed_argument_vectors
                ],
            },
        },
        "latency": {
            "version": "latency-v1",
            "total_seconds": 5,
            "stage_seconds": {
                "policy": 1,
                "inspection": 1,
                "journal": 1,
                "dispatch": 2.5,
                "response": 2.5,
            },
        },
    }


def _all_permissions() -> frozenset[OperationPermission]:
    named = {
        OperationPermission(OperationKind.CALL_TOOL, name)
        for name in ("echo", "uppercase", "tool_error", "slow", "disconnect")
    }
    named.update(
        OperationPermission(OperationKind.READ_RESOURCE, uri)
        for uri in ("memory://contract/item", "memory://contract/second")
    )
    named.update(
        OperationPermission(OperationKind.GET_PROMPT, name)
        for name in ("contract-prompt", "second-contract-prompt")
    )
    return frozenset(
        {
            *named,
            OperationPermission(OperationKind.LIST_TOOLS),
            OperationPermission(OperationKind.LIST_RESOURCES),
            OperationPermission(OperationKind.LIST_PROMPTS),
        }
    )


def _client(
    tmp_path: Path,
    *,
    policy_rules: list[dict[str, Any]] | None = None,
    grant_operations: frozenset[OperationPermission] | None = None,
    include_configuration: bool = True,
    include_grant: bool = True,
    key_material: bytes | None = _VALID_KEY,
    detector_bindings: tuple[DetectorBinding, ...] = (),
    payload_bounds: PayloadBounds | None = None,
    oversized_payload_policy: OversizedPayloadPolicy = OversizedPayloadPolicy.DENY,
    outcome_sink: Any | None = None,
    audit_recorder: AuditRecorder | None = None,
    risk_tracker: Any | None = None,
    deadline_quota_manager: DeadlineAndQuotaManager | None = None,
    session_id: str = "facade-integration-session",
) -> tuple[
    SecureProtocolClient,
    Path,
    Path,
    ConfigurationSnapshotManager,
    CapabilityManager,
]:
    server_path = Path(__file__).parent / "fixtures" / "mcp_contract_server.py"
    arguments = (str(server_path),)
    receipt_path = tmp_path / "client-receipts.txt"
    pid_path = tmp_path / "client-server.pid"
    environment = {
        "MCP_CONTRACT_RECEIPTS": str(receipt_path),
        "MCP_CONTRACT_PID": str(pid_path),
        "MCP_CONTRACT_PAGINATE": "1",
    }
    spec = LaunchSpec(
        executable=sys.executable,
        arguments=arguments,
        working_directory=str(tmp_path),
        allowed_environment_names=tuple(environment),
        max_runtime_seconds=10,
        max_message_bytes=1_048_576,
    )
    launch_policy = LaunchPolicy(
        allowed_executables=(sys.executable,),
        allowed_working_directories=(str(tmp_path),),
        allowed_argument_vectors=(arguments,),
    )
    budget = DeadlineBudget(
        total_seconds=5,
        stage_seconds={
            DeadlineStage.DISPATCH: 2.5,
            DeadlineStage.RESPONSE: 2.5,
        },
    )
    rules = policy_rules or [
        {
            "rule_id": "allow-supported-operations",
            "decision": "allow",
        }
    ]
    configuration_manager = ConfigurationSnapshotManager()
    configuration_manager.load_document(
        _configuration(spec, launch_policy, rules, detector_bindings)
    )
    capability_manager = CapabilityManager()
    grant = CapabilityGrant(
        grant_id="client-root",
        operations=grant_operations or _all_permissions(),
        constraints=ArgumentConstraints(
            properties={}, required=frozenset(), allow_extra=True
        ),
        expires_at=datetime(2100, 1, 1, tzinfo=timezone.utc),
        call_budget=CallBudget(100),
    )
    return (
        SecureProtocolClient(
            spec,
            launch_policy,
            budget,
            environment=environment,
            session_id=session_id,
            configuration_manager=(
                configuration_manager if include_configuration else None
            ),
            capability_manager=capability_manager if include_grant else None,
            capability_grant=grant if include_grant else None,
            key_provider=(
                FakeKeyProvider(key_material) if key_material is not None else None
            ),
            detector_bindings=detector_bindings,
            detector_concurrency_limit=1 if detector_bindings else None,
            payload_bounds=payload_bounds,
            oversized_payload_policy=oversized_payload_policy,
            outcome_sink=outcome_sink,
            audit_recorder=audit_recorder,
            risk_tracker=risk_tracker,
            deadline_quota_manager=deadline_quota_manager,
        ),
        receipt_path,
        pid_path,
        configuration_manager,
        capability_manager,
    )


def _receipts(path: Path) -> list[str]:
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


@pytest.mark.anyio
async def test_facade_covers_every_operation_family_and_pagination(
    tmp_path: Path,
) -> None:
    client, receipt_path, _, _, _ = _client(tmp_path)

    async with client as entered:
        assert entered is client

        tool_page_1 = await client.list_tools()
        tool_page_2 = await client.list_tools(tool_page_1.next_cursor)
        tool_names = {tool.name for tool in (*tool_page_1.tools, *tool_page_2.tools)}
        tool_result = await client.call_tool("echo", {"value": "facade"})

        resource_page_1 = await client.list_resources()
        resource_page_2 = await client.list_resources(resource_page_1.next_cursor)
        resource_uris = {
            resource.uri
            for resource in (*resource_page_1.resources, *resource_page_2.resources)
        }
        resource_result = await client.read_resource("memory://contract/item")

        prompt_page_1 = await client.list_prompts()
        prompt_page_2 = await client.list_prompts(prompt_page_1.next_cursor)
        prompt_names = {
            prompt.name
            for prompt in (*prompt_page_1.prompts, *prompt_page_2.prompts)
        }
        prompt_result = await client.get_prompt(
            "contract-prompt", {"subject": "the facade"}
        )

    assert tool_page_1.next_cursor == "tools-page-2"
    assert tool_page_2.next_cursor is None
    assert {"echo", "uppercase", "tool_error", "slow", "disconnect"} <= tool_names
    assert tool_result.content[0].data["text"] == "echo:facade"

    assert resource_page_1.next_cursor == "resources-page-2"
    assert resource_page_2.next_cursor is None
    assert {
        "memory://contract/item",
        "memory://contract/second",
    } == resource_uris
    assert resource_result.contents[0].data["text"] == "resource-content"

    assert prompt_page_1.next_cursor == "prompts-page-2"
    assert prompt_page_2.next_cursor is None
    assert {"contract-prompt", "second-contract-prompt"} == prompt_names
    assert prompt_result.messages[0].content.data["text"] == "Review the facade"
    assert _receipts(receipt_path) == ["echo", "read_resource", "get_prompt"]


@pytest.mark.anyio
async def test_unsupported_operation_is_denied_without_server_contact(
    tmp_path: Path,
) -> None:
    sink = InMemoryAuditSink()
    client, receipt_path, _, _, _ = _client(
        tmp_path,
        audit_recorder=AuditRecorder(sinks=(sink,)),
    )

    async with client:
        with pytest.raises(UnsupportedOperationError) as captured:
            await client.request("subscribe_resource", uri="memory://contract/item")

    assert captured.value.code is ErrorCode.UNSUPPORTED_OPERATION
    assert [(event.event_type, event.reason_code) for event in sink.events] == [
        (AuditEventType.UNSUPPORTED_OPERATION, "unsupported_mcp_operation")
    ]
    assert sink.events[0].session_id == "facade-integration-session"
    assert _receipts(receipt_path) == []


@pytest.mark.anyio
async def test_facade_lifecycle_is_async_and_has_no_public_sdk_escape_hatch(
    tmp_path: Path,
) -> None:
    client, _, _, _, _ = _client(tmp_path)
    operation_names = {
        "start",
        "close",
        "list_tools",
        "call_tool",
        "list_resources",
        "read_resource",
        "list_prompts",
        "get_prompt",
        "request",
    }

    assert all(
        inspect.iscoroutinefunction(getattr(SecureProtocolClient, name))
        for name in operation_names
    )
    public_names = {name for name in dir(client) if not name.startswith("_")}
    assert public_names.isdisjoint(
        {"adapter", "client_session", "session", "streams", "transport"}
    )

    with pytest.raises(MCPAdapterError):
        await client.list_tools()
    await client.start()
    await client.close()
    await client.close()
    with pytest.raises(MCPAdapterError):
        await client.list_tools()


@pytest.mark.anyio
async def test_stdio_facade_opens_no_network_listener(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, _, _, _ = _client(tmp_path)
    listen_calls: list[tuple[object, ...]] = []
    original_listen = socket.socket.listen

    def recording_listen(sock: socket.socket, *args: object) -> None:
        listen_calls.append(args)
        original_listen(sock, *args)

    monkeypatch.setattr(socket.socket, "listen", recording_listen)

    async with client:
        await client.list_tools()

    assert listen_calls == []


@pytest.mark.anyio
async def test_exceptional_context_exit_terminates_stdio_subprocess(
    tmp_path: Path,
) -> None:
    client, _, pid_path, _, _ = _client(tmp_path)
    pid: int | None = None

    with pytest.raises(RuntimeError, match="caller failed"):
        async with client:
            pid = int(pid_path.read_text(encoding="utf-8"))
            raise RuntimeError("caller failed")

    assert pid is not None
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("policy_rules", "expected_error", "expected_code"),
    [
        (
            [
                {"rule_id": "allow-echo", "decision": "allow"},
                {"rule_id": "review-echo", "decision": "require_approval"},
                {"rule_id": "deny-echo", "decision": "deny"},
            ],
            PolicyDeniedError,
            ErrorCode.POLICY_DENIED,
        ),
        (
            [{"rule_id": "review-echo", "decision": "require_approval"}],
            ApprovalRequiredError,
            ErrorCode.APPROVAL_REQUIRED,
        ),
        (
            [
                {
                    "rule_id": "allow-uppercase-only",
                    "decision": "allow",
                    "operations": ["call_tool"],
                    "names": ["uppercase"],
                }
            ],
            PolicyDeniedError,
            ErrorCode.POLICY_DENIED,
        ),
        (
            [
                {
                    "rule_id": "allow-safe-echo",
                    "decision": "allow",
                    "operations": ["call_tool"],
                    "names": ["echo"],
                    "arguments": {
                        "properties": {"value": {"exact": "safe"}},
                        "required": ["value"],
                        "allow_extra": False,
                    },
                }
            ],
            PolicyDeniedError,
            ErrorCode.POLICY_DENIED,
        ),
    ],
    ids=["deny-overrides-approval", "approval-required", "no-match", "arguments"],
)
async def test_policy_denial_paths_have_zero_server_receipts(
    tmp_path: Path,
    policy_rules: list[dict[str, Any]],
    expected_error: type[Exception],
    expected_code: ErrorCode,
) -> None:
    client, receipt_path, _, _, _ = _client(
        tmp_path, policy_rules=policy_rules
    )

    async with client:
        with pytest.raises(expected_error) as captured:
            await client.call_tool("echo", {"value": "unsafe"})

    assert captured.value.code is expected_code  # type: ignore[attr-defined]
    assert _receipts(receipt_path) == []


@pytest.mark.anyio
async def test_missing_or_invalid_configuration_denies_before_dispatch(
    tmp_path: Path,
) -> None:
    missing_client, missing_receipts, _, _, _ = _client(
        tmp_path / "missing", include_configuration=False
    )
    (tmp_path / "missing").mkdir()
    async with missing_client:
        with pytest.raises(PolicyDeniedError):
            await missing_client.call_tool("echo", {"value": "blocked"})
    assert _receipts(missing_receipts) == []

    invalid_path = tmp_path / "invalid"
    invalid_path.mkdir()
    invalid_client, invalid_receipts, _, manager, _ = _client(invalid_path)
    with pytest.raises(ConfigurationError):
        manager.load_document({"schema_version": 1})
    async with invalid_client:
        with pytest.raises(ConfigurationError):
            await invalid_client.call_tool("echo", {"value": "blocked"})
    assert _receipts(invalid_receipts) == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "key_material",
    [None, b"too-short"],
    ids=["missing", "invalid"],
)
async def test_missing_or_invalid_required_key_blocks_tool_dispatch(
    tmp_path: Path,
    key_material: bytes | None,
) -> None:
    client, receipt_path, _, _, _ = _client(
        tmp_path,
        key_material=key_material,
    )

    async with client:
        with pytest.raises(KeyUnavailableError) as captured:
            await client.call_tool("echo", {"value": "blocked"})

    assert captured.value.code is ErrorCode.KEY_UNAVAILABLE
    assert _receipts(receipt_path) == []


@pytest.mark.anyio
async def test_missing_or_narrow_grant_denies_before_dispatch(tmp_path: Path) -> None:
    no_grant_path = tmp_path / "no-grant"
    no_grant_path.mkdir()
    no_grant_client, no_grant_receipts, _, _, _ = _client(
        no_grant_path, include_grant=False
    )
    async with no_grant_client:
        with pytest.raises(CapabilityDeniedError):
            await no_grant_client.call_tool("echo", {"value": "blocked"})
    assert _receipts(no_grant_receipts) == []

    narrow_path = tmp_path / "narrow"
    narrow_path.mkdir()
    uppercase_only = frozenset(
        {OperationPermission(OperationKind.CALL_TOOL, "uppercase")}
    )
    narrow_client, narrow_receipts, _, _, _ = _client(
        narrow_path, grant_operations=uppercase_only
    )
    async with narrow_client:
        with pytest.raises(CapabilityDeniedError):
            await narrow_client.call_tool("echo", {"value": "blocked"})
    assert _receipts(narrow_receipts) == []


@pytest.mark.anyio
async def test_reloaded_policy_and_attenuated_grant_control_subsequent_calls(
    tmp_path: Path,
) -> None:
    client, receipt_path, _, manager, _ = _client(tmp_path)

    async with client:
        first = await client.call_tool("echo", {"value": "before"})
        assert first.content[0].data["text"] == "echo:before"

        document = manager.capture_snapshot().to_dict()
        document.pop("snapshot_version")
        document["policy"] = {
            "version": "client-policy-v2",
            "rules": [
                {
                    "rule_id": "allow-safe-echo",
                    "decision": "allow",
                    "operations": ["call_tool"],
                    "names": ["echo"],
                    "arguments": {
                        "properties": {"value": {"exact": "safe"}},
                        "required": ["value"],
                        "allow_extra": False,
                    },
                },
                {
                    "rule_id": "allow-uppercase",
                    "decision": "allow",
                    "operations": ["call_tool"],
                    "names": ["uppercase"],
                },
            ],
        }
        manager.load_document(document)

        with pytest.raises(PolicyDeniedError):
            await client.call_tool("echo", {"value": "unsafe"})

        with pytest.raises(CapabilityDeniedError):
            client.attenuate_capability(
                CapabilityAttenuation(
                    grant_id="expanded-child", call_budget=CallBudget(101)
                )
            )

        client.attenuate_capability(
            CapabilityAttenuation(
                grant_id="safe-echo-child",
                operations=frozenset(
                    {OperationPermission(OperationKind.CALL_TOOL, "echo")}
                ),
                constraints=ArgumentConstraints(
                    properties={"value": ExactConstraint("safe")},
                    required=frozenset({"value"}),
                    allow_extra=False,
                ),
                call_budget=CallBudget(2),
            )
        )

        with pytest.raises(CapabilityDeniedError):
            await client.call_tool("uppercase", {"value": "safe"})
        second = await client.call_tool("echo", {"value": "safe"})
        assert second.content[0].data["text"] == "echo:safe"

    assert _receipts(receipt_path) == ["echo", "echo"]


@pytest.mark.anyio
async def test_stdio_inspects_discovery_tool_resource_and_prompt_content(
    tmp_path: Path,
) -> None:
    detector = FakeModelBackedDetector(
        detector_id="tests.recording",
        version="content-paths-v1",
    )
    client, _, _, _, _ = _client(
        tmp_path,
        detector_bindings=(_binding(detector),),
    )

    async with client:
        await client.list_tools()
        await client.call_tool("echo", {"value": "inspected-tool-argument"})
        await client.list_resources()
        await client.read_resource("memory://contract/item")
        await client.list_prompts()
        await client.get_prompt("contract-prompt", {"subject": "inspected-prompt"})

    rendered_views = [
        view.canonical_bytes().decode("utf-8")
        for view in detector.inspected_payloads
    ]
    rendered = "\n".join(rendered_views)

    # Every supported operation contributes a request and response inspection.
    assert len(rendered_views) == 12
    assert "Echo a value through the MCP tool result" in rendered
    assert "inspected-tool-argument" in rendered
    assert "echo:inspected-tool-argument" in rendered
    assert "Contract resource" in rendered
    assert "resource-content" in rendered
    assert "Contract prompt" in rendered
    assert "inspected-prompt" in rendered
    assert "Review inspected-prompt" in rendered


@pytest.mark.anyio
async def test_required_request_failure_denies_before_stdio_dispatch(
    tmp_path: Path,
) -> None:
    outcomes: list[Any] = []
    detector = SelectiveFailureDetector(outcomes)
    client, receipt_path, _, _, _ = _client(
        tmp_path,
        detector_bindings=(_binding(detector),),
        outcome_sink=outcomes.append,
    )

    async with client:
        with pytest.raises(DetectorFailedError) as captured:
            await client.call_tool("echo", {"value": "block-request"})

    assert captured.value.code is ErrorCode.DETECTOR_FAILED
    assert outcomes == []
    assert _receipts(receipt_path) == []


@pytest.mark.anyio
async def test_required_response_failure_withholds_content_after_recording_outcome(
    tmp_path: Path,
) -> None:
    outcomes: list[Any] = []
    detector = SelectiveFailureDetector(outcomes)
    client, receipt_path, _, _, _ = _client(
        tmp_path,
        detector_bindings=(_binding(detector),),
        outcome_sink=outcomes.append,
    )

    async with client:
        result = await client.call_tool(
            "echo",
            {"value": "blocked-content"},
            operation_id="op-withheld",
        )

    assert isinstance(result, WithheldResult)
    assert result.operation_id == "op-withheld"
    assert result.execution_status is OutcomeStatus.SUCCEEDED
    assert result.reason_code == "required_response_detector_failed"
    assert "content" not in result.to_dict()
    assert "echo:blocked-content" not in repr(result)
    assert _receipts(receipt_path) == ["echo"]

    assert [outcome.response_release for outcome in outcomes] == [
        ResponseReleaseStatus.PENDING,
        ResponseReleaseStatus.WITHHELD,
    ]
    recorded = client.get_operation_outcome("op-withheld")
    assert recorded is not None
    assert recorded.outcome_id == result.outcome_id
    assert recorded.status is OutcomeStatus.SUCCEEDED
    assert recorded.response_release is ResponseReleaseStatus.WITHHELD


@pytest.mark.anyio
async def test_truncation_policy_marks_released_response_and_inspects_bounded_copies(
    tmp_path: Path,
) -> None:
    detector = FakeModelBackedDetector(
        detector_id="tests.truncation",
        version="truncation-v1",
    )
    original_value = "x" * 200
    arguments = {"value": original_value}
    client, receipt_path, _, _, _ = _client(
        tmp_path,
        detector_bindings=(_binding(detector),),
        payload_bounds=PayloadBounds(max_depth=6, max_items=100, max_bytes=64),
        oversized_payload_policy=OversizedPayloadPolicy.TRUNCATE,
    )

    async with client:
        result = await client.call_tool("echo", arguments)

    assert not isinstance(result, WithheldResult)
    assert result.content[0].data["text"] == f"echo:{original_value}"
    assert result.inspection.truncated is True
    assert result.inspection.truncation_reasons
    assert len(detector.inspected_payloads) == 2
    assert all(view.truncated for view in detector.inspected_payloads)
    assert all(view.canonical_size_bytes <= 64 for view in detector.inspected_payloads)
    assert arguments == {"value": original_value}
    assert _receipts(receipt_path) == ["echo"]


@pytest.mark.anyio
async def test_audit_events_are_correlated_ordered_and_secret_safe(
    tmp_path: Path,
) -> None:
    sink = InMemoryAuditSink()
    client, receipt_path, _, _, _ = _client(
        tmp_path,
        audit_recorder=AuditRecorder(sinks=(sink,)),
    )

    async with client:
        await client.call_tool(
            "echo",
            {"value": "audit-secret-argument"},
            operation_id="audit-operation",
        )

    events = sink.events
    assert [event.event_type for event in events] == [
        AuditEventType.DECISION,
        AuditEventType.INSPECTION,
        AuditEventType.DISPATCH,
        AuditEventType.OUTCOME,
        AuditEventType.INSPECTION,
        AuditEventType.OUTCOME,
    ]
    assert {event.session_id for event in events} == {"facade-integration-session"}
    assert {event.operation_id for event in events} == {"audit-operation"}
    assert all(event.transaction_id is None for event in events)
    serialized = "\n".join(str(event.to_dict()) for event in events)
    assert "audit-secret-argument" not in serialized
    assert _receipts(receipt_path) == ["echo"]


@pytest.mark.anyio
async def test_audits_sequence_contributors_and_capability_lineage(
    tmp_path: Path,
) -> None:
    attenuation = CapabilityAttenuation(
        grant_id="risk-child",
        operations=frozenset(
            {OperationPermission(OperationKind.CALL_TOOL, "echo")}
        ),
        call_budget=CallBudget(1),
    )
    tracker = SessionRiskTracker(
        max_events_per_session=8,
        rules=(
            ToxicToolCombination(
                rule_id="echo-then-uppercase",
                sequence=(
                    ToxicSequenceStep(operation_name="echo"),
                    ToxicSequenceStep(operation_name="uppercase"),
                ),
                max_event_window=4,
                decision=DecisionOutcome.REQUIRE_APPROVAL,
                attenuation=attenuation,
            ),
        ),
    )
    sink = InMemoryAuditSink()
    client, _, _, _, _ = _client(
        tmp_path,
        audit_recorder=AuditRecorder(sinks=(sink,)),
        risk_tracker=tracker,
    )

    async with client:
        await client.call_tool("echo", {"value": "first"})
        with pytest.raises(ApprovalRequiredError):
            await client.call_tool(
                "uppercase",
                {"value": "second"},
                operation_id="sequence-operation",
            )

    sequence_event = next(
        event
        for event in sink.events
        if event.reason_code == "sequence_finding"
    )
    contributors = sequence_event.metadata["contributing_event_ids"]
    assert isinstance(contributors, tuple)
    assert len(contributors) == 2
    assert all(isinstance(event_id, str) and event_id for event_id in contributors)
    assert sequence_event.operation_id == "sequence-operation"

    attenuation_event = next(
        event
        for event in sink.events
        if event.event_type is AuditEventType.ATTENUATION
    )
    assert attenuation_event.operation_id == "sequence-operation"
    assert attenuation_event.metadata["parent_grant_id"] == "client-root"
    assert attenuation_event.metadata["child_grant_id"] == "risk-child"


@pytest.mark.anyio
async def test_required_audit_sink_failure_blocks_before_server_dispatch(
    tmp_path: Path,
) -> None:
    def fail_required_sink(event: AuditEvent) -> None:
        raise OSError("audit destination is unavailable")

    recorder = AuditRecorder(
        sinks=(ApplicationAuditSink(fail_required_sink, sink_id="required"),),
        required_sink_ids=("required",),
    )
    client, receipt_path, _, _, _ = _client(tmp_path, audit_recorder=recorder)

    async with client:
        with pytest.raises(AuditWriteError) as captured:
            await client.call_tool("echo", {"value": "must-not-dispatch"})

    assert captured.value.code is ErrorCode.AUDIT_FAILED
    assert _receipts(receipt_path) == []



def _pipeline_budget(
    *,
    total_seconds: float,
    stage_seconds: dict[DeadlineStage, float],
    started_at_monotonic: float | None = None,
) -> DeadlineBudget:
    return DeadlineBudget(
        total_seconds=total_seconds,
        stage_seconds=stage_seconds,
        started_at_monotonic=started_at_monotonic,
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("elapsed", "stage_seconds", "expected_stage"),
    [
        (
            1.0,
            {stage: 0.1 for stage in DeadlineStage},
            DeadlineStage.POLICY,
        ),
        (
            0.275,
            {
                DeadlineStage.POLICY: 0.01,
                DeadlineStage.INSPECTION: 0.1,
                DeadlineStage.JOURNAL: 0.01,
                DeadlineStage.DISPATCH: 0.01,
                DeadlineStage.RESPONSE: 0.01,
            },
            DeadlineStage.INSPECTION,
        ),
        (
            0.275,
            {
                DeadlineStage.POLICY: 0.01,
                DeadlineStage.INSPECTION: 0.01,
                DeadlineStage.JOURNAL: 0.03,
                DeadlineStage.DISPATCH: 0.01,
                DeadlineStage.RESPONSE: 0.01,
            },
            DeadlineStage.JOURNAL,
        ),
        (
            0.24,
            {
                DeadlineStage.POLICY: 0.01,
                DeadlineStage.INSPECTION: 0.01,
                DeadlineStage.JOURNAL: 0.01,
                DeadlineStage.DISPATCH: 0.1,
                DeadlineStage.RESPONSE: 0.01,
            },
            DeadlineStage.DISPATCH,
        ),
    ],
    ids=("policy", "inspection", "journal", "dispatch"),
)
async def test_unaffordable_pre_dispatch_stages_stop_before_server_contact(
    tmp_path: Path,
    elapsed: float,
    stage_seconds: dict[DeadlineStage, float],
    expected_stage: DeadlineStage,
) -> None:
    """**Validates: Requirements 17.1, 17.3, 17.7**"""

    client, receipts, _, _, _ = _client(tmp_path)

    async with client:
        budget = _pipeline_budget(
            total_seconds=0.3,
            stage_seconds=stage_seconds,
            started_at_monotonic=time.monotonic() - elapsed,
        )
        with pytest.raises(
            DeadlineExceededError,
            match=f"insufficient_deadline_budget_for_{expected_stage.value}",
        ):
            await client.call_tool("echo", {"value": "never-dispatched"}, deadline_budget=budget)

    assert _receipts(receipts) == []


@pytest.mark.anyio
async def test_response_budget_exhaustion_withholds_after_verified_dispatch(
    tmp_path: Path,
) -> None:
    """**Validates: Requirements 17.1, 17.3, 7.4**"""

    client, receipts, _, _, _ = _client(tmp_path)
    budget = _pipeline_budget(
        total_seconds=0.3,
        stage_seconds={
            DeadlineStage.POLICY: 0.01,
            DeadlineStage.INSPECTION: 0.01,
            DeadlineStage.JOURNAL: 0.01,
            DeadlineStage.DISPATCH: 0.1,
            # A full-total response reservation is never affordable after a
            # dispatch, so no response inspection may begin.
            DeadlineStage.RESPONSE: 0.3,
        },
    )

    async with client:
        result = await client.call_tool(
            "echo", {"value": "completed"}, operation_id="response-budget", deadline_budget=budget
        )

    assert isinstance(result, WithheldResult)
    assert result.execution_status is OutcomeStatus.SUCCEEDED
    assert result.reason_code == "response_processing_unavailable"
    recorded = client.get_operation_outcome("response-budget")
    assert recorded is not None
    assert recorded.status is OutcomeStatus.SUCCEEDED
    assert recorded.response_release is ResponseReleaseStatus.WITHHELD
    assert _receipts(receipts) == ["echo"]


@pytest.mark.anyio
async def test_saturated_operation_queue_rejects_excess_work_without_dispatch(
    tmp_path: Path,
) -> None:
    """**Validates: Requirements 17.5, 17.7**"""

    manager = DeadlineAndQuotaManager(
        quotas=QuotaLimits(
            max_concurrent_sessions=2,
            max_concurrent_operations=1,
            max_payload_bytes=4096,
            max_findings_per_operation=10,
            max_audit_events_per_operation=20,
            max_queue_size=1,
            max_journal_bytes=1_000_000,
        ),
        deadline_budget=DeadlineBudget(
            total_seconds=2,
            stage_seconds={
                DeadlineStage.POLICY: 0.1,
                DeadlineStage.INSPECTION: 0.1,
                DeadlineStage.JOURNAL: 0.1,
                DeadlineStage.DISPATCH: 1,
                DeadlineStage.RESPONSE: 0.1,
            },
        ),
    )
    client, receipts, _, _, _ = _client(tmp_path, deadline_quota_manager=manager)

    async with client:
        slow = asyncio.create_task(
            client.call_tool("slow", {"delay_seconds": 0.2}, operation_id="slow-operation")
        )
        for _ in range(40):
            if "slow" in _receipts(receipts):
                break
            await asyncio.sleep(0.01)
        queued = asyncio.create_task(
            client.call_tool("echo", {"value": "queued"}, operation_id="queued-operation")
        )
        await asyncio.sleep(0)
        with pytest.raises(BackpressureError, match="operation_queue_full"):
            await client.call_tool("echo", {"value": "rejected"}, operation_id="rejected-operation")
        await slow
        await queued

    assert _receipts(receipts) == ["slow", "echo"]


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ("timeout", "cancellation"))
async def test_post_dispatch_timeout_and_cancellation_record_unknown_outcomes(
    tmp_path: Path, mode: str
) -> None:
    """**Validates: Requirements 7.4, 17.1, 17.8**"""

    client, receipts, _, _, _ = _client(tmp_path)
    budget = _pipeline_budget(
        total_seconds=0.5,
        stage_seconds={
            DeadlineStage.POLICY: 0.05,
            DeadlineStage.INSPECTION: 0.05,
            DeadlineStage.JOURNAL: 0.05,
            DeadlineStage.DISPATCH: 0.1,
            DeadlineStage.RESPONSE: 0.05,
        },
    )
    operation_id = f"{mode}-unknown"

    async with client:
        call = asyncio.create_task(
            client.call_tool(
                "slow",
                {"delay_seconds": 1},
                operation_id=operation_id,
                deadline_budget=budget,
            )
        )
        if mode == "cancellation":
            for _ in range(40):
                if "slow" in _receipts(receipts):
                    break
                await asyncio.sleep(0.01)
            call.cancel()
        with pytest.raises((MCPAdapterError, asyncio.CancelledError)):
            await call

    outcome = client.get_operation_outcome(operation_id)
    assert outcome is not None
    assert outcome.status is OutcomeStatus.UNKNOWN
    assert outcome.reconciliation_case_id is not None
    assert outcome.response_release is ResponseReleaseStatus.NOT_APPLICABLE
    assert _receipts(receipts) == ["slow"]
