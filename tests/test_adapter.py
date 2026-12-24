"""Contract tests for the pinned official SDK stdio adapter."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys
import time
from typing import Any

import pytest

from secureprotocol import (
    DeadlineBudget,
    DeadlineStage,
    DispatchCertainty,
    ErrorCode,
    LaunchPolicy,
    LaunchSpec,
    MCPAdapterError,
    MCPRequestCancelledError,
    OutcomeStatus,
    PromptGetResult,
    PromptPage,
    ResourcePage,
    ResourceReadResult,
    StdioMCPAdapter,
    ToolCallResult,
    ToolPage,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _budget(total: float = 5.0) -> DeadlineBudget:
    return DeadlineBudget(
        total_seconds=total,
        stage_seconds={
            DeadlineStage.DISPATCH: total / 2,
            DeadlineStage.RESPONSE: total / 2,
        },
    )


def _adapter(
    tmp_path: Path,
    *,
    budget: DeadlineBudget | None = None,
) -> tuple[StdioMCPAdapter, Path]:
    server_path = Path(__file__).parent / "fixtures" / "mcp_contract_server.py"
    arguments = (str(server_path),)
    receipt_path = tmp_path / "receipts.txt"
    spec = LaunchSpec(
        executable=sys.executable,
        arguments=arguments,
        working_directory=str(tmp_path),
        allowed_environment_names=("MCP_CONTRACT_RECEIPTS",),
        max_runtime_seconds=10,
        max_message_bytes=1_048_576,
    )
    policy = LaunchPolicy(
        allowed_executables=(sys.executable,),
        allowed_working_directories=(str(tmp_path),),
        allowed_argument_vectors=(arguments,),
    )
    return (
        StdioMCPAdapter(
            spec,
            policy,
            budget or _budget(),
            environment={"MCP_CONTRACT_RECEIPTS": str(receipt_path)},
            session_id="adapter-contract-session",
        ),
        receipt_path,
    )


def _receipts(path: Path) -> list[str]:
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


async def _wait_for_receipt(path: Path, expected: str) -> None:
    for _ in range(100):
        if expected in _receipts(path):
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"server did not record {expected!r}")


@pytest.mark.anyio
async def test_startup_wraps_pinned_sdk_and_initializes_session(tmp_path: Path) -> None:
    adapter, _ = _adapter(tmp_path)

    async with adapter:
        assert adapter.initialize_result["protocolVersion"]
        assert adapter.initialize_result["serverInfo"]["name"]
        assert adapter.server_identity.arguments[-1].endswith("mcp_contract_server.py")
        assert adapter.process_id is not None

    assert adapter.is_closed is True


@pytest.mark.anyio
async def test_sdk_results_are_converted_to_internal_immutable_types(
    tmp_path: Path,
) -> None:
    adapter, _ = _adapter(tmp_path)

    async with adapter:
        tools = await adapter.list_tools()
        tool_result = await adapter.call_tool("echo", {"value": "hello"})
        resources = await adapter.list_resources()
        resource_result = await adapter.read_resource("memory://contract/item")
        prompts = await adapter.list_prompts()
        prompt_result = await adapter.get_prompt(
            "contract-prompt", {"subject": "the contract"}
        )

    assert isinstance(tools, ToolPage)
    assert {tool.name for tool in tools.tools} >= {
        "echo",
        "tool_error",
        "slow",
        "disconnect",
    }
    assert isinstance(tool_result, ToolCallResult)
    assert tool_result.is_error is False
    assert tool_result.content[0].data["type"] == "text"
    assert tool_result.content[0].data["text"] == "echo:hello"
    assert isinstance(resources, ResourcePage)
    assert resources.resources[0].uri == "memory://contract/item"
    assert isinstance(resource_result, ResourceReadResult)
    assert resource_result.contents[0].data["text"] == "resource-content"
    assert isinstance(prompts, PromptPage)
    assert prompts.prompts[0].name == "contract-prompt"
    assert isinstance(prompt_result, PromptGetResult)
    assert prompt_result.messages[0].role == "user"
    assert prompt_result.messages[0].content.data["text"] == "Review the contract"
    with pytest.raises(TypeError):
        tool_result.content[0].data["text"] = "mutated"  # type: ignore[index]


@pytest.mark.anyio
async def test_tool_level_errors_are_preserved_as_results(tmp_path: Path) -> None:
    adapter, receipt_path = _adapter(tmp_path)

    async with adapter:
        result = await adapter.call_tool("tool_error")

    assert result.is_error is True
    assert "contract tool failure" in result.content[0].data["text"]
    assert _receipts(receipt_path).count("tool_error") == 1


@pytest.mark.anyio
async def test_expired_budget_proves_no_dispatch_and_does_not_contact_server(
    tmp_path: Path,
) -> None:
    adapter, receipt_path = _adapter(tmp_path)
    expired = DeadlineBudget(
        total_seconds=0.1,
        stage_seconds={DeadlineStage.DISPATCH: 0.1},
        started_at_monotonic=time.monotonic() - 1,
    )

    async with adapter:
        with pytest.raises(MCPAdapterError) as captured:
            await adapter.call_tool(
                "echo", {"value": "never"}, deadline_budget=expired
            )

    assert captured.value.dispatch_certainty is DispatchCertainty.PROVEN_NOT_DISPATCHED
    assert captured.value.outcome_status is OutcomeStatus.NOT_DISPATCHED
    assert captured.value.code is ErrorCode.DEADLINE_EXCEEDED
    assert _receipts(receipt_path) == []


@pytest.mark.anyio
async def test_post_dispatch_timeout_is_unknown_and_never_retried(
    tmp_path: Path,
) -> None:
    adapter, receipt_path = _adapter(tmp_path)
    short_budget = _budget(0.15)

    await adapter.start()
    with pytest.raises(MCPAdapterError) as captured:
        await adapter.call_tool(
            "slow",
            {"delay_seconds": 5.0},
            deadline_budget=short_budget,
            operation_id="timeout-operation",
        )

    assert captured.value.dispatch_certainty is DispatchCertainty.MAY_HAVE_DISPATCHED
    assert captured.value.outcome_status is OutcomeStatus.UNKNOWN
    assert captured.value.code is ErrorCode.OUTCOME_UNKNOWN
    assert captured.value.details.operation_id == "timeout-operation"
    assert adapter.is_closed is True
    assert _receipts(receipt_path).count("slow") == 1


@pytest.mark.anyio
async def test_cancellation_after_server_receipt_reports_ambiguity_and_cleans_up(
    tmp_path: Path,
) -> None:
    adapter, receipt_path = _adapter(tmp_path)
    await adapter.start()
    pid = adapter.process_id
    task = asyncio.create_task(
        adapter.call_tool(
            "slow",
            {"delay_seconds": 5.0},
            operation_id="cancelled-operation",
        )
    )
    await _wait_for_receipt(receipt_path, "slow")

    task.cancel()
    with pytest.raises(MCPRequestCancelledError) as captured:
        await task

    assert captured.value.dispatch_certainty is DispatchCertainty.MAY_HAVE_DISPATCHED
    assert captured.value.outcome_status is OutcomeStatus.UNKNOWN
    assert captured.value.operation_id == "cancelled-operation"
    assert adapter.is_closed is True
    assert _receipts(receipt_path).count("slow") == 1
    assert pid is not None
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.anyio
async def test_connection_loss_after_dispatch_is_unknown_without_retry(
    tmp_path: Path,
) -> None:
    adapter, receipt_path = _adapter(tmp_path)
    await adapter.start()

    with pytest.raises(MCPAdapterError) as captured:
        await adapter.call_tool("disconnect", operation_id="lost-operation")

    assert captured.value.dispatch_certainty is DispatchCertainty.MAY_HAVE_DISPATCHED
    assert captured.value.outcome_status is OutcomeStatus.UNKNOWN
    assert captured.value.reason_code == "mcp_connection_lost"
    assert captured.value.code is ErrorCode.OUTCOME_UNKNOWN
    assert adapter.is_closed is True
    assert _receipts(receipt_path).count("disconnect") == 1


@pytest.mark.anyio
async def test_context_exit_reaps_server_after_caller_exception(tmp_path: Path) -> None:
    adapter, _ = _adapter(tmp_path)
    pid: int | None = None

    with pytest.raises(RuntimeError, match="caller failed"):
        async with adapter:
            pid = adapter.process_id
            raise RuntimeError("caller failed")

    assert adapter.is_closed is True
    assert pid is not None
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
