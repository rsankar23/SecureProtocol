"""Instrumented local MCP server for stdio adapter contract tests."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from mcp import types as mcp_types
from mcp.server.fastmcp import FastMCP


server = FastMCP("secureprotocol-contract-server", log_level="ERROR")


def _record(name: str) -> None:
    receipt_path = os.environ.get("MCP_CONTRACT_RECEIPTS")
    if receipt_path is None:
        return
    with Path(receipt_path).open("a", encoding="utf-8") as receipts:
        receipts.write(f"{name}\n")
        receipts.flush()


@server.tool(description="Echo a value through the MCP tool result")
def echo(value: str) -> str:
    _record("echo")
    return f"echo:{value}"


@server.tool(description="Return a second tool for pagination checks")
def uppercase(value: str) -> str:
    _record("uppercase")
    return value.upper()


@server.tool(description="Return an MCP tool-level error")
def tool_error() -> str:
    _record("tool_error")
    raise RuntimeError("contract tool failure")


@server.tool(description="Delay long enough to exercise timeout and cancellation")
async def slow(delay_seconds: float) -> str:
    _record("slow")
    await asyncio.sleep(delay_seconds)
    return "slow-complete"


@server.tool(description="Exit after receiving the request without returning a response")
def disconnect() -> str:
    _record("disconnect")
    os._exit(23)


@server.resource(
    "memory://contract/item",
    name="contract-resource",
    description="Contract resource",
    mime_type="text/plain",
)
def contract_resource() -> str:
    _record("read_resource")
    return "resource-content"


@server.resource(
    "memory://contract/second",
    name="second-contract-resource",
    description="Second contract resource",
    mime_type="text/plain",
)
def second_contract_resource() -> str:
    _record("read_second_resource")
    return "second-resource-content"


@server.prompt(name="contract-prompt", description="Contract prompt")
def contract_prompt(subject: str) -> str:
    _record("get_prompt")
    return f"Review {subject}"


@server.prompt(name="second-contract-prompt", description="Second contract prompt")
def second_contract_prompt(subject: str) -> str:
    _record("get_second_prompt")
    return f"Summarize {subject}"


def _cursor(request: object) -> str | None:
    params = getattr(request, "params", None)
    return None if params is None else getattr(params, "cursor", None)


def _configure_pagination() -> None:
    """Enable deterministic two-page discovery for facade integration tests."""

    if os.environ.get("MCP_CONTRACT_PAGINATE") != "1":
        return

    @server._mcp_server.list_tools()
    async def list_tools(
        request: mcp_types.ListToolsRequest,
    ) -> mcp_types.ListToolsResult:
        tools = await server.list_tools()
        if _cursor(request) is None:
            return mcp_types.ListToolsResult(
                tools=tools[:1], nextCursor="tools-page-2"
            )
        return mcp_types.ListToolsResult(tools=tools[1:])

    @server._mcp_server.list_resources()
    async def list_resources(
        request: mcp_types.ListResourcesRequest,
    ) -> mcp_types.ListResourcesResult:
        resources = await server.list_resources()
        if _cursor(request) is None:
            return mcp_types.ListResourcesResult(
                resources=resources[:1], nextCursor="resources-page-2"
            )
        return mcp_types.ListResourcesResult(resources=resources[1:])

    @server._mcp_server.list_prompts()
    async def list_prompts(
        request: mcp_types.ListPromptsRequest,
    ) -> mcp_types.ListPromptsResult:
        prompts = await server.list_prompts()
        if _cursor(request) is None:
            return mcp_types.ListPromptsResult(
                prompts=prompts[:1], nextCursor="prompts-page-2"
            )
        return mcp_types.ListPromptsResult(prompts=prompts[1:])


if __name__ == "__main__":
    pid_path = os.environ.get("MCP_CONTRACT_PID")
    if pid_path is not None:
        Path(pid_path).write_text(str(os.getpid()), encoding="utf-8")
    _configure_pagination()
    server.run(transport="stdio")
