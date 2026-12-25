"""Offline coverage for the sample local RAG FastMCP server."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import pytest


pytestmark = pytest.mark.notebook_demo


_SERVER_PATH = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "supporting_services"
    / "sample_local_rag_server.py"
)


def _load_server_module() -> object:
    spec = importlib.util.spec_from_file_location("sample_local_rag_server", _SERVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_search_local_knowledge_returns_bounded_ranked_records() -> None:
    module = _load_server_module()

    result = module.search_local_knowledge("  MCP   adapter safety  ", max_results=2)

    assert result == {
        "topic": "MCP adapter safety",
        "records": [
            {
                "source_id": "SP-LOCAL-001",
                "title": "SecureProtocol adapter overview",
                "content": (
                    "SecureProtocol provides an official MCP SDK adapter with bounded stdio "
                    "process controls, approvals, and audit-oriented policy hooks."
                ),
            },
            {
                "source_id": "SP-LOCAL-002",
                "title": "LangChain integration boundary",
                "content": (
                    "Native LangChain MCPAdapter tooling is separate from SecureProtocol; "
                    "this repository does not expose a LangChain tool adapter."
                ),
            },
        ],
        "result_count": 2,
        "max_results": 2,
    }


def test_search_local_knowledge_rejects_invalid_limits_and_registers_one_tool() -> None:
    module = _load_server_module()

    with pytest.raises(ValueError, match="between 1 and 3"):
        module.search_local_knowledge("MCP", max_results=4)
    with pytest.raises(ValueError, match="must be an integer"):
        module.search_local_knowledge("MCP", max_results=True)
    with pytest.raises(ValueError, match="non-empty"):
        module.search_local_knowledge("   ")

    tools = asyncio.run(module.server.list_tools())
    assert [tool.name for tool in tools] == ["search_local_knowledge"]
