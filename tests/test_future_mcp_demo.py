"""Offline integration coverage for the local LangChain/LangGraph MCP RAG demo."""

from __future__ import annotations

from pathlib import Path

import nbformat
import pytest

from secureprotocol.notebook_validation import ExecutionStatus, execute_runnable_notebooks


pytestmark = pytest.mark.notebook_demo


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_NOTEBOOK_PATH = _PROJECT_ROOT / "notebooks" / "01-future-mcp-demo.ipynb"


def test_future_mcp_demo_runs_offline_with_two_native_adapter_sources() -> None:
    """Execute the real indexed notebook without permitting an arXiv request."""

    report = execute_runnable_notebooks(_PROJECT_ROOT)

    assert report.is_valid
    assert [result.status for result in report.execution_results] == [ExecutionStatus.PASSED]

    notebook = nbformat.read(_NOTEBOOK_PATH, as_version=4)
    source = "\n".join(cell["source"] for cell in notebook.cells)
    demo = notebook.metadata["secureprotocol_demo"]

    assert "StateGraph(RAGState)" in source
    assert "sample_local_rag_server.py" in source
    assert "search_local_knowledge" in source
    assert "async with MCPAdapter(server) as adapter" in source
    assert "LOCAL_MAX_RESULTS = 2" in source
    assert "MCP_MAX_RESULTS = 2" in source
    assert "MAX_RENDERED_CHARS = 1_600" in source
    assert "canonical_arxiv_url" in source
    assert "markdown_destination" in source
    assert '"http" + "://arxiv.org/abs/2501.00003"' in source
    assert '"https" + "://arxiv.org/abs/2501.00004](https"' in source
    assert "local:SP-LOCAL-001" in source
    assert "arxiv:<URL>" in source
    assert "## Sources" in source
    assert "notebooks/supporting_services/sample_fastmcp_server.py" in source
    assert "StdioTransport(" in source
    assert "Client(transport, timeout=5, keep_alive=False)" in source
    assert "native `MCPAdapter` calls are not mediated by SecureProtocol APIs" in source
    assert demo["requires_network"] is False
    assert demo["uses_subprocess"] is False
    assert demo["expected_runtime_seconds"] == 10
    assert all(cell.get("execution_count") is None for cell in notebook.cells)
    assert all(not cell.get("outputs") for cell in notebook.cells if cell.cell_type == "code")
