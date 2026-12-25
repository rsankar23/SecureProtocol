"""Offline coverage for the sample arXiv FastMCP server."""

from __future__ import annotations

import asyncio
import importlib.util
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse
from urllib.request import Request

import pytest


pytestmark = pytest.mark.notebook_demo


_SERVER_PATH = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "supporting_services"
    / "sample_fastmcp_server.py"
)


def _load_server_module() -> object:
    spec = importlib.util.spec_from_file_location("sample_fastmcp_server", _SERVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Response:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, _size: int) -> bytes:
        return self._body


def test_search_arxiv_returns_bounded_metadata_from_atom_feed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_server_module()
    requests = []
    feed = b"""<?xml version='1.0'?>
    <feed xmlns='http://www.w3.org/2005/Atom'>
      <entry>
        <id>https://arxiv.org/abs/1234.5678</id>
        <title>  Safe   MCP Research </title>
        <published>2025-01-01T00:00:00Z</published>
        <summary> A useful paper summary. </summary>
        <author><name>Ada Lovelace</name></author>
      </entry>
      <entry><id>https://arxiv.org/abs/incomplete</id></entry>
    </feed>"""

    def fake_urlopen(request: object, *, timeout: int) -> _Response:
        requests.append((request, timeout))
        return _Response(feed)

    monkeypatch.setattr(module, "urlopen", fake_urlopen)

    result = module.search_arxiv("  MCP   security ", max_results=2)

    assert result == {
        "topic": "MCP security",
        "papers": [
            {
                "title": "Safe MCP Research",
                "authors": ["Ada Lovelace"],
                "published": "2025-01-01T00:00:00Z",
                "summary": "A useful paper summary.",
                "url": "https://arxiv.org/abs/1234.5678",
            }
        ],
        "result_count": 1,
        "max_results": 2,
    }
    assert len(requests) == 1
    request, timeout = requests[0]
    query = parse_qs(urlparse(request.full_url).query)
    assert query["search_query"] == ["all:MCP security"]
    assert query["max_results"] == ["2"]
    assert timeout == module.REQUEST_TIMEOUT_SECONDS


def test_search_arxiv_rejects_invalid_limits_without_network_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_server_module()
    monkeypatch.setattr(
        module,
        "urlopen",
        lambda *_args, **_kwargs: pytest.fail("network request was attempted"),
    )

    with pytest.raises(ValueError, match="between 1 and 10"):
        module.search_arxiv("MCP", max_results=11)
    with pytest.raises(ValueError, match="must be an integer"):
        module.search_arxiv("MCP", max_results=True)


def test_search_arxiv_rejects_non_atom_xml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_server_module()
    monkeypatch.setattr(
        module,
        "urlopen",
        lambda *_args, **_kwargs: _Response(b"<html><body>Proxy error</body></html>"),
    )

    with pytest.raises(module.ArxivSearchError, match="unexpected search result format"):
        module.search_arxiv("MCP")


def test_search_arxiv_reports_incomplete_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_server_module()

    class IncompleteResponse:
        def __enter__(self) -> IncompleteResponse:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self, _size: int) -> bytes:
            raise IncompleteRead(b"<feed", 100)

    monkeypatch.setattr(module, "urlopen", lambda *_args, **_kwargs: IncompleteResponse())

    with pytest.raises(module.ArxivSearchError, match="unavailable or timed out"):
        module.search_arxiv("MCP")


def test_reject_redirect_handler_blocks_remote_redirects() -> None:
    module = _load_server_module()
    request = Request(module.ARXIV_QUERY_URL)

    with pytest.raises(HTTPError, match="redirects are not permitted") as error:
        module._RejectRedirect().redirect_request(
            request,
            None,
            302,
            "Found",
            None,
            "http://127.0.0.1/",
        )

    assert error.value.code == 302


def test_search_arxiv_reports_malformed_feed_and_registers_one_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_server_module()
    monkeypatch.setattr(module, "urlopen", lambda *_args, **_kwargs: _Response(b"<feed"))

    with pytest.raises(module.ArxivSearchError, match="malformed search results"):
        module.search_arxiv("MCP")

    tools = asyncio.run(module.server.list_tools())
    assert [tool.name for tool in tools] == ["search_arxiv"]
