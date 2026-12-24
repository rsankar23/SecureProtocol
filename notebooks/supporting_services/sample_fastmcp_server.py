"""A bounded FastMCP tool for searching public arXiv metadata.

Run this module directly to start a local stdio MCP server. The tool uses arXiv's
public Atom API and does not require credentials.
"""

from __future__ import annotations

from collections.abc import Iterable
from http.client import HTTPException
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener
import xml.etree.ElementTree as ElementTree

from mcp.server.fastmcp import FastMCP


ARXIV_QUERY_URL = "https://export.arxiv.org/api/query"
MAX_RESULTS = 10
DEFAULT_RESULTS = 5
MAX_TOPIC_LENGTH = 200
REQUEST_TIMEOUT_SECONDS = 10
MAX_RESPONSE_BYTES = 1_000_000
MAX_TITLE_LENGTH = 500
MAX_SUMMARY_LENGTH = 2_000
MAX_AUTHOR_COUNT = 20
ATOM_NAMESPACE = "{http://www.w3.org/2005/Atom}"


class ArxivSearchError(RuntimeError):
    """Raised when arXiv cannot supply a safe search result."""


class _RejectRedirect(HTTPRedirectHandler):
    """Prevent arXiv redirects from reaching an unintended destination."""

    def redirect_request(
        self,
        request: Request,
        _file_pointer: object,
        status_code: int,
        _message: str,
        _headers: object,
        _new_url: str,
    ) -> Request:
        raise HTTPError(
            request.full_url,
            status_code,
            "arXiv redirects are not permitted",
            None,
            None,
        )


urlopen = build_opener(_RejectRedirect()).open


server = FastMCP("sample-arxiv-search", log_level="ERROR")


def _normalize_topic(topic: str) -> str:
    if not isinstance(topic, str):
        raise ValueError("topic must be a non-empty string")

    normalized = " ".join(topic.split())
    if not normalized:
        raise ValueError("topic must be a non-empty string")
    if len(normalized) > MAX_TOPIC_LENGTH:
        raise ValueError(f"topic must be at most {MAX_TOPIC_LENGTH} characters")
    if any(ord(character) < 32 for character in normalized):
        raise ValueError("topic must not contain control characters")
    return normalized


def _validate_max_results(max_results: int) -> int:
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        raise ValueError("max_results must be an integer")
    if not 1 <= max_results <= MAX_RESULTS:
        raise ValueError(f"max_results must be between 1 and {MAX_RESULTS}")
    return max_results


def _bounded_text(value: str | None, limit: int) -> str:
    return " ".join((value or "").split())[:limit]


def _authors(entry: ElementTree.Element) -> list[str]:
    authors: list[str] = []
    for author in entry.findall(f"{ATOM_NAMESPACE}author")[:MAX_AUTHOR_COUNT]:
        name = _bounded_text(author.findtext(f"{ATOM_NAMESPACE}name"), MAX_TITLE_LENGTH)
        if name:
            authors.append(name)
    return authors


def _entries(feed: bytes) -> Iterable[ElementTree.Element]:
    if b"<!DOCTYPE" in feed.upper():
        raise ArxivSearchError("arXiv returned an unsupported XML document")
    try:
        root = ElementTree.fromstring(feed)
    except ElementTree.ParseError as error:
        raise ArxivSearchError("arXiv returned malformed search results") from error
    if root.tag != f"{ATOM_NAMESPACE}feed":
        raise ArxivSearchError("arXiv returned an unexpected search result format")
    return root.findall(f"{ATOM_NAMESPACE}entry")


def _search(topic: str, max_results: int) -> list[dict[str, Any]]:
    query = urlencode(
        {
            "search_query": f"all:{topic}",
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    request = Request(
        f"{ARXIV_QUERY_URL}?{query}",
        headers={"User-Agent": "SecureProtocol-sample-fastmcp-server/1.0"},
    )

    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            feed = response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        raise ArxivSearchError(f"arXiv search failed with HTTP status {error.code}") from error
    except (HTTPException, TimeoutError, URLError, OSError) as error:
        raise ArxivSearchError("arXiv search is unavailable or timed out") from error

    if len(feed) > MAX_RESPONSE_BYTES:
        raise ArxivSearchError("arXiv search response exceeded the size limit")

    papers: list[dict[str, Any]] = []
    for entry in _entries(feed)[:max_results]:
        title = _bounded_text(entry.findtext(f"{ATOM_NAMESPACE}title"), MAX_TITLE_LENGTH)
        identifier = _bounded_text(entry.findtext(f"{ATOM_NAMESPACE}id"), MAX_TITLE_LENGTH)
        if not title or not identifier:
            continue
        papers.append(
            {
                "title": title,
                "authors": _authors(entry),
                "published": _bounded_text(
                    entry.findtext(f"{ATOM_NAMESPACE}published"), MAX_TITLE_LENGTH
                ),
                "summary": _bounded_text(
                    entry.findtext(f"{ATOM_NAMESPACE}summary"), MAX_SUMMARY_LENGTH
                ),
                "url": identifier,
            }
        )
    return papers


@server.tool(
    name="search_arxiv",
    description="Search arXiv for a research topic and return up to ten paper summaries.",
)
def search_arxiv(topic: str, max_results: int = DEFAULT_RESULTS) -> dict[str, Any]:
    """Return bounded metadata for papers matching a research topic.

    Args:
        topic: A research topic, up to 200 characters after whitespace normalization.
        max_results: Number of papers to return, from one through ten.
    """

    normalized_topic = _normalize_topic(topic)
    bounded_results = _validate_max_results(max_results)
    papers = _search(normalized_topic, bounded_results)
    return {
        "topic": normalized_topic,
        "papers": papers,
        "result_count": len(papers),
        "max_results": bounded_results,
    }


if __name__ == "__main__":
    server.run(transport="stdio")
