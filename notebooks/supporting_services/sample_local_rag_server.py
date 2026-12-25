"""A bounded FastMCP tool for searching deterministic local RAG knowledge.

Run this module directly to start a local stdio MCP server. It uses only the
checked-in knowledge records and does not require credentials or network access.
"""

from __future__ import annotations

import re
from typing import Any

from fastmcp import FastMCP


MAX_RESULTS = 3
DEFAULT_RESULTS = 2
MAX_TOPIC_LENGTH = 120
MAX_RECORD_LENGTH = 320
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

_LOCAL_KNOWLEDGE: tuple[dict[str, str], ...] = (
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
    {
        "source_id": "SP-LOCAL-003",
        "title": "Sample arXiv server boundary",
        "content": (
            "The checked-in sample FastMCP server validates topic length and result "
            "count before making its live arXiv metadata request."
        ),
    },
)

server = FastMCP("sample-local-rag-search")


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


def _search(topic: str, max_results: int) -> list[dict[str, str]]:
    topic_tokens = set(_TOKEN_PATTERN.findall(topic.casefold()))
    ranked: list[tuple[int, dict[str, str]]] = []
    for record in _LOCAL_KNOWLEDGE:
        searchable = f"{record['title']} {record['content']}".casefold()
        score = len(topic_tokens.intersection(_TOKEN_PATTERN.findall(searchable)))
        if score:
            ranked.append((score, record))
    ranked.sort(key=lambda item: (-item[0], item[1]["source_id"]))
    return [
        {
            "source_id": record["source_id"],
            "title": record["title"][:MAX_RECORD_LENGTH],
            "content": record["content"][:MAX_RECORD_LENGTH],
        }
        for _, record in ranked[:max_results]
    ]


@server.tool(
    name="search_local_knowledge",
    description="Search bounded checked-in local knowledge for a topic.",
)
def search_local_knowledge(topic: str, max_results: int = DEFAULT_RESULTS) -> dict[str, Any]:
    """Return deterministic bounded local knowledge records for a topic."""

    normalized_topic = _normalize_topic(topic)
    bounded_results = _validate_max_results(max_results)
    records = _search(normalized_topic, bounded_results)
    return {
        "topic": normalized_topic,
        "records": records,
        "result_count": len(records),
        "max_results": bounded_results,
    }


if __name__ == "__main__":
    server.run(transport="stdio")
