"""Regression checks for the public security documentation."""

from __future__ import annotations

import asyncio
from pathlib import Path
import re

from secureprotocol import OperationOutcome, OutcomeStatus, ResponseReleaseStatus, WithheldResult


PROJECT_ROOT = Path(__file__).resolve().parents[1]
README = PROJECT_ROOT / "README.md"
PYTHON_SNIPPET = re.compile(r"```python\n(.*?)\n```", re.DOTALL)
MARKDOWN_LINK = re.compile(r"\[[^]]+\]\(([^)]+)\)")


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _anchor(heading: str) -> str:
    normalized = heading.lower()
    normalized = re.sub(r"[^a-z0-9 _-]", "", normalized)
    return re.sub(r"[ _]+", "-", normalized).strip("-")


def test_readme_includes_required_security_sections_and_prominent_limits() -> None:
    readme = _readme()
    required_sections = {
        "Configure a local server",
        "Security boundaries",
        "Human review and authentication",
        "Response withholding and cancellation",
        "Recovery guarantees and limits",
        "Keys and protected recovery data",
        "Evaluation and release gates",
        "Retention, quotas, and latency",
    }
    headings = set(re.findall(r"^##? (.+)$", readme, flags=re.MULTILINE))

    assert required_sections <= headings

    prominent_text = re.sub(r"[*>\s]+", " ", readme[: readme.index("## Contents")])
    assert "cooperative trust" in prominent_text.lower()
    assert "not an operating-system sandbox" in prominent_text.lower()
    assert "Recovery limit" in prominent_text
    assert "does not prove that an external effect did not occur" in prominent_text
    assert "launch hardening, not operating-system isolation" in readme
    assert "not a universal rollback" in readme


def test_readme_links_resolve_to_local_files_or_headings() -> None:
    readme = _readme()
    anchors = {
        _anchor(heading)
        for heading in re.findall(r"^#+ (.+)$", readme, flags=re.MULTILINE)
    }

    for link in MARKDOWN_LINK.findall(readme):
        target = link.split(maxsplit=1)[0]
        if target.startswith(("https://", "http://", "mailto:")):
            continue
        path_text, separator, anchor = target.partition("#")
        if path_text:
            assert (PROJECT_ROOT / path_text).is_file(), f"broken documentation link: {target}"
        if separator:
            assert anchor in anchors, f"broken documentation anchor: {target}"


def test_readme_python_snippets_execute_and_demonstrate_public_api(tmp_path: Path) -> None:
    snippets = PYTHON_SNIPPET.findall(_readme())
    assert snippets

    namespaces: list[dict[str, object]] = []
    for snippet in snippets:
        namespace: dict[str, object] = {}
        exec(compile(snippet, str(README), "exec"), namespace)
        namespaces.append(namespace)

    launch_spec, launch_policy = namespaces[0]["launch_configuration"](str(tmp_path))
    assert launch_spec.working_directory == str(tmp_path.resolve())
    assert launch_policy.allowed_argument_vectors == (("-m", "my_agent.local_mcp_server"),)

    class ApplicationKeyProvider:
        async def get_key(self, purpose: object) -> bytes:
            return b"k" * 32

    key = asyncio.run(namespaces[2]["audit_integrity_key"](ApplicationKeyProvider()))
    assert key == b"k" * 32

    withheld = WithheldResult(
        operation_id="operation-1",
        outcome_id="outcome-1",
        execution_status=OutcomeStatus.SUCCEEDED,
        reason_code="required_detector_failed",
    )
    outcome = OperationOutcome(
        outcome_id="outcome-1",
        operation_id="operation-1",
        status=OutcomeStatus.SUCCEEDED,
        reason_code="tool_completed",
        response_release=ResponseReleaseStatus.WITHHELD,
    )

    class Client:
        def get_operation_outcome(self, operation_id: str) -> OperationOutcome | None:
            return outcome if operation_id == outcome.operation_id else None

    handled = asyncio.run(namespaces[1]["handle_tool_result"](Client(), withheld))
    assert handled == {
        "released": False,
        "operation_id": "operation-1",
        "outcome": "succeeded",
        "reason": "required_detector_failed",
    }
