"""Example-based coverage for notebook static validation and normalization."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

import nbformat
import pytest
from jupyter_client import KernelManager

import secureprotocol.notebook_validation as notebook_validation
from secureprotocol.notebook_validation import (
    NotebookNormalizationError,
    NotebookRuleId,
    normalize_notebook,
    validate_static,
)


_CATALOG_HEADER = "| Filename | Title | Purpose | Public API | Expected runtime | Local subprocess |"
_CATALOG_DIVIDER = "| --- | --- | --- | --- | --- | --- |"


def _template_document() -> dict[str, Any]:
    """Return a complete, output-free template notebook document."""

    cells = [
        nbformat.v4.new_markdown_cell("# Template title\n\nLearning objective: describe a safe demo."),
        nbformat.v4.new_markdown_cell("## Scope and safety notice"),
        nbformat.v4.new_markdown_cell("## Prerequisites"),
        nbformat.v4.new_markdown_cell("## Idempotent setup"),
        nbformat.v4.new_code_cell(""),
        nbformat.v4.new_markdown_cell("## Demonstration steps"),
        nbformat.v4.new_code_cell(""),
        nbformat.v4.new_markdown_cell("## Expected observations and security boundary"),
        nbformat.v4.new_markdown_cell("## Teardown"),
        nbformat.v4.new_code_cell(""),
    ]
    return nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "secureprotocol_demo": {
                "schema_version": 1,
                "title": "Template title",
                "summary": "A safe blank starter.",
                "status": "template",
                "requires_network": False,
                "uses_subprocess": False,
                "expected_runtime_seconds": 0,
                "public_api": [],
            },
        },
    )


def _runnable_document(*, uses_subprocess: bool = False, source: str | None = None) -> dict[str, Any]:
    """Return a minimally valid runnable notebook document."""

    return nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell("# Runnable demo"),
            nbformat.v4.new_code_cell(
                source
                or "from secureprotocol import OperationRequest\nOperationRequest"
            ),
        ],
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "secureprotocol_demo": {
                "schema_version": 1,
                "title": "Runnable demo",
                "summary": "Demonstrates a public SecureProtocol API.",
                "status": "runnable",
                "requires_network": False,
                "uses_subprocess": uses_subprocess,
                "expected_runtime_seconds": 5,
                "public_api": ["secureprotocol.OperationRequest"],
            },
        },
    )


def _catalog_row(document: dict[str, Any], filename: str) -> str:
    """Render the Catalog row that exactly mirrors runnable metadata."""

    demo = document["metadata"]["secureprotocol_demo"]
    public_api = ", ".join(f"`{value}`" for value in demo["public_api"])
    subprocess_indicator = "yes" if demo["uses_subprocess"] else "no"
    return (
        f"| {filename} | {demo['title']} | {demo['summary']} | {public_api} | "
        f"{demo['expected_runtime_seconds']} seconds | {subprocess_indicator} |"
    )


def _write_collection(
    tmp_path: Path,
    notebooks: dict[str, dict[str, Any] | str],
    *,
    catalog_rows: list[str] | None = None,
) -> Path:
    """Create a tracked, self-contained notebook collection for static checks."""

    root = tmp_path / "repository"
    notebook_root = root / "notebooks"
    notebook_root.mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        """[tool.hatch.build.targets.wheel]\nexclude = [\"/notebooks/**\", \"**/.ipynb_checkpoints/**\"]\n\n[tool.hatch.build.targets.sdist]\nexclude = [\"/notebooks/**\", \"**/.ipynb_checkpoints/**\"]\n""",
        encoding="utf-8",
    )
    rows = "\n".join(catalog_rows or ())
    (notebook_root / "README.md").write_text(
        f"# Notebook guide\n\n{_CATALOG_HEADER}\n{_CATALOG_DIVIDER}\n{rows}\n",
        encoding="utf-8",
    )
    for name, document in notebooks.items():
        path = notebook_root / name
        if isinstance(document, str):
            path.write_text(document, encoding="utf-8")
        else:
            path.write_text(json.dumps(document), encoding="utf-8")
    subprocess.run(["git", "init", "--quiet", str(root)], check=True)
    subprocess.run(
        ["git", "-C", str(root), "-c", "index.version=2", "add", "."],
        check=True,
    )
    return root


def _violation(
    report: Any, rule_id: NotebookRuleId, location: str) -> Any:
    """Return a violation matching its stable rule and actionable location."""

    return next(
        violation
        for violation in report.violations
        if violation.rule_id is rule_id and violation.location == location
    )


def test_static_validation_reports_malformed_metadata_field(tmp_path: Path) -> None:
    template = _template_document()
    del template["metadata"]["secureprotocol_demo"]["title"]
    root = _write_collection(tmp_path, {"00-template.ipynb": template})

    report = validate_static(root)

    violation = _violation(
        report,
        NotebookRuleId.MISSING_METADATA,
        "metadata.secureprotocol_demo.title",
    )
    assert violation.path == root / "notebooks" / "00-template.ipynb"
    assert "title" in violation.message


def test_static_validation_reports_both_duplicate_sequence_paths(tmp_path: Path) -> None:
    first = _runnable_document()
    second = _runnable_document()
    root = _write_collection(
        tmp_path,
        {
            "00-template.ipynb": _template_document(),
            "01-first-demo.ipynb": first,
            "01-second-demo.ipynb": second,
        },
        catalog_rows=[
            _catalog_row(first, "01-first-demo.ipynb"),
            _catalog_row(second, "01-second-demo.ipynb"),
        ],
    )

    report = validate_static(root)

    duplicate_paths = {
        violation.path.name
        for violation in report.violations
        if violation.rule_id is NotebookRuleId.DUPLICATE_SEQUENCE
        and violation.location == "filename"
    }
    assert duplicate_paths == {"01-first-demo.ipynb", "01-second-demo.ipynb"}


def test_static_validation_rejects_executable_template_code(tmp_path: Path) -> None:
    template = _template_document()
    template["cells"][4]["source"] = "print('not a blank placeholder')"
    root = _write_collection(tmp_path, {"00-template.ipynb": template})

    report = validate_static(root)

    violation = _violation(report, NotebookRuleId.INVALID_SECTION_ORDER, "cells[4]")
    assert violation.path.name == "00-template.ipynb"
    assert "empty code cell" in violation.message


def test_static_validation_reports_saved_outputs_without_output_content(tmp_path: Path) -> None:
    template = _template_document()
    template["cells"][4]["outputs"] = [
        nbformat.v4.new_output("stream", name="stdout", text="do not expose this output")
    ]
    root = _write_collection(tmp_path, {"00-template.ipynb": template})

    report = validate_static(root)

    violation = _violation(
        report,
        NotebookRuleId.SAVED_EXECUTION_STATE,
        "cells[4].outputs",
    )
    assert violation.path == root / "notebooks" / "00-template.ipynb"
    assert "do not expose this output" not in violation.message


def test_static_validation_redacts_token_marker_and_serializes_actionable_report(
    tmp_path: Path,
) -> None:
    token = "ghp_" + "A" * 36
    template = _template_document()
    template["cells"][0]["source"] += f"\n\nExample marker: {token}"
    root = _write_collection(tmp_path, {"00-template.ipynb": template})

    report = validate_static(root)

    violation = _violation(report, NotebookRuleId.SAFETY_POLICY, "cells[0].source")
    serialized = report.to_dict(repository_root=root)["violations"]
    matching = next(item for item in serialized if item["rule_id"] == violation.rule_id.value)
    assert matching["path"] == "notebooks/00-template.ipynb"
    assert matching["location"] == "cells[0].source"
    assert token not in violation.message
    assert token not in report.to_json(repository_root=root)


def test_static_validation_rejects_subprocess_without_teardown(tmp_path: Path) -> None:
    source = """import subprocess
import tempfile
from secureprotocol import OperationRequest
with tempfile.TemporaryDirectory() as working_directory:
    fixture_path = \"notebooks/fixtures/fixture.py\"
    process = subprocess.Popen([\"python\", fixture_path], cwd=working_directory, timeout=3)
OperationRequest
"""
    runnable = _runnable_document(uses_subprocess=True, source=source)
    root = _write_collection(
        tmp_path,
        {"00-template.ipynb": _template_document(), "01-local-fixture.ipynb": runnable},
        catalog_rows=[_catalog_row(runnable, "01-local-fixture.ipynb")],
    )
    fixture = root / "notebooks" / "fixtures" / "fixture.py"
    fixture.parent.mkdir()
    fixture.write_text("print('fixture')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "notebooks/fixtures/fixture.py"], check=True)

    report = validate_static(root)

    violation = _violation(report, NotebookRuleId.SAFETY_POLICY, "cells[1].source")
    assert "try/finally cleanup" in violation.message
    assert violation.path.name == "01-local-fixture.ipynb"


def test_static_validation_reports_catalog_mismatch(tmp_path: Path) -> None:
    runnable = _runnable_document()
    root = _write_collection(
        tmp_path,
        {"00-template.ipynb": _template_document(), "01-catalog-demo.ipynb": runnable},
        catalog_rows=[
            "| 01-catalog-demo.ipynb | Wrong title | Wrong purpose | "
            "`secureprotocol.OperationRequest` | 5 seconds | no |"
        ],
    )

    report = validate_static(root)

    violation = _violation(report, NotebookRuleId.CATALOG_INCONSISTENCY, "Catalog")
    assert violation.path == root / "notebooks" / "README.md"
    assert "must match its metadata" in violation.message


def test_invalid_notebook_json_is_reported_and_normalizer_preserves_source(tmp_path: Path) -> None:
    root = _write_collection(tmp_path, {"00-template.ipynb": "{not valid json"})
    notebook_path = root / "notebooks" / "00-template.ipynb"
    original = notebook_path.read_bytes()

    report = validate_static(root)

    violation = next(
        violation
        for violation in report.violations
        if violation.rule_id is NotebookRuleId.INVALID_DOCUMENT
        and violation.path == notebook_path
    )
    assert violation.location is None
    with pytest.raises(NotebookNormalizationError, match="valid nbformat 4 JSON"):
        normalize_notebook(notebook_path)
    assert notebook_path.read_bytes() == original


def test_normalizer_clears_execution_state_and_preserves_authored_content(tmp_path: Path) -> None:
    notebook_path = tmp_path / "stateful.ipynb"
    document = _template_document()
    document["metadata"]["widget_state"] = {"state": {"retained": True}}
    document["cells"][0]["attachments"] = {"image/png": {"image": "YWJj"}}
    document["cells"][0]["metadata"] = {"widget": {"state": "retained"}}
    document["cells"][4]["execution_count"] = 3
    document["cells"][4]["outputs"] = [
        nbformat.v4.new_output("stream", name="stdout", text="saved output")
    ]
    authored_cells = [
        (cell["cell_type"], cell["source"])
        for cell in document["cells"]
    ]
    required_metadata = dict(document["metadata"]["secureprotocol_demo"])
    notebook_path.write_text(nbformat.writes(document, version=4), encoding="utf-8")

    normalize_notebook(notebook_path)

    normalized = nbformat.read(notebook_path, as_version=4)
    assert [(cell["cell_type"], cell["source"]) for cell in normalized["cells"]] == authored_cells
    assert dict(normalized["metadata"]["secureprotocol_demo"]) == required_metadata
    assert "widget_state" not in normalized["metadata"]
    assert "attachments" not in normalized["cells"][0]
    assert "widget" not in normalized["cells"][0]["metadata"]
    assert normalized["cells"][4]["execution_count"] is None
    assert normalized["cells"][4]["outputs"] == []


def test_static_validation_never_creates_kernel_or_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _write_collection(tmp_path, {"00-template.ipynb": _template_document()})
    calls: list[str] = []

    def forbidden(name: str):
        def call(*args: object, **kwargs: object) -> None:
            calls.append(name)
            raise AssertionError(f"static validation attempted {name}")

        return call

    monkeypatch.setattr(subprocess, "Popen", forbidden("subprocess.Popen"))
    monkeypatch.setattr(subprocess, "run", forbidden("subprocess.run"))
    monkeypatch.setattr(KernelManager, "start_kernel", forbidden("KernelManager.start_kernel"))

    report = validate_static(root)

    assert report.is_valid
    assert calls == []


def test_repository_snapshot_detects_content_and_tree_changes(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    tracked = repository / "tracked.txt"
    tracked.write_text("before", encoding="utf-8")

    before = notebook_validation._repository_tree_snapshot(repository)
    tracked.write_text("after", encoding="utf-8")
    (repository / "generated.txt").write_text("artifact", encoding="utf-8")
    after = notebook_validation._repository_tree_snapshot(repository)

    assert before != after


def test_lifecycle_verifiers_report_leaked_fixture_and_temporary_artifact(
    tmp_path: Path,
) -> None:
    lifecycle_record = tmp_path / ".fixture-lifecycle.json"
    lifecycle_record.write_text(
        '{"leaked_fixture_count": 1, "unresolved_fixture_count": 0}',
        encoding="utf-8",
    )
    temporary_artifacts = tmp_path / ".temporary"
    temporary_artifacts.mkdir()
    (temporary_artifacts / "retained.txt").write_text("retained", encoding="utf-8")

    fixture_problems = notebook_validation._fixture_lifecycle_problems(lifecycle_record)
    artifact_problems = notebook_validation._temporary_artifact_problems(
        temporary_artifacts
    )

    assert fixture_problems == ["notebook left a local fixture running during cleanup"]
    assert artifact_problems == ["notebook retained a temporary artifact after cleanup"]


def test_execution_fixture_copy_requires_tracked_bounded_files(tmp_path: Path) -> None:
    root = _write_collection(tmp_path, {"00-template.ipynb": _template_document()})
    fixture = root / "notebooks" / "fixtures" / "server.py"
    fixture.parent.mkdir()
    fixture.write_text("print('fixture')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", str(fixture.relative_to(root))], check=True)
    destination = tmp_path / "isolated-fixtures"

    notebook_validation._copy_repository_fixtures(root, destination)

    assert (destination / "server.py").read_text(encoding="utf-8") == "print('fixture')\n"
    (fixture.parent / "untracked.py").write_text("print('untracked')\n", encoding="utf-8")
    with pytest.raises(OSError, match="must be tracked"):
        notebook_validation._copy_repository_fixtures(root, tmp_path / "rejected-fixtures")


def test_execution_supporting_service_copy_requires_tracked_bounded_files(tmp_path: Path) -> None:
    root = _write_collection(tmp_path, {"00-template.ipynb": _template_document()})
    service = root / "notebooks" / "supporting_services" / "server.py"
    service.parent.mkdir()
    service.write_text("server = object()\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", str(service.relative_to(root))], check=True)
    destination = tmp_path / "isolated-services"

    notebook_validation._copy_repository_supporting_services(root, destination)

    assert (destination / "server.py").read_text(encoding="utf-8") == "server = object()\n"
    (service.parent / "untracked.py").write_text("server = object()\n", encoding="utf-8")
    with pytest.raises(OSError, match="must be tracked"):
        notebook_validation._copy_repository_supporting_services(root, tmp_path / "rejected-services")
