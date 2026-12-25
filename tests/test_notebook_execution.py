"""Integration coverage for isolated runnable notebook execution."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import nbformat
import pytest

import secureprotocol.notebook_validation as notebook_validation
from secureprotocol.notebook_validation import ExecutionStatus, execute_runnable_notebooks


pytestmark = pytest.mark.notebook_demo


_CATALOG_HEADER = "| Filename | Title | Purpose | Public API | Expected runtime | Local subprocess |"
_CATALOG_DIVIDER = "| --- | --- | --- | --- | --- | --- |"


def _template_document() -> dict[str, Any]:
    """Return the structurally valid template that execution must skip."""

    return nbformat.v4.new_notebook(
        cells=[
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
        ],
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


def _runnable_document(source: str, *, expected_runtime_seconds: int = 5) -> dict[str, Any]:
    """Return one output-free runnable notebook fixture."""

    return nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell("# Runnable demo"),
            nbformat.v4.new_code_cell(source),
        ],
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "secureprotocol_demo": {
                "schema_version": 1,
                "title": "Runnable demo",
                "summary": "Exercises isolated notebook execution.",
                "status": "runnable",
                "requires_network": False,
                "uses_subprocess": False,
                "expected_runtime_seconds": expected_runtime_seconds,
                "public_api": ["secureprotocol.OperationRequest"],
            },
        },
    )


def _catalog_row(filename: str, *, expected_runtime_seconds: int) -> str:
    """Return the exact Catalog entry for a generated runnable fixture."""

    return (
        f"| {filename} | Runnable demo | Exercises isolated notebook execution. | "
        f"`secureprotocol.OperationRequest` | {expected_runtime_seconds} seconds | no |"
    )


def _write_execution_collection(
    tmp_path: Path,
    source: str,
    *,
    expected_runtime_seconds: int = 5,
) -> tuple[Path, Path]:
    """Create an indexed repository that satisfies execution prerequisites."""

    root = tmp_path / "repository"
    notebook_root = root / "notebooks"
    package_root = root / "src" / "secureprotocol"
    lock_root = root / "requirements" / "notebook"
    notebook_root.mkdir(parents=True)
    package_root.mkdir(parents=True)
    lock_root.mkdir(parents=True)
    filename = "01-isolated-demo.ipynb"

    (root / "pyproject.toml").write_text(
        """[tool.hatch.build.targets.wheel]\nexclude = [\"/notebooks/**\", \"**/.ipynb_checkpoints/**\"]\n\n[tool.hatch.build.targets.sdist]\nexclude = [\"/notebooks/**\", \"**/.ipynb_checkpoints/**\"]\n""",
        encoding="utf-8",
    )
    (package_root / "__init__.py").write_text(
        """class OperationRequest:\n    pass\n\n__all__ = [\"OperationRequest\"]\n""",
        encoding="utf-8",
    )
    locked_packages = notebook_validation._LOCKED_NOTEBOOK_PACKAGES
    (lock_root / f"py{sys.version_info.major}{sys.version_info.minor}.txt").write_text(
        "\n".join(
            f"{package}=={importlib.metadata.version(package)}"
            for package in locked_packages
        )
        + "\n",
        encoding="utf-8",
    )
    (notebook_root / "README.md").write_text(
        "\n".join(
            (
                "# Notebook guide",
                "",
                _CATALOG_HEADER,
                _CATALOG_DIVIDER,
                _catalog_row(filename, expected_runtime_seconds=expected_runtime_seconds),
                "",
            )
        ),
        encoding="utf-8",
    )
    template_path = notebook_root / "00-template.ipynb"
    template_path.write_text(json.dumps(_template_document()), encoding="utf-8")
    notebook_path = notebook_root / filename
    notebook_path.write_text(
        json.dumps(_runnable_document(source, expected_runtime_seconds=expected_runtime_seconds)),
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "--quiet", str(root)], check=True)
    subprocess.run(
        ["git", "-C", str(root), "-c", "index.version=2", "add", "."],
        check=True,
    )
    return root, notebook_path


def test_execution_runs_only_a_copied_runnable_notebook_in_an_isolated_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run a real kernel while verifying copy, isolation, and secret boundaries.

    **Validates: Requirements 5.1, 5.2, 5.3, 8.1, 8.2, 8.3, 10.8**
    """

    source = """from secureprotocol import OperationRequest
OperationRequest
"""
    root, notebook_path = _write_execution_collection(tmp_path, source)
    source_before = notebook_path.read_bytes()
    monkeypatch.setenv("USER_NOTEBOOK_SECRET", "must-not-reach-the-kernel")
    original_execute = notebook_validation._execute_runnable_notebook_copy
    original_run = notebook_validation._run_notebook_client_with_deadline
    selected_paths: list[Path] = []
    observed_runs: list[tuple[Path, dict[str, str], str]] = []

    def record_selected(repository_root: Path, path: Path, runtime_limit: float) -> Any:
        selected_paths.append(path)
        return original_execute(repository_root, path, runtime_limit)

    def record_run(
        client: Any,
        runtime_limit: float,
        working_directory: Path,
        environment: dict[str, str],
    ) -> None:
        copied_notebook = working_directory / notebook_path.name
        assert copied_notebook.is_file()
        assert working_directory != root
        assert client.nb.cells[0]["source"].startswith("# Installed only in the isolated")
        observed_runs.append((working_directory, dict(environment), copied_notebook.name))
        original_run(client, runtime_limit, working_directory, environment)

    monkeypatch.setattr(notebook_validation, "_execute_runnable_notebook_copy", record_selected)
    monkeypatch.setattr(notebook_validation, "_run_notebook_client_with_deadline", record_run)

    report = execute_runnable_notebooks(root)

    assert report.is_valid
    assert [result.status for result in report.execution_results] == [ExecutionStatus.PASSED]
    assert selected_paths == [notebook_path]
    assert observed_runs[0][0].exists() is False
    assert observed_runs[0][1].get("USER_NOTEBOOK_SECRET") is None
    assert observed_runs[0][1]["PYTHONPATH"] == str(root / "src")
    assert observed_runs[0][2] == notebook_path.name
    assert notebook_path.read_bytes() == source_before


@pytest.mark.parametrize(
    ("source", "expected_diagnostic"),
    [
        (
            """from secureprotocol import OperationRequest
raise RuntimeError("execution-details-must-not-escape")
OperationRequest
""",
            "notebook execution raised an exception",
        ),
        (
            """from secureprotocol import OperationRequest
network = __import__("so" + "cket")
network.create_connection(("127.0.0.1", 9))
OperationRequest
""",
            "execution attempted outbound network access",
        ),
    ],
    ids=("exception", "outbound-network"),
)
def test_execution_returns_redacted_diagnostics_for_exception_and_network_attempts(
    tmp_path: Path, source: str, expected_diagnostic: str
) -> None:
    """Classify execution failures without exposing notebook exception details.

    **Validates: Requirements 5.3, 8.3, 8.5, 10.8**
    """

    root, _ = _write_execution_collection(tmp_path, source)

    report = execute_runnable_notebooks(root)

    assert not report.is_valid
    result = report.execution_results[0]
    assert result.status is ExecutionStatus.FAILED
    assert result.diagnostic is not None
    assert expected_diagnostic in result.diagnostic
    assert "execution-details-must-not-escape" not in result.diagnostic
    assert "127.0.0.1" not in result.diagnostic


def test_execution_stops_notebook_at_its_declared_runtime_bound(tmp_path: Path) -> None:
    """Interrupt a copied notebook that runs beyond its metadata limit.

    **Validates: Requirements 8.4, 10.8**
    """

    source = """import time
from secureprotocol import OperationRequest
time.sleep(10)
OperationRequest
"""
    root, _ = _write_execution_collection(tmp_path, source, expected_runtime_seconds=1)
    started = time.monotonic()

    report = execute_runnable_notebooks(root)

    elapsed = time.monotonic() - started
    result = report.execution_results[0]
    assert not report.is_valid
    assert result.status is ExecutionStatus.TIMED_OUT
    assert "execution exceeded its 1-second runtime limit" in (result.diagnostic or "")
    assert result.duration_seconds is not None and result.duration_seconds < 4
    assert elapsed < 4


def test_execution_reports_fixture_cleanup_failure_after_kernel_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record a fixture lifecycle leak through the injected cleanup channel.

    **Validates: Requirements 5.3, 5.7, 8.5, 10.8**
    """

    source = """from secureprotocol import OperationRequest
OperationRequest
"""
    root, _ = _write_execution_collection(tmp_path, source)

    def leaked_fixture_guard(lifecycle_record: Path, fixture_root: Path) -> str:
        return f'''import atexit as _atexit
from pathlib import Path as _Path

@_atexit.register
def _record_fixture_leak():
    _Path({str(lifecycle_record)!r}).write_text(
        '{{"leaked_fixture_count": 1, "unresolved_fixture_count": 0}}', encoding="utf-8"
    )
'''

    monkeypatch.setattr(notebook_validation, "_execution_guard_source", leaked_fixture_guard)

    report = execute_runnable_notebooks(root)

    result = report.execution_results[0]
    assert not report.is_valid
    assert result.status is ExecutionStatus.FAILED
    assert result.diagnostic == "notebook left a local fixture running during cleanup"


def test_execution_detects_a_temporary_artifact_left_by_notebook_code(tmp_path: Path) -> None:
    """Fail execution when the copied kernel leaves its temporary artifact directory dirty.

    **Validates: Requirements 5.2, 5.3, 8.5, 10.8**
    """

    source = """import os
from pathlib import Path
from secureprotocol import OperationRequest
Path(os.environ["TMPDIR"]).joinpath("retained.txt").write_text("generated", encoding="utf-8")
OperationRequest
"""
    root, _ = _write_execution_collection(tmp_path, source)

    report = execute_runnable_notebooks(root)

    result = report.execution_results[0]
    assert not report.is_valid
    assert result.status is ExecutionStatus.FAILED
    assert result.diagnostic == "notebook retained a temporary artifact after cleanup"


def test_execution_detects_source_tree_mutation(tmp_path: Path) -> None:
    """Fail execution when a notebook changes the repository instead of its copy.

    **Validates: Requirements 5.2, 8.6, 10.8**
    """

    source = """from pathlib import Path
import secureprotocol
from secureprotocol import OperationRequest
repository_root = Path(secureprotocol.__file__).parents[2]
(repository_root / "source-tree-marker.txt").write_text("changed", encoding="utf-8")
OperationRequest
"""
    root, _ = _write_execution_collection(tmp_path, source)

    report = execute_runnable_notebooks(root)

    result = report.execution_results[0]
    assert not report.is_valid
    assert result.status is ExecutionStatus.FAILED
    assert result.diagnostic == "execution changed the repository tree"
    assert (root / "source-tree-marker.txt").read_text(encoding="utf-8") == "changed"
