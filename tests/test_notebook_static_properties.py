"""Property coverage for static notebook validation side effects."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import Any, Callable

import nbformat
import pytest
from hypothesis import given, settings, strategies as st
from jupyter_client import KernelManager
from nbclient import NotebookClient

from secureprotocol.notebook_validation import validate_static


_CATALOG_HEADER = "| Filename | Title | Purpose | Public API | Expected runtime | Local subprocess |"
_CATALOG_DIVIDER = "| --- | --- | --- | --- | --- | --- |"
_NEVER_RUN_SOURCES = (
    "from secureprotocol import OperationRequest\nOperationRequest",
    "raise AssertionError('static validation must not execute this cell')",
    "import subprocess\nsubprocess.Popen(['this-command-must-not-run'])",
)


@st.composite
def _notebook_collections(draw: st.DrawFn) -> list[tuple[int, str]]:
    """Build collections with varied tracked runnable notebooks and cell sources."""

    sequences = draw(
        st.lists(
            st.integers(min_value=1, max_value=99),
            min_size=0,
            max_size=5,
            unique=True,
        )
    )
    sources = draw(
        st.lists(
            st.sampled_from(_NEVER_RUN_SOURCES),
            min_size=len(sequences),
            max_size=len(sequences),
        )
    )
    return list(zip(sequences, sources, strict=True))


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


def _runnable_document(source: str) -> dict[str, Any]:
    """Return a runnable notebook that must only ever be parsed statically."""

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
                "summary": "Demonstrates a public SecureProtocol API.",
                "status": "runnable",
                "requires_network": False,
                "uses_subprocess": False,
                "expected_runtime_seconds": 5,
                "public_api": ["secureprotocol.OperationRequest"],
            },
        },
    )


def _catalog_row(filename: str) -> str:
    """Render a Catalog entry matching the generated runnable metadata."""

    return (
        f"| {filename} | Runnable demo | Demonstrates a public SecureProtocol API. | "
        "`secureprotocol.OperationRequest` | 5 seconds | no |"
    )


def _write_collection(directory: Path, notebooks: list[tuple[int, str]]) -> Path:
    """Create and index a generated notebook collection before instrumentation."""

    root = directory / "repository"
    notebook_root = root / "notebooks"
    notebook_root.mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        """[tool.hatch.build.targets.wheel]
exclude = [\"/notebooks/**\", \"**/.ipynb_checkpoints/**\"]

[tool.hatch.build.targets.sdist]
exclude = [\"/notebooks/**\", \"**/.ipynb_checkpoints/**\"]
""",
        encoding="utf-8",
    )

    filenames = [f"{sequence:02d}-generated-demo.ipynb" for sequence, _ in notebooks]
    (notebook_root / "README.md").write_text(
        "\n".join(
            ("# Notebook guide", "", _CATALOG_HEADER, _CATALOG_DIVIDER)
            + tuple(_catalog_row(filename) for filename in filenames)
        )
        + "\n",
        encoding="utf-8",
    )
    (notebook_root / "00-template.ipynb").write_text(
        json.dumps(_template_document()), encoding="utf-8"
    )
    for filename, (_, source) in zip(filenames, notebooks, strict=True):
        (notebook_root / filename).write_text(
            json.dumps(_runnable_document(source)), encoding="utf-8"
        )

    subprocess.run(["git", "init", "--quiet", str(root)], check=True)
    subprocess.run(
        ["git", "-C", str(root), "-c", "index.version=2", "add", "."], check=True
    )
    return root


def _forbidden_operation(name: str, calls: list[str]) -> Callable[..., None]:
    """Return a boundary guard that records and rejects side effects."""

    def forbidden(*args: object, **kwargs: object) -> None:
        calls.append(name)
        raise AssertionError(f"static validation attempted {name}")

    return forbidden


def _instrument_notebook_writes(
    monkeypatch: pytest.MonkeyPatch,
    notebook_paths: set[Path],
    calls: list[str],
) -> None:
    """Reject writes, deletes, moves, and replacements of tracked notebooks."""

    def is_tracked(path: Path | str) -> bool:
        return Path(path).resolve() in notebook_paths

    def guard_single_path(name: str, original: Callable[..., Any]) -> Callable[..., Any]:
        def guarded(path: Path, *args: object, **kwargs: object) -> Any:
            if is_tracked(path):
                calls.append(name)
                raise AssertionError(f"static validation attempted {name} on {path}")
            return original(path, *args, **kwargs)

        return guarded

    def guard_move(name: str, original: Callable[..., Any]) -> Callable[..., Any]:
        def guarded(path: Path, target: Path | str, *args: object, **kwargs: object) -> Any:
            if is_tracked(path) or is_tracked(target):
                calls.append(name)
                raise AssertionError(f"static validation attempted {name} on a tracked notebook")
            return original(path, target, *args, **kwargs)

        return guarded

    for name in ("write_bytes", "write_text", "touch", "unlink"):
        original = getattr(Path, name)
        monkeypatch.setattr(Path, name, guard_single_path(name, original))
    for name in ("rename", "replace"):
        original = getattr(Path, name)
        monkeypatch.setattr(Path, name, guard_move(name, original))


@given(collection=_notebook_collections())
@settings(max_examples=100, deadline=None, database=None)
def test_property_4_static_validation_has_no_execution_or_source_side_effects(
    collection: list[tuple[int, str]],
) -> None:
    """Statically validate every generated collection without external effects.

    **Validates: Requirements 7.2, 10.3, 10.7**
    """

    with TemporaryDirectory() as directory:
        root = _write_collection(Path(directory), collection)
        notebook_paths = set((root / "notebooks").glob("*.ipynb"))
        before = {path: path.read_bytes() for path in notebook_paths}
        calls: list[str] = []

        with pytest.MonkeyPatch.context() as monkeypatch:
            _instrument_notebook_writes(monkeypatch, notebook_paths, calls)
            for name in ("Popen", "run", "call", "check_call", "check_output"):
                monkeypatch.setattr(subprocess, name, _forbidden_operation(f"subprocess.{name}", calls))
            monkeypatch.setattr(
                KernelManager,
                "start_kernel",
                _forbidden_operation("KernelManager.start_kernel", calls),
            )
            monkeypatch.setattr(
                NotebookClient,
                "execute",
                _forbidden_operation("NotebookClient.execute", calls),
            )
            monkeypatch.setattr(
                NotebookClient,
                "execute_cell",
                _forbidden_operation("NotebookClient.execute_cell", calls),
            )

            report = validate_static(root)

        assert report.notebooks_checked == len(notebook_paths)
        assert calls == []
        assert {path: path.read_bytes() for path in notebook_paths} == before
