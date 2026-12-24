"""Property coverage for notebook normalization."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import nbformat
from hypothesis import given, settings, strategies as st

from secureprotocol.notebook_validation import normalize_notebook


_AUTHORED_TEXT = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-.,()[]{}\\n",
    max_size=120,
)


@st.composite
def _valid_notebook_documents(draw: st.DrawFn) -> dict[str, Any]:
    """Build valid metadata-contract notebooks with persisted runtime state."""

    status = draw(st.sampled_from(("template", "runnable")))
    cells: list[Any] = []
    for cell_type in draw(st.lists(st.sampled_from(("code", "markdown")), min_size=1, max_size=8)):
        source = draw(_AUTHORED_TEXT)
        if cell_type == "code":
            cell = nbformat.v4.new_code_cell(
                source=source,
                execution_count=draw(st.integers(min_value=1, max_value=1000)),
                outputs=[nbformat.v4.new_output("stream", name="stdout", text="saved output")],
            )
        else:
            cell = nbformat.v4.new_markdown_cell(source=source)
            cell["attachments"] = {"sample.png": {"image/png": "YWJj"}}
        cell["metadata"] = {"transient_widget_state": {"retained": True}}
        cells.append(cell)

    demo_metadata = {
        "schema_version": 1,
        "title": draw(st.text(min_size=1, max_size=60)),
        "summary": draw(st.text(min_size=1, max_size=120)),
        "status": status,
        "requires_network": False,
        "uses_subprocess": False,
        "expected_runtime_seconds": 0 if status == "template" else draw(st.integers(1, 120)),
        "public_api": [] if status == "template" else ["secureprotocol.OperationRequest"],
    }
    return nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "secureprotocol_demo": demo_metadata,
            "widget_state": {"state": {"retained": True}},
        },
    )


def _contains_widget_state(value: Any) -> bool:
    """Return whether a mapping contains a transient widget-state field."""

    if isinstance(value, dict):
        return any(
            "widget" in str(key).casefold() or _contains_widget_state(nested)
            for key, nested in value.items()
        )
    if isinstance(value, list):
        return any(_contains_widget_state(item) for item in value)
    return False


@given(document=_valid_notebook_documents())
@settings(max_examples=100, deadline=None)
def test_property_1_normalization_preserves_authored_content_and_clears_runtime_state(
    document: dict[str, Any],
) -> None:
    """Normalize valid notebooks without retaining persisted execution state.

    **Validates: Requirements 7.5, 7.6, 10.3, 10.4**
    """

    nbformat.validate(document, version=4)
    authored_cells = [(cell["cell_type"], cell["source"]) for cell in document["cells"]]
    required_metadata = {
        key: dict(document["metadata"][key])
        for key in ("kernelspec", "language_info", "secureprotocol_demo")
    }

    with TemporaryDirectory() as directory:
        notebook_path = Path(directory) / "stateful.ipynb"
        notebook_path.write_text(nbformat.writes(document, version=4), encoding="utf-8")

        normalize_notebook(notebook_path)

        normalized = nbformat.read(notebook_path, as_version=4)

    assert [(cell["cell_type"], cell["source"]) for cell in normalized["cells"]] == authored_cells
    assert {
        key: dict(normalized["metadata"][key])
        for key in required_metadata
    } == required_metadata
    assert not _contains_widget_state(normalized["metadata"])
    for cell in normalized["cells"]:
        assert "attachments" not in cell
        assert not _contains_widget_state(cell["metadata"])
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None
            assert cell["outputs"] == []
