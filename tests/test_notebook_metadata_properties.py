"""Property coverage for status-dependent notebook metadata validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hypothesis import given, settings, strategies as st

from secureprotocol.notebook_validation import (
    NotebookMetadata,
    NotebookStatus,
    _validate_notebook_metadata,
    _validate_runnable_public_api,
    _validate_status_for_path,
)


_IMPORTABLE_PUBLIC_API = "secureprotocol.OperationRequest"
_NON_IMPORTABLE_PUBLIC_API = "secureprotocol.NotAnExport"


@st.composite
def _metadata_objects(draw: st.DrawFn) -> dict[str, Any]:
    """Generate complete metadata with boundary and invalid API values."""

    status = draw(st.sampled_from(("template", "runnable")))
    public_api = draw(
        st.lists(
            st.sampled_from((_IMPORTABLE_PUBLIC_API, _NON_IMPORTABLE_PUBLIC_API)),
            max_size=3,
        )
    )
    return {
        "schema_version": 1,
        "title": "Metadata property test",
        "summary": "Exercises the status-dependent metadata contract.",
        "status": status,
        "requires_network": False,
        "uses_subprocess": False,
        "expected_runtime_seconds": draw(st.integers(min_value=-1, max_value=121)),
        "public_api": public_api,
    }


def _document(metadata: dict[str, Any]) -> dict[str, Any]:
    """Build a minimal notebook document whose code references the valid API."""

    return {
        "cells": [
            {
                "cell_type": "code",
                "metadata": {},
                "source": "from secureprotocol import OperationRequest\nOperationRequest",
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "secureprotocol_demo": metadata,
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _expected_acceptance(metadata: dict[str, Any]) -> bool:
    """Apply Property 3 independently from the validator implementation."""

    runtime = metadata["expected_runtime_seconds"]
    public_api = metadata["public_api"]
    if metadata["status"] == "template":
        return runtime == 0 and public_api == []
    return (
        1 <= runtime <= 120
        and bool(public_api)
        and all(value == _IMPORTABLE_PUBLIC_API for value in public_api)
    )


@given(metadata=_metadata_objects())
@settings(max_examples=100, deadline=None)
def test_property_3_metadata_state_determines_valid_fields(metadata: dict[str, Any]) -> None:
    """Accept exactly the status-dependent runtime and public API combinations.

    **Validates: Requirements 4.3, 4.4, 4.5, 4.6, 4.7, 10.3, 10.6**
    """

    document = _document(metadata)
    path = Path(
        "notebooks/00-template.ipynb"
        if metadata["status"] == "template"
        else "notebooks/01-metadata-demo.ipynb"
    )
    violations = []

    parsed_metadata = _validate_notebook_metadata(path, document, violations)

    assert isinstance(parsed_metadata, NotebookMetadata)
    _validate_status_for_path(path, parsed_metadata, violations)
    if parsed_metadata.status is NotebookStatus.RUNNABLE:
        _validate_runnable_public_api(path, document, parsed_metadata, violations)

    assert (not violations) is _expected_acceptance(metadata)
