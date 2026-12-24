"""Property coverage for notebook collection filename validation."""

from __future__ import annotations

import re
from pathlib import Path

from hypothesis import given, settings, strategies as st

from secureprotocol.notebook_validation import (
    NotebookRuleId,
    _validate_notebook_filename,
)


_TEMPLATE_FILENAME = "00-template.ipynb"
_NUMBERED_FILENAME = re.compile(
    r"^(?P<sequence>[0-9]{2})-(?P<topic>[a-z0-9]+(?:-[a-z0-9]+)*)\.ipynb$"
)
_TOPIC_SEGMENT = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz0123456789",
    min_size=1,
    max_size=12,
)
_TOPIC = st.lists(_TOPIC_SEGMENT, min_size=1, max_size=4).map("-".join)


@st.composite
def _candidate_filenames(draw: st.DrawFn) -> str:
    """Generate valid names alongside focused violations of collection grammar."""

    topic = draw(_TOPIC)
    sequence = draw(st.integers(min_value=1, max_value=99))
    malformed_kind = draw(st.integers(min_value=0, max_value=6))

    if malformed_kind == 0:
        return _TEMPLATE_FILENAME
    if malformed_kind == 1:
        return f"{sequence:02d}-{topic}.ipynb"
    if malformed_kind == 2:
        return f"{sequence:02d}-{topic}.ipynb.bak"
    if malformed_kind == 3:
        return f"00-{topic}.ipynb"
    if malformed_kind == 4:
        return f"{sequence:02d}-{topic}_topic.ipynb"
    if malformed_kind == 5:
        return f"{sequence:02d}-{topic}X.ipynb"
    return f"{sequence:02d}-.ipynb"


def _is_expected_to_be_accepted(filename: str, sequences: set[int]) -> bool:
    """Apply the collection grammar independently from the implementation."""

    if filename == _TEMPLATE_FILENAME:
        return True
    match = _NUMBERED_FILENAME.fullmatch(filename)
    return (
        match is not None
        and match.group("sequence") != "00"
        and int(match.group("sequence")) not in sequences
    )


@given(
    filename=_candidate_filenames(),
    existing_sequences=st.sets(st.integers(min_value=1, max_value=99), max_size=20),
)
@settings(max_examples=100, deadline=None)
def test_property_2_filename_validation_matches_collection_grammar(
    filename: str,
    existing_sequences: set[int],
) -> None:
    """Accept exactly the reserved template or an unreserved numbered topic.

    **Validates: Requirements 1.2, 1.3, 1.4, 10.3, 10.5**
    """

    collection_root = Path("repository") / "notebooks"
    sequences = {
        f"{sequence:02d}": collection_root / f"{sequence:02d}-existing-demo.ipynb"
        for sequence in existing_sequences
    }
    violations = []

    _validate_notebook_filename(
        collection_root / filename,
        collection_root.parent,
        sequences,
        violations,
    )

    filename_violations = [
        violation
        for violation in violations
        if violation.rule_id
        in {NotebookRuleId.INVALID_FILENAME, NotebookRuleId.DUPLICATE_SEQUENCE}
    ]
    assert (not filename_violations) is _is_expected_to_be_accepted(
        filename,
        existing_sequences,
    )
