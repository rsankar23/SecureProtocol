"""Final release-candidate artifact and coverage checks.

Validates: Requirements 14.1, 14.2, 14.3, 14.4, 14.5, 14.6, 14.7, 14.8, 14.9, 14.10
"""

from __future__ import annotations

from email.parser import BytesParser
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT = PROJECT_ROOT / "release" / "requirements-to-test-report.md"


def test_release_candidate_report_maps_every_distribution_requirement() -> None:
    """The release record names passing coverage for every Requirement 14 criterion."""
    report = REPORT.read_text(encoding="utf-8")

    for criterion in range(1, 11):
        assert f"14.{criterion} " in report
    assert "Optional-task status" in report
    assert "contains no tasks marked optional" in report
    assert "Final checkpoint smoke coverage" in report


def test_release_candidate_wheel_contains_only_runtime_files_and_expected_metadata(
    tmp_path: Path,
) -> None:
    """A gated wheel excludes local artifacts and declares runtime and optional dependencies."""
    wheel_dir = tmp_path / "wheelhouse"
    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(wheel_dir)],
        cwd=PROJECT_ROOT,
        check=True,
    )
    wheels = tuple(wheel_dir.glob("secureprotocol-*.whl"))
    assert len(wheels) == 1

    with ZipFile(wheels[0]) as archive:
        names = archive.namelist()
        normalized_names = tuple(name.lower() for name in names)
        assert "secureprotocol/__init__.py" in names
        assert all("/tests/" not in name and "/fixtures/" not in name for name in normalized_names)
        assert all(
            not name.endswith((".sqlite", ".sqlite3", ".db", ".pem", ".key"))
            for name in normalized_names
        )
        assert not any(
            marker in name
            for name in normalized_names
            for marker in ("hypothesis", "pytest_cache", "private_key", "secret")
        )
        assert not any(
            b"-----BEGIN " in archive.read(name)
            for name in names
            if not name.endswith("/")
        )

        metadata_name = next(name for name in names if name.endswith(".dist-info/METADATA"))
        metadata = BytesParser().parsebytes(archive.read(metadata_name))

    assert metadata["Name"] == "secureprotocol"
    assert metadata["Version"] == "0.1.0"
    assert metadata["Requires-Python"] == ">=3.11"
    requirements = metadata.get_all("Requires-Dist")
    assert "mcp==1.27.0" in requirements
    assert set(metadata.get_all("Provides-Extra")) == {"notebook", "test"}
    assert {
        "ipykernel==6.29.5; extra == 'notebook'",
        "nbclient==0.10.0; extra == 'notebook'",
        "nbformat==5.10.4; extra == 'notebook'",
    } <= set(requirements)
