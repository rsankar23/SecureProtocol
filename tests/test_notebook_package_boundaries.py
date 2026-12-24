"""Package-artifact and locked-notebook-environment boundary coverage."""

from __future__ import annotations

from email.parser import BytesParser
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tomllib
from types import SimpleNamespace
import zipfile

import pytest

import secureprotocol.notebook_validation as notebook_validation
from secureprotocol.notebook_validation import (
    NotebookRuleId,
    ValidationReport,
    execute_runnable_notebooks,
)


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SUPPORTED_NOTEBOOK_MINORS = (11, 12, 13)
_NOTEBOOK_PACKAGES = frozenset(
    {"fastmcp", "ipykernel", "langchain", "langgraph", "mcp", "nbclient", "nbformat", "numpy"}
)
_WHEEL_NOTEBOOK_PACKAGES = frozenset({"ipykernel", "nbclient", "nbformat"})
_LOCK_ENTRY = re.compile(r"^(?P<name>[a-z0-9][a-z0-9_.-]*)==(?P<version>[^\\\s]+)", re.MULTILINE)
_LOCK_HASH = re.compile(r"^\s*--hash=sha256:[0-9a-f]{64}\s*\\?$", re.MULTILINE)


def _lock_path(minor: int) -> Path:
    """Return the committed notebook lock for one documented Python minor."""

    return _PROJECT_ROOT / "requirements" / "notebook" / f"py3{minor}.txt"


def _lock_versions(lock_path: Path) -> dict[str, str]:
    """Read exact package pins from a pip hash-checking requirements file."""

    return {
        match.group("name"): match.group("version")
        for match in _LOCK_ENTRY.finditer(lock_path.read_text(encoding="utf-8"))
    }


def _wheel_metadata(wheel_path: Path) -> object:
    """Load the distribution metadata stored in a built wheel."""

    with zipfile.ZipFile(wheel_path) as archive:
        metadata_paths = [path for path in archive.namelist() if path.endswith(".dist-info/METADATA")]
        assert len(metadata_paths) == 1
        return BytesParser().parsebytes(archive.read(metadata_paths[0]))


def test_built_wheel_and_sdist_exclude_notebooks_and_checkpoints(tmp_path: Path) -> None:
    """Build both package artifacts and keep notebook assets outside them.

    **Validates: Requirements 9.8, 10.1**
    """

    artifact_directory = tmp_path / "artifacts"
    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--sdist", "--outdir", str(artifact_directory)],
        cwd=_PROJECT_ROOT,
        check=True,
    )

    wheel_paths = list(artifact_directory.glob("secureprotocol-*.whl"))
    source_paths = list(artifact_directory.glob("secureprotocol-*.tar.gz"))
    assert len(wheel_paths) == 1
    assert len(source_paths) == 1

    with zipfile.ZipFile(wheel_paths[0]) as wheel:
        wheel_members = wheel.namelist()
    with tarfile.open(source_paths[0], mode="r:gz") as source_distribution:
        source_members = source_distribution.getnames()

    for members in (wheel_members, source_members):
        assert not any(".ipynb_checkpoints/" in member for member in members)
        assert not any(member.endswith(".ipynb") for member in members)


def test_core_wheel_keeps_notebook_dependencies_optional(tmp_path: Path) -> None:
    """Publish notebook tooling only behind the dedicated optional extra.

    **Validates: Requirements 9.2, 9.3, 9.4**
    """

    configuration = tomllib.loads((_PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = configuration["project"]
    core_dependencies = {dependency.split("=", 1)[0].lower() for dependency in project["dependencies"]}
    notebook_dependencies = {
        dependency.split("=", 1)[0].lower()
        for dependency in project["optional-dependencies"]["notebook"]
    }

    assert project["requires-python"] == ">=3.11"
    assert _WHEEL_NOTEBOOK_PACKAGES <= notebook_dependencies
    assert (_NOTEBOOK_PACKAGES - {"mcp"}).isdisjoint(core_dependencies)
    assert core_dependencies == {"mcp"}
    assert {
        "ipykernel==6.29.5",
        "langchain[mcp]==1.7.1",
        "langgraph==1.3.2",
        "numpy==2.4.3",
        "nbclient==0.10.0",
        "nbformat==5.10.4",
    } == set(configuration["dependency-groups"]["notebook-demo"])

    artifact_directory = tmp_path / "artifacts"
    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(artifact_directory)],
        cwd=_PROJECT_ROOT,
        check=True,
    )
    metadata = _wheel_metadata(next(artifact_directory.glob("secureprotocol-*.whl")))
    requirements = metadata.get_all("Requires-Dist", failobj=[])

    assert "notebook" in metadata.get_all("Provides-Extra", failobj=[])
    for package_name in _WHEEL_NOTEBOOK_PACKAGES:
        matching = [requirement for requirement in requirements if requirement.lower().startswith(package_name)]
        assert len(matching) == 1
        assert "extra == 'notebook'" in matching[0]

    for package_name in _NOTEBOOK_PACKAGES - _WHEEL_NOTEBOOK_PACKAGES - {"mcp"}:
        assert not any(requirement.lower().startswith(package_name) for requirement in requirements)


@pytest.mark.parametrize("minor", _SUPPORTED_NOTEBOOK_MINORS)
def test_documented_locked_setup_has_a_hash_verified_lock_for_each_supported_minor(
    minor: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Accept the documented two-step setup precondition for every supported minor.

    **Validates: Requirements 9.1, 9.3, 9.5, 9.6, 9.9**
    """

    lock_path = _lock_path(minor)
    lock_source = lock_path.read_text(encoding="utf-8")
    versions = _lock_versions(lock_path)

    assert lock_path.is_file()
    assert _NOTEBOOK_PACKAGES <= versions.keys()
    assert _LOCK_HASH.search(lock_source)
    assert len(_LOCK_HASH.findall(lock_source)) >= len(versions)

    guide = (_PROJECT_ROOT / "notebooks" / "README.md").read_text(encoding="utf-8")
    assert f"requirements/notebook/py3{minor}.txt" in guide
    assert "uv pip compile --group notebook-demo" in guide
    assert "python -m pip install --require-hashes -r requirements/notebook/py311.txt" in guide
    assert 'python -m pip install --no-deps --editable ".[notebook]"' in guide

    monkeypatch.setattr(
        notebook_validation,
        "sys",
        SimpleNamespace(version_info=SimpleNamespace(major=3, minor=minor)),
    )
    monkeypatch.setattr(
        notebook_validation.importlib_metadata,
        "version",
        lambda package_name: versions[package_name],
    )

    assert notebook_validation._execution_prerequisite_failure(_PROJECT_ROOT) is None


@pytest.mark.parametrize("minor", (10, 14))
def test_unsupported_notebook_interpreter_fails_before_notebook_selection(
    minor: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject unsupported Python minors with the range and expected lock reference.

    **Validates: Requirements 9.1, 9.7**
    """

    monkeypatch.setattr(
        notebook_validation,
        "sys",
        SimpleNamespace(version_info=SimpleNamespace(major=3, minor=minor)),
    )

    def notebook_selection_must_not_run(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("notebook selection must not occur before environment validation")

    monkeypatch.setattr(notebook_validation, "_runnable_notebooks", notebook_selection_must_not_run)
    monkeypatch.setattr(
        notebook_validation,
        "validate_static",
        lambda _root: ValidationReport(notebooks_checked=0),
    )

    report = execute_runnable_notebooks(_PROJECT_ROOT)

    assert not report.is_valid
    violation = report.violations[0]
    assert violation.rule_id is NotebookRuleId.EXECUTION_PREREQUISITE
    assert "Python 3.11 through 3.13" in violation.message
    assert f"requirements/notebook/py3{minor}.txt" in violation.message


@pytest.mark.parametrize("package_name", ("nbclient", "fastmcp"))
def test_inconsistent_locked_environment_fails_before_notebook_selection(
    package_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject version drift before runnable notebooks can execute.

    **Validates: Requirements 9.6, 9.7**
    """

    monkeypatch.setattr(
        notebook_validation,
        "sys",
        SimpleNamespace(version_info=SimpleNamespace(major=3, minor=11)),
    )

    def inconsistent_version(installed_package_name: str) -> str:
        if installed_package_name == package_name:
            return "0"
        return _lock_versions(_lock_path(11))[installed_package_name]

    def notebook_selection_must_not_run(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("notebook selection must not occur before environment validation")

    monkeypatch.setattr(notebook_validation.importlib_metadata, "version", inconsistent_version)
    monkeypatch.setattr(notebook_validation, "_runnable_notebooks", notebook_selection_must_not_run)
    monkeypatch.setattr(
        notebook_validation,
        "validate_static",
        lambda _root: ValidationReport(notebooks_checked=0),
    )

    report = execute_runnable_notebooks(_PROJECT_ROOT)

    assert not report.is_valid
    violation = report.violations[0]
    assert violation.rule_id is NotebookRuleId.EXECUTION_PREREQUISITE
    assert "Python 3.11 through 3.13" in violation.message
    assert "requirements/notebook/py311.txt" in violation.message
    assert "do not match the lock file" in violation.message
