"""Read-only discovery and reporting primitives for notebook collection validation.

The static validator deliberately reads Git's index itself instead of running
``git``. This lets validation identify only tracked notebooks while keeping the
static path free of kernels, notebook execution, subprocesses, and source-file
writes. Structural, metadata, safety, and execution checks are layered on this
module by later validation stages.
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import hashlib
import importlib
from importlib import metadata as importlib_metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import struct
import sys
import tempfile
import time
import tomllib
from typing import Any


class NotebookStatus(str, Enum):
    """Supported lifecycle states declared by notebook metadata."""

    TEMPLATE = "template"
    RUNNABLE = "runnable"


class ExecutionStatus(str, Enum):
    """Outcome recorded for one isolated runnable-notebook execution."""

    NOT_RUN = "not_run"
    PASSED = "passed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"


class NotebookNormalizationError(ValueError):
    """A notebook cannot be safely normalized without preserving its source."""


class NotebookRuleId(str, Enum):
    """Stable identifiers emitted by notebook collection validation."""

    REPOSITORY_NOT_FOUND = "notebook.repository_not_found"
    GIT_INDEX_UNAVAILABLE = "notebook.git_index_unavailable"
    GIT_INDEX_UNSUPPORTED = "notebook.git_index_unsupported"
    INVALID_DOCUMENT = "notebook.invalid_document"
    INVALID_NBFORMAT = "notebook.invalid_nbformat"
    INVALID_FILENAME = "notebook.invalid_filename"
    DUPLICATE_SEQUENCE = "notebook.duplicate_sequence"
    MISSING_METADATA = "notebook.metadata_missing"
    INVALID_METADATA = "notebook.metadata_invalid"
    INVALID_KERNEL_METADATA = "notebook.kernel_metadata_invalid"
    INVALID_SECTION_ORDER = "notebook.section_order_invalid"
    SAVED_EXECUTION_STATE = "notebook.saved_execution_state"
    SAFETY_POLICY = "notebook.safety_policy"
    CATALOG_INCONSISTENCY = "notebook.catalog_inconsistency"
    PUBLIC_API_INVALID = "notebook.public_api_invalid"
    DISTRIBUTION_EXCLUSION = "notebook.distribution_exclusion"
    EXECUTION_FAILED = "notebook.execution_failed"
    EXECUTION_PREREQUISITE = "notebook.execution_prerequisite"


@dataclass(frozen=True, slots=True)
class NotebookMetadata:
    """The typed ``secureprotocol_demo`` metadata contract.

    This is an in-memory representation. Parsing and validation of notebook
    metadata is intentionally implemented by the structural-validation stage.
    """

    schema_version: int
    title: str
    summary: str
    status: NotebookStatus
    requires_network: bool
    uses_subprocess: bool
    expected_runtime_seconds: int
    public_api: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible metadata preserving the public API order."""

        return {
            "schema_version": self.schema_version,
            "title": self.title,
            "summary": self.summary,
            "status": self.status.value,
            "requires_network": self.requires_network,
            "uses_subprocess": self.uses_subprocess,
            "expected_runtime_seconds": self.expected_runtime_seconds,
            "public_api": list(self.public_api),
        }


@dataclass(frozen=True, slots=True)
class NotebookViolation:
    """One actionable static or execution validation finding."""

    path: Path
    rule_id: NotebookRuleId
    message: str
    location: str | None = None

    def to_dict(self, *, repository_root: Path | None = None) -> dict[str, str]:
        """Return a machine-readable, source-safe violation record."""

        path = self.path
        if repository_root is not None:
            try:
                path = path.relative_to(repository_root)
            except ValueError:
                pass
        result = {
            "path": path.as_posix(),
            "rule_id": self.rule_id.value,
            "message": self.message,
        }
        if self.location is not None:
            result["location"] = self.location
        return result


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Sanitized result for one runnable notebook execution attempt."""

    path: Path
    status: ExecutionStatus
    duration_seconds: float | None = None
    diagnostic: str | None = None

    def to_dict(self, *, repository_root: Path | None = None) -> dict[str, object]:
        """Return a machine-readable execution record."""

        path = self.path
        if repository_root is not None:
            try:
                path = path.relative_to(repository_root)
            except ValueError:
                pass
        result: dict[str, object] = {
            "path": path.as_posix(),
            "status": self.status.value,
        }
        if self.duration_seconds is not None:
            result["duration_seconds"] = self.duration_seconds
        if self.diagnostic is not None:
            result["diagnostic"] = self.diagnostic
        return result


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Machine-readable notebook validation outcome."""

    notebooks_checked: int
    violations: tuple[NotebookViolation, ...] = ()
    execution_results: tuple[ExecutionResult, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.notebooks_checked, bool)
            or not isinstance(self.notebooks_checked, int)
            or self.notebooks_checked < 0
        ):
            raise ValueError("notebooks_checked must be a non-negative integer")

    @property
    def is_valid(self) -> bool:
        """Whether validation produced no violations."""

        return not self.violations

    def to_dict(self, *, repository_root: Path | None = None) -> dict[str, object]:
        """Return the stable JSON-compatible report schema."""

        return {
            "notebooks_checked": self.notebooks_checked,
            "violations": [
                violation.to_dict(repository_root=repository_root)
                for violation in self.violations
            ],
            "execution_results": [
                result.to_dict(repository_root=repository_root)
                for result in self.execution_results
            ],
        }

    def to_json(self, *, repository_root: Path | None = None) -> str:
        """Serialize the report deterministically for command consumers."""

        return json.dumps(
            self.to_dict(repository_root=repository_root),
            sort_keys=True,
            separators=(",", ":"),
        )


def validate_static(repository_root: str | Path) -> ValidationReport:
    """Validate every tracked Demo_Notebook without executing or rewriting it.

    Static validation reads the Git index and notebook source only. It neither
    creates a kernel nor runs a cell, process, or source-file write.
    """

    root = Path(repository_root).resolve()
    if not root.is_dir():
        return ValidationReport(
            notebooks_checked=0,
            violations=(
                NotebookViolation(
                    path=root,
                    rule_id=NotebookRuleId.REPOSITORY_NOT_FOUND,
                    message="repository root does not exist or is not a directory",
                ),
            ),
        )

    try:
        notebook_paths = _tracked_notebook_paths(root)
    except _GitIndexError as exc:
        return ValidationReport(
            notebooks_checked=0,
            violations=(
                NotebookViolation(
                    path=root,
                    rule_id=exc.rule_id,
                    message=str(exc),
                ),
            ),
        )

    violations: list[NotebookViolation] = []
    _validate_collection_paths(root, notebook_paths, violations)
    sequences: dict[str, Path] = {}
    documents: dict[Path, Mapping[str, Any]] = {}
    metadata_by_path: dict[Path, NotebookMetadata] = {}
    for notebook_path in notebook_paths:
        _validate_notebook_filename(notebook_path, root, sequences, violations)
        document = _read_notebook_document(notebook_path, violations)
        if document is None:
            continue
        documents[notebook_path] = document
        metadata = _validate_notebook_metadata(notebook_path, document, violations)
        if notebook_path.name == _TEMPLATE_FILENAME:
            _validate_template_structure(notebook_path, document, violations)
        if metadata is not None:
            metadata_by_path[notebook_path] = metadata
            _validate_status_for_path(notebook_path, metadata, violations)
            if metadata.status is NotebookStatus.RUNNABLE:
                _validate_runnable_public_api(notebook_path, document, metadata, violations)

    for notebook_path, document in documents.items():
        _validate_safety_policy(
            notebook_path,
            document,
            metadata_by_path.get(notebook_path),
            root,
            violations,
        )
    _validate_catalog(root, metadata_by_path, violations)
    _validate_distribution_exclusions(root, violations)

    return ValidationReport(
        notebooks_checked=len(notebook_paths),
        violations=tuple(violations),
    )


_MAXIMUM_EXECUTION_SECONDS = 120
_LOCKED_NOTEBOOK_PACKAGES = (
    "fastmcp",
    "ipykernel",
    "langchain",
    "langgraph",
    "mcp",
    "nbclient",
    "nbformat",
    "numpy",
)
_SUPPORTED_NOTEBOOK_PYTHON_MINORS = (11, 12, 13)
_SAFE_KERNEL_ENVIRONMENT = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ")
_EXECUTION_TEMPORARY_PREFIX = "secureprotocol-notebook-"
_NETWORK_GUARD_SOURCE = """# Installed only in the isolated validation copy.\nimport socket as _secureprotocol_socket\n\nclass _SecureProtocolOutboundNetworkBlocked(RuntimeError):\n    pass\n\ndef _secureprotocol_block_outbound_network(*_args, **_kwargs):\n    raise _SecureProtocolOutboundNetworkBlocked(\n        \"outbound network creation is blocked during notebook validation\"\n    )\n\nclass _SecureProtocolBlockedSocket(_secureprotocol_socket.socket):\n    def connect(self, *_args, **_kwargs):\n        _secureprotocol_block_outbound_network()\n\n    def connect_ex(self, *_args, **_kwargs):\n        _secureprotocol_block_outbound_network()\n\n_secureprotocol_socket.socket = _SecureProtocolBlockedSocket\n_secureprotocol_socket.create_connection = _secureprotocol_block_outbound_network\n_secureprotocol_socket.getaddrinfo = _secureprotocol_block_outbound_network\n"""


class _NotebookExecutionTimedOut(TimeoutError):
    """The validation deadline elapsed while a copied notebook was running."""


def _execution_guard_source(lifecycle_record: Path, fixture_root: Path) -> str:
    """Build an in-copy guard for outbound network and fixture lifecycle checks."""

    return _NETWORK_GUARD_SOURCE + f'''\nimport atexit as _secureprotocol_atexit\nimport json as _secureprotocol_json\nimport subprocess as _secureprotocol_subprocess\nfrom pathlib import Path as _SecureProtocolPath\n\n_secureprotocol_started_fixtures = []\n_secureprotocol_fixture_root = _SecureProtocolPath({str(fixture_root)!r}).resolve()\n_secureprotocol_original_popen = _secureprotocol_subprocess.Popen\n\ndef _secureprotocol_track_fixture(*_args, **_kwargs):\n    _command = _args[0] if _args else _kwargs.get("args")\n    _values = _command if isinstance(_command, (list, tuple)) else ()\n    _is_repository_fixture = False\n    for _value in _values:\n        if isinstance(_value, str):\n            try:\n                _candidate = _SecureProtocolPath(_value).resolve()\n                _candidate.relative_to(_secureprotocol_fixture_root)\n            except (OSError, ValueError):\n                continue\n            if _candidate.is_file():\n                _is_repository_fixture = True\n                break\n    if not _is_repository_fixture:\n        raise RuntimeError("only repository-owned local fixtures may be launched")\n    _process = _secureprotocol_original_popen(*_args, **_kwargs)\n    _secureprotocol_started_fixtures.append(_process)\n    return _process\n\nclass _SecureProtocolTrackedPopen:
    @classmethod
    def __class_getitem__(cls, item):
        return _secureprotocol_original_popen[item]

    def __new__(cls, *_args, **_kwargs):
        return _secureprotocol_track_fixture(*_args, **_kwargs)

_secureprotocol_subprocess.Popen = _SecureProtocolTrackedPopen

def _secureprotocol_cleanup_fixtures():\n    _leaked = 0\n    _unresolved = 0\n    for _process in _secureprotocol_started_fixtures:\n        if _process.poll() is not None:\n            continue\n        _leaked += 1\n        try:\n            _process.terminate()\n            _process.wait(timeout=1)\n        except BaseException:\n            try:\n                _process.kill()\n                _process.wait(timeout=1)\n            except BaseException:\n                _unresolved += 1\n    try:\n        _SecureProtocolPath({str(lifecycle_record)!r}).write_text(\n            _secureprotocol_json.dumps({{"leaked_fixture_count": _leaked, "unresolved_fixture_count": _unresolved}}),\n            encoding="utf-8",\n        )\n    except BaseException:\n        pass\n\n_secureprotocol_atexit.register(_secureprotocol_cleanup_fixtures)\n'''


def execute_runnable_notebooks(
    repository_root: str | Path, *, timeout_seconds: float | None = None
) -> ValidationReport:
    """Execute statically valid runnable notebooks in disposable directories.

    Static validation is always performed first. Every selected notebook is copied
    to its own temporary working directory; the tracked source is only read.
    The kernel receives a minimal environment, the local checkout on
    ``PYTHONPATH``, and an in-copy network guard. Execution diagnostics contain
    only a classification, never notebook output, exception text, or environment
    values.
    """

    if timeout_seconds is not None and (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be a positive finite number when provided")

    root = Path(repository_root).resolve()
    static_report = validate_static(root)
    if not static_report.is_valid:
        return static_report

    prerequisite_message = _execution_prerequisite_failure(root)
    if prerequisite_message is not None:
        return ValidationReport(
            notebooks_checked=static_report.notebooks_checked,
            violations=(
                NotebookViolation(
                    path=root,
                    rule_id=NotebookRuleId.EXECUTION_PREREQUISITE,
                    location="execution environment",
                    message=prerequisite_message,
                ),
            ),
        )

    try:
        runnable_notebooks = _runnable_notebooks(root)
    except _GitIndexError as exc:
        return ValidationReport(
            notebooks_checked=static_report.notebooks_checked,
            violations=(
                NotebookViolation(
                    path=root,
                    rule_id=exc.rule_id,
                    message=str(exc),
                ),
            ),
        )

    results: list[ExecutionResult] = []
    violations: list[NotebookViolation] = []
    for notebook_path, metadata in runnable_notebooks:
        runtime_limit = min(
            metadata.expected_runtime_seconds,
            _MAXIMUM_EXECUTION_SECONDS,
            timeout_seconds if timeout_seconds is not None else _MAXIMUM_EXECUTION_SECONDS,
        )
        result = _execute_runnable_notebook_copy(root, notebook_path, runtime_limit)
        results.append(result)
        if result.status is not ExecutionStatus.PASSED:
            violations.append(
                NotebookViolation(
                    path=notebook_path,
                    rule_id=NotebookRuleId.EXECUTION_FAILED,
                    location="execution",
                    message=result.diagnostic or "notebook execution did not complete",
                )
            )

    return ValidationReport(
        notebooks_checked=static_report.notebooks_checked,
        violations=tuple(violations),
        execution_results=tuple(results),
    )


def _execution_prerequisite_failure(repository_root: Path) -> str | None:
    """Return a source-safe reason execution cannot use its locked environment."""

    python_minor = sys.version_info.minor
    lock_reference = f"requirements/notebook/py3{python_minor}.txt"
    supported_range = "Python 3.11 through 3.13"
    if sys.version_info.major != 3 or python_minor not in _SUPPORTED_NOTEBOOK_PYTHON_MINORS:
        return (
            f"unsupported notebook interpreter; use {supported_range} with "
            f"{lock_reference}"
        )

    source_package = repository_root / "src" / "secureprotocol" / "__init__.py"
    if not source_package.is_file():
        return "local editable SecureProtocol checkout is unavailable at src/secureprotocol"

    lock_path = repository_root / lock_reference
    try:
        lock_source = lock_path.read_text(encoding="utf-8")
    except OSError:
        return (
            f"locked notebook dependency file {lock_reference} is unavailable; use "
            f"{supported_range} with its matching lock file"
        )

    expected_versions = _locked_notebook_versions(lock_source)
    if set(expected_versions) != set(_LOCKED_NOTEBOOK_PACKAGES):
        return (
            f"locked notebook dependency file {lock_reference} does not pin required "
            f"execution packages; use {supported_range} with its matching lock file"
        )
    for package_name in _LOCKED_NOTEBOOK_PACKAGES:
        try:
            installed_version = importlib_metadata.version(package_name)
        except importlib_metadata.PackageNotFoundError:
            return (
                f"locked notebook execution dependencies are not installed; use "
                f"{supported_range} with {lock_reference}"
            )
        if installed_version != expected_versions[package_name]:
            return (
                f"installed notebook execution dependencies do not match the lock file "
                f"{lock_reference}; use {supported_range} with its matching lock file"
            )
    return None


def _locked_notebook_versions(lock_source: str) -> dict[str, str]:
    """Extract required exact package versions from a hash-verified lock file."""

    required = "|".join(re.escape(package) for package in _LOCKED_NOTEBOOK_PACKAGES)
    pattern = re.compile(rf"^(?P<name>{required})==(?P<version>[^\\\s]+)", re.MULTILINE)
    return {match.group("name"): match.group("version") for match in pattern.finditer(lock_source)}


def _runnable_notebooks(repository_root: Path) -> tuple[tuple[Path, NotebookMetadata], ...]:
    """Return only statically valid, tracked notebooks marked ``runnable``."""

    notebooks: list[tuple[Path, NotebookMetadata]] = []
    for notebook_path in _tracked_notebook_paths(repository_root):
        document_violations: list[NotebookViolation] = []
        document = _read_notebook_document(notebook_path, document_violations)
        if document is None:
            continue
        metadata = _validate_notebook_metadata(
            notebook_path, document, document_violations
        )
        if metadata is not None and metadata.status is NotebookStatus.RUNNABLE:
            notebooks.append((notebook_path, metadata))
    return tuple(notebooks)


def _isolated_kernel_environment(repository_root: Path, working_directory: Path) -> dict[str, str]:
    """Build the minimal kernel environment without caller-provided secrets."""

    environment = {
        key: os.environ[key]
        for key in _SAFE_KERNEL_ENVIRONMENT
        if key in os.environ
    }
    environment.update(
        {
            "HOME": str(working_directory),
            "IPYTHONDIR": str(working_directory / ".ipython"),
            "JUPYTER_CONFIG_DIR": str(working_directory / ".jupyter-config"),
            "JUPYTER_DATA_DIR": str(working_directory / ".jupyter-data"),
            "JUPYTER_RUNTIME_DIR": str(working_directory / ".jupyter-runtime"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": str(repository_root / "src"),
        }
    )
    return environment


def _execute_runnable_notebook_copy(
    repository_root: Path, notebook_path: Path, runtime_limit: float
) -> ExecutionResult:
    """Run one isolated copy and verify all lifecycle postconditions."""

    started = time.monotonic()
    try:
        repository_before = _repository_tree_snapshot(repository_root)
    except OSError:
        return ExecutionResult(
            path=notebook_path,
            status=ExecutionStatus.FAILED,
            duration_seconds=_execution_duration(started),
            diagnostic="repository integrity could not be verified before execution",
        )

    result: ExecutionResult
    working_directory: Path | None = None
    lifecycle_record: Path | None = None
    temporary_artifact_directory: Path | None = None
    client: Any | None = None
    post_run_problems: list[str] = []
    try:
        import nbformat
        from nbclient import NotebookClient
    except ImportError:
        result = ExecutionResult(
            path=notebook_path,
            status=ExecutionStatus.FAILED,
            duration_seconds=0.0,
            diagnostic="locked notebook execution dependencies are unavailable",
        )
    else:
        try:
            working_directory = Path(
                tempfile.mkdtemp(prefix=_EXECUTION_TEMPORARY_PREFIX)
            )
            temporary_artifact_directory = working_directory / ".temporary"
            temporary_artifact_directory.mkdir(mode=0o700)
            lifecycle_record = working_directory / ".fixture-lifecycle.json"
            fixture_directory = working_directory / "notebooks" / "fixtures"
            supporting_services_directory = working_directory / "supporting_services"
            _copy_repository_fixtures(repository_root, fixture_directory)
            _copy_repository_supporting_services(repository_root, supporting_services_directory)
            copied_notebook = working_directory / notebook_path.name
            shutil.copy2(notebook_path, copied_notebook)
            document = nbformat.read(copied_notebook, as_version=4)
            document.cells.insert(
                0,
                nbformat.v4.new_code_cell(
                    _execution_guard_source(lifecycle_record, fixture_directory)
                ),
            )
            nbformat.write(document, copied_notebook, version=4)
            environment = _isolated_kernel_environment(repository_root, working_directory)
            environment["TMPDIR"] = str(temporary_artifact_directory)
            client = NotebookClient(
                document,
                timeout=max(1, math.ceil(runtime_limit)),
                resources={"metadata": {"path": str(working_directory)}},
            )
            _run_notebook_client_with_deadline(
                client,
                runtime_limit,
                working_directory,
                environment,
            )
            result = ExecutionResult(
                path=notebook_path,
                status=ExecutionStatus.PASSED,
                duration_seconds=_execution_duration(started),
            )
        except _NotebookExecutionTimedOut:
            result = ExecutionResult(
                path=notebook_path,
                status=ExecutionStatus.TIMED_OUT,
                duration_seconds=_execution_duration(started),
                diagnostic=f"execution exceeded its {runtime_limit:g}-second runtime limit",
            )
        except Exception as exc:
            result = ExecutionResult(
                path=notebook_path,
                status=_execution_status_for_error(exc),
                duration_seconds=_execution_duration(started),
                diagnostic=_sanitized_execution_diagnostic(exc, runtime_limit),
            )
        finally:
            post_run_problems.extend(_shutdown_notebook_kernel(client))
            if lifecycle_record is not None:
                post_run_problems.extend(_fixture_lifecycle_problems(lifecycle_record))
            if temporary_artifact_directory is not None:
                post_run_problems.extend(
                    _temporary_artifact_problems(temporary_artifact_directory)
                )
            if working_directory is not None:
                post_run_problems.extend(_remove_temporary_directory(working_directory))

    try:
        repository_after = _repository_tree_snapshot(repository_root)
    except OSError:
        post_run_problems.append("repository integrity could not be verified after execution")
    else:
        if repository_before != repository_after:
            post_run_problems.append("execution changed the repository tree")

    if post_run_problems:
        diagnostic = _combine_sanitized_diagnostics(result.diagnostic, post_run_problems)
        return ExecutionResult(
            path=notebook_path,
            status=result.status if result.status is ExecutionStatus.TIMED_OUT else ExecutionStatus.FAILED,
            duration_seconds=_execution_duration(started),
            diagnostic=diagnostic,
        )
    return result


def _copy_repository_fixtures(repository_root: Path, destination: Path) -> None:
    """Copy bounded, index-tracked fixtures into the isolated run."""

    _copy_repository_owned_files(
        repository_root,
        repository_root / "notebooks" / "fixtures",
        destination,
        "fixtures",
    )


def _copy_repository_supporting_services(repository_root: Path, destination: Path) -> None:
    """Copy bounded, index-tracked supporting services into the isolated run."""

    _copy_repository_owned_files(
        repository_root,
        repository_root / "notebooks" / "supporting_services",
        destination,
        "supporting services",
    )


def _copy_repository_owned_files(
    repository_root: Path, source_root: Path, destination: Path, resource_name: str
) -> None:
    """Copy a small checked-in notebook resource tree without following links."""

    if not source_root.exists():
        destination.mkdir(parents=True, mode=0o700)
        return
    if not source_root.is_dir() or source_root.is_symlink():
        raise OSError(f"repository {resource_name} cannot be safely copied")

    tracked_paths = set(_parse_git_index_paths(_git_index_path(repository_root).read_bytes()))
    files: list[Path] = []
    total_bytes = 0
    for source in source_root.rglob("*"):
        if "__pycache__" in source.relative_to(source_root).parts:
            continue
        if source.is_symlink() or not source.is_file():
            if source.is_dir() and not source.is_symlink():
                continue
            raise OSError(f"repository {resource_name} cannot be safely copied")
        relative = source.relative_to(repository_root).as_posix()
        if relative not in tracked_paths:
            raise OSError(f"repository {resource_name} must be tracked")
        total_bytes += source.stat().st_size
        files.append(source)
    if len(files) > 64 or total_bytes > 1024 * 1024:
        raise OSError(f"repository {resource_name} exceed execution resource bounds")

    for source in files:
        target = destination / source.relative_to(source_root)
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        shutil.copy2(source, target)


def _shutdown_notebook_kernel(client: Any | None) -> list[str]:
    """Stop the execution kernel so fixture atexit cleanup must run."""

    if client is None:
        return []
    kernel_manager = getattr(client, "km", None)
    if kernel_manager is None or not getattr(kernel_manager, "has_kernel", False):
        return []
    try:
        kernel_manager.shutdown_kernel(now=True)
    except Exception:
        return ["notebook kernel shutdown could not be verified"]
    return []


def _fixture_lifecycle_problems(lifecycle_record: Path) -> list[str]:
    """Return redacted failures from the injected fixture lifecycle guard."""

    try:
        record = json.loads(lifecycle_record.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return ["fixture shutdown could not be verified"]
    if not isinstance(record, Mapping):
        return ["fixture shutdown could not be verified"]
    leaked = record.get("leaked_fixture_count")
    unresolved = record.get("unresolved_fixture_count")
    if type(leaked) is not int or type(unresolved) is not int or leaked < 0 or unresolved < 0:
        return ["fixture shutdown could not be verified"]
    problems: list[str] = []
    if leaked:
        problems.append("notebook left a local fixture running during cleanup")
    if unresolved:
        problems.append("local fixture shutdown did not complete")
    return problems


def _temporary_artifact_problems(temporary_artifact_directory: Path) -> list[str]:
    """Require notebook-created temporary resources to be removed before teardown."""

    try:
        has_artifacts = any(temporary_artifact_directory.iterdir())
    except OSError:
        return ["temporary artifact cleanup could not be verified"]
    if has_artifacts:
        return ["notebook retained a temporary artifact after cleanup"]
    return []


def _remove_temporary_directory(working_directory: Path) -> list[str]:
    """Remove and verify the validator-owned execution directory."""

    try:
        shutil.rmtree(working_directory)
    except OSError:
        return ["temporary execution directory removal failed"]
    if working_directory.exists() or working_directory.is_symlink():
        return ["temporary execution directory was retained after cleanup"]
    return []


def _repository_tree_snapshot(repository_root: Path) -> dict[str, tuple[str, str]]:
    """Capture repository content without following links or inspecting Git internals."""

    snapshot: dict[str, tuple[str, str]] = {}

    def add_directory(directory: Path) -> None:
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name == ".git":
                    continue
                path = Path(entry.path)
                relative = path.relative_to(repository_root).as_posix()
                entry_stat = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(entry_stat.st_mode):
                    snapshot[relative] = ("symlink", os.readlink(path))
                elif stat.S_ISDIR(entry_stat.st_mode):
                    snapshot[relative] = ("directory", "")
                    add_directory(path)
                elif stat.S_ISREG(entry_stat.st_mode):
                    digest = hashlib.sha256()
                    with path.open("rb") as source:
                        for chunk in iter(lambda: source.read(1024 * 1024), b""):
                            digest.update(chunk)
                    snapshot[relative] = ("file", digest.hexdigest())
                else:
                    snapshot[relative] = ("other", str(entry_stat.st_mode))

    add_directory(repository_root)
    return snapshot


def _combine_sanitized_diagnostics(
    primary: str | None, problems: Sequence[str]
) -> str:
    """Join stable diagnostic classifications without outputs, paths, or exceptions."""

    messages = [message for message in (primary, *problems) if message]
    return "; ".join(dict.fromkeys(messages))


def _run_notebook_client_with_deadline(
    client: Any,
    runtime_limit: float,
    working_directory: Path,
    environment: Mapping[str, str],
) -> None:
    """Execute through nbclient while enforcing a whole-notebook deadline."""

    try:
        import signal
        import threading
    except ImportError:  # pragma: no cover - all supported Python platforms provide these.
        signal = None  # type: ignore[assignment]
        threading = None  # type: ignore[assignment]

    if (
        signal is None
        or threading is None
        or not hasattr(signal, "setitimer")
        or threading.current_thread() is not threading.main_thread()
    ):
        client.execute(cwd=str(working_directory), env=dict(environment))
        return

    def deadline_handler(_signum: int, _frame: Any) -> None:
        raise _NotebookExecutionTimedOut()

    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, deadline_handler)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, runtime_limit)
    try:
        client.execute(cwd=str(working_directory), env=dict(environment))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer != (0.0, 0.0):
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)


def _execution_duration(started: float) -> float:
    """Return a stable, bounded duration for execution reporting."""

    return round(max(0.0, time.monotonic() - started), 3)


def _execution_status_for_error(error: Exception) -> ExecutionStatus:
    """Classify timeout exceptions without exposing their diagnostic text."""

    if isinstance(error, TimeoutError) or "timeout" in type(error).__name__.casefold():
        return ExecutionStatus.TIMED_OUT
    return ExecutionStatus.FAILED


def _sanitized_execution_diagnostic(error: Exception, runtime_limit: float) -> str:
    """Describe an execution failure without reporting outputs or exception details."""

    error_text = str(error).casefold()
    if "outbound network" in error_text or "networkblocked" in error_text:
        return "execution attempted outbound network access, which is blocked"
    if _execution_status_for_error(error) is ExecutionStatus.TIMED_OUT:
        return f"execution exceeded its {runtime_limit:g}-second runtime limit"
    return "notebook execution raised an exception; notebook output and exception details are redacted"


_TEMPLATE_FILENAME = "00-template.ipynb"
_NOTEBOOK_FILENAME = re.compile(
    r"^(?P<sequence>[0-9]{2})-(?P<topic>[a-z0-9]+(?:-[a-z0-9]+)*)\.ipynb$"
)
_TEMPLATE_STRUCTURE: tuple[tuple[str, str, bool], ...] = (
    ("title and learning objective", "# ", False),
    ("scope and safety notice", "## scope and safety notice", False),
    ("prerequisites", "## prerequisites", False),
    ("idempotent setup", "## idempotent setup", False),
    ("setup placeholder", "", True),
    ("demonstration steps", "## demonstration steps", False),
    ("demonstration placeholder", "", True),
    (
        "expected observations and security boundary",
        "## expected observations and security boundary",
        False,
    ),
    ("teardown", "## teardown", False),
    ("teardown placeholder", "", True),
)
_REQUIRED_DEMO_FIELDS = (
    "schema_version",
    "title",
    "summary",
    "status",
    "requires_network",
    "uses_subprocess",
    "expected_runtime_seconds",
    "public_api",
)


def _validate_collection_paths(
    repository_root: Path,
    notebook_paths: Sequence[Path],
    violations: list[NotebookViolation],
) -> None:
    """Require the reserved template to be a direct collection member."""

    template_path = repository_root / "notebooks" / _TEMPLATE_FILENAME
    if template_path not in notebook_paths:
        violations.append(
            NotebookViolation(
                path=template_path,
                rule_id=NotebookRuleId.INVALID_FILENAME,
                location="filename",
                message="the collection must track the reserved notebooks/00-template.ipynb template",
            )
        )


def _validate_notebook_filename(
    notebook_path: Path,
    repository_root: Path,
    sequences: dict[str, Path],
    violations: list[NotebookViolation],
) -> None:
    """Enforce direct collection placement and the reserved filename grammar."""

    collection_root = repository_root / "notebooks"
    if notebook_path.parent != collection_root:
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.INVALID_FILENAME,
                location="filename",
                message="Demo_Notebooks must be direct children of notebooks/",
            )
        )
        return
    if notebook_path.name == _TEMPLATE_FILENAME:
        return

    match = _NOTEBOOK_FILENAME.fullmatch(notebook_path.name)
    if match is None or match.group("sequence") == "00":
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.INVALID_FILENAME,
                location="filename",
                message=(
                    "filename must match NN-short-kebab-case-topic.ipynb with a "
                    "nonzero two-digit sequence; 00-template.ipynb is reserved"
                ),
            )
        )
        return

    sequence = match.group("sequence")
    previous = sequences.get(sequence)
    if previous is not None:
        violations.extend(
            (
                NotebookViolation(
                    path=previous,
                    rule_id=NotebookRuleId.DUPLICATE_SEQUENCE,
                    location="filename",
                    message=f"sequence {sequence} is also used by {notebook_path.name}",
                ),
                NotebookViolation(
                    path=notebook_path,
                    rule_id=NotebookRuleId.DUPLICATE_SEQUENCE,
                    location="filename",
                    message=f"sequence {sequence} is also used by {previous.name}",
                ),
            )
        )
        return
    sequences[sequence] = notebook_path


def _read_notebook_document(
    notebook_path: Path, violations: list[NotebookViolation]
) -> Mapping[str, Any] | None:
    """Read a notebook through nbformat without converting or rewriting it."""

    try:
        import nbformat
        from nbformat.reader import NotJSONError
    except ImportError:
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.INVALID_DOCUMENT,
                message="nbformat is required for notebook validation; install the notebook optional dependency group",
            )
        )
        return None

    try:
        document = nbformat.reads(
            notebook_path.read_text(encoding="utf-8"), as_version=nbformat.NO_CONVERT
        )
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        NotJSONError,
        nbformat.NBFormatError,
    ):
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.INVALID_DOCUMENT,
                message="notebook must be readable UTF-8 nbformat JSON",
            )
        )
        return None

    if not isinstance(document, Mapping):
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.INVALID_DOCUMENT,
                message="notebook document must be a JSON object",
            )
        )
        return None
    if document.get("nbformat") != 4:
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.INVALID_NBFORMAT,
                location="nbformat",
                message="notebook nbformat must equal 4",
            )
        )
        return None
    if not isinstance(document.get("cells"), list):
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.INVALID_DOCUMENT,
                location="cells",
                message="nbformat 4 notebook must contain a cells array",
            )
        )
        return None
    return document


def _validate_notebook_metadata(
    notebook_path: Path,
    document: Mapping[str, Any],
    violations: list[NotebookViolation],
) -> NotebookMetadata | None:
    """Validate standard metadata and return the typed demo contract."""

    metadata = document.get("metadata")
    if not isinstance(metadata, Mapping):
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.MISSING_METADATA,
                location="metadata",
                message="notebook metadata must be an object with kernel and demo metadata",
            )
        )
        return None

    _validate_kernel_metadata(notebook_path, metadata, violations)
    demo = metadata.get("secureprotocol_demo")
    if not isinstance(demo, Mapping):
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.MISSING_METADATA,
                location="metadata.secureprotocol_demo",
                message="metadata.secureprotocol_demo must be an object",
            )
        )
        return None

    has_invalid_field = False
    for field in _REQUIRED_DEMO_FIELDS:
        if field not in demo:
            has_invalid_field = True
            violations.append(
                NotebookViolation(
                    path=notebook_path,
                    rule_id=NotebookRuleId.MISSING_METADATA,
                    location=f"metadata.secureprotocol_demo.{field}",
                    message=f"required secureprotocol_demo field {field!r} is missing",
                )
            )
    if has_invalid_field:
        return None

    field_errors: list[tuple[str, str]] = []
    if type(demo["schema_version"]) is not int or demo["schema_version"] != 1:
        field_errors.append(("schema_version", "must be the supported integer 1"))
    for field in ("title", "summary"):
        value = demo[field]
        if not isinstance(value, str) or not value.strip():
            field_errors.append((field, "must be a non-empty string"))
    try:
        status = NotebookStatus(demo["status"])
    except (TypeError, ValueError):
        status = None
        field_errors.append(("status", "must be either 'template' or 'runnable'"))
    for field in ("requires_network", "uses_subprocess"):
        if type(demo[field]) is not bool:
            field_errors.append((field, "must be a boolean"))
    runtime = demo["expected_runtime_seconds"]
    if type(runtime) is not int:
        field_errors.append(("expected_runtime_seconds", "must be an integer"))
    public_api = demo["public_api"]
    if not isinstance(public_api, list) or any(
        not isinstance(value, str) or not value.strip() for value in public_api
    ):
        field_errors.append(("public_api", "must be a list of non-empty strings"))

    for field, message in field_errors:
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.INVALID_METADATA,
                location=f"metadata.secureprotocol_demo.{field}",
                message=f"secureprotocol_demo.{field} {message}",
            )
        )
    if field_errors or status is None:
        return None

    if demo["requires_network"] is not False:
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.INVALID_METADATA,
                location="metadata.secureprotocol_demo.requires_network",
                message="secureprotocol_demo.requires_network must be false for every Demo_Notebook",
            )
        )

    return NotebookMetadata(
        schema_version=demo["schema_version"],
        title=demo["title"],
        summary=demo["summary"],
        status=status,
        requires_network=demo["requires_network"],
        uses_subprocess=demo["uses_subprocess"],
        expected_runtime_seconds=runtime,
        public_api=tuple(public_api),
    )


def _validate_kernel_metadata(
    notebook_path: Path,
    metadata: Mapping[str, Any],
    violations: list[NotebookViolation],
) -> None:
    """Require standard Python kernel metadata without constraining its version."""

    kernelspec = metadata.get("kernelspec")
    if not isinstance(kernelspec, Mapping):
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.MISSING_METADATA,
                location="metadata.kernelspec",
                message="metadata.kernelspec must identify a Python kernel",
            )
        )
    else:
        if (
            not isinstance(kernelspec.get("name"), str)
            or not kernelspec["name"].strip()
            or kernelspec.get("language") != "python"
        ):
            violations.append(
                NotebookViolation(
                    path=notebook_path,
                    rule_id=NotebookRuleId.INVALID_KERNEL_METADATA,
                    location="metadata.kernelspec",
                    message="kernelspec requires a non-empty name and language 'python'",
                )
            )

    language_info = metadata.get("language_info")
    if not isinstance(language_info, Mapping):
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.MISSING_METADATA,
                location="metadata.language_info",
                message="metadata.language_info.name must equal 'python'",
            )
        )
    elif language_info.get("name") != "python":
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.INVALID_KERNEL_METADATA,
                location="metadata.language_info.name",
                message="language_info.name must equal 'python'",
            )
        )


def _validate_status_for_path(
    notebook_path: Path,
    metadata: NotebookMetadata,
    violations: list[NotebookViolation],
) -> None:
    """Apply status-dependent metadata requirements and template reservation."""

    location = "metadata.secureprotocol_demo"
    if notebook_path.name == _TEMPLATE_FILENAME:
        if metadata.status is not NotebookStatus.TEMPLATE:
            violations.append(
                NotebookViolation(
                    path=notebook_path,
                    rule_id=NotebookRuleId.INVALID_METADATA,
                    location=f"{location}.status",
                    message="00-template.ipynb must declare status 'template'",
                )
            )
    elif metadata.status is NotebookStatus.TEMPLATE:
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.INVALID_METADATA,
                location=f"{location}.status",
                message="only 00-template.ipynb may declare status 'template'",
            )
        )

    if metadata.status is NotebookStatus.TEMPLATE:
        if metadata.expected_runtime_seconds != 0:
            violations.append(
                NotebookViolation(
                    path=notebook_path,
                    rule_id=NotebookRuleId.INVALID_METADATA,
                    location=f"{location}.expected_runtime_seconds",
                    message="template expected_runtime_seconds must equal 0",
                )
            )
        if metadata.public_api:
            violations.append(
                NotebookViolation(
                    path=notebook_path,
                    rule_id=NotebookRuleId.INVALID_METADATA,
                    location=f"{location}.public_api",
                    message="template public_api must be an empty list",
                )
            )
        if metadata.uses_subprocess is not False:
            violations.append(
                NotebookViolation(
                    path=notebook_path,
                    rule_id=NotebookRuleId.INVALID_METADATA,
                    location=f"{location}.uses_subprocess",
                    message="template uses_subprocess must be false",
                )
            )
        return

    if not 1 <= metadata.expected_runtime_seconds <= 120:
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.INVALID_METADATA,
                location=f"{location}.expected_runtime_seconds",
                message="runnable expected_runtime_seconds must be an integer from 1 through 120",
            )
        )
    if not metadata.public_api:
        violations.append(
            NotebookViolation(
                path=notebook_path,
                rule_id=NotebookRuleId.PUBLIC_API_INVALID,
                location=f"{location}.public_api",
                message="runnable public_api must contain at least one importable secureprotocol symbol",
            )
        )


def _validate_runnable_public_api(
    notebook_path: Path,
    document: Mapping[str, Any],
    metadata: NotebookMetadata,
    violations: list[NotebookViolation],
) -> None:
    """Check runnable public-API declarations are package exports used in code."""

    source = "\n".join(
        _cell_source(cell)
        for cell in document["cells"]
        if isinstance(cell, Mapping) and cell.get("cell_type") == "code"
    )
    for index, value in enumerate(metadata.public_api):
        location = f"metadata.secureprotocol_demo.public_api[{index}]"
        if not _is_importable_public_api(value):
            violations.append(
                NotebookViolation(
                    path=notebook_path,
                    rule_id=NotebookRuleId.PUBLIC_API_INVALID,
                    location=location,
                    message=(
                        "public_api values must be documented top-level secureprotocol "
                        "exports in the form secureprotocol.Symbol"
                    ),
                )
            )
            continue
        symbol = value.rsplit(".", 1)[1]
        if symbol not in source:
            violations.append(
                NotebookViolation(
                    path=notebook_path,
                    rule_id=NotebookRuleId.PUBLIC_API_INVALID,
                    location=location,
                    message=f"declared public API {value} is not referenced by a code cell",
                )
            )


def _is_importable_public_api(value: str) -> bool:
    """Return whether a value names a documented top-level package export."""

    parts = value.split(".")
    if len(parts) != 2 or parts[0] != "secureprotocol" or not parts[1].isidentifier():
        return False
    try:
        package = importlib.import_module("secureprotocol")
    except ImportError:
        return False
    exported = getattr(package, "__all__", ())
    return parts[1] in exported and hasattr(package, parts[1])


def _validate_template_structure(
    notebook_path: Path,
    document: Mapping[str, Any],
    violations: list[NotebookViolation],
) -> None:
    """Require ordered Markdown scaffolding and blank template placeholders."""

    cells = document["cells"]
    for index, (label, marker, expects_blank_code) in enumerate(_TEMPLATE_STRUCTURE):
        if index >= len(cells):
            violations.append(
                NotebookViolation(
                    path=notebook_path,
                    rule_id=NotebookRuleId.INVALID_SECTION_ORDER,
                    location=f"cells[{index}]",
                    message=f"template is missing the required {label} cell at this position",
                )
            )
            continue
        cell = cells[index]
        location = f"cells[{index}]"
        if not isinstance(cell, Mapping):
            violations.append(
                NotebookViolation(
                    path=notebook_path,
                    rule_id=NotebookRuleId.INVALID_SECTION_ORDER,
                    location=location,
                    message=f"template {label} must be a notebook cell object",
                )
            )
            continue
        if expects_blank_code:
            if cell.get("cell_type") != "code" or _cell_source(cell).strip():
                violations.append(
                    NotebookViolation(
                        path=notebook_path,
                        rule_id=NotebookRuleId.INVALID_SECTION_ORDER,
                        location=location,
                        message=f"template {label} must be an intentionally empty code cell",
                    )
                )
            continue
        source = _cell_source(cell)
        if cell.get("cell_type") != "markdown" or not _matches_template_heading(source, marker):
            violations.append(
                NotebookViolation(
                    path=notebook_path,
                    rule_id=NotebookRuleId.INVALID_SECTION_ORDER,
                    location=location,
                    message=f"template {label} is missing or out of order",
                )
            )

    for index, cell in enumerate(cells):
        if isinstance(cell, Mapping) and cell.get("cell_type") == "code" and _cell_source(cell).strip():
            violations.append(
                NotebookViolation(
                    path=notebook_path,
                    rule_id=NotebookRuleId.INVALID_SECTION_ORDER,
                    location=f"cells[{index}].source",
                    message="template code cells must be intentionally empty and cannot contain executable actions",
                )
            )


def _matches_template_heading(source: str, marker: str) -> bool:
    """Match a required Markdown heading without changing authored text."""

    normalized = source.lstrip().lower()
    if marker == "# ":
        return normalized.startswith("# ") and "learning objective" in normalized
    return normalized.startswith(marker)


def _cell_source(cell: Mapping[str, Any]) -> str:
    """Return a cell's source without assuming nbformat's in-memory shape."""

    source = cell.get("source", "")
    if isinstance(source, str):
        return source
    if isinstance(source, list) and all(isinstance(line, str) for line in source):
        return "".join(source)
    return ""


_TOKEN_MARKER = re.compile(
    r"(?:\b(?:sk|rk|pk)[_-][A-Za-z0-9_-]{16,}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b|"
    r"\bAKIA[0-9A-Z]{16}\b|\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.)"
)
_PRIVATE_KEY_MARKER = re.compile(
    r"-" * 5 + r"BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
)
_HOME_DIRECTORY_PATH = re.compile(r"(?:^|[\"'\s])(?:/Users/|/home/|\\\\Users\\\\)")
_CREDENTIAL_ENV_READ = re.compile(
    r"(?:os\.)?(?:environ(?:\.get)?|getenv)\s*(?:\[|\()\s*[\"']"
    r"[^\"']*(?:api[_-]?key|token|secret|password|credential)[^\"']*[\"']",
    re.IGNORECASE,
)
_CREDENTIAL_PROMPT = re.compile(
    r"(?:getpass(?:\.getpass)?|input)\s*\([^\n]*(?:api[_ -]?key|token|secret|password|credential)",
    re.IGNORECASE,
)
_PASTE_CREDENTIAL = re.compile(
    r"(?:paste|enter|provide)\s+(?:your\s+)?(?:api[_ -]?key|token|secret|password|credential)",
    re.IGNORECASE,
)
_NETWORK_USE = re.compile(
    r"(?:^|\n)\s*(?:import|from)\s+(?:requests|httpx|aiohttp|urllib|socket|websocket|"
    r"http\.client)\b|(?:requests|httpx|aiohttp|urllib|socket|websocket)\.\w+\s*\(|"
    r"\b(?:https?|wss?)://",
    re.IGNORECASE,
)
_SHELL_USE = re.compile(
    r"(?:^|\n)\s*(?:!|%{1,2}(?:bash|sh|system))|\b(?:os\.(?:system|popen)|"
    r"pty\.spawn)\s*\(",
    re.IGNORECASE,
)
_RUNTIME_PACKAGE_MANAGEMENT = re.compile(
    r"(?:^|\n)\s*(?:!|%)?\s*(?:pip|conda|mamba)\s+install\b|\b(?:python\s+-m\s+pip|"
    r"uv\s+pip|poetry)\s+(?:install|add)\b|\bsys\.path\s*(?:\.|\[)",
    re.IGNORECASE,
)
_SUBPROCESS_CALL = re.compile(
    r"\bsubprocess\.(?:run|Popen|call|check_call|check_output)\s*\("
)
_CATALOG_HEADERS = (
    "Filename",
    "Title",
    "Purpose",
    "Public API",
    "Expected runtime",
    "Local subprocess",
)


def _validate_safety_policy(
    notebook_path: Path,
    document: Mapping[str, Any],
    metadata: NotebookMetadata | None,
    repository_root: Path,
    violations: list[NotebookViolation],
) -> None:
    """Reject persisted notebook state and source that violates Safety_Policy."""

    cells = document.get("cells", [])
    if not isinstance(cells, list):
        return
    metadata_value = document.get("metadata", {})
    if _contains_widget_state(metadata_value):
        _safety_violation(
            notebook_path,
            "metadata",
            "persisted transient widget state is prohibited",
            violations,
        )

    text_values: list[tuple[str, str]] = []
    for location, value in _walk_strings(metadata_value, "metadata"):
        text_values.append((location, value))
    code_sources: list[tuple[str, str]] = []
    for index, cell in enumerate(cells):
        if not isinstance(cell, Mapping):
            continue
        cell_location = f"cells[{index}]"
        if cell.get("execution_count") is not None:
            _state_violation(
                notebook_path,
                f"{cell_location}.execution_count",
                "saved execution counts are prohibited",
                violations,
            )
        outputs = cell.get("outputs")
        if isinstance(outputs, list) and outputs:
            _state_violation(
                notebook_path,
                f"{cell_location}.outputs",
                "saved cell outputs are prohibited",
                violations,
            )
        attachments = cell.get("attachments")
        if isinstance(attachments, Mapping) and attachments:
            _state_violation(
                notebook_path,
                f"{cell_location}.attachments",
                "cell attachments and embedded binary data are prohibited",
                violations,
            )
        cell_metadata = cell.get("metadata", {})
        if _contains_widget_state(cell_metadata):
            _safety_violation(
                notebook_path,
                f"{cell_location}.metadata",
                "persisted transient widget state is prohibited",
                violations,
            )
        for location, value in _walk_strings(cell, cell_location):
            if not location.startswith(f"{cell_location}.outputs"):
                text_values.append((location, value))
        if cell.get("cell_type") == "code":
            code_sources.append((f"{cell_location}.source", _cell_source(cell)))

    for location, value in text_values:
        if _TOKEN_MARKER.search(value) or _PRIVATE_KEY_MARKER.search(value):
            _safety_violation(
                notebook_path,
                location,
                "secret-like content or a private-key marker is prohibited",
                violations,
            )
        if _HOME_DIRECTORY_PATH.search(value):
            _safety_violation(
                notebook_path,
                location,
                "machine-specific absolute home-directory paths are prohibited",
                violations,
            )

    for location, source in code_sources:
        if _CREDENTIAL_ENV_READ.search(source):
            _safety_violation(
                notebook_path,
                location,
                "credential environment reads are prohibited",
                violations,
            )
        if _CREDENTIAL_PROMPT.search(source) or _PASTE_CREDENTIAL.search(source):
            _safety_violation(
                notebook_path,
                location,
                "credential prompts and requests to paste credentials are prohibited",
                violations,
            )
        if _NETWORK_USE.search(source):
            _safety_violation(
                notebook_path,
                location,
                "network-client imports, calls, and network URLs are prohibited",
                violations,
            )
        if _SHELL_USE.search(source):
            _safety_violation(
                notebook_path,
                location,
                "shell invocation is prohibited",
                violations,
            )
        if _RUNTIME_PACKAGE_MANAGEMENT.search(source):
            _safety_violation(
                notebook_path,
                location,
                "runtime package management and sys.path mutation are prohibited",
                violations,
            )

    subprocess_sources = [item for item in code_sources if _SUBPROCESS_CALL.search(item[1])]
    if subprocess_sources:
        if metadata is None or not metadata.uses_subprocess:
            for location, _ in subprocess_sources:
                _safety_violation(
                    notebook_path,
                    location,
                    "subprocess use requires secureprotocol_demo.uses_subprocess to be true",
                    violations,
                )
        else:
            _validate_local_fixture_subprocesses(
                notebook_path,
                subprocess_sources,
                metadata,
                repository_root,
                violations,
            )


def _walk_strings(value: Any, location: str) -> Iterator[tuple[str, str]]:
    """Yield strings from notebook JSON with precise, content-free locations."""

    if isinstance(value, str):
        yield location, value
    elif isinstance(value, Mapping):
        for key, nested in value.items():
            if isinstance(key, str):
                yield from _walk_strings(nested, f"{location}.{key}")
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            yield from _walk_strings(nested, f"{location}[{index}]")


def _contains_widget_state(value: Any) -> bool:
    """Return whether JSON metadata retains a transient widget-state field."""

    if isinstance(value, Mapping):
        for key, nested in value.items():
            if isinstance(key, str) and "widget" in key.casefold():
                return True
            if _contains_widget_state(nested):
                return True
    elif isinstance(value, list):
        return any(_contains_widget_state(item) for item in value)
    return False


def _state_violation(
    path: Path,
    location: str,
    message: str,
    violations: list[NotebookViolation],
) -> None:
    violations.append(
        NotebookViolation(
            path=path,
            rule_id=NotebookRuleId.SAVED_EXECUTION_STATE,
            location=location,
            message=message,
        )
    )


def _safety_violation(
    path: Path,
    location: str,
    message: str,
    violations: list[NotebookViolation],
) -> None:
    violations.append(
        NotebookViolation(
            path=path,
            rule_id=NotebookRuleId.SAFETY_POLICY,
            location=location,
            message=message,
        )
    )


def _validate_local_fixture_subprocesses(
    notebook_path: Path,
    code_sources: Sequence[tuple[str, str]],
    metadata: NotebookMetadata,
    repository_root: Path,
    violations: list[NotebookViolation],
) -> None:
    """Allow only documented bounded local-fixture subprocess calls."""

    source = "\n".join(value for _, value in code_sources)
    locations = [location for location, _ in code_sources]
    location = locations[0]
    calls = _subprocess_calls(source)
    if not calls:
        _safety_violation(
            notebook_path,
            location,
            "subprocess calls must be statically parseable explicit API calls",
            violations,
        )
        return
    if not _references_repository_fixture(source, repository_root):
        _safety_violation(
            notebook_path,
            location,
            "local subprocesses must reference a checked-in notebooks/fixtures resource",
            violations,
        )
    if not re.search(r"\b(?:TemporaryDirectory|mkdtemp)\s*\(", source):
        _safety_violation(
            notebook_path,
            location,
            "local subprocesses require an isolated temporary working directory",
            violations,
        )
    if not re.search(r"\btry\s*:", source) or not re.search(r"\bfinally\s*:", source):
        _safety_violation(
            notebook_path,
            location,
            "local subprocesses require try/finally cleanup",
            violations,
        )
    if not re.search(r"\.(?:terminate|kill|wait)\s*\(", source):
        _safety_violation(
            notebook_path,
            location,
            "local subprocesses require an explicit fixture teardown path",
            violations,
        )

    for call in calls:
        if not _has_literal_argument_vector(call):
            _safety_violation(
                notebook_path,
                location,
                "local subprocesses require an explicit list or tuple argument vector",
                violations,
            )
        keywords = {keyword.arg: keyword.value for keyword in call.keywords if keyword.arg}
        shell = keywords.get("shell")
        if shell is not None and not (
            isinstance(shell, ast.Constant) and shell.value is False
        ):
            _safety_violation(
                notebook_path,
                location,
                "local subprocesses must not enable shell execution",
                violations,
            )
        if "cwd" not in keywords or isinstance(keywords["cwd"], ast.Constant) and keywords["cwd"].value is None:
            _safety_violation(
                notebook_path,
                location,
                "local subprocesses require cwd to be the temporary working directory",
                violations,
            )
        timeout = keywords.get("timeout")
        if not _is_bounded_timeout(timeout, metadata.expected_runtime_seconds):
            _safety_violation(
                notebook_path,
                location,
                "local subprocesses require a numeric timeout within the declared runtime bound",
                violations,
            )


def _subprocess_calls(source: str) -> tuple[ast.Call, ...]:
    """Return direct subprocess calls without executing or importing notebook code."""

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ()
    calls: list[ast.Call] = []
    allowed = {"run", "Popen", "call", "check_call", "check_output"}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "subprocess"
            and node.func.attr in allowed
        ):
            calls.append(node)
    return tuple(calls)


def _has_literal_argument_vector(call: ast.Call) -> bool:
    """Require the first subprocess argument to be a literal command vector."""

    if not call.args:
        return False
    command = call.args[0]
    return isinstance(command, (ast.List, ast.Tuple))


def _is_bounded_timeout(value: ast.expr | None, expected_runtime_seconds: int) -> bool:
    """Return whether a literal subprocess timeout is positive and collection-bounded."""

    if not isinstance(value, ast.Constant) or type(value.value) not in (int, float):
        return False
    return 0 < value.value <= min(expected_runtime_seconds, 120)


def _references_repository_fixture(source: str, repository_root: Path) -> bool:
    """Require an existing checked-in fixture reference without resolving user paths."""

    fixture_root = repository_root / "notebooks" / "fixtures"
    if not fixture_root.is_dir():
        return False
    return bool(
        re.search(r"(?:notebooks[\\/]+fixtures|Path\([^\n]*['\"]fixtures['\"])", source)
    )


def _validate_catalog(
    repository_root: Path,
    metadata_by_path: Mapping[Path, NotebookMetadata],
    violations: list[NotebookViolation],
) -> None:
    """Check the guide Catalog is an exact, safe reflection of runnable metadata."""

    guide_path = repository_root / "notebooks" / "README.md"
    entries = _read_catalog_entries(guide_path, violations)
    runnable = {
        path.name: metadata
        for path, metadata in metadata_by_path.items()
        if metadata.status is NotebookStatus.RUNNABLE
    }
    eligible = {
        path.name
        for path, metadata in metadata_by_path.items()
        if metadata.status is NotebookStatus.RUNNABLE
        and not any(violation.path == path for violation in violations)
    }
    for filename, entry in entries.items():
        metadata = runnable.get(filename)
        if metadata is None:
            _catalog_violation(
                guide_path,
                f"Catalog entry {filename!r} does not represent a tracked runnable notebook",
                violations,
            )
            continue
        if filename not in eligible:
            _catalog_violation(
                guide_path,
                f"Catalog entry {filename!r} represents a notebook that fails static validation",
                violations,
            )
        expected = (
            metadata.title,
            metadata.summary,
            tuple(metadata.public_api),
            metadata.expected_runtime_seconds,
            "yes" if metadata.uses_subprocess else "no",
        )
        if entry != expected:
            _catalog_violation(
                guide_path,
                f"Catalog entry {filename!r} must match its metadata title, purpose, public API, runtime, and subprocess indicator",
                violations,
            )
    for filename in runnable:
        if filename not in entries:
            _catalog_violation(
                guide_path,
                f"Catalog is missing the runnable notebook entry for {filename!r}",
                violations,
            )


def _read_catalog_entries(
    guide_path: Path, violations: list[NotebookViolation]
) -> dict[str, tuple[str, str, tuple[str, ...], int | None, str]]:
    """Parse Catalog rows while keeping untrusted cell values out of diagnostics."""

    try:
        lines = guide_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        _catalog_violation(guide_path, "notebooks/README.md must be readable", violations)
        return {}
    header_index: int | None = None
    for index, line in enumerate(lines):
        if _markdown_row(line) == list(_CATALOG_HEADERS):
            header_index = index
            break
    if header_index is None:
        _catalog_violation(guide_path, "Catalog table with the required columns is missing", violations)
        return {}
    entries: dict[str, tuple[str, str, tuple[str, ...], int | None, str]] = {}
    for line in lines[header_index + 2 :]:
        if not line.startswith("|"):
            break
        columns = _markdown_row(line)
        if len(columns) != len(_CATALOG_HEADERS):
            _catalog_violation(guide_path, "Catalog rows must contain six columns", violations)
            continue
        filename, title, purpose, api_text, runtime_text, subprocess_text = columns
        if filename.startswith("_No runnable notebooks"):
            continue
        api = tuple(part.strip().strip("`") for part in api_text.split(",") if part.strip())
        runtime_match = re.fullmatch(r"(\d+)\s+seconds", runtime_text)
        subprocess = subprocess_text.casefold()
        if runtime_match is None or subprocess not in {"yes", "no"}:
            _catalog_violation(
                guide_path,
                "Catalog runtime must be '<integer> seconds' and subprocess must be 'yes' or 'no'",
                violations,
            )
            continue
        if filename in entries:
            _catalog_violation(guide_path, "Catalog filenames must be unique", violations)
            continue
        entries[filename] = (title, purpose, api, int(runtime_match.group(1)), subprocess)
    return entries


def _markdown_row(line: str) -> list[str]:
    """Split a simple markdown table row without interpreting its contents."""

    return [column.strip() for column in line.strip().strip("|").split("|")]


def _catalog_violation(
    path: Path, message: str, violations: list[NotebookViolation]
) -> None:
    violations.append(
        NotebookViolation(
            path=path,
            rule_id=NotebookRuleId.CATALOG_INCONSISTENCY,
            location="Catalog",
            message=message,
        )
    )


def _validate_distribution_exclusions(
    repository_root: Path, violations: list[NotebookViolation]
) -> None:
    """Require wheel and source builds to exclude notebooks and checkpoints."""

    configuration_path = repository_root / "pyproject.toml"
    try:
        configuration = tomllib.loads(configuration_path.read_text(encoding="utf-8"))
        targets = configuration["tool"]["hatch"]["build"]["targets"]
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, KeyError, TypeError):
        _distribution_violation(
            configuration_path,
            "Hatch build configuration with wheel and sdist exclusions is required",
            violations,
        )
        return
    for target in ("wheel", "sdist"):
        target_configuration = targets.get(target)
        exclude = target_configuration.get("exclude") if isinstance(target_configuration, Mapping) else None
        if not isinstance(exclude, list) or not all(isinstance(value, str) for value in exclude):
            _distribution_violation(
                configuration_path,
                f"Hatch {target} build configuration must declare exclusion patterns",
                violations,
            )
            continue
        normalized = tuple(value.replace("\\\\", "/") for value in exclude)
        if not any("notebooks" in value and ".ipynb_checkpoints" not in value for value in normalized):
            _distribution_violation(
                configuration_path,
                f"Hatch {target} build must exclude Demo_Notebooks",
                violations,
            )
        if not any(".ipynb_checkpoints" in value for value in normalized):
            _distribution_violation(
                configuration_path,
                f"Hatch {target} build must exclude Jupyter checkpoint directories",
                violations,
            )


def _distribution_violation(
    path: Path, message: str, violations: list[NotebookViolation]
) -> None:
    violations.append(
        NotebookViolation(
            path=path,
            rule_id=NotebookRuleId.DISTRIBUTION_EXCLUSION,
            location="build configuration",
            message=message,
        )
    )


def normalize_notebook(notebook_path: str | Path) -> None:
    """Clear persisted execution state from one valid nbformat 4 notebook.

    The source file is replaced only after parsing and validation succeed and a
    complete canonical document has been durably written to a sibling temporary
    file. Invalid or unreadable input therefore remains untouched.
    """

    path = Path(notebook_path).resolve()
    try:
        original = path.read_bytes()
        source = original.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise NotebookNormalizationError(
            "notebook must be readable UTF-8 nbformat JSON"
        ) from exc

    try:
        import nbformat
        from nbformat.reader import NotJSONError
        from nbformat.validator import NotebookValidationError
    except ImportError as exc:
        raise NotebookNormalizationError(
            "nbformat is required for notebook normalization; install the notebook optional dependency group"
        ) from exc

    try:
        document = nbformat.reads(source, as_version=nbformat.NO_CONVERT)
        if not isinstance(document, Mapping) or document.get("nbformat") != 4:
            raise NotebookNormalizationError("notebook nbformat must equal 4")
        nbformat.validate(document, version=4)
    except NotebookNormalizationError:
        raise
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        NotJSONError,
        nbformat.NBFormatError,
        NotebookValidationError,
        ValueError,
    ) as exc:
        raise NotebookNormalizationError(
            "notebook must be valid nbformat 4 JSON"
        ) from exc

    _clear_execution_derived_state(document)
    try:
        canonical = nbformat.writes(document, version=4)
    except (nbformat.NBFormatError, NotebookValidationError, ValueError) as exc:
        raise NotebookNormalizationError(
            "notebook could not be serialized as valid nbformat 4 JSON"
        ) from exc
    _atomic_write_notebook(path, original, canonical)


def _clear_execution_derived_state(document: Mapping[str, Any]) -> None:
    """Remove only persisted runtime state while preserving authored content."""

    metadata = document.get("metadata")
    if isinstance(metadata, Mapping):
        _remove_widget_state(metadata)

    cells = document.get("cells")
    if not isinstance(cells, list):
        return
    for cell in cells:
        if not isinstance(cell, Mapping):
            continue
        cell.pop("execution_count", None)
        cell.pop("outputs", None)
        cell.pop("attachments", None)
        if cell.get("cell_type") == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cell_metadata = cell.get("metadata")
        if isinstance(cell_metadata, Mapping):
            _remove_widget_state(cell_metadata)


def _remove_widget_state(value: Mapping[str, Any]) -> None:
    """Remove transient widget metadata recursively without touching sources."""

    for key in tuple(value):
        if isinstance(key, str) and "widget" in key.casefold():
            del value[key]
            continue
        nested = value[key]
        if isinstance(nested, Mapping):
            _remove_widget_state(nested)
        elif isinstance(nested, list):
            for item in nested:
                if isinstance(item, Mapping):
                    _remove_widget_state(item)


def _atomic_write_notebook(path: Path, original: bytes, canonical: str) -> None:
    """Replace a notebook only after its complete canonical form is durable."""

    try:
        mode = stat.S_IMODE(path.stat().st_mode)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(canonical)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.chmod(temporary_path, mode)
        if path.read_bytes() != original:
            raise NotebookNormalizationError(
                "notebook changed while it was being normalized; refusing to overwrite it"
            )
        os.replace(temporary_path, path)
        _fsync_directory(path.parent)
    except NotebookNormalizationError:
        raise
    except OSError as exc:
        raise NotebookNormalizationError("notebook could not be safely rewritten") from exc
    finally:
        if "temporary_path" in locals():
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def _fsync_directory(directory: Path) -> None:
    """Persist the replacement directory entry where the platform supports it."""

    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def main(argv: Sequence[str] | None = None) -> int:
    """Run static validation, isolated execution, or safe normalization."""

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate_parser = commands.add_parser("validate", help="validate tracked notebooks")
    validate_parser.add_argument("--repository-root", required=True, metavar="REPOSITORY_ROOT")
    execute_parser = commands.add_parser(
        "execute", help="run statically valid runnable notebooks in isolation"
    )
    execute_parser.add_argument("--repository-root", required=True, metavar="REPOSITORY_ROOT")
    execute_parser.add_argument(
        "--timeout-seconds",
        type=float,
        metavar="SECONDS",
        help="optional additional execution limit; each notebook remains capped by metadata and 120 seconds",
    )
    normalize_parser = commands.add_parser("normalize", help="clear saved notebook state")
    normalize_parser.add_argument("notebook_path", metavar="NOTEBOOK_PATH")

    command_arguments = tuple(argv) if argv is not None else None
    if command_arguments and command_arguments[0] not in {"validate", "execute", "normalize", "-h", "--help"}:
        command_arguments = ("validate", "--repository-root", *command_arguments)
    arguments = parser.parse_args(command_arguments)

    if arguments.command == "normalize":
        try:
            normalize_notebook(arguments.notebook_path)
        except NotebookNormalizationError as exc:
            parser.exit(1, f"normalization failed: {exc}\n")
        return 0

    root = Path(arguments.repository_root).resolve()
    if arguments.command == "execute":
        try:
            report = execute_runnable_notebooks(
                root, timeout_seconds=arguments.timeout_seconds
            )
        except ValueError as exc:
            parser.exit(2, f"execution failed: {exc}\n")
    else:
        report = validate_static(root)
    print(report.to_json(repository_root=root))
    return 0 if report.is_valid else 1


class _GitIndexError(RuntimeError):
    """Internal, user-reportable Git index discovery error."""

    def __init__(self, rule_id: NotebookRuleId, message: str) -> None:
        super().__init__(message)
        self.rule_id = rule_id


def _tracked_notebook_paths(repository_root: Path) -> tuple[Path, ...]:
    """Return tracked ``notebooks/**/*.ipynb`` paths from a Git index v2/v3."""

    index_path = _git_index_path(repository_root)
    try:
        index = index_path.read_bytes()
    except OSError as exc:
        raise _GitIndexError(
            NotebookRuleId.GIT_INDEX_UNAVAILABLE,
            "Git index is unavailable; validate from a Git working tree",
        ) from exc

    tracked_paths = _parse_git_index_paths(index)
    notebooks: list[Path] = []
    for raw_path in tracked_paths:
        candidate = PurePosixPath(raw_path)
        if (
            len(candidate.parts) >= 2
            and candidate.parts[0] == "notebooks"
            and candidate.suffix == ".ipynb"
        ):
            notebooks.append(repository_root.joinpath(*candidate.parts))
    return tuple(sorted(notebooks))


def _git_index_path(repository_root: Path) -> Path:
    """Resolve a repository-local Git directory without invoking Git."""

    dot_git = repository_root / ".git"
    if dot_git.is_dir():
        return dot_git / "index"
    if not dot_git.is_file():
        raise _GitIndexError(
            NotebookRuleId.GIT_INDEX_UNAVAILABLE,
            "Git metadata is unavailable; validate from a Git working tree",
        )
    try:
        reference = dot_git.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise _GitIndexError(
            NotebookRuleId.GIT_INDEX_UNAVAILABLE,
            "Git metadata cannot be read",
        ) from exc
    prefix = "gitdir: "
    if not reference.startswith(prefix):
        raise _GitIndexError(
            NotebookRuleId.GIT_INDEX_UNAVAILABLE,
            "Git metadata does not identify a working-tree index",
        )
    git_dir = Path(reference[len(prefix) :])
    if not git_dir.is_absolute():
        git_dir = dot_git.parent / git_dir
    return git_dir / "index"


def _parse_git_index_paths(index: bytes) -> tuple[str, ...]:
    """Parse path names from Git index versions 2 and 3 without processes."""

    if len(index) < 12 or index[:4] != b"DIRC":
        raise _GitIndexError(NotebookRuleId.GIT_INDEX_UNAVAILABLE, "Git index is invalid")
    version, entry_count = struct.unpack(">II", index[4:12])
    if version not in (2, 3):
        raise _GitIndexError(
            NotebookRuleId.GIT_INDEX_UNSUPPORTED,
            f"Git index version {version} is unsupported; use index version 2 or 3",
        )

    offset = 12
    paths: list[str] = []
    for _ in range(entry_count):
        entry_start = offset
        fixed_size = 62
        if offset + fixed_size > len(index):
            raise _GitIndexError(NotebookRuleId.GIT_INDEX_UNAVAILABLE, "Git index is truncated")
        flags = struct.unpack(">H", index[offset + 60 : offset + 62])[0]
        offset += fixed_size
        if flags & 0x4000:
            if offset + 2 > len(index):
                raise _GitIndexError(NotebookRuleId.GIT_INDEX_UNAVAILABLE, "Git index is truncated")
            offset += 2
        terminator = index.find(b"\x00", offset)
        if terminator < 0:
            raise _GitIndexError(NotebookRuleId.GIT_INDEX_UNAVAILABLE, "Git index is truncated")
        try:
            path = index[offset:terminator].decode("utf-8", errors="surrogateescape")
        except UnicodeDecodeError as exc:  # pragma: no cover - surrogateescape is total.
            raise _GitIndexError(NotebookRuleId.GIT_INDEX_UNAVAILABLE, "Git index path is invalid") from exc
        paths.append(path)
        offset = ((terminator + 1 - entry_start + 7) // 8) * 8 + entry_start
        if offset > len(index):
            raise _GitIndexError(NotebookRuleId.GIT_INDEX_UNAVAILABLE, "Git index is truncated")
    return tuple(paths)


__all__ = [
    "ExecutionResult",
    "ExecutionStatus",
    "execute_runnable_notebooks",
    "NotebookMetadata",
    "NotebookNormalizationError",
    "NotebookRuleId",
    "NotebookStatus",
    "NotebookViolation",
    "ValidationReport",
    "main",
    "normalize_notebook",
    "validate_static",
]


if __name__ == "__main__":  # pragma: no cover - exercised by command users.
    raise SystemExit(main())
