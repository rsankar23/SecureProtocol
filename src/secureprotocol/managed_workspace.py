"""Race-safe staging, commit, rollback, and recovery for managed workspaces.

Filesystem commits are deliberately conservative.  The adapter only operates
when descriptor-relative, no-follow operations are available.  It keeps the
original files in a private backup directory until every replacement succeeds,
and leaves an integrity-protected recovery record behind if an interrupted
commit cannot be restored automatically.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
import errno
from enum import StrEnum
import hashlib
import json
import os
from os import PathLike
from pathlib import Path, PureWindowsPath
import shutil
import stat
import tempfile
from typing import Any

from .errors import PolicyDeniedError, TransactionStateError
from .journal import TransactionJournal

_MANIFEST_NAME = ".secureprotocol-manifest.json"
_RECOVERY_NAME = ".secureprotocol-workspace-recovery.json"
_BACKUP_DIRECTORY = ".secureprotocol-backups"
_DIRECTORY_MODE = 0o700
_FILE_MODE = 0o600


class WorkspaceContainmentError(PolicyDeniedError):
    """A requested path is unsafe for the managed workspace."""


class WorkspaceManifestError(TransactionStateError):
    """The private staging manifest or its staged data no longer matches."""


class WorkspaceConflictError(TransactionStateError):
    """The target changed after staging and cannot safely be overwritten."""


class WorkspaceCommitError(TransactionStateError):
    """A commit failed; backups were restored when that could be proven safe."""


class WorkspacePrimitiveUnavailableError(PolicyDeniedError):
    """The host cannot provide the primitives required for a safe commit."""


class WorkspaceChangeKind(StrEnum):
    """The staged filesystem operation represented by a manifest entry."""

    CREATE = "create"
    MODIFY = "modify"
    DELETE = "delete"


@dataclass(frozen=True, slots=True)
class WorkspaceFileIdentity:
    """Stable, non-content identity and digest for one regular file."""

    device: int
    inode: int
    mode: int
    size: int
    modified_ns: int
    digest: str


@dataclass(frozen=True, slots=True)
class WorkspaceManifestEntry:
    """One contained change and the target identity observed while staging."""

    path: str
    change: WorkspaceChangeKind
    original: WorkspaceFileIdentity | None
    staged: WorkspaceFileIdentity | None


@dataclass(frozen=True, slots=True)
class WorkspaceManifest:
    """Immutable description of staged data and its integrity digest."""

    transaction_id: str
    workspace: WorkspaceFileIdentity
    entries: tuple[WorkspaceManifestEntry, ...]
    integrity_digest: str


class ManagedWorkspaceAdapter:
    """Create current-user-only staging areas for one target workspace.

    The supplied workspace is an application-owned target root.  Callers can
    only stage relative file paths below that root.  Source links, hard links,
    and nested mount points are rejected before any staging data is written.
    """

    def __init__(
        self,
        workspace: str | PathLike[str],
        *,
        staging_parent: str | PathLike[str] | None = None,
        journal: TransactionJournal | None = None,
        commit_injector: Callable[[str], None] | None = None,
    ) -> None:
        if journal is not None and not isinstance(journal, TransactionJournal):
            raise TypeError("journal must be a TransactionJournal when supplied")
        if commit_injector is not None and not callable(commit_injector):
            raise TypeError("commit_injector must be callable when supplied")
        self._workspace = _validate_workspace_root(workspace)
        parent = self._workspace.parent if staging_parent is None else _validate_staging_parent(staging_parent)
        self._staging_parent = parent
        self._journal = journal
        self._commit_injector = commit_injector
        self._transactions: dict[str, ManagedWorkspaceTransaction] = {}
        self._lock = asyncio.Lock()

    @property
    def workspace(self) -> Path:
        """Return the configured target workspace root."""

        return self._workspace

    async def begin(self, transaction_id: str) -> "ManagedWorkspaceTransaction":
        """Create one private staging directory for ``transaction_id``."""

        _transaction_identifier(transaction_id)
        async with self._lock:
            if transaction_id in self._transactions:
                raise TransactionStateError("managed workspace transaction_id is already active")
            staging_path = await asyncio.to_thread(
                _create_staging_directory, self._staging_parent, transaction_id
            )
            transaction = await asyncio.to_thread(
                ManagedWorkspaceTransaction, self, transaction_id, staging_path
            )
            self._transactions[transaction_id] = transaction
            return transaction

    def transaction(self, transaction_id: str) -> "ManagedWorkspaceTransaction":
        """Return an async context that creates and then cleans up staging."""

        _transaction_identifier(transaction_id)
        return ManagedWorkspaceTransaction(self, transaction_id, None)

    async def close(self) -> None:
        """Discard all active staging directories owned by this adapter."""

        async with self._lock:
            transactions = tuple(self._transactions.values())
            self._transactions.clear()
            for transaction in transactions:
                transaction._active = False
        await asyncio.gather(
            *(
                asyncio.to_thread(_remove_staging_directory, transaction._staging_path)
                for transaction in transactions
                if not transaction._recovery_required
            )
        )

    async def _begin_context(self, transaction: "ManagedWorkspaceTransaction") -> None:
        async with self._lock:
            if transaction._active:
                return
            if transaction.transaction_id in self._transactions:
                raise TransactionStateError("managed workspace transaction_id is already active")
            transaction._staging_path = await asyncio.to_thread(
                _create_staging_directory, self._staging_parent, transaction.transaction_id
            )
            transaction._active = True
            try:
                await asyncio.to_thread(transaction._initialize_manifest)
            except BaseException:
                transaction._active = False
                await asyncio.to_thread(_remove_staging_directory, transaction._staging_path)
                transaction._staging_path = None
                raise
            self._transactions[transaction.transaction_id] = transaction

    async def _commit(self, transaction: "ManagedWorkspaceTransaction") -> None:
        """Apply one verified manifest and retain backups until it is complete."""

        async with transaction._operation_lock:
            self._verify_owner(transaction)
            manifest = transaction.manifest
            assert transaction._staging_path is not None
            try:
                await asyncio.to_thread(
                    _commit_manifest,
                    self._workspace,
                    transaction._staging_path,
                    manifest,
                    self._commit_injector,
                )
            except WorkspaceConflictError as exc:
                await self._record_conflict(transaction.transaction_id, str(exc))
                if _recovery_needs_attention(transaction._staging_path):
                    transaction._recovery_required = True
                raise
            except WorkspaceCommitError:
                # The synchronous worker restores every verified partial change
                # before raising this error.  Discard the now-unusable staging
                # directory only when no retained backup needs recovery.
                if _recovery_needs_attention(transaction._staging_path):
                    transaction._recovery_required = True
                    raise
                await asyncio.to_thread(_remove_staging_directory, transaction._staging_path)
                await self._deactivate(transaction)
                raise
            await asyncio.to_thread(_remove_staging_directory, transaction._staging_path)
            await self._deactivate(transaction)

    async def recover(self) -> tuple[str, ...]:
        """Restore interrupted commits from retained private backups.

        Recovery only acts on staging directories that carry the private
        recovery record.  A changed target is left untouched and reported as a
        durable conflict instead of being overwritten.
        """

        _require_commit_primitives()
        restored: list[str] = []
        for staging_path in self._staging_parent.glob(".secureprotocol-*"):
            if not staging_path.is_dir() or staging_path.is_symlink():
                continue
            recovery_path = staging_path / _RECOVERY_NAME
            if not recovery_path.exists():
                continue
            transaction_id = await asyncio.to_thread(
                _recover_interrupted_commit, self._workspace, staging_path
            )
            restored.append(transaction_id)
            _remove_staging_directory(staging_path)
        return tuple(restored)

    async def _record_conflict(self, transaction_id: str, reason_code: str) -> None:
        if self._journal is not None:
            await self._journal.create_workspace_conflict_case(
                case_id=f"workspace_conflict:{transaction_id}",
                transaction_id=transaction_id,
                reason_code=reason_code,
            )

    def _verify_owner(self, transaction: "ManagedWorkspaceTransaction") -> None:
        if transaction._adapter is not self:
            raise TransactionStateError("managed workspace transaction belongs to another adapter")
        if not transaction._active or self._transactions.get(transaction.transaction_id) is not transaction:
            raise TransactionStateError("managed workspace transaction is not active")

    async def _deactivate(self, transaction: "ManagedWorkspaceTransaction") -> None:
        async with self._lock:
            if self._transactions.get(transaction.transaction_id) is not transaction:
                raise TransactionStateError("managed workspace transaction is not active")
            self._transactions.pop(transaction.transaction_id)
            transaction._active = False


class ManagedWorkspaceTransaction:
    """A private staging directory and integrity-protected change manifest."""

    def __init__(
        self,
        adapter: ManagedWorkspaceAdapter,
        transaction_id: str,
        staging_path: Path | None,
    ) -> None:
        self._adapter = adapter
        self.transaction_id = transaction_id
        self._staging_path = staging_path
        self._active = staging_path is not None
        self._operation_lock = asyncio.Lock()
        self._recovery_required = False
        self._entries: dict[str, WorkspaceManifestEntry] = {}
        self._manifest: WorkspaceManifest | None = None
        if staging_path is not None:
            self._initialize_manifest()

    @property
    def active(self) -> bool:
        """Whether the transaction still owns its private staging directory."""

        return self._active

    @property
    def staging_path(self) -> Path:
        """Return the private staging directory for diagnostics and trusted commit code."""

        self._require_active()
        assert self._staging_path is not None
        return self._staging_path

    @property
    def manifest(self) -> WorkspaceManifest:
        """Return the immutable manifest snapshot after verifying its integrity."""

        self._require_active()
        self._verify_manifest()
        assert self._manifest is not None
        return self._manifest

    async def __aenter__(self) -> "ManagedWorkspaceTransaction":
        if not self._active:
            await self._adapter._begin_context(self)
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        if self._active:
            await self.rollback()
        return False

    async def stage_create(self, path: str | PathLike[str], content: bytes) -> None:
        """Stage creation of one previously absent regular file."""

        await self._stage(path, content, WorkspaceChangeKind.CREATE)

    async def stage_modify(self, path: str | PathLike[str], content: bytes) -> None:
        """Stage replacement content for one existing regular file."""

        await self._stage(path, content, WorkspaceChangeKind.MODIFY)

    async def stage_delete(self, path: str | PathLike[str]) -> None:
        """Stage deletion of one existing regular file."""

        async with self._operation_lock:
            self._require_active()
            relative = _validate_relative_path(path)
            original = await asyncio.to_thread(
                self._inspect_target, relative, require_exists=True
            )
            if relative in self._entries:
                raise TransactionStateError("workspace path is already staged")
            self._entries[relative] = WorkspaceManifestEntry(
                path=relative,
                change=WorkspaceChangeKind.DELETE,
                original=original,
                staged=None,
            )
            await asyncio.to_thread(self._write_manifest)

    async def commit(self) -> None:
        """Apply the staged manifest or fail without overwriting a conflict."""

        await self._adapter._commit(self)

    async def rollback(self) -> None:
        """Discard all staged data without modifying the target workspace."""

        async with self._operation_lock:
            self._require_active()
            if self._recovery_required:
                raise WorkspaceCommitError(
                    "retained workspace backups require recovery before cleanup"
                )
            assert self._staging_path is not None
            await asyncio.to_thread(_remove_staging_directory, self._staging_path)
            await self._adapter._deactivate(self)

    async def _stage(
        self,
        path: str | PathLike[str],
        content: bytes,
        change: WorkspaceChangeKind,
    ) -> None:
        if not isinstance(content, bytes):
            raise TypeError("managed workspace content must be bytes")
        async with self._operation_lock:
            self._require_active()
            relative = _validate_relative_path(path)
            if relative in self._entries:
                raise TransactionStateError("workspace path is already staged")
            original = await asyncio.to_thread(
                self._inspect_target,
                relative,
                require_exists=change is WorkspaceChangeKind.MODIFY,
            )
            if change is WorkspaceChangeKind.CREATE and original is not None:
                raise TransactionStateError("workspace create path already exists")
            assert self._staging_path is not None
            staged_path = await asyncio.to_thread(
                _safe_staging_file, self._staging_path, relative
            )
            await asyncio.to_thread(_write_private_file, staged_path, content)
            staged = await asyncio.to_thread(_regular_file_identity, staged_path)
            self._entries[relative] = WorkspaceManifestEntry(
                path=relative,
                change=change,
                original=original,
                staged=staged,
            )
            await asyncio.to_thread(self._write_manifest)

    def _initialize_manifest(self) -> None:
        assert self._staging_path is not None
        self._manifest = _build_manifest(
            transaction_id=self.transaction_id,
            workspace=_regular_directory_identity(self._adapter.workspace),
            entries=(),
        )
        self._write_manifest()

    def _inspect_target(self, relative: str, *, require_exists: bool) -> WorkspaceFileIdentity | None:
        root_info = _regular_directory_stat(self._adapter.workspace, "workspace root")
        current = self._adapter.workspace
        parts = Path(relative).parts
        for index, component in enumerate(parts):
            candidate = current / component
            try:
                info = os.lstat(candidate)
            except FileNotFoundError:
                if require_exists:
                    raise TransactionStateError("workspace target path does not exist")
                return None
            except OSError as exc:
                raise WorkspaceContainmentError("workspace path cannot be inspected") from exc
            _assert_contained_component(info, candidate, root_info.st_dev)
            is_last = index == len(parts) - 1
            if not is_last:
                if not stat.S_ISDIR(info.st_mode):
                    raise WorkspaceContainmentError("workspace path parent is not a directory")
                current = candidate
                continue
            if not stat.S_ISREG(info.st_mode):
                raise WorkspaceContainmentError("managed workspace paths must name regular files")
            return _identity_from_stat(candidate, info)
        raise AssertionError("relative path must contain at least one component")

    def _write_manifest(self) -> None:
        self._require_active()
        assert self._staging_path is not None
        self._manifest = _build_manifest(
            transaction_id=self.transaction_id,
            workspace=_regular_directory_identity(self._adapter.workspace),
            entries=tuple(self._entries[key] for key in sorted(self._entries)),
        )
        payload = _manifest_payload(self._manifest)
        _write_private_file(self._staging_path / _MANIFEST_NAME, payload)

    def _verify_manifest(self) -> None:
        assert self._manifest is not None
        assert self._staging_path is not None
        _validate_private_staging_directory(self._staging_path)
        manifest_path = self._staging_path / _MANIFEST_NAME
        try:
            payload = manifest_path.read_bytes()
        except OSError as exc:
            raise WorkspaceManifestError("workspace manifest cannot be read") from exc
        if payload != _manifest_payload(self._manifest):
            raise WorkspaceManifestError("workspace manifest integrity check failed")
        for entry in self._manifest.entries:
            staged_path = self._staging_path / entry.path
            if entry.change is WorkspaceChangeKind.DELETE:
                if staged_path.exists() or staged_path.is_symlink():
                    raise WorkspaceManifestError("delete manifest entry has staged data")
                continue
            assert entry.staged is not None
            try:
                actual = _regular_file_identity(staged_path)
            except (OSError, WorkspaceContainmentError) as exc:
                raise WorkspaceManifestError("staged file integrity check failed") from exc
            if actual != entry.staged:
                raise WorkspaceManifestError("staged file integrity check failed")
        known = {_MANIFEST_NAME, *(entry.path for entry in self._manifest.entries if entry.staged)}
        for discovered in _staging_relative_files(self._staging_path):
            if discovered not in known:
                raise WorkspaceManifestError("staging directory contains an unmanifested file")

    def _require_active(self) -> None:
        if not self._active or self._staging_path is None:
            raise TransactionStateError("managed workspace transaction is not active")


def _validate_workspace_root(value: str | PathLike[str]) -> Path:
    try:
        raw = os.fspath(value)
    except TypeError as exc:
        raise TypeError("workspace must be a filesystem path") from exc
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise ValueError("workspace must be a non-empty filesystem path")
    path = Path(raw).expanduser().absolute()
    _regular_directory_stat(path, "workspace root")
    return path


def _validate_staging_parent(value: str | PathLike[str]) -> Path:
    try:
        raw = os.fspath(value)
    except TypeError as exc:
        raise TypeError("staging_parent must be a filesystem path") from exc
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise ValueError("staging_parent must be a non-empty filesystem path")
    path = Path(raw).expanduser().absolute()
    _regular_directory_stat(path, "staging parent")
    return path


def _regular_directory_stat(path: Path, label: str) -> os.stat_result:
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise WorkspaceContainmentError(f"{label} cannot be inspected") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise WorkspaceContainmentError(f"{label} must be a non-symbolic-link directory")
    return info


def _regular_directory_identity(path: Path) -> WorkspaceFileIdentity:
    info = _regular_directory_stat(path, "workspace root")
    return WorkspaceFileIdentity(
        device=info.st_dev,
        inode=info.st_ino,
        mode=stat.S_IMODE(info.st_mode),
        size=info.st_size,
        modified_ns=info.st_mtime_ns,
        digest="",
    )


def _validate_relative_path(value: str | PathLike[str]) -> str:
    try:
        raw = os.fspath(value)
    except TypeError as exc:
        raise TypeError("workspace path must be a filesystem path") from exc
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise WorkspaceContainmentError("workspace path must be a non-empty relative path")
    native = Path(raw)
    windows = PureWindowsPath(raw)
    if native.is_absolute() or windows.is_absolute() or windows.drive:
        raise WorkspaceContainmentError("workspace path must be relative")
    if (
        "\\" in raw
        or raw == "."
        or raw.startswith("./")
        or raw.endswith("/.")
        or "/./" in raw
        or any(part in {"", ".."} for part in native.parts)
    ):
        raise WorkspaceContainmentError("workspace path contains unsafe traversal")
    if not native.parts:
        raise WorkspaceContainmentError("workspace path must name a file")
    return native.as_posix()


def _assert_contained_component(info: os.stat_result, path: Path, root_device: int) -> None:
    if stat.S_ISLNK(info.st_mode):
        raise WorkspaceContainmentError("workspace path cannot traverse a symbolic link")
    if info.st_dev != root_device:
        raise WorkspaceContainmentError("workspace path cannot cross a mount boundary")
    if stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
        raise WorkspaceContainmentError("workspace path cannot use a hard-linked file")


def _identity_from_stat(path: Path, info: os.stat_result) -> WorkspaceFileIdentity:
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise WorkspaceContainmentError("managed workspace target must be an unlinked regular file")
    return WorkspaceFileIdentity(
        device=info.st_dev,
        inode=info.st_ino,
        mode=stat.S_IMODE(info.st_mode),
        size=info.st_size,
        modified_ns=info.st_mtime_ns,
        digest=_file_digest(path),
    )


def _regular_file_identity(path: Path) -> WorkspaceFileIdentity:
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise WorkspaceContainmentError("managed workspace file cannot be inspected") from exc
    return _identity_from_stat(path, info)


def _safe_staging_file(staging_path: Path, relative: str) -> Path:
    current = staging_path
    for component in Path(relative).parts[:-1]:
        current = current / component
        try:
            current.mkdir(mode=_DIRECTORY_MODE)
        except FileExistsError:
            pass
        info = _regular_directory_stat(current, "staging path")
        if stat.S_IMODE(info.st_mode) != _DIRECTORY_MODE:
            raise WorkspaceManifestError("staging directory permissions are unsafe")
    candidate = staging_path / relative
    if candidate.exists() or candidate.is_symlink():
        raise WorkspaceManifestError("staging path already exists")
    return candidate


def _write_private_file(path: Path, content: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags, _FILE_MODE)
    except OSError as exc:
        raise WorkspaceManifestError("private staging file cannot be opened") from exc
    try:
        os.fchmod(descriptor, _FILE_MODE)
        with os.fdopen(descriptor, "wb", closefd=False) as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        os.close(descriptor)
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise WorkspaceManifestError("private staging file cannot be inspected") from exc
    if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != _FILE_MODE:
        raise WorkspaceManifestError("private staging file has unsafe type or permissions")


def _create_staging_directory(parent: Path, transaction_id: str) -> Path:
    _regular_directory_stat(parent, "staging parent")
    path = Path(tempfile.mkdtemp(prefix=f".secureprotocol-{transaction_id}-", dir=parent))
    try:
        os.chmod(path, _DIRECTORY_MODE)
        _validate_private_staging_directory(path)
        return path
    except BaseException:
        _remove_staging_directory(path)
        raise


def _validate_private_staging_directory(path: Path) -> None:
    info = _regular_directory_stat(path, "staging directory")
    if stat.S_IMODE(info.st_mode) != _DIRECTORY_MODE:
        raise WorkspaceManifestError("staging directory permissions are unsafe")
    if hasattr(os, "geteuid") and info.st_uid != os.geteuid():
        raise WorkspaceManifestError("staging directory must belong to the current user")


def _remove_staging_directory(path: Path | None) -> None:
    if path is None:
        return
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise WorkspaceManifestError("staging directory cannot be inspected for cleanup") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise WorkspaceManifestError("refusing to clean an unsafe staging path")
    try:
        shutil.rmtree(path)
    except OSError as exc:
        raise WorkspaceManifestError("staging cleanup failed") from exc


def _build_manifest(
    *,
    transaction_id: str,
    workspace: WorkspaceFileIdentity,
    entries: tuple[WorkspaceManifestEntry, ...],
) -> WorkspaceManifest:
    unsigned = {
        "version": 1,
        "transaction_id": transaction_id,
        "workspace": asdict(workspace),
        "entries": [_entry_payload(entry) for entry in entries],
    }
    digest = hashlib.sha256(_canonical_json(unsigned)).hexdigest()
    return WorkspaceManifest(
        transaction_id=transaction_id,
        workspace=workspace,
        entries=entries,
        integrity_digest=digest,
    )


def _manifest_payload(manifest: WorkspaceManifest) -> bytes:
    unsigned = {
        "version": 1,
        "transaction_id": manifest.transaction_id,
        "workspace": asdict(manifest.workspace),
        "entries": [_entry_payload(entry) for entry in manifest.entries],
    }
    if hashlib.sha256(_canonical_json(unsigned)).hexdigest() != manifest.integrity_digest:
        raise WorkspaceManifestError("workspace manifest digest does not match its entries")
    return _canonical_json({**unsigned, "integrity_digest": manifest.integrity_digest})


def _entry_payload(entry: WorkspaceManifestEntry) -> Mapping[str, Any]:
    return {
        "path": entry.path,
        "change": entry.change.value,
        "original": asdict(entry.original) if entry.original is not None else None,
        "staged": asdict(entry.staged) if entry.staged is not None else None,
    }


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(64 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise WorkspaceContainmentError("managed workspace file cannot be read") from exc
    return digest.hexdigest()


def _staging_relative_files(root: Path) -> tuple[str, ...]:
    discovered: list[str] = []
    for current, directories, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        for directory in directories:
            info = os.lstat(current_path / directory)
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                raise WorkspaceManifestError("staging directory contains an unsafe path")
            if stat.S_IMODE(info.st_mode) != _DIRECTORY_MODE:
                raise WorkspaceManifestError("staging directory permissions are unsafe")
        for filename in files:
            path = current_path / filename
            info = os.lstat(path)
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise WorkspaceManifestError("staging directory contains an unsafe file")
            if stat.S_IMODE(info.st_mode) != _FILE_MODE:
                raise WorkspaceManifestError("staging file permissions are unsafe")
            discovered.append(path.relative_to(root).as_posix())
    return tuple(sorted(discovered))


def _transaction_identifier(value: object) -> str:
    if not isinstance(value, str) or not value or len(value) > 128:
        raise ValueError("transaction_id must be a non-empty string of at most 128 characters")
    if any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for character in value):
        raise ValueError("transaction_id contains unsafe characters")
    return value


def _require_commit_primitives() -> None:
    """Reject commits unless Python exposes the required race-safe operations."""

    required_flags = ("O_NOFOLLOW", "O_DIRECTORY")
    supported = os.supports_dir_fd
    if (
        any(not hasattr(os, name) for name in required_flags)
        or os.open not in supported
        or os.rename not in supported
        or os.unlink not in supported
        or os.mkdir not in supported
    ):
        raise WorkspacePrimitiveUnavailableError(
            "descriptor-relative no-follow filesystem primitives are unavailable"
        )


def _descriptor_identity(descriptor: int) -> WorkspaceFileIdentity:
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise WorkspaceContainmentError("managed workspace target must be an unlinked regular file")
    digest = hashlib.sha256()
    os.lseek(descriptor, 0, os.SEEK_SET)
    while block := os.read(descriptor, 64 * 1024):
        digest.update(block)
    final = os.fstat(descriptor)
    if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != (
        final.st_dev,
        final.st_ino,
        final.st_size,
        final.st_mtime_ns,
    ):
        raise WorkspaceConflictError("workspace file changed while it was being rechecked")
    return WorkspaceFileIdentity(
        device=info.st_dev,
        inode=info.st_ino,
        mode=stat.S_IMODE(info.st_mode),
        size=info.st_size,
        modified_ns=info.st_mtime_ns,
        digest=digest.hexdigest(),
    )


def _open_directory_at(parent_descriptor: int, name: str, root_device: int, *, create: bool) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        descriptor = os.open(name, flags, dir_fd=parent_descriptor)
    except FileNotFoundError:
        if not create:
            raise WorkspaceContainmentError("workspace path parent does not exist") from None
        os.mkdir(name, _DIRECTORY_MODE, dir_fd=parent_descriptor)
        descriptor = os.open(name, flags, dir_fd=parent_descriptor)
    except OSError as exc:
        raise WorkspaceContainmentError("workspace path cannot be opened safely") from exc
    info = os.fstat(descriptor)
    if not stat.S_ISDIR(info.st_mode) or info.st_dev != root_device:
        os.close(descriptor)
        raise WorkspaceContainmentError("workspace path escapes its mounted root")
    return descriptor


def _open_parent_descriptor(
    root_descriptor: int, relative: str, root_device: int, *, create: bool
) -> tuple[int, str]:
    descriptor = os.dup(root_descriptor)
    try:
        parts = Path(relative).parts
        for part in parts[:-1]:
            child = _open_directory_at(descriptor, part, root_device, create=create)
            os.close(descriptor)
            descriptor = child
        return descriptor, parts[-1]
    except BaseException:
        os.close(descriptor)
        raise


def _identity_at(parent_descriptor: int, name: str) -> WorkspaceFileIdentity | None:
    flags = os.O_RDONLY | os.O_NOFOLLOW
    try:
        descriptor = os.open(name, flags, dir_fd=parent_descriptor)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise WorkspaceConflictError("workspace target was replaced with a symbolic link") from exc
        raise WorkspaceContainmentError("workspace target cannot be opened safely") from exc
    try:
        return _descriptor_identity(descriptor)
    finally:
        os.close(descriptor)


def _directory_identity_matches(descriptor: int, expected: WorkspaceFileIdentity) -> bool:
    info = os.fstat(descriptor)
    return stat.S_ISDIR(info.st_mode) and (info.st_dev, info.st_ino) == (expected.device, expected.inode)


def _recheck_entry(root_descriptor: int, root_device: int, entry: WorkspaceManifestEntry) -> None:
    parent, name = _open_parent_descriptor(
        root_descriptor, entry.path, root_device, create=entry.change is WorkspaceChangeKind.CREATE
    )
    try:
        actual = _identity_at(parent, name)
    finally:
        os.close(parent)
    if actual != entry.original:
        raise WorkspaceConflictError(f"workspace target changed after staging: {entry.path}")


def _recovery_payload(manifest: WorkspaceManifest) -> bytes:
    unsigned = {
        "version": 1,
        "transaction_id": manifest.transaction_id,
        "workspace": asdict(manifest.workspace),
        "entries": [_entry_payload(entry) for entry in manifest.entries],
    }
    return _canonical_json(
        {**unsigned, "integrity_digest": hashlib.sha256(_canonical_json(unsigned)).hexdigest()}
    )


def _read_recovery_manifest(staging_path: Path) -> WorkspaceManifest:
    try:
        raw = json.loads((staging_path / _RECOVERY_NAME).read_text("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WorkspaceManifestError("workspace recovery record cannot be read") from exc
    if not isinstance(raw, dict):
        raise WorkspaceManifestError("workspace recovery record is invalid")
    unsigned = {key: raw.get(key) for key in ("version", "transaction_id", "workspace", "entries")}
    digest = raw.get("integrity_digest")
    if not isinstance(digest, str) or hashlib.sha256(_canonical_json(unsigned)).hexdigest() != digest:
        raise WorkspaceManifestError("workspace recovery record integrity check failed")
    try:
        workspace = WorkspaceFileIdentity(**unsigned["workspace"])
        entries = tuple(
            WorkspaceManifestEntry(
                path=item["path"],
                change=WorkspaceChangeKind(item["change"]),
                original=WorkspaceFileIdentity(**item["original"]) if item["original"] else None,
                staged=WorkspaceFileIdentity(**item["staged"]) if item["staged"] else None,
            )
            for item in unsigned["entries"]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkspaceManifestError("workspace recovery record is invalid") from exc
    return WorkspaceManifest(
        transaction_id=_transaction_identifier(unsigned["transaction_id"]),
        workspace=workspace,
        entries=entries,
        integrity_digest=digest,
    )


def _write_recovery_record(staging_path: Path, manifest: WorkspaceManifest) -> None:
    _write_private_file(staging_path / _RECOVERY_NAME, _recovery_payload(manifest))


def _discard_recovery_record(staging_path: Path) -> None:
    try:
        (staging_path / _RECOVERY_NAME).unlink()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise WorkspaceManifestError("workspace recovery record cannot be removed") from exc


def _backup_parent_descriptor(staging_descriptor: int, relative: str, staging_device: int) -> tuple[int, str]:
    backup_root = _open_directory_at(staging_descriptor, _BACKUP_DIRECTORY, staging_device, create=True)
    try:
        return _open_parent_descriptor(backup_root, relative, staging_device, create=True)
    finally:
        os.close(backup_root)


def _staged_parent_descriptor(staging_descriptor: int, relative: str, staging_device: int) -> tuple[int, str]:
    return _open_parent_descriptor(staging_descriptor, relative, staging_device, create=False)


def _apply_entry(
    root_descriptor: int, staging_descriptor: int, root_device: int, staging_device: int,
    entry: WorkspaceManifestEntry,
) -> None:
    _recheck_entry(root_descriptor, root_device, entry)
    target_parent, target_name = _open_parent_descriptor(
        root_descriptor, entry.path, root_device, create=entry.change is WorkspaceChangeKind.CREATE
    )
    try:
        if entry.change is not WorkspaceChangeKind.CREATE:
            backup_parent, backup_name = _backup_parent_descriptor(
                staging_descriptor, entry.path, staging_device
            )
            try:
                os.rename(
                    target_name, backup_name, src_dir_fd=target_parent, dst_dir_fd=backup_parent
                )
            finally:
                os.close(backup_parent)
        if entry.change is not WorkspaceChangeKind.DELETE:
            staged_parent, staged_name = _staged_parent_descriptor(
                staging_descriptor, entry.path, staging_device
            )
            try:
                staged = _identity_at(staged_parent, staged_name)
                if staged != entry.staged:
                    raise WorkspaceManifestError("staged file changed before commit")
                os.rename(
                    staged_name, target_name, src_dir_fd=staged_parent, dst_dir_fd=target_parent
                )
            finally:
                os.close(staged_parent)
    finally:
        os.close(target_parent)


def _restore_backups(workspace: Path, staging_path: Path, manifest: WorkspaceManifest) -> None:
    _require_commit_primitives()
    root_descriptor = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    staging_descriptor = os.open(staging_path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if not _directory_identity_matches(root_descriptor, manifest.workspace):
            raise WorkspaceConflictError("workspace root changed during commit recovery")
        root_device = os.fstat(root_descriptor).st_dev
        staging_device = os.fstat(staging_descriptor).st_dev
        for entry in reversed(manifest.entries):
            target_parent, target_name = _open_parent_descriptor(root_descriptor, entry.path, root_device, create=False)
            try:
                current = _identity_at(target_parent, target_name)
                if entry.change is WorkspaceChangeKind.CREATE:
                    if current is None:
                        continue
                    if current != entry.staged:
                        raise WorkspaceConflictError(f"workspace target changed during recovery: {entry.path}")
                    os.unlink(target_name, dir_fd=target_parent)
                    continue
                backup_parent, backup_name = _backup_parent_descriptor(
                    staging_descriptor, entry.path, staging_device
                )
                try:
                    backup = _identity_at(backup_parent, backup_name)
                    if backup is None:
                        if current == entry.original:
                            continue
                        raise WorkspaceConflictError(f"workspace backup is missing: {entry.path}")
                    if backup != entry.original:
                        raise WorkspaceManifestError("workspace backup integrity check failed")
                    if entry.change is WorkspaceChangeKind.MODIFY:
                        if current is not None and current not in {entry.staged, entry.original}:
                            raise WorkspaceConflictError(f"workspace target changed during recovery: {entry.path}")
                        if current == entry.original:
                            os.unlink(backup_name, dir_fd=backup_parent)
                        else:
                            os.rename(backup_name, target_name, src_dir_fd=backup_parent, dst_dir_fd=target_parent)
                    else:
                        if current is not None and current != entry.original:
                            raise WorkspaceConflictError(f"workspace target changed during recovery: {entry.path}")
                        if current is None:
                            os.rename(backup_name, target_name, src_dir_fd=backup_parent, dst_dir_fd=target_parent)
                        else:
                            os.unlink(backup_name, dir_fd=backup_parent)
                finally:
                    os.close(backup_parent)
            finally:
                os.close(target_parent)
    finally:
        os.close(staging_descriptor)
        os.close(root_descriptor)


def _commit_manifest(
    workspace: Path, staging_path: Path, manifest: WorkspaceManifest,
    injector: Callable[[str], None] | None,
) -> None:
    _require_commit_primitives()
    _validate_private_staging_directory(staging_path)
    _write_recovery_record(staging_path, manifest)
    started = False
    root_descriptor = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    staging_descriptor = os.open(staging_path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if not _directory_identity_matches(root_descriptor, manifest.workspace):
            raise WorkspaceConflictError("workspace root changed after staging")
        root_device = os.fstat(root_descriptor).st_dev
        staging_device = os.fstat(staging_descriptor).st_dev
        for entry in manifest.entries:
            _recheck_entry(root_descriptor, root_device, entry)
            started = True
            _apply_entry(root_descriptor, staging_descriptor, root_device, staging_device, entry)
            if injector is not None:
                injector(f"after:{entry.path}")
    except WorkspaceConflictError:
        if started:
            try:
                _restore_backups(workspace, staging_path, manifest)
            except WorkspaceConflictError:
                raise
            _discard_recovery_record(staging_path)
        else:
            _discard_recovery_record(staging_path)
        raise
    except BaseException as exc:
        try:
            if started:
                _restore_backups(workspace, staging_path, manifest)
            _discard_recovery_record(staging_path)
        except WorkspaceConflictError:
            raise
        raise WorkspaceCommitError("workspace commit failed and backups were restored") from exc
    finally:
        os.close(staging_descriptor)
        os.close(root_descriptor)


def _recover_interrupted_commit(workspace: Path, staging_path: Path) -> str:
    _validate_private_staging_directory(staging_path)
    manifest = _read_recovery_manifest(staging_path)
    _restore_backups(workspace, staging_path, manifest)
    _discard_recovery_record(staging_path)
    return manifest.transaction_id


def _recovery_needs_attention(staging_path: Path) -> bool:
    return (staging_path / _RECOVERY_NAME).exists()


__all__ = [
    "ManagedWorkspaceAdapter",
    "ManagedWorkspaceTransaction",
    "WorkspaceChangeKind",
    "WorkspaceCommitError",
    "WorkspaceConflictError",
    "WorkspaceContainmentError",
    "WorkspacePrimitiveUnavailableError",
    "WorkspaceFileIdentity",
    "WorkspaceManifest",
    "WorkspaceManifestEntry",
    "WorkspaceManifestError",
]
