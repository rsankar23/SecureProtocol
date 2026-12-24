"""Focused containment and staging tests for Managed_Workspace transactions."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import stat
from unittest.mock import patch

from hypothesis import given, settings, strategies as st
import pytest

from secureprotocol import (
    ManagedWorkspaceAdapter,
    TransactionStateError,
    WorkspaceChangeKind,
    WorkspaceCommitError,
    WorkspaceConflictError,
    WorkspaceContainmentError,
    WorkspaceManifestError,
    WorkspacePrimitiveUnavailableError,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    root.mkdir(mode=0o700)
    (root / "modify.txt").write_bytes(b"before")
    (root / "delete.txt").write_bytes(b"remove")
    return root


@pytest.mark.anyio
async def test_stages_create_modify_delete_and_nested_paths_without_touching_target(
    workspace: Path,
) -> None:
    """**Validates: Requirements 12.1**"""
    adapter = ManagedWorkspaceAdapter(workspace)
    transaction = await adapter.begin("stage-all")

    await transaction.stage_create("nested/new.txt", b"created")
    await transaction.stage_modify("modify.txt", b"after")
    await transaction.stage_delete("delete.txt")

    manifest = transaction.manifest
    assert [entry.path for entry in manifest.entries] == [
        "delete.txt",
        "modify.txt",
        "nested/new.txt",
    ]
    assert [entry.change for entry in manifest.entries] == [
        WorkspaceChangeKind.DELETE,
        WorkspaceChangeKind.MODIFY,
        WorkspaceChangeKind.CREATE,
    ]
    assert (transaction.staging_path / "nested/new.txt").read_bytes() == b"created"
    assert (transaction.staging_path / "modify.txt").read_bytes() == b"after"
    assert (transaction.staging_path / "delete.txt").exists() is False
    assert (workspace / "modify.txt").read_bytes() == b"before"
    assert (workspace / "delete.txt").read_bytes() == b"remove"
    assert not (workspace / "nested/new.txt").exists()
    assert manifest.entries[1].original is not None
    assert manifest.entries[1].original.digest != manifest.entries[1].staged.digest

    staging_path = transaction.staging_path
    await transaction.rollback()
    assert not staging_path.exists()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "path",
    (
        "../outside.txt",
        "nested/../../outside.txt",
        "./inside.txt",
        "/absolute.txt",
        "C:\\outside.txt",
        "nested\\outside.txt",
    ),
)
async def test_rejects_absolute_and_relative_traversal_variants(
    workspace: Path, path: str
) -> None:
    """**Validates: Requirements 12.4**"""
    transaction = await ManagedWorkspaceAdapter(workspace).begin("traversal")

    with pytest.raises(WorkspaceContainmentError):
        await transaction.stage_create(path, b"blocked")

    await transaction.rollback()


@pytest.mark.anyio
async def test_rejects_symbolic_link_paths_and_symbolic_link_workspace(
    workspace: Path, tmp_path: Path
) -> None:
    """**Validates: Requirements 12.4**"""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_bytes(b"secret")
    (workspace / "linked-directory").symlink_to(outside, target_is_directory=True)
    (workspace / "linked-file.txt").symlink_to(outside / "secret.txt")

    transaction = await ManagedWorkspaceAdapter(workspace).begin("links")
    with pytest.raises(WorkspaceContainmentError):
        await transaction.stage_create("linked-directory/new.txt", b"blocked")
    with pytest.raises(WorkspaceContainmentError):
        await transaction.stage_modify("linked-file.txt", b"blocked")
    await transaction.rollback()

    workspace_link = tmp_path / "workspace-link"
    workspace_link.symlink_to(workspace, target_is_directory=True)
    with pytest.raises(WorkspaceContainmentError):
        ManagedWorkspaceAdapter(workspace_link)


@pytest.mark.anyio
async def test_rejects_hard_linked_target_files_for_modify_and_delete(
    workspace: Path, tmp_path: Path
) -> None:
    """**Validates: Requirements 12.4**"""
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"shared")
    hard_link = workspace / "hard-link.txt"
    hard_link.hardlink_to(outside)
    transaction = await ManagedWorkspaceAdapter(workspace).begin("hard-links")

    with pytest.raises(WorkspaceContainmentError):
        await transaction.stage_modify("hard-link.txt", b"blocked")
    with pytest.raises(WorkspaceContainmentError):
        await transaction.stage_delete("hard-link.txt")

    await transaction.rollback()
    assert outside.read_bytes() == b"shared"


@pytest.mark.anyio
async def test_rejects_mount_boundary_fixture(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """**Validates: Requirements 12.4**"""
    mounted = workspace / "mounted"
    mounted.mkdir()
    (mounted / "file.txt").write_bytes(b"data")
    adapter = ManagedWorkspaceAdapter(workspace)
    real_lstat = os.lstat

    def fixture_lstat(
        path: str | bytes | Path, *args: object, **kwargs: object
    ) -> os.stat_result | SimpleNamespace:
        info = real_lstat(path, *args, **kwargs)
        if not args and not kwargs and Path(path) == mounted:
            return SimpleNamespace(
                st_mode=info.st_mode,
                st_dev=info.st_dev + 1,
                st_nlink=info.st_nlink,
            )
        return info

    monkeypatch.setattr("secureprotocol.managed_workspace.os.lstat", fixture_lstat)
    transaction = await adapter.begin("mount")
    with pytest.raises(WorkspaceContainmentError, match="mount boundary"):
        await transaction.stage_modify("mounted/file.txt", b"blocked")
    await transaction.rollback()


@pytest.mark.anyio
async def test_staging_files_and_manifest_are_current_user_only_and_integrity_checked(
    workspace: Path,
) -> None:
    """**Validates: Requirements 12.1, 12.9**"""
    transaction = await ManagedWorkspaceAdapter(workspace).begin("permissions")
    await transaction.stage_create("nested/private.txt", b"private")

    staging = transaction.staging_path
    manifest_path = staging / ".secureprotocol-manifest.json"
    staged_path = staging / "nested/private.txt"
    assert stat.S_IMODE(staging.stat().st_mode) == 0o700
    assert stat.S_IMODE((staging / "nested").stat().st_mode) == 0o700
    assert stat.S_IMODE(manifest_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(staged_path.stat().st_mode) == 0o600
    if hasattr(os, "geteuid"):
        assert staging.stat().st_uid == os.geteuid()

    staged_path.write_bytes(b"tampered")
    with pytest.raises(WorkspaceManifestError, match="integrity"):
        _ = transaction.manifest

    await transaction.rollback()


@pytest.mark.anyio
async def test_unmanifested_staged_file_is_detected_and_cleanup_is_idempotent(
    workspace: Path,
) -> None:
    """**Validates: Requirements 12.1, 12.9**"""
    adapter = ManagedWorkspaceAdapter(workspace)
    transaction = await adapter.begin("cleanup")
    await transaction.stage_create("safe.txt", b"safe")
    staging = transaction.staging_path
    extra = staging / "extra.txt"
    extra.write_bytes(b"untracked")
    os.chmod(extra, 0o600)

    with pytest.raises(WorkspaceManifestError, match="unmanifested"):
        _ = transaction.manifest

    await transaction.rollback()
    assert not staging.exists()
    with pytest.raises(TransactionStateError):
        await transaction.rollback()
    await adapter.close()


@pytest.mark.anyio
async def test_context_manager_discards_staging_on_exit(workspace: Path) -> None:
    """**Validates: Requirements 12.1, 12.9**"""
    adapter = ManagedWorkspaceAdapter(workspace)
    async with adapter.transaction("context-cleanup") as transaction:
        await transaction.stage_create("created.txt", b"staged")
        staging = transaction.staging_path
        assert staging.exists()

    assert not staging.exists()
    assert not (workspace / "created.txt").exists()


@pytest.mark.anyio
async def test_commit_replaces_staged_files_and_discards_staging(workspace: Path) -> None:
    """**Validates: Requirements 12.2, 12.3**"""
    transaction = await ManagedWorkspaceAdapter(workspace).begin("commit")
    await transaction.stage_modify("modify.txt", b"after")
    await transaction.stage_create("nested/new.txt", b"new")
    await transaction.stage_delete("delete.txt")
    staging = transaction.staging_path

    await transaction.commit()

    assert (workspace / "modify.txt").read_bytes() == b"after"
    assert (workspace / "nested/new.txt").read_bytes() == b"new"
    assert not (workspace / "delete.txt").exists()
    assert not staging.exists()
    assert not transaction.active


@pytest.mark.anyio
async def test_commit_rejects_path_replacement_before_use(
    workspace: Path, tmp_path: Path
) -> None:
    """**Validates: Requirements 12.5, 12.7**"""
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside")
    transaction = await ManagedWorkspaceAdapter(workspace).begin("replacement-race")
    await transaction.stage_modify("modify.txt", b"after")
    (workspace / "modify.txt").unlink()
    (workspace / "modify.txt").symlink_to(outside)

    with pytest.raises(WorkspaceConflictError):
        await transaction.commit()

    assert outside.read_bytes() == b"outside"
    await transaction.rollback()


@pytest.mark.anyio
async def test_commit_fails_closed_without_descriptor_relative_primitives(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**Validates: Requirements 12.8**"""
    transaction = await ManagedWorkspaceAdapter(workspace).begin("unsupported-primitives")
    await transaction.stage_modify("modify.txt", b"after")
    monkeypatch.setattr("secureprotocol.managed_workspace.os.supports_dir_fd", frozenset())

    with pytest.raises(WorkspacePrimitiveUnavailableError):
        await transaction.commit()

    assert (workspace / "modify.txt").read_bytes() == b"before"
    await transaction.rollback()


@pytest.mark.anyio
async def test_commit_preserves_concurrent_target_change(workspace: Path) -> None:
    """**Validates: Requirements 12.5**"""
    transaction = await ManagedWorkspaceAdapter(workspace).begin("concurrent-change")
    await transaction.stage_modify("modify.txt", b"after")
    (workspace / "modify.txt").write_bytes(b"concurrent")

    with pytest.raises(WorkspaceConflictError):
        await transaction.commit()

    assert (workspace / "modify.txt").read_bytes() == b"concurrent"
    await transaction.rollback()


@pytest.mark.anyio
async def test_partial_commit_restores_backup_before_returning_failure(workspace: Path) -> None:
    """**Validates: Requirements 12.2, 12.3**"""
    observed_backups: list[bytes] = []

    def fail_after_replacement(marker: str) -> None:
        backup = next(workspace.parent.glob(".secureprotocol-partial-*")) / ".secureprotocol-backups/modify.txt"
        observed_backups.append(backup.read_bytes())
        raise RuntimeError(marker)

    adapter = ManagedWorkspaceAdapter(workspace, commit_injector=fail_after_replacement)
    transaction = await adapter.begin("partial")
    await transaction.stage_modify("modify.txt", b"after")

    with pytest.raises(WorkspaceCommitError):
        await transaction.commit()

    assert observed_backups == [b"before"]
    assert (workspace / "modify.txt").read_bytes() == b"before"
    assert not transaction.active


@pytest.mark.anyio
async def test_restart_recovery_restores_retained_backup(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**Validates: Requirements 12.2, 12.3**"""
    adapter = ManagedWorkspaceAdapter(workspace, commit_injector=lambda _: (_ for _ in ()).throw(RuntimeError()))
    transaction = await adapter.begin("restart")
    await transaction.stage_modify("modify.txt", b"after")

    def block_restore(*args: object, **kwargs: object) -> None:
        raise WorkspaceConflictError("simulated process interruption")

    monkeypatch.setattr("secureprotocol.managed_workspace._restore_backups", block_restore)
    with pytest.raises(WorkspaceConflictError):
        await transaction.commit()
    assert (workspace / "modify.txt").read_bytes() == b"after"
    staging = transaction.staging_path
    await adapter.close()
    assert staging.exists()

    monkeypatch.undo()
    restarted = ManagedWorkspaceAdapter(workspace)
    assert await restarted.recover() == ("restart",)
    assert (workspace / "modify.txt").read_bytes() == b"before"
    assert not staging.exists()


@pytest.mark.anyio
async def test_workspace_conflict_creates_durable_reconciliation_case(
    workspace: Path, tmp_path: Path
) -> None:
    """**Validates: Requirements 12.5, 12.6**"""
    from secureprotocol import KeyPurpose, SecurityProviderAccess, TransactionJournal

    class StaticKeyProvider:
        async def get_key(self, purpose: KeyPurpose) -> bytes:
            assert purpose is KeyPurpose.AUDIT_INTEGRITY
            return b"workspace-conflict-test-key-material"

    journal = await TransactionJournal.open(
        tmp_path / "journal.sqlite",
        providers=SecurityProviderAccess(key_provider=StaticKeyProvider()),
    )
    await journal.create_transaction("durable-conflict")
    adapter = ManagedWorkspaceAdapter(workspace, journal=journal)
    transaction = await adapter.begin("durable-conflict")
    await transaction.stage_modify("modify.txt", b"after")
    (workspace / "modify.txt").write_bytes(b"concurrent")

    with pytest.raises(WorkspaceConflictError):
        await transaction.commit()

    with sqlite3.connect(journal.path) as connection:
        case = connection.execute(
            "SELECT status, metadata_json FROM reconciliation_cases WHERE case_id = ?",
            ("workspace_conflict:durable-conflict",),
        ).fetchone()
    assert case is not None
    assert case[0] == "pending"
    assert '"kind":"workspace_conflict"' in case[1]
    await transaction.rollback()
    await journal.close()


_SAFE_PATH_COMPONENTS = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=8)


@settings(max_examples=100, deadline=None)
@given(
    filename=_SAFE_PATH_COMPONENTS,
    link_layout=st.sampled_from(("regular", "symlink-parent", "symlink-target", "hard-link")),
    mount_class=st.sampled_from(("same-device", "cross-device")),
    target_change=st.sampled_from(("unchanged", "content-change", "replacement")),
)
def test_property_18_workspace_containment_and_concurrent_change_preservation(
    filename: str,
    link_layout: str,
    mount_class: str,
    target_change: str,
) -> None:
    """**Validates: Requirements 12.1, 12.2, 12.3, 12.4, 12.5, 12.6, 12.7, 12.8, 12.9**

    Generated layouts must neither write through a link or mount boundary nor
    replace content that changed after it was staged.
    """

    with TemporaryDirectory() as temporary_directory:
        asyncio.run(
            _exercise_property_18_case(
                Path(temporary_directory),
                filename,
                link_layout,
                mount_class,
                target_change,
            )
        )


async def _exercise_property_18_case(
    tmp_path: Path,
    filename: str,
    link_layout: str,
    mount_class: str,
    target_change: str,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    protected_outside = tmp_path / "outside.txt"
    protected_outside.write_bytes(b"outside-original")
    nested = workspace / "nested"
    target = nested / f"{filename}.txt"

    if link_layout == "symlink-parent":
        outside_directory = tmp_path / "outside-directory"
        outside_directory.mkdir()
        (outside_directory / target.name).write_bytes(b"outside-original")
        nested.symlink_to(outside_directory, target_is_directory=True)
    else:
        nested.mkdir()
        if link_layout == "symlink-target":
            target.symlink_to(protected_outside)
        elif link_layout == "hard-link":
            target.hardlink_to(protected_outside)
        else:
            target.write_bytes(b"target-original")

    adapter = ManagedWorkspaceAdapter(workspace)
    transaction = await adapter.begin("property-18")
    relative = target.relative_to(workspace).as_posix()
    real_lstat = os.lstat

    if mount_class == "cross-device":
        def mount_boundary_lstat(
            path: str | bytes | Path, *args: object, **kwargs: object
        ) -> os.stat_result | SimpleNamespace:
            info = real_lstat(path, *args, **kwargs)
            if not args and not kwargs and Path(path) == nested:
                return SimpleNamespace(
                    st_mode=info.st_mode,
                    st_dev=info.st_dev + 1,
                    st_nlink=info.st_nlink,
                )
            return info

        with patch("secureprotocol.managed_workspace.os.lstat", mount_boundary_lstat):
            try:
                await transaction.stage_modify(relative, b"staged-content")
            except WorkspaceContainmentError:
                assert protected_outside.read_bytes() == b"outside-original"
                return
    else:
        try:
            await transaction.stage_modify(relative, b"staged-content")
        except WorkspaceContainmentError:
            assert protected_outside.read_bytes() == b"outside-original"
            return

    assert link_layout == "regular"
    assert mount_class == "same-device"

    if target_change == "content-change":
        target.write_bytes(b"concurrent-content")
    elif target_change == "replacement":
        target.unlink()
        target.write_bytes(b"concurrent-replacement")

    if target_change == "unchanged":
        await transaction.commit()
        assert target.read_bytes() == b"staged-content"
    else:
        expected = target.read_bytes()
        with pytest.raises(WorkspaceConflictError):
            await transaction.commit()
        assert target.read_bytes() == expected
        await transaction.rollback()

    assert protected_outside.read_bytes() == b"outside-original"
