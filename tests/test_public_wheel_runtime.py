"""Installed-wheel smoke tests for the supported local runtime surface."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import textwrap
import venv

import pytest


_RUNTIME_SMOKE = r'''
import asyncio
from datetime import datetime, timedelta, timezone
import inspect
import os
from pathlib import Path
import socket
import stat
import sys

import secureprotocol
from secureprotocol import (
    ApprovalBinding,
    ConsoleEscalationHandler,
    DeadlineBudget,
    DeadlineStage,
    KeyPurpose,
    LaunchPolicy,
    LaunchSpec,
    OperationClass,
    ProtectedDataKind,
    ProtectedDataReference,
    SecurityProviderAccess,
    StdioMCPAdapter,
    TransactionJournal,
)


class KeyProvider:
    async def get_key(self, purpose):
        assert purpose is KeyPurpose.AUDIT_INTEGRITY
        return b"runtime-wheel-key-material-0123456789"


class ProtectedStorage:
    def __init__(self):
        self.data = {}

    async def store(self, data, *, kind, retention_until=None):
        self.data["opaque-reference"] = bytes(data)
        return ProtectedDataReference("opaque-reference", kind, retention_until)

    async def retrieve(self, reference):
        return self.data[reference.reference_id]

    async def delete(self, reference):
        del self.data[reference.reference_id]


async def main():
    expected_exports = {
        "ConsoleEscalationHandler",
        "KeyProvider",
        "ProtectedStorage",
        "SecurityProviderAccess",
        "StdioMCPAdapter",
        "SecureProtocolClient",
        "TransactionJournal",
    }
    assert expected_exports <= set(secureprotocol.__all__)
    assert all(hasattr(secureprotocol, name) for name in expected_exports)
    assert inspect.iscoroutinefunction(StdioMCPAdapter.start)
    assert inspect.iscoroutinefunction(secureprotocol.SecureProtocolClient.list_tools)

    malicious_operation = "transfer\x1b[2J\r\nrecipient\u202e" + ("x" * 400)
    binding = ApprovalBinding(
        approval_id="approval",
        transaction_id="transaction",
        server_id="server",
        operation=malicious_operation,
        canonical_argument_digest="a" * 64,
        operation_class=OperationClass.IRREVERSIBLE_EXTERNAL,
        grant_id="grant",
        policy_version="policy",
        effect_contract_version="effects",
        configuration_version="configuration",
        session_risk_digest="b" * 64,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=1),
    )
    handler = ConsoleEscalationHandler("reviewer", max_display_chars=160)
    rendered = handler.render_approval_request(
        secureprotocol.ApprovalReviewRequest(
            binding=binding,
            decision_reasons=("review",),
            recovery_limitations=("irreversible",),
        )
    )
    assert len(rendered) <= 160
    assert "\x1b" not in rendered and "\r" not in rendered and "\u202e" not in rendered

    protected_storage = ProtectedStorage()
    providers = SecurityProviderAccess(
        key_provider=KeyProvider(), protected_storage=protected_storage
    )
    reference = await providers.store_protected(
        b"runtime-protected-value", kind=ProtectedDataKind.CHECKPOINT
    )
    assert await providers.retrieve_protected(reference) == b"runtime-protected-value"
    await providers.delete_protected(reference)

    root = Path(sys.argv[2])
    journal_path = root / "runtime.sqlite3"
    journal = await TransactionJournal.open(journal_path, providers=providers)
    try:
        assert stat.S_IMODE(journal_path.stat().st_mode) == 0o600
    finally:
        await journal.close()

    receipts = root / "receipts.txt"
    pid_path = root / "server.pid"
    environment = {
        "MCP_CONTRACT_RECEIPTS": str(receipts),
        "MCP_CONTRACT_PID": str(pid_path),
    }
    server_script = Path(sys.argv[1])
    spec = LaunchSpec(
        executable=sys.executable,
        arguments=(str(server_script),),
        working_directory=str(root),
        allowed_environment_names=tuple(environment),
        max_runtime_seconds=10,
        max_message_bytes=1_048_576,
    )
    policy = LaunchPolicy(
        allowed_executables=(sys.executable,),
        allowed_working_directories=(str(root),),
        allowed_argument_vectors=((str(server_script),),),
    )
    budget = DeadlineBudget(
        total_seconds=5,
        stage_seconds={DeadlineStage.DISPATCH: 3},
    )
    listen_calls = []
    original_listen = socket.socket.listen

    def record_listen(sock, *args):
        listen_calls.append(args)
        return original_listen(sock, *args)

    socket.socket.listen = record_listen
    try:
        async with StdioMCPAdapter(spec, policy, budget, environment=environment) as adapter:
            server_pid = adapter.process_id
            tools = await adapter.list_tools()
            result = await adapter.call_tool("echo", {"value": "wheel"})
            assert "echo" in {tool.name for tool in tools.tools}
            assert result.content[0].data["text"] == "echo:wheel"
    finally:
        socket.socket.listen = original_listen

    assert listen_calls == []
    assert server_pid is not None
    try:
        os.kill(server_pid, 0)
    except ProcessLookupError:
        pass
    else:
        raise AssertionError("stdio server survived adapter shutdown")
    assert receipts.read_text(encoding="utf-8").splitlines() == ["echo"]


asyncio.run(main())
'''


def _installed_python(environment_dir: Path) -> Path:
    return environment_dir / (
        "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    )


@pytest.mark.parametrize(
    "python_executable",
    [sys.executable],
    ids=[f"py{sys.version_info.major}{sys.version_info.minor}"],
)
def test_built_wheel_exercises_public_local_runtime_surface(
    tmp_path: Path, python_executable: str
) -> None:
    """**Validates: Requirements 1.5, 14.1, 14.2, 14.3, 14.9**"""
    project_root = Path(__file__).resolve().parents[1]
    wheel_dir = tmp_path / "wheelhouse"
    subprocess.run(
        [
            python_executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--wheel-dir",
            str(wheel_dir),
            ".",
        ],
        cwd=project_root,
        check=True,
    )
    wheels = list(wheel_dir.glob("secureprotocol-*.whl"))
    assert len(wheels) == 1

    environment_dir = tmp_path / "installed"
    venv.EnvBuilder(with_pip=True).create(environment_dir)
    environment_python = _installed_python(environment_dir)
    subprocess.run(
        [
            str(environment_python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            str(wheels[0]),
        ],
        check=True,
    )

    smoke_script = tmp_path / "wheel_runtime_smoke.py"
    smoke_script.write_text(textwrap.dedent(_RUNTIME_SMOKE), encoding="utf-8")
    subprocess.run(
        [
            str(environment_python),
            "-I",
            str(smoke_script),
            str(project_root / "tests" / "fixtures" / "mcp_contract_server.py"),
            str(tmp_path),
        ],
        cwd=tmp_path,
        check=True,
        timeout=30,
    )
