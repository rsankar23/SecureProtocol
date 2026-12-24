"""Validated, bounded launch of untrusted local MCP server subprocesses."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import stat
from types import MappingProxyType
from typing import Any
from uuid import uuid4

from .errors import LaunchDeniedError
from .models import AuditEvent, AuditEventType, LaunchSpec, OutcomeStatus

AuditSink = Callable[[AuditEvent], Awaitable[None] | None]


@dataclass(frozen=True, slots=True)
class LaunchPolicy:
    """Exact local allowlist for one or more approved server launch shapes.

    Executables and working directories are compared after canonical path
    resolution. Argument vectors are matched exactly; an empty collection does
    not permit any argument vector.
    """

    allowed_executables: tuple[str, ...]
    allowed_working_directories: tuple[str, ...]
    allowed_argument_vectors: tuple[tuple[str, ...], ...]

    def __post_init__(self) -> None:
        for field_name in ("allowed_executables", "allowed_working_directories"):
            value = getattr(self, field_name)
            if isinstance(value, str) or not isinstance(value, (tuple, list)):
                raise LaunchDeniedError(f"{field_name} must be a sequence")
            normalized: list[str] = []
            for item in value:
                if not isinstance(item, str) or not item or "\x00" in item:
                    raise LaunchDeniedError(f"{field_name} contains an invalid path")
                normalized.append(item)
            object.__setattr__(self, field_name, tuple(normalized))

        vectors = self.allowed_argument_vectors
        if not isinstance(vectors, (tuple, list)):
            raise LaunchDeniedError("allowed_argument_vectors must be a sequence")
        normalized_vectors: list[tuple[str, ...]] = []
        for vector in vectors:
            if isinstance(vector, str) or not isinstance(vector, (tuple, list)):
                raise LaunchDeniedError("allowed_argument_vectors contains an invalid vector")
            normalized_vector: list[str] = []
            for argument in vector:
                if not isinstance(argument, str) or "\x00" in argument:
                    raise LaunchDeniedError("allowed_argument_vectors contains an invalid argument")
                normalized_vector.append(argument)
            normalized_vectors.append(tuple(normalized_vector))
        object.__setattr__(self, "allowed_argument_vectors", tuple(normalized_vectors))


@dataclass(frozen=True, slots=True)
class ServerIdentity:
    """Stable, secret-free identity inputs for an approved MCP server."""

    executable: str
    arguments: tuple[str, ...]
    working_directory: str
    allowed_environment_names: tuple[str, ...]
    executable_device: int
    executable_inode: int
    executable_size: int
    executable_mtime_ns: int
    digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "executable": self.executable,
            "arguments": list(self.arguments),
            "working_directory": self.working_directory,
            "allowed_environment_names": list(self.allowed_environment_names),
            "executable_metadata": {
                "device": self.executable_device,
                "inode": self.executable_inode,
                "size": self.executable_size,
                "mtime_ns": self.executable_mtime_ns,
            },
            "digest": self.digest,
        }


@dataclass(frozen=True, slots=True)
class ProcessResult:
    """Bounded process termination details with dispatch-safe classification."""

    return_code: int
    reason_code: str
    stderr: bytes
    stderr_truncated: bool
    outcome_status: OutcomeStatus


@dataclass(frozen=True, slots=True)
class _ValidatedLaunch:
    executable: str
    arguments: tuple[str, ...]
    working_directory: str
    environment: Mapping[str, str] = field(repr=False)
    identity: ServerIdentity


class HardenedMCPProcess:
    """Own an MCP subprocess and enforce output, runtime, and cleanup bounds."""

    def __init__(
        self,
        *,
        process: asyncio.subprocess.Process,
        spec: LaunchSpec,
        identity: ServerIdentity,
        session_id: str,
        audit_sink: AuditSink | None,
        termination_grace_seconds: float,
    ) -> None:
        self._process = process
        self._spec = spec
        self._identity = identity
        self._session_id = session_id
        self._audit_sink = audit_sink
        self._termination_grace_seconds = termination_grace_seconds
        self._audit_events: list[AuditEvent] = []
        self._stderr = bytearray()
        self._stderr_truncated = False
        self._stderr_limit_reported = False
        self._termination_reason: str | None = None
        self._side_effecting_dispatch_started = False
        self._outcome_verified = False
        self._result: ProcessResult | None = None
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        self._runtime_task = asyncio.create_task(self._enforce_runtime())

    @classmethod
    async def launch(
        cls,
        spec: LaunchSpec,
        policy: LaunchPolicy,
        *,
        environment: Mapping[str, str] | None = None,
        session_id: str = "launch-session",
        audit_sink: AuditSink | None = None,
        termination_grace_seconds: float = 0.5,
    ) -> HardenedMCPProcess:
        """Validate and start a process using only structured subprocess arguments."""

        if not isinstance(session_id, str) or not session_id.strip():
            raise LaunchDeniedError("session_id must be a non-empty string")
        if (
            isinstance(termination_grace_seconds, bool)
            or not isinstance(termination_grace_seconds, (int, float))
            or termination_grace_seconds <= 0
        ):
            raise LaunchDeniedError("termination_grace_seconds must be positive")

        validated = validate_launch_spec(spec, policy, environment=environment)
        try:
            process = await asyncio.create_subprocess_exec(
                validated.executable,
                *validated.arguments,
                cwd=validated.working_directory,
                env=dict(validated.environment),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=spec.max_message_bytes,
                start_new_session=True,
            )
        except (OSError, ValueError):
            raise LaunchDeniedError("The approved MCP server could not be started") from None

        return cls(
            process=process,
            spec=spec,
            identity=validated.identity,
            session_id=session_id,
            audit_sink=audit_sink,
            termination_grace_seconds=float(termination_grace_seconds),
        )

    @property
    def identity(self) -> ServerIdentity:
        return self._identity

    @property
    def process(self) -> asyncio.subprocess.Process:
        """Return the owned process for the internal stdio adapter."""

        return self._process

    @property
    def audit_events(self) -> tuple[AuditEvent, ...]:
        return tuple(self._audit_events)

    def note_dispatch_started(self, *, side_effecting: bool) -> None:
        """Record dispatch state used when process failure makes outcome ambiguous."""

        if not isinstance(side_effecting, bool):
            raise TypeError("side_effecting must be a boolean")
        self._side_effecting_dispatch_started = side_effecting
        self._outcome_verified = False

    def note_outcome_verified(self) -> None:
        """Record that an operation outcome arrived before process termination."""

        self._outcome_verified = True

    async def wait(self) -> ProcessResult:
        """Wait for exit and return bounded, security-relevant process details."""

        if self._result is not None:
            return self._result
        return_code = await self._process.wait()
        if not self._runtime_task.done():
            self._runtime_task.cancel()
        await _ignore_cancelled(self._runtime_task)
        await self._stderr_task

        if self._side_effecting_dispatch_started and not self._outcome_verified:
            outcome_status = OutcomeStatus.UNKNOWN
        elif not self._side_effecting_dispatch_started:
            outcome_status = OutcomeStatus.NOT_DISPATCHED
        elif self._outcome_verified:
            outcome_status = OutcomeStatus.SUCCEEDED
        else:
            outcome_status = OutcomeStatus.FAILED

        self._result = ProcessResult(
            return_code=return_code,
            reason_code=self._termination_reason or "server_process_exited",
            stderr=bytes(self._stderr),
            stderr_truncated=self._stderr_truncated,
            outcome_status=outcome_status,
        )
        return self._result

    async def close(self) -> ProcessResult:
        """Terminate and reap the process even when the closing task is cancelled."""

        cleanup = asyncio.create_task(self._close_impl())
        try:
            return await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise

    async def _close_impl(self) -> ProcessResult:
        if self._result is not None:
            return self._result
        if self._process.stdin is not None:
            self._process.stdin.close()
        if self._process.returncode is None:
            self._termination_reason = self._termination_reason or "server_process_closed"
            await self._terminate_process()
        return await self.wait()

    async def __aenter__(self) -> HardenedMCPProcess:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    async def _drain_stderr(self) -> None:
        stderr = self._process.stderr
        if stderr is None:
            return
        loop = asyncio.get_running_loop()
        window_started = loop.time()
        observed_in_window = 0

        while True:
            chunk = await stderr.read(8192)
            if not chunk:
                return
            now = loop.time()
            if now - window_started >= 1.0:
                window_started = now
                observed_in_window = 0

            rate_remaining = max(
                0, self._spec.max_stderr_bytes_per_second - observed_in_window
            )
            total_remaining = max(0, self._spec.max_stderr_bytes - len(self._stderr))
            retained = min(len(chunk), rate_remaining, total_remaining)
            if retained:
                self._stderr.extend(chunk[:retained])
            observed_in_window += len(chunk)

            if retained < len(chunk):
                self._stderr_truncated = True
                if not self._stderr_limit_reported:
                    self._stderr_limit_reported = True
                    await self._record_audit(
                        "mcp_stderr_limit_exceeded",
                        {
                            "max_stderr_bytes": self._spec.max_stderr_bytes,
                            "max_stderr_bytes_per_second": (
                                self._spec.max_stderr_bytes_per_second
                            ),
                        },
                    )

    async def _enforce_runtime(self) -> None:
        await asyncio.sleep(self._spec.max_runtime_seconds)
        if self._process.returncode is not None:
            return
        self._termination_reason = "mcp_runtime_limit_exceeded"
        await self._record_audit(
            "mcp_runtime_limit_exceeded",
            {"max_runtime_seconds": self._spec.max_runtime_seconds},
        )
        await self._terminate_process()

    async def _terminate_process(self) -> None:
        if self._process.returncode is not None:
            return
        try:
            self._process.terminate()
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(
                self._process.wait(), timeout=self._termination_grace_seconds
            )
        except TimeoutError:
            try:
                self._process.kill()
            except ProcessLookupError:
                pass
            await self._process.wait()

    async def _record_audit(self, reason_code: str, metadata: Mapping[str, Any]) -> None:
        event = AuditEvent(
            event_id=str(uuid4()),
            session_id=self._session_id,
            timestamp=datetime.now(timezone.utc),
            event_type=AuditEventType.CONTROL_FAILURE,
            reason_code=reason_code,
            metadata=metadata,
        )
        self._audit_events.append(event)
        if self._audit_sink is not None:
            try:
                result = self._audit_sink(event)
                if inspect.isawaitable(result):
                    await result
            except Exception:
                # An optional external sink must not disable runtime enforcement
                # or unbounded-output draining.
                pass


def validate_launch_spec(
    spec: LaunchSpec,
    policy: LaunchPolicy,
    *,
    environment: Mapping[str, str] | None = None,
) -> _ValidatedLaunch:
    """Apply exact launch policy and produce a minimal child environment."""

    if not isinstance(spec, LaunchSpec) or not isinstance(policy, LaunchPolicy):
        raise LaunchDeniedError("A valid LaunchSpec and LaunchPolicy are required")

    executable = _resolve_executable(spec.executable)
    allowed_executables = {_resolve_executable(item) for item in policy.allowed_executables}
    if executable not in allowed_executables:
        raise LaunchDeniedError("The MCP server executable is not allowed")

    working_directory = _resolve_working_directory(
        spec.working_directory if spec.working_directory is not None else os.getcwd()
    )
    allowed_working_directories = {
        _resolve_working_directory(item) for item in policy.allowed_working_directories
    }
    if working_directory not in allowed_working_directories:
        raise LaunchDeniedError("The MCP server working directory is not allowed")

    if spec.arguments not in policy.allowed_argument_vectors:
        raise LaunchDeniedError("The MCP server argument vector is not allowed")

    source_environment = os.environ if environment is None else environment
    child_environment: dict[str, str] = {}
    for name in spec.allowed_environment_names:
        if name.startswith("SECUREPROTOCOL_"):
            continue
        value = source_environment.get(name)
        if value is not None:
            if not isinstance(value, str) or "\x00" in value:
                raise LaunchDeniedError("An allowed environment value is invalid")
            child_environment[name] = value

    identity = _server_identity(
        executable=executable,
        arguments=spec.arguments,
        working_directory=working_directory,
        environment_names=tuple(
            sorted(
                name
                for name in spec.allowed_environment_names
                if not name.startswith("SECUREPROTOCOL_")
            )
        ),
    )
    return _ValidatedLaunch(
        executable=executable,
        arguments=spec.arguments,
        working_directory=working_directory,
        environment=MappingProxyType(child_environment),
        identity=identity,
    )


def _resolve_executable(value: str) -> str:
    try:
        path = Path(value)
        if not path.is_absolute():
            raise LaunchDeniedError("The MCP server executable must be an absolute path")
        resolved = path.resolve(strict=True)
        metadata = resolved.stat()
    except (OSError, RuntimeError):
        raise LaunchDeniedError("The MCP server executable is unavailable") from None
    if not stat.S_ISREG(metadata.st_mode) or not os.access(resolved, os.X_OK):
        raise LaunchDeniedError("The MCP server executable is not executable")
    return str(resolved)


def _resolve_working_directory(value: str) -> str:
    try:
        path = Path(value)
        if not path.is_absolute():
            raise LaunchDeniedError("The MCP server working directory must be absolute")
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError):
        raise LaunchDeniedError("The MCP server working directory is unavailable") from None
    if not resolved.is_dir():
        raise LaunchDeniedError("The MCP server working directory is not a directory")
    return str(resolved)


def _server_identity(
    *,
    executable: str,
    arguments: Sequence[str],
    working_directory: str,
    environment_names: Sequence[str],
) -> ServerIdentity:
    metadata = os.stat(executable, follow_symlinks=False)
    identity_inputs = {
        "executable": executable,
        "arguments": list(arguments),
        "working_directory": working_directory,
        "allowed_environment_names": list(environment_names),
        "executable_metadata": {
            "device": metadata.st_dev,
            "inode": metadata.st_ino,
            "size": metadata.st_size,
            "mtime_ns": metadata.st_mtime_ns,
        },
    }
    canonical = json.dumps(
        identity_inputs, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return ServerIdentity(
        executable=executable,
        arguments=tuple(arguments),
        working_directory=working_directory,
        allowed_environment_names=tuple(environment_names),
        executable_device=metadata.st_dev,
        executable_inode=metadata.st_ino,
        executable_size=metadata.st_size,
        executable_mtime_ns=metadata.st_mtime_ns,
        digest=hashlib.sha256(canonical).hexdigest(),
    )


async def _ignore_cancelled(task: asyncio.Task[Any]) -> None:
    try:
        await task
    except asyncio.CancelledError:
        pass


__all__ = [
    "AuditSink",
    "HardenedMCPProcess",
    "LaunchPolicy",
    "ProcessResult",
    "ServerIdentity",
    "validate_launch_spec",
]
