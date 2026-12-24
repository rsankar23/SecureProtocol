"""Focused tests for LaunchSpec policy and hardened subprocess ownership."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from secureprotocol import (
    HardenedMCPProcess,
    LaunchDeniedError,
    LaunchPolicy,
    LaunchSpec,
    ModelValidationError,
    OutcomeStatus,
    validate_launch_spec,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _policy(
    working_directory: Path,
    *argument_vectors: tuple[str, ...],
) -> LaunchPolicy:
    return LaunchPolicy(
        allowed_executables=(sys.executable,),
        allowed_working_directories=(str(working_directory),),
        allowed_argument_vectors=argument_vectors,
    )


@pytest.mark.anyio
async def test_launch_uses_structured_argv_without_a_shell(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    real_create_subprocess_exec = asyncio.create_subprocess_exec
    observed: dict[str, Any] = {}

    async def spy_create_subprocess_exec(*argv: str, **kwargs: Any) -> Any:
        observed["argv"] = argv
        observed["kwargs"] = kwargs
        return await real_create_subprocess_exec(*argv, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spy_create_subprocess_exec)
    arguments = ("-c", "pass", "argument with spaces", "$(touch should-not-run)")
    spec = LaunchSpec(
        executable=sys.executable,
        arguments=arguments,
        working_directory=str(tmp_path),
    )

    process = await HardenedMCPProcess.launch(spec, _policy(tmp_path, arguments))
    result = await process.wait()

    assert observed["argv"] == (str(Path(sys.executable).resolve()), *arguments)
    assert "shell" not in observed["kwargs"]
    assert result.outcome_status is OutcomeStatus.NOT_DISPATCHED


@pytest.mark.parametrize("denied_field", ["executable", "working_directory", "arguments"])
def test_launch_policy_denies_unapproved_launch_fields(
    denied_field: str, tmp_path: Path
) -> None:
    approved_arguments = ("-c", "pass")
    spec_values: dict[str, Any] = {
        "executable": sys.executable,
        "arguments": approved_arguments,
        "working_directory": str(tmp_path),
    }
    policy = _policy(tmp_path, approved_arguments)

    if denied_field == "executable":
        spec_values["executable"] = "/bin/echo"
    elif denied_field == "working_directory":
        denied_directory = tmp_path / "denied"
        denied_directory.mkdir()
        spec_values["working_directory"] = str(denied_directory)
    else:
        spec_values["arguments"] = ("-c", "print('not approved')")

    with pytest.raises(LaunchDeniedError) as captured:
        validate_launch_spec(LaunchSpec(**spec_values), policy)

    assert captured.value.code.value == "launch_denied"


def test_launch_requires_absolute_executable_and_working_directory(tmp_path: Path) -> None:
    spec = LaunchSpec(
        executable="python",
        arguments=(),
        working_directory="relative-directory",
    )
    policy = LaunchPolicy(
        allowed_executables=(sys.executable,),
        allowed_working_directories=(str(tmp_path),),
        allowed_argument_vectors=((),),
    )

    with pytest.raises(LaunchDeniedError, match="absolute path"):
        validate_launch_spec(spec, policy)


@pytest.mark.anyio
async def test_child_receives_only_allowlisted_non_secureprotocol_environment(
    tmp_path: Path,
) -> None:
    script = (
        "import json, os; "
        "print(json.dumps(dict(os.environ), sort_keys=True), flush=True)"
    )
    arguments = ("-c", script)
    spec = LaunchSpec(
        executable=sys.executable,
        arguments=arguments,
        working_directory=str(tmp_path),
        allowed_environment_names=("SAFE_ALLOWED", "SECUREPROTOCOL_KEY"),
    )
    source_environment = {
        "SAFE_ALLOWED": "visible",
        "UNRELATED_AGENT_SECRET": "must-not-leak",
        "SECUREPROTOCOL_KEY": "key-material-must-not-leak",
    }

    process = await HardenedMCPProcess.launch(
        spec,
        _policy(tmp_path, arguments),
        environment=source_environment,
    )
    assert process.process.stdout is not None
    child_environment = json.loads((await process.process.stdout.readline()).decode())
    await process.wait()

    assert child_environment == {"SAFE_ALLOWED": "visible", "LC_CTYPE": "C.UTF-8"}
    identity_json = json.dumps(process.identity.to_dict(), sort_keys=True)
    assert process.identity.allowed_environment_names == ("SAFE_ALLOWED",)
    assert "visible" not in identity_json
    assert "must-not-leak" not in identity_json
    assert "key-material-must-not-leak" not in identity_json


def test_server_identity_is_stable_and_covers_launch_context(tmp_path: Path) -> None:
    first_arguments = ("-c", "pass")
    second_arguments = ("-c", "print('changed')")
    policy = _policy(tmp_path, first_arguments, second_arguments)
    first = LaunchSpec(
        executable=sys.executable,
        arguments=first_arguments,
        working_directory=str(tmp_path),
        allowed_environment_names=("LANG", "PATH"),
    )
    changed = LaunchSpec(
        executable=sys.executable,
        arguments=second_arguments,
        working_directory=str(tmp_path),
        allowed_environment_names=("LANG", "PATH"),
    )

    identity_one = validate_launch_spec(first, policy, environment={}).identity
    identity_two = validate_launch_spec(first, policy, environment={"PATH": "/secret"}).identity
    changed_identity = validate_launch_spec(changed, policy, environment={}).identity

    assert identity_one == identity_two
    assert identity_one.digest != changed_identity.digest
    assert identity_one.executable == str(Path(sys.executable).resolve())
    assert identity_one.arguments == first_arguments
    assert identity_one.working_directory == str(tmp_path.resolve())
    assert identity_one.allowed_environment_names == ("LANG", "PATH")


def test_property_22_regression_rejects_shrunk_empty_argument(
    tmp_path: Path,
) -> None:
    """Retain the minimized invalid-generator counterexample as a regression."""
    with pytest.raises(ModelValidationError, match="arguments must be a non-empty string"):
        LaunchSpec(
            executable=sys.executable,
            arguments=("",),
            working_directory=str(tmp_path),
        )


@given(
    arguments=st.lists(
        st.text(
            alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-./:=@$()",
            min_size=1,
            max_size=30,
        ).filter(lambda argument: bool(argument.strip())),
        max_size=6,
    ),
    safe_name_suffixes=st.lists(
        st.text(
            alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_",
            min_size=1,
            max_size=12,
        ),
        max_size=6,
        unique=True,
    ),
    secure_name_suffixes=st.lists(
        st.text(
            alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_",
            min_size=1,
            max_size=12,
        ),
        max_size=4,
        unique=True,
    ),
    value_tokens=st.lists(
        st.text(
            alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            min_size=1,
            max_size=16,
        ),
        min_size=1,
        max_size=6,
    ),
)
@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
def test_property_22_launch_configuration_cannot_widen_executable_context(
    arguments: list[str],
    safe_name_suffixes: list[str],
    secure_name_suffixes: list[str],
    value_tokens: list[str],
    tmp_path: Path,
) -> None:
    """Property 22: accepted launch context stays allowlisted and secret-free.

    **Validates: Requirements 15.2, 15.3, 15.4, 15.5**
    """
    argument_vector = tuple(arguments)
    safe_names = tuple(f"SAFE_{suffix}" for suffix in safe_name_suffixes)
    secureprotocol_names = tuple(
        f"SECUREPROTOCOL_{suffix}" for suffix in secure_name_suffixes
    )
    allowed_names = safe_names + secureprotocol_names
    token_cycle = [value_tokens[index % len(value_tokens)] for index in range(len(safe_names))]
    safe_values = {
        name: f"environment|allowed|{token}"
        for name, token in zip(safe_names, token_cycle, strict=True)
    }
    secureprotocol_values = {
        name: f"environment|key-material|{value_tokens[index % len(value_tokens)]}"
        for index, name in enumerate(secureprotocol_names)
    }
    unrelated_credentials = {
        "AWS_SECRET_ACCESS_KEY": "environment|unrelated-aws-credential",
        "OPENAI_API_KEY": "environment|unrelated-agent-credential",
    }
    inherited_environment = {
        **safe_values,
        **secureprotocol_values,
        **unrelated_credentials,
    }
    spec = LaunchSpec(
        executable=sys.executable,
        arguments=argument_vector,
        working_directory=str(tmp_path),
        allowed_environment_names=allowed_names,
    )
    changed_arguments = (*argument_vector, "__identity_context_changed__")
    policy = _policy(tmp_path, argument_vector, changed_arguments)

    validated = validate_launch_spec(spec, policy, environment=inherited_environment)
    changed_values = {name: f"changed-{value}" for name, value in inherited_environment.items()}
    same_context = validate_launch_spec(spec, policy, environment=changed_values)
    changed_context = validate_launch_spec(
        LaunchSpec(
            executable=sys.executable,
            arguments=changed_arguments,
            working_directory=str(tmp_path),
            allowed_environment_names=allowed_names,
        ),
        policy,
        environment=inherited_environment,
    )

    assert validated.executable == str(Path(sys.executable).resolve())
    assert validated.arguments == argument_vector
    assert validated.working_directory == str(tmp_path.resolve())
    assert dict(validated.environment) == safe_values
    assert validated.identity.allowed_environment_names == tuple(sorted(safe_names))
    assert validated.identity == same_context.identity
    assert validated.identity.digest != changed_context.identity.digest
    assert len(validated.identity.digest) == 64
    assert set(validated.identity.digest) <= set("0123456789abcdef")

    serialized_identity = json.dumps(validated.identity.to_dict(), sort_keys=True)
    prohibited_values = tuple(inherited_environment.values())
    assert all(value not in serialized_identity for value in prohibited_values)
    assert all(name not in serialized_identity for name in secureprotocol_names)
    assert all(name not in serialized_identity for name in unrelated_credentials)


@pytest.mark.anyio
async def test_noisy_stderr_is_drained_bounded_and_audited(tmp_path: Path) -> None:
    arguments = ("-c", "import sys; sys.stderr.buffer.write(b'x' * 200000); sys.stderr.flush()")
    spec = LaunchSpec(
        executable=sys.executable,
        arguments=arguments,
        working_directory=str(tmp_path),
        max_runtime_seconds=5,
        max_stderr_bytes=64,
        max_stderr_bytes_per_second=32,
    )

    process = await HardenedMCPProcess.launch(spec, _policy(tmp_path, arguments))
    result = await process.wait()

    assert result.return_code == 0
    assert result.stderr_truncated is True
    assert len(result.stderr) <= 64
    assert {event.reason_code for event in process.audit_events} == {
        "mcp_stderr_limit_exceeded"
    }
    assert all("x" * 100 not in json.dumps(event.to_dict()) for event in process.audit_events)


@pytest.mark.anyio
async def test_runtime_bound_terminates_process_and_classifies_ambiguous_side_effect(
    tmp_path: Path,
) -> None:
    arguments = ("-c", "import time; time.sleep(30)")
    spec = LaunchSpec(
        executable=sys.executable,
        arguments=arguments,
        working_directory=str(tmp_path),
        max_runtime_seconds=0.1,
    )
    process = await HardenedMCPProcess.launch(spec, _policy(tmp_path, arguments))
    pid = process.process.pid
    process.note_dispatch_started(side_effecting=True)

    result = await asyncio.wait_for(process.wait(), timeout=3)

    assert result.reason_code == "mcp_runtime_limit_exceeded"
    assert result.outcome_status is OutcomeStatus.UNKNOWN
    assert process.process.returncode is not None
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert "mcp_runtime_limit_exceeded" in {
        event.reason_code for event in process.audit_events
    }


@pytest.mark.anyio
async def test_context_manager_reaps_long_lived_process_after_exception(tmp_path: Path) -> None:
    arguments = ("-c", "import time; time.sleep(30)")
    spec = LaunchSpec(
        executable=sys.executable,
        arguments=arguments,
        working_directory=str(tmp_path),
        max_runtime_seconds=30,
    )
    process = await HardenedMCPProcess.launch(spec, _policy(tmp_path, arguments))

    with pytest.raises(RuntimeError, match="caller failed"):
        async with process:
            raise RuntimeError("caller failed")

    assert process.process.returncode is not None
    result = await process.wait()
    assert result.reason_code == "server_process_closed"
    assert result.outcome_status is OutcomeStatus.NOT_DISPATCHED
