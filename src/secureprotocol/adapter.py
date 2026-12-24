"""Official MCP SDK adapter over SecureProtocol's hardened stdio process."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum
import math
import time
from types import MappingProxyType
from typing import Any, TypeVar

import anyio
from mcp import ClientSession, types as mcp_types
from mcp.shared.message import SessionMessage

from .errors import ErrorCode, SecureProtocolError
from .launch import HardenedMCPProcess, LaunchPolicy, ServerIdentity
from .models import DeadlineBudget, DeadlineStage, LaunchSpec, OutcomeStatus


class DispatchCertainty(StrEnum):
    """What the adapter can prove about an operation request."""

    PROVEN_NOT_DISPATCHED = "proven_not_dispatched"
    MAY_HAVE_DISPATCHED = "may_have_dispatched"


class MCPAdapterError(SecureProtocolError):
    """A bounded adapter failure carrying dispatch certainty."""

    default_code = ErrorCode.SERVER_FAILURE

    def __init__(
        self,
        message: str,
        *,
        dispatch_certainty: DispatchCertainty,
        reason_code: str,
        operation_id: str | None = None,
        code: ErrorCode | None = None,
    ) -> None:
        self.dispatch_certainty = DispatchCertainty(dispatch_certainty)
        self.reason_code = reason_code
        self.outcome_status = (
            OutcomeStatus.NOT_DISPATCHED
            if self.dispatch_certainty is DispatchCertainty.PROVEN_NOT_DISPATCHED
            else OutcomeStatus.UNKNOWN
        )
        super().__init__(
            message,
            operation_id=operation_id,
            retryable=False,
            code=code,
        )


class MCPRequestCancelledError(asyncio.CancelledError):
    """Cancellation result that preserves dispatch ambiguity for reconciliation."""

    def __init__(
        self,
        *,
        dispatch_certainty: DispatchCertainty,
        operation_id: str | None = None,
    ) -> None:
        self.dispatch_certainty = DispatchCertainty(dispatch_certainty)
        self.operation_id = operation_id
        self.outcome_status = (
            OutcomeStatus.NOT_DISPATCHED
            if self.dispatch_certainty is DispatchCertainty.PROVEN_NOT_DISPATCHED
            else OutcomeStatus.UNKNOWN
        )
        self.code = (
            ErrorCode.DEADLINE_EXCEEDED
            if self.outcome_status is OutcomeStatus.NOT_DISPATCHED
            else ErrorCode.OUTCOME_UNKNOWN
        )
        super().__init__("The MCP operation was cancelled")


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str | None
    input_schema: Mapping[str, Any]
    output_schema: Mapping[str, Any] | None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class InspectionMetadata:
    """Public, content-free metadata describing mediated inspection."""

    operation_id: str | None = None
    truncated: bool = False
    truncation_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.operation_id is not None and (
            not isinstance(self.operation_id, str) or not self.operation_id.strip()
        ):
            raise ValueError("operation_id must be a non-empty string when supplied")
        if not isinstance(self.truncated, bool):
            raise ValueError("truncated must be a boolean")
        reasons = tuple(self.truncation_reasons)
        if any(not isinstance(reason, str) or not reason for reason in reasons):
            raise ValueError("truncation_reasons must contain non-empty strings")
        if self.truncated != bool(reasons):
            raise ValueError("truncated must agree with truncation_reasons")
        object.__setattr__(self, "truncation_reasons", reasons)


@dataclass(frozen=True, slots=True)
class ToolPage:
    tools: tuple[ToolDefinition, ...]
    next_cursor: str | None
    inspection: InspectionMetadata = field(default_factory=InspectionMetadata)


@dataclass(frozen=True, slots=True)
class ResourceDefinition:
    uri: str
    name: str
    description: str | None
    mime_type: str | None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ResourcePage:
    resources: tuple[ResourceDefinition, ...]
    next_cursor: str | None
    inspection: InspectionMetadata = field(default_factory=InspectionMetadata)


@dataclass(frozen=True, slots=True)
class PromptDefinition:
    name: str
    description: str | None
    arguments: tuple[Mapping[str, Any], ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PromptPage:
    prompts: tuple[PromptDefinition, ...]
    next_cursor: str | None
    inspection: InspectionMetadata = field(default_factory=InspectionMetadata)


@dataclass(frozen=True, slots=True)
class ContentBlock:
    """SDK-independent immutable representation of one MCP content block."""

    data: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class ToolCallResult:
    content: tuple[ContentBlock, ...]
    structured_content: Any | None
    is_error: bool
    metadata: Mapping[str, Any] = field(default_factory=dict)
    inspection: InspectionMetadata = field(default_factory=InspectionMetadata)


@dataclass(frozen=True, slots=True)
class ResourceReadResult:
    contents: tuple[ContentBlock, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    inspection: InspectionMetadata = field(default_factory=InspectionMetadata)


@dataclass(frozen=True, slots=True)
class PromptMessage:
    role: str
    content: ContentBlock
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PromptGetResult:
    description: str | None
    messages: tuple[PromptMessage, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    inspection: InspectionMetadata = field(default_factory=InspectionMetadata)


@dataclass(slots=True)
class _DispatchTracker:
    side_effecting: bool
    write_started: bool = False
    write_completed: bool = False

    @property
    def certainty(self) -> DispatchCertainty:
        if self.write_started:
            return DispatchCertainty.MAY_HAVE_DISPATCHED
        return DispatchCertainty.PROVEN_NOT_DISPATCHED


ResultT = TypeVar("ResultT")
ConvertedT = TypeVar("ConvertedT")


class StdioMCPAdapter:
    """Wrap ``mcp.ClientSession`` without exposing its raw session or transport.

    Requests are serialized so the transport can bind each wire write to one
    dispatch tracker. The adapter never retries a request. Once writing starts,
    timeout, cancellation, or connection loss is reported as potentially
    dispatched, and the session is closed to prevent late-response reuse.
    """

    def __init__(
        self,
        launch_spec: LaunchSpec,
        launch_policy: LaunchPolicy,
        deadline_budget: DeadlineBudget,
        *,
        environment: Mapping[str, str] | None = None,
        session_id: str = "mcp-session",
    ) -> None:
        if not isinstance(launch_spec, LaunchSpec):
            raise TypeError("launch_spec must be a LaunchSpec")
        if not isinstance(launch_policy, LaunchPolicy):
            raise TypeError("launch_policy must be a LaunchPolicy")
        if not isinstance(deadline_budget, DeadlineBudget):
            raise TypeError("deadline_budget must be a DeadlineBudget")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")

        self._launch_spec = launch_spec
        self._launch_policy = launch_policy
        self._default_budget = deadline_budget
        self._environment = environment
        self._session_id = session_id
        self._process: HardenedMCPProcess | None = None
        self._session: ClientSession | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._writer_task: asyncio.Task[None] | None = None
        self._session_owner_task: asyncio.Task[None] | None = None
        self._session_ready: asyncio.Future[Mapping[str, Any]] | None = None
        self._session_close_event: asyncio.Event | None = None
        self._inbound_send: Any = None
        self._inbound_receive: Any = None
        self._outbound_send: Any = None
        self._outbound_receive: Any = None
        self._active_dispatch: _DispatchTracker | None = None
        self._operation_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._closing = False
        self._closed = False
        self._started = False
        self._transport_error_sent = False
        self._initialize_result: Mapping[str, Any] | None = None

    @property
    def server_identity(self) -> ServerIdentity:
        if self._process is None:
            raise RuntimeError("The adapter has not started")
        return self._process.identity

    @property
    def initialize_result(self) -> Mapping[str, Any]:
        if self._initialize_result is None:
            raise RuntimeError("The adapter has not initialized")
        return self._initialize_result

    @property
    def process_id(self) -> int | None:
        return None if self._process is None else self._process.process.pid

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_active(self) -> bool:
        """Return whether an initialized session can accept operations."""

        return self._started and not self._closed and self._session is not None

    async def start(self) -> StdioMCPAdapter:
        """Launch, initialize, and return this adapter."""

        if self._closed:
            raise RuntimeError("A closed adapter cannot be restarted")
        if self._started:
            return self

        self._process = await HardenedMCPProcess.launch(
            self._launch_spec,
            self._launch_policy,
            environment=self._environment,
            session_id=self._session_id,
        )
        self._inbound_send, self._inbound_receive = anyio.create_memory_object_stream(0)
        self._outbound_send, self._outbound_receive = anyio.create_memory_object_stream(0)
        self._reader_task = asyncio.create_task(self._read_stdout())
        self._writer_task = asyncio.create_task(self._write_stdin())
        loop = asyncio.get_running_loop()
        self._session_ready = loop.create_future()
        self._session_close_event = asyncio.Event()
        self._session_owner_task = asyncio.create_task(
            self._run_sdk_session(self._timeout_for(self._default_budget))
        )

        try:
            self._initialize_result = await asyncio.shield(self._session_ready)
        except BaseException as exc:
            await self._cleanup_after_failure()
            if isinstance(exc, asyncio.CancelledError):
                raise
            if isinstance(exc, MCPAdapterError):
                raise
            raise MCPAdapterError(
                "The MCP server session could not be initialized",
                dispatch_certainty=DispatchCertainty.PROVEN_NOT_DISPATCHED,
                reason_code="mcp_initialization_failed",
            ) from None

        self._started = True
        return self

    async def _run_sdk_session(self, timeout: float) -> None:
        """Own the SDK context in one task so cancellation cannot cross tasks."""

        assert self._session_ready is not None
        assert self._session_close_event is not None
        try:
            async with ClientSession(
                self._inbound_receive, self._outbound_send
            ) as session:
                self._session = session
                async with asyncio.timeout(timeout):
                    initialized = await session.initialize()
                if not self._session_ready.done():
                    self._session_ready.set_result(
                        _freeze_mapping(_model_dump(initialized))
                    )
                await self._session_close_event.wait()
        except BaseException as exc:
            if not self._session_ready.done():
                self._session_ready.set_exception(exc)
        finally:
            self._session = None

    async def close(self) -> None:
        """Close SDK state, transport streams, and the owned subprocess."""

        async with self._close_lock:
            if self._closed:
                return
            self._closing = True

            if self._session_close_event is not None:
                self._session_close_event.set()
            if self._session_owner_task is not None:
                try:
                    await asyncio.wait_for(
                        asyncio.shield(self._session_owner_task), timeout=1.0
                    )
                except BaseException:
                    if not self._session_owner_task.done():
                        self._session_owner_task.cancel()
                    await asyncio.gather(
                        self._session_owner_task, return_exceptions=True
                    )

            for stream in (
                self._outbound_send,
                self._outbound_receive,
                self._inbound_send,
                self._inbound_receive,
            ):
                if stream is not None:
                    with suppress(BaseException):
                        await stream.aclose()

            tasks = [
                task
                for task in (self._reader_task, self._writer_task)
                if task is not None
            ]
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

            if self._process is not None:
                with suppress(BaseException):
                    await self._process.close()

            self._closed = True
            self._closing = False

    async def __aenter__(self) -> StdioMCPAdapter:
        return await self.start()

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    async def list_tools(
        self, cursor: str | None = None, *, deadline_budget: DeadlineBudget | None = None
    ) -> ToolPage:
        return await self._invoke(
            "list_tools",
            lambda session: session.list_tools(cursor=cursor),
            _convert_tool_page,
            deadline_budget,
            side_effecting=False,
        )

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        deadline_budget: DeadlineBudget | None = None,
        operation_id: str | None = None,
    ) -> ToolCallResult:
        copied_arguments = None if arguments is None else dict(arguments)
        return await self._invoke(
            "call_tool",
            lambda session: session.call_tool(name, copied_arguments),
            _convert_tool_result,
            deadline_budget,
            side_effecting=True,
            operation_id=operation_id,
        )

    async def list_resources(
        self, cursor: str | None = None, *, deadline_budget: DeadlineBudget | None = None
    ) -> ResourcePage:
        return await self._invoke(
            "list_resources",
            lambda session: session.list_resources(cursor=cursor),
            _convert_resource_page,
            deadline_budget,
            side_effecting=False,
        )

    async def read_resource(
        self, uri: str, *, deadline_budget: DeadlineBudget | None = None
    ) -> ResourceReadResult:
        return await self._invoke(
            "read_resource",
            lambda session: session.read_resource(uri),
            _convert_resource_result,
            deadline_budget,
            side_effecting=False,
        )

    async def list_prompts(
        self, cursor: str | None = None, *, deadline_budget: DeadlineBudget | None = None
    ) -> PromptPage:
        return await self._invoke(
            "list_prompts",
            lambda session: session.list_prompts(cursor=cursor),
            _convert_prompt_page,
            deadline_budget,
            side_effecting=False,
        )

    async def get_prompt(
        self,
        name: str,
        arguments: Mapping[str, str] | None = None,
        *,
        deadline_budget: DeadlineBudget | None = None,
    ) -> PromptGetResult:
        copied_arguments = None if arguments is None else dict(arguments)
        return await self._invoke(
            "get_prompt",
            lambda session: session.get_prompt(name, copied_arguments),
            _convert_prompt_result,
            deadline_budget,
            side_effecting=False,
        )

    async def _invoke(
        self,
        operation_name: str,
        call: Callable[[ClientSession], Awaitable[ResultT]],
        convert: Callable[[ResultT], ConvertedT],
        deadline_budget: DeadlineBudget | None,
        *,
        side_effecting: bool,
        operation_id: str | None = None,
    ) -> ConvertedT:
        if not self._started or self._session is None or self._closed:
            raise MCPAdapterError(
                "The MCP adapter is not active",
                dispatch_certainty=DispatchCertainty.PROVEN_NOT_DISPATCHED,
                reason_code="mcp_session_not_active",
                operation_id=operation_id,
            )

        budget = deadline_budget or self._default_budget
        async with self._operation_lock:
            try:
                timeout = self._timeout_for(budget)
            except MCPAdapterError:
                raise

            tracker = _DispatchTracker(side_effecting=side_effecting)
            self._active_dispatch = tracker
            try:
                async with asyncio.timeout(timeout):
                    result = await call(self._session)
            except TimeoutError:
                certainty = tracker.certainty
                await self._cleanup_after_failure()
                raise MCPAdapterError(
                    f"The MCP {operation_name} deadline expired",
                    dispatch_certainty=certainty,
                    reason_code="mcp_operation_deadline_exceeded",
                    operation_id=operation_id,
                    code=(
                        ErrorCode.OUTCOME_UNKNOWN
                        if certainty is DispatchCertainty.MAY_HAVE_DISPATCHED
                        else ErrorCode.DEADLINE_EXCEEDED
                    ),
                ) from None
            except asyncio.CancelledError:
                certainty = tracker.certainty
                await self._cleanup_after_failure()
                raise MCPRequestCancelledError(
                    dispatch_certainty=certainty,
                    operation_id=operation_id,
                ) from None
            except BaseException:
                certainty = tracker.certainty
                await self._cleanup_after_failure()
                raise MCPAdapterError(
                    f"The MCP {operation_name} operation failed",
                    dispatch_certainty=certainty,
                    reason_code="mcp_connection_lost",
                    operation_id=operation_id,
                    code=(
                        ErrorCode.OUTCOME_UNKNOWN
                        if certainty is DispatchCertainty.MAY_HAVE_DISPATCHED
                        else ErrorCode.SERVER_FAILURE
                    ),
                ) from None
            finally:
                self._active_dispatch = None

            if side_effecting and self._process is not None:
                self._process.note_outcome_verified()
            return convert(result)

    def _timeout_for(self, budget: DeadlineBudget) -> float:
        if not isinstance(budget, DeadlineBudget):
            raise MCPAdapterError(
                "A valid DeadlineBudget is required",
                dispatch_certainty=DispatchCertainty.PROVEN_NOT_DISPATCHED,
                reason_code="mcp_deadline_invalid",
                code=ErrorCode.DEADLINE_EXCEEDED,
            )
        dispatch = budget.stage_seconds.get(DeadlineStage.DISPATCH)
        if dispatch is None:
            raise MCPAdapterError(
                "The DeadlineBudget has no dispatch stage",
                dispatch_certainty=DispatchCertainty.PROVEN_NOT_DISPATCHED,
                reason_code="mcp_dispatch_budget_missing",
                code=ErrorCode.DEADLINE_EXCEEDED,
            )
        stage_allowance = dispatch
        now = time.monotonic()
        started = budget.started_at_monotonic
        remaining = budget.total_seconds if started is None else budget.total_seconds - (now - started)
        timeout = min(stage_allowance, remaining)
        if not math.isfinite(timeout) or timeout <= 0:
            raise MCPAdapterError(
                "The MCP operation deadline has already expired",
                dispatch_certainty=DispatchCertainty.PROVEN_NOT_DISPATCHED,
                reason_code="mcp_deadline_exceeded_before_dispatch",
                code=ErrorCode.DEADLINE_EXCEEDED,
            )
        return timeout

    async def _read_stdout(self) -> None:
        assert self._process is not None
        stdout = self._process.process.stdout
        if stdout is None:
            await self._signal_transport_error(ConnectionError("MCP stdout is unavailable"))
            return
        try:
            while True:
                raw = await stdout.readline()
                if not raw:
                    if not self._closing:
                        await self._signal_transport_error(
                            ConnectionError("The MCP server closed stdout")
                        )
                    return
                if len(raw) > self._launch_spec.max_message_bytes:
                    await self._signal_transport_error(
                        ValueError("The MCP server message exceeded the configured bound")
                    )
                    return
                try:
                    message = mcp_types.JSONRPCMessage.model_validate_json(raw)
                except Exception:
                    await self._signal_transport_error(
                        ValueError("The MCP server emitted an invalid protocol message")
                    )
                    return
                await self._inbound_send.send(SessionMessage(message))
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            if not self._closing:
                await self._signal_transport_error(exc)

    async def _write_stdin(self) -> None:
        assert self._process is not None
        stdin = self._process.process.stdin
        if stdin is None:
            await self._signal_transport_error(ConnectionError("MCP stdin is unavailable"))
            return
        try:
            async with self._outbound_receive:
                async for session_message in self._outbound_receive:
                    encoded = (
                        session_message.message.model_dump_json(
                            by_alias=True, exclude_none=True
                        )
                        + "\n"
                    ).encode("utf-8")
                    if len(encoded) > self._launch_spec.max_message_bytes:
                        await self._signal_transport_error(
                            ValueError("The MCP request exceeded the configured message bound")
                        )
                        return
                    tracker = self._active_dispatch
                    if tracker is not None:
                        tracker.write_started = True
                        if tracker.side_effecting:
                            self._process.note_dispatch_started(side_effecting=True)
                    stdin.write(encoded)
                    await stdin.drain()
                    if tracker is not None:
                        tracker.write_completed = True
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            if not self._closing:
                await self._signal_transport_error(exc)

    async def _signal_transport_error(self, exc: BaseException) -> None:
        if self._transport_error_sent or self._closing:
            return
        self._transport_error_sent = True
        # Closing the SDK input stream activates ClientSession's connection-
        # closed path, which wakes every pending request with a protocol error.
        # The original exception is intentionally not exposed because it may
        # contain transport internals.
        del exc
        with suppress(BaseException):
            await self._inbound_send.aclose()

    async def _cleanup_after_failure(self) -> None:
        cleanup = asyncio.create_task(self.close())
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup


def _model_dump(value: Any) -> dict[str, Any]:
    dumped = value.model_dump(mode="json", by_alias=True, exclude_none=True)
    if not isinstance(dumped, dict):
        raise TypeError("The MCP SDK returned a non-object result")
    return dumped


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    frozen = _freeze(value)
    assert isinstance(frozen, Mapping)
    return frozen


def _pop_metadata(data: dict[str, Any], *known_fields: str) -> Mapping[str, Any]:
    return _freeze_mapping(
        {key: value for key, value in data.items() if key not in known_fields}
    )


def _convert_tool_page(result: Any) -> ToolPage:
    dumped = _model_dump(result)
    tools = []
    for raw_tool in dumped.get("tools", []):
        tool = dict(raw_tool)
        tools.append(
            ToolDefinition(
                name=tool["name"],
                description=tool.get("description"),
                input_schema=_freeze_mapping(tool.get("inputSchema", {})),
                output_schema=(
                    _freeze_mapping(tool["outputSchema"])
                    if "outputSchema" in tool
                    else None
                ),
                metadata=_pop_metadata(
                    tool, "name", "description", "inputSchema", "outputSchema"
                ),
            )
        )
    return ToolPage(tuple(tools), dumped.get("nextCursor"))


def _convert_tool_result(result: Any) -> ToolCallResult:
    dumped = _model_dump(result)
    return ToolCallResult(
        content=tuple(
            ContentBlock(_freeze_mapping(item)) for item in dumped.get("content", [])
        ),
        structured_content=_freeze(dumped.get("structuredContent")),
        is_error=bool(dumped.get("isError", False)),
        metadata=_pop_metadata(dumped, "content", "structuredContent", "isError"),
    )


def _convert_resource_page(result: Any) -> ResourcePage:
    dumped = _model_dump(result)
    resources = []
    for raw_resource in dumped.get("resources", []):
        resource = dict(raw_resource)
        resources.append(
            ResourceDefinition(
                uri=str(resource["uri"]),
                name=resource["name"],
                description=resource.get("description"),
                mime_type=resource.get("mimeType"),
                metadata=_pop_metadata(
                    resource, "uri", "name", "description", "mimeType"
                ),
            )
        )
    return ResourcePage(tuple(resources), dumped.get("nextCursor"))


def _convert_resource_result(result: Any) -> ResourceReadResult:
    dumped = _model_dump(result)
    return ResourceReadResult(
        contents=tuple(
            ContentBlock(_freeze_mapping(item)) for item in dumped.get("contents", [])
        ),
        metadata=_pop_metadata(dumped, "contents"),
    )


def _convert_prompt_page(result: Any) -> PromptPage:
    dumped = _model_dump(result)
    prompts = []
    for raw_prompt in dumped.get("prompts", []):
        prompt = dict(raw_prompt)
        prompts.append(
            PromptDefinition(
                name=prompt["name"],
                description=prompt.get("description"),
                arguments=tuple(
                    _freeze_mapping(argument)
                    for argument in prompt.get("arguments", [])
                ),
                metadata=_pop_metadata(prompt, "name", "description", "arguments"),
            )
        )
    return PromptPage(tuple(prompts), dumped.get("nextCursor"))


def _convert_prompt_result(result: Any) -> PromptGetResult:
    dumped = _model_dump(result)
    messages = []
    for raw_message in dumped.get("messages", []):
        message = dict(raw_message)
        messages.append(
            PromptMessage(
                role=message["role"],
                content=ContentBlock(_freeze_mapping(message["content"])),
                metadata=_pop_metadata(message, "role", "content"),
            )
        )
    return PromptGetResult(
        description=dumped.get("description"),
        messages=tuple(messages),
        metadata=_pop_metadata(dumped, "description", "messages"),
    )


__all__ = [
    "ContentBlock",
    "DispatchCertainty",
    "InspectionMetadata",
    "MCPAdapterError",
    "MCPRequestCancelledError",
    "PromptDefinition",
    "PromptGetResult",
    "PromptMessage",
    "PromptPage",
    "ResourceDefinition",
    "ResourcePage",
    "ResourceReadResult",
    "StdioMCPAdapter",
    "ToolCallResult",
    "ToolDefinition",
    "ToolPage",
]
