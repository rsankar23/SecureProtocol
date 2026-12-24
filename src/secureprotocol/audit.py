"""Secret-safe audit event creation, redaction, and sink contracts.

This module deliberately handles only in-process event construction and delivery.
Integrity chaining and durable journal persistence are separate concerns.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import inspect
import json
import math
import os
from pathlib import Path
import re
import stat
from threading import Lock
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

from .errors import ModelValidationError
from .models import AuditEvent, AuditEventType, JsonValue

_REDACTED = "[REDACTED]"
_BINARY_OMITTED = "[BINARY OMITTED]"
_OMIT = object()
_NORMALIZE_FIELD = re.compile(r"[^a-z0-9]+")

# These fields contain content that audit metadata must not capture implicitly.
_RAW_CONTENT_FIELDS = frozenset(
    {
        "argument",
        "arguments",
        "operationargument",
        "operationarguments",
        "rawargument",
        "rawarguments",
        "payload",
        "rawpayload",
        "requestpayload",
        "responsepayload",
        "content",
        "rawcontent",
        "keymaterial",
    }
)
_SENSITIVE_FIELDS = frozenset(
    {
        "accesstoken",
        "authorization",
        "cookie",
        "credential",
        "keymaterial",
        "credentials",
        "password",
        "passwd",
        "passphrase",
        "privatekey",
        "secret",
        "secretkey",
        "sessiontoken",
        "token",
        "apikey",
    }
)


def _non_empty(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ModelValidationError(f"{field_name} must be a non-empty string")
    return value


def _normalize_field_name(value: str) -> str:
    return _NORMALIZE_FIELD.sub("", value.casefold())


@dataclass(frozen=True, slots=True)
class AuditCapturePolicy:
    """Controls explicit, redacted Payload capture in audit metadata."""

    enabled: bool = False
    max_bytes: int = 4096

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ModelValidationError("enabled must be a boolean")
        if isinstance(self.max_bytes, bool) or not isinstance(self.max_bytes, int):
            raise ModelValidationError("max_bytes must be a positive integer")
        if self.max_bytes <= 0:
            raise ModelValidationError("max_bytes must be a positive integer")


@runtime_checkable
class AuditRedactor(Protocol):
    """Application-supplied transformation for opt-in Payload capture."""

    def redact(self, value: Any) -> JsonValue:
        """Return a JSON-compatible value with sensitive content removed."""

        ...


class DefaultAuditRedactor:
    """Recursively redact common credential fields and omit binary values."""

    __slots__ = ()

    def redact(self, value: Any) -> JsonValue:
        redacted = _redact_value(value, omit_raw_content_fields=False)
        if redacted is _OMIT:
            return None
        return redacted  # type: ignore[return-value]


@runtime_checkable
class AuditSink(Protocol):
    """Application or library destination for complete AuditEvent objects."""

    @property
    def sink_id(self) -> str:
        """Return a non-secret identifier used for delivery diagnostics."""

        ...

    async def write(self, event: AuditEvent) -> None:
        """Accept one event or raise to report delivery failure."""

        ...


class InMemoryAuditSink:
    """Bounded-lifetime sink intended for tests and application inspection."""

    __slots__ = ("_events", "_sink_id")

    def __init__(self, *, sink_id: str = "memory") -> None:
        self._sink_id = _non_empty(sink_id, "sink_id")
        self._events: list[AuditEvent] = []

    @property
    def sink_id(self) -> str:
        return self._sink_id

    @property
    def events(self) -> tuple[AuditEvent, ...]:
        """Return an immutable snapshot of accepted events."""

        return tuple(self._events)

    async def write(self, event: AuditEvent) -> None:
        if not isinstance(event, AuditEvent):
            raise TypeError("event must be an AuditEvent")
        self._events.append(event)


AuditWriter = Callable[[AuditEvent], Awaitable[None] | None]


class ApplicationAuditSink:
    """Adapter for an application-owned synchronous or asynchronous writer."""

    __slots__ = ("_sink_id", "_writer")

    def __init__(self, writer: AuditWriter, *, sink_id: str = "application") -> None:
        if not callable(writer):
            raise TypeError("writer must be callable")
        self._writer = writer
        self._sink_id = _non_empty(sink_id, "sink_id")

    @property
    def sink_id(self) -> str:
        return self._sink_id

    async def write(self, event: AuditEvent) -> None:
        if not isinstance(event, AuditEvent):
            raise TypeError("event must be an AuditEvent")
        result = self._writer(event)
        if inspect.isawaitable(result):
            await result


class JsonlAuditSink:
    """Append bounded, owner-only JSONL audit records to a local file.

    The sink writes only complete, newline-terminated records. If a prior
    interrupted write left an unterminated suffix, that suffix is discarded
    before the next append. Event redaction remains centralized in
    :class:`AuditRecorder`, so the same redaction contract applies to every
    configured sink.
    """

    __slots__ = ("_lock", "_max_record_bytes", "_path", "_sink_id")

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        max_record_bytes: int = 65_536,
        sink_id: str = "jsonl",
    ) -> None:
        try:
            raw_path = os.fspath(path)
        except TypeError as exc:
            raise TypeError("path must be a filesystem path") from exc
        if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
            raise ModelValidationError("path must be a non-empty filesystem path")
        if isinstance(max_record_bytes, bool) or not isinstance(max_record_bytes, int):
            raise ModelValidationError("max_record_bytes must be a positive integer")
        if max_record_bytes <= 1:
            raise ModelValidationError("max_record_bytes must be greater than one")

        self._path = Path(raw_path)
        self._max_record_bytes = max_record_bytes
        self._sink_id = _non_empty(sink_id, "sink_id")
        self._lock = Lock()

    @property
    def sink_id(self) -> str:
        return self._sink_id

    async def write(self, event: AuditEvent) -> None:
        """Serialize and append one bounded JSON object without blocking the loop."""

        if not isinstance(event, AuditEvent):
            raise TypeError("event must be an AuditEvent")
        record = _serialize_jsonl_event(event, self._max_record_bytes)
        await asyncio.to_thread(self._write_record, record)

    def _write_record(self, record: bytes) -> None:
        with self._lock:
            fd = self._open_file()
            try:
                _discard_partial_jsonl_tail(fd, self._max_record_bytes)
                _write_all(fd, record)
                os.fsync(fd)
            finally:
                os.close(fd)

    def _open_file(self) -> int:
        flags = os.O_RDWR | os.O_APPEND | os.O_CREAT
        flags |= getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self._path, flags, 0o600)
        try:
            file_info = os.fstat(fd)
            if not stat.S_ISREG(file_info.st_mode):
                raise OSError(errno.EINVAL, "JSONL audit destination must be a regular file")
            os.fchmod(fd, 0o600)
        except Exception:
            os.close(fd)
            raise
        return fd


@dataclass(frozen=True, slots=True)
class AuditEmission:
    """An event plus non-sensitive sink delivery diagnostics."""

    event: AuditEvent
    failed_sink_ids: tuple[str, ...] = ()
    failed_required_sink_ids: tuple[str, ...] = ()

    @property
    def persisted_to_all_sinks(self) -> bool:
        return not self.failed_sink_ids

    @property
    def required_sinks_succeeded(self) -> bool:
        """Whether every configured pre-dispatch-required sink accepted the event."""

        return not self.failed_required_sink_ids


class AuditRecorder:
    """Create complete events before attempting best-effort sink delivery."""

    __slots__ = ("_capture_policy", "_redactor", "_required_sink_ids", "_sinks")

    def __init__(
        self,
        *,
        sinks: Sequence[AuditSink] = (),
        required_sink_ids: Sequence[str] = (),
        capture_policy: AuditCapturePolicy | None = None,
        redactor: AuditRedactor | None = None,
    ) -> None:
        self._sinks = tuple(sinks)
        sink_ids = tuple(_safe_sink_id(sink, index) for index, sink in enumerate(self._sinks))
        if len(set(sink_ids)) != len(sink_ids):
            raise ModelValidationError("audit sink identifiers must be unique")
        if isinstance(required_sink_ids, (str, bytes)) or not isinstance(
            required_sink_ids, Sequence
        ):
            raise ModelValidationError("required_sink_ids must be a sequence")
        self._required_sink_ids = frozenset(
            _non_empty(sink_id, "required sink identifier")
            for sink_id in required_sink_ids
        )
        unknown_required_sinks = self._required_sink_ids.difference(sink_ids)
        if unknown_required_sinks:
            raise ModelValidationError("required audit sink is not configured")
        self._capture_policy = capture_policy or AuditCapturePolicy()
        self._redactor = redactor or DefaultAuditRedactor()

    async def record(
        self,
        *,
        session_id: str,
        event_type: AuditEventType,
        reason_code: str,
        transaction_id: str | None = None,
        operation_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        payload: Any = None,
        event_id: str | None = None,
        timestamp: datetime | None = None,
    ) -> AuditEmission:
        """Create an event and deliver it without losing it on sink failure.

        General metadata always passes through the built-in secret-safe filter.
        Payload capture is disabled by default. When enabled, the configured
        redactor runs before UTF-8 byte bounding. A redaction failure omits the
        payload entirely.
        """

        safe_metadata = _safe_metadata(metadata)
        if self._capture_policy.enabled and payload is not None:
            capture = _capture_payload(
                payload,
                redactor=self._redactor,
                max_bytes=self._capture_policy.max_bytes,
            )
            if capture is None:
                safe_metadata["payload_capture_omitted_reason"] = "redaction_failed"
            else:
                text, truncated, byte_count = capture
                safe_metadata.update(
                    {
                        "payload_capture": text,
                        "payload_capture_bytes": byte_count,
                        "payload_capture_truncated": truncated,
                    }
                )

        event = AuditEvent(
            event_id=event_id or str(uuid4()),
            session_id=session_id,
            transaction_id=transaction_id,
            operation_id=operation_id,
            timestamp=timestamp or datetime.now(timezone.utc),
            event_type=event_type,
            reason_code=reason_code,
            metadata=safe_metadata,
        )

        failed_sink_ids: list[str] = []
        failed_required_sink_ids: list[str] = []
        for index, sink in enumerate(self._sinks):
            sink_id = _safe_sink_id(sink, index)
            try:
                await sink.write(event)
            except Exception:
                failed_sink_ids.append(sink_id)
                if sink_id in self._required_sink_ids:
                    failed_required_sink_ids.append(sink_id)
        return AuditEmission(
            event=event,
            failed_sink_ids=tuple(failed_sink_ids),
            failed_required_sink_ids=tuple(failed_required_sink_ids),
        )


def _serialize_jsonl_event(event: AuditEvent, max_record_bytes: int) -> bytes:
    try:
        serialized = json.dumps(
            event.to_dict(),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise OSError(errno.EINVAL, "audit event cannot be encoded as JSON") from exc
    record = serialized + b"\n"
    if len(record) > max_record_bytes:
        raise OSError(errno.EFBIG, "serialized audit event exceeds JSONL record bound")
    return record


def _discard_partial_jsonl_tail(fd: int, max_record_bytes: int) -> None:
    """Remove only an unterminated final record from a bounded JSONL file."""

    size = os.fstat(fd).st_size
    if size == 0:
        return
    os.lseek(fd, -1, os.SEEK_END)
    if os.read(fd, 1) == b"\n":
        return

    tail_size = min(size, max_record_bytes)
    tail_start = size - tail_size
    os.lseek(fd, tail_start, os.SEEK_SET)
    tail = os.read(fd, tail_size)
    last_newline = tail.rfind(b"\n")
    if last_newline < 0 and tail_start > 0:
        raise OSError(errno.EFBIG, "unterminated JSONL record exceeds record bound")

    truncate_at = 0 if last_newline < 0 else tail_start + last_newline + 1
    os.ftruncate(fd, truncate_at)
    os.fsync(fd)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError(errno.EIO, "failed to write complete JSONL audit record")
        view = view[written:]


def _safe_sink_id(sink: object, index: int) -> str:
    try:
        sink_id = sink.sink_id  # type: ignore[attr-defined]
    except Exception:
        return f"sink-{index}"
    if not isinstance(sink_id, str) or not sink_id.strip():
        return f"sink-{index}"
    return sink_id


def _safe_metadata(metadata: Mapping[str, Any] | None) -> dict[str, JsonValue]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise ModelValidationError("metadata must be a mapping")
    redacted = _redact_value(metadata, omit_raw_content_fields=True)
    if not isinstance(redacted, Mapping):
        return {}
    return dict(redacted)


def _redact_value(value: Any, *, omit_raw_content_fields: bool) -> JsonValue | object:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else _OMIT
    if isinstance(value, (bytes, bytearray, memoryview)):
        return _BINARY_OMITTED
    if isinstance(value, Mapping):
        result: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                continue
            normalized = _normalize_field_name(key)
            if omit_raw_content_fields and normalized in _RAW_CONTENT_FIELDS:
                continue
            if normalized in _SENSITIVE_FIELDS:
                result[key] = _REDACTED
                continue
            redacted = _redact_value(
                item,
                omit_raw_content_fields=omit_raw_content_fields,
            )
            if redacted is not _OMIT:
                result[key] = redacted  # type: ignore[assignment]
        return result
    if isinstance(value, (list, tuple)):
        result_items: list[JsonValue] = []
        for item in value:
            redacted = _redact_value(
                item,
                omit_raw_content_fields=omit_raw_content_fields,
            )
            if redacted is not _OMIT:
                result_items.append(redacted)  # type: ignore[arg-type]
        return tuple(result_items)
    return _OMIT


def _capture_payload(
    payload: Any,
    *,
    redactor: AuditRedactor,
    max_bytes: int,
) -> tuple[str, bool, int] | None:
    try:
        redacted = redactor.redact(payload)
        serialized = json.dumps(
            redacted,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
        encoded = serialized.encode("utf-8")
    except Exception:
        return None

    if len(encoded) <= max_bytes:
        return serialized, False, len(encoded)
    preview = _utf8_prefix(encoded, max_bytes)
    return preview, True, len(preview.encode("utf-8"))


def _utf8_prefix(encoded: bytes, max_bytes: int) -> str:
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


__all__ = [
    "ApplicationAuditSink",
    "AuditCapturePolicy",
    "AuditEmission",
    "AuditRecorder",
    "AuditRedactor",
    "AuditSink",
    "DefaultAuditRedactor",
    "InMemoryAuditSink",
    "JsonlAuditSink",
]
