from datetime import datetime, timezone
import json
import stat
from typing import Any

import anyio
import pytest
from hypothesis import given, settings, strategies as st
import secureprotocol.audit as audit_module

from secureprotocol import (
    ApplicationAuditSink,
    AuditCapturePolicy,
    AuditEvent,
    AuditEventType,
    AuditRecorder,
    DefaultAuditRedactor,
    InMemoryAuditSink,
    JsonlAuditSink,
)


@pytest.mark.anyio
async def test_event_fields_remain_available_when_application_sink_fails() -> None:
    memory = InMemoryAuditSink()

    def failing_writer(event: AuditEvent) -> None:
        raise OSError("sink unavailable")

    recorder = AuditRecorder(
        sinks=(memory, ApplicationAuditSink(failing_writer, sink_id="failing-app"))
    )
    timestamp = datetime(2025, 2, 3, 4, 5, tzinfo=timezone.utc)

    emission = await recorder.record(
        event_id="event-1",
        session_id="session-1",
        transaction_id="transaction-1",
        operation_id="operation-1",
        timestamp=timestamp,
        event_type=AuditEventType.DECISION,
        reason_code="policy_allow",
    )

    assert emission.failed_sink_ids == ("failing-app",)
    assert emission.persisted_to_all_sinks is False
    assert emission.event.event_id == "event-1"
    assert emission.event.session_id == "session-1"
    assert emission.event.transaction_id == "transaction-1"
    assert emission.event.operation_id == "operation-1"
    assert emission.event.timestamp == timestamp
    assert emission.event.event_type is AuditEventType.DECISION
    assert emission.event.reason_code == "policy_allow"
    assert memory.events == (emission.event,)


@pytest.mark.anyio
async def test_default_metadata_filter_excludes_raw_content_and_nested_secrets() -> None:
    raw_argument = "send this raw argument"
    key_material = "audit-integrity-key-material"
    credential = "credential-value"
    password = "nested-password"
    recorder = AuditRecorder()

    emission = await recorder.record(
        session_id="session-1",
        event_type=AuditEventType.DISPATCH,
        reason_code="ready",
        metadata={
            "arguments": {"message": raw_argument},
            "key_material": key_material,
            "context": {
                "credentials": credential,
                "deeper": [{"password": password}, {"safe": "visible"}],
            },
        },
    )

    serialized = json.dumps(emission.event.to_dict(), sort_keys=True)
    assert raw_argument not in serialized
    assert key_material not in serialized
    assert credential not in serialized
    assert password not in serialized
    assert "arguments" not in emission.event.metadata
    assert "key_material" not in emission.event.metadata
    assert emission.event.to_dict()["metadata"] == {
        "context": {
            "credentials": "[REDACTED]",
            "deeper": [{"password": "[REDACTED]"}, {"safe": "visible"}],
        }
    }


@pytest.mark.anyio
async def test_payload_capture_is_disabled_by_default() -> None:
    recorder = AuditRecorder()

    emission = await recorder.record(
        session_id="session-1",
        event_type=AuditEventType.OUTCOME,
        reason_code="completed",
        payload={"secret": "must-not-appear", "result": "raw-result"},
    )

    serialized = json.dumps(emission.event.to_dict())
    assert "payload_capture" not in emission.event.metadata
    assert "must-not-appear" not in serialized
    assert "raw-result" not in serialized


@pytest.mark.anyio
async def test_opt_in_capture_redacts_nested_secrets_before_storage() -> None:
    recorder = AuditRecorder(
        capture_policy=AuditCapturePolicy(enabled=True, max_bytes=256),
        redactor=DefaultAuditRedactor(),
    )

    emission = await recorder.record(
        session_id="session-1",
        event_type=AuditEventType.FINDING,
        reason_code="detector_finding",
        payload={
            "items": [{"api_key": "top-secret-api-key", "value": "allowed"}],
            "authorization": "Bearer sensitive-token",
        },
    )

    metadata = emission.event.to_dict()["metadata"]
    captured = metadata["payload_capture"]
    assert isinstance(captured, str)
    assert "top-secret-api-key" not in captured
    assert "sensitive-token" not in captured
    assert captured.count("[REDACTED]") == 2
    assert metadata["payload_capture_truncated"] is False
    assert metadata["payload_capture_bytes"] == len(captured.encode("utf-8"))


@pytest.mark.anyio
async def test_opt_in_capture_never_exceeds_utf8_byte_bound() -> None:
    recorder = AuditRecorder(
        capture_policy=AuditCapturePolicy(enabled=True, max_bytes=37)
    )

    emission = await recorder.record(
        session_id="session-1",
        event_type=AuditEventType.OUTCOME,
        reason_code="completed",
        payload={"text": "🔐" * 100},
    )

    metadata = emission.event.to_dict()["metadata"]
    capture = metadata["payload_capture"]
    assert isinstance(capture, str)
    assert len(capture.encode("utf-8")) <= 37
    assert metadata["payload_capture_bytes"] == len(capture.encode("utf-8"))
    assert metadata["payload_capture_truncated"] is True


@pytest.mark.anyio
async def test_redaction_failure_omits_payload_capture() -> None:
    class FailingRedactor:
        def redact(self, value: Any) -> Any:
            raise RuntimeError(f"cannot redact {value!r}")

    recorder = AuditRecorder(
        capture_policy=AuditCapturePolicy(enabled=True, max_bytes=128),
        redactor=FailingRedactor(),
    )

    emission = await recorder.record(
        session_id="session-1",
        event_type=AuditEventType.CONTROL_FAILURE,
        reason_code="redaction_failed",
        metadata={"safe": "retained"},
        payload={"password": "never-persist-this"},
    )

    metadata = emission.event.to_dict()["metadata"]
    assert metadata == {
        "safe": "retained",
        "payload_capture_omitted_reason": "redaction_failed",
    }
    assert "never-persist-this" not in json.dumps(emission.event.to_dict())


@pytest.mark.anyio
async def test_application_sink_supports_async_writer_and_memory_snapshot_is_immutable() -> None:
    received: list[AuditEvent] = []

    async def writer(event: AuditEvent) -> None:
        received.append(event)

    memory = InMemoryAuditSink(sink_id="inspection")
    recorder = AuditRecorder(
        sinks=(ApplicationAuditSink(writer, sink_id="application"), memory)
    )

    emission = await recorder.record(
        session_id="session-1",
        event_type=AuditEventType.RECOVERY,
        reason_code="recovery_started",
    )
    snapshot = memory.events

    assert emission.persisted_to_all_sinks is True
    assert received == [emission.event]
    assert snapshot == (emission.event,)
    assert isinstance(snapshot, tuple)


@pytest.mark.anyio
async def test_required_sink_failure_is_identified_without_hiding_the_event() -> None:
    memory = InMemoryAuditSink()

    def failing_writer(event: AuditEvent) -> None:
        raise OSError("required sink unavailable")

    recorder = AuditRecorder(
        sinks=(memory, ApplicationAuditSink(failing_writer, sink_id="required")),
        required_sink_ids=("required",),
    )

    emission = await recorder.record(
        session_id="session-1",
        event_type=AuditEventType.DISPATCH,
        reason_code="dispatch_authorized",
    )

    assert emission.failed_sink_ids == ("required",)
    assert emission.failed_required_sink_ids == ("required",)
    assert emission.required_sinks_succeeded is False
    assert memory.events == (emission.event,)


_AUDIT_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",)),
    max_size=32,
)
_AUDIT_PAYLOADS = st.recursive(
    st.one_of(
        st.none(),
        st.booleans(),
        st.integers(min_value=-(2**31), max_value=2**31 - 1),
        _AUDIT_TEXT,
        st.binary(max_size=32),
    ),
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(_AUDIT_TEXT, children, max_size=4),
    ),
    max_leaves=20,
)
_AUDIT_EVENT_AND_PAYLOADS = st.lists(
    st.tuples(st.sampled_from(tuple(AuditEventType)), _AUDIT_PAYLOADS),
    min_size=1,
    max_size=5,
)


@given(
    events_and_payloads=_AUDIT_EVENT_AND_PAYLOADS,
    max_bytes=st.integers(min_value=1, max_value=256),
)
@settings(max_examples=100, deadline=None)
def test_property_12_audit_metadata_is_complete_and_secret_safe(
    events_and_payloads: list[tuple[AuditEventType, Any]],
    max_bytes: int,
) -> None:
    """**Validates: Requirements 8.1, 8.2, 8.3, 8.4, 8.6**"""

    class FailingRedactor:
        def redact(self, value: Any) -> Any:
            raise RuntimeError("generated redaction failure")

    async def record_generated_events() -> list[tuple[Any, Any, Any, Any]]:
        default_recorder = AuditRecorder()
        bounded_recorder = AuditRecorder(
            capture_policy=AuditCapturePolicy(enabled=True, max_bytes=max_bytes),
        )
        full_capture_recorder = AuditRecorder(
            capture_policy=AuditCapturePolicy(enabled=True, max_bytes=16_384),
        )
        failing_recorder = AuditRecorder(
            capture_policy=AuditCapturePolicy(enabled=True, max_bytes=max_bytes),
            redactor=FailingRedactor(),
        )
        emissions: list[tuple[Any, Any, Any, Any]] = []
        for index, (event_type, payload_value) in enumerate(events_and_payloads):
            raw_argument = f"raw-argument-{index}"
            raw_metadata_payload = f"raw-metadata-payload-{index}"
            key_material = f"key-material-{index}"
            credential = f"credential-{index}"
            password = f"password-{index}"
            metadata = {
                "safe_index": index,
                "arguments": {"value": raw_argument},
                "payload": raw_metadata_payload,
                "key_material": key_material,
                "context": {
                    "credentials": credential,
                    "nested": {"password": password},
                },
            }
            payload = {
                "generated": payload_value,
                "credentials": credential,
                "password": password,
                "key_material": key_material,
            }
            arguments = {
                "event_id": f"event-{index}",
                "session_id": "property-session",
                "transaction_id": "property-transaction",
                "operation_id": f"operation-{index}",
                "event_type": event_type,
                "reason_code": f"reason-{index}",
                "metadata": metadata,
                "payload": payload,
            }
            emissions.append(
                (
                    await default_recorder.record(**arguments),
                    await bounded_recorder.record(**arguments),
                    await full_capture_recorder.record(**arguments),
                    await failing_recorder.record(**arguments),
                )
            )
        return emissions

    emissions = anyio.run(record_generated_events)

    for index, ((expected_event_type, _), (default, bounded, full_capture, failed)) in enumerate(
        zip(events_and_payloads, emissions, strict=True)
    ):
        secrets = (
            f"raw-argument-{index}",
            f"raw-metadata-payload-{index}",
            f"key-material-{index}",
            f"credential-{index}",
            f"password-{index}",
        )
        for emission in (default, bounded, full_capture, failed):
            event = emission.event
            assert event.event_id == f"event-{index}"
            assert event.session_id == "property-session"
            assert event.transaction_id == "property-transaction"
            assert event.operation_id == f"operation-{index}"
            assert event.event_type is expected_event_type
            assert event.timestamp.tzinfo is not None
            assert event.reason_code == f"reason-{index}"

        default_serialized = json.dumps(default.event.to_dict(), ensure_ascii=False)
        assert default.event.metadata == {"safe_index": index, "context": {
            "credentials": "[REDACTED]", "nested": {"password": "[REDACTED]"}
        }}
        assert "payload_capture" not in default.event.metadata
        assert all(secret not in default_serialized for secret in secrets)

        bounded_metadata = bounded.event.to_dict()["metadata"]
        bounded_capture = bounded_metadata["payload_capture"]
        assert isinstance(bounded_capture, str)
        assert len(bounded_capture.encode("utf-8")) <= max_bytes
        assert bounded_metadata["payload_capture_bytes"] == len(
            bounded_capture.encode("utf-8")
        )
        assert all(
            secret not in json.dumps(bounded.event.to_dict(), ensure_ascii=False)
            for secret in secrets
        )

        full_capture_metadata = full_capture.event.to_dict()["metadata"]
        assert "[REDACTED]" in full_capture_metadata["payload_capture"]
        assert all(
            secret not in json.dumps(full_capture.event.to_dict(), ensure_ascii=False)
            for secret in secrets
        )

        failed_metadata = failed.event.to_dict()["metadata"]
        assert failed_metadata == {
            "safe_index": index,
            "context": {
                "credentials": "[REDACTED]",
                "nested": {"password": "[REDACTED]"},
            },
            "payload_capture_omitted_reason": "redaction_failed",
        }
        assert all(
            secret not in json.dumps(failed.event.to_dict(), ensure_ascii=False)
            for secret in secrets
        )


@pytest.mark.anyio
async def test_jsonl_sink_writes_exactly_one_json_object_per_event(tmp_path) -> None:
    destination = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(destination)
    recorder = AuditRecorder(sinks=(sink,))

    emission = await recorder.record(
        event_id="jsonl-event-1",
        session_id="session-1",
        transaction_id="transaction-1",
        operation_id="operation-1",
        timestamp=datetime(2025, 2, 3, 4, 5, tzinfo=timezone.utc),
        event_type=AuditEventType.DECISION,
        reason_code="policy_allow",
        metadata={"safe": "value"},
    )

    lines = destination.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == emission.event.to_dict()


@pytest.mark.anyio
async def test_jsonl_sink_appends_records_without_overwriting_prior_events(tmp_path) -> None:
    destination = tmp_path / "audit.jsonl"
    first_recorder = AuditRecorder(sinks=(JsonlAuditSink(destination),))
    second_recorder = AuditRecorder(sinks=(JsonlAuditSink(destination),))

    await first_recorder.record(
        event_id="jsonl-event-1",
        session_id="session-1",
        event_type=AuditEventType.DECISION,
        reason_code="policy_allow",
    )
    await second_recorder.record(
        event_id="jsonl-event-2",
        session_id="session-1",
        event_type=AuditEventType.OUTCOME,
        reason_code="completed",
    )

    records = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
    assert [record["event_id"] for record in records] == ["jsonl-event-1", "jsonl-event-2"]


@pytest.mark.anyio
async def test_jsonl_sink_rejects_oversized_records_before_creating_output(tmp_path) -> None:
    destination = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(destination, max_record_bytes=300)
    event = AuditEvent(
        event_id="jsonl-event-1",
        session_id="session-1",
        timestamp=datetime(2025, 2, 3, 4, 5, tzinfo=timezone.utc),
        event_type=AuditEventType.DECISION,
        reason_code="policy_allow",
        metadata={"bounded": "x" * 1_000},
    )

    with pytest.raises(OSError) as error:
        await sink.write(event)

    assert error.value.errno is not None
    assert not destination.exists()


@pytest.mark.anyio
async def test_jsonl_sink_uses_recorder_redaction_before_output(tmp_path) -> None:
    destination = tmp_path / "audit.jsonl"
    recorder = AuditRecorder(
        sinks=(JsonlAuditSink(destination),),
        capture_policy=AuditCapturePolicy(enabled=True, max_bytes=128),
    )

    await recorder.record(
        event_id="jsonl-event-1",
        session_id="session-1",
        event_type=AuditEventType.OUTCOME,
        reason_code="completed",
        metadata={"arguments": {"raw": "never-write-argument"}},
        payload={"password": "never-write-password", "safe": "visible"},
    )

    serialized = destination.read_text(encoding="utf-8")
    assert "never-write-argument" not in serialized
    assert "never-write-password" not in serialized
    assert "[REDACTED]" in serialized


@pytest.mark.anyio
async def test_jsonl_sink_write_failure_is_reported_to_audit_recorder(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "audit.jsonl"

    def failing_write(fd: int, data: object) -> int:
        raise OSError("storage unavailable")

    monkeypatch.setattr(audit_module.os, "write", failing_write)
    recorder = AuditRecorder(sinks=(JsonlAuditSink(destination, sink_id="jsonl-required"),))

    emission = await recorder.record(
        event_id="jsonl-event-1",
        session_id="session-1",
        event_type=AuditEventType.DISPATCH,
        reason_code="dispatch_authorized",
    )

    assert emission.failed_sink_ids == ("jsonl-required",)
    assert destination.read_bytes() == b""


@pytest.mark.anyio
async def test_jsonl_sink_creates_and_restores_owner_only_permissions(tmp_path) -> None:
    destination = tmp_path / "audit.jsonl"
    destination.touch(mode=0o644)
    sink = JsonlAuditSink(destination)

    await sink.write(
        AuditEvent(
            event_id="jsonl-event-1",
            session_id="session-1",
            timestamp=datetime(2025, 2, 3, 4, 5, tzinfo=timezone.utc),
            event_type=AuditEventType.DECISION,
            reason_code="policy_allow",
        )
    )

    assert stat.S_IMODE(destination.stat().st_mode) == 0o600


@pytest.mark.anyio
async def test_jsonl_sink_discards_partial_trailing_record_before_appending(tmp_path) -> None:
    destination = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(destination)
    first_event = AuditEvent(
        event_id="jsonl-event-1",
        session_id="session-1",
        timestamp=datetime(2025, 2, 3, 4, 5, tzinfo=timezone.utc),
        event_type=AuditEventType.DECISION,
        reason_code="policy_allow",
    )
    second_event = AuditEvent(
        event_id="jsonl-event-2",
        session_id="session-1",
        timestamp=datetime(2025, 2, 3, 4, 6, tzinfo=timezone.utc),
        event_type=AuditEventType.OUTCOME,
        reason_code="completed",
    )

    await sink.write(first_event)
    with destination.open("ab") as handle:
        handle.write(b'{"event_id":"interrupted"')
    await sink.write(second_event)

    records = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
    assert [record["event_id"] for record in records] == ["jsonl-event-1", "jsonl-event-2"]
