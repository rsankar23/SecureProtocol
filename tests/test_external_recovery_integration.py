"""Fake-service integration coverage for external recovery and reconciliation."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sqlite3

import pytest

from secureprotocol import (
    AuditEvent,
    AuditEventType,
    AuditRecorder,
    Compensation,
    CompensationExecution,
    CompensationOutcome,
    EffectContract,
    InMemoryAuditSink,
    KeyPurpose,
    LocalCleanup,
    OperationClass,
    OperationKind,
    OperationRequest,
    OutcomeStatus,
    PolicyEngine,
    ProtectedDataKind,
    ProtectedDataReference,
    ReconciliationAction,
    ReconciliationOrchestrator,
    RecoveryOutcome,
    RecoveryPlanner,
    SecurityProviderAccess,
    TransactionCoordinator,
    TransactionJournal,
    stable_idempotency_key,
)

_KEY = b"external-recovery-integration-key-material"


class StaticKeyProvider:
    async def get_key(self, purpose: KeyPurpose) -> bytes:
        assert purpose is KeyPurpose.AUDIT_INTEGRITY
        return _KEY


class FakeProtectedStorage:
    """Application-owned storage fake that retains only opaque references in callers."""

    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}
        self.store_calls: list[tuple[ProtectedDataKind, bytes]] = []
        self.retrieve_calls: list[str] = []

    async def store(
        self,
        data: bytes,
        *,
        kind: ProtectedDataKind,
        retention_until: datetime | None = None,
    ) -> ProtectedDataReference:
        reference = ProtectedDataReference(f"protected-{len(self.store_calls)}", kind, retention_until)
        value = bytes(data)
        self.store_calls.append((kind, value))
        self.values[reference.reference_id] = value
        return reference

    async def retrieve(self, reference: ProtectedDataReference) -> bytes:
        self.retrieve_calls.append(reference.reference_id)
        return self.values[reference.reference_id]

    async def delete(self, reference: ProtectedDataReference) -> None:
        del self.values[reference.reference_id]


class FakeExternalService:
    """Records original, status, and compensation calls without a network dependency."""

    def __init__(self, *, compensation: CompensationExecution = CompensationExecution.SUCCEEDED) -> None:
        self.compensation = compensation
        self.calls: list[tuple[str, str, str | None]] = []
        self.compensation_payloads: dict[str, bytes] = {}

    async def execute_original(self, operation: str, *, idempotency_key: str | None) -> None:
        self.calls.append(("original", operation, idempotency_key))

    async def status_check(self, operation: str) -> str:
        self.calls.append(("status", operation, None))
        return "completed"

    async def compensate(self, item: Compensation, protected_data: bytes) -> CompensationExecution:
        self.calls.append(("compensate", item.source_operation_id, None))
        self.compensation_payloads[item.source_operation_id] = protected_data
        return self.compensation


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _providers(storage: FakeProtectedStorage | None = None) -> SecurityProviderAccess:
    return SecurityProviderAccess(key_provider=StaticKeyProvider(), protected_storage=storage)


def _contract(
    operation: str,
    *,
    compensation_operation: str | None = "reverse_payment",
    dependencies: tuple[str, ...] = (),
    idempotent: bool = False,
    status_check_operation: str | None = None,
) -> EffectContract:
    return EffectContract(
        operation=operation,
        version="effects-v1",
        operation_class=OperationClass.COMPENSATABLE_EXTERNAL,
        idempotent=idempotent,
        status_check_operation=status_check_operation,
        compensation_operation=compensation_operation,
        protected_compensation_fields=("payment_id", "secret"),
        recovery_dependencies=dependencies,
    )


def _compensation(
    operation: str,
    completion_index: int,
    *,
    dependencies: tuple[str, ...] = (),
    data: dict[str, object] | None = None,
) -> Compensation:
    return Compensation(
        source_operation_id=f"{operation}-{completion_index}",
        transaction_id="recovery-tx",
        session_id="recovery-session",
        server_id="payments-server",
        contract=_contract(operation, dependencies=dependencies),
        completion_index=completion_index,
        compensation_data={"payment_id": operation, "secret": "do-not-journal"}
        if data is None
        else data,
    )


def _policy(*, allow: bool = True, names: tuple[str, ...] = ("reverse_payment",)) -> PolicyEngine:
    rules: list[dict[str, object]] = []
    if allow:
        rules.append(
            {
                "rule_id": "allow-recovery-operation",
                "decision": "allow",
                "operations": ["call_tool"],
                "names": list(names),
            }
        )
    return PolicyEngine({"version": "policy-v1", "rules": rules})


def _audit(transaction_id: str, operation_id: str) -> AuditEvent:
    return AuditEvent(
        event_id=f"audit:{operation_id}",
        session_id="recovery-session",
        transaction_id=transaction_id,
        operation_id=operation_id,
        timestamp=datetime.now().astimezone(),
        event_type=AuditEventType.DISPATCH,
        reason_code="dispatch_authorized",
        metadata={"operation_kind": "call_tool"},
    )


def _planner(
    service: FakeExternalService,
    storage: FakeProtectedStorage,
    *,
    allow: bool = True,
    reported: list[CompensationOutcome] | None = None,
) -> tuple[RecoveryPlanner, InMemoryAuditSink]:
    sink = InMemoryAuditSink()

    async def report(result: object) -> None:
        if reported is not None:
            reported.append(result.outcome)  # type: ignore[attr-defined]

    return (
        RecoveryPlanner(
            security_providers=_providers(storage),
            policy=_policy(allow=allow),
            audit=AuditRecorder(sinks=(sink,)),
            dispatcher=service.compensate,
            reconciliation_reporter=report,
        ),
        sink,
    )


@pytest.mark.anyio
async def test_fake_service_compensation_preserves_protected_inputs_audits_and_reports_compensated() -> None:
    """Dependency-safe Compensation uses protected data and never claims rollback.

    **Validates: Requirements 13.4, 13.7, 13.10, 13.11, 13.12, 13.13**
    """
    service = FakeExternalService()
    storage = FakeProtectedStorage()
    planner, audit = _planner(service, storage)
    reserve = _compensation("reserve", 0)
    capture = _compensation("capture", 1, dependencies=("reserve",))

    plan = planner.build_plan((reserve, capture))
    result = await planner.execute(plan)

    assert plan.ordered_action_ids == ("compensation:reserve-0", "compensation:capture-1")
    assert service.calls == [
        ("compensate", "reserve-0", None),
        ("compensate", "capture-1", None),
    ]
    assert result.outcome is RecoveryOutcome.COMPENSATED
    assert [item.outcome for item in result.compensations] == [
        CompensationOutcome.COMPENSATED,
        CompensationOutcome.COMPENSATED,
    ]
    assert [kind for kind, _ in storage.store_calls] == [
        ProtectedDataKind.COMPENSATION,
        ProtectedDataKind.COMPENSATION,
    ]
    assert all(b"do-not-journal" in value for _, value in storage.store_calls)
    assert all(b"do-not-journal" in value for value in service.compensation_payloads.values())
    assert len(storage.retrieve_calls) == 2
    assert [event.reason_code for event in audit.events] == [
        "compensation_policy_evaluated",
        "compensation_compensated",
        "compensation_policy_evaluated",
        "compensation_compensated",
    ]
    assert all("secret" not in event.metadata and "payment_id" not in event.metadata for event in audit.events)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("scenario", "execution", "data", "allow", "expected"),
    [
        ("failed", CompensationExecution.FAILED, None, True, CompensationOutcome.FAILED),
        ("ambiguous", CompensationExecution.AMBIGUOUS, None, True, CompensationOutcome.AMBIGUOUS),
        ("missing-data", CompensationExecution.SUCCEEDED, {}, True, CompensationOutcome.MISSING_DATA),
        ("policy-denied", CompensationExecution.SUCCEEDED, None, False, CompensationOutcome.DENIED),
    ],
)
async def test_fake_service_unsafe_compensation_results_open_reported_cases_and_stop_recovery(
    scenario: str,
    execution: CompensationExecution,
    data: dict[str, object] | None,
    allow: bool,
    expected: CompensationOutcome,
) -> None:
    """Failures, ambiguity, missing data, and denial stop automated external recovery.

    **Validates: Requirements 13.5, 13.6, 13.11, 13.12, 13.13**
    """
    service = FakeExternalService(compensation=execution)
    storage = FakeProtectedStorage()
    reported: list[CompensationOutcome] = []
    planner, audit = _planner(service, storage, allow=allow, reported=reported)
    first = _compensation("first", 0, data=data)
    second = _compensation("second", 1)

    result = await planner.execute(planner.build_plan((first, second)))

    assert result.outcome is RecoveryOutcome.RECONCILIATION_REQUIRED
    assert result.reconciliation_required
    assert result.compensations[0].outcome is expected
    assert reported == [expected]
    if scenario == "missing-data":
        assert service.calls == []
        assert storage.store_calls == [(ProtectedDataKind.COMPENSATION, storage.store_calls[0][1])]
        assert [event.reason_code for event in audit.events] == []
    elif scenario == "policy-denied":
        assert service.calls == []
        assert [event.reason_code for event in audit.events] == [
            "compensation_policy_evaluated",
            "compensation_policy_denied",
        ]
    else:
        assert service.calls == [("compensate", "second-1", None)]
        assert audit.events[-1].reason_code == f"compensation_{expected.value}"


@pytest.mark.anyio
async def test_fake_status_check_and_human_resolution_preserve_unknown_outcome_and_idempotency_key(
    tmp_path: Path,
) -> None:
    """Status reconciliation is separate durable work after an ambiguous fake-service call.

    **Validates: Requirements 7.4, 7.5, 7.6, 7.7, 7.9, 7.10, 7.11, 13.8, 13.9**
    """
    storage = FakeProtectedStorage()
    service = FakeExternalService()
    journal = await TransactionJournal.open(tmp_path / "external-recovery.sqlite", providers=_providers(storage))
    coordinator = TransactionCoordinator(journal)
    transaction = await coordinator.begin("external-recovery-tx")
    source_contract = _contract(
        "transfer",
        idempotent=True,
        status_check_operation="check_transfer",
    )
    source_request = OperationRequest(
        operation_id="transfer-operation",
        session_id="recovery-session",
        server_id="payments-server",
        kind=OperationKind.CALL_TOOL,
        name="transfer",
        arguments={"amount": 25, "destination": "acct-1"},
        transaction_id=transaction.transaction_id,
    )
    idempotency_key = stable_idempotency_key(source_request, source_contract)
    assert idempotency_key is not None

    original = await transaction.operation(source_request.operation_id)
    await original.ready()
    await original.persist_pre_dispatch(
        intent_id="transfer-intent",
        grant_id="grant-1",
        remaining_calls=3,
        audit_event=_audit(transaction.transaction_id, source_request.operation_id),
        intent_metadata={"idempotency_key": idempotency_key},
    )
    await service.execute_original("transfer", idempotency_key=idempotency_key)
    await original.dispatched()
    await original.outcome_unknown()
    await original.record_outcome(
        outcome_id="transfer-outcome",
        status=OutcomeStatus.UNKNOWN,
        reason_code="fake_response_lost",
        reconciliation_case_id="transfer-case",
    )

    contracts = {
        "transfer": source_contract,
        "check_transfer": EffectContract(
            operation="check_transfer",
            version="effects-v1",
            operation_class=OperationClass.READ_ONLY,
        ),
    }
    reconciliation = ReconciliationOrchestrator(
        journal,
        policy=_policy(names=("check_transfer",)),
        effect_contracts=contracts,
    )
    status_request = OperationRequest(
        operation_id="status-operation",
        session_id="recovery-session",
        server_id="payments-server",
        kind=OperationKind.CALL_TOOL,
        name="check_transfer",
        arguments={"payment_id": "transfer"},
        transaction_id=transaction.transaction_id,
    )
    selection = await reconciliation.select_action(
        "transfer-case",
        source_operation="transfer",
        action=ReconciliationAction.STATUS_CHECK,
        request=status_request,
    )
    assert selection.idempotency_key is None
    status_operation = await reconciliation.prepare_new_operation(
        selection,
        coordinator=coordinator,
        intent_id="status-intent",
        grant_id="grant-1",
        remaining_calls=2,
        audit_event=_audit(transaction.transaction_id, status_request.operation_id),
        action_id="status-resolution",
        reviewer_id="reviewer-42",
        reviewer_reason="confirm service state before follow-up",
    )
    assert await service.status_check("transfer") == "completed"
    await status_operation.dispatched()
    await status_operation.succeed()
    await status_operation.record_outcome(
        outcome_id="status-outcome",
        status=OutcomeStatus.SUCCEEDED,
        reason_code="fake_status_completed",
    )

    case = await journal.get_reconciliation_case("transfer-case")
    assert case.status == "resolved"
    assert case.original_outcome.status is OutcomeStatus.UNKNOWN
    assert case.original_outcome.reason_code == "fake_response_lost"
    assert case.metadata["resolution"] == {
        "action": "status_check",
        "reviewer_id": "reviewer-42",
        "reviewer_reason": "confirm service state before follow-up",
        "next_operation_id": "status-operation",
        "next_intent_id": "status-intent",
        "approval_id": None,
        "resolved_at": case.metadata["resolution"]["resolved_at"],
    }
    assert service.calls == [
        ("original", "transfer", idempotency_key),
        ("status", "transfer", None),
    ]

    with sqlite3.connect(journal.path) as connection:
        intent_metadata = connection.execute(
            "SELECT metadata_json FROM operation_intents WHERE intent_id = 'transfer-intent'"
        ).fetchone()
        outcomes = connection.execute(
            "SELECT outcome_id, status FROM operation_outcomes ORDER BY outcome_id"
        ).fetchall()
        cases = connection.execute(
            "SELECT status, metadata_json FROM reconciliation_cases WHERE case_id = 'transfer-case'"
        ).fetchone()
        actions = connection.execute(
            "SELECT action_id, status FROM recovery_actions WHERE case_id = 'transfer-case'"
        ).fetchall()
    assert intent_metadata is not None and idempotency_key in intent_metadata[0]
    assert outcomes == [("status-outcome", "succeeded"), ("transfer-outcome", "unknown")]
    assert cases is not None and cases[0] == "resolved" and "fake_response_lost" in cases[1]
    assert actions == [("status-resolution", "prepared")]
    await journal.close()


@pytest.mark.anyio
async def test_local_cleanup_reports_rolled_back_not_compensated() -> None:
    """A purely local fake recovery retains the distinct rolled_back guarantee label.

    **Validates: Requirements 13.10**
    """
    service = FakeExternalService()
    storage = FakeProtectedStorage()
    planner, _ = _planner(service, storage)
    completed: list[str] = []

    async def cleanup(item: LocalCleanup) -> None:
        completed.append(item.cleanup_id)

    result = await planner.execute(
        planner.build_plan((), cleanup=(LocalCleanup("discard-local-state"),)), cleanup_runner=cleanup
    )

    assert result.outcome is RecoveryOutcome.ROLLED_BACK
    assert result.compensations == ()
    assert completed == ["discard-local-state"]
    assert service.calls == []
