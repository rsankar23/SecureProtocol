"""Hypothesis properties for fresh approval and safe reconciliation controls."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unicodedata

import anyio
import pytest
from hypothesis import given, settings, strategies as st

from secureprotocol import (
    ApprovalBinding,
    ApprovalStateMachine,
    ApprovalStatus,
    AuditEvent,
    AuditEventType,
    DecisionOutcome,
    EffectContract,
    JournalError,
    KeyPurpose,
    OperationClass,
    OperationKind,
    OperationRequest,
    OutcomeStatus,
    PolicyDeniedError,
    PolicyEngine,
    ReconciliationAction,
    ReconciliationOrchestrator,
    SecurityProviderAccess,
    StaleApprovalError,
    TransactionCoordinator,
    TransactionJournal,
    TransactionStateError,
    render_bounded_terminal_text,
)

_KEY = b"hitl-reconciliation-property-integrity-key"
_NOW = datetime(2025, 1, 1, tzinfo=timezone.utc)


class StaticKeyProvider:
    async def get_key(self, purpose: KeyPurpose) -> bytes:
        assert purpose is KeyPurpose.AUDIT_INTEGRITY
        return _KEY


def _providers() -> SecurityProviderAccess:
    return SecurityProviderAccess(key_provider=StaticKeyProvider())


def _binding() -> ApprovalBinding:
    return ApprovalBinding(
        approval_id="property-approval",
        transaction_id="property-transaction",
        server_id="server-v1",
        operation="call_tool:transfer",
        canonical_argument_digest="a" * 64,
        operation_class=OperationClass.IRREVERSIBLE_EXTERNAL,
        grant_id="grant-v1",
        policy_version="policy-v1",
        effect_contract_version="effects-v1",
        configuration_version="configuration-v1",
        session_risk_digest="b" * 64,
        expires_at=datetime(2050, 1, 1, tzinfo=timezone.utc),
    )


def _audit(transaction_id: str, operation_id: str) -> AuditEvent:
    return AuditEvent(
        event_id=f"audit-{operation_id}",
        session_id="property-session",
        transaction_id=transaction_id,
        operation_id=operation_id,
        timestamp=_NOW,
        event_type=AuditEventType.DISPATCH,
        reason_code="dispatch_authorized",
        metadata={"operation_kind": "call_tool"},
    )


async def _create_unknown_case(
    journal: TransactionJournal,
    *,
    transaction_id: str = "property-transaction",
    operation_id: str = "original-operation",
    case_id: str = "property-case",
) -> tuple[TransactionCoordinator, str]:
    coordinator = TransactionCoordinator(journal)
    transaction = await coordinator.begin(transaction_id)
    operation = await transaction.operation(operation_id)
    await operation.ready()
    await operation.persist_pre_dispatch(
        intent_id="property-original-intent",
        grant_id="grant-v1",
        remaining_calls=9,
        audit_event=_audit(transaction_id, operation_id),
    )
    await operation.dispatched()
    await operation.outcome_unknown()
    await operation.record_outcome(
        outcome_id="property-original-outcome",
        status=OutcomeStatus.UNKNOWN,
        reason_code="response_lost",
        reconciliation_case_id=case_id,
    )
    return coordinator, transaction_id


def _sqlite_counts(path: Path) -> tuple[int, int]:
    with sqlite3.connect(path) as connection:
        intents = connection.execute("SELECT count(*) FROM operation_intents").fetchone()[0]
        outcomes = connection.execute("SELECT count(*) FROM operation_outcomes").fetchone()[0]
    return intents, outcomes


@given(
    fresh_outcome=st.sampled_from(
        (DecisionOutcome.ALLOW, DecisionOutcome.REQUIRE_APPROVAL, DecisionOutcome.DENY)
    ),
    expanded_grant=st.booleans(),
    changed_field=st.sampled_from(
        (
            "server_id",
            "operation",
            "canonical_argument_digest",
            "operation_class",
            "effect_contract_version",
            "session_risk_digest",
        )
    ),
    post_consumption=st.sampled_from(("not_dispatched", "unknown")),
)
@settings(max_examples=100, deadline=None)
def test_property_7_approval_is_fresh_single_use_and_non_elevating(
    fresh_outcome: DecisionOutcome,
    expanded_grant: bool,
    changed_field: str,
    post_consumption: str,
) -> None:
    """**Validates: Requirements 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.10, 6.11, 6.12, 6.14**"""

    async def scenario() -> None:
        binding = _binding()
        machine = ApprovalStateMachine(clock=lambda: _NOW)
        await machine.create(binding)
        await machine.approve(binding.approval_id, reviewer_id="reviewer", reviewer_reason="reviewed")

        current = binding
        # A fresh deny requires a new policy/configuration context. An expanded
        # grant or a changed bound field is likewise not authorized by this approval.
        if fresh_outcome is DecisionOutcome.DENY:
            current = replace(binding, configuration_version="configuration-deny")
        elif expanded_grant:
            current = replace(binding, grant_id="grant-expanded")
        else:
            replacement: object = {
                "server_id": "server-v2",
                "operation": "call_tool:other",
                "canonical_argument_digest": "c" * 64,
                "operation_class": OperationClass.COMPENSATABLE_EXTERNAL,
                "effect_contract_version": "effects-v2",
                "session_risk_digest": "d" * 64,
            }[changed_field]
            current = replace(binding, **{changed_field: replacement})

        dispatch_attempts: list[str] = []
        if current != binding:
            with pytest.raises(StaleApprovalError):
                await machine.consume(binding.approval_id, current=current)
            snapshot = await machine.snapshot(binding.approval_id)
            assert snapshot.status is ApprovalStatus.VOIDED
            assert dispatch_attempts == []
            return

        consumed = await machine.consume(binding.approval_id, current=current)
        assert consumed.status is ApprovalStatus.CONSUMED
        dispatch_attempts.append(binding.approval_id)
        if post_consumption == "not_dispatched":
            await machine.mark_not_dispatched(binding.approval_id)
        else:
            await machine.mark_unknown(binding.approval_id)
        assert (await machine.snapshot(binding.approval_id)).status is ApprovalStatus.CONSUMED
        with pytest.raises(TransactionStateError):
            await machine.consume(binding.approval_id, current=binding)
        assert dispatch_attempts == [binding.approval_id]

    anyio.run(scenario)


@given(
    text=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=2_000),
    max_chars=st.integers(min_value=1, max_value=512),
)
@settings(max_examples=100, deadline=None)
def test_property_8_console_rendering_is_bounded_and_control_safe(
    text: str, max_chars: int
) -> None:
    """**Validates: Requirements 6.13**"""

    rendered = render_bounded_terminal_text(text, max_chars=max_chars)

    assert len(rendered) <= max_chars
    assert all(not unicodedata.category(character).startswith("C") for character in rendered)


@given(
    pending_kind=st.sampled_from(("approval", "reconciliation")),
    dependent_count=st.integers(min_value=1, max_value=5),
)
@settings(max_examples=100, deadline=None)
def test_property_9_pending_cases_block_all_dependent_automation(
    pending_kind: str, dependent_count: int
) -> None:
    """**Validates: Requirements 7.3**"""

    async def scenario(path: Path) -> None:
        journal = await TransactionJournal.open(path, providers=_providers())
        try:
            coordinator = TransactionCoordinator(journal)
            transaction = await coordinator.begin("property-transaction")
            root = await transaction.operation("root")
            if pending_kind == "approval":
                await root.await_approval()
                expected_intents = 0
            else:
                await root.ready()
                await root.persist_pre_dispatch(
                    intent_id="root-intent",
                    grant_id="grant-v1",
                    remaining_calls=9,
                    audit_event=_audit(transaction.transaction_id, "root"),
                )
                await root.dispatched()
                await root.outcome_unknown()
                await root.record_outcome(
                    outcome_id="root-unknown",
                    status=OutcomeStatus.UNKNOWN,
                    reason_code="response_lost",
                    reconciliation_case_id="root-case",
                )
                expected_intents = 1

            for index in range(dependent_count):
                with pytest.raises(TransactionStateError, match="dependencies are not resolved"):
                    await coordinator.propose_operation(
                        transaction.transaction_id,
                        f"dependent-{index}",
                        depends_on=("root",),
                    )

            independent = await coordinator.propose_operation(
                transaction.transaction_id, "independent-read"
            )
            assert (await independent.ready()).state.value == "ready"
            assert _sqlite_counts(path)[0] == expected_intents
        finally:
            await journal.close()

    with TemporaryDirectory(dir=Path.cwd()) as directory:
        anyio.run(scenario, Path(directory) / "journal.sqlite")


@given(trace=st.sampled_from(("timeout", "cancellation", "process_exit", "response_loss")))
@settings(max_examples=100, deadline=None)
def test_property_10_ambiguity_is_append_only_and_never_retried(trace: str) -> None:
    """**Validates: Requirements 7.4, 7.5, 7.6, 7.11**"""

    async def scenario(path: Path) -> None:
        journal = await TransactionJournal.open(path, providers=_providers())
        try:
            coordinator = TransactionCoordinator(journal)
            transaction = await coordinator.begin("property-transaction")
            operation = await transaction.operation("ambiguous-operation")
            await operation.ready()
            await operation.persist_pre_dispatch(
                intent_id="ambiguous-intent",
                grant_id="grant-v1",
                remaining_calls=9,
                audit_event=_audit(transaction.transaction_id, "ambiguous-operation"),
            )

            if trace == "cancellation":
                outcome = await operation.classify_cancellation(
                    outcome_id="ambiguous-outcome",
                    dispatch_proven_not_started=False,
                    reason_code=trace,
                    reconciliation_case_id="ambiguous-case",
                )
            else:
                await operation.dispatched()
                await operation.outcome_unknown()
                outcome = await operation.record_outcome(
                    outcome_id="ambiguous-outcome",
                    status=OutcomeStatus.UNKNOWN,
                    reason_code=trace,
                    reconciliation_case_id="ambiguous-case",
                )

            assert outcome.status is OutcomeStatus.UNKNOWN
            case = await journal.get_reconciliation_case("ambiguous-case")
            assert case.status == "pending"
            assert case.original_outcome.status is OutcomeStatus.UNKNOWN
            assert _sqlite_counts(path) == (1, 1)

            # Recovery discovers the durable unknown record and does not replay it.
            await journal.recover_incomplete_transactions()
            assert _sqlite_counts(path) == (1, 1)

            resolved = await journal.resolve_reconciliation_case(
                case_id="ambiguous-case",
                action_id="mark-complete",
                action="mark_complete",
                reviewer_id="reviewer",
            )
            assert resolved.original_outcome.status is OutcomeStatus.UNKNOWN
            assert _sqlite_counts(path) == (1, 1)
            with sqlite3.connect(path) as connection:
                assert connection.execute(
                    "SELECT status FROM operation_outcomes WHERE outcome_id = 'ambiguous-outcome'"
                ).fetchone() == ("unknown",)
        finally:
            await journal.close()

    with TemporaryDirectory(dir=Path.cwd()) as directory:
        anyio.run(scenario, Path(directory) / "journal.sqlite")


@given(
    action=st.sampled_from(tuple(ReconciliationAction)),
    has_status_check=st.booleans(),
    has_compensation=st.booleans(),
    request_matches_contract=st.booleans(),
    policy_outcome=st.sampled_from(tuple(DecisionOutcome)),
)
@settings(max_examples=100, deadline=None)
def test_property_11_reconciliation_rejects_actions_outside_safe_intersection(
    action: ReconciliationAction,
    has_status_check: bool,
    has_compensation: bool,
    request_matches_contract: bool,
    policy_outcome: DecisionOutcome,
) -> None:
    """**Validates: Requirements 7.9**"""

    async def scenario(path: Path) -> None:
        journal = await TransactionJournal.open(path, providers=_providers())
        try:
            _, transaction_id = await _create_unknown_case(journal)
            status_target = "check_transfer" if has_status_check else None
            compensation_target = "refund_transfer" if has_compensation else None
            contracts = {
                "transfer": EffectContract(
                    operation="transfer",
                    version="effects-v1",
                    operation_class=OperationClass.COMPENSATABLE_EXTERNAL,
                    status_check_operation=status_target,
                    compensation_operation=compensation_target,
                )
            }
            target_name: str | None = None
            if action is ReconciliationAction.STATUS_CHECK:
                target_name = status_target
            elif action is ReconciliationAction.COMPENSATE:
                target_name = compensation_target
            if target_name is not None:
                contracts[target_name] = EffectContract(
                    operation=target_name,
                    version="effects-v1",
                    operation_class=OperationClass.READ_ONLY,
                )

            rules = []
            if target_name is not None:
                rules.append(
                    {
                        "rule_id": "reconciliation-target",
                        "decision": policy_outcome.value,
                        "operations": [OperationKind.CALL_TOOL.value],
                        "names": [target_name],
                    }
                )
            reconciliation = ReconciliationOrchestrator(
                journal,
                policy=PolicyEngine({"version": "policy-v1", "rules": rules}),
                effect_contracts=contracts,
            )

            request = None
            if action in {ReconciliationAction.STATUS_CHECK, ReconciliationAction.COMPENSATE}:
                requested_name = target_name if request_matches_contract else "wrong-target"
                request = OperationRequest(
                    operation_id="reconciliation-operation",
                    session_id="property-session",
                    server_id="server-v1",
                    kind=OperationKind.CALL_TOOL,
                    name=requested_name or "wrong-target",
                    arguments={},
                    transaction_id=transaction_id,
                )

            action_is_configured = (
                action not in {ReconciliationAction.STATUS_CHECK, ReconciliationAction.COMPENSATE}
                or target_name is not None
            )
            safe = (
                action_is_configured
                and (request is None or request_matches_contract)
                and (request is None or policy_outcome is not DecisionOutcome.DENY)
            )
            if not safe:
                expected_error = PolicyDeniedError if (
                    target_name is not None
                    and request_matches_contract
                    and policy_outcome is DecisionOutcome.DENY
                ) else JournalError
                with pytest.raises(expected_error):
                    await reconciliation.select_action(
                        "property-case",
                        source_operation="transfer",
                        action=action,
                        request=request,
                    )
                return

            selection = await reconciliation.select_action(
                "property-case",
                source_operation="transfer",
                action=action,
                request=request,
            )
            assert selection.action is action
            assert selection.request is request
            assert selection.requires_approval is (
                request is not None and policy_outcome is DecisionOutcome.REQUIRE_APPROVAL
            )
        finally:
            await journal.close()

    with TemporaryDirectory(dir=Path.cwd()) as directory:
        anyio.run(scenario, Path(directory) / "journal.sqlite")
