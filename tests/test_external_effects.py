"""Focused external-effect approval, reconciliation, and retry rules."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from secureprotocol import (
    ApprovalBinding,
    ApprovalRequiredError,
    EffectContract,
    OperationClass,
    OperationKind,
    OperationRequest,
    OutcomeStatus,
    RecoveryRequiredError,
    StaleApprovalError,
    can_automatically_retry,
    is_automatic_retry_eligible,
    require_automatic_retry_eligibility,
    stable_idempotency_key,
    validate_fresh_approval_binding,
)


def _request(*, operation_id: str = "operation-1", arguments: dict[str, object] | None = None) -> OperationRequest:
    return OperationRequest(
        operation_id=operation_id,
        session_id="session-1",
        server_id="server-1",
        kind=OperationKind.CALL_TOOL,
        name="delete_export",
        arguments={} if arguments is None else arguments,
        transaction_id="transaction-1",
    )


def _contract(*, idempotent: bool = False) -> EffectContract:
    return EffectContract(
        operation="delete_export",
        version="effects-v1",
        operation_class=OperationClass.IRREVERSIBLE_EXTERNAL,
        idempotent=idempotent,
        requires_approval=True,
    )


def _binding() -> ApprovalBinding:
    return ApprovalBinding(
        approval_id="approval-1",
        transaction_id="transaction-1",
        server_id="server-1",
        operation="call_tool:delete_export",
        canonical_argument_digest="a" * 64,
        operation_class=OperationClass.IRREVERSIBLE_EXTERNAL,
        grant_id="grant-1",
        policy_version="policy-v1",
        effect_contract_version="effects-v1",
        configuration_version="config-v1",
        session_risk_digest="b" * 64,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
    )


def test_irreversible_effect_requires_a_matching_fresh_approval_binding() -> None:
    """Irreversible calls cannot cross reconciliation without current approval.

    **Validates: Requirements 13.3, 7.10**
    """
    request = _request()
    contract = _contract()

    with pytest.raises(ApprovalRequiredError):
        validate_fresh_approval_binding(None, request, contract)

    validate_fresh_approval_binding(_binding(), request, contract)

    stale_contract = EffectContract(
        operation="delete_export",
        version="effects-v2",
        operation_class=OperationClass.IRREVERSIBLE_EXTERNAL,
        requires_approval=True,
    )
    with pytest.raises(StaleApprovalError):
        validate_fresh_approval_binding(_binding(), request, stale_contract)


def test_idempotency_key_is_stable_for_same_intent_and_changes_with_effect() -> None:
    """Dispatch IDs do not change the key, but changed canonical work does.

    **Validates: Requirements 13.8**
    """
    contract = _contract(idempotent=True)
    first = stable_idempotency_key(_request(operation_id="first", arguments={"target": "A"}), contract)
    second = stable_idempotency_key(_request(operation_id="second", arguments={"target": "A"}), contract)
    changed = stable_idempotency_key(_request(arguments={"target": "B"}), contract)

    assert first is not None
    assert first == second
    assert first != changed
    assert first.startswith("sp-")


@pytest.mark.parametrize(
    ("idempotent", "outcome", "expected"),
    [
        (True, OutcomeStatus.FAILED, True),
        (True, OutcomeStatus.UNKNOWN, False),
        (False, OutcomeStatus.FAILED, False),
        (False, OutcomeStatus.UNKNOWN, False),
    ],
)
def test_automatic_retry_eligibility_never_allows_non_idempotent_or_unknown_effects(
    idempotent: bool, outcome: OutcomeStatus, expected: bool
) -> None:
    """Only declared-idempotent, non-ambiguous effects can be retried automatically.

    **Validates: Requirements 13.9, 7.10**
    """
    contract = _contract(idempotent=idempotent)

    assert is_automatic_retry_eligible(contract) is idempotent
    assert can_automatically_retry(contract, outcome) is expected
    if expected:
        require_automatic_retry_eligibility(contract, outcome)
    else:
        with pytest.raises(RecoveryRequiredError):
            require_automatic_retry_eligibility(contract, outcome)


def test_non_idempotent_effect_has_no_idempotency_key() -> None:
    """Non-idempotent external work cannot acquire a retry key.

    **Validates: Requirements 13.8, 13.9**
    """
    assert stable_idempotency_key(_request(), _contract(idempotent=False)) is None
