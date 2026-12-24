"""Rules for safe execution and retry of trusted external effects.

This module contains the small, deterministic policy surface shared by dispatch
and reconciliation code.  It does not dispatch operations.  In particular, a
retry is eligible only for a declared-idempotent external operation and never
for an ambiguous outcome; reconciliation remains responsible for creating a
new intent and obtaining any required human approval.
"""

from __future__ import annotations

import hashlib
from typing import Final

from .approval import ApprovalBinding
from .errors import ApprovalRequiredError, RecoveryRequiredError, StaleApprovalError
from .models import EffectContract, OperationClass, OperationRequest, OutcomeStatus
from .payload import canonical_serialize
from .policy import DecisionOutcome

_IDEMPOTENCY_KEY_VERSION: Final = "secureprotocol-idempotency-v1"
_EXTERNAL_OPERATION_CLASSES: Final = frozenset(
    {OperationClass.COMPENSATABLE_EXTERNAL, OperationClass.IRREVERSIBLE_EXTERNAL}
)


def is_external_effect(contract: EffectContract) -> bool:
    """Return whether a trusted contract describes an external side effect."""

    if not isinstance(contract, EffectContract):
        raise TypeError("contract must be an EffectContract")
    return contract.operation_class in _EXTERNAL_OPERATION_CLASSES


def requires_fresh_approval(contract: EffectContract, decision: DecisionOutcome) -> bool:
    """Return whether current policy or contract requires a new approval."""

    if not isinstance(contract, EffectContract):
        raise TypeError("contract must be an EffectContract")
    try:
        decision = DecisionOutcome(decision)
    except (TypeError, ValueError) as exc:
        raise TypeError("decision must be a DecisionOutcome") from exc
    return decision is DecisionOutcome.REQUIRE_APPROVAL or contract.requires_approval


def stable_idempotency_key(
    request: OperationRequest,
    contract: EffectContract,
) -> str | None:
    """Return a stable opaque key for one declared-idempotent external intent.

    The key deliberately excludes the per-dispatch ``operation_id``.  The same
    transaction, server, operation, local contract version, and canonical
    arguments therefore reuse one key, while a changed intended effect receives
    a different key.  A non-idempotent or non-external contract has no key and
    cannot be automatically retried.
    """

    _validate_request_contract(request, contract)
    if not is_automatic_retry_eligible(contract):
        return None
    assert request.transaction_id is not None
    material = {
        "version": _IDEMPOTENCY_KEY_VERSION,
        "transaction_id": request.transaction_id,
        "server_id": request.server_id,
        "kind": request.kind.value,
        "operation": request.name,
        "arguments": request.arguments,
        "effect_contract_version": contract.version,
    }
    digest = hashlib.sha256(canonical_serialize(material)).hexdigest()
    return f"sp-{digest}"


def is_automatic_retry_eligible(contract: EffectContract) -> bool:
    """Return whether the local contract permits an automatic retry at all."""

    if not isinstance(contract, EffectContract):
        raise TypeError("contract must be an EffectContract")
    return is_external_effect(contract) and contract.idempotent


def can_automatically_retry(contract: EffectContract, outcome: OutcomeStatus) -> bool:
    """Allow a retry only for a declared-idempotent, non-ambiguous external result."""

    if not isinstance(contract, EffectContract):
        raise TypeError("contract must be an EffectContract")
    try:
        outcome = OutcomeStatus(outcome)
    except (TypeError, ValueError) as exc:
        raise TypeError("outcome must be an OutcomeStatus") from exc
    return is_automatic_retry_eligible(contract) and outcome is not OutcomeStatus.UNKNOWN


def require_automatic_retry_eligibility(contract: EffectContract, outcome: OutcomeStatus) -> None:
    """Fail closed when automation attempts a prohibited retry."""

    if not can_automatically_retry(contract, outcome):
        raise RecoveryRequiredError(
            "automatic retry is not permitted for this external operation",
            retryable=False,
        )


def validate_fresh_approval_binding(
    binding: ApprovalBinding | None,
    request: OperationRequest,
    contract: EffectContract,
    *,
    required: bool | None = None,
) -> None:
    """Check that an approval binding authorizes this exact current operation.

    Approval state, expiration, risk, and policy freshness are revalidated by
    :class:`ApprovalOrchestrator` immediately before durable consumption.  This
    function closes the remaining reconciliation boundary by matching the
    current request's operation identity and trusted effect classification.
    """

    _validate_request_contract(request, contract)
    approval_required = requires_fresh_approval(contract, DecisionOutcome.ALLOW)
    if required is not None:
        if not isinstance(required, bool):
            raise TypeError("required must be a boolean or None")
        approval_required = required
    if not approval_required:
        return
    if binding is None:
        raise ApprovalRequiredError(
            "irreversible external operation requires fresh human approval",
            operation_id=request.operation_id,
        )
    if not isinstance(binding, ApprovalBinding):
        raise TypeError("binding must be an ApprovalBinding or None")
    expected_operation = f"{request.kind.value}:{request.name}"
    if (
        binding.transaction_id != request.transaction_id
        or binding.server_id != request.server_id
        or binding.operation != expected_operation
        or binding.operation_class is not contract.operation_class
        or binding.effect_contract_version != contract.version
    ):
        raise StaleApprovalError(
            "approval binding no longer matches the external operation",
            correlation_id=binding.approval_id,
            operation_id=request.operation_id,
        )


def _validate_request_contract(request: OperationRequest, contract: EffectContract) -> None:
    if not isinstance(request, OperationRequest):
        raise TypeError("request must be an OperationRequest")
    if not isinstance(contract, EffectContract):
        raise TypeError("contract must be an EffectContract")
    if request.name != contract.operation:
        raise ValueError("request name must match effect-contract operation")
    if request.transaction_id is None:
        raise ValueError("external effect requests require a transaction_id")


__all__ = [
    "can_automatically_retry",
    "is_automatic_retry_eligible",
    "is_external_effect",
    "require_automatic_retry_eligibility",
    "requires_fresh_approval",
    "stable_idempotency_key",
    "validate_fresh_approval_binding",
]
