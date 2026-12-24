"""Escalation handler contracts and control-safe console behavior."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Iterator
from datetime import datetime, timezone
from threading import Event

import pytest

import secureprotocol
from secureprotocol import (
    ApprovalBinding,
    ApprovalDecision,
    ApprovalReviewDecision,
    ApprovalReviewRequest,
    ConsoleEscalationHandler,
    EscalationService,
    OperationClass,
    ReconciliationReviewRequest,
    TransactionStateError,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _binding() -> ApprovalBinding:
    return ApprovalBinding(
        approval_id="approval-1",
        transaction_id="transaction-1",
        server_id="server-1",
        operation="call_tool:transfer_funds",
        canonical_argument_digest="a" * 64,
        operation_class=OperationClass.IRREVERSIBLE_EXTERNAL,
        grant_id="grant-1",
        policy_version="policy-v1",
        effect_contract_version="effect-v1",
        configuration_version="configuration-v1",
        session_risk_digest="b" * 64,
        expires_at=datetime(2025, 1, 1, 1, tzinfo=timezone.utc),
    )


def _approval_request(*, operation: str | None = None) -> ApprovalReviewRequest:
    binding = _binding()
    if operation is not None:
        binding = ApprovalBinding(
            approval_id=binding.approval_id,
            transaction_id=binding.transaction_id,
            server_id=binding.server_id,
            operation=operation,
            canonical_argument_digest=binding.canonical_argument_digest,
            operation_class=binding.operation_class,
            grant_id=binding.grant_id,
            policy_version=binding.policy_version,
            effect_contract_version=binding.effect_contract_version,
            configuration_version=binding.configuration_version,
            session_risk_digest=binding.session_risk_digest,
            expires_at=binding.expires_at,
        )
    return ApprovalReviewRequest(
        binding=binding,
        decision_reasons=("irreversible external effect",),
        recovery_limitations=("cannot automatically restore the recipient balance",),
    )


def _reader(values: list[str]) -> Iterator[str]:
    return iter(values)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("response", "expected"),
    (("approve", ApprovalDecision.APPROVE), ("deny", ApprovalDecision.DENY)),
)
async def test_console_handler_returns_reviewer_attributed_approval_decision(
    response: str, expected: ApprovalDecision
) -> None:
    """Console review records the configured trusted reviewer identity.

    **Validates: Requirements 6.8, 14.3**
    """
    inputs = _reader([response])
    handler = ConsoleEscalationHandler("reviewer-7", input_reader=lambda: next(inputs))

    decision = await handler.review_approval(_approval_request())

    assert decision.decision is expected
    assert decision.reviewer_id == "reviewer-7"
    assert decision.reason is not None


@pytest.mark.anyio
async def test_console_handler_reprompts_after_invalid_input() -> None:
    """Unrecognized console input cannot silently authorize a request.

    **Validates: Requirements 6.9, 14.3**
    """
    inputs = _reader(["allow", "approve"])
    output: list[str] = []
    handler = ConsoleEscalationHandler(
        "reviewer-1", input_reader=lambda: next(inputs), output_writer=output.append
    )

    decision = await handler.review_approval(_approval_request())

    assert decision.decision is ApprovalDecision.APPROVE
    assert any("Invalid decision" in line for line in output)


@pytest.mark.anyio
async def test_console_handler_denies_approval_on_eof() -> None:
    """EOF fails closed rather than treating a missing response as approval.

    **Validates: Requirements 6.9, 14.3**
    """
    handler = ConsoleEscalationHandler("reviewer-1", input_reader=lambda: "")

    decision = await handler.review_approval(_approval_request())

    assert decision.decision is ApprovalDecision.DENY
    assert decision.reason == "console input reached EOF"


@pytest.mark.anyio
async def test_console_reconciliation_uses_only_listed_actions_and_identity() -> None:
    """Reconciliation review propagates identity and cannot select an unlisted action.

    **Validates: Requirements 6.8, 14.3**
    """
    inputs = _reader(["retry", "mark_complete"])
    output: list[str] = []
    handler = ConsoleEscalationHandler(
        "reviewer-9", input_reader=lambda: next(inputs), output_writer=output.append
    )
    request = ReconciliationReviewRequest(
        case_id="case-1",
        transaction_id="transaction-1",
        summary="The remote server disconnected after dispatch.",
        allowed_actions=frozenset({"mark_complete", "abort"}),
    )

    decision = await handler.review_reconciliation(request)

    assert decision.reviewer_id == "reviewer-9"
    assert decision.action == "mark_complete"
    assert any("Invalid reconciliation action" in line for line in output)


def test_console_renderer_escapes_controls_and_bounds_all_output() -> None:
    """Untrusted details cannot inject terminal controls or exceed display limits.

    **Validates: Requirements 6.13**
    """
    untrusted = "pay\x1b[2J\r\nrecipient\u202e" + ("x" * 2_000)
    handler = ConsoleEscalationHandler("reviewer-1", max_display_chars=80)

    rendered = handler.render_approval_request(_approval_request(operation=untrusted))

    assert len(rendered) <= 80
    assert "\x1b" not in rendered
    assert "\r" not in rendered
    assert "\u202e" not in rendered
    assert "\\x1b" in rendered or "… [truncated]" in rendered


@pytest.mark.anyio
async def test_console_wait_does_not_block_event_loop() -> None:
    """A terminal read waits in a worker so unrelated async work still advances.

    **Validates: Requirements 16.7, 17.6**
    """
    reader_started = Event()
    release_reader = Event()

    def blocked_reader() -> str:
        reader_started.set()
        release_reader.wait(timeout=2)
        return "deny"

    handler = ConsoleEscalationHandler("reviewer-1", input_reader=blocked_reader)
    review = asyncio.create_task(handler.review_approval(_approval_request()))
    await asyncio.wait_for(asyncio.to_thread(reader_started.wait), timeout=1)

    heartbeat = False

    async def advance_heartbeat() -> None:
        nonlocal heartbeat
        await asyncio.sleep(0)
        heartbeat = True

    await asyncio.wait_for(advance_heartbeat(), timeout=0.1)
    assert heartbeat
    release_reader.set()
    assert (await asyncio.wait_for(review, timeout=1)).decision is ApprovalDecision.DENY


@pytest.mark.anyio
async def test_cancelling_console_review_propagates_cancellation() -> None:
    """Cancellation remains observable while the worker owns a blocking read.

    **Validates: Requirements 16.7**
    """
    reader_started = Event()
    release_reader = Event()

    def blocked_reader() -> str:
        reader_started.set()
        release_reader.wait(timeout=2)
        return "approve"

    handler = ConsoleEscalationHandler("reviewer-1", input_reader=blocked_reader)
    review = asyncio.create_task(handler.review_approval(_approval_request()))
    await asyncio.wait_for(asyncio.to_thread(reader_started.wait), timeout=1)
    review.cancel()
    with pytest.raises(asyncio.CancelledError):
        await review
    release_reader.set()


@pytest.mark.anyio
async def test_escalation_service_rejects_same_transaction_handler_reentrancy() -> None:
    """A handler callback cannot recurse into another review for its transaction.

    **Validates: Requirements 16.8**
    """

    class ReentrantHandler:
        async def review_approval(self, request: ApprovalReviewRequest) -> ApprovalReviewDecision:
            return await service.review_approval(request)

        async def review_reconciliation(self, request: ReconciliationReviewRequest) -> object:
            raise AssertionError("not used")

    service = EscalationService(ReentrantHandler())

    with pytest.raises(TransactionStateError, match="reentrancy"):
        await service.review_approval(_approval_request())


def test_public_surface_exposes_handler_contracts_not_self_approval_methods() -> None:
    """The supported facade offers review contracts, never Agent self-approval.

    **Validates: Requirements 6.9, 14.2**
    """
    from secureprotocol import ConsoleEscalationHandler, EscalationService, SecureProtocolClient

    assert {"EscalationHandler", "ConsoleEscalationHandler", "EscalationService"} <= set(
        secureprotocol.__all__
    )
    for public_type in (ConsoleEscalationHandler, EscalationService, SecureProtocolClient):
        assert "approve" not in public_type.__dict__
        assert "deny" not in public_type.__dict__
    assert "approve" not in inspect.signature(EscalationService.review_approval).parameters
