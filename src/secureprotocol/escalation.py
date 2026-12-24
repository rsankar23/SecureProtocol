"""Trusted human-escalation contracts and a control-safe console handler.

Handlers are invoked by SecureProtocol's transaction orchestration, not by an
Agent-facing approval API.  The console implementation moves blocking terminal
reads and writes to worker threads, bounds every rendered request, and escapes
all control characters originating in request data.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable
from unicodedata import category

from .approval import ApprovalBinding
from .errors import ModelValidationError, TransactionStateError


_MAX_DISPLAY_CHARS = 16_384
_active_escalation_transactions: ContextVar[frozenset[str]] = ContextVar(
    "active_escalation_transactions", default=frozenset()
)


def _required_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ModelValidationError(f"{field_name} must be a non-empty string")
    return value


def _display_limit(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= _MAX_DISPLAY_CHARS:
        raise ModelValidationError(
            f"max_display_chars must be an integer from 1 through {_MAX_DISPLAY_CHARS}"
        )
    return value


def escape_terminal_text(value: Any) -> str:
    """Return text that cannot execute terminal control sequences.

    All Unicode control and formatting characters are escaped visibly.  This
    includes ASCII escape, C1 controls, carriage returns, and bidirectional
    formatting controls, while ordinary Unicode text remains readable.
    """

    if not isinstance(value, str):
        raise TypeError("display value must be a string")
    escaped: list[str] = []
    for character in value:
        category_name = category(character)
        if category_name.startswith("C"):
            codepoint = ord(character)
            escaped.append(f"\\x{codepoint:02x}" if codepoint <= 0xFF else f"\\u{codepoint:04x}")
        else:
            escaped.append(character)
    return "".join(escaped)


def render_bounded_terminal_text(value: Any, *, max_chars: int) -> str:
    """Escape untrusted text and cap the complete display string."""

    max_chars = _display_limit(max_chars)
    escaped = escape_terminal_text(value)
    if len(escaped) <= max_chars:
        return escaped
    marker = "… [truncated]"
    if max_chars <= len(marker):
        return marker[:max_chars]
    return f"{escaped[: max_chars - len(marker)]}{marker}"


class ApprovalDecision(StrEnum):
    """The only decisions an approval handler may return."""

    APPROVE = "approve"
    DENY = "deny"


@dataclass(frozen=True, slots=True)
class ApprovalReviewRequest:
    """Secret-safe information a trusted reviewer needs before dispatch."""

    binding: ApprovalBinding
    decision_reasons: tuple[str, ...]
    recovery_limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.binding, ApprovalBinding):
            raise ModelValidationError("binding must be an ApprovalBinding")
        object.__setattr__(
            self,
            "decision_reasons",
            tuple(_required_text(reason, "decision_reason") for reason in self.decision_reasons),
        )
        object.__setattr__(
            self,
            "recovery_limitations",
            tuple(
                _required_text(limitation, "recovery_limitation")
                for limitation in self.recovery_limitations
            ),
        )

    @property
    def transaction_id(self) -> str:
        """Return the transaction protected by this reviewer interaction."""

        return self.binding.transaction_id


@dataclass(frozen=True, slots=True)
class ApprovalReviewDecision:
    """A trusted handler's reviewer-attributed allow or deny decision."""

    decision: ApprovalDecision
    reviewer_id: str
    reason: str | None = None

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "decision", ApprovalDecision(self.decision))
        except (TypeError, ValueError) as exc:
            raise ModelValidationError("decision must be approve or deny") from exc
        object.__setattr__(self, "reviewer_id", _required_text(self.reviewer_id, "reviewer_id"))
        if self.reason is not None:
            object.__setattr__(self, "reason", _required_text(self.reason, "reason"))


@dataclass(frozen=True, slots=True)
class ReconciliationReviewRequest:
    """A bounded, action-constrained request to resolve an ambiguous outcome."""

    case_id: str
    transaction_id: str
    summary: str
    allowed_actions: frozenset[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", _required_text(self.case_id, "case_id"))
        object.__setattr__(self, "transaction_id", _required_text(self.transaction_id, "transaction_id"))
        object.__setattr__(self, "summary", _required_text(self.summary, "summary"))
        actions = frozenset(_required_text(action, "allowed_action") for action in self.allowed_actions)
        if not actions:
            raise ModelValidationError("allowed_actions must not be empty")
        object.__setattr__(self, "allowed_actions", actions)


@dataclass(frozen=True, slots=True)
class ReconciliationReviewDecision:
    """A reviewer-attributed reconciliation choice or an unresolved EOF result."""

    reviewer_id: str
    action: str | None
    reason: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "reviewer_id", _required_text(self.reviewer_id, "reviewer_id"))
        if self.action is not None:
            object.__setattr__(self, "action", _required_text(self.action, "action"))
        if self.reason is not None:
            object.__setattr__(self, "reason", _required_text(self.reason, "reason"))


@runtime_checkable
class EscalationHandler(Protocol):
    """Trusted async boundary for human approval and reconciliation review."""

    async def review_approval(self, request: ApprovalReviewRequest) -> ApprovalReviewDecision:
        """Present an approval request and return a reviewer-attributed decision."""

    async def review_reconciliation(
        self, request: ReconciliationReviewRequest
    ) -> ReconciliationReviewDecision:
        """Present an ambiguous outcome and return a reviewer-attributed resolution."""


class EscalationService:
    """Invoke a trusted handler while rejecting same-transaction reentrancy.

    The service intentionally exposes review operations only.  It has no API
    for an Agent to approve a request directly; orchestration records the
    returned handler decision through the approval and journal layers.
    """

    def __init__(self, handler: EscalationHandler) -> None:
        if not isinstance(handler, EscalationHandler):
            raise TypeError("handler must implement EscalationHandler")
        self._handler = handler

    async def review_approval(self, request: ApprovalReviewRequest) -> ApprovalReviewDecision:
        """Obtain a decision without allowing a nested same-transaction review."""

        decision = await self._invoke(request.transaction_id, self._handler.review_approval, request)
        if not isinstance(decision, ApprovalReviewDecision):
            raise TypeError("approval handler must return ApprovalReviewDecision")
        return decision

    async def review_reconciliation(
        self, request: ReconciliationReviewRequest
    ) -> ReconciliationReviewDecision:
        """Obtain a reconciliation choice without allowing reentrant execution."""

        decision = await self._invoke(
            request.transaction_id, self._handler.review_reconciliation, request
        )
        if not isinstance(decision, ReconciliationReviewDecision):
            raise TypeError("reconciliation handler must return ReconciliationReviewDecision")
        return decision

    async def _invoke(self, transaction_id: str, method: Callable[[Any], Any], request: Any) -> Any:
        active = _active_escalation_transactions.get()
        if transaction_id in active:
            raise TransactionStateError("escalation handler reentrancy is forbidden for this transaction")
        token = _active_escalation_transactions.set(active | {transaction_id})
        try:
            return await method(request)
        finally:
            _active_escalation_transactions.reset(token)


class ConsoleEscalationHandler:
    """A local async console handler with bounded, control-safe output."""

    def __init__(
        self,
        reviewer_id: str,
        *,
        input_reader: Callable[[], str] | None = None,
        output_writer: Callable[[str], object] | None = None,
        max_display_chars: int = 4_096,
    ) -> None:
        self._reviewer_id = _required_text(reviewer_id, "reviewer_id")
        self._input_reader = input_reader or (lambda: input())
        self._output_writer = output_writer or print
        self._max_display_chars = _display_limit(max_display_chars)

    async def review_approval(self, request: ApprovalReviewRequest) -> ApprovalReviewDecision:
        """Render an approval request and read approve or deny without blocking."""

        if not isinstance(request, ApprovalReviewRequest):
            raise TypeError("request must be an ApprovalReviewRequest")
        await self._write(self.render_approval_request(request))
        while True:
            await self._write("Decision [approve/deny]:")
            response = await self._read()
            if response == "":
                return ApprovalReviewDecision(
                    decision=ApprovalDecision.DENY,
                    reviewer_id=self._reviewer_id,
                    reason="console input reached EOF",
                )
            decision = response.strip().lower()
            if decision == ApprovalDecision.APPROVE.value:
                return ApprovalReviewDecision(
                    decision=ApprovalDecision.APPROVE,
                    reviewer_id=self._reviewer_id,
                    reason="approved through console",
                )
            if decision == ApprovalDecision.DENY.value:
                return ApprovalReviewDecision(
                    decision=ApprovalDecision.DENY,
                    reviewer_id=self._reviewer_id,
                    reason="denied through console",
                )
            await self._write("Invalid decision. Enter approve or deny.")

    async def review_reconciliation(
        self, request: ReconciliationReviewRequest
    ) -> ReconciliationReviewDecision:
        """Render a case and read one explicitly permitted reconciliation action."""

        if not isinstance(request, ReconciliationReviewRequest):
            raise TypeError("request must be a ReconciliationReviewRequest")
        await self._write(self.render_reconciliation_request(request))
        while True:
            await self._write("Reconciliation action:")
            response = await self._read()
            if response == "":
                return ReconciliationReviewDecision(
                    reviewer_id=self._reviewer_id,
                    action=None,
                    reason="console input reached EOF",
                )
            action = response.strip()
            if action in request.allowed_actions:
                return ReconciliationReviewDecision(
                    reviewer_id=self._reviewer_id,
                    action=action,
                    reason="selected through console",
                )
            await self._write("Invalid reconciliation action. Choose a listed action.")

    def render_approval_request(self, request: ApprovalReviewRequest) -> str:
        """Return one bounded, terminal-safe rendering of an approval request."""

        raw = "\n".join(
            (
                "Approval required",
                f"Transaction: {request.binding.transaction_id}",
                f"Operation: {request.binding.operation}",
                f"Operation class: {request.binding.operation_class.value}",
                f"Decision reasons: {'; '.join(request.decision_reasons) or '(none provided)'}",
                f"Recovery limitations: {'; '.join(request.recovery_limitations) or '(none provided)'}",
            )
        )
        return render_bounded_terminal_text(raw, max_chars=self._max_display_chars)

    def render_reconciliation_request(self, request: ReconciliationReviewRequest) -> str:
        """Return one bounded, terminal-safe rendering of a reconciliation case."""

        raw = "\n".join(
            (
                "Reconciliation required",
                f"Transaction: {request.transaction_id}",
                f"Case: {request.case_id}",
                f"Summary: {request.summary}",
                f"Allowed actions: {', '.join(sorted(request.allowed_actions))}",
            )
        )
        return render_bounded_terminal_text(raw, max_chars=self._max_display_chars)

    async def _read(self) -> str:
        response = await asyncio.to_thread(self._input_reader)
        if not isinstance(response, str):
            raise TypeError("console input reader must return a string")
        return response

    async def _write(self, text: str) -> None:
        await asyncio.to_thread(self._output_writer, text)


__all__ = [
    "ApprovalDecision",
    "ApprovalReviewDecision",
    "ApprovalReviewRequest",
    "ConsoleEscalationHandler",
    "EscalationHandler",
    "EscalationService",
    "ReconciliationReviewDecision",
    "ReconciliationReviewRequest",
    "escape_terminal_text",
    "render_bounded_terminal_text",
]
