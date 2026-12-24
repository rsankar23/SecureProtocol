"""Fresh, single-use approval bindings for one mediated operation.

This module owns the in-memory state machine only. Durable approval requests and
atomic journal consumption are deliberately coordinated by the later approval
orchestration layer. Once this machine consumes an approval it never makes that
approval usable again, including when dispatch is later proven not to have
started.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from .errors import (
    ApprovalDeniedError,
    ApprovalExpiredError,
    ModelValidationError,
    StaleApprovalError,
    TransactionStateError,
)
from .models import OperationClass


def _non_empty(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ModelValidationError(f"{field_name} must be a non-empty string")
    return value


def _digest(value: Any, field_name: str) -> str:
    value = _non_empty(value, field_name)
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value.lower()):
        raise ModelValidationError(f"{field_name} must be a lowercase SHA-256 digest")
    return value.lower()


def _utc_datetime(value: Any, field_name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ModelValidationError(f"{field_name} must be a timezone-aware datetime")
    return value.astimezone(timezone.utc)


class ApprovalStatus(StrEnum):
    """Reviewer decision and irreversible consumption status."""

    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"
    VOIDED = "voided"
    CONSUMED = "consumed"


class DispatchStatus(StrEnum):
    """The dispatch certainty recorded after a consumed approval."""

    NOT_ATTEMPTED = "not_attempted"
    DISPATCHED = "dispatched"
    NOT_DISPATCHED = "not_dispatched"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ApprovalBinding:
    """Immutable, secret-safe context a reviewer authorizes exactly once."""

    approval_id: str
    transaction_id: str
    server_id: str
    operation: str
    canonical_argument_digest: str
    operation_class: OperationClass
    grant_id: str
    policy_version: str
    effect_contract_version: str
    configuration_version: str
    session_risk_digest: str
    expires_at: datetime

    def __post_init__(self) -> None:
        for field_name in (
            "approval_id",
            "transaction_id",
            "server_id",
            "operation",
            "grant_id",
            "policy_version",
            "effect_contract_version",
            "configuration_version",
        ):
            object.__setattr__(self, field_name, _non_empty(getattr(self, field_name), field_name))
        object.__setattr__(
            self,
            "canonical_argument_digest",
            _digest(self.canonical_argument_digest, "canonical_argument_digest"),
        )
        object.__setattr__(
            self,
            "session_risk_digest",
            _digest(self.session_risk_digest, "session_risk_digest"),
        )
        try:
            operation_class = OperationClass(self.operation_class)
        except (TypeError, ValueError) as exc:
            raise ModelValidationError("operation_class must be a supported operation class") from exc
        object.__setattr__(self, "operation_class", operation_class)
        object.__setattr__(self, "expires_at", _utc_datetime(self.expires_at, "expires_at"))

    def changed_fields(self, current: "ApprovalBinding") -> frozenset[str]:
        """Return the bound dimensions that do not match current trusted context."""

        if not isinstance(current, ApprovalBinding):
            raise TypeError("current must be an ApprovalBinding")
        fields = (
            "transaction_id",
            "server_id",
            "operation",
            "canonical_argument_digest",
            "operation_class",
            "grant_id",
            "policy_version",
            "effect_contract_version",
            "configuration_version",
            "session_risk_digest",
            "expires_at",
        )
        return frozenset(
            field_name
            for field_name in fields
            if getattr(self, field_name) != getattr(current, field_name)
        )


@dataclass(frozen=True, slots=True)
class ApprovalSnapshot:
    """One immutable observation of a bound approval's state."""

    binding: ApprovalBinding
    status: ApprovalStatus
    dispatch_status: DispatchStatus
    reviewer_id: str | None = None
    reviewer_reason: str | None = None
    decided_at: datetime | None = None
    voided_fields: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.binding, ApprovalBinding):
            raise ModelValidationError("binding must be an ApprovalBinding")
        try:
            object.__setattr__(self, "status", ApprovalStatus(self.status))
            object.__setattr__(self, "dispatch_status", DispatchStatus(self.dispatch_status))
        except (TypeError, ValueError) as exc:
            raise ModelValidationError("approval status is unsupported") from exc
        if self.reviewer_id is not None:
            object.__setattr__(self, "reviewer_id", _non_empty(self.reviewer_id, "reviewer_id"))
        if self.reviewer_reason is not None:
            object.__setattr__(
                self, "reviewer_reason", _non_empty(self.reviewer_reason, "reviewer_reason")
            )
        if self.decided_at is not None:
            object.__setattr__(self, "decided_at", _utc_datetime(self.decided_at, "decided_at"))
        fields = frozenset(_non_empty(value, "voided_field") for value in self.voided_fields)
        object.__setattr__(self, "voided_fields", fields)
        if self.status is ApprovalStatus.PENDING and self.dispatch_status is not DispatchStatus.NOT_ATTEMPTED:
            raise ModelValidationError("pending approval cannot have a dispatch status")
        if self.status is not ApprovalStatus.CONSUMED and self.dispatch_status is not DispatchStatus.NOT_ATTEMPTED:
            raise ModelValidationError("only consumed approval can have a dispatch status")
        reviewer_values = (self.reviewer_id, self.reviewer_reason, self.decided_at)
        if self.status in {ApprovalStatus.APPROVED, ApprovalStatus.DENIED, ApprovalStatus.CONSUMED}:
            if self.reviewer_id is None or self.decided_at is None:
                raise ModelValidationError("reviewed approval requires reviewer identity and timestamp")
        elif any(value is not None for value in reviewer_values):
            if self.reviewer_id is None or self.decided_at is None:
                raise ModelValidationError("reviewer metadata requires identity and timestamp")
        if self.status is ApprovalStatus.VOIDED and not self.voided_fields:
            raise ModelValidationError("voided approval requires changed binding fields")
        if self.status is not ApprovalStatus.VOIDED and self.voided_fields:
            raise ModelValidationError("only voided approval can include changed binding fields")


class ApprovalStateMachine:
    """Serialize one-use approval transitions and reject stale bound context."""

    def __init__(self, *, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._approvals: dict[str, ApprovalSnapshot] = {}
        self._lock = asyncio.Lock()

    async def create(self, binding: ApprovalBinding) -> ApprovalSnapshot:
        """Create one pending approval binding without exposing raw arguments."""

        if not isinstance(binding, ApprovalBinding):
            raise TypeError("binding must be an ApprovalBinding")
        async with self._lock:
            if binding.approval_id in self._approvals:
                raise TransactionStateError("approval identifier is already registered")
            snapshot = ApprovalSnapshot(
                binding=binding,
                status=ApprovalStatus.PENDING,
                dispatch_status=DispatchStatus.NOT_ATTEMPTED,
            )
            self._approvals[binding.approval_id] = snapshot
            return snapshot

    async def snapshot(self, approval_id: str) -> ApprovalSnapshot:
        """Return the current immutable state, applying expiration first."""

        async with self._lock:
            return self._expire_if_needed(self._require(approval_id))

    async def approve(
        self,
        approval_id: str,
        *,
        reviewer_id: str,
        reviewer_reason: str | None = None,
    ) -> ApprovalSnapshot:
        """Record a reviewer approval while it remains fresh."""

        async with self._lock:
            snapshot = self._expire_if_needed(self._require(approval_id))
            if snapshot.status is ApprovalStatus.EXPIRED:
                raise ApprovalExpiredError("approval has expired", correlation_id=approval_id)
            if snapshot.status is not ApprovalStatus.PENDING:
                raise TransactionStateError("only pending approval can be approved")
            return self._replace(
                snapshot,
                status=ApprovalStatus.APPROVED,
                reviewer_id=reviewer_id,
                reviewer_reason=reviewer_reason,
                decided_at=self._now(),
            )

    async def deny(
        self,
        approval_id: str,
        *,
        reviewer_id: str,
        reviewer_reason: str | None = None,
    ) -> ApprovalSnapshot:
        """Record a terminal reviewer denial while it remains fresh."""

        async with self._lock:
            snapshot = self._expire_if_needed(self._require(approval_id))
            if snapshot.status is ApprovalStatus.EXPIRED:
                raise ApprovalExpiredError("approval has expired", correlation_id=approval_id)
            if snapshot.status is not ApprovalStatus.PENDING:
                raise TransactionStateError("only pending approval can be denied")
            return self._replace(
                snapshot,
                status=ApprovalStatus.DENIED,
                reviewer_id=reviewer_id,
                reviewer_reason=reviewer_reason,
                decided_at=self._now(),
            )

    async def consume(self, approval_id: str, *, current: ApprovalBinding) -> ApprovalSnapshot:
        """Atomically validate and consume one approved approval.

        This in-memory convenience transition is retained for callers that do not
        use a journal. Durable orchestration validates first, consumes its journal
        row in the pre-dispatch SQLite transaction, then calls
        :meth:`mark_consumed_after_persistence`.
        """

        await self.validate(approval_id, current=current)
        return await self.mark_consumed_after_persistence(approval_id)

    async def validate(self, approval_id: str, *, current: ApprovalBinding) -> ApprovalSnapshot:
        """Validate an approved binding without consuming it.

        Durable orchestration uses this immediately before its one SQLite
        pre-dispatch transition. A stale binding is still terminally voided here,
        while a valid binding remains approved until journal consumption commits.
        """

        if not isinstance(current, ApprovalBinding):
            raise TypeError("current must be an ApprovalBinding")
        async with self._lock:
            snapshot = self._expire_if_needed(self._require(approval_id))
            if snapshot.status is ApprovalStatus.EXPIRED:
                raise ApprovalExpiredError("approval has expired", correlation_id=approval_id)
            if snapshot.status is ApprovalStatus.DENIED:
                raise ApprovalDeniedError("approval was denied", correlation_id=approval_id)
            if snapshot.status is not ApprovalStatus.APPROVED:
                raise TransactionStateError("only approved approval can be consumed")
            changed_fields = snapshot.binding.changed_fields(current)
            if changed_fields:
                self._replace(
                    snapshot,
                    status=ApprovalStatus.VOIDED,
                    voided_fields=changed_fields,
                )
                raise StaleApprovalError(
                    "approval binding no longer matches current context",
                    correlation_id=approval_id,
                )
            return snapshot

    async def mark_consumed_after_persistence(self, approval_id: str) -> ApprovalSnapshot:
        """Mirror a committed durable pre-dispatch approval consumption.

        This does not perform another clock check because the journal transaction
        is the authoritative consumption point. Callers must first validate the
        binding and atomically consume the durable row.
        """

        async with self._lock:
            snapshot = self._require(approval_id)
            if snapshot.status is not ApprovalStatus.APPROVED:
                raise TransactionStateError("only approved approval can be consumed")
            return self._replace(snapshot, status=ApprovalStatus.CONSUMED)

    async def mark_dispatched(self, approval_id: str) -> ApprovalSnapshot:
        """Record the sole permitted dispatch attempt for a consumed approval."""

        return await self._set_dispatch_status(approval_id, DispatchStatus.DISPATCHED)

    async def mark_not_dispatched(self, approval_id: str) -> ApprovalSnapshot:
        """Record proven non-dispatch without restoring the consumed approval."""

        return await self._set_dispatch_status(approval_id, DispatchStatus.NOT_DISPATCHED)

    async def mark_unknown(self, approval_id: str) -> ApprovalSnapshot:
        """Record ambiguous dispatch certainty without restoring consumption."""

        return await self._set_dispatch_status(approval_id, DispatchStatus.UNKNOWN)

    async def _set_dispatch_status(
        self, approval_id: str, dispatch_status: DispatchStatus
    ) -> ApprovalSnapshot:
        async with self._lock:
            snapshot = self._require(approval_id)
            if snapshot.status is not ApprovalStatus.CONSUMED:
                raise TransactionStateError("only consumed approval can record dispatch certainty")
            if snapshot.dispatch_status is not DispatchStatus.NOT_ATTEMPTED:
                raise TransactionStateError("approval already has a dispatch result")
            return self._replace(snapshot, dispatch_status=dispatch_status)

    def _expire_if_needed(self, snapshot: ApprovalSnapshot) -> ApprovalSnapshot:
        if snapshot.status in {ApprovalStatus.PENDING, ApprovalStatus.APPROVED} and self._now() >= snapshot.binding.expires_at:
            return self._replace(snapshot, status=ApprovalStatus.EXPIRED)
        return snapshot

    def _replace(self, snapshot: ApprovalSnapshot, **changes: object) -> ApprovalSnapshot:
        updated = replace(snapshot, **changes)
        self._approvals[updated.binding.approval_id] = updated
        return updated

    def _require(self, approval_id: str) -> ApprovalSnapshot:
        approval_id = _non_empty(approval_id, "approval_id")
        try:
            return self._approvals[approval_id]
        except KeyError as exc:
            raise TransactionStateError("approval is not registered") from exc

    def _now(self) -> datetime:
        return _utc_datetime(self._clock(), "clock result")


__all__ = [
    "ApprovalBinding",
    "ApprovalSnapshot",
    "ApprovalStateMachine",
    "ApprovalStatus",
    "DispatchStatus",
]
