"""Mediated asynchronous facade for supported MCP operations."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any
from uuid import uuid4

from .adapter import (
    InspectionMetadata,
    MCPAdapterError,
    MCPRequestCancelledError,
    PromptGetResult,
    PromptPage,
    ResourcePage,
    ResourceReadResult,
    StdioMCPAdapter,
    ToolCallResult,
    ToolPage,
)
from .audit import AuditRecorder
from .capability import CapabilityAttenuation, CapabilityGrant, CapabilityManager
from .configuration import ConfigurationSnapshot, ConfigurationSnapshotManager
from .detector import DetectorBinding
from .deadline_quota import DeadlineAndQuotaManager
from .errors import (
    ApprovalRequiredError,
    AuditWriteError,
    BackpressureError,
    CapabilityDeniedError,
    ConfigurationError,
    DeadlineExceededError,
    DetectorFailedError,
    PolicyDeniedError,
    UnsupportedOperationError,
)
from .inspection import InspectionPipeline, InspectionReport, OversizedPayloadPolicy
from .launch import LaunchPolicy
from .models import (
    AuditEventType,
    DeadlineBudget,
    DeadlineStage,
    Finding,
    LaunchSpec,
    OperationKind,
    OperationOutcome,
    OperationRequest,
    OutcomeStatus,
    ResponseReleaseStatus,
    QuotaLimits,
    WithheldResult,
)
from .payload import PayloadBounds, canonical_serialize
from .policy import DecisionOutcome, PolicyEngine
from .providers import KeyProvider, KeyPurpose, SecurityProviderAccess
from .risk import SessionRiskEvaluation, SessionRiskEvent, SessionRiskTracker

OutcomeSink = Callable[[OperationOutcome], None]


class SecureProtocolClient:
    """Expose only SecureProtocol-mediated MCP operation families.

    Each active-session operation is authorized, request-inspected, dispatched
    once, recorded as an execution outcome, and response-inspected. The raw MCP
    session and blocked response content are never exposed by this facade.
    """

    __slots__ = (
        "_adapter",
        "_audit_recorder",
        "_capability_grant",
        "_capability_manager",
        "_configuration_manager",
        "_deadline_quota_manager",
        "_explicit_payload_bounds",
        "_inspection_pipeline",
        "_outcome_sink",
        "_outcomes",
        "_pending_attenuations",
        "_oversized_payload_policy",
        "_risk_tracker",
        "_security_providers",
        "_session_admitted",
        "_session_id",
    )

    def __init__(
        self,
        launch_spec: LaunchSpec,
        launch_policy: LaunchPolicy,
        deadline_budget: DeadlineBudget,
        *,
        environment: Mapping[str, str] | None = None,
        session_id: str = "mcp-session",
        configuration_manager: ConfigurationSnapshotManager | None = None,
        capability_manager: CapabilityManager | None = None,
        capability_grant: CapabilityGrant | None = None,
        key_provider: KeyProvider | None = None,
        detector_bindings: Sequence[DetectorBinding] = (),
        detector_concurrency_limit: int | None = None,
        detector_queue_limit: int | None = None,
        payload_bounds: PayloadBounds | None = None,
        oversized_payload_policy: OversizedPayloadPolicy = OversizedPayloadPolicy.DENY,
        risk_tracker: SessionRiskTracker | None = None,
        outcome_sink: OutcomeSink | None = None,
        audit_recorder: AuditRecorder | None = None,
        deadline_quota_manager: DeadlineAndQuotaManager | None = None,
    ) -> None:
        if configuration_manager is not None and not isinstance(
            configuration_manager, ConfigurationSnapshotManager
        ):
            raise TypeError(
                "configuration_manager must be a ConfigurationSnapshotManager"
            )
        if (capability_manager is None) != (capability_grant is None):
            raise TypeError(
                "capability_manager and capability_grant must be supplied together"
            )
        if capability_manager is not None and not isinstance(
            capability_manager, CapabilityManager
        ):
            raise TypeError("capability_manager must be a CapabilityManager")
        if capability_grant is not None and not isinstance(
            capability_grant, CapabilityGrant
        ):
            raise TypeError("capability_grant must be a CapabilityGrant")
        if key_provider is not None and not isinstance(key_provider, KeyProvider):
            raise TypeError("key_provider must satisfy the KeyProvider contract")
        if payload_bounds is not None and not isinstance(payload_bounds, PayloadBounds):
            raise TypeError("payload_bounds must be PayloadBounds when supplied")
        try:
            oversized_policy = OversizedPayloadPolicy(oversized_payload_policy)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "oversized_payload_policy must be an OversizedPayloadPolicy"
            ) from exc
        if risk_tracker is not None and not isinstance(risk_tracker, SessionRiskTracker):
            raise TypeError("risk_tracker must be a SessionRiskTracker")
        if outcome_sink is not None and not callable(outcome_sink):
            raise TypeError("outcome_sink must be callable")
        if audit_recorder is not None and not isinstance(audit_recorder, AuditRecorder):
            raise TypeError("audit_recorder must be an AuditRecorder")
        if deadline_quota_manager is not None and not isinstance(
            deadline_quota_manager, DeadlineAndQuotaManager
        ):
            raise TypeError("deadline_quota_manager must be a DeadlineAndQuotaManager")

        self._adapter = StdioMCPAdapter(
            launch_spec,
            launch_policy,
            deadline_budget,
            environment=environment,
            session_id=session_id,
        )
        self._session_id = session_id
        self._audit_recorder = audit_recorder
        self._configuration_manager = configuration_manager
        if deadline_quota_manager is not None:
            self._deadline_quota_manager = deadline_quota_manager
        elif configuration_manager is not None:
            snapshot = configuration_manager.capture_snapshot()
            self._deadline_quota_manager = DeadlineAndQuotaManager(
                quotas=_snapshot_quotas(snapshot),
                deadline_budget=_snapshot_deadline(snapshot),
            )
        else:
            self._deadline_quota_manager = None
        self._session_admitted = False
        self._capability_manager = capability_manager
        self._capability_grant = capability_grant
        self._security_providers = SecurityProviderAccess(key_provider=key_provider)
        self._inspection_pipeline = InspectionPipeline(
            detector_bindings,
            detector_concurrency_limit=detector_concurrency_limit,
            detector_queue_limit=detector_queue_limit,
        )
        self._explicit_payload_bounds = payload_bounds
        self._oversized_payload_policy = oversized_policy
        self._risk_tracker = risk_tracker or SessionRiskTracker(
            max_events_per_session=256,
            max_findings_per_event=64,
        )
        self._outcomes: dict[str, OperationOutcome] = {}
        self._pending_attenuations: list[tuple[str, str]] = []
        self._outcome_sink = outcome_sink
        if capability_manager is not None and capability_grant is not None:
            capability_manager.register(capability_grant)

    async def start(self) -> SecureProtocolClient:
        """Start and initialize the local stdio MCP session."""

        manager = self._deadline_quota_manager
        if manager is not None and not self._session_admitted:
            await manager.acquire_session(self._session_id)
            self._session_admitted = True
        try:
            await self._adapter.start()
        except BaseException:
            if manager is not None and self._session_admitted:
                await manager.release_session(self._session_id)
                self._session_admitted = False
            raise
        return self

    async def close(self) -> None:
        """Close the session and terminate its owned subprocess."""

        try:
            await self._adapter.close()
        finally:
            manager = self._deadline_quota_manager
            if manager is not None and self._session_admitted:
                await manager.release_session(self._session_id)
                self._session_admitted = False

    async def __aenter__(self) -> SecureProtocolClient:
        return await self.start()

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    def get_operation_outcome(self, operation_id: str) -> OperationOutcome | None:
        """Return the latest content-free execution record for an operation."""

        if not isinstance(operation_id, str) or not operation_id.strip():
            raise ValueError("operation_id must be a non-empty string")
        return self._outcomes.get(operation_id)

    def attenuate_capability(
        self, request: CapabilityAttenuation
    ) -> CapabilityGrant:
        """Narrow the grant used by subsequent operations."""

        if self._capability_manager is None or self._capability_grant is None:
            raise CapabilityDeniedError("no capability grant is configured")
        parent_grant_id = self._capability_grant.grant_id
        child = self._capability_manager.attenuate(self._capability_grant, request)
        self._capability_grant = child
        self._pending_attenuations.append((parent_grant_id, child.grant_id))
        return child

    async def list_tools(
        self,
        cursor: str | None = None,
        *,
        deadline_budget: DeadlineBudget | None = None,
    ) -> ToolPage | WithheldResult:
        """Return one page of inspected tool definitions."""

        return await self._mediate(
            OperationKind.LIST_TOOLS,
            arguments={} if cursor is None else {"cursor": cursor},
            deadline_budget=deadline_budget,
            dispatch=lambda budget: self._adapter.list_tools(
                cursor, deadline_budget=budget
            ),
        )

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        deadline_budget: DeadlineBudget | None = None,
        operation_id: str | None = None,
    ) -> ToolCallResult | WithheldResult:
        """Inspect, authorize, and invoke one mediated tool."""

        resolved_operation_id = operation_id or str(uuid4())
        return await self._mediate(
            OperationKind.CALL_TOOL,
            name=name,
            arguments={} if arguments is None else arguments,
            deadline_budget=deadline_budget,
            operation_id=resolved_operation_id,
            dispatch=lambda budget: self._adapter.call_tool(
                name,
                arguments,
                deadline_budget=budget,
                operation_id=resolved_operation_id,
            ),
        )

    async def list_resources(
        self,
        cursor: str | None = None,
        *,
        deadline_budget: DeadlineBudget | None = None,
    ) -> ResourcePage | WithheldResult:
        """Return one page of inspected resource definitions."""

        return await self._mediate(
            OperationKind.LIST_RESOURCES,
            arguments={} if cursor is None else {"cursor": cursor},
            deadline_budget=deadline_budget,
            dispatch=lambda budget: self._adapter.list_resources(
                cursor, deadline_budget=budget
            ),
        )

    async def read_resource(
        self,
        uri: str,
        *,
        deadline_budget: DeadlineBudget | None = None,
    ) -> ResourceReadResult | WithheldResult:
        """Authorize, read, and inspect one resource."""

        return await self._mediate(
            OperationKind.READ_RESOURCE,
            name=uri,
            deadline_budget=deadline_budget,
            dispatch=lambda budget: self._adapter.read_resource(
                uri, deadline_budget=budget
            ),
        )

    async def list_prompts(
        self,
        cursor: str | None = None,
        *,
        deadline_budget: DeadlineBudget | None = None,
    ) -> PromptPage | WithheldResult:
        """Return one page of inspected prompt definitions."""

        return await self._mediate(
            OperationKind.LIST_PROMPTS,
            arguments={} if cursor is None else {"cursor": cursor},
            deadline_budget=deadline_budget,
            dispatch=lambda budget: self._adapter.list_prompts(
                cursor, deadline_budget=budget
            ),
        )

    async def get_prompt(
        self,
        name: str,
        arguments: Mapping[str, str] | None = None,
        *,
        deadline_budget: DeadlineBudget | None = None,
    ) -> PromptGetResult | WithheldResult:
        """Authorize, retrieve, and inspect one prompt."""

        return await self._mediate(
            OperationKind.GET_PROMPT,
            name=name,
            arguments={} if arguments is None else arguments,
            deadline_budget=deadline_budget,
            dispatch=lambda budget: self._adapter.get_prompt(
                name,
                arguments,
                deadline_budget=budget,
            ),
        )

    async def request(self, operation: str, /, **parameters: Any) -> object:
        """Route a named supported operation or deny it before server contact."""

        handlers = {
            "list_tools": self.list_tools,
            "call_tool": self.call_tool,
            "list_resources": self.list_resources,
            "read_resource": self.read_resource,
            "list_prompts": self.list_prompts,
            "get_prompt": self.get_prompt,
        }
        if not isinstance(operation, str) or operation not in handlers:
            await self._record_audit(
                event_type=AuditEventType.UNSUPPORTED_OPERATION,
                reason_code="unsupported_mcp_operation",
                metadata={"requested_operation": operation if isinstance(operation, str) else None},
            )
            raise UnsupportedOperationError(
                "The requested MCP operation is not supported"
            )
        return await handlers[operation](**parameters)

    async def _mediate(
        self,
        kind: OperationKind,
        *,
        dispatch: Callable[[DeadlineBudget], Any],
        name: str | None = None,
        arguments: Mapping[str, Any] | None = None,
        deadline_budget: DeadlineBudget | None = None,
        operation_id: str | None = None,
    ) -> Any:
        if not self._adapter.is_active:
            return await dispatch(deadline_budget)  # type: ignore[arg-type]

        manager = self._deadline_quota_manager
        if manager is None:
            # Configuration-free clients fail closed in _authorize before a
            # dispatch can be reached. Retain that behavior without inventing
            # unconfigured resource limits.
            await self._authorize(
                kind,
                name=name,
                arguments=arguments,
                operation_id=operation_id,
                deadline_budget=deadline_budget,
            )
            raise ConfigurationError("deadline and quota configuration is required")

        resolved_operation_id = operation_id or str(uuid4())
        requested_budget = _complete_budget(
            deadline_budget, manager.deadline_template
        )
        async with manager.operation(
            resolved_operation_id, budget=requested_budget
        ) as budget:
            manager.start_stage(budget, DeadlineStage.POLICY)
            request, snapshot, _ = await self._authorize(
                kind,
                name=name,
                arguments=arguments,
                operation_id=resolved_operation_id,
                deadline_budget=budget,
            )
            await self._flush_pending_attenuations()
            manager.enforce_payload_bytes(len(_canonical_payload_bytes(request.arguments)))

            manager.start_stage(budget, DeadlineStage.INSPECTION)
            request_report = await self._inspection_pipeline.inspect(
                request.arguments,
                operation_id=request.operation_id,
                bounds=self._payload_bounds(snapshot),
                oversized_policy=self._oversized_payload_policy,
                deadline_budget=budget,
            )
            await self._record_inspection(request, "request", request_report, required=True)
            request_risk = await self._record_risk(
                request, "request_inspection", request_report, required=True
            )
            await self._apply_attenuation(request, request_risk, required=True)
            self._enforce_request_inspection(request, request_report, request_risk)

            manager.start_stage(budget, DeadlineStage.JOURNAL)
            await self._record_audit(
                event_type=AuditEventType.DISPATCH,
                reason_code="dispatch_authorized",
                operation_id=request.operation_id,
                transaction_id=request.transaction_id,
                metadata={
                    "operation_kind": request.kind.value,
                    "operation_name": request.name,
                    "grant_id": self._capability_grant.grant_id
                    if self._capability_grant is not None
                    else None,
                },
                required=True,
            )
            await self._reserve_capability(request)

            manager.start_stage(budget, DeadlineStage.DISPATCH)
            try:
                result = await dispatch(budget)
            except (MCPAdapterError, MCPRequestCancelledError) as exc:
                await self._record_dispatch_failure(request, exc)
                raise

            pending = self._new_execution_outcome(request, result)
            await self._record_outcome(request, pending)
            try:
                manager.start_stage(budget, DeadlineStage.RESPONSE)
                response_report = await self._inspection_pipeline.inspect(
                    _response_payload(result),
                    operation_id=request.operation_id,
                    bounds=self._payload_bounds(snapshot),
                    oversized_policy=self._oversized_payload_policy,
                    deadline_budget=budget,
                )
                await self._record_inspection(
                    request, "response", response_report, required=False
                )
                response_risk = await self._record_risk(
                    request, "response_inspection", response_report, required=False
                )
                await self._apply_attenuation(request, response_risk, required=False)
            except (BackpressureError, DeadlineExceededError):
                return await self._withhold_after_dispatch(
                    request, pending, "response_processing_unavailable"
                )

            withholding_reason = _withholding_reason(response_report, response_risk)
            if withholding_reason is not None:
                return await self._withhold_after_dispatch(
                    request, pending, withholding_reason
                )

            released = replace(
                pending,
                response_release=ResponseReleaseStatus.RELEASED,
            )
            await self._record_outcome(request, released)
            return replace(
                result,
                inspection=InspectionMetadata(
                    operation_id=request.operation_id,
                    truncated=response_report.truncated,
                    truncation_reasons=tuple(
                        reason.value for reason in response_report.truncation_reasons
                    ),
                ),
            )

    async def _authorize(
        self,
        kind: OperationKind,
        *,
        name: str | None,
        arguments: Mapping[str, Any] | None,
        operation_id: str | None,
        deadline_budget: DeadlineBudget | None,
    ) -> tuple[OperationRequest, ConfigurationSnapshot, DeadlineBudget]:
        request = OperationRequest(
            operation_id=operation_id or str(uuid4()),
            session_id=self._session_id,
            server_id=self._adapter.server_identity.digest,
            kind=kind,
            name=name,
            arguments={} if arguments is None else arguments,
        )

        if self._configuration_manager is None:
            engine = PolicyEngine()
            snapshot = None
        else:
            snapshot = self._configuration_manager.capture_snapshot()
            self._validate_detector_configuration(snapshot)
            engine = PolicyEngine(snapshot.policy)
        decision = engine.evaluate(request)
        await self._record_audit(
            event_type=AuditEventType.DECISION,
            reason_code=decision.reason_code.value,
            operation_id=request.operation_id,
            transaction_id=request.transaction_id,
            metadata={
                "decision": decision.outcome.value,
                "policy_version": decision.policy_version,
                "rule_ids": decision.rule_ids,
                "operation_kind": request.kind.value,
                "operation_name": request.name,
                "server_id": request.server_id,
            },
            required=decision.outcome is DecisionOutcome.ALLOW,
        )

        if decision.outcome is DecisionOutcome.DENY:
            raise PolicyDeniedError(
                f"Policy denied the operation: {decision.reason_code.value}",
                operation_id=request.operation_id,
            )
        if decision.outcome is DecisionOutcome.REQUIRE_APPROVAL:
            await self._record_audit(
                event_type=AuditEventType.APPROVAL,
                reason_code="approval_required",
                operation_id=request.operation_id,
                transaction_id=request.transaction_id,
                metadata={
                    "policy_version": decision.policy_version,
                    "rule_ids": decision.rule_ids,
                    "operation_kind": request.kind.value,
                    "operation_name": request.name,
                },
            )
            raise ApprovalRequiredError(
                "The operation requires fresh human approval",
                operation_id=request.operation_id,
            )
        if snapshot is None:
            raise PolicyDeniedError(
                "Policy denied the operation: default_deny",
                operation_id=request.operation_id,
            )

        if kind is OperationKind.CALL_TOOL:
            await self._security_providers.get_key(KeyPurpose.CANONICAL_ARGUMENTS)

        return request, snapshot, deadline_budget or _snapshot_deadline(snapshot)

    async def _reserve_capability(self, request: OperationRequest) -> None:
        if self._capability_manager is None or self._capability_grant is None:
            raise CapabilityDeniedError(
                "no capability grant is configured",
                operation_id=request.operation_id,
            )
        try:
            await self._capability_manager.reserve_call(
                self._capability_grant, request
            )
        except CapabilityDeniedError as exc:
            raise CapabilityDeniedError(
                str(exc), operation_id=request.operation_id
            ) from None

    def _validate_detector_configuration(
        self, snapshot: ConfigurationSnapshot
    ) -> None:
        configured = {
            (
                item["detector_id"],
                item["version"],
                item["required"],
                float(item["timeout_seconds"]),
            )
            for item in snapshot.detectors["detectors"]
        }
        runtime = {
            (
                binding.detector_id,
                binding.version,
                binding.required,
                binding.timeout_seconds,
            )
            for binding in self._inspection_pipeline.detector_bindings
        }
        if configured != runtime:
            raise ConfigurationError(
                "configured detector metadata does not match runtime detector bindings"
            )

    def _payload_bounds(self, snapshot: ConfigurationSnapshot) -> PayloadBounds:
        if self._explicit_payload_bounds is not None:
            return self._explicit_payload_bounds
        return PayloadBounds(
            max_depth=16,
            max_items=1024,
            max_bytes=int(snapshot.quota["max_payload_bytes"]),
        )

    async def _record_risk(
        self,
        request: OperationRequest,
        event_type: str,
        report: InspectionReport,
        *,
        required: bool,
    ) -> SessionRiskEvaluation:
        risk_event = SessionRiskEvent(
            event_id=str(uuid4()),
            session_id=request.session_id,
            operation_id=request.operation_id,
            operation_kind=request.kind,
            operation_name=request.name or request.kind.value,
            event_type=event_type,
        )
        evaluation = self._risk_tracker.record_event(
            risk_event,
            findings=report.findings,
        )
        for finding in report.findings:
            await self._record_finding(request, finding, required=required)
        for finding in evaluation.findings:
            await self._record_finding(request, finding, required=required)
        return evaluation

    async def _apply_attenuation(
        self,
        request: OperationRequest,
        evaluation: SessionRiskEvaluation,
        *,
        required: bool,
    ) -> None:
        if not evaluation.attenuations:
            return
        if self._capability_manager is None or self._capability_grant is None:
            return
        for attenuation in evaluation.attenuations:
            parent = self._capability_grant
            child = self._capability_manager.attenuate(parent, attenuation)
            await self._record_audit(
                event_type=AuditEventType.ATTENUATION,
                reason_code="capability_attenuated",
                operation_id=request.operation_id,
                transaction_id=request.transaction_id,
                metadata={
                    "parent_grant_id": parent.grant_id,
                    "child_grant_id": child.grant_id,
                },
                required=required,
            )
            self._capability_grant = child

    async def _flush_pending_attenuations(self) -> None:
        while self._pending_attenuations:
            parent_grant_id, child_grant_id = self._pending_attenuations[0]
            await self._record_audit(
                event_type=AuditEventType.ATTENUATION,
                reason_code="capability_attenuated",
                metadata={
                    "parent_grant_id": parent_grant_id,
                    "child_grant_id": child_grant_id,
                },
                required=True,
            )
            self._pending_attenuations.pop(0)

    async def _record_inspection(
        self,
        request: OperationRequest,
        phase: str,
        report: InspectionReport,
        *,
        required: bool,
    ) -> None:
        await self._record_audit(
            event_type=AuditEventType.INSPECTION,
            reason_code=f"{phase}_inspection_completed",
            operation_id=request.operation_id,
            transaction_id=request.transaction_id,
            metadata={
                "phase": phase,
                "truncated": report.truncated,
                "truncation_reasons": tuple(
                    reason.value for reason in report.truncation_reasons
                ),
                "finding_count": len(report.findings),
                "required_detector_failed": report.required_detector_failed,
                "blocked": report.blocked,
                "approval_required": report.approval_required,
            },
            required=required,
        )

    async def _record_finding(
        self,
        request: OperationRequest,
        finding: Finding,
        *,
        required: bool,
    ) -> None:
        manager = self._deadline_quota_manager
        if manager is not None:
            manager.record_finding(request.operation_id)
        await self._record_audit(
            event_type=AuditEventType.FINDING,
            reason_code="sequence_finding"
            if finding.contributing_event_ids
            else "inspection_finding",
            operation_id=request.operation_id,
            transaction_id=request.transaction_id,
            metadata={
                "finding_id": finding.finding_id,
                "detector_id": finding.detector_id,
                "detector_version": finding.detector_version,
                "category": finding.category.value,
                "severity": finding.severity.value,
                "contributing_event_ids": finding.contributing_event_ids,
            },
            required=required,
        )

    async def _record_audit(
        self,
        *,
        event_type: AuditEventType,
        reason_code: str,
        metadata: Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
        operation_id: str | None = None,
        required: bool = False,
    ) -> None:
        manager = self._deadline_quota_manager
        if manager is not None and operation_id is not None:
            manager.record_audit_event(operation_id)
        if self._audit_recorder is None:
            return
        emission = await self._audit_recorder.record(
            session_id=self._session_id,
            transaction_id=transaction_id,
            operation_id=operation_id,
            event_type=event_type,
            reason_code=reason_code,
            metadata=metadata,
        )
        if required and not emission.required_sinks_succeeded:
            raise AuditWriteError(
                "A required audit sink failed before dispatch",
                correlation_id=emission.event.event_id,
                operation_id=operation_id,
            )

    @staticmethod
    def _enforce_request_inspection(
        request: OperationRequest,
        report: InspectionReport,
        risk: SessionRiskEvaluation,
    ) -> None:
        if report.required_detector_failed:
            raise DetectorFailedError(
                "A required request detector failed",
                operation_id=request.operation_id,
            )
        if report.blocked:
            raise PolicyDeniedError(
                "The request payload exceeded configured inspection bounds",
                operation_id=request.operation_id,
            )
        if report.approval_required:
            raise ApprovalRequiredError(
                "The request payload requires approval before dispatch",
                operation_id=request.operation_id,
            )
        if risk.decision is not None:
            if risk.decision.outcome is DecisionOutcome.DENY:
                raise PolicyDeniedError(
                    "Session risk denied the operation",
                    operation_id=request.operation_id,
                )
            raise ApprovalRequiredError(
                "Session risk requires approval before dispatch",
                operation_id=request.operation_id,
            )

    @staticmethod
    def _new_execution_outcome(
        request: OperationRequest,
        result: object,
    ) -> OperationOutcome:
        status = (
            OutcomeStatus.TOOL_ERROR
            if isinstance(result, ToolCallResult) and result.is_error
            else OutcomeStatus.SUCCEEDED
        )
        return OperationOutcome(
            outcome_id=str(uuid4()),
            operation_id=request.operation_id,
            status=status,
            reason_code=(
                "mcp_tool_error"
                if status is OutcomeStatus.TOOL_ERROR
                else "mcp_operation_succeeded"
            ),
            response_release=ResponseReleaseStatus.PENDING,
        )

    async def _record_dispatch_failure(
        self,
        request: OperationRequest,
        error: MCPAdapterError | MCPRequestCancelledError,
    ) -> None:
        """Record dispatch certainty without turning ambiguity into failure."""

        status = error.outcome_status
        outcome = OperationOutcome(
            outcome_id=str(uuid4()),
            operation_id=request.operation_id,
            status=status,
            reason_code=getattr(error, "reason_code", "mcp_request_cancelled"),
            response_release=ResponseReleaseStatus.NOT_APPLICABLE,
            reconciliation_case_id=(
                f"reconciliation-{uuid4()}"
                if status is OutcomeStatus.UNKNOWN
                else None
            ),
        )
        await self._record_outcome(request, outcome)

    async def _withhold_after_dispatch(
        self,
        request: OperationRequest,
        pending: OperationOutcome,
        reason_code: str,
    ) -> WithheldResult:
        """Withhold an unprocessed response while retaining its execution outcome."""

        withheld_outcome = replace(
            pending,
            response_release=ResponseReleaseStatus.WITHHELD,
            reason_code=reason_code,
        )
        await self._record_outcome(request, withheld_outcome)
        return WithheldResult(
            operation_id=request.operation_id,
            outcome_id=pending.outcome_id,
            execution_status=pending.status,
            reason_code=reason_code,
        )

    async def _record_outcome(
        self,
        request: OperationRequest,
        outcome: OperationOutcome,
    ) -> None:
        self._outcomes[outcome.operation_id] = outcome
        if self._outcome_sink is not None:
            self._outcome_sink(outcome)
        await self._record_audit(
            event_type=AuditEventType.OUTCOME,
            reason_code=outcome.reason_code,
            operation_id=outcome.operation_id,
            transaction_id=request.transaction_id,
            metadata={
                "outcome_id": outcome.outcome_id,
                "status": outcome.status.value,
                "response_release": outcome.response_release.value,
            },
        )


def _complete_budget(
    requested: DeadlineBudget | None,
    template: DeadlineBudget,
) -> DeadlineBudget:
    """Overlay caller stage limits on the configured complete stage budget."""

    if requested is None:
        return template
    stages = dict(template.stage_seconds)
    stages.update(requested.stage_seconds)
    for stage, seconds in tuple(stages.items()):
        if seconds > requested.total_seconds:
            stages[stage] = requested.total_seconds
    return DeadlineBudget(
        total_seconds=requested.total_seconds,
        stage_seconds=stages,
        started_at_monotonic=requested.started_at_monotonic,
    )


def _canonical_payload_bytes(payload: Mapping[str, Any]) -> bytes:
    """Return the deterministic request representation used for quota admission."""

    return canonical_serialize(payload)


def _snapshot_quotas(snapshot: ConfigurationSnapshot) -> QuotaLimits:
    """Build quota limits from the versioned configuration section."""

    return QuotaLimits(
        **{key: value for key, value in snapshot.quota.items() if key != "version"}
    )


def _snapshot_deadline(snapshot: ConfigurationSnapshot) -> DeadlineBudget:
    latency = snapshot.latency
    return DeadlineBudget(
        total_seconds=latency["total_seconds"],
        stage_seconds=latency["stage_seconds"],
    )


def _response_payload(result: object) -> dict[str, Any]:
    if isinstance(result, ToolPage):
        return {
            "tools": [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                    "output_schema": tool.output_schema,
                    "metadata": tool.metadata,
                }
                for tool in result.tools
            ],
            "next_cursor": result.next_cursor,
        }
    if isinstance(result, ToolCallResult):
        return {
            "content": [block.data for block in result.content],
            "structured_content": result.structured_content,
            "is_error": result.is_error,
            "metadata": result.metadata,
        }
    if isinstance(result, ResourcePage):
        return {
            "resources": [
                {
                    "uri": resource.uri,
                    "name": resource.name,
                    "description": resource.description,
                    "mime_type": resource.mime_type,
                    "metadata": resource.metadata,
                }
                for resource in result.resources
            ],
            "next_cursor": result.next_cursor,
        }
    if isinstance(result, ResourceReadResult):
        return {
            "contents": [block.data for block in result.contents],
            "metadata": result.metadata,
        }
    if isinstance(result, PromptPage):
        return {
            "prompts": [
                {
                    "name": prompt.name,
                    "description": prompt.description,
                    "arguments": prompt.arguments,
                    "metadata": prompt.metadata,
                }
                for prompt in result.prompts
            ],
            "next_cursor": result.next_cursor,
        }
    if isinstance(result, PromptGetResult):
        return {
            "description": result.description,
            "messages": [
                {
                    "role": message.role,
                    "content": message.content.data,
                    "metadata": message.metadata,
                }
                for message in result.messages
            ],
            "metadata": result.metadata,
        }
    raise TypeError("unsupported mediated response type")


def _withholding_reason(
    report: InspectionReport,
    risk: SessionRiskEvaluation,
) -> str | None:
    if report.required_detector_failed:
        return "required_response_detector_failed"
    if report.blocked:
        return "oversized_response_denied"
    if report.approval_required:
        return "oversized_response_requires_approval"
    if risk.decision is not None:
        return "response_session_risk_restricted"
    return None


__all__ = ["OutcomeSink", "SecureProtocolClient"]
