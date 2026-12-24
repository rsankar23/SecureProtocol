"""Control-plane latency benchmarks and versioned release gates.

The benchmark runner intentionally measures SecureProtocol controls without MCP
server latency.  It records only aggregated durations and reproducibility
metadata, so benchmark evidence cannot contain operation payloads or secrets.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform as runtime_platform
import tempfile
import time
from typing import Any

from .approval import ApprovalBinding, ApprovalStateMachine
from .cache import BoundedSessionCache, SessionCacheKey
from .deadline_quota import DeadlineAndQuotaManager
from .detector import DetectorBinding, HeuristicInjectionDetector
from .errors import ModelValidationError
from .inspection import InspectionPipeline, OversizedPayloadPolicy
from .journal import TransactionJournal
from .models import (
    DeadlineBudget,
    DeadlineStage,
    OperationClass,
    OperationKind,
    OperationRequest,
    QuotaLimits,
)
from .payload import PayloadBounds
from .policy import PolicyEngine
from .providers import KeyPurpose, SecurityProviderAccess

LATENCY_REPORT_SCHEMA_VERSION = 1
DEFAULT_BENCHMARK_VERSION = "secureprotocol-control-plane-1.0.0"
DEFAULT_CONFIGURATION_VERSION = "1.0.0"
DEFAULT_SCENARIO_CONFIGURATION_VERSION = "control-plane-workloads-1.0.0"
LATENCY_SCENARIOS = (
    "policy_only",
    "inspected_read",
    "journaled_write",
    "approval_resume",
    "cache",
    "saturation",
)
_PERCENTILES = ("p50_ms", "p95_ms", "p99_ms")


def _non_empty(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ModelValidationError(f"{field_name} must be a non-empty string")
    return value


def _finite_non_negative(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelValidationError(f"{field_name} must be a non-negative finite number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ModelValidationError(f"{field_name} must be a non-negative finite number")
    return result


def _positive_integer(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ModelValidationError(f"{field_name} must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class LatencyBenchmarkEnvironment:
    """Runtime metadata needed to reproduce or interpret a latency result."""

    python_version: str
    python_implementation: str
    platform: str
    machine: str
    processor: str
    cpu_count: int
    timer: str

    def __post_init__(self) -> None:
        for field_name in (
            "python_version",
            "python_implementation",
            "platform",
            "machine",
            "processor",
            "timer",
        ):
            object.__setattr__(self, field_name, _non_empty(getattr(self, field_name), field_name))
        object.__setattr__(self, "cpu_count", _positive_integer(self.cpu_count, "cpu_count"))

    @classmethod
    def capture(cls) -> "LatencyBenchmarkEnvironment":
        """Capture stable, non-secret host and timing metadata."""

        return cls(
            python_version=runtime_platform.python_version(),
            python_implementation=runtime_platform.python_implementation(),
            platform=runtime_platform.platform(),
            machine=runtime_platform.machine() or "unknown",
            processor=runtime_platform.processor() or "unknown",
            cpu_count=os.cpu_count() or 1,
            timer="time.perf_counter_ns",
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "python_version": self.python_version,
            "python_implementation": self.python_implementation,
            "platform": self.platform,
            "machine": self.machine,
            "processor": self.processor,
            "cpu_count": self.cpu_count,
            "timer": self.timer,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LatencyBenchmarkEnvironment":
        expected = {
            "python_version",
            "python_implementation",
            "platform",
            "machine",
            "processor",
            "cpu_count",
            "timer",
        }
        if not isinstance(data, Mapping) or set(data) != expected:
            raise ModelValidationError("latency benchmark environment contains missing or unknown fields")
        return cls(**{field_name: data[field_name] for field_name in expected})


@dataclass(frozen=True, slots=True)
class LatencyScenarioResult:
    """Aggregated nearest-rank latency percentiles for one workload."""

    scenario: str
    sample_count: int
    p50_ms: float
    p95_ms: float
    p99_ms: float

    def __post_init__(self) -> None:
        scenario = _non_empty(self.scenario, "scenario")
        if scenario not in LATENCY_SCENARIOS:
            raise ModelValidationError("scenario must be a supported latency benchmark scenario")
        object.__setattr__(self, "scenario", scenario)
        object.__setattr__(self, "sample_count", _positive_integer(self.sample_count, "sample_count"))
        for field_name in _PERCENTILES:
            object.__setattr__(self, field_name, _finite_non_negative(getattr(self, field_name), field_name))
        if not self.p50_ms <= self.p95_ms <= self.p99_ms:
            raise ModelValidationError("latency percentiles must be ordered p50 <= p95 <= p99")

    def to_dict(self) -> dict[str, object]:
        return {
            "scenario": self.scenario,
            "sample_count": self.sample_count,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LatencyScenarioResult":
        expected = {"scenario", "sample_count", *_PERCENTILES}
        if not isinstance(data, Mapping) or set(data) != expected:
            raise ModelValidationError("latency scenario result contains missing or unknown fields")
        return cls(**{field_name: data[field_name] for field_name in expected})


@dataclass(frozen=True, slots=True)
class LatencyBenchmarkReport:
    """Versioned release evidence for all control-plane latency workloads."""

    report_schema_version: int
    benchmark_version: str
    configuration_version: str
    scenario_configuration_version: str
    environment: LatencyBenchmarkEnvironment
    created_at: datetime
    scenarios: tuple[LatencyScenarioResult, ...]

    def __post_init__(self) -> None:
        if self.report_schema_version != LATENCY_REPORT_SCHEMA_VERSION:
            raise ModelValidationError("unsupported latency benchmark report schema version")
        for field_name in (
            "benchmark_version",
            "configuration_version",
            "scenario_configuration_version",
        ):
            object.__setattr__(self, field_name, _non_empty(getattr(self, field_name), field_name))
        if not isinstance(self.environment, LatencyBenchmarkEnvironment):
            raise ModelValidationError("environment must be LatencyBenchmarkEnvironment")
        if not isinstance(self.created_at, datetime) or self.created_at.tzinfo is None:
            raise ModelValidationError("created_at must be a timezone-aware datetime")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))
        scenarios = tuple(self.scenarios)
        if len(scenarios) != len(LATENCY_SCENARIOS) or any(
            not isinstance(item, LatencyScenarioResult) for item in scenarios
        ):
            raise ModelValidationError("report must contain every latency scenario exactly once")
        if {item.scenario for item in scenarios} != set(LATENCY_SCENARIOS):
            raise ModelValidationError("report must contain every latency scenario exactly once")
        object.__setattr__(self, "scenarios", tuple(sorted(scenarios, key=lambda item: item.scenario)))

    def to_dict(self) -> dict[str, object]:
        return {
            "report_schema_version": self.report_schema_version,
            "benchmark_version": self.benchmark_version,
            "configuration_version": self.configuration_version,
            "scenario_configuration_version": self.scenario_configuration_version,
            "environment": self.environment.to_dict(),
            "created_at": self.created_at.isoformat().replace("+00:00", "Z"),
            "scenarios": [item.to_dict() for item in self.scenarios],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LatencyBenchmarkReport":
        expected = {
            "report_schema_version",
            "benchmark_version",
            "configuration_version",
            "scenario_configuration_version",
            "environment",
            "created_at",
            "scenarios",
        }
        if not isinstance(data, Mapping) or set(data) != expected:
            raise ModelValidationError("latency benchmark report contains missing or unknown fields")
        created_at = data["created_at"]
        if isinstance(created_at, str):
            try:
                created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ModelValidationError("created_at must be an ISO-8601 timestamp") from exc
        scenarios = data["scenarios"]
        if isinstance(scenarios, (str, bytes)) or not isinstance(scenarios, Sequence):
            raise ModelValidationError("scenarios must be a sequence")
        return cls(
            report_schema_version=data["report_schema_version"],
            benchmark_version=data["benchmark_version"],
            configuration_version=data["configuration_version"],
            scenario_configuration_version=data["scenario_configuration_version"],
            environment=LatencyBenchmarkEnvironment.from_dict(data["environment"]),
            created_at=created_at,
            scenarios=tuple(LatencyScenarioResult.from_dict(item) for item in scenarios),
        )

    @classmethod
    def from_json(cls, serialized: str) -> "LatencyBenchmarkReport":
        if not isinstance(serialized, str):
            raise ModelValidationError("serialized latency benchmark report must be a string")
        try:
            data = json.loads(serialized)
        except json.JSONDecodeError as exc:
            raise ModelValidationError("serialized latency benchmark report must be JSON") from exc
        return cls.from_dict(data)

    def scenario(self, name: str) -> LatencyScenarioResult:
        """Return metrics for one known scenario."""

        name = _non_empty(name, "scenario")
        for result in self.scenarios:
            if result.scenario == name:
                return result
        raise ModelValidationError("scenario must be a supported latency benchmark scenario")


@dataclass(frozen=True, slots=True)
class LatencyGatePolicy:
    """Versioned percentile limits and allowed baseline deltas."""

    policy_version: str
    expected_benchmark_version: str
    expected_configuration_version: str
    expected_scenario_configuration_version: str
    absolute_threshold_ms: Mapping[str, Mapping[str, float]]
    allowed_baseline_regression_ms: Mapping[str, Mapping[str, float]]

    def __post_init__(self) -> None:
        for field_name in (
            "policy_version",
            "expected_benchmark_version",
            "expected_configuration_version",
            "expected_scenario_configuration_version",
        ):
            object.__setattr__(self, field_name, _non_empty(getattr(self, field_name), field_name))
        object.__setattr__(self, "absolute_threshold_ms", _validate_limits(self.absolute_threshold_ms, "absolute_threshold_ms"))
        object.__setattr__(
            self,
            "allowed_baseline_regression_ms",
            _validate_limits(self.allowed_baseline_regression_ms, "allowed_baseline_regression_ms"),
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LatencyGatePolicy":
        expected = {
            "policy_version",
            "expected_benchmark_version",
            "expected_configuration_version",
            "expected_scenario_configuration_version",
            "absolute_threshold_ms",
            "allowed_baseline_regression_ms",
        }
        if not isinstance(data, Mapping) or set(data) != expected:
            raise ModelValidationError("latency gate policy contains missing or unknown fields")
        return cls(**{field_name: data[field_name] for field_name in expected})


@dataclass(frozen=True, slots=True)
class LatencyGateResult:
    """Accepted report identities after threshold and baseline checks."""

    policy_version: str
    benchmark_version: str
    configuration_version: str
    baseline_configuration_version: str


class LatencyReleaseGateError(RuntimeError):
    """Raised when latency evidence cannot authorize a release."""


def load_latency_gate_policy(path: str | Path) -> LatencyGatePolicy:
    """Load a strict, versioned latency gate policy."""

    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise LatencyReleaseGateError("latency gate policy is missing") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise LatencyReleaseGateError("latency gate policy is malformed") from exc
    try:
        return LatencyGatePolicy.from_dict(data)
    except (ModelValidationError, TypeError) as exc:
        raise LatencyReleaseGateError("latency gate policy is invalid") from exc


def validate_latency_release_gate(
    *,
    report_path: str | Path,
    baseline_path: str | Path,
    policy_path: str | Path,
) -> LatencyGateResult:
    """Block release on absent, stale, over-threshold, or regressed evidence."""

    policy = load_latency_gate_policy(policy_path)
    report = _load_latency_report(report_path, "latency benchmark report")
    baseline = _load_latency_report(baseline_path, "latency benchmark baseline")
    _validate_current_report(report, policy)
    _validate_baseline(report, baseline, policy)

    failures: list[str] = []
    for scenario in LATENCY_SCENARIOS:
        current = report.scenario(scenario)
        prior = baseline.scenario(scenario)
        for percentile in _PERCENTILES:
            current_value = getattr(current, percentile)
            threshold = policy.absolute_threshold_ms[scenario][percentile]
            if current_value > threshold:
                failures.append(
                    f"absolute latency threshold exceeded for {scenario}.{percentile}"
                )
            regression = current_value - getattr(prior, percentile)
            allowed = policy.allowed_baseline_regression_ms[scenario][percentile]
            if regression > allowed:
                failures.append(
                    f"latency baseline regression exceeded for {scenario}.{percentile}"
                )
    if failures:
        raise LatencyReleaseGateError("; ".join(failures))

    return LatencyGateResult(
        policy_version=policy.policy_version,
        benchmark_version=report.benchmark_version,
        configuration_version=report.configuration_version,
        baseline_configuration_version=baseline.configuration_version,
    )


async def run_latency_benchmarks(
    *,
    sample_count: int = 25,
    benchmark_version: str = DEFAULT_BENCHMARK_VERSION,
    configuration_version: str = DEFAULT_CONFIGURATION_VERSION,
    scenario_configuration_version: str = DEFAULT_SCENARIO_CONFIGURATION_VERSION,
    environment: LatencyBenchmarkEnvironment | None = None,
    scenario_runners: Mapping[str, Callable[[], Awaitable[None]]] | None = None,
) -> LatencyBenchmarkReport:
    """Measure the six bounded control-plane workloads using a monotonic timer."""

    _positive_integer(sample_count, "sample_count")
    benchmark_version = _non_empty(benchmark_version, "benchmark_version")
    configuration_version = _non_empty(configuration_version, "configuration_version")
    scenario_configuration_version = _non_empty(
        scenario_configuration_version, "scenario_configuration_version"
    )
    runners: Mapping[str, Callable[[], Awaitable[None]]]
    if scenario_runners is None:
        runners = await _default_scenario_runners()
    else:
        runners = dict(scenario_runners)
    if set(runners) != set(LATENCY_SCENARIOS) or any(
        not callable(runner) for runner in runners.values()
    ):
        raise ModelValidationError("scenario_runners must provide every latency scenario")

    results = []
    try:
        for scenario in LATENCY_SCENARIOS:
            durations = []
            for _ in range(sample_count):
                started = time.perf_counter_ns()
                await runners[scenario]()
                durations.append((time.perf_counter_ns() - started) / 1_000_000)
            results.append(_scenario_result(scenario, durations))
    finally:
        close = getattr(runners, "close", None)
        if callable(close):
            await close()
    return LatencyBenchmarkReport(
        report_schema_version=LATENCY_REPORT_SCHEMA_VERSION,
        benchmark_version=benchmark_version,
        configuration_version=configuration_version,
        scenario_configuration_version=scenario_configuration_version,
        environment=environment or LatencyBenchmarkEnvironment.capture(),
        created_at=datetime.now(timezone.utc),
        scenarios=tuple(results),
    )


def _validate_limits(value: object, field_name: str) -> dict[str, dict[str, float]]:
    if not isinstance(value, Mapping) or set(value) != set(LATENCY_SCENARIOS):
        raise ModelValidationError(f"{field_name} must define every latency scenario")
    result: dict[str, dict[str, float]] = {}
    for scenario in LATENCY_SCENARIOS:
        limits = value[scenario]
        if not isinstance(limits, Mapping) or set(limits) != set(_PERCENTILES):
            raise ModelValidationError(f"{field_name}.{scenario} must define p50_ms, p95_ms, and p99_ms")
        parsed = {
            percentile: _finite_non_negative(limits[percentile], f"{field_name}.{scenario}.{percentile}")
            for percentile in _PERCENTILES
        }
        if not parsed["p50_ms"] <= parsed["p95_ms"] <= parsed["p99_ms"]:
            raise ModelValidationError(f"{field_name}.{scenario} percentiles must be ordered")
        result[scenario] = parsed
    return result


def _load_latency_report(path: str | Path, label: str) -> LatencyBenchmarkReport:
    try:
        serialized = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise LatencyReleaseGateError(f"{label} is missing") from exc
    except (OSError, UnicodeError) as exc:
        raise LatencyReleaseGateError(f"{label} could not be read") from exc
    try:
        return LatencyBenchmarkReport.from_json(serialized)
    except (ModelValidationError, TypeError, ValueError) as exc:
        raise LatencyReleaseGateError(f"{label} is invalid or malformed") from exc


def _validate_current_report(report: LatencyBenchmarkReport, policy: LatencyGatePolicy) -> None:
    expected = {
        "benchmark_version": policy.expected_benchmark_version,
        "configuration_version": policy.expected_configuration_version,
        "scenario_configuration_version": policy.expected_scenario_configuration_version,
    }
    actual = {
        "benchmark_version": report.benchmark_version,
        "configuration_version": report.configuration_version,
        "scenario_configuration_version": report.scenario_configuration_version,
    }
    mismatches = [name for name, value in actual.items() if value != expected[name]]
    if mismatches:
        raise LatencyReleaseGateError("latency benchmark report is stale: " + ", ".join(mismatches))


def _validate_baseline(
    report: LatencyBenchmarkReport,
    baseline: LatencyBenchmarkReport,
    policy: LatencyGatePolicy,
) -> None:
    expected = {
        "benchmark_version": policy.expected_benchmark_version,
        "configuration_version": policy.expected_configuration_version,
        "scenario_configuration_version": policy.expected_scenario_configuration_version,
    }
    actual = {
        "benchmark_version": baseline.benchmark_version,
        "configuration_version": baseline.configuration_version,
        "scenario_configuration_version": baseline.scenario_configuration_version,
    }
    mismatches = [name for name, value in actual.items() if value != expected[name]]
    if {item.scenario: item.sample_count for item in report.scenarios} != {
        item.scenario: item.sample_count for item in baseline.scenarios
    }:
        mismatches.append("scenario_sample_counts")
    if mismatches:
        raise LatencyReleaseGateError("latency benchmark baseline is incompatible: " + ", ".join(mismatches))


def _scenario_result(scenario: str, durations: Sequence[float]) -> LatencyScenarioResult:
    if not durations:
        raise ModelValidationError("latency benchmark scenario requires samples")
    ordered = sorted(durations)
    return LatencyScenarioResult(
        scenario=scenario,
        sample_count=len(ordered),
        p50_ms=_nearest_rank(ordered, 0.50),
        p95_ms=_nearest_rank(ordered, 0.95),
        p99_ms=_nearest_rank(ordered, 0.99),
    )


def _nearest_rank(values: Sequence[float], percentile: float) -> float:
    return values[max(0, math.ceil(len(values) * percentile) - 1)]


class _BenchmarkKeyProvider:
    async def get_key(self, purpose: KeyPurpose) -> bytes:
        del purpose
        return b"b" * 32


class _ScenarioRunners(dict[str, Callable[[], Awaitable[None]]]):
    def __init__(self, values: Mapping[str, Callable[[], Awaitable[None]]], journal: TransactionJournal, directory: tempfile.TemporaryDirectory[str]) -> None:
        super().__init__(values)
        self._journal = journal
        self._directory = directory

    async def close(self) -> None:
        await self._journal.close()
        self._directory.cleanup()


async def _default_scenario_runners() -> _ScenarioRunners:
    request = OperationRequest(
        operation_id="benchmark-policy",
        session_id="benchmark-session",
        server_id="benchmark-server",
        kind=OperationKind.CALL_TOOL,
        name="read_status",
        arguments={"scope": "local"},
    )
    policy = PolicyEngine(
        {
            "version": "benchmark-policy-1",
            "rules": [{"rule_id": "allow-read", "decision": "allow", "operations": ["call_tool"], "names": ["read_status"]}],
        }
    )
    detector = HeuristicInjectionDetector()
    pipeline = InspectionPipeline(
        [
            DetectorBinding(
                detector=detector,
                detector_id=detector.detector_id,
                version=detector.version,
                required=True,
                timeout_seconds=1.0,
            )
        ],
        detector_concurrency_limit=1,
        detector_queue_limit=1,
    )
    bounds = PayloadBounds(max_bytes=4096, max_depth=8, max_items=32)
    cache = BoundedSessionCache[str](max_entries=4)
    cache_key = SessionCacheKey(
        server_identity="benchmark-server",
        content_digest="a" * 64,
        detector_version=detector.version,
        policy_version=policy.policy_version,
        configuration_snapshot_version=DEFAULT_CONFIGURATION_VERSION,
    )
    cache.put(cache_key, "cached")

    directory = tempfile.TemporaryDirectory(
        prefix="secureprotocol-latency-", dir=Path.cwd()
    )
    journal = await TransactionJournal.open(
        Path(directory.name) / "benchmark.sqlite",
        providers=SecurityProviderAccess(key_provider=_BenchmarkKeyProvider()),
    )
    approval_machine = ApprovalStateMachine()
    approval_counter = 0
    saturation_counter = 0
    quotas = QuotaLimits(
        max_concurrent_sessions=1,
        max_concurrent_operations=1,
        max_payload_bytes=4096,
        max_findings_per_operation=4,
        max_audit_events_per_operation=4,
        max_queue_size=1,
        max_journal_bytes=1_000_000,
    )
    budget = DeadlineBudget(
        total_seconds=1.0,
        stage_seconds={stage: 0.1 for stage in DeadlineStage},
    )

    async def policy_only() -> None:
        policy.evaluate(request)

    async def inspected_read() -> None:
        await pipeline.inspect(
            {"resource": "ordinary status content"},
            operation_id="benchmark-inspection",
            bounds=bounds,
            oversized_policy=OversizedPayloadPolicy.DENY,
        )

    async def journaled_write() -> None:
        await journal.allocate_sequence(name="latency_benchmark")

    async def approval_resume() -> None:
        nonlocal approval_counter
        approval_counter += 1
        binding = ApprovalBinding(
            approval_id=f"benchmark-approval-{approval_counter}",
            transaction_id="benchmark-transaction",
            server_id="benchmark-server",
            operation="write_status",
            canonical_argument_digest="a" * 64,
            operation_class=OperationClass.AGENT_STATE,
            grant_id="benchmark-grant",
            policy_version="benchmark-policy-1",
            effect_contract_version="benchmark-effects-1",
            configuration_version=DEFAULT_CONFIGURATION_VERSION,
            session_risk_digest="b" * 64,
            expires_at=datetime.now(timezone.utc).replace(year=datetime.now(timezone.utc).year + 1),
        )
        await approval_machine.create(binding)
        await approval_machine.approve(binding.approval_id, reviewer_id="benchmark-reviewer")
        await approval_machine.consume(binding.approval_id, current=binding)

    async def cache_hit() -> None:
        if cache.get(cache_key) is None:
            raise RuntimeError("benchmark cache was not warmed")

    async def saturation() -> None:
        nonlocal saturation_counter
        saturation_counter += 1
        manager = DeadlineAndQuotaManager(quotas=quotas, deadline_budget=budget)
        held = f"held-{saturation_counter}"
        queued = f"queued-{saturation_counter}"
        await manager.acquire_operation(held)
        waiter = asyncio.create_task(manager.acquire_operation(queued))
        await asyncio.sleep(0)
        await manager.release_operation(held)
        await waiter
        await manager.release_operation(queued)

    return _ScenarioRunners(
        {
            "policy_only": policy_only,
            "inspected_read": inspected_read,
            "journaled_write": journaled_write,
            "approval_resume": approval_resume,
            "cache": cache_hit,
            "saturation": saturation,
        },
        journal,
        directory,
    )


__all__ = [
    "DEFAULT_BENCHMARK_VERSION",
    "DEFAULT_CONFIGURATION_VERSION",
    "DEFAULT_SCENARIO_CONFIGURATION_VERSION",
    "LATENCY_REPORT_SCHEMA_VERSION",
    "LATENCY_SCENARIOS",
    "LatencyBenchmarkEnvironment",
    "LatencyBenchmarkReport",
    "LatencyGatePolicy",
    "LatencyGateResult",
    "LatencyReleaseGateError",
    "LatencyScenarioResult",
    "load_latency_gate_policy",
    "run_latency_benchmarks",
    "validate_latency_release_gate",
]
