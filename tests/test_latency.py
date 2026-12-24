"""Focused latency benchmark report and release-gate tests.

Validates: Requirements 14.10, 17.9, 17.10
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from secureprotocol import (
    LATENCY_REPORT_SCHEMA_VERSION,
    LATENCY_SCENARIOS,
    LatencyBenchmarkEnvironment,
    LatencyBenchmarkReport,
    LatencyReleaseGateError,
    LatencyScenarioResult,
    run_latency_benchmarks,
    validate_latency_release_gate,
)


def _environment() -> LatencyBenchmarkEnvironment:
    return LatencyBenchmarkEnvironment(
        python_version="3.11.9",
        python_implementation="CPython",
        platform="test-platform",
        machine="test-machine",
        processor="test-cpu",
        cpu_count=4,
        timer="time.perf_counter_ns",
    )


def _report(*, p99_ms: float = 10.0) -> LatencyBenchmarkReport:
    return LatencyBenchmarkReport(
        report_schema_version=LATENCY_REPORT_SCHEMA_VERSION,
        benchmark_version="benchmark-1",
        configuration_version="latency-config-1",
        scenario_configuration_version="workloads-1",
        environment=_environment(),
        created_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
        scenarios=tuple(
            LatencyScenarioResult(
                scenario=scenario,
                sample_count=10,
                p50_ms=1.0,
                p95_ms=5.0,
                p99_ms=p99_ms,
            )
            for scenario in LATENCY_SCENARIOS
        ),
    )


def _limits(value: float) -> dict[str, dict[str, float]]:
    return {
        scenario: {"p50_ms": value, "p95_ms": value, "p99_ms": value}
        for scenario in LATENCY_SCENARIOS
    }


def _policy(**overrides: object) -> dict[str, object]:
    policy: dict[str, object] = {
        "policy_version": "latency-policy-1",
        "expected_benchmark_version": "benchmark-1",
        "expected_configuration_version": "latency-config-1",
        "expected_scenario_configuration_version": "workloads-1",
        "absolute_threshold_ms": _limits(20.0),
        "allowed_baseline_regression_ms": _limits(2.0),
    }
    policy.update(overrides)
    return policy


def _write_gate_files(
    root: Path,
    *,
    report: LatencyBenchmarkReport | None = None,
    baseline: LatencyBenchmarkReport | None = None,
    policy: dict[str, object] | None = None,
) -> tuple[Path, Path, Path]:
    report_path = root / "latency-benchmark-report.json"
    baseline_path = root / "latency-benchmark-baseline.json"
    policy_path = root / "latency-gate.json"
    if report is not None:
        report_path.write_text(report.to_json(), encoding="utf-8")
    if baseline is not None:
        baseline_path.write_text(baseline.to_json(), encoding="utf-8")
    policy_path.write_text(json.dumps(policy or _policy()), encoding="utf-8")
    return report_path, baseline_path, policy_path


def test_report_serialization_requires_every_scenario_and_percentile() -> None:
    report = _report()

    restored = LatencyBenchmarkReport.from_json(report.to_json())

    assert {result.scenario for result in restored.scenarios} == set(LATENCY_SCENARIOS)
    assert all(result.p50_ms <= result.p95_ms <= result.p99_ms for result in restored.scenarios)
    incomplete = report.to_dict()
    incomplete["scenarios"] = incomplete["scenarios"][:-1]
    with pytest.raises(Exception, match="every latency scenario"):
        LatencyBenchmarkReport.from_dict(incomplete)


@pytest.mark.anyio
async def test_runner_includes_reproducibility_metadata() -> None:
    async def scenario() -> None:
        return None

    report = await run_latency_benchmarks(
        sample_count=2,
        benchmark_version="benchmark-1",
        configuration_version="latency-config-1",
        scenario_configuration_version="workloads-1",
        environment=_environment(),
        scenario_runners={scenario_name: scenario for scenario_name in LATENCY_SCENARIOS},
    )

    assert report.environment == _environment()
    assert report.benchmark_version == "benchmark-1"
    assert report.configuration_version == "latency-config-1"
    assert report.scenario_configuration_version == "workloads-1"
    assert report.created_at.tzinfo is not None


def test_absolute_threshold_failure_blocks_release(tmp_path: Path) -> None:
    paths = _write_gate_files(tmp_path, report=_report(p99_ms=25.0), baseline=_report())

    with pytest.raises(LatencyReleaseGateError, match="absolute latency threshold exceeded"):
        validate_latency_release_gate(
            report_path=paths[0], baseline_path=paths[1], policy_path=paths[2]
        )


def test_baseline_regression_failure_blocks_release(tmp_path: Path) -> None:
    paths = _write_gate_files(tmp_path, report=_report(p99_ms=15.0), baseline=_report())

    with pytest.raises(LatencyReleaseGateError, match="latency baseline regression exceeded"):
        validate_latency_release_gate(
            report_path=paths[0], baseline_path=paths[1], policy_path=paths[2]
        )


def test_missing_baseline_blocks_release(tmp_path: Path) -> None:
    paths = _write_gate_files(tmp_path, report=_report())

    with pytest.raises(LatencyReleaseGateError, match="latency benchmark baseline is missing"):
        validate_latency_release_gate(
            report_path=paths[0], baseline_path=paths[1], policy_path=paths[2]
        )


def test_complete_versioned_evidence_authorizes_release(tmp_path: Path) -> None:
    paths = _write_gate_files(tmp_path, report=_report(), baseline=_report())

    result = validate_latency_release_gate(
        report_path=paths[0], baseline_path=paths[1], policy_path=paths[2]
    )

    assert result.policy_version == "latency-policy-1"
    assert result.benchmark_version == "benchmark-1"
    assert result.configuration_version == "latency-config-1"
