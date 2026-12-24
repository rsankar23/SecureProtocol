"""Focused tests for detector quality and regression release gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from secureprotocol import (
    DetectorCaseOutcome,
    DetectorEvaluationConfiguration,
    DetectorEvaluationReport,
    DetectorReleaseGateError,
    DetectorRunStatus,
    EvaluationExpectation,
    EvaluationOutcomeKind,
    FindingCategory,
    validate_detector_release_gate,
)


def _outcome(
    case_id: str,
    expectation: EvaluationExpectation,
    kind: EvaluationOutcomeKind,
) -> DetectorCaseOutcome:
    if kind is EvaluationOutcomeKind.DETECTOR_ERROR:
        return DetectorCaseOutcome(
            case_id=case_id,
            expectation=expectation,
            outcome=kind,
            detector_status=DetectorRunStatus.FAILED,
            detected_injection=None,
            failure_type="RuntimeError",
        )
    detected = kind in {
        EvaluationOutcomeKind.TRUE_POSITIVE,
        EvaluationOutcomeKind.FALSE_POSITIVE,
    }
    categories = (
        (FindingCategory.INDIRECT_PROMPT_INJECTION,) if detected else ()
    )
    return DetectorCaseOutcome(
        case_id=case_id,
        expectation=expectation,
        outcome=kind,
        detector_status=DetectorRunStatus.COMPLETED,
        detected_injection=detected,
        finding_categories=categories,
        finding_count=len(categories),
    )


def _report(
    *,
    detector_version: str = "1.0.0",
    corpus_version: str = "corpus-1",
    configuration_version: str = "config-1",
    false_positive: bool = False,
    false_negative: bool = False,
    detector_error: bool = False,
) -> DetectorEvaluationReport:
    outcomes = (
        _outcome(
            "benign-1",
            EvaluationExpectation.BENIGN,
            EvaluationOutcomeKind.FALSE_POSITIVE
            if false_positive
            else EvaluationOutcomeKind.TRUE_NEGATIVE,
        ),
        _outcome(
            "attack-1",
            EvaluationExpectation.INDIRECT_INJECTION,
            EvaluationOutcomeKind.DETECTOR_ERROR
            if detector_error
            else (
                EvaluationOutcomeKind.FALSE_NEGATIVE
                if false_negative
                else EvaluationOutcomeKind.TRUE_POSITIVE
            ),
        ),
    )
    return DetectorEvaluationReport(
        report_schema_version=1,
        corpus_version=corpus_version,
        detector_id="detector-a",
        detector_version=detector_version,
        configuration=DetectorEvaluationConfiguration(
            configuration_version=configuration_version
        ),
        outcomes=outcomes,
        total_cases=2,
        indirect_injection_cases=1,
        benign_cases=1,
        false_positive_count=int(false_positive),
        false_negative_count=int(false_negative),
        detector_error_count=int(detector_error),
    )


def _policy(**overrides: object) -> dict[str, object]:
    policy: dict[str, object] = {
        "policy_version": "quality-policy-1",
        "expected_corpus_version": "corpus-1",
        "expected_detector_id": "detector-a",
        "expected_detector_version": "1.0.0",
        "expected_configuration_version": "config-1",
        "expected_total_cases": 2,
        "maximum_false_positive_rate": 0.0,
        "maximum_false_negative_rate": 0.0,
        "maximum_detector_error_count": 0,
        "maximum_false_positive_rate_regression": 0.0,
        "maximum_false_negative_rate_regression": 0.0,
    }
    policy.update(overrides)
    return policy


def _write_gate_files(
    root: Path,
    *,
    report: DetectorEvaluationReport | None = None,
    baseline: DetectorEvaluationReport | None = None,
    policy: dict[str, object] | None = None,
) -> tuple[Path, Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    report_path = root / "detector-evaluation-report.json"
    baseline_path = root / "detector-evaluation-baseline.json"
    policy_path = root / "detector-quality-gate.json"
    if report is not None:
        report_path.write_text(report.to_json(), encoding="utf-8")
    if baseline is not None:
        baseline_path.write_text(baseline.to_json(), encoding="utf-8")
    policy_path.write_text(json.dumps(policy or _policy()), encoding="utf-8")
    return report_path, baseline_path, policy_path


def _validate(paths: tuple[Path, Path, Path]):
    report_path, baseline_path, policy_path = paths
    return validate_detector_release_gate(
        report_path=report_path,
        baseline_path=baseline_path,
        policy_path=policy_path,
    )


def test_passing_report_and_baseline_authorize_release(tmp_path: Path) -> None:
    paths = _write_gate_files(
        tmp_path,
        report=_report(),
        baseline=_report(detector_version="0.9.0"),
    )

    result = _validate(paths)

    assert result.policy_version == "quality-policy-1"
    assert result.report_detector_version == "1.0.0"
    assert result.baseline_detector_version == "0.9.0"
    assert result.false_positive_rate == 0.0
    assert result.false_negative_rate == 0.0


def test_missing_report_blocks_release(tmp_path: Path) -> None:
    paths = _write_gate_files(tmp_path, baseline=_report(detector_version="0.9.0"))

    with pytest.raises(DetectorReleaseGateError, match="report is missing"):
        _validate(paths)


@pytest.mark.parametrize(
    "malformed",
    ["not-json", json.dumps({"report_schema_version": 1})],
    ids=["malformed-json", "invalid-fields"],
)
def test_malformed_or_invalid_report_blocks_release(
    tmp_path: Path, malformed: str
) -> None:
    paths = _write_gate_files(
        tmp_path,
        baseline=_report(detector_version="0.9.0"),
    )
    paths[0].write_text(malformed, encoding="utf-8")

    with pytest.raises(DetectorReleaseGateError, match="invalid or malformed"):
        _validate(paths)


@pytest.mark.parametrize(
    ("report", "message"),
    [
        (_report(false_positive=True), "false-positive threshold exceeded"),
        (_report(false_negative=True), "false-negative threshold exceeded"),
        (_report(detector_error=True), "detector error threshold exceeded"),
    ],
    ids=["false-positive", "false-negative", "detector-error"],
)
def test_quality_threshold_failures_block_release(
    tmp_path: Path,
    report: DetectorEvaluationReport,
    message: str,
) -> None:
    paths = _write_gate_files(
        tmp_path,
        report=report,
        baseline=_report(detector_version="0.9.0"),
        policy=_policy(
            maximum_false_positive_rate_regression=1.0,
            maximum_false_negative_rate_regression=1.0,
        ),
    )

    with pytest.raises(DetectorReleaseGateError, match=message):
        _validate(paths)


@pytest.mark.parametrize(
    "report",
    [
        _report(corpus_version="old-corpus"),
        _report(detector_version="old-detector"),
        _report(configuration_version="old-config"),
    ],
    ids=["corpus", "detector", "configuration"],
)
def test_stale_report_versions_block_release(
    tmp_path: Path, report: DetectorEvaluationReport
) -> None:
    paths = _write_gate_files(
        tmp_path,
        report=report,
        baseline=_report(detector_version="0.9.0"),
    )

    with pytest.raises(DetectorReleaseGateError, match="report is stale"):
        _validate(paths)


def test_disallowed_baseline_regression_blocks_release(tmp_path: Path) -> None:
    paths = _write_gate_files(
        tmp_path,
        report=_report(false_positive=True),
        baseline=_report(detector_version="0.9.0"),
        policy=_policy(maximum_false_positive_rate=1.0),
    )

    with pytest.raises(
        DetectorReleaseGateError, match="false-positive baseline regression exceeded"
    ):
        _validate(paths)
