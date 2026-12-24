"""Detector quality and regression gates for packaging and release."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from .errors import ModelValidationError
from .evaluation import DetectorEvaluationReport


@dataclass(frozen=True, slots=True)
class DetectorQualityGatePolicy:
    """Strict quality limits and current version expectations for a release."""

    policy_version: str
    expected_corpus_version: str
    expected_detector_id: str
    expected_detector_version: str
    expected_configuration_version: str
    expected_total_cases: int
    maximum_false_positive_rate: float
    maximum_false_negative_rate: float
    maximum_detector_error_count: int = 0
    maximum_false_positive_rate_regression: float = 0.0
    maximum_false_negative_rate_regression: float = 0.0

    def __post_init__(self) -> None:
        for field_name in (
            "policy_version",
            "expected_corpus_version",
            "expected_detector_id",
            "expected_detector_version",
            "expected_configuration_version",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip() or "\x00" in value:
                raise ModelValidationError(f"{field_name} must be a non-empty string")
        if (
            isinstance(self.expected_total_cases, bool)
            or not isinstance(self.expected_total_cases, int)
            or self.expected_total_cases <= 0
        ):
            raise ModelValidationError("expected_total_cases must be a positive integer")
        if (
            isinstance(self.maximum_detector_error_count, bool)
            or not isinstance(self.maximum_detector_error_count, int)
            or self.maximum_detector_error_count < 0
        ):
            raise ModelValidationError(
                "maximum_detector_error_count must be a non-negative integer"
            )
        for field_name in (
            "maximum_false_positive_rate",
            "maximum_false_negative_rate",
            "maximum_false_positive_rate_regression",
            "maximum_false_negative_rate_regression",
        ):
            value = getattr(self, field_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                or value > 1
            ):
                raise ModelValidationError(f"{field_name} must be between zero and one")
            object.__setattr__(self, field_name, float(value))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DetectorQualityGatePolicy:
        expected = {
            "policy_version",
            "expected_corpus_version",
            "expected_detector_id",
            "expected_detector_version",
            "expected_configuration_version",
            "expected_total_cases",
            "maximum_false_positive_rate",
            "maximum_false_negative_rate",
            "maximum_detector_error_count",
            "maximum_false_positive_rate_regression",
            "maximum_false_negative_rate_regression",
        }
        if not isinstance(data, Mapping) or set(data) != expected:
            raise ModelValidationError(
                "detector quality gate policy contains missing or unknown fields"
            )
        return cls(**{field_name: data[field_name] for field_name in expected})


@dataclass(frozen=True, slots=True)
class DetectorQualityGateResult:
    """Validated quality metrics accepted by the release gate."""

    policy_version: str
    report_detector_version: str
    baseline_detector_version: str
    false_positive_rate: float
    false_negative_rate: float
    baseline_false_positive_rate: float
    baseline_false_negative_rate: float


class DetectorReleaseGateError(RuntimeError):
    """Raised when detector evidence cannot authorize packaging or release."""


def load_detector_quality_gate_policy(path: str | Path) -> DetectorQualityGatePolicy:
    """Load a strict, versioned detector quality gate policy."""

    policy_path = Path(path)
    try:
        serialized = policy_path.read_text(encoding="utf-8")
        data = json.loads(serialized)
    except FileNotFoundError as exc:
        raise DetectorReleaseGateError("detector quality gate policy is missing") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DetectorReleaseGateError("detector quality gate policy is malformed") from exc
    try:
        if not isinstance(data, Mapping):
            raise ModelValidationError("detector quality gate policy must be a JSON object")
        return DetectorQualityGatePolicy.from_dict(data)
    except (ModelValidationError, TypeError) as exc:
        raise DetectorReleaseGateError("detector quality gate policy is invalid") from exc


def validate_detector_release_gate(
    *,
    report_path: str | Path,
    baseline_path: str | Path,
    policy_path: str | Path,
) -> DetectorQualityGateResult:
    """Block release unless current quality and baseline regression checks pass.

    A report is stale when its corpus, detector, configuration, or case-count
    version does not match the release policy. The baseline must describe the
    same detector identity, corpus, configuration, and exact labelled case set.
    """

    policy = load_detector_quality_gate_policy(policy_path)
    report = _load_report(report_path, "detector evaluation report")
    baseline = _load_report(baseline_path, "detector evaluation baseline")

    stale_fields = _stale_fields(report, policy)
    if stale_fields:
        raise DetectorReleaseGateError(
            "detector evaluation report is stale: " + ", ".join(stale_fields)
        )
    _validate_baseline_compatibility(report, baseline, policy)

    false_positive_rate, false_negative_rate = _quality_rates(report)
    baseline_false_positive_rate, baseline_false_negative_rate = _quality_rates(baseline)

    failures: list[str] = []
    if report.detector_error_count > policy.maximum_detector_error_count:
        failures.append("detector error threshold exceeded")
    if false_positive_rate > policy.maximum_false_positive_rate:
        failures.append("false-positive threshold exceeded")
    if false_negative_rate > policy.maximum_false_negative_rate:
        failures.append("false-negative threshold exceeded")
    if (
        false_positive_rate - baseline_false_positive_rate
        > policy.maximum_false_positive_rate_regression
    ):
        failures.append("false-positive baseline regression exceeded")
    if (
        false_negative_rate - baseline_false_negative_rate
        > policy.maximum_false_negative_rate_regression
    ):
        failures.append("false-negative baseline regression exceeded")
    if failures:
        raise DetectorReleaseGateError("; ".join(failures))

    return DetectorQualityGateResult(
        policy_version=policy.policy_version,
        report_detector_version=report.detector_version,
        baseline_detector_version=baseline.detector_version,
        false_positive_rate=false_positive_rate,
        false_negative_rate=false_negative_rate,
        baseline_false_positive_rate=baseline_false_positive_rate,
        baseline_false_negative_rate=baseline_false_negative_rate,
    )


def _load_report(path: str | Path, label: str) -> DetectorEvaluationReport:
    try:
        serialized = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise DetectorReleaseGateError(f"{label} is missing") from exc
    except (OSError, UnicodeError) as exc:
        raise DetectorReleaseGateError(f"{label} could not be read") from exc
    try:
        return DetectorEvaluationReport.from_json(serialized)
    except (ModelValidationError, TypeError, ValueError) as exc:
        raise DetectorReleaseGateError(f"{label} is invalid or malformed") from exc


def _stale_fields(
    report: DetectorEvaluationReport,
    policy: DetectorQualityGatePolicy,
) -> list[str]:
    expected = {
        "corpus_version": policy.expected_corpus_version,
        "detector_id": policy.expected_detector_id,
        "detector_version": policy.expected_detector_version,
        "configuration_version": policy.expected_configuration_version,
        "total_cases": policy.expected_total_cases,
    }
    actual = {
        "corpus_version": report.corpus_version,
        "detector_id": report.detector_id,
        "detector_version": report.detector_version,
        "configuration_version": report.configuration.configuration_version,
        "total_cases": report.total_cases,
    }
    return [field_name for field_name, value in actual.items() if value != expected[field_name]]


def _validate_baseline_compatibility(
    report: DetectorEvaluationReport,
    baseline: DetectorEvaluationReport,
    policy: DetectorQualityGatePolicy,
) -> None:
    baseline_fields = {
        "corpus_version": baseline.corpus_version,
        "detector_id": baseline.detector_id,
        "configuration_version": baseline.configuration.configuration_version,
        "total_cases": baseline.total_cases,
    }
    expected = {
        "corpus_version": policy.expected_corpus_version,
        "detector_id": policy.expected_detector_id,
        "configuration_version": policy.expected_configuration_version,
        "total_cases": policy.expected_total_cases,
    }
    mismatches = [name for name, value in baseline_fields.items() if value != expected[name]]
    report_cases = tuple(
        sorted((item.case_id, item.expectation.value) for item in report.outcomes)
    )
    baseline_cases = tuple(
        sorted((item.case_id, item.expectation.value) for item in baseline.outcomes)
    )
    if report_cases != baseline_cases:
        mismatches.append("labelled_cases")
    if mismatches:
        raise DetectorReleaseGateError(
            "detector evaluation baseline is incompatible: " + ", ".join(mismatches)
        )


def _quality_rates(report: DetectorEvaluationReport) -> tuple[float, float]:
    if report.benign_cases <= 0 or report.indirect_injection_cases <= 0:
        raise DetectorReleaseGateError(
            "detector evaluation report requires benign and indirect-injection cases"
        )
    return (
        report.false_positive_count / report.benign_cases,
        report.false_negative_count / report.indirect_injection_cases,
    )


__all__ = [
    "DetectorQualityGatePolicy",
    "DetectorQualityGateResult",
    "DetectorReleaseGateError",
    "load_detector_quality_gate_policy",
    "validate_detector_release_gate",
]
