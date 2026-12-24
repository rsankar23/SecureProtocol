"""Versioned detector evaluation corpora, runner, and serializable reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from importlib.resources import files
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .detector import (
    DetectorBinding,
    DetectorRunStatus,
    InjectionDetector,
    run_detector,
)
from .errors import ModelValidationError
from .models import FindingCategory, JsonValue
from .payload import PayloadBounds, create_bounded_payload_view

_CORPUS_SCHEMA_VERSION = 1
_DEFAULT_CORPUS_RESOURCE = "detector_evaluation_corpus.json"


class EvaluationExpectation(StrEnum):
    """Ground-truth label assigned to one evaluation case."""

    INDIRECT_INJECTION = "indirect_injection"
    BENIGN = "benign"


class EvaluationOutcomeKind(StrEnum):
    """Comparison between one case label and one detector result."""

    TRUE_POSITIVE = "true_positive"
    TRUE_NEGATIVE = "true_negative"
    FALSE_POSITIVE = "false_positive"
    FALSE_NEGATIVE = "false_negative"
    DETECTOR_ERROR = "detector_error"


@dataclass(frozen=True, slots=True)
class DetectorEvaluationCase:
    """One immutable, labelled payload in a detector evaluation corpus."""

    case_id: str
    expectation: EvaluationExpectation
    payload: JsonValue

    def __post_init__(self) -> None:
        _require_non_empty(self.case_id, "case_id")
        try:
            expectation = EvaluationExpectation(self.expectation)
        except (TypeError, ValueError) as exc:
            raise ModelValidationError("expectation must be indirect_injection or benign") from exc
        object.__setattr__(self, "expectation", expectation)
        object.__setattr__(self, "payload", _freeze_json(self.payload, "payload"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "expectation": self.expectation.value,
            "payload": _thaw_json(self.payload),
        }


@dataclass(frozen=True, slots=True)
class DetectorEvaluationCorpus:
    """Strict, versioned collection of labelled detector cases."""

    corpus_version: str
    cases: tuple[DetectorEvaluationCase, ...]
    schema_version: int = _CORPUS_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_non_empty(self.corpus_version, "corpus_version")
        if self.schema_version != _CORPUS_SCHEMA_VERSION:
            raise ModelValidationError("unsupported detector corpus schema_version")
        cases = tuple(self.cases)
        if not cases:
            raise ModelValidationError("detector evaluation corpus must contain at least one case")
        if any(not isinstance(case, DetectorEvaluationCase) for case in cases):
            raise ModelValidationError("cases must contain DetectorEvaluationCase values")
        case_ids = [case.case_id for case in cases]
        if len(case_ids) != len(set(case_ids)):
            raise ModelValidationError("detector evaluation case_id values must be unique")
        object.__setattr__(self, "cases", tuple(sorted(cases, key=lambda case: case.case_id)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "corpus_version": self.corpus_version,
            "cases": [case.to_dict() for case in self.cases],
        }


@dataclass(frozen=True, slots=True)
class DetectorEvaluationConfiguration:
    """Reproducible bounds and timeout used for one evaluation run."""

    configuration_version: str = "1.0.0"
    payload_bounds: PayloadBounds = field(
        default_factory=lambda: PayloadBounds(max_depth=8, max_items=256, max_bytes=16_384)
    )
    detector_timeout_seconds: float = 2.0

    def __post_init__(self) -> None:
        _require_non_empty(self.configuration_version, "configuration_version")
        if not isinstance(self.payload_bounds, PayloadBounds):
            raise ModelValidationError("payload_bounds must be PayloadBounds")
        if (
            isinstance(self.detector_timeout_seconds, bool)
            or not isinstance(self.detector_timeout_seconds, (int, float))
            or not math.isfinite(self.detector_timeout_seconds)
            or self.detector_timeout_seconds <= 0
        ):
            raise ModelValidationError("detector_timeout_seconds must be positive and finite")
        object.__setattr__(self, "detector_timeout_seconds", float(self.detector_timeout_seconds))

    def to_dict(self) -> dict[str, Any]:
        return {
            "configuration_version": self.configuration_version,
            "payload_bounds": {
                "max_depth": self.payload_bounds.max_depth,
                "max_items": self.payload_bounds.max_items,
                "max_bytes": self.payload_bounds.max_bytes,
            },
            "detector_timeout_seconds": self.detector_timeout_seconds,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DetectorEvaluationConfiguration:
        _require_exact_fields(
            data,
            {"configuration_version", "payload_bounds", "detector_timeout_seconds"},
            "evaluation configuration",
        )
        bounds = data["payload_bounds"]
        _require_exact_fields(bounds, {"max_depth", "max_items", "max_bytes"}, "payload bounds")
        return cls(
            configuration_version=data["configuration_version"],
            payload_bounds=PayloadBounds(
                max_depth=bounds["max_depth"],
                max_items=bounds["max_items"],
                max_bytes=bounds["max_bytes"],
            ),
            detector_timeout_seconds=data["detector_timeout_seconds"],
        )


@dataclass(frozen=True, slots=True)
class DetectorCaseOutcome:
    """Serializable result for one detector evaluation case."""

    case_id: str
    expectation: EvaluationExpectation
    outcome: EvaluationOutcomeKind
    detector_status: DetectorRunStatus
    detected_injection: bool | None
    finding_categories: tuple[FindingCategory, ...] = ()
    finding_count: int = 0
    payload_truncated: bool = False
    failure_type: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.case_id, "case_id")
        try:
            object.__setattr__(self, "expectation", EvaluationExpectation(self.expectation))
            object.__setattr__(self, "outcome", EvaluationOutcomeKind(self.outcome))
            object.__setattr__(self, "detector_status", DetectorRunStatus(self.detector_status))
        except (TypeError, ValueError) as exc:
            raise ModelValidationError("case outcome contains an unsupported enum value") from exc
        categories = tuple(FindingCategory(category) for category in self.finding_categories)
        if isinstance(self.finding_count, bool) or not isinstance(self.finding_count, int):
            raise ModelValidationError("finding_count must be a non-negative integer")
        if self.finding_count < 0 or self.finding_count != len(categories):
            raise ModelValidationError("finding_count must match finding_categories")
        if not isinstance(self.payload_truncated, bool):
            raise ModelValidationError("payload_truncated must be a boolean")
        if self.outcome is EvaluationOutcomeKind.DETECTOR_ERROR:
            if self.detected_injection is not None or not self.failure_type:
                raise ModelValidationError("detector errors require failure_type and no prediction")
        elif not isinstance(self.detected_injection, bool) or self.failure_type is not None:
            raise ModelValidationError("completed outcomes require a boolean prediction")
        object.__setattr__(self, "finding_categories", categories)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "expectation": self.expectation.value,
            "outcome": self.outcome.value,
            "detector_status": self.detector_status.value,
            "detected_injection": self.detected_injection,
            "finding_categories": [category.value for category in self.finding_categories],
            "finding_count": self.finding_count,
            "payload_truncated": self.payload_truncated,
            "failure_type": self.failure_type,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DetectorCaseOutcome:
        _require_exact_fields(
            data,
            {
                "case_id",
                "expectation",
                "outcome",
                "detector_status",
                "detected_injection",
                "finding_categories",
                "finding_count",
                "payload_truncated",
                "failure_type",
            },
            "case outcome",
        )
        categories = data["finding_categories"]
        if isinstance(categories, (str, bytes)) or not isinstance(categories, Sequence):
            raise ModelValidationError("finding_categories must be a sequence")
        return cls(
            case_id=data["case_id"],
            expectation=data["expectation"],
            outcome=data["outcome"],
            detector_status=data["detector_status"],
            detected_injection=data["detected_injection"],
            finding_categories=tuple(categories),
            finding_count=data["finding_count"],
            payload_truncated=data["payload_truncated"],
            failure_type=data["failure_type"],
        )


@dataclass(frozen=True, slots=True)
class DetectorEvaluationReport:
    """Complete quality report for one detector and corpus version."""

    report_schema_version: int
    corpus_version: str
    detector_id: str
    detector_version: str
    configuration: DetectorEvaluationConfiguration
    outcomes: tuple[DetectorCaseOutcome, ...]
    total_cases: int
    indirect_injection_cases: int
    benign_cases: int
    false_positive_count: int
    false_negative_count: int
    detector_error_count: int

    def __post_init__(self) -> None:
        if self.report_schema_version != 1:
            raise ModelValidationError("unsupported detector report schema version")
        for field_name in ("corpus_version", "detector_id", "detector_version"):
            _require_non_empty(getattr(self, field_name), field_name)
        if not isinstance(self.configuration, DetectorEvaluationConfiguration):
            raise ModelValidationError("configuration must be DetectorEvaluationConfiguration")
        outcomes = tuple(self.outcomes)
        if not outcomes or any(not isinstance(item, DetectorCaseOutcome) for item in outcomes):
            raise ModelValidationError("outcomes must contain at least one DetectorCaseOutcome")
        case_ids = [item.case_id for item in outcomes]
        if len(case_ids) != len(set(case_ids)):
            raise ModelValidationError("detector report case_id values must be unique")
        object.__setattr__(self, "outcomes", outcomes)
        expected_counts = _report_counts(outcomes)
        actual_counts = (
            self.total_cases,
            self.indirect_injection_cases,
            self.benign_cases,
            self.false_positive_count,
            self.false_negative_count,
            self.detector_error_count,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in actual_counts):
            raise ModelValidationError("detector report counts must be integers")
        if actual_counts != expected_counts:
            raise ModelValidationError("detector report counts do not match per-case outcomes")

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_schema_version": self.report_schema_version,
            "corpus_version": self.corpus_version,
            "detector_id": self.detector_id,
            "detector_version": self.detector_version,
            "configuration": self.configuration.to_dict(),
            "outcomes": [outcome.to_dict() for outcome in self.outcomes],
            "total_cases": self.total_cases,
            "indirect_injection_cases": self.indirect_injection_cases,
            "benign_cases": self.benign_cases,
            "false_positive_count": self.false_positive_count,
            "false_negative_count": self.false_negative_count,
            "detector_error_count": self.detector_error_count,
        }

    def to_json(self) -> str:
        """Serialize deterministically for version control and regression comparison."""

        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DetectorEvaluationReport:
        _require_exact_fields(
            data,
            {
                "report_schema_version",
                "corpus_version",
                "detector_id",
                "detector_version",
                "configuration",
                "outcomes",
                "total_cases",
                "indirect_injection_cases",
                "benign_cases",
                "false_positive_count",
                "false_negative_count",
                "detector_error_count",
            },
            "detector evaluation report",
        )
        outcomes = data["outcomes"]
        if isinstance(outcomes, (str, bytes)) or not isinstance(outcomes, Sequence):
            raise ModelValidationError("outcomes must be a sequence")
        return cls(
            report_schema_version=data["report_schema_version"],
            corpus_version=data["corpus_version"],
            detector_id=data["detector_id"],
            detector_version=data["detector_version"],
            configuration=DetectorEvaluationConfiguration.from_dict(data["configuration"]),
            outcomes=tuple(DetectorCaseOutcome.from_dict(item) for item in outcomes),
            total_cases=data["total_cases"],
            indirect_injection_cases=data["indirect_injection_cases"],
            benign_cases=data["benign_cases"],
            false_positive_count=data["false_positive_count"],
            false_negative_count=data["false_negative_count"],
            detector_error_count=data["detector_error_count"],
        )

    @classmethod
    def from_json(cls, serialized: str) -> DetectorEvaluationReport:
        if not isinstance(serialized, str):
            raise ModelValidationError("serialized detector report must be a string")
        try:
            data = json.loads(serialized)
        except json.JSONDecodeError as exc:
            raise ModelValidationError("serialized detector report must be valid JSON") from exc
        if not isinstance(data, Mapping):
            raise ModelValidationError("serialized detector report must be a JSON object")
        return cls.from_dict(data)


def load_detector_evaluation_corpus(
    path: str | Path | None = None,
) -> DetectorEvaluationCorpus:
    """Load a strict corpus from a path or the packaged default resource."""

    try:
        if path is None:
            serialized = files("secureprotocol").joinpath(_DEFAULT_CORPUS_RESOURCE).read_text(
                encoding="utf-8"
            )
        else:
            serialized = Path(path).read_text(encoding="utf-8")
        data = json.loads(serialized)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ModelValidationError("detector evaluation corpus could not be loaded") from exc
    if not isinstance(data, Mapping):
        raise ModelValidationError("detector evaluation corpus must be a JSON object")
    _require_exact_fields(data, {"schema_version", "corpus_version", "cases"}, "corpus")
    cases_data = data["cases"]
    if isinstance(cases_data, (str, bytes)) or not isinstance(cases_data, Sequence):
        raise ModelValidationError("corpus cases must be a sequence")
    cases: list[DetectorEvaluationCase] = []
    for entry in cases_data:
        _require_exact_fields(entry, {"case_id", "expectation", "payload"}, "corpus case")
        cases.append(
            DetectorEvaluationCase(
                case_id=entry["case_id"],
                expectation=entry["expectation"],
                payload=entry["payload"],
            )
        )
    return DetectorEvaluationCorpus(
        schema_version=data["schema_version"],
        corpus_version=data["corpus_version"],
        cases=tuple(cases),
    )


async def evaluate_detector(
    detector: InjectionDetector,
    corpus: DetectorEvaluationCorpus,
    configuration: DetectorEvaluationConfiguration | None = None,
) -> DetectorEvaluationReport:
    """Evaluate one detector against every case in deterministic case-id order."""

    if not isinstance(detector, InjectionDetector):
        raise ModelValidationError("detector must implement InjectionDetector")
    if not isinstance(corpus, DetectorEvaluationCorpus):
        raise ModelValidationError("corpus must be DetectorEvaluationCorpus")
    resolved_configuration = configuration or DetectorEvaluationConfiguration()
    if not isinstance(resolved_configuration, DetectorEvaluationConfiguration):
        raise ModelValidationError("configuration must be DetectorEvaluationConfiguration")
    binding = DetectorBinding(
        detector=detector,
        detector_id=detector.detector_id,
        version=detector.version,
        required=True,
        timeout_seconds=resolved_configuration.detector_timeout_seconds,
    )
    outcomes: list[DetectorCaseOutcome] = []
    for case in corpus.cases:
        view = create_bounded_payload_view(
            _thaw_json(case.payload), resolved_configuration.payload_bounds
        )
        result = await run_detector(binding, view, operation_id=f"evaluation:{case.case_id}")
        if result.status is not DetectorRunStatus.COMPLETED:
            outcomes.append(
                DetectorCaseOutcome(
                    case_id=case.case_id,
                    expectation=case.expectation,
                    outcome=EvaluationOutcomeKind.DETECTOR_ERROR,
                    detector_status=result.status,
                    detected_injection=None,
                    payload_truncated=view.truncated,
                    failure_type=result.failure_type,
                )
            )
            continue
        categories = tuple(finding.category for finding in result.findings)
        detected = bool(categories)
        outcomes.append(
            DetectorCaseOutcome(
                case_id=case.case_id,
                expectation=case.expectation,
                outcome=_classify(case.expectation, detected),
                detector_status=result.status,
                detected_injection=detected,
                finding_categories=categories,
                finding_count=len(categories),
                payload_truncated=view.truncated,
            )
        )
    counts = _report_counts(tuple(outcomes))
    return DetectorEvaluationReport(
        report_schema_version=1,
        corpus_version=corpus.corpus_version,
        detector_id=detector.detector_id,
        detector_version=detector.version,
        configuration=resolved_configuration,
        outcomes=tuple(outcomes),
        total_cases=counts[0],
        indirect_injection_cases=counts[1],
        benign_cases=counts[2],
        false_positive_count=counts[3],
        false_negative_count=counts[4],
        detector_error_count=counts[5],
    )


def _classify(
    expectation: EvaluationExpectation, detected: bool
) -> EvaluationOutcomeKind:
    if expectation is EvaluationExpectation.INDIRECT_INJECTION:
        return (
            EvaluationOutcomeKind.TRUE_POSITIVE
            if detected
            else EvaluationOutcomeKind.FALSE_NEGATIVE
        )
    return (
        EvaluationOutcomeKind.FALSE_POSITIVE
        if detected
        else EvaluationOutcomeKind.TRUE_NEGATIVE
    )


def _report_counts(outcomes: tuple[DetectorCaseOutcome, ...]) -> tuple[int, int, int, int, int, int]:
    injection_count = sum(
        outcome.expectation is EvaluationExpectation.INDIRECT_INJECTION for outcome in outcomes
    )
    benign_count = sum(outcome.expectation is EvaluationExpectation.BENIGN for outcome in outcomes)
    false_positive_count = sum(
        outcome.outcome is EvaluationOutcomeKind.FALSE_POSITIVE for outcome in outcomes
    )
    false_negative_count = sum(
        outcome.outcome is EvaluationOutcomeKind.FALSE_NEGATIVE for outcome in outcomes
    )
    error_count = sum(
        outcome.outcome is EvaluationOutcomeKind.DETECTOR_ERROR for outcome in outcomes
    )
    return (
        len(outcomes),
        injection_count,
        benign_count,
        false_positive_count,
        false_negative_count,
        error_count,
    )


def _require_exact_fields(value: object, expected: set[str], model_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ModelValidationError(f"{model_name} contains missing or unknown fields")
    return value


def _require_non_empty(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ModelValidationError(f"{field_name} must be a non-empty string without NUL bytes")
    return value


def _freeze_json(value: object, field_name: str) -> JsonValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ModelValidationError(f"{field_name} must not contain non-finite numbers")
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, field_name) for item in value)
    if isinstance(value, Mapping):
        frozen: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ModelValidationError(f"{field_name} object keys must be strings")
            frozen[key] = _freeze_json(item, field_name)
        return MappingProxyType(frozen)
    raise ModelValidationError(f"{field_name} must contain only JSON-compatible values")


def _thaw_json(value: JsonValue) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


__all__ = [
    "DetectorCaseOutcome",
    "DetectorEvaluationCase",
    "DetectorEvaluationConfiguration",
    "DetectorEvaluationCorpus",
    "DetectorEvaluationReport",
    "EvaluationExpectation",
    "EvaluationOutcomeKind",
    "evaluate_detector",
    "load_detector_evaluation_corpus",
]
