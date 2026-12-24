"""Tests for the complete, fail-closed release pipeline.

Validates: Requirements 14.4, 14.5, 14.6, 14.7, 14.10, 17.9, 17.10
"""

from __future__ import annotations

from pathlib import Path
import shutil
import sys

import pytest

from secureprotocol.release_pipeline import (
    ReleaseGate,
    ReleasePipelineError,
    benchmark_latency_evidence,
    build_release_gates,
    evaluate_detector_evidence,
    run_release_gates,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_REQUIRED_GATES = (
    "unit",
    "property",
    "integration",
    "tamper",
    "evaluation",
    "latency",
    "documentation",
    "packaging",
    "artifact",
)


def _command(source: str) -> tuple[str, ...]:
    return (sys.executable, "-c", source)


def _gate_sequence(failing_gate: str | None, marker: Path) -> tuple[ReleaseGate, ...]:
    gates = []
    for name in _REQUIRED_GATES:
        if name == failing_gate:
            command = _command("import sys; sys.exit(23)")
        elif name == "artifact":
            command = _command(
                f"from pathlib import Path; Path({str(marker)!r}).write_text('ran', encoding='utf-8')"
            )
        else:
            command = _command("import sys; sys.exit(0)")
        gates.append(ReleaseGate(name, command))
    return tuple(gates)


def _release_directory(tmp_path: Path) -> Path:
    destination = tmp_path / "release"
    shutil.copytree(PROJECT_ROOT / "release", destination)
    return destination.parent


def test_complete_pipeline_defines_every_required_independent_gate() -> None:
    gates = build_release_gates(PROJECT_ROOT)

    assert tuple(gate.name for gate in gates) == _REQUIRED_GATES
    assert all(gate.command[0] == sys.executable for gate in gates)


@pytest.mark.parametrize("failing_gate", _REQUIRED_GATES)
def test_each_required_gate_independently_blocks_release(
    tmp_path: Path, failing_gate: str
) -> None:
    marker = tmp_path / "artifact-ran"

    with pytest.raises(ReleasePipelineError) as excinfo:
        run_release_gates(_gate_sequence(failing_gate, marker), cwd=tmp_path)

    assert excinfo.value.gate_name == failing_gate
    assert excinfo.value.returncode == 23
    assert not marker.exists()


def test_pipeline_succeeds_only_after_every_gate_passes(tmp_path: Path) -> None:
    marker = tmp_path / "artifact-ran"

    results = run_release_gates(_gate_sequence(None, marker), cwd=tmp_path)

    assert tuple(result.name for result in results) == _REQUIRED_GATES
    assert marker.read_text(encoding="utf-8") == "ran"


def test_detector_evaluation_gate_regenerates_and_validates_current_evidence(
    tmp_path: Path,
) -> None:
    root = _release_directory(tmp_path)

    evaluate_detector_evidence(root)

    report = (root / "release" / "detector-evaluation-report.json").read_text(
        encoding="utf-8"
    )
    assert '"detector_version":"1.0.0"' in report
    assert '"false_negative_count":0' in report


def test_latency_gate_regenerates_and_validates_current_evidence(tmp_path: Path) -> None:
    root = _release_directory(tmp_path)

    benchmark_latency_evidence(root)

    report = (root / "release" / "latency-benchmark-report.json").read_text(
        encoding="utf-8"
    )
    assert '"benchmark_version":"secureprotocol-control-plane-1.0.0"' in report
    assert '"p99_ms"' in report
