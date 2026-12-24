"""Executable, fail-closed release pipeline for SecureProtocol."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
from typing import Sequence

from .detector import HeuristicInjectionDetector
from .evaluation import evaluate_detector, load_detector_evaluation_corpus
from .latency import run_latency_benchmarks, validate_latency_release_gate
from .release_gate import validate_detector_release_gate


@dataclass(frozen=True, slots=True)
class ReleaseGate:
    """One independently reported command required before release."""

    name: str
    command: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("release gate name must not be empty")
        if not self.command:
            raise ValueError("release gate command must not be empty")


@dataclass(frozen=True, slots=True)
class ReleaseGateResult:
    """Successful execution metadata for a release gate."""

    name: str
    command: tuple[str, ...]


class ReleasePipelineError(RuntimeError):
    """Raised when an independently required release gate fails."""

    def __init__(self, gate_name: str, returncode: int, output: str) -> None:
        message = f"release gate {gate_name!r} failed with exit code {returncode}"
        if output:
            message = f"{message}: {output.strip()}"
        super().__init__(message)
        self.gate_name = gate_name
        self.returncode = returncode
        self.output = output


def build_release_gates(
    project_root: str | Path,
    *,
    python_executable: str | None = None,
) -> tuple[ReleaseGate, ...]:
    """Return all test, evidence, documentation, and packaging release gates."""

    root = Path(project_root).resolve()
    python = python_executable or sys.executable
    tests = str(root / "tests")
    pipeline = (python, "-m", "secureprotocol.release_pipeline")

    return (
        ReleaseGate(
            "unit",
            (
                python,
                "-m",
                "pytest",
                "-q",
                tests,
                "-k",
                "not property and not integration and not stdio and not audit_integrity and not documentation and not wheel",
            ),
        ),
        ReleaseGate("property", (python, "-m", "pytest", "-q", tests, "-k", "property")),
        ReleaseGate(
            "integration",
            (python, "-m", "pytest", "-q", tests, "-k", "integration or stdio"),
        ),
        ReleaseGate(
            "tamper",
            (python, "-m", "pytest", "-q", str(root / "tests" / "test_audit_integrity.py")),
        ),
        ReleaseGate("evaluation", (*pipeline, "--evaluate-detector", str(root))),
        ReleaseGate("latency", (*pipeline, "--benchmark-latency", str(root))),
        ReleaseGate(
            "documentation",
            (python, "-m", "pytest", "-q", str(root / "tests" / "test_documentation.py")),
        ),
        ReleaseGate(
            "packaging",
            (
                python,
                "-m",
                "pytest",
                "-q",
                str(root / "tests" / "test_wheel.py"),
                str(root / "tests" / "test_public_wheel_runtime.py"),
            ),
        ),
        ReleaseGate(
            "artifact",
            (python, "-m", "build", "--wheel", "--outdir", str(root / "dist")),
        ),
    )


def run_release_gates(
    gates: Sequence[ReleaseGate],
    *,
    cwd: str | Path,
) -> tuple[ReleaseGateResult, ...]:
    """Run gates in order, stopping at the first failed required gate."""

    results: list[ReleaseGateResult] = []
    for gate in gates:
        completed = subprocess.run(
            gate.command,
            cwd=Path(cwd),
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode:
            output = "\n".join(
                part for part in (completed.stdout, completed.stderr) if part
            )
            raise ReleasePipelineError(gate.name, completed.returncode, output)
        results.append(ReleaseGateResult(name=gate.name, command=gate.command))
    return tuple(results)


def run_complete_release_pipeline(project_root: str | Path) -> tuple[ReleaseGateResult, ...]:
    """Run every release gate and return only after all gates have passed."""

    root = Path(project_root).resolve()
    return run_release_gates(build_release_gates(root), cwd=root)


def evaluate_detector_evidence(project_root: str | Path) -> None:
    """Regenerate and validate the current versioned detector evaluation report."""

    root = Path(project_root).resolve()
    corpus = load_detector_evaluation_corpus()
    report = asyncio.run(evaluate_detector(HeuristicInjectionDetector(), corpus))
    report_path = root / "release" / "detector-evaluation-report.json"
    report_path.write_text(report.to_json(), encoding="utf-8")
    validate_detector_release_gate(
        report_path=report_path,
        baseline_path=root / "release" / "detector-evaluation-baseline.json",
        policy_path=root / "release" / "detector-quality-gate.json",
    )


def benchmark_latency_evidence(project_root: str | Path) -> None:
    """Regenerate and validate the current versioned latency benchmark report."""

    root = Path(project_root).resolve()
    report = asyncio.run(run_latency_benchmarks(sample_count=10))
    report_path = root / "release" / "latency-benchmark-report.json"
    report_path.write_text(report.to_json(), encoding="utf-8")
    validate_latency_release_gate(
        report_path=report_path,
        baseline_path=root / "release" / "latency-benchmark-baseline.json",
        policy_path=root / "release" / "latency-gate.json",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the complete pipeline or one evidence-producing release gate."""

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--evaluate-detector", metavar="PROJECT_ROOT")
    group.add_argument("--benchmark-latency", metavar="PROJECT_ROOT")
    parser.add_argument("project_root", nargs="?", default=".")
    arguments = parser.parse_args(argv)

    if arguments.evaluate_detector:
        evaluate_detector_evidence(arguments.evaluate_detector)
    elif arguments.benchmark_latency:
        benchmark_latency_evidence(arguments.benchmark_latency)
    else:
        run_complete_release_pipeline(arguments.project_root)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through subprocess gates.
    raise SystemExit(main())


__all__ = [
    "ReleaseGate",
    "ReleaseGateResult",
    "ReleasePipelineError",
    "benchmark_latency_evidence",
    "build_release_gates",
    "evaluate_detector_evidence",
    "main",
    "run_complete_release_pipeline",
    "run_release_gates",
]
