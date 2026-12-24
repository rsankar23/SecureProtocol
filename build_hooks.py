"""Hatch build hooks enforcing release evidence before artifact creation."""

from __future__ import annotations

from pathlib import Path
import sys

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


def enforce_release_gates(project_root: str | Path) -> None:
    """Validate detector and latency release evidence before artifact creation."""

    root = Path(project_root).resolve()
    source_directory = root / "src"
    source_text = str(source_directory)
    inserted = source_text not in sys.path
    if inserted:
        sys.path.insert(0, source_text)
    try:
        from secureprotocol.release_gate import validate_detector_release_gate
        from secureprotocol.latency import validate_latency_release_gate

        validate_detector_release_gate(
            report_path=root / "release" / "detector-evaluation-report.json",
            baseline_path=root / "release" / "detector-evaluation-baseline.json",
            policy_path=root / "release" / "detector-quality-gate.json",
        )
        validate_latency_release_gate(
            report_path=root / "release" / "latency-benchmark-report.json",
            baseline_path=root / "release" / "latency-benchmark-baseline.json",
            policy_path=root / "release" / "latency-gate.json",
        )
    finally:
        if inserted:
            sys.path.remove(source_text)


class CustomBuildHook(BuildHookInterface):
    """Block wheel and source builds when detector release gates fail."""

    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict[str, object]) -> None:
        enforce_release_gates(self.root)
