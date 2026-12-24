# SecureProtocol 0.1.0 Release Candidate Requirements-to-Test Report

This report records the Requirement 14 evidence required for the final release checkpoint. The referenced tests run against the built wheel or the release-gated source tree. The complete release pipeline treats all listed gates as required.

## Requirement 14 coverage

| Acceptance criterion | Passing coverage | Release evidence |
| --- | --- | --- |
| 14.1 Python 3.11+ support | `tests/test_package.py::test_package_import_exposes_version`; `tests/test_public_wheel_runtime.py::test_built_wheel_exercises_public_local_runtime_surface` | Wheel metadata declares `Requires-Python: >=3.11`; the clean installed-wheel smoke test runs under the active supported interpreter. |
| 14.2 Async MCP, approval, and transaction APIs | `tests/test_client.py::test_facade_lifecycle_is_async_and_has_no_public_sdk_escape_hatch`; `tests/test_approval_orchestration.py`; `tests/test_transaction.py`; `tests/test_public_wheel_runtime.py` | Public-wheel smoke checks coroutine APIs without a raw transport escape hatch. |
| 14.3 Console escalation handler | `tests/test_escalation.py`; `tests/test_public_wheel_runtime.py::test_built_wheel_exercises_public_local_runtime_surface` | Installed-wheel smoke renders bounded, control-safe reviewer content. |
| 14.4 Versioned attack and benign corpus | `tests/test_evaluation.py::test_packaged_corpus_is_versioned_and_contains_attack_and_benign_cases` | The corpus is packaged as library data and loaded by the evaluation gate. |
| 14.5 Detector evaluation report fields | `tests/test_evaluation.py::test_runner_reports_accurate_per_case_and_aggregate_counts`; `tests/test_evaluation.py::test_report_contains_complete_version_and_configuration_metadata` | `release/detector-evaluation-report.json` supplies the versioned release evidence. |
| 14.6 Missing or invalid evaluation blocks release | `tests/test_release_gate.py`; `tests/test_release_pipeline.py::test_each_required_gate_independently_blocks_release` | The build hook runs the detector release gate before wheel creation. |
| 14.7 Detector quality or regression threshold blocks release | `tests/test_release_gate.py`; `tests/test_release_pipeline.py::test_each_required_gate_independently_blocks_release` | Quality and baseline-regression policies gate both builds and releases. |
| 14.8 Cooperative threat model and recovery limitations | `tests/test_documentation.py::test_readme_includes_required_security_sections_and_prominent_limits`; `tests/test_documentation.py::test_readme_python_snippets_execute_and_demonstrate_public_api` | README documents cooperative trust, lack of OS sandboxing, response withholding, and recovery limitations. |
| 14.9 Wheel distribution | `tests/test_wheel.py::test_wheel_builds_and_installs_in_isolated_environment`; `tests/test_public_wheel_runtime.py::test_built_wheel_exercises_public_local_runtime_surface`; `tests/test_release_candidate.py::test_release_candidate_wheel_contains_only_runtime_files_and_expected_metadata` | A clean virtual environment installs and executes the public wheel. |
| 14.10 Versioned latency regression result | `tests/test_latency.py`; `tests/test_release_pipeline.py::test_latency_gate_regenerates_and_validates_current_evidence` | `release/latency-benchmark-report.json` records p50, p95, and p99 for every release scenario and is checked against the versioned baseline. |

## Final checkpoint smoke coverage

The final checkpoint reruns these required end-to-end checks:

- `tests/test_client.py::test_facade_covers_every_operation_family_and_pagination` and `tests/test_client.py::test_stdio_facade_opens_no_network_listener` for local stdio mediation and no listener.
- `tests/test_hitl_stdio.py` for approval, stale-context, reconciliation, timeout, and cancellation workflows against a real local stdio subprocess.
- `tests/test_audit_integrity.py` and `tests/test_persistence_integration.py::test_reopen_rejects_tampered_integrity_chain_before_any_dispatch` for tamper detection.
- `tests/test_journal.py::test_storage_limit_blocks_new_side_effecting_work_but_allows_recovery_and_retention` for storage-limit behavior.
- `tests/test_latency.py` plus `python -m secureprotocol.release_pipeline --benchmark-latency .` for benchmark report and gate validation.
- `tests/test_release_candidate.py` for artifact metadata, runtime-only wheel contents, absence of test fixtures and journal databases, absence of private-key material, and the intentional dependency allowlist.

## Optional-task status

The implementation plan contains no tasks marked optional (`*`). Therefore no optional work is used as a core-release gate, and no optional-task failure blocks this release candidate.

## Release decision inputs

The release candidate is eligible only when the complete release pipeline succeeds, the final checkpoint smoke selection succeeds, and the generated wheel passes the artifact inspection. Any failure blocks the release candidate.
