"""Focused tests for trusted local effect-contract registration."""

from __future__ import annotations

import pytest

from secureprotocol import (
    ConfigurationError,
    EffectContract,
    EffectContractRegistry,
    OperationClass,
)


def _contract(
    operation: str,
    operation_class: OperationClass,
    **overrides: object,
) -> EffectContract:
    values: dict[str, object] = {
        "operation": operation,
        "version": "effects-v1",
        "operation_class": operation_class,
    }
    values.update(overrides)
    return EffectContract(**values)  # type: ignore[arg-type]


def _valid_contracts() -> tuple[EffectContract, ...]:
    return (
        _contract("check_transfer", OperationClass.READ_ONLY, idempotent=True),
        _contract("persist_transfer", OperationClass.AGENT_STATE),
        _contract(
            "refund_transfer",
            OperationClass.COMPENSATABLE_EXTERNAL,
            idempotent=True,
        ),
        _contract(
            "transfer",
            OperationClass.COMPENSATABLE_EXTERNAL,
            idempotent=True,
            status_check_operation="check_transfer",
            compensation_operation="refund_transfer",
            protected_compensation_fields=("transfer_id", "authorization_token"),
            recovery_dependencies=("persist_transfer",),
        ),
    )


def test_exact_local_contract_takes_precedence_and_preserves_recovery_declarations() -> None:
    registry = EffectContractRegistry(_valid_contracts(), version="effects-v1")

    resolved = registry.resolve("transfer")

    assert resolved.operation_class is OperationClass.COMPENSATABLE_EXTERNAL
    assert resolved.idempotent is True
    assert resolved.status_check_operation == "check_transfer"
    assert resolved.compensation_operation == "refund_transfer"
    assert resolved.protected_compensation_fields == ("transfer_id", "authorization_token")
    assert resolved.recovery_dependencies == ("persist_transfer",)
    assert registry.contracts["transfer"] is resolved
    with pytest.raises(TypeError):
        registry.contracts["other"] = resolved  # type: ignore[index]


def test_unclassified_operation_uses_irreversible_external_safe_default() -> None:
    registry = EffectContractRegistry(_valid_contracts(), version="effects-v1")

    resolved = registry.resolve("unconfigured_export")

    assert resolved == EffectContract(
        operation="unconfigured_export",
        version="effects-v1",
        operation_class=OperationClass.IRREVERSIBLE_EXTERNAL,
        requires_approval=True,
    )


def test_resolution_uses_only_operation_name_and_never_accesses_mcp_annotations() -> None:
    class AnnotationTrap:
        annotation_reads = 0

        @property
        def annotations(self) -> object:
            self.annotation_reads += 1
            raise AssertionError("MCP annotations must not be accessed during classification")

    class UntrustedMCPTool:
        name = "transfer"

        def __init__(self) -> None:
            self.annotation_trap = AnnotationTrap()

        @property
        def annotations(self) -> object:
            return self.annotation_trap.annotations

    tool = UntrustedMCPTool()
    registry = EffectContractRegistry(_valid_contracts(), version="effects-v1")

    resolved = registry.resolve(tool.name)

    assert resolved.operation_class is OperationClass.COMPENSATABLE_EXTERNAL
    assert tool.annotation_trap.annotation_reads == 0


@pytest.mark.parametrize(
    ("contracts", "message"),
    [
        (
            lambda: (
                _contract("duplicate", OperationClass.READ_ONLY),
                _contract("duplicate", OperationClass.READ_ONLY),
            ),
            "duplicate operations",
        ),
        (
            lambda: (
                _contract(
                    "transfer",
                    OperationClass.COMPENSATABLE_EXTERNAL,
                    protected_compensation_fields=("transfer_id",),
                ),
            ),
            "protected compensation fields require a compensation operation",
        ),
        (
            lambda: (
                _contract(
                    "transfer",
                    OperationClass.COMPENSATABLE_EXTERNAL,
                    compensation_operation="missing_refund",
                ),
            ),
            "compensation_operation target 'missing_refund'",
        ),
        (
            lambda: (
                _contract(
                    "transfer",
                    OperationClass.COMPENSATABLE_EXTERNAL,
                    status_check_operation="stateful_check",
                ),
                _contract("stateful_check", OperationClass.COMPENSATABLE_EXTERNAL),
            ),
            "status_check_operation must reference a read-only contract",
        ),
        (
            lambda: (
                _contract("first", OperationClass.COMPENSATABLE_EXTERNAL, recovery_dependencies=("second",)),
                _contract("second", OperationClass.COMPENSATABLE_EXTERNAL, recovery_dependencies=("first",)),
            ),
            "contain a cycle",
        ),
        (
            lambda: (
                _contract("transfer", OperationClass.COMPENSATABLE_EXTERNAL, recovery_dependencies=("missing",)),
            ),
            "is not registered",
        ),
    ],
)
def test_invalid_contract_registrations_fail_closed(
    contracts: object, message: str
) -> None:
    with pytest.raises(ConfigurationError, match=message):
        EffectContractRegistry(contracts(), version="effects-v1")  # type: ignore[operator]


def test_resolution_is_deterministic_regardless_of_registration_order() -> None:
    contracts = _valid_contracts()
    first = EffectContractRegistry(contracts, version="effects-v1")
    second = EffectContractRegistry(tuple(reversed(contracts)), version="effects-v1")

    assert first.resolve("transfer").to_dict() == second.resolve("transfer").to_dict()
    assert first.resolve("unclassified").to_dict() == second.resolve("unclassified").to_dict()


@pytest.mark.parametrize("operation", ("", "  ", "invalid\x00name", 3))
def test_resolution_rejects_invalid_operation_names(operation: object) -> None:
    registry = EffectContractRegistry(_valid_contracts(), version="effects-v1")

    with pytest.raises(ConfigurationError, match="non-empty string"):
        registry.resolve(operation)  # type: ignore[arg-type]
