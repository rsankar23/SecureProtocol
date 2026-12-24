"""Trusted local registration and resolution for external-effect contracts.

Effect classifications are security decisions.  This registry accepts only
already-validated local configuration and resolves a tool operation from its
local operation name.  It deliberately has no MCP metadata or annotation input.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

from .errors import ConfigurationError
from .models import EffectContract, OperationClass

if TYPE_CHECKING:
    from .configuration import ConfigurationSnapshot


class EffectContractRegistry:
    """Immutable, validated registry of trusted local effect contracts.

    An exact local operation match takes precedence.  An unclassified operation
    receives a newly constructed irreversible-external contract that requires
    approval.  The default never derives behavior from MCP tool annotations.
    """

    def __init__(self, contracts: Iterable[EffectContract], *, version: str) -> None:
        if not isinstance(version, str) or not version.strip() or "\x00" in version:
            raise ConfigurationError("effect-contract version must be a non-empty string")
        if isinstance(contracts, (str, bytes)):
            raise ConfigurationError("effect contracts must be an iterable of EffectContract values")

        registered: dict[str, EffectContract] = {}
        try:
            for contract in contracts:
                if not isinstance(contract, EffectContract):
                    raise ConfigurationError("effect contracts must contain EffectContract values")
                if contract.operation in registered:
                    raise ConfigurationError("effect contracts contain duplicate operations")
                registered[contract.operation] = contract
        except TypeError as exc:
            raise ConfigurationError("effect contracts must be an iterable of EffectContract values") from exc

        self._validate_references(registered)
        self._version = version
        self._contracts = MappingProxyType(dict(registered))

    @classmethod
    def from_snapshot(cls, snapshot: ConfigurationSnapshot) -> EffectContractRegistry:
        """Build a registry from the snapshot's trusted local configuration only."""

        # Avoid importing configuration at module import time while retaining a
        # clear public boundary around trusted parsed snapshot data.
        from .configuration import ConfigurationSnapshot

        if not isinstance(snapshot, ConfigurationSnapshot):
            raise TypeError("snapshot must be a ConfigurationSnapshot")
        section = snapshot.effect_contracts
        try:
            version = section["version"]
            contract_data = section["contracts"]
            contracts = tuple(EffectContract.from_dict(item) for item in contract_data)
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError("effect-contract configuration is invalid") from exc
        return cls(contracts, version=version)

    @property
    def version(self) -> str:
        """Return the trusted effect-contract configuration version."""

        return self._version

    @property
    def contracts(self) -> Mapping[str, EffectContract]:
        """Return a read-only mapping of exact local operation contracts."""

        return self._contracts

    def resolve(self, operation: str, /) -> EffectContract:
        """Resolve an operation from local configuration or return the safe default.

        ``operation`` is the requested local operation name.  The method has no
        MCP metadata parameter and never reads annotation data.
        """

        if not isinstance(operation, str) or not operation.strip() or "\x00" in operation:
            raise ConfigurationError("effect-contract operation must be a non-empty string")
        contract = self._contracts.get(operation)
        if contract is not None:
            return contract
        return EffectContract(
            operation=operation,
            version=self._version,
            operation_class=OperationClass.IRREVERSIBLE_EXTERNAL,
            requires_approval=True,
        )

    @staticmethod
    def _validate_references(contracts: Mapping[str, EffectContract]) -> None:
        for contract in contracts.values():
            has_compensation_data = bool(contract.protected_compensation_fields)
            if has_compensation_data and contract.compensation_operation is None:
                raise ConfigurationError(
                    "protected compensation fields require a compensation operation"
                )
            if contract.compensation_operation is not None:
                EffectContractRegistry._require_target(
                    contracts,
                    source=contract.operation,
                    target=contract.compensation_operation,
                    field_name="compensation_operation",
                )
            if contract.status_check_operation is not None:
                target = EffectContractRegistry._require_target(
                    contracts,
                    source=contract.operation,
                    target=contract.status_check_operation,
                    field_name="status_check_operation",
                )
                if target.operation_class is not OperationClass.READ_ONLY:
                    raise ConfigurationError("status_check_operation must reference a read-only contract")

        dependency_graph = {
            name: contract.recovery_dependencies for name, contract in contracts.items()
        }
        for source, dependencies in dependency_graph.items():
            for dependency in dependencies:
                if dependency not in contracts:
                    raise ConfigurationError(
                        f"recovery dependency {dependency!r} for {source!r} is not registered"
                    )
        EffectContractRegistry._reject_cycles(dependency_graph)

    @staticmethod
    def _require_target(
        contracts: Mapping[str, EffectContract],
        *,
        source: str,
        target: str,
        field_name: str,
    ) -> EffectContract:
        if target == source:
            raise ConfigurationError(f"{field_name} cannot reference its own operation")
        try:
            return contracts[target]
        except KeyError as exc:
            raise ConfigurationError(
                f"{field_name} target {target!r} for {source!r} is not registered"
            ) from exc

    @staticmethod
    def _reject_cycles(dependency_graph: Mapping[str, tuple[str, ...]]) -> None:
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(operation: str) -> None:
            if operation in visiting:
                raise ConfigurationError("effect-contract recovery dependencies contain a cycle")
            if operation in visited:
                return
            visiting.add(operation)
            for dependency in dependency_graph[operation]:
                visit(dependency)
            visiting.remove(operation)
            visited.add(operation)

        for operation in sorted(dependency_graph):
            visit(operation)


__all__ = ["EffectContractRegistry"]
