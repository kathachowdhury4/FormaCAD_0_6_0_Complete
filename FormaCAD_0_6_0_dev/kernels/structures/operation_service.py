"""Command registry/service boundary, with dependency inversion for execution."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from kernels.structures.schema import obj, require
from kernels.structures.observability import event, timed_operation


class AvailabilityPolicy(Protocol):
    def __call__(self, operation: str, payload: dict[str, Any]) -> dict[str, Any] | None: ...


@dataclass(frozen=True)
class Command:
    handler: Callable[..., Any]
    allowed: tuple[str, ...]
    required: tuple[str, ...]
    title: str
    example: dict[str, Any]

    def execute(self, payload: dict[str, Any]) -> Any:
        return self.handler(**payload)


class OperationService:
    """Validates one registered command; policy is injected rather than embedded."""

    def __init__(self, registry: Mapping[str, tuple], availability: AvailabilityPolicy) -> None:
        self._registry = {key: Command(*value) for key, value in registry.items()}
        self._availability = availability

    def execute(self, operation: str, payload: dict[str, Any]) -> Any:
        require(isinstance(operation, str) and operation in self._registry, "Unknown extended operation")
        command = self._registry[operation]
        with timed_operation(operation):
            obj(payload, command.allowed, command.required, operation)
            unavailable = self._availability(operation, payload)
            if unavailable is not None:
                event("operation_blocked", operation=operation, reason="dependency_unavailable")
                return unavailable
            result = command.execute(payload)
            if isinstance(result, dict) and str(result.get("status", "")).startswith("blocked"):
                event("operation_blocked", operation=operation, reason="solver_blocked")
            return result
