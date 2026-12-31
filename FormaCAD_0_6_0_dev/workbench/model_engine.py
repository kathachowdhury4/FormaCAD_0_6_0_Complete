"""Runs one stored model: core first, upgrade only on request, both against an independent reference.

The engine knows no discipline. Each discipline has one provider with the same small interface
(Strategy pattern). A new library is added with ``register``; the engine stays unchanged.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from kernels.fixed_models import fixed_reason
from kernels.repository import ModelNotFound, ModelRecord, repository

from .core import InputError, clean, number, require

FAMILY_INPUTS = Path(__file__).resolve().parents[1] / "kernels/data/engineering_family_inputs.json"


@dataclass(frozen=True, slots=True)
class Outcome:
    """Result of one run. ``error`` is the distance from an independent reference, if there is one."""

    value: Any
    error: float | None = None
    reference: float | None = None
    evidence: str = ""
    details: dict[str, Any] = field(default_factory=dict)


class ModelProvider(Protocol):
    """What the engine needs from a discipline."""

    def inputs(self, record: ModelRecord) -> dict[str, Any]: ...

    def bounds(self, record: ModelRecord) -> dict[str, tuple[float, float]]: ...

    def core(self, record: ModelRecord, inputs: dict[str, Any]) -> Outcome: ...

    def upgraded(self, record: ModelRecord, inputs: dict[str, Any]) -> Outcome | None: ...

    def verify(self, record: ModelRecord) -> dict[str, Any] | None: ...


def _relative(value: float, reference: float) -> float:
    return abs(value - reference) / max(abs(reference), 1e-12)


class EngineeringProvider:
    """23,896 models of heat, flow, solids, electricity, control, reliability and planning."""

    @staticmethod
    @lru_cache(maxsize=1)
    def _family_inputs() -> dict[str, dict]:
        return json.loads(FAMILY_INPUTS.read_text(encoding="utf-8"))

    @staticmethod
    def _archetype(record: ModelRecord) -> Any:
        from kernels.engineering.physics_models.archetypes import BY_KEY

        return BY_KEY[record.payload["archetype"]]

    def inputs(self, record: ModelRecord) -> dict[str, Any]:
        if record.kind != "archetype":
            return dict(self._family_inputs()[record.family])
        from kernels.engineering.physics_models.validity import effective

        return effective(record.method, record.payload["inputs"])

    def bounds(self, record: ModelRecord) -> dict[str, tuple[float, float]]:
        if record.kind != "archetype":
            return {}
        return {k: (min(v), max(v)) for k, v in self._archetype(record).params.items()}

    def _solve(self, record: ModelRecord, inputs: dict[str, Any], variant: int) -> Outcome:
        if record.kind == "archetype":
            from kernels.engineering.physics_models.validity import violation

            reason = violation(record.method, inputs)
            require(reason is None, f"Outside the method: {reason}")
            model = self._archetype(record)
            strength = 0.0 if not variant else 1.0 if model.scaled else inputs[model.upgrade_param]
            value = float(model.numeric(inputs, strength, model.n_ref))
            if variant:
                fine = float(model.numeric(inputs, strength, 2 * model.n_ref))
                return Outcome(value, None, fine, "same method on a grid twice as fine", {"refined_value": fine})
            exact = float(model.analytic(inputs))
            return Outcome(value, _relative(value, exact), exact, "closed formula of the core model")
        from kernels.engineering import equation_kernels, equation_kernels_extended
        from kernels.engineering.reference_methods.references import REFERENCE

        kernel = equation_kernels if record.family in equation_kernels.SUPPORTED else equation_kernels_extended
        value = float(kernel.solve(record.family, variant, inputs))
        other = float(REFERENCE[record.family](inputs, variant))
        return Outcome(value, _relative(value, other), other, "second, independent solution method")

    def core(self, record: ModelRecord, inputs: dict[str, Any]) -> Outcome:
        return self._solve(record, inputs, 0)

    def upgraded(self, record: ModelRecord, inputs: dict[str, Any]) -> Outcome | None:
        return self._solve(record, inputs, 1)

    def verify(self, record: ModelRecord) -> dict[str, Any] | None:
        return None


class BiologyProvider:
    """Balance equations of growth, reaction, transport and regulation. Research use; no medical use."""

    @staticmethod
    def _archetype(record: ModelRecord) -> Any:
        if record.kind == "principle":
            from kernels.biology.principles.catalog import arch_for

            return arch_for(record.payload)
        from kernels.biology.models.archetypes import BY_KEY

        return BY_KEY[record.payload["archetype"]]

    def inputs(self, record: ModelRecord) -> dict[str, Any]:
        return dict(record.payload["inputs"])

    def bounds(self, record: ModelRecord) -> dict[str, tuple[float, float]]:
        params = self._archetype(record).params
        return {k: (min(v), max(v)) for k, v in params.items() if k in record.payload["inputs"]}

    def _solve(self, record: ModelRecord, inputs: dict[str, Any], strength: float) -> tuple[Any, float, dict]:
        from kernels.biology.models.validate import rk4

        model = self._archetype(record)
        state = rk4(model, inputs, strength, model.steps(inputs))
        return model, float(state[model.obs]), dict(zip(model.states, map(float, state), strict=False))

    def core(self, record: ModelRecord, inputs: dict[str, Any]) -> Outcome:
        from kernels.biology.models.validate import reference

        model, value, state = self._solve(record, inputs, 0.0)
        other = float(reference(model, inputs))
        return Outcome(
            value, _relative(value, other), other, "closed formula or tight implicit integration", {"state": state}
        )

    def upgraded(self, record: ModelRecord, inputs: dict[str, Any]) -> Outcome | None:
        name = self._archetype(record).upgrade_param
        if name not in inputs:
            return None
        _, value, state = self._solve(record, inputs, float(inputs[name]))
        return Outcome(value, details={"state": state})

    def verify(self, record: ModelRecord) -> dict[str, Any] | None:
        return None


class QuantitativeProvider:
    """Mathematics, statistics and operations research. Each result carries its own residual checks."""

    def inputs(self, record: ModelRecord) -> dict[str, Any]:
        return dict(record.payload["default_parameters"])

    def bounds(self, record: ModelRecord) -> dict[str, tuple[float, float]]:
        return {}

    @staticmethod
    def _outcome(result: dict[str, Any]) -> Outcome:
        errors = [abs(c["error"]) for c in result["checks"].values() if "error" in c]
        details = {"checks": result["checks"], "verified": result["verified"]}
        return Outcome(
            result["value"], max(errors) if errors else None, None, "largest residual of its own checks", details
        )

    def core(self, record: ModelRecord, inputs: dict[str, Any]) -> Outcome:
        from kernels.quantitative import execute

        return self._outcome(execute(record.id, inputs))

    def upgraded(self, record: ModelRecord, inputs: dict[str, Any]) -> Outcome | None:
        return None  # exact equations; see kernels.fixed_models

    def verify(self, record: ModelRecord) -> dict[str, Any] | None:
        return None


class FieldProvider:
    """Solvers on a grid for flow, waves, heat and particles. They run their own standard problem."""

    @staticmethod
    @lru_cache(maxsize=1)
    def _adapters() -> dict[str, Any]:
        from kernels.engineering.field_models.registry import build_adapters

        return {a.model_id: a for a in build_adapters()}

    def inputs(self, record: ModelRecord) -> dict[str, Any]:
        return {}

    def bounds(self, record: ModelRecord) -> dict[str, tuple[float, float]]:
        return {}

    def core(self, record: ModelRecord, inputs: dict[str, Any]) -> Outcome:
        return Outcome(_reduce(self._adapters()[record.id].run()), evidence="checks of the solver; ask for verify")

    def upgraded(self, record: ModelRecord, inputs: dict[str, Any]) -> Outcome | None:
        from kernels.engineering.field_models.added_effects import effect_of, solve_effect

        if effect_of(record.id, record.family) is None:
            return None
        r = solve_effect(record.id, record.family)
        change = r.pop("relative_change")
        return Outcome(
            change, 0.0 if r["verified"] else None, None, "relative change against the core; own checks passed", r
        )

    def verify(self, record: ModelRecord) -> dict[str, Any] | None:
        return _reduce(self._adapters()[record.id].verify())


def _reduce(value: Any) -> Any:
    """Large fields become shape, smallest, largest and mean value; numbers that are not finite become text."""
    import numpy as np

    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            value = np.abs(value)
        if value.size <= 400:
            return _reduce(value.tolist())
        finite = value[np.isfinite(value)] if value.dtype.kind == "f" else value
        return {
            "shape": list(value.shape),
            "min": float(finite.min()),
            "max": float(finite.max()),
            "mean": float(finite.mean()),
        }
    if isinstance(value, np.generic):
        return _reduce(value.item())
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _reduce(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_reduce(v) for v in value]
    return value if value is None or isinstance(value, bool | int | float | str) else str(value)[:200]


_PROVIDERS: dict[str, Callable[[], ModelProvider]] = {}


def register(discipline: str, provider: Callable[[], ModelProvider]) -> None:
    require(discipline not in _PROVIDERS, f"Discipline {discipline} is already registered")
    _PROVIDERS[discipline] = provider


for _name, _provider in (
    ("engineering", EngineeringProvider),
    ("biology", BiologyProvider),
    ("quantitative", QuantitativeProvider),
    ("field", FieldProvider),
):
    register(_name, _provider)


def find(model_id: str, discipline: str | None = None) -> ModelRecord:
    require(isinstance(model_id, str) and 1 <= len(model_id) <= 200, "Model identifier required")
    require(discipline is None or discipline in _PROVIDERS, "Unknown discipline")
    try:
        return repository().get(discipline, model_id) if discipline else repository().find(model_id)
    except ModelNotFound as exc:
        raise InputError(str(exc)) from exc


def _checked_inputs(provider: ModelProvider, record: ModelRecord, given: dict[str, Any] | None) -> dict[str, Any]:
    """Stored inputs with the values of the user; names must be known and values inside the tested range."""
    stored = provider.inputs(record)
    given = given or {}
    require(isinstance(given, dict), "Model inputs must be an object")
    unknown = sorted(set(given) - set(stored))
    require(not unknown, f"Unknown model input: {', '.join(unknown)}. Known: {', '.join(stored) or 'none'}")
    bounds = provider.bounds(record)
    for name, value in given.items():
        if name in bounds:
            number(value, name, *bounds[name])
    return {**stored, **given}


def upgrade_lock(record: ModelRecord) -> str | None:
    """Reason why the core model is final, or None when an upgrade exists."""
    method = record.method if record.kind == "archetype" else None
    family = record.payload.get("domain", "") if record.discipline == "field" else record.family
    return fixed_reason(record.discipline, family, method)


def has_upgrade(record: ModelRecord) -> bool:
    """Whether an applied model has an upgrade. Every biology and engineering model that is not exact has one."""
    if upgrade_lock(record) or not record.executable:
        return False
    if record.discipline == "field":
        from kernels.engineering.field_models.added_effects import effect_of

        return effect_of(record.id, record.family) is not None
    if record.discipline == "biology":
        return BiologyProvider._archetype(record).upgrade_param in record.payload["inputs"]
    return True


def describe(model_id: str, discipline: str | None = None) -> dict[str, Any]:
    record = find(model_id, discipline)
    provider = _PROVIDERS[record.discipline]()
    if not record.executable:
        return {**record.summary(), "reason": record.payload.get("reason") or "description only"}
    bounds = provider.bounds(record)
    inputs = [
        {"name": k, "reference_value": v, "range": list(bounds[k]) if k in bounds else None}
        for k, v in provider.inputs(record).items()
    ]
    locked = upgrade_lock(record)
    keep = (
        ()
        if locked
        else (
            "upgrade",
            "upgrade_equation",
            "upgrade_mechanism",
            "source_assumptions",
            "source_units",
            "application",
            "qoi",
            "observable",
        )
    )
    return clean(
        {
            **record.summary(),
            "inputs": inputs,
            "upgrade_locked": locked,
            "has_upgrade": has_upgrade(record),
            "notes": {k: record.payload[k] for k in keep if record.payload.get(k)},
        }
    )


def solve(
    model_id: str,
    discipline: str | None = None,
    inputs: dict[str, Any] | None = None,
    upgraded: bool = False,
    verify: bool = False,
) -> dict[str, Any]:
    """The core always runs. The upgrade runs beside it when asked; it never replaces the core here."""
    require(type(upgraded) is bool and type(verify) is bool, "upgraded and verify must be true or false")
    record = find(model_id, discipline)
    require(
        record.executable,
        f"{model_id} is a description without a solver: {record.payload.get('reason') or 'no equation'}",
    )
    provider = _PROVIDERS[record.discipline]()
    values = _checked_inputs(provider, record, inputs)
    out = {
        "model": record.summary(),
        "inputs": values,
        "core": _show(provider.core(record, values)),
        "upgraded": None,
    }
    if upgraded:
        locked = upgrade_lock(record)
        require(locked is None, str(locked))
        better = provider.upgraded(record, values)
        require(better is not None, "This model has no upgrade")
        out["upgraded"] = _show(better)
    if verify:
        out["verification"] = provider.verify(record)
    return clean(out)


def _show(outcome: Outcome) -> dict[str, Any]:
    return {
        "value": outcome.value,
        "error": outcome.error,
        "reference": outcome.reference,
        "evidence": outcome.evidence or None,
        **outcome.details,
    }
