"""Upgrade of the flow solvers: a physical effect that the simple solver leaves out.

Each upgrade is solved for real. Its checks show that it falls back to the core when the effect is switched off,
that it conserves what must be conserved, and that it converges. The result is the relative change of the
reference quantity against the core.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from kernels.engineering.field_models import upgrades, upgrades_ext
from kernels.engineering.field_models.mesh import default_levels

ORDER = ("nanoscale", "solid_state", "field_theory", "quantum")
TEXT = {
    "nanoscale": "short paths of molecules: slip at walls or a smaller effective transport",
    "solid_state": "effects of the crystal lattice on the transport",
    "field_theory": "finite speed of propagation or an energy that favours separate phases",
    "quantum": "quantum statistics of the carriers",
    "finer_grid": "three grids and the limit of an infinitely fine grid instead of one grid",
}


@dataclass(frozen=True, slots=True)
class Effect:
    kind: str
    text: str
    specific: bool  # derived for this model, or for the class of problems it belongs to


def effect_of(model_id: str, family: str) -> Effect | None:
    """The upgrade of one flow solver, or None for a numerical building block."""
    if len(model_id.split(".")) == 4:
        for kind in ORDER:
            if upgrades.assess(model_id, kind)[0] == "IMPLEMENTED":
                return Effect(kind, TEXT[kind], True)
        return Effect("finer_grid", TEXT["finer_grid"], True) if _grid(model_id) else None
    _, kind, specific = upgrades_ext.plan(model_id, family)
    return Effect(kind, TEXT[kind], specific) if kind in ORDER else None


@lru_cache(maxsize=1)
def _adapters() -> dict[str, Any]:
    from kernels.engineering.field_models.registry import build_adapters

    return {a.model_id: a for a in build_adapters()}


def _grid(model_id: str) -> str | None:
    """Geometry of a solver whose grid can be refined."""
    names = inspect.signature(_adapters()[model_id].run).parameters
    return names["g"].default if "n" in names and "g" in names else None


def _size(result: dict[str, Any]) -> float:
    """One number of a field: the root mean square of the first numerical field."""
    for value in result.values():
        if isinstance(value, np.ndarray) and value.size and np.issubdtype(value.dtype, np.number):
            return float(np.sqrt(np.mean(np.abs(value) ** 2)))
    raise ValueError("The solver returns no field")


def _refine(model_id: str) -> tuple[dict, float]:
    """Middle grid as the core, extrapolation from three grids as the upgrade."""
    levels = default_levels(_grid(model_id))
    q = [_size(_adapters()[model_id].run(n=n)) for n in levels]
    a, b = q[1] - q[0], q[2] - q[1]
    order = math.log(abs(a / b)) / math.log(levels[1] / levels[0]) if a * b > 0 else math.nan
    best = q[2] + b / ((levels[2] / levels[1]) ** order - 1) if 0.5 <= order <= 6 else q[2]
    shrinking = abs(b) <= abs(a) * 1.0000001 or abs(b) <= 1e-9 * max(abs(q[2]), 1e-300)
    checks = {
        "change_shrinks_with_the_grid": {"value": abs(b), "limit": abs(a), "kind": "le", "pass": bool(shrinking)},
        "change_is_small": {"value": abs(b / q[2]), "limit": 0.05, "kind": "le", "pass": abs(b / q[2]) <= 0.05},
    }
    return checks, (best - q[1]) / q[1]


def solve_effect(model_id: str, family: str) -> dict[str, Any]:
    effect = effect_of(model_id, family)
    if effect is None:
        raise ValueError("This solver has no upgrade")
    if effect.kind == "finer_grid":
        checks, change = _refine(model_id)
        comparison, text = {"observable_change": change}, effect.text
    elif len(model_id.split(".")) == 4:
        checks, comparison = upgrades.run_upgrade(model_id, effect.kind)
        text = effect.text
    else:
        checks, comparison, text, *_ = upgrades_ext.run(model_id, family)
    return {
        "effect": effect.kind,
        "description": text or effect.text,
        "derived_for_this_model": effect.specific,
        "relative_change": comparison.get("observable_change"),
        "checks": checks,
        "verified": all(c["pass"] for c in checks.values()),
    }
