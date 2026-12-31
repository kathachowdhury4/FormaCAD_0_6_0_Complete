"""Service for the stored models of the product: search, describe, run and choose (Facade pattern)."""

from __future__ import annotations

from typing import Any

from kernels.repository import DISCIPLINES, repository

from . import model_engine
from .core import integer, number, require
from .science import GATEWAY, invoke

NOTE = (
    "Models with stored inputs are ready examples of one equation; they are not separate proofs. "
    "Research use. Biology models are not for medical decisions."
)


def search(words: str = "", discipline: str = "", offset: int = 0, limit: int = 25) -> dict[str, Any]:
    """Find models by words in the title, family, method or equation."""
    require(isinstance(words, str) and len(words) <= 200, "Search text: at most 200 characters")
    require(discipline == "" or discipline in DISCIPLINES, f"Discipline must be one of {', '.join(DISCIPLINES)}")
    offset = integer(offset, "offset", 0, 1_000_000)
    limit = integer(limit, "limit", 1, 100)
    total, rows = repository().search(words, discipline, "", offset, limit)
    return {
        "matching": total,
        "models": [r.summary() for r in rows],
        "disciplines": repository().counts(),
        "note": NOTE,
    }


def describe(model_id: str, discipline: str | None = None) -> dict[str, Any]:
    """Equation, inputs with their tested range, and the meaning of the upgrade."""
    return {**model_engine.describe(model_id, discipline), "note": NOTE}


def run(
    model_id: str,
    discipline: str | None = None,
    inputs: dict[str, Any] | None = None,
    try_upgrade: bool = False,
    measured_value: float | None = None,
    min_improvement: float = 0.05,
    verify: bool = False,
) -> dict[str, Any]:
    """Run the core model. With permission, try the upgrade and choose it only if it is measurably better."""
    require(type(try_upgrade) is bool, "try_upgrade must be true or false")
    gain = number(min_improvement, "min_improvement", 0, 0.99)
    record = model_engine.find(model_id, discipline)
    locked = model_engine.upgrade_lock(record)
    if not locked and not model_engine.has_upgrade(record):
        locked = "no upgrade exists for this solver; it is a numerical building block or a closed law"
    if locked:
        try_upgrade = False
    request = {
        "model_id": model_id,
        "discipline": record.discipline,
        "inputs": inputs or {},
        "upgraded": try_upgrade,
        "verify": verify,
    }
    answer = invoke("models.solve", request, opt_in=try_upgrade)
    out = answer["result"]
    selected, reason = ("core", locked) if locked else _choose(out, measured_value, gain)
    return {
        **out,
        "selected": selected,
        "reason": reason,
        "source_sha256": answer["source_sha256"],
        "note": NOTE,
        "release_authorized": False,
    }


def _choose(out: dict[str, Any], measured: float | None, gain: float) -> tuple[str, str]:
    core, upgraded = out["core"], out["upgraded"]
    if upgraded is None:
        return "core", "the core model is the default; no upgrade was requested"
    if upgraded.get("verified") is False:
        return "core", "the upgrade does not pass its own checks"
    if measured is not None:
        target = number(measured, "measured_value", -1e100, 1e100)
        if out["model"]["discipline"] == "field":  # flow on a grid: the measured change against the simple model
            values = [0.0, number(upgraded["value"], "relative change", -1e100, 1e100)]
        else:
            values = [number(x["value"], "model value", -1e100, 1e100) for x in (core, upgraded)]
        errors, basis = [abs(v - target) for v in values], "distance from the measured value"
    else:
        return "core", "the upgrade adds physics; without a measured value it cannot be shown to be better"
    if errors[1] < errors[0] * (1 - gain):
        return "upgraded", f"{basis}: {errors[1]:.3g} instead of {errors[0]:.3g}"
    return "core", f"{basis}: {errors[0]:.3g} for the core, {errors[1]:.3g} for the upgrade; gain below {gain:.0%}"


def health() -> dict[str, Any]:
    """State of the solver layer and size of the catalogue."""
    return {**GATEWAY.health(), "catalogue": repository().counts()}
