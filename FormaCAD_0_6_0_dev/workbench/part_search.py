"""Design search on the strength of a part: lighter or stiffer sizes that keep the limits.

The existing AI search proposes sizes; each proposal is calculated by the strength solver on a coarse mesh.
The chosen design and the start are calculated again on the mesh that the user asked for.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .ai_design_loop import _write, improve_design
from .core import integer, number, require
from .part_strength import part_strength

GOALS = {"mass": "mass_kg", "movement": "strength.largest_movement_mm", "stress": "strength.peak_away_mpa"}


def part_numbers(**case: Any) -> dict[str, Any]:
    """Key numbers of one design on one mesh, for searches that need many runs."""
    result = part_strength(**{**case, "check": False, "fields": False})
    require(result["strength"] is not None, "A search needs a support and a load")
    return {k: result[k] for k in ("mass_kg", "strength", "mesh")}


def search_part(
    case: dict,
    variables: list,
    goal: str = "mass",
    most_stress_mpa: float | None = None,
    most_movement_mm: float | None = None,
    runs: int = 16,
    consent: bool = False,
    seed: int = 7,
) -> dict[str, Any]:
    """Search for a better design. Nothing changes without permission and without a calculated gain."""
    require(isinstance(case, dict) and "document" in case, "The strength case is missing")
    require(goal in GOALS, "The goal must be mass, movement or stress")
    require(
        goal != "mass" or most_stress_mpa is not None or most_movement_mm is not None,
        "Less mass needs a limit for stress or movement",
    )
    integer(runs, "number of runs", 8, 40)
    limits = []
    for value, path, label in (
        (most_stress_mpa, GOALS["stress"], "stress limit"),
        (most_movement_mm, GOALS["movement"], "movement limit"),
    ):
        if value is not None:
            limits.append({"result": path, "most": number(value, label, 1e-9, 1e9)})
    quick = {**case, "mesh": "coarse"}
    rows = [{"name": v["name"], "path": f"document.{v['path']}", "low": v["low"], "high": v["high"]} for v in variables]
    found = improve_design(
        "cad.part_numbers", quick, rows, [{"result": GOALS[goal]}], limits, True, runs, seed, 0.01, False, consent
    )
    if found["selected"] == "start":
        return found
    better = deepcopy(case["document"])
    for v in variables:
        _write(better, v["path"], round(found["best"]["values"][v["name"]], 3))
    final = part_numbers(**{**case, "document": better})
    keeps = all(limit["most"] * 1.02 >= _at(final, limit["result"]) for limit in limits)
    if not keeps:
        return {
            **found,
            "selected": "start",
            "reason": "the proposal breaks a limit on the finer mesh",
            "checked": final,
        }
    return {**found, "document": better, "checked": final}


def _at(result: dict, path: str) -> float:
    for key in path.split("."):
        result = result[key]
    return float(result)
