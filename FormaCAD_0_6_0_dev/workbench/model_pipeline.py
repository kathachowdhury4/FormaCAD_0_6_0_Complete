"""One pipeline for every calculation of the product.

input check -> core -> rule for exact models -> upgrade -> evidence -> selector -> release state

Every workflow passes all seven steps. Where no upgrade exists the steps say so; nothing is left out silently.
The core result is always kept, and the input is never changed.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .core import InputError, clean, digest, require

STEPS = ("input", "core", "rule", "upgrade", "evidence", "selector", "release")
EXACT_GROUPS = {
    "Operations research": "operations research",
    "Numerical methods": "mathematics",
    "Quality": "statistics",
    "Metrology": "statistics",
}
EXACT_WORKFLOWS = {
    "ai.sobol_sensitivity": "statistics",
    "ai.drift_check": "statistics",
    "or.design_space": "operations research",
}
# workflow -> route of the selector
SELECTABLE = {
    "science.block_analysis": "science.block_analysis",
    "models.run": "science.stored_model",
    "cam.plan_selector": "cam.path_plan",
    "cam.cutting_choice": "cam.cutting_values",
}
SELECTORS = ("ai.model_selector", "cam.plan_selector")


def exact_kind(operation: str, group: str) -> str | None:
    """Mathematics, statistics and operations research are never upgraded."""
    return EXACT_WORKFLOWS.get(operation) or EXACT_GROUPS.get(group)


def catalogue(product: str) -> list[dict[str, Any]]:
    """State of the pipeline for every workflow."""
    from .operations import OPS

    rows = []
    for op in OPS:
        if product not in op.products:
            continue
        kind = exact_kind(op.id, op.group)
        rows.append(
            {
                "id": op.id,
                "title": op.title,
                "group": op.group,
                "default": "core",
                "upgrade": "available" if op.id in SELECTABLE else "never" if kind else "none registered",
                "reason": f"{kind}: exact, stays at the core" if kind else "",
            }
        )
    return rows


def run(
    product: str,
    operation: str,
    params: dict[str, Any],
    try_upgrade: bool = False,
    reference: Any = None,
    min_improvement: float = 0.05,
) -> dict[str, Any]:
    """Run one workflow through all steps. ``result`` is the chosen result, ``core`` is kept beside an upgrade."""
    from .operations import BY_ID, execute

    require(type(try_upgrade) is bool, "try_upgrade must be true or false")
    require(isinstance(params, dict), "Workflow input must be JSON object")
    require(operation in BY_ID and product in BY_ID[operation].products, "Workflow unavailable")
    before, steps = digest(params), []
    note = lambda name, state, text: steps.append({"step": name, "state": state, "text": text})
    note("input", "done", f"fingerprint {before[:12]}")
    kind = exact_kind(operation, BY_ID[operation].group)
    core = execute(product, operation, _without_upgrade(operation, params))
    note("core", "done", "calculated first and kept")
    out = {"operation": operation, "result": core, "selected": "core", "core_input_sha256": before}
    if kind:
        note("rule", "locked", f"{kind}: the equation is exact")
        return _stop(out, steps, f"{kind} always runs as the core model")
    if operation not in SELECTABLE:
        note("rule", "done", "an upgrade would be allowed")
        return _stop(out, steps, "no upgrade is registered for this calculation")
    note("rule", "done", "applied model: an upgrade is allowed")
    if not try_upgrade:
        return _stop(out, steps, "no permission to try the upgrade")
    chosen = _choose(product, operation, params, reference, min_improvement)
    require(digest(params) == before, "The pipeline must not change the input")
    if chosen["locked"] or chosen.get("none"):
        if chosen["locked"]:
            steps[-1] = {"step": "rule", "state": "locked", "text": chosen["reason"]}
        return _stop(out, steps, chosen["reason"])
    note(
        "upgrade", "done" if chosen["ran"] else "skipped", "calculated beside the core" if chosen["ran"] else "not run"
    )
    note("evidence", "done" if chosen["evidence"] else "missing", chosen["evidence"] or "no measured or exact value")
    note("selector", "done", chosen["reason"])
    note("release", "open", "needs signed limits, country reviews and approval")
    if chosen["selected"] != "core":
        out.update(selected=chosen["selected"], result=chosen["result"], core=core)
    return clean(
        {
            **out,
            "reason": chosen["reason"],
            "comparison": chosen["comparison"],
            "steps": steps,
            "release_authorized": False,
        }
    )


def _stop(out: dict, steps: list, reason: str) -> dict[str, Any]:
    done = {s["step"] for s in steps}
    for name in STEPS:
        if name not in done:
            state = "done" if name == "selector" else "open" if name == "release" else "skipped"
            text = {"selector": f"core: {reason}", "release": "an engineer reviews the result"}.get(name, "not needed")
            steps.append({"step": name, "state": state, "text": text})
    return clean({**out, "reason": reason, "comparison": [], "steps": steps, "release_authorized": False})


def _without_upgrade(operation: str, params: dict) -> dict:
    """The core run of a workflow that has its own switch for upgrades."""
    p = deepcopy(params)
    for name in ("try_upgrade", "opt_in"):
        if name in p and operation in {*SELECTABLE, *SELECTORS}:
            p[name] = False
    return p


def _choose(product: str, operation: str, params: dict, reference: Any, gain: float) -> dict[str, Any]:
    if operation == "models.run":
        from . import model_engine
        from .model_service import run as run_model

        record = model_engine.find(params.get("model_id"), params.get("discipline"))
        locked = model_engine.upgrade_lock(record)
        if locked or not model_engine.has_upgrade(record):
            why = locked or "no upgrade exists for this solver"
            return {"locked": bool(locked), "none": True, "reason": why}
        value = reference if reference is not None else params.get("measured_value")
        r = run_model(**{**params, "try_upgrade": True, "measured_value": value, "min_improvement": gain})
        rows = [{"route": k, "value": r[k]["value"]} for k in ("core", "upgraded")]
        text = "" if value is None else f"measured value {value}"
        return {
            "locked": False,
            "ran": True,
            "evidence": text,
            "reason": r["reason"],
            "selected": r["selected"],
            "result": r,
            "comparison": rows,
        }
    if operation == "cam.cutting_choice":
        from .cutting_choice import as_choice

        return as_choice(params, gain)
    from .model_selector import _select

    payload = params.get("payload", params)
    r = _select(product, SELECTABLE[operation], payload, reference, params.get("limits"), gain, True, 3)
    evidence = (r["evidence"] or {}).get("kind", "")
    return {
        "locked": False,
        "ran": r["upgraders_run"],
        "evidence": evidence,
        "reason": r["reason"],
        "selected": r["selected"],
        "result": r["selected_result"],
        "comparison": r["comparison"],
    }


__all__ = ["InputError", "STEPS", "catalogue", "exact_kind", "run"]
