"""Core model by default; an upgrader is selected only if it is measurably better against independent evidence.

The core always runs and is always returned. Without permission, without evidence, or without a clear gain the core stays.
A selection is a technical choice for this calculation. Release for production still needs the signed review in ``upgrade.pipeline``.
"""

from __future__ import annotations
from copy import deepcopy
import numpy as np
from .core import require, number, integer, digest, clean, InputError
from . import upgrade as up

EVIDENCE = {
    "science.block_analysis": "reference value from a formula or a measurement",
    "science.stored_model": "reference value from a formula or a measurement",
    "cam.path_plan": "cycle time with exact stock verification and a depth limit",
}


def _score(operation, payload, out, reference, limits):
    """(main error, values that must not get worse, valid, metrics)"""
    m, valid = up._metrics(operation, payload, out, True)
    if operation == "science.block_analysis":
        keys = list(reference)
        e = {k: abs(m[k] - reference[k]) / max(abs(reference[k]), 1e-300) for k in keys}
        max(m["peak_displacement_m"], 1e-300)
        return (
            max(e.values()),
            {},
            valid
            and m["reaction_balance_N"]
            <= 1e-6 * max(1.0, float(np.abs(np.asarray(out["load"]["total_force_N"])).max())),
            {**{f"relative_error_{k}": v for k, v in e.items()}, "reaction_balance_N": m["reaction_balance_N"]},
        )
    if operation == "science.stored_model":
        return (
            abs(m["model_value"] - reference),
            {},
            valid,
            {"value": m["model_value"], "error": abs(m["model_value"] - reference)},
        )
    ok = valid and m["issue_count"] == 0 and m["max_stepdown_mm"] <= limits["max_stepdown_mm"] * (1 + 1e-12)
    return (
        m["cycle_time_s"],
        {},
        ok,
        {k: m[k] for k in ("cycle_time_s", "max_stepdown_mm", "issue_count")}
        | ({"overcut_mm3": m["overcut_mm3"], "excess_mm3": m["excess_mm3"]} if "overcut_mm3" in m else {}),
    )


def _select(product, operation, payload, reference, limits, min_improvement, opt_in, max_candidates):
    if operation in up.LOCKED:
        require(isinstance(payload, dict), "Core input object required")
        require(type(opt_in) is bool, "Permission must be true or false")
        core = up._run_core(product, operation, deepcopy(payload))
        return clean(
            {
                "operation": operation,
                "selected": "core",
                "selected_result": core,
                "core_result_sha256": digest(core),
                "core_input_sha256": digest(payload),
                "upgraders_run": False,
                "evidence": None,
                "comparison": [],
                "reason": f"core is final, {up.LOCKED[operation]}",
                "release_authorized": False,
            }
        )
    require(
        operation in EVIDENCE and product in up.ROUTES[operation]["products"],
        "No registered upgrader for this operation; use the core workflow",
    )
    require(isinstance(payload, dict), "Core input object required")
    require(type(opt_in) is bool, "Permission must be true or false")
    gain = number(min_improvement, "minimum improvement", 0.001, 0.9)
    count = integer(max_candidates, "candidate count", 1, 3)
    original = deepcopy(payload)
    core = up._run_core(product, operation, original)
    out = {
        "operation": operation,
        "selected": "core",
        "selected_result": core,
        "core_result_sha256": digest(core),
        "core_input_sha256": digest(original),
        "upgraders_run": False,
        "evidence": None,
        "comparison": [],
        "reason": "",
        "release_authorized": False,
    }
    if not opt_in:
        out["reason"] = "core is the default; no permission to try upgraders"
        return clean(out)
    note = EVIDENCE[operation]
    if operation == "science.block_analysis":
        if reference is None:
            out["reason"] = "core retained: no reference value, so better cannot be shown"
            return clean(out)
        require(
            isinstance(reference, dict) and reference and set(reference) <= {"peak_displacement_m", "strain_energy_J"},
            "Reference must name peak_displacement_m or strain_energy_J",
        )
        reference = {k: number(v, k, -1e100, 1e100) for k, v in reference.items()}
    elif operation == "science.stored_model":
        if reference is None:
            out["reason"] = "core retained: no reference value, so better cannot be shown"
            return clean(out)
        reference = number(reference, "reference", -1e100, 1e100)
    elif operation == "cam.path_plan":
        require(
            isinstance(limits, dict) and set(limits) == {"max_stepdown_mm"},
            "Give the largest allowed depth of cut: limits.max_stepdown_mm",
        )
        number(limits["max_stepdown_mm"], "largest depth of cut", 1e-3, 500)
    out["evidence"] = {"kind": note, "minimum_improvement": gain}
    base, side, valid, metrics = _score(operation, original, core, reference, limits)
    out["comparison"].append({"route": "core", "score": base, "valid": bool(valid), "metrics": metrics, "wins": False})
    if not valid:
        out["reason"] = "core does not pass its own engineering check; nothing is selected as better, review the input"
        return clean(out)
    out["upgraders_run"] = True
    best = None
    for name, c in up._alternatives(operation, original, count):
        try:
            r = up._run_core(
                product,
                operation,
                c,
                variant=operation == "science.stored_model",
            )
            s, extra, ok, m = _score(operation, c, r, reference, limits)
            worse = [k for k, v in extra.items() if v > side[k] * 1.05]
            win = bool(ok and not worse and s <= base * (1 - gain) and s < base)
            row = {
                "route": name,
                "score": s,
                "valid": bool(ok),
                "metrics": m,
                "improvement": (base - s) / max(abs(base), 1e-300),
                "wins": win,
            }
            if not win:
                row["why_not"] = (
                    "fails the engineering check"
                    if not ok
                    else "other measure gets worse: " + ", ".join(worse)
                    if worse
                    else "gain below the minimum"
                )
            if win and (best is None or s < best[0]):
                best = (s, name, r, c)
        except (InputError, KeyError, TypeError, ValueError, ArithmeticError) as e:
            row = {"route": name, "valid": False, "wins": False, "why_not": str(e)[:200]}
        out["comparison"].append(row)
    if best:
        out.update(
            selected=best[1],
            selected_result=best[2],
            selected_input=best[3],
            core_result=core,
            reason=f"{best[1]} is better than the core by {100 * (base - best[0]) / max(abs(base), 1e-300):.1f} % on independent evidence",
        )
    else:
        out["reason"] = "core retained: no upgrader is better by the minimum gain"
    return clean(out)


def select_model(operation, payload, reference=None, min_improvement=0.05, opt_in=False, max_candidates=3):
    """Run the core, try registered upgraders with permission, and select one only if it is clearly better."""
    require(operation != "cam.path_plan", "Use cam.plan_selector for machining plans")
    return _select("cad", operation, payload, reference, None, min_improvement, opt_in, max_candidates)


def select_plan(payload, limits=None, min_improvement=0.05, opt_in=False, max_candidates=3):
    """The same rule for a machining plan: shorter time, exact stock check passed, depth limit kept."""
    return _select("cam", "cam.path_plan", payload, None, limits, min_improvement, opt_in, max_candidates)
