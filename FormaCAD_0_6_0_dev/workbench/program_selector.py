"""Selector for the program shown on the machining screen: the planned job is the core and stays the default.

Alternatives change only the depth of cut and the step over. An alternative is selected when the same
material check passes, no more material is left, the depth limit holds and the time is clearly shorter.
"""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy

from .core import InputError, clean, digest, integer, number, require
from .program import job_tools, plan_program, verify_program

FACTORS = (
    ("depth_1.25", 1.25, 1.0),
    ("depth_1.5", 1.5, 1.0),
    ("depth_2", 2.0, 1.0),
    ("depth_1.5_step_1.25", 1.5, 1.25),
)
CLEARING = ("adaptive", "face", "pocket", "zigzag", "contour")


def _alternatives(job: dict, limit: float) -> Iterator[tuple[str, dict]]:
    tools = job_tools(job)
    for name, deep, wide in FACTORS:
        new = deepcopy(job)
        for op in new["operations"]:
            if op.get("strategy") not in CLEARING or op.get("enabled", True) is False:
                continue
            tool = tools.get(op.get("tool", min(tools)))
            if tool is None:
                continue
            if "stepdown" in op:
                highest = max(float(op["stepdown"]), min(limit, tool.flute))
                op["stepdown"] = min(float(op["stepdown"]) * deep, highest)
            if wide > 1 and "stepover" in op:
                op["stepover"] = max(float(op["stepover"]), min(float(op["stepover"]) * wide, 1.4 * tool.radius))
        if new["operations"] != job["operations"]:
            yield name, new


def _judge(job: dict) -> dict:
    plan = plan_program(job)
    if not plan["screen_pass"]:
        errors = [o["error"] for o in plan["operations"] if o["error"]]
        return {
            "ok": False,
            "why": errors[0] if errors else f"{plan['issue_count']} findings in the plan",
            "seconds": plan["seconds"],
        }
    check = verify_program(job)
    return {
        "ok": bool(check["safe"]),
        "why": "" if check["safe"] else "the material check found faults",
        "seconds": plan["seconds"],
        "rest_mm": check.get("rest_mm", 0.0),
        "rest_mm3": check.get("rest_mm3", 0.0),
        "cell_mm": check["cell_mm"],
    }


def select_program(
    job: dict,
    max_stepdown_mm: float | None = None,
    opt_in: bool = False,
    min_improvement: float = 0.05,
    max_candidates: int = 4,
) -> dict:
    """Core program, or a faster one that passes the same checks when permission is given."""
    require(isinstance(job, dict), "Job must be an object")
    require(type(opt_in) is bool, "Permission must be true or false")
    gain, count = (
        number(min_improvement, "minimum improvement", 0.001, 0.9),
        integer(max_candidates, "candidate count", 1, 4),
    )
    require(any(o.get("enabled", True) is not False for o in job.get("operations", [])), "The job has no operations")
    out = {
        "selected": "core",
        "selected_job": job,
        "core_job_sha256": digest(job),
        "alternatives_run": False,
        "comparison": [],
        "evidence": "time of the planned motions, with the material check of every candidate",
        "release_authorized": False,
    }
    if any(o.get("strategy") == "five_axis" and o.get("enabled", True) is not False for o in job["operations"]):
        return clean({**out, "reason": "core retained: the material check does not cover five-axis operations"})
    base = _judge(job)
    out["comparison"].append({"route": "core", **base, "wins": False})
    if not opt_in:
        return clean({**out, "reason": "core is the default; no permission to try alternatives"})
    if not base["ok"]:
        return clean({**out, "reason": f"the core program must pass first: {base['why']}"})
    limit = number(max_stepdown_mm, "largest depth of cut", 1e-3, 500)
    out["alternatives_run"] = True
    best = None
    for tried, (name, other) in enumerate(_alternatives(job, limit)):
        if tried >= count:
            break
        try:
            r = _judge(other)
        except InputError as exc:
            r = {"ok": False, "why": str(exc), "seconds": None}
        row = {"route": name, **r, "wins": False}
        if r["ok"]:
            row["improvement"] = 1 - r["seconds"] / base["seconds"]
            more = r["rest_mm3"] > base["rest_mm3"] * 1.01 + r["cell_mm"] ** 3 or r["rest_mm"] > base["rest_mm"] + 0.02
            row["wins"] = not more and row["improvement"] >= gain
            row["why"] = "" if row["wins"] else "leaves more material" if more else "gain below the minimum"
            if row["wins"] and (best is None or r["seconds"] < best[1]):
                best = (name, r["seconds"], other, row["improvement"])
        out["comparison"].append(row)
    if best is None:
        return clean({**out, "reason": "core retained: no alternative is better by the minimum gain"})
    return clean(
        {
            **out,
            "selected": best[0],
            "selected_job": best[2],
            "reason": f"{best[0]} is {100 * best[3]:.1f} % faster and passes every check",
        }
    )
