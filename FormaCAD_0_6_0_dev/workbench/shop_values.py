"""The shop's own cutting data, learned from its stored jobs.

The table values are the core. The learned model is a small ridge regression for the ratio between the values in
the stored jobs and the table, for each material. It is used only when enough jobs exist and when it predicts jobs
that were left out clearly better than the table does.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .core import InputError, clean, number, require
from .cutting_data import MATERIALS, material

FEWEST_JOBS = 12
FEWEST_LINES = 24
CLEARLY_BETTER = 0.8
MILLING = {
    "rough",
    "rest",
    "floor",
    "window",
    "outline",
    "corners",
    "bore",
    "adaptive",
    "pocket",
    "zigzag",
    "contour",
    "face",
}
FINE = {"outline", "corners", "contour"}


def _lines_of(job: dict) -> list[dict]:
    """Milling lines of a stored job with speed and feed for each tooth."""
    if not isinstance(job, dict) or job.get("kind") == "turning" or job.get("material") not in MATERIALS:
        return []
    tools = {t["id"]: t for t in job.get("tools", []) if isinstance(t, dict) and "id" in t}
    setups = [s for s in job.get("setups") or [] if s.get("id") != job.get("setup")]
    rows = [*job.get("operations", []), *(o for s in setups for o in s.get("operations", []))]
    out = []
    for o in rows:
        t = tools.get(o.get("tool"))
        if not t or o.get("strategy") not in MILLING or o.get("enabled", True) is False or t.get("kind") != "flat_end":
            continue
        d, rpm, feed = (
            float(t["diameter_mm"]),
            float(o.get("rpm", t.get("rpm", 0))),
            float(o.get("feed_mm_min", t.get("feed_mm_min", 0))),
        )
        teeth = int(t.get("flutes") or MATERIALS[job["material"]].flutes)
        if d > 0 and rpm > 0 and feed > 0:
            finish = o["strategy"] in FINE or not o.get("allowance")
            out.append({"d": d, "vc": math.pi * d * rpm / 1000, "fz": feed / rpm / teeth, "finish": finish})
    return out


def _input(row: dict) -> list[float]:
    x = math.log(row["d"] / 10)
    return [1.0, x, x * x, float(row["finish"])]


def _fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ridge regression; the constant is not held back."""
    hold = np.diag([1e-6, 0.3, 0.3, 0.3])
    return np.linalg.solve(x.T @ x + hold, x.T @ y)


def _left_out_errors(groups: list[int], x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Median error of the table and of the model, each job predicted without its own lines."""
    table, learned = [], []
    g = np.array(groups)
    for k in np.unique(g):
        w = _fit(x[g != k], y[g != k])
        table.append(np.abs(np.expm1(-y[g == k])))
        learned.append(np.abs(np.expm1(x[g == k] @ w - y[g == k])))
    return float(np.median(np.concatenate(table))), float(np.median(np.concatenate(learned)))


def shop_values(jobs: list, material_key: str, diameter_mm: float, finish: bool = False) -> dict:
    """Speed and feed for a mill from the stored jobs, or from the table with the reason."""
    m, d = material(material_key), number(diameter_mm, "tool diameter", 0.1, 200)
    require(isinstance(jobs, list) and len(jobs) <= 5000, "At most 5000 stored jobs")
    require(type(finish) is bool, "finish must be true or false")
    table = {"vc_m_min": m.vc_mill, "fz_mm": m.fz_share * d}
    counts: dict[str, int] = defaultdict(int)
    rows, groups = [], []
    for n, job in enumerate(jobs):
        found = _lines_of(job)
        if found:
            counts[job["material"]] += 1
        if found and job["material"] == material_key:
            rows += found
            groups += [n] * len(found)
    have = counts.get(material_key, 0)
    out = {
        "material": m.name,
        "jobs": have,
        "jobs_needed": FEWEST_JOBS,
        "lines": len(rows),
        "jobs_by_material": dict(counts),
        "table": table,
        "values": table,
        "used": "core",
        "trained_on": "the jobs stored in this installation",
        "release_authorized": False,
    }
    if have < FEWEST_JOBS or len(rows) < FEWEST_LINES:
        return clean(
            {**out, "reason": f"{have} of {FEWEST_JOBS} jobs in {m.name.lower()} are stored, so the table is used"}
        )
    x = np.array([_input(r) for r in rows])
    speed = np.log([r["vc"] / m.vc_mill for r in rows])
    feed = np.log([r["fz"] / (m.fz_share * r["d"]) for r in rows])
    here = np.array(_input({"d": d, "finish": finish}))
    errors = {"speed": _left_out_errors(groups, x, speed), "feed": _left_out_errors(groups, x, feed)}
    low, high = min(r["d"] for r in rows), max(r["d"] for r in rows)
    out["held_out"] = {k: {"core_error": a, "learned_error": b} for k, (a, b) in errors.items()}
    if not 0.7 * low <= d <= 1.4 * high:
        return clean({**out, "reason": f"the stored tools have {low:g} to {high:g} mm; {d:g} mm is too far outside"})
    if not any(b <= CLEARLY_BETTER * a for a, b in errors.values()):
        return clean(
            {**out, "reason": "on jobs left out the stored values are not predicted clearly better than by the table"}
        )
    values = dict(table)
    if errors["speed"][1] <= CLEARLY_BETTER * errors["speed"][0]:
        values["vc_m_min"] = m.vc_mill * math.exp(float(np.clip(here @ _fit(x, speed), -1.2, 1.2)))
    if errors["feed"][1] <= CLEARLY_BETTER * errors["feed"][0]:
        values["fz_mm"] = m.fz_share * d * math.exp(float(np.clip(here @ _fit(x, feed), -1.2, 1.2)))
    parts = ", ".join(f"{k} {100 * b:.0f} % instead of {100 * a:.0f} %" for k, (a, b) in errors.items())
    return clean({**out, "used": "learned", "values": values, "reason": f"error on jobs left out: {parts}"})


def example_jobs(count: int = 14, seed: int = 5) -> list[dict]:
    """Made-up jobs of a shop that runs faster than the table, for trying the function."""
    rng, m, out = np.random.default_rng(seed), MATERIALS["steel"], []
    for n in range(count):
        tools, ops = [], []
        for k in range(3):
            d = float(rng.choice([6, 8, 10, 12, 16]))
            rpm = 1000 * m.vc_mill * 1.35 * math.exp(rng.normal(0, 0.05)) / (math.pi * d)
            feed = rpm * 4 * m.fz_share * d * 0.8 * math.exp(rng.normal(0, 0.06))
            tools.append(
                {
                    "id": k + 1,
                    "kind": "flat_end",
                    "diameter_mm": d,
                    "flutes": 4,
                    "rpm": round(rpm),
                    "feed_mm_min": round(feed),
                }
            )
            ops.append({"strategy": "rough" if k else "outline", "tool": k + 1, "allowance": 0.3 if k else 0})
        out.append({"name": f"job {n + 1}", "material": "steel", "tools": tools, "operations": ops})
    return out


__all__ = ["InputError", "example_jobs", "shop_values"]
