"""Conventional parametric design exploration and opt-in candidate optimization.

Every evaluated configuration is regenerated through the actual B-rep engine.
Objectives and simple bounds are independently checked; no model revision is
modified and no candidate is promoted by this module.
"""

from __future__ import annotations
from itertools import product
import math
import numpy as np
from scipy.stats import qmc
from .cad import build, properties
from .core import require, number, integer, digest, InputError
from .compliance import gate

METRICS = {"volume_mm3", "area_mm2", "width_mm", "depth_mm", "height_mm", "mass_kg"}


def _metrics(document, params, density):
    shape, _ = build(document["features"], params)
    p = properties(shape)
    dims = p["dimensions_mm"]
    return {
        **{key: float(p[key]) for key in ("volume_mm3", "area_mm2")},
        "width_mm": dims[0],
        "depth_mm": dims[1],
        "height_mm": dims[2],
        "mass_kg": p["volume_mm3"] * 1e-9 * density,
    }


def design_space(
    document,
    bounds,
    objectives,
    constraints=None,
    samples=32,
    method="sobol",
    density_kg_m3=7850,
    consent=False,
    assessments=None,
):
    """Multi-objective, constrained, sampled design-space search.

    Pareto dominance is computed among feasible evaluated designs only. User
    consent is mandatory to explore candidates; default returns original
    metrics and does not generate a substitute. A signed country gate is
    checked for each Pareto candidate if supplied, but never promotes.
    """
    require(
        isinstance(document, dict) and isinstance(document.get("parameters"), dict), "Parameterized document required"
    )
    pars = document["parameters"]
    density = number(density_kg_m3, "material density", 1e-9, 1e8)
    baseline = _metrics(document, pars, density)
    if consent is not True:
        return {"baseline": baseline, "status": "conventional_default", "promoted": False}
    require(isinstance(bounds, dict) and 1 <= len(bounds) <= 8 and set(bounds) <= set(pars), "Design variable set")
    keys = sorted(bounds)
    lower = []
    upper = []
    for k in keys:
        lo, hi = bounds[k]
        lo = number(lo, k, -1e7, 1e7)
        hi = number(hi, k, lo, 1e7)
        require(hi > lo, "Distinct design bounds")
        lower.append(lo)
        upper.append(hi)
    require(isinstance(objectives, list) and 1 <= len(objectives) <= 5, "Objective set")
    seen = set()
    spec = []
    for obj in objectives:
        metric = obj["metric"]
        direction = obj["direction"]
        require(metric in METRICS and metric not in seen and direction in ("min", "max"), "Invalid objective")
        seen.add(metric)
        spec.append((metric, 1 if direction == "min" else -1))
    rules = []
    for rule in constraints or []:
        metric = rule["metric"]
        require(metric in METRICS, "Invalid constraint metric")
        lo = number(rule["min"], "metric lower", -1e12, 1e12)
        hi = number(rule["max"], "metric upper", lo, 1e12)
        rules.append((metric, lo, hi))

    def violations(values):
        return [key for key, lo, hi in rules if not lo <= values[key] <= hi]

    n = integer(samples, "sample count", 2, 256)
    count = len(keys)
    if method == "sobol":
        points = qmc.Sobol(count, scramble=True, seed=17).random_base2(math.ceil(math.log2(n)))[:n]
    elif method == "latin":
        points = qmc.LatinHypercube(count, seed=17).random(n)
    elif method == "corners":
        require(2**count <= n, "Need enough sample budget for all corners")
        points = np.array(list(product((0.0, 1.0), repeat=count)))
    else:
        raise InputError("Unknown exploration method")
    design = qmc.scale(points, lower, upper)
    evaluated = []
    metrics = []
    for i, x in enumerate(design):
        values = {**pars, **{k: float(v) for k, v in zip(keys, x)}}
        try:
            measured = _metrics(document, values, density)
            fail = violations(measured)
            row = {"index": i, "parameters": values, "metrics": measured, "feasible": not fail, "violations": fail}
            if not fail:
                metrics.append((i, [measured[key] * sign for key, sign in spec]))
        except (InputError, ValueError, RuntimeError) as exc:
            row = {
                "index": i,
                "parameters": values,
                "feasible": False,
                "violations": ["geometry regeneration"],
                "error": str(exc)[:180],
            }
        evaluated.append(row)
    pareto = []
    for i, v in metrics:
        if any(j != i and all(a <= b for a, b in zip(w, v)) and any(a < b for a, b in zip(w, v)) for j, w in metrics):
            continue
        row = evaluated[i]
        binding = digest(
            {
                "document": document,
                "baseline": baseline,
                "parameters": row["parameters"],
                "candidate": row["metrics"],
                "objectives": objectives,
                "constraints": constraints or [],
            }
        )
        result = gate(binding, (assessments or {}).get(binding, {}))
        pareto.append(
            {"index": i, "binding": binding, "all_country_reviews_pass": result["all_pass"], "promoted": False}
        )
    return {
        "baseline": baseline,
        "baseline_feasible": not violations(baseline),
        "evaluated": evaluated,
        "pareto": pareto,
        "feasible_count": len(metrics),
        "promoted": False,
        "status": "candidate_review",
        "scope": "sampled geometric Pareto set; no global optimality, simulation qualification or engineering release",
    }
