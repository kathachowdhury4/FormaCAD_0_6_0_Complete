"""Risk-aware discrete multiobjective section allocation; all candidates are
reanalysed using the integrated exact force screening before ranking."""

import typing as _sl_typing

from copy import deepcopy
from itertools import product
import numpy as np
from scipy.stats import beta
from kernels.structures.schema import require, num, integer, vector, index_hash
from kernels.structures.advanced_frame import extended_model
from kernels.structures.integrated_workflow import engineering_workflow
from kernels.structures.engine import plain


def risk_section_optimizer(
    model: "_sl_typing.Any",
    groups: "_sl_typing.Any",
    cases: "_sl_typing.Any",
    limits: "_sl_typing.Any",
    unit_metrics: "_sl_typing.Any",
    log_scale_std: "_sl_typing.Any",
    correlation: "_sl_typing.Any",
    target_failure_probability: "float | int",
    samples: "int" = 2000,
    confidence: "float | int" = 0.95,
    max_candidates: "int" = 30,
    seed: "int" = 42,
) -> "_sl_typing.Any":
    m = extended_model(model)
    ids = {b["id"] for b in m["members"]}
    secs = {s["id"]: s for s in m["sections"]}
    mats = {a["id"]: a for a in m["materials"]}
    nodes = {n["id"]: np.array(n["xyz"]) for n in m["nodes"]}
    require(
        isinstance(cases, list) and 1 <= len(cases) <= 10 and len(set(cases)) == len(cases),
        "Distinct explicit cases required",
    )
    n = len(cases)
    std = np.array(vector(log_scale_std, n, "log load scale SD", 0, 2))
    C = np.array([vector(v, n, "correlation row", -1, 1) for v in correlation])
    require(
        C.shape == (n, n)
        and np.allclose(C, C.T)
        and np.allclose(C.diagonal(), 1)
        and np.min(np.linalg.eigvalsh(C)) >= -1e-10,
        "Valid correlation matrix required",
    )
    ns = integer(samples, "samples", 100, 50000)
    seed = integer(seed, "seed", 0, 2**31 - 1)
    conf = num(confidence, "confidence", 0.8, 0.999)
    target = num(target_failure_probability, "target failure probability", 0, 1)
    bound = integer(max_candidates, "candidate budget", 1, 60)
    require(isinstance(groups, list) and 1 <= len(groups) <= 12, "Groups required")
    seen = set()
    gids = set()
    for g in groups:
        require(g["id"] not in gids, "Duplicate group")
        gids.add(g["id"])
        members = g["members"]
        options = g["sections"]
        require(
            members and len(set(members)) == len(members) and set(members) <= ids and not seen.intersection(members),
            "Distinct member groups required",
        )
        seen.update(members)
        require(
            options and len(set(options)) == len(options) and set(options) <= set(secs),
            "Invalid section alternatives",
        )
    count = int(np.prod([len(g["sections"]) for g in groups]))
    require(count <= bound and count * len(ids) * n <= 1000, "Work bound")
    require(
        isinstance(unit_metrics, dict) and set(unit_metrics) == set(secs),
        "Unit cost and carbon required for every section",
    )
    metrics = {
        k: (
            num(v["cost_per_kg"], "cost per kg", 0, 1e12),
            num(v["carbon_kg_per_kg"], "carbon per kg", 0, 1e6),
        )
        for k, v in unit_metrics.items()
    }
    rng = np.random.default_rng(seed)
    Z = rng.multivariate_normal(np.zeros(n), C, ns)
    multipliers = np.exp(Z * std - 0.5 * std**2)

    def evaluate(q: "_sl_typing.Any", assignment: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
        result = engineering_workflow(
            q, limits, cases=cases, diagram_samples=3, source="User supplied probabilistic screening limits"
        )
        case_ratios = [
            max(
                [v["screening"]["max_ratio"] for v in result["results"][c]["members"]]
                + [next(v["ratio"] for v in result["case_review"] if v["case"] == c)]
            )
            for c in cases
        ]
        complete = all(r["coverage_complete"] for r in result["member_review"])
        fail = np.max(multipliers * np.array(case_ratios), axis=1) > 1
        f = int(fail.sum())
        upper = 1.0 if f == ns else float(beta.ppf(conf, f + 1, ns - f))
        mass = cost = carbon = 0.0
        for b in q["members"]:
            w = mats[b["material"]]["rho"] * secs[b["section"]]["A"] * np.linalg.norm(nodes[b["j"]] - nodes[b["i"]])
            c, e = metrics[b["section"]]
            mass += w
            cost += w * c
            carbon += w * e
        return {
            "assignment": assignment,
            "model_sha256": result["model_sha256"],
            "mass_kg": mass,
            "cost": cost,
            "embodied_carbon_kg": carbon,
            "case_ratios": dict(zip(cases, case_ratios, strict=False)),
            "failures": f,
            "estimated_failure_probability": f / ns,
            "one_sided_exact_binomial_upper": upper,
            "complete_screen": complete,
            "feasible_in_scope": complete and max(case_ratios) <= 1 and upper <= target,
        }

    baseline = evaluate(m, {b["id"]: b["section"] for b in m["members"]})
    rows = []
    for choice in product(*(g["sections"] for g in groups)):
        q = deepcopy(m)
        mp = {b["id"]: b for b in q["members"]}
        for g, sec in zip(groups, choice, strict=False):
            for mid in g["members"]:
                mp[mid]["section"] = sec
        rows.append(evaluate(q, dict(zip([g["id"] for g in groups], choice, strict=False))))
    feasible = [r for r in rows if r["feasible_in_scope"]]
    keys = ("mass_kg", "cost", "embodied_carbon_kg")
    fronts = [
        a
        for a in feasible
        if not any(all(b[k] <= a[k] for k in keys) and any(b[k] < a[k] for k in keys) for b in feasible)
    ]
    return plain(
        {
            "comparison": {
                "baseline": baseline,
                "alternatives": [
                    {
                        "assignment": r["assignment"],
                        "delta_cost": r["cost"] - baseline["cost"],
                        "delta_mass_kg": r["mass_kg"] - baseline["mass_kg"],
                        "delta_carbon_kg": r["embodied_carbon_kg"] - baseline["embodied_carbon_kg"],
                        "delta_failure_probability": r["estimated_failure_probability"]
                        - baseline["estimated_failure_probability"],
                    }
                    for r in rows
                ],
            },
            "model_sha256": index_hash(m),
            "evaluated": len(rows),
            "samples_per_candidate": ns,
            "confidence": conf,
            "target_failure_probability": target,
            "candidates": rows,
            "pareto_front": fronts,
            "least_cost_feasible": min(feasible, key=lambda x: x["cost"]) if feasible else None,
            "scope": "Exhaustive bounded discrete allocation, reanalysed every candidate; correlated positive case-wise load multipliers, shared random draws, one-sided exact binomial upper bound per candidate (not simultaneous across designs). Screening limits only, not full stochastic structural reliability or design-code compliance.",
        }
    )
