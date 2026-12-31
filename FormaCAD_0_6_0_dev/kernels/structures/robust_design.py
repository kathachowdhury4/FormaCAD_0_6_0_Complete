"""Scenario-constrained discrete member group selection with explicit strength data."""

import typing as _sl_typing

import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from kernels.structures.schema import require, num, items
from kernels.structures.engine import plain


def robust_selection(
    groups: "_sl_typing.Any",
    scenarios: "_sl_typing.Any",
    budget: "float | int" = None,
    inventory: "_sl_typing.Any" = None,
) -> "_sl_typing.Any":
    # Each group option supplies objective cost, mass, and capacities for each action.
    # Fixed demand envelopes are deliberately separated from structural redistribution.
    gs = items(groups, "groups", 100, 1)
    sc = items(scenarios, "scenarios", 100, 1)
    opts = []
    ids = []
    names = []
    for g in gs:
        name = g["id"]
        require(isinstance(name, str) and name not in names, "Unique group ID")
        names.append(name)
        for r in items(g["options"], "section options", 100, 1):
            require(isinstance(r["id"], str) and (name, r["id"]) not in ids, "Unique option ID within group")
            cap = {k: num(v, "capacity", 1e-12, 1e18) for k, v in r["capacity"].items()}
            require(cap, "Capacity fields required")
            opts.append((name, r["id"], num(r["cost"], "cost", 0, 1e15), num(r["mass"], "mass", 0, 1e15), cap))
            ids.append((name, r["id"]))
    require(len(opts) <= 2000, "Option total limit")
    n = len(opts)
    feasible = np.ones(n)
    worst = np.zeros(n)
    for s in sc:
        require(set(s["demands"]) == set(names), "Each scenario must specify all groups")
        for i, (g, _, _, _, cap) in enumerate(opts):
            act = s["demands"][g]
            require(set(act) == set(cap), "Scenario and capacity action keys must agree")
            ratio = sum(abs(num(v, "demand", -1e18, 1e18)) / cap[k] for k, v in act.items())
            worst[i] = max(worst[i], ratio)
            if ratio > 1:
                feasible[i] = 0
    mat = []
    lo = []
    hi = []
    for name in names:
        vec = np.array([g == name for g, *_ in opts], float)
        require(np.any(vec * feasible), "No feasible section for " + name)
        mat.append(vec)
        lo.append(1)
        hi.append(1)
    if budget is not None:
        mat.append([r[2] for r in opts])
        lo.append(0)
        hi.append(num(budget, "cost budget", 0, 1e18))
    for key, value in (inventory or {}).items():
        mat.append([r[1] == key for r in opts])
        lo.append(0)
        hi.append(num(value, "maximum quantity", 0, 100))
    r = milp(
        np.array([x[3] for x in opts]),
        integrality=np.ones(n),
        bounds=Bounds(np.zeros(n), feasible),
        constraints=LinearConstraint(np.array(mat), lo, hi),
        options={"time_limit": 15},
    )
    require(r.x is not None and r.success, "No proven optimal feasible selection within solve budget")
    selected = [
        {"group": g, "option": k, "mass_kg": m, "cost": c, "worst_linear_interaction": worst[i]}
        for i, (g, k, c, m, _) in enumerate(opts)
        if r.x[i] > 0.5
    ]
    return plain(
        {
            "selected": selected,
            "total_mass_kg": sum(x["mass_kg"] for x in selected),
            "total_cost": sum(x["cost"] for x in selected),
            "scenarios": len(sc),
            "scope": "Exactly one option per member group, scenario demand and supplied resistance interaction, cost/inventory constraints. Reanalysis of stiffness and load redistribution required.",
        }
    )
