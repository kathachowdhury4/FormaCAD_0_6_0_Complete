"""Finite-resource production planning and manufacturing economics.

Time is expressed in hours, cost in caller-defined currency units. Results
are planning proposals with independently recomputed feasibility checks.
"""

from __future__ import annotations
from itertools import combinations
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint, linprog
from scipy.sparse import coo_matrix
from .core import require, number


def job_shop(jobs, machine_calendars=None, time_limit_s=30):
    """Disjunctive MILP for fixed routing, release dates and machine downtimes.

    Each operation is nonpreemptive. Pairwise ordering binaries impose
    resource exclusivity, and downtime intervals use additional disjunctions.
    """
    require(isinstance(jobs, list) and 1 <= len(jobs) <= 40, "Job count")
    operations = []
    chains = []
    ids = set()
    deadlines = {}
    for j in jobs:
        jid = j["id"]
        require(isinstance(jid, str) and len(jid) <= 80 and jid not in ids, "Duplicate or invalid job ID")
        ids.add(jid)
        ops = j["operations"]
        require(isinstance(ops, list) and 1 <= len(ops) <= 30, "Routing length")
        chain = []
        release = number(j.get("release_h", 0), "release", 0, 1e6)
        if "deadline_h" in j:
            deadlines[jid] = number(j["deadline_h"], "deadline", release, 1e6)
        for k, o in enumerate(ops):
            machine = o["machine"]
            require(isinstance(machine, str) and 0 < len(machine) <= 80, "Machine ID")
            duration = number(o["duration_h"], "duration", 1e-6, 1e5)
            chain.append(len(operations))
            operations.append((jid, k, machine, duration, release))
        chains.append(chain)
    n = len(operations)
    require(n <= 150, "Operation budget")
    calendars = {}
    for m, intervals in (machine_calendars or {}).items():
        require(isinstance(intervals, list) and len(intervals) <= 40, "Downtime budget")
        calendars[m] = []
        for a, b in intervals:
            a = number(a, "downtime start", 0, 1e6)
            b = number(b, "downtime end", a, 1e6)
            if b > a:
                calendars[m].append((a, b))
    horizon = max([o[4] for o in operations] + [b for ints in calendars.values() for _, b in ints]) + sum(
        o[3] for o in operations
    )
    lower = [o[4] for o in operations] + [0.0]
    upper = [horizon - o[3] for o in operations] + [horizon]
    cost = [0.0] * n + [1.0]
    integral = [0] * (n + 1)
    lhs = []
    rhs = []
    ridx = []
    cidx = []
    values = []

    def row(coef, lo=-np.inf, hi=np.inf):
        r = len(lhs)
        lhs.append(lo)
        rhs.append(hi)
        for c, v in coef.items():
            ridx.append(r)
            cidx.append(c)
            values.append(v)

    def binary():
        i = len(lower)
        lower.append(0)
        upper.append(1)
        cost.append(0)
        integral.append(1)
        return i

    for chain in chains:
        for a, b in zip(chain, chain[1:]):
            row({b: 1, a: -1}, lo=operations[a][3])
        end = chain[-1]
        j = operations[end][0]
        row({n: 1, end: -1}, lo=operations[end][3])
        if j in deadlines:
            row({end: 1}, hi=deadlines[j] - operations[end][3])
    for a, b in combinations(range(n), 2):
        if operations[a][2] != operations[b][2]:
            continue
        z = binary()
        # z=1: a before b; z=0: b before a.
        row({a: 1, b: -1, z: horizon}, hi=horizon - operations[a][3])
        row({b: 1, a: -1, z: -horizon}, hi=-operations[b][3])
    for i, (_, _, m, d, _) in enumerate(operations):
        for a, b in calendars.get(m, []):
            z = binary()
            row({i: 1, z: -horizon}, hi=a - d)
            row({i: 1, z: -horizon}, lo=b - horizon)
    require(len(cost) <= 15000, "MILP variable budget")
    matrix = coo_matrix((values, (ridx, cidx)), shape=(len(lhs), len(cost))).tocsr()
    res = milp(
        np.asarray(cost),
        integrality=np.asarray(integral),
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix, lhs, rhs),
        options={"time_limit": number(time_limit_s, "time limit", 0.1, 120)},
    )
    if res.x is None:
        return {
            "status": "infeasible" if res.status == 2 else "no_incumbent",
            "feasible": False,
            "solver_status": int(res.status),
            "message": str(res.message),
        }
    starts = res.x[:n]
    ends = starts + np.array([o[3] for o in operations])
    tol = 1e-6
    issues = []
    for chain in chains:
        for a, b in zip(chain, chain[1:]):
            if ends[a] > starts[b] + tol:
                issues.append("routing precedence")
        j = operations[chain[-1]][0]
        if j in deadlines and ends[chain[-1]] > deadlines[j] + tol:
            issues.append("job deadline")
    for a, b in combinations(range(n), 2):
        if operations[a][2] == operations[b][2] and min(ends[a], ends[b]) - max(starts[a], starts[b]) > tol:
            issues.append("machine overlap")
    for i, (_, _, m, _, release) in enumerate(operations):
        if starts[i] < release - tol:
            issues.append("release date")
        for a, b in calendars.get(m, []):
            if min(ends[i], b) - max(starts[i], a) > tol:
                issues.append("machine downtime")
    result = [
        {"job": j, "operation": k, "machine": m, "start_h": float(starts[i]), "end_h": float(ends[i])}
        for i, (j, k, m, _, _) in enumerate(operations)
    ]
    return {
        "status": "optimal" if res.status == 0 and not issues else "incumbent",
        "feasible": not issues,
        "makespan_h": float(max(ends)),
        "operations": result,
        "violations": issues,
        "mip_gap": float(res.mip_gap) if getattr(res, "mip_gap", None) is not None else None,
        "qualified": False,
    }


def material_blend(materials, requirements, total_mass, integer_batches=False):
    """Cost-minimum blend under linear concentration and availability bounds.

    The calculation does not assume chemical compatibility, phase equilibrium,
    non-ideal mixing, or that a proposed mixture is safe for manufacture.
    """
    require(isinstance(materials, list) and 1 <= len(materials) <= 200, "Material count")
    require(isinstance(requirements, dict) and 1 <= len(requirements) <= 100, "Composition constraints")
    mass = number(total_mass, "total mass", 0.001, 1e9)
    n = len(materials)
    prices = [number(m["cost_per_kg"], "cost", 0, 1e9) for m in materials]
    available = [number(m.get("available_kg", mass), "availability", 0, 1e9) for m in materials]
    ub = []
    rhs = []
    composition = {}
    for name, bounds in requirements.items():
        lo, hi = bounds
        lo = number(lo, "fraction minimum", 0, 1)
        hi = number(hi, "fraction maximum", lo, 1)
        fractions = np.asarray([number(m["fractions"].get(name, 0), name, 0, 1) for m in materials])
        composition[name] = (fractions, lo, hi)
        ub.extend([fractions, -fractions])
        rhs.extend([hi * mass, -lo * mass])
    for m in materials:
        require(
            sum(number(x, "fraction", 0, 1) for x in m["fractions"].values()) <= 1 + 1e-8, "Mass fractions exceed unity"
        )
    if integer_batches:
        batch = np.array([number(m["batch_kg"], "batch mass", 0.001, 1e9) for m in materials])
        a = np.vstack([np.asarray(ub) * batch, batch])
        result = milp(
            np.array(prices) * batch,
            integrality=np.ones(n),
            bounds=Bounds(np.zeros(n), np.floor(np.array(available) / batch)),
            constraints=LinearConstraint(a, [-np.inf] * len(rhs) + [mass], rhs + [mass]),
            options={"time_limit": 20},
        )
        x = None if result.x is None else result.x * batch
    else:
        result = linprog(
            prices,
            A_ub=ub,
            b_ub=rhs,
            A_eq=[np.ones(n)],
            b_eq=[mass],
            bounds=list(zip(np.zeros(n), available)),
            method="highs",
        )
        x = result.x
    if x is None:
        return {"feasible": False, "status": str(result.message)}
    comp = {key: float(f @ x / mass) for key, (f, _, _) in composition.items()}
    feasible = (
        abs(sum(x) - mass) <= 1e-6 * max(1, mass)
        and np.all(x >= -1e-7)
        and np.all(x <= np.array(available) + 1e-7)
        and all(lo - 1e-8 <= comp[key] <= hi + 1e-8 for key, (_, lo, hi) in composition.items())
    )
    return {
        "feasible": bool(feasible),
        "optimal": result.status == 0,
        "blend": [{"material": m["id"], "mass_kg": float(v)} for m, v in zip(materials, x)],
        "composition": comp,
        "cost": float(np.array(prices) @ x),
        "qualified": False,
    }
