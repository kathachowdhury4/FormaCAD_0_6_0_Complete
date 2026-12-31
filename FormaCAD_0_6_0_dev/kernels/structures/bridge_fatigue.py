"""Moving-load end-action fatigue history and rainflow counting."""

import typing as _sl_typing

import numpy as np
from kernels.structures.engine import System, plain
from kernels.structures.advanced_frame import shapes
from kernels.structures.second_order import get_case
from kernels.structures.schema import require, num, integer, vector, items


def rainflow_ranges(series: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    require(isinstance(series, list) and 2 <= len(series) <= 50000, "Stress history bound")
    data = vector(series, len(series), "stress")
    vals = [data[0]]
    for a in data[1:]:
        if a != vals[-1]:
            vals.append(a)
    rev = [vals[0]]
    for a, b, c in zip(vals, vals[1:], vals[2:], strict=False):
        if (b - a) * (c - b) < 0:
            rev.append(b)
    if len(vals) > 1:
        rev.append(vals[-1])
    stack = []
    out = []
    for a in rev:
        stack.append(a)
        while len(stack) >= 3:
            first = abs(stack[-2] - stack[-3])
            last = abs(stack[-1] - stack[-2])
            if last < first:
                break
            out.append(
                {
                    "range": first,
                    "mean": (stack[-2] + stack[-3]) / 2,
                    "count": 0.5 if len(stack) == 3 else 1.0,
                }
            )
            if len(stack) == 3:
                stack.pop(0)
            else:
                stack[-3:-1] = []
    for a, b in zip(stack, stack[1:], strict=False):
        out.append({"range": abs(b - a), "mean": (a + b) / 2, "count": 0.5})
    return {"reversals": rev, "cycles": out}


def bridge_fatigue(
    model: "_sl_typing.Any",
    path: "_sl_typing.Any",
    axles: "_sl_typing.Any",
    positions: "_sl_typing.Any",
    monitor_member: "_sl_typing.Any",
    monitor_end: "int",
    stress_coefficients: "_sl_typing.Any",
    reference_stress: "float | int",
    reference_cycles: "float | int",
    slope: "float | int",
    passes: "float | int" = 1.0,
    base_case: "_sl_typing.Any" = None,
) -> "_sl_typing.Any":
    sy = System(model)
    require(
        isinstance(path, list)
        and 1 <= len(path) <= 100
        and len(set(path)) == len(path)
        and all(k in sy.el and sy.el[k].kind == "frame" for k in path),
        "Connected frame path",
    )
    es = [sy.el[k] for k in path]
    if len(es) > 1:
        common = {es[0].i, es[0].j} & {es[1].i, es[1].j}
        require(len(common) == 1, "Disconnected path")
        cur = next(iter({es[0].i, es[0].j} - common))
    else:
        cur = es[0].i
    orientation = []
    for e in es:
        require(cur in (e.i, e.j), "Discontinuous path")
        orientation.append(e.i == cur)
        cur = e.j if e.i == cur else e.i
    edges = np.r_[0, np.cumsum([e.L for e in es])]
    require(monitor_member in sy.el, "Unknown monitor member")
    e0 = sy.el[monitor_member]
    end = integer(monitor_end, "monitor end", 0, 1)
    coef = np.array(vector(stress_coefficients, 6, "linear end-force to stress coefficients"))
    S = num(reference_stress, "reference stress", 1, 1e12)
    N = num(reference_cycles, "reference cycles", 1, 1e15)
    p = num(slope, "S-N slope", 0.1, 30)
    repeat = num(passes, "pass repetitions", 0, 1e12)
    ax = [
        (num(a["offset_m"], "offset", 0, 1e5), np.array(vector(a["f"], 6, "axle load")))
        for a in items(axles, "axles", 40, 1)
    ]
    require(isinstance(positions, list) and 2 <= len(positions) <= 2000, "Position history required")
    ps = vector(positions, len(positions), "positions", -1e6, 1e6)
    require(np.all(np.diff(ps) > 0), "Ordered vehicle positions")
    F0, fe, _ = (
        get_case(sy, base_case)
        if base_case is not None
        else (np.zeros(len(sy.K)), [np.zeros(12) for _ in sy.elements], None)
    )
    base = (
        fe[next(i for i, e in enumerate(sy.elements) if e.id == monitor_member)]
        if base_case is not None
        else np.zeros(12)
    )
    rows = []
    for pos in ps:
        F = F0.copy()
        q0 = base.copy()
        for off, f in ax:
            x = pos - off
            if x < 0 or x > edges[-1]:
                continue
            i = min(len(es) - 1, int(np.searchsorted(edges, x, side="right") - 1))
            e = es[i]
            t = (x - edges[i]) / e.L
            t = t if orientation[i] else 1 - t
            q = shapes(t, e.L).T @ (e.T[:6, :6] @ f)
            F[e.dofs] += e.T.T @ q
            if e.id == monitor_member:
                q0 += q
        u, _ = sy.solve_vector(F)
        action = (e0.k @ (e0.T @ u[e0.dofs]) - q0)[end * 6 : end * 6 + 6]
        rows.append({"position_m": pos, "local_end_actions": action, "stress_pa": float(coef @ action)})
    rf = rainflow_ranges([r["stress_pa"] for r in rows])
    damage = 0.0
    for c in rf["cycles"]:
        c["miner_damage_per_pass"] = c["count"] * (c["range"] / S) ** p / N
        damage += c["miner_damage_per_pass"]
    require(np.isfinite(damage * repeat), "Fatigue damage overflow")
    return plain(
        {
            "monitor_member": monitor_member,
            "monitor_end": end,
            "rows": rows,
            "minimum": min(rows, key=lambda r: r["stress_pa"]),
            "maximum": max(rows, key=lambda r: r["stress_pa"]),
            "rainflow": rf,
            "miner_damage": damage * repeat,
            "damage_per_pass": damage,
            "scope": "Quasi-static elastic moving axle end-action stress history with explicit stress coefficients, rainflow ranges and user-supplied single-slope S-N law. No impact, dynamic train interaction, mean-stress correction, weld class or code acceptance.",
        }
    )
