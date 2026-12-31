"""Time history, moving loads, buckling, diagrams and foundations for whole models."""

from __future__ import annotations

import numpy as np

from kernels.structures.engine import plain
from kernels.structures.pro_concrete import isolated_footing
from kernels.structures.pro_solver import COMP, ProAnalysis, run_analysis
from kernels.structures.schema import ModelError, integer, items, num, obj, require, vector


def seismic_time_history(
    model: dict,
    acceleration_m_s2: list,
    dt: float,
    direction: list,
    modes: int = 12,
    damping: float = 0.05,
    mass_source: list | None = None,
    probe: str | None = None,
) -> dict:
    """Modal superposition for ground acceleration with exact piecewise-linear steps."""
    ag = np.array(vector(acceleration_m_s2, len(acceleration_m_s2), "ground acceleration", -100, 100))
    h, z = num(dt, "time step", 1e-5, 1), num(damping, "damping", 0, 0.5)
    require(2 <= len(ag) <= 40000, "Ground motion needs 2 to 40000 samples")
    A = ProAnalysis(model)
    m = A.m
    q = A.modal(integer(modes, "modes", 1, 200), mass_source)
    r = np.array(vector(direction, 3, "direction", -1, 1))
    r = r / np.linalg.norm(r)
    g = r @ q["gamma"]
    w = q["w"]
    wd = w * np.sqrt(1 - z * z)
    e, s, c = np.exp(-z * w * h), np.sin(wd * h), np.cos(wd * h)
    # Nigam-Jennings recurrence for u'' + 2zw u' + w2 u = -ag
    y = np.zeros((len(ag), len(w)))
    v = np.zeros(len(w))
    u = np.zeros(len(w))
    for i in range(len(ag) - 1):
        p0, dp = -ag[i], -(ag[i + 1] - ag[i]) / h
        a1 = dp / w**2
        a0 = (p0 - 2 * z * w * a1) / w**2
        b0 = u - a0
        b1 = (v - a1 + z * w * b0) / wd
        u1 = e * (b0 * c + b1 * s) + a0 + a1 * h
        v = e * ((-z * w * b0 + wd * b1) * c + (-z * w * b1 - wd * b0) * s) + a1
        u = u1
        y[i + 1] = u
    Y = y * g
    Vb = -(Y * w**2) @ g
    top = m.ids.index(probe) if probe in m.ix else int(np.argmax(m.X[:, m.up]))
    ax = int(np.argmax(np.abs(r)))
    tip = Y @ q["P"][6 * top + ax]
    hi = np.full(6 * m.n, -np.inf)
    lo = -hi
    for a in range(0, len(Y), 256):
        U = Y[a : a + 256] @ q["P"].T
        hi, lo = np.maximum(hi, U.max(0)), np.minimum(lo, U.min(0))
    step = max(1, len(Y) // 1000)
    pk = np.abs(np.where(np.abs(hi) > np.abs(lo), hi, lo)).reshape(-1, 6)
    f = float((r * r) @ q["effective"].sum(1))
    return plain(
        {
            "periods_s": 2 * np.pi / w,
            "mass_fraction_captured": f,
            "enough_modes": f >= 0.9,
            "peak_base_shear_N": np.abs(Vb).max(),
            "peak_displacement_m": pk[:, :3].max(),
            "probe_node": m.ids[top],
            "peak_probe_m": np.abs(tip).max(),
            "history": {
                "time_s": np.arange(len(Y))[::step] * h,
                "probe_m": tip[::step],
                "base_shear_N": Vb[::step],
            },
            "samples_shown_every": step,
            "scope": "Linear modal superposition relative to the ground",
        }
    )


def moving_load(model: dict, vehicle: dict) -> dict:
    """Generate one case per vehicle position along a chain of members."""
    p = obj(vehicle, ("members", "axles", "step_m", "prefix", "impact"), ("members", "axles", "step_m"), "vehicle")
    A = ProAnalysis(model)
    m = A.m
    path = [m.mix[k] for k in items(p["members"], "path members", 5000, 1) if k in m.mix]
    require(len(path) == len(p["members"]), "Unknown member on the path")
    seg, s = [], 0.0
    prev = None
    for e in path:
        a, b = m.conn[e]
        if prev is None:
            nxt = set(m.conn[path[1]]) if len(path) > 1 else {b}
            fwd = b in nxt
        else:
            require(prev in (a, b), "Path members must be connected in order")
            fwd = a == prev
        prev = b if fwd else a
        seg.append((s, s + m.L[e], e, fwd))
        s += m.L[e]
    ax = np.array([vector(q, 2, "axle [load, offset]") for q in items(p["axles"], "axles", 50, 1)])
    step, imp = num(p["step_m"], "step", 1e-3, 1e3), num(p.get("impact", 1.0), "impact factor", 0.5, 3)
    length = float(np.ptp(ax[:, 1]))
    pos = np.arange(0, s + length + 1e-9, step)
    require(len(pos) + len(m.cids) <= 200, "Too many positions; increase the step")
    cases = []
    pre = p.get("prefix", "MV")
    for k, x in enumerate(pos):
        pt = []
        for P, o in ax:
            y = x - (o - ax[:, 1].min())
            q = next((g for g in seg if g[0] - 1e-9 <= y <= g[1] + 1e-9), None)
            if q is not None:
                t = float(np.clip((y - q[0]) / (q[1] - q[0]), 0, 1))
                f = [0.0] * 6
                f[m.up] = float(-abs(P) * imp)
                pt.append({"member": m.mids[q[2]], "t": t if q[3] else 1 - t, "f": f})
        if pt:
            cases.append({"id": f"{pre}{k + 1}", "point": pt})
    return plain(
        {
            "model": {**model, "cases": [*model["cases"], *cases]},
            "cases": [c["id"] for c in cases],
            "path_length_m": s,
        }
    )


def critical_loads(model: dict, combination: str, modes: int = 3) -> dict:
    """Elastic critical load factors for one case or combination."""
    A = ProAnalysis(model)
    require(combination in A.m.cases or combination in A.m.combos, "Unknown combination")
    v = A.buckling(combination, modes)
    return plain(
        {
            "combination": combination,
            "critical_factors": v,
            "note": (
                "Below 10, include second-order effects in the analysis"
                if v and v[0] < 10
                else "Second-order effects are small"
                if v
                else "No compression buckling mode for this load"
            ),
            "scope": "Frame members only; plate buckling is not included",
        }
    )


def member_diagrams(model: dict, case: str, component: str = "My", options: dict | None = None) -> dict:
    """Station values of one action for drawing force diagrams on the model."""
    require(component in COMP, "Component must be one of " + ", ".join(COMP))
    o = {**(options or {}), "cases": [case]}
    A, res, _, _ = run_analysis(model, o)
    k = COMP.index(component)
    r = max(res, key=lambda q: float(np.abs(q["S"][:, :, k]).max()))
    ax = 1 if component in ("Vy", "Mz") else 2
    return plain(
        {
            "case": r["id"],
            "component": component,
            "max_abs": np.abs(r["S"][:, :, k]).max(),
            "members": [
                {
                    "member": q,
                    "t": A.m.xs[e],
                    "values": np.round(r["S"][e, :, k].astype(float), 3),
                    "axis": A.m.E[e, ax],
                }
                for e, q in enumerate(A.m.mids)
            ],
        }
    )


FT = (
    "bearing_Pa",
    "fck_Pa",
    "fy_Pa",
    "code",
    "load_factor",
    "combinations",
    "cover_m",
    "friction",
    "aspect",
    "allow_uplift",
    "soil_cover_Pa",
)


def model_footings(model: dict, footing: dict) -> dict:
    """Isolated footings under every support from service reactions."""
    p = obj(footing, FT, ("bearing_Pa", "fck_Pa", "fy_Pa"), "footing data")
    A = ProAnalysis(model)
    m = A.m
    require(A.linear_ok(False), "Footing reactions need a model without one-way members")
    names = p.get("combinations") or list(m.combos or m.cases)
    F = []
    for k in items(names, "service combinations", 500, 1):
        require(k in m.cases or k in m.combos, f"Unknown combination {k}")
        f = m.combos.get(k) or {k: 1.0}
        c = {m.cids.index(q): v for q, v in f.items()}
        U, L = sum(v * A.U[:, q] for q, v in c.items()), sum(v * m.F[:, q] for q, v in c.items())
        F.append(A.reactions(U, L))
    R = np.stack(F)
    a, b = (k for k in range(3) if k != m.up)
    sg = 1.0 if m.up == 2 else -1.0
    kw = {k: v for k, v in p.items() if k not in ("bearing_Pa", "fck_Pa", "fy_Pa", "combinations")}
    out = []
    tot = 0.0
    for i in np.flatnonzero(m.fix[:, m.up]):
        e = next((e for e in np.flatnonzero((m.conn == i).any(1)) if abs(m.E[e, 0, m.up]) > 0.7), None)
        s = m.secs[m.msec[e]] if e is not None else {}
        cb, ch = s.get("b", 0.3), s.get("h", 0.3)
        if s and s.get("shape") != "RECT":  # steel column on a base plate
            cb, ch = cb + 0.2, ch + 0.2
        L = [
            [
                float(r[i, m.up]),
                float(sg * r[i, 3 + a]),
                float(sg * r[i, 3 + b]),
                float(r[i, a]),
                float(r[i, b]),
            ]
            for r in R
        ]
        up = [names[k] for k, q in enumerate(L) if q[0] <= 0]
        row = {
            "node": m.ids[i],
            "column_m": [max(cb, 0.1), max(ch, 0.1)],
            "max_axial_N": max(q[0] for q in L),
        }
        if up:
            out.append(
                {
                    **row,
                    "status": "FAIL",
                    "reason": "Uplift in " + ", ".join(up[:4]) + "; needs anchors or a heavier base",
                }
            )
            continue
        try:
            r = isolated_footing(max(cb, 0.1), max(ch, 0.1), L, p["bearing_Pa"], p["fck_Pa"], p["fy_Pa"], **kw)
            r.pop("notice")
            tot += r["concrete_m3"]
            out.append({**row, **r})
        except ModelError as ex:
            out.append({**row, "status": "FAIL", "reason": str(ex)})
    require(out, "No vertical supports found")
    return plain(
        {
            "footings": out,
            "failures": sum(r["status"] == "FAIL" for r in out),
            "concrete_m3": tot,
            "scope": "Separate pads; overlap between neighbouring pads is not checked",
        }
    )
