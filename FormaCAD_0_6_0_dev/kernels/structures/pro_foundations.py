"""Combined footings, rafts on soil springs, piles and pile caps."""

from __future__ import annotations

import math

import numpy as np

from kernels.structures.engine import plain
from kernels.structures.pro_concrete import NOTICE, _bar, _code, slab_strip, tau_c, wood_armer
from kernels.structures.pro_mesh import mesh_panels
from kernels.structures.pro_solver import ProAnalysis
from kernels.structures.schema import integer, items, num, obj, require


def punching(
    V_N: float, bx: float, by: float, d: float, fc: float, code: str, sides: int = 4, rho: float = 0.005
) -> float:
    """Punching utilisation of a rectangular column; ``sides`` counts faces inside the slab."""
    f = fc / 1e6
    bc = min(bx, by) / max(bx, by)
    if code == "EC2":
        u = 2 * (bx + by) * sides / 4 + 4 * math.pi * d * sides / 4
        k = min(2.0, 1 + math.sqrt(0.2 / d))
        v = max(0.12 * k * (100 * rho * f) ** (1 / 3), 0.035 * k**1.5 * math.sqrt(f)) * 1e6
        return 1.15 * V_N / (u * d) / v
    u = 2 * (bx + by + 2 * d) * sides / 4
    if code == "IS456":
        return V_N / (u * d) / (min(1.0, 0.5 + bc) * 0.25e6 * math.sqrt(f))
    ls = min(1.0, math.sqrt(2 / (1 + d / 0.254)))
    a = {4: 40, 3: 30, 2: 20}.get(sides, 20)
    return V_N / (u * d) / (0.75e6 * min(0.33, 0.17 * (1 + 2 * bc), 0.083 * (2 + a * d / u)) * ls * math.sqrt(f))


def combined_footing(
    columns: list,
    bearing_Pa: float,
    fck_Pa: float,
    fy_Pa: float,
    code: str = "IS456",
    load_factor: float = 1.5,
    cover_m: float = 0.05,
    left_limit_m: float | None = None,
    unit_weight: float = 25000.0,
) -> dict:
    """Rectangular strip footing under two or more columns ``[x, N_service, b, h]`` in one line."""
    _code(code)
    C = np.array([[num(v, "column data") for v in r] for r in items(columns, "columns", 20, 2)], float)
    require(C.shape[1] == 4 and np.all(C[:, 1:] > 0), "Columns are [x, N, b, h] with positive load and size")
    C = C[np.argsort(C[:, 0])]
    q0, fc, fy, LF = (
        num(bearing_Pa, "bearing", 1e4, 1e7),
        num(fck_Pa, "fck", 1e7, 1e8),
        num(fy_Pa, "fy", 2e8, 7e8),
        num(load_factor, "load factor", 1, 2),
    )
    x, N = C[:, 0], C[:, 1]
    xc = float(x @ N / N.sum())
    e0, e1 = x[0] - C[0, 2] / 2, x[-1] + C[-1, 2] / 2
    left = min(e0, xc - (e1 - xc)) - 0.15 if left_limit_m is None else num(left_limit_m, "left limit", -1e6, 1e6)
    require(left <= e0 + 1e-9, "Left limit cuts the first column")
    L = 2 * (xc - left)  # centroid under the resultant gives uniform pressure
    require(
        left + L >= e1 - 1e-9,
        "With this left limit the footing cannot be concentric; use a trapezoidal pad or a raft",
    )
    L = math.ceil(L / 0.05 - 1e-9) * 0.05
    D = 0.45
    for _ in range(80):
        net = q0 - D * unit_weight
        require(net > 0, "Footing weight alone exceeds the bearing capacity")
        B = max(math.ceil(N.sum() / net / L / 0.05 - 1e-9) * 0.05, C[:, 3].max() + 0.2)
        w = LF * N.sum() / L
        s = np.linspace(0, L, 2001)
        V, M = w * s, w * s * s / 2
        for xi, n in zip(x - left, LF * N, strict=True):
            V, M = V - n * (s > xi), M - n * np.maximum(s - xi, 0)
        d = D - cover_m - 0.016
        face = np.zeros_like(s, bool)
        clear = np.ones_like(s, bool)
        for xi, b in zip(x - left, C[:, 2], strict=True):
            face |= np.abs(s - xi) < b / 2
            clear &= np.abs(s - xi) > b / 2 + d
        hog, sag = (
            float(max(-M[~face].min(), 0)),
            float(max(M[~face].max(), 0)),
        )  # hog: tension at the top between columns
        Vd = float(np.abs(V[clear]).max()) if clear.any() else 0.0
        top, bot = slab_strip(D, cover_m, hog / B, fc, fy, code), slab_strip(D, cover_m, sag / B, fc, fy, code)
        qu = w / B
        trans = []
        for n, b, h in zip(LF * N, C[:, 2], C[:, 3], strict=True):
            band = min(b + 1.5 * d, L)
            trans.append(slab_strip(D, cover_m + 0.02, n / B * ((B - h) / 2) ** 2 / 2 / band, fc, fy, code))
        pt = (
            100
            * min(
                (_bar(k["diameter_mm"]) / k["spacing_m"] for k in (top, bot) if k.get("spacing_m")),
                default=0.0015,
            )
            / d
        )
        if code == "IS456":
            r1 = Vd / (B * d) / tau_c(pt, fc)
        else:
            r1 = (
                Vd / (B * d) / (0.75e6 * 0.17 * math.sqrt(fc / 1e6) * min(1.0, math.sqrt(2 / (1 + d / 0.254))))
                if code == "ACI318"
                else Vd
                / (B * d)
                / (
                    max(
                        0.12 * min(2, 1 + math.sqrt(0.2 / d)) * (pt * fc / 1e6) ** (1 / 3),
                        0.035 * min(2, 1 + math.sqrt(0.2 / d)) ** 1.5 * math.sqrt(fc / 1e6),
                    )
                    * 1e6
                )
            )
        r2 = 0.0
        for xi, n, b, h in zip(x - left, LF * N, C[:, 2], C[:, 3], strict=True):
            sides = 4 - int(xi - b / 2 < d / 2) - int(L - xi - b / 2 < d / 2)
            r2 = max(r2, punching(max(n - qu * (b + d) * (h + d), 0), b, h, d, fc, code, sides, pt / 100))
        ok = r1 <= 1 and r2 <= 1 and all(k["status"] == "PASS" for k in (top, bot, *trans))
        if ok:
            break
        D = round(D + 0.05, 3)
    require(ok, "No footing depth up to 4.4 m works")
    return plain(
        {
            "code": code,
            "left_m": left,
            "L_m": L,
            "B_m": B,
            "depth_m": D,
            "pressure_Pa": N.sum() / (B * L) + D * unit_weight,
            "bearing_utilization": (N.sum() / (B * L) + D * unit_weight) / q0,
            "eccentricity_m": left + L / 2 - xc,
            "top_moment_Nm": hog,
            "bottom_moment_Nm": sag,
            "shear_utilization": r1,
            "punching_utilization": r2,
            "top_bars": top,
            "bottom_bars": bot,
            "transverse_bars": trans,
            "concrete_m3": B * L * D,
            "status": "PASS",
            "notice": NOTICE,
        }
    )


RAFT = (
    "thickness_m",
    "subgrade_N_m3",
    "overhang_m",
    "mesh_m",
    "bearing_Pa",
    "fck_Pa",
    "fy_Pa",
    "code",
    "strength",
    "service",
    "cover_m",
    "material",
)


def raft_model(model: dict, raft: dict) -> dict:
    """Add a meshed raft on Winkler springs under all column bases of a model."""
    p = obj(raft, RAFT, ("thickness_m", "subgrade_N_m3"), "raft data")
    A = ProAnalysis(model)
    m = A.m
    up = m.up
    base = np.flatnonzero(m.fix[:, up])
    require(len(base) >= 3 and np.ptp(m.X[base, up]) < 1e-3, "Raft needs at least three supports at one level")
    a, b = (k for k in range(3) if k != up)
    o = num(p.get("overhang_m", 0.6), "overhang", 0, 10)
    lo, hi = m.X[base].min(0), m.X[base].max(0)
    corners = []
    for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
        q = np.zeros(3)
        q[a], q[b], q[up] = (hi[a] + o if u else lo[a] - o), (hi[b] + o if v else lo[b] - o), lo[up]
        corners.append(q.tolist())
    if up == 1:
        corners = corners[::-1]  # keep the plate normal upwards
    mats = list(model["materials"])
    mat = p.get("material")
    if mat is None:
        fc = num(p.get("fck_Pa", 25e6), "fck", 1e7, 1e8)
        mat = "RAFT-M"
        mats.append({"id": mat, "E": 5000e6 * math.sqrt(fc / 1e6), "nu": 0.2, "rho": 2500})
    ids = {m.ids[i] for i in base}
    free = {
        **model,
        "materials": mats,
        "nodes": [{**n, "fix": [False] * 6} if n["id"] in ids else n for n in model["nodes"]],
    }
    free.setdefault("cases", model["cases"])
    # Validate connectivity only after springs exist: mesh on a temporarily restrained copy.
    held = {**free, "nodes": [{**n, "fix": [True] * 6} if n["id"] in ids else n for n in free["nodes"]]}
    r = mesh_panels(
        held,
        [
            {
                "id": "RAFT",
                "corners": corners,
                "thickness": num(p["thickness_m"], "raft thickness", 0.1, 10),
                "material": mat,
                "kind": "raft",
            }
        ],
        num(p.get("mesh_m", 0.75), "mesh size", 0.1, 5),
    )
    ks = num(p["subgrade_N_m3"], "subgrade modulus", 1e5, 1e10)
    g = r["model"]
    tri: dict = {}
    pos = {n["id"]: np.array(n["xyz"]) for n in g["nodes"]}
    for q in g["plates"]:
        if not q["id"].startswith("RAFT-"):
            continue
        X = np.array([pos[k] for k in q["nodes"]])
        area = 0.5 * np.linalg.norm(np.cross(X[2] - X[0], X[3] - X[1])) / 4
        for k in q["nodes"]:
            tri[k] = tri.get(k, 0) + area
    nodes = []
    for n in g["nodes"]:
        if n["id"] in tri:
            s = [0.0] * 6
            s[up] = float(ks * tri[n["id"]])
            s[a] = s[b] = float(0.3 * ks * tri[n["id"]])  # friction and side soil hold the raft in plan
            n = {**n, "fix": [False] * 6, "spring": s}
        nodes.append(n)
    return {
        "model": {**g, "nodes": nodes},
        "plates": r["plates"],
        "tributary_m2": tri,
        "size_m": [hi[a] - lo[a] + 2 * o, hi[b] - lo[b] + 2 * o],
    }


def raft_design(model: dict, raft: dict) -> dict:
    """Analyse structure and raft together, then check pressure, punching and bars."""
    p = obj(raft, RAFT, ("thickness_m", "subgrade_N_m3", "bearing_Pa", "fck_Pa", "fy_Pa"), "raft data")
    code = _code(p.get("code", "IS456"))
    g = raft_model(model, raft)
    A = ProAnalysis(g["model"])
    m = A.m
    fc, fy, t = p["fck_Pa"], p["fy_Pa"], p["thickness_m"]
    cv = p.get("cover_m", 0.05)
    dz = model.get("design") or {}
    allc = list(m.combos or m.cases)
    stg, svc = p.get("strength") or dz.get("strength") or allc, p.get("service") or dz.get("service") or allc
    tri = g["tributary_m2"]
    idx = np.array([m.ix[k] for k in tri])
    k_ = m.spring[idx, m.up] / np.array(list(tri.values()))
    pmax, pmin, wmax = -np.inf, np.inf, 0.0
    for c in svc:
        u = A.combine(c)[0]["U"].reshape(-1, 6)[idx, m.up]
        q = -u * k_
        pmax, pmin, wmax = max(pmax, float(q.max())), min(pmin, float(q.min())), max(wmax, float(-u.min()))
    raft_ids = np.array([i for i, k in enumerate(m.pids) if k.startswith("RAFT-")])
    env = {"bottom_x": 0.0, "bottom_y": 0.0, "top_x": 0.0, "top_y": 0.0}
    base = [m.ix[n["id"]] for n in model["nodes"] if n.get("fix", [False] * 6)[m.up]]
    cols = {i: 0.0 for i in base}
    centre = np.array([m.X[m.pnodes[i]].mean(0) for i in raft_ids])
    size = {}
    for i in base:
        e = next((e for e in np.flatnonzero((m.conn == i).any(1)) if abs(m.E[e, 0, m.up]) > 0.7), None)
        s = m.secs[m.msec[e]] if e is not None else {}
        size[i] = (e, max(s.get("b", 0.3), 0.2), max(s.get("h", 0.3), 0.2))
    keep = np.ones(len(raft_ids), bool)
    for i in base:  # leave out the numerical peak inside the column itself
        d = np.abs(centre - m.X[i])
        keep &= ~np.all(d < max(size[i][1:]) / 2 + 1e-6, axis=1)
    for c in stg:
        r = A.combine(c)[0]
        P = A.plate_actions(r["U"])[raft_ids]
        for q in P[keep]:
            # The plate normal points up, so a positive moment is tension on the soil face.
            w = wood_armer(*q[3:6])
            env = {k: max(env[k], w[k]) for k in env}
        for i in base:
            if size[i][0] is not None:
                cols[i] = max(cols[i], float(-r["S"][size[i][0], :, 0].min()))
    bars = {k: slab_strip(t, cv, v, fc, fy, code) for k, v in env.items()}
    d = t - cv - 0.016
    lo, hi = m.X[idx].min(0), m.X[idx].max(0)
    pr = []
    for i, V in cols.items():
        _, bx, by = size[i]
        edge = sum(int(min(m.X[i, a] - lo[a], hi[a] - m.X[i, a]) < (bx + d) / 2 + d) for a in range(3) if a != m.up)
        pr.append({"node": m.ids[i], "axial_N": V, "utilization": punching(V, bx, by, d, fc, code, 4 - edge)})
    up = max(q["utilization"] for q in pr)
    ok = pmax <= p["bearing_Pa"] and up <= 1 and all(b["status"] == "PASS" for b in bars.values()) and pmin >= 0
    note = (
        [] if pmin >= 0 else ["part of the raft lifts off in a service combination; linear springs then carry tension"]
    )
    return plain(
        {
            "code": code,
            "size_m": g["size_m"],
            "thickness_m": t,
            "max_pressure_Pa": pmax,
            "min_pressure_Pa": pmin,
            "bearing_utilization": pmax / p["bearing_Pa"],
            "max_settlement_m": wmax,
            "design_moments_Nm_per_m": env,
            "bars": bars,
            "punching": pr,
            "punching_utilization": up,
            "concrete_m3": g["size_m"][0] * g["size_m"][1] * t,
            "notes": note,
            "status": "PASS" if ok else "FAIL",
            "notice": NOTICE,
        }
    )


def pile_capacity(
    diameter_m: float,
    length_m: float,
    layers: list,
    method: str = "bored",
    safety_factor: float = 2.5,
    water_depth_m: float = 0.0,
) -> dict:
    """Static axial capacity to IS 2911 Part 1 Section 2 Annex B.

    Layers are ``{"thickness_m","kind":"clay"|"sand","gamma_N_m3","cu_Pa" or "phi_deg"}`` from the top.
    """
    D, L = num(diameter_m, "pile diameter", 0.15, 4), num(length_m, "pile length", 1, 100)
    require(method in ("bored", "driven"), "Pile method must be bored or driven")
    z, s, Qs, rows, last = 0.0, 0.0, 0.0, [], None
    cap = None
    for r in items(layers, "soil layers", 50, 1):
        obj(
            r,
            ("thickness_m", "kind", "gamma_N_m3", "cu_Pa", "phi_deg"),
            ("thickness_m", "kind", "gamma_N_m3"),
            "soil layer",
        )
        if z >= L - 1e-9:
            break
        h = min(num(r["thickness_m"], "layer", 0.05, 200), L - z)
        n = max(1, math.ceil(h / 0.25))
        q0 = Qs
        for k in range(n):
            zc = z + (k + 0.5) * h / n
            g = num(r["gamma_N_m3"], "unit weight", 1e4, 3e4) - (9810 if zc > water_depth_m else 0)
            sv = s + g * h / n / 2
            s += g * h / n
            if r["kind"] == "clay":
                cu = num(r["cu_Pa"], "undrained strength", 1e3, 1e6)
                al = float(np.interp(cu / 1e3, [40, 75, 200], [1.0, 0.5, 0.3]))
                f = al * cu * (0.9 if method == "bored" else 1.0)
            else:
                require(r["kind"] == "sand", "Layer kind must be clay or sand")
                ph = num(r["phi_deg"], "friction angle", 20, 45)
                cap = max(15 if ph <= 30 else 20, 15) * D  # critical depth for shaft and end bearing
                if zc > cap:
                    sv = min(sv, s / max(zc, 1e-9) * cap)
                f = (1.0 if method == "bored" else 1.5) * sv * math.tan(math.radians(ph))
            Qs += f * math.pi * D * h / n
        z += h
        last = r
        rows.append({"kind": r["kind"], "to_depth_m": z, "shaft_N": Qs - q0})
    require(z >= L - 1e-6, "Soil data end above the pile tip")
    A = math.pi * D * D / 4
    if last["kind"] == "clay":
        Qb = 9 * last["cu_Pa"] * A
    else:
        ph = last["phi_deg"]
        Nq = float(np.interp(ph, [20, 25, 28, 30, 32, 35, 38, 40, 42, 45], [6, 11, 16, 22, 29, 45, 75, 105, 155, 260]))
        if method == "driven":
            Nq *= 1.3
        sv = min(s, s / L * cap)
        Ng = (
            2
            * (math.exp(math.pi * math.tan(math.radians(ph))) * math.tan(math.radians(45 + ph / 2)) ** 2 + 1)
            * math.tan(math.radians(ph))
        )
        Qb = A * (sv * Nq + 0.5 * D * (s / L) * Ng)
    FS = num(safety_factor, "safety factor", 1.5, 5)
    return plain(
        {
            "shaft_N": Qs,
            "base_N": Qb,
            "ultimate_N": Qs + Qb,
            "safe_N": (Qs + Qb) / FS,
            "safe_uplift_N": Qs / 3.0,
            "layers": rows,
            "note": "Estimate from soil parameters. Confirm by an initial pile load test to IS 2911 Part 4.",
        }
    )


def pile_cap(
    column_b_m: float,
    column_h_m: float,
    loads: list,
    pile_diameter_m: float,
    pile_safe_N: float,
    fck_Pa: float,
    fy_Pa: float,
    code: str = "IS456",
    load_factor: float = 1.5,
    spacing_factor: float = 3.0,
    uplift_safe_N: float = 0.0,
    max_piles: int = 25,
) -> dict:
    """Choose a pile group for service ``[N, Mx, My]`` and design a rigid cap."""
    _code(code)
    cb, ch = num(column_b_m, "column width", 0.1, 5), num(column_h_m, "column depth", 0.1, 5)
    Dp, Q = num(pile_diameter_m, "pile diameter", 0.15, 4), num(pile_safe_N, "pile capacity", 1e4, 1e8)
    fc, fy, LF = (
        num(fck_Pa, "fck", 1e7, 1e8),
        num(fy_Pa, "fy", 2e8, 7e8),
        num(load_factor, "load factor", 1, 2),
    )
    P = np.array([[num(v, "load") for v in r] for r in items(loads, "loads", 500, 1)], float)
    require(P.shape[1] == 3, "Loads are [N, Mx, My]")
    s = max(num(spacing_factor, "spacing factor", 2, 8) * Dp, Dp + 0.3)
    grids = [(1, 2), (1, 3), (2, 2), (2, 3), (3, 3), (3, 4), (4, 4), (4, 5), (5, 5)]
    tri = [np.array([[-s / 2, -s / (2 * math.sqrt(3))], [s / 2, -s / (2 * math.sqrt(3))], [0, s / math.sqrt(3)]])]
    lay = [
        np.array([[(i - (a - 1) / 2) * s, (j - (b - 1) / 2) * s] for i in range(a) for j in range(b)]) for a, b in grids
    ]
    lay = sorted([*lay, *tri], key=len)
    for xy in lay:
        n = len(xy)
        if n > integer(max_piles, "maximum piles", 2, 100):
            continue
        ex = Dp / 2 + 0.15
        lo, hi = xy.min(0) - ex, xy.max(0) + ex
        lx, ly = hi - lo
        for D in np.arange(max(0.5, 0.8 * Dp), 3.51, 0.05):
            W = lx * ly * D * 25000
            Sx, Sy = (xy[:, 0] ** 2).sum(), (xy[:, 1] ** 2).sum()
            if (Sx == 0 and np.abs(P[:, 2]).max() > 0.03 * P[:, 0].max()) or (
                Sy == 0 and np.abs(P[:, 1]).max() > 0.03 * P[:, 0].max()
            ):
                break
            R = np.array(
                [(p[0] + W) / n + (p[2] * xy[:, 0] / Sx if Sx else 0) + (p[1] * xy[:, 1] / Sy if Sy else 0) for p in P]
            )
            if R.max() > Q or R.min() < -uplift_safe_N:
                break
            F = LF * np.array(
                [p[0] / n + (p[2] * xy[:, 0] / Sx if Sx else 0) + (p[1] * xy[:, 1] / Sy if Sy else 0) for p in P]
            )
            d = D - 0.075 - 0.02
            M, V = [0.0, 0.0], [0.0, 0.0]
            for f in F:
                for a, c, w in ((0, cb, ly), (1, ch, lx)):
                    for sg in (1, -1):
                        arm = sg * xy[:, a] - c / 2
                        M[a] = max(M[a], float((f * np.maximum(arm, 0)).sum()) / w)
                        share = np.clip((arm - d) / Dp + 0.5, 0, 1)  # pile reaction ramps across the critical section
                        V[a] = max(V[a], float((f * share).sum()) / w)
            bars = [slab_strip(D, 0.075, q, fc, fy, code) for q in M]
            if any(b["status"] == "FAIL" for b in bars):
                continue
            pt = 100 * min(_bar(b["diameter_mm"]) / b["spacing_m"] for b in bars) / d
            vc = (
                tau_c(pt, fc)
                if code == "IS456"
                else 0.75 * 0.17e6 * math.sqrt(fc / 1e6)
                if code == "ACI318"
                else 0.35e6 * (fc / 25e6) ** 0.5
            )
            r1 = max(V) / d / vc
            inside = np.maximum(np.abs(xy[:, 0]) - (cb + d) / 2, np.abs(xy[:, 1]) - (ch + d) / 2)
            r2 = max(
                punching(float((f * np.clip(inside / Dp + 0.5, 0, 1)).sum()), cb, ch, d, fc, code, 4, pt / 100)
                for f in F
            )
            corner = (
                float(F.max())
                / ((math.pi * (Dp + d) / 2 + 0.3) * d)
                / (0.25e6 * math.sqrt(fc / 1e6) if code == "IS456" else 0.75 * 0.33e6 * math.sqrt(fc / 1e6))
            )
            if max(r1, r2, corner) <= 1:
                return plain(
                    {
                        "code": code,
                        "piles": n,
                        "positions_m": xy,
                        "cap_m": [lx, ly, float(D)],
                        "max_pile_N": R.max(),
                        "min_pile_N": R.min(),
                        "pile_utilization": R.max() / Q,
                        "beam_shear_utilization": r1,
                        "punching_utilization": max(r2, corner),
                        "moments_Nm_per_m": M,
                        "bars": bars,
                        "concrete_m3": lx * ly * D,
                        "status": "PASS",
                        "group_note": "Check group settlement and group efficiency for friction piles",
                        "notice": NOTICE,
                    }
                )
    return plain(
        {
            "status": "FAIL",
            "reason": f"No layout up to {max_piles} piles works; use larger piles",
            "notice": NOTICE,
        }
    )
