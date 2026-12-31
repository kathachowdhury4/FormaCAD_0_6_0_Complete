"""Code-based load generation: wind, earthquake, floor loads and combinations.

IS 875 (Part 3):2015, IS 1893 (Part 1):2016, ASCE 7-16 equivalent lateral
force and EN 1998-1 lateral force method. Pressure and force coefficients for
the building shape remain an explicit input.
"""

from __future__ import annotations

import math

import numpy as np

from kernels.structures.engine import plain
from kernels.structures.pro_solver import G0, ProAnalysis, ProModel
from kernels.structures.schema import integer, items, num, obj, require, vector

# IS 875-3:2015 Table 2, k2 by terrain category
K2_Z = (10, 15, 20, 30, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500)
K2 = {
    1: (1.05, 1.09, 1.12, 1.15, 1.20, 1.26, 1.30, 1.32, 1.34, 1.35, 1.35, 1.35, 1.35, 1.35),
    2: (1.00, 1.05, 1.07, 1.12, 1.17, 1.24, 1.28, 1.30, 1.32, 1.34, 1.35, 1.35, 1.35, 1.35),
    3: (0.91, 0.97, 1.01, 1.06, 1.12, 1.20, 1.24, 1.27, 1.29, 1.31, 1.32, 1.34, 1.35, 1.35),
    4: (0.80, 0.80, 0.80, 0.97, 1.10, 1.20, 1.24, 1.27, 1.28, 1.30, 1.31, 1.32, 1.33, 1.34),
}
ZONE = {"II": 0.10, "III": 0.16, "IV": 0.24, "V": 0.36}
NOTICE = (
    "Coefficients are transcribed from published design literature. Confirm the edition, amendments, site data "
    "and force coefficients against the official standard."
)


def is875_pressure(
    basic_speed_m_s: float,
    heights_m: list,
    terrain: int = 2,
    k1: float = 1.0,
    k3: float = 1.0,
    k4: float = 1.0,
    kd: float = 1.0,
    ka: float = 1.0,
    kc: float = 1.0,
) -> dict:
    """Design wind pressure at given heights, clauses 6.3 and 7.2."""
    Vb = num(basic_speed_m_s, "basic wind speed", 10, 100)
    require(terrain in K2, "Terrain category must be 1 to 4")
    f = [num(v, n, 0.5, 2) for v, n in ((k1, "k1"), (k3, "k3"), (k4, "k4"), (kd, "Kd"), (ka, "Ka"), (kc, "Kc"))]
    z = np.array(vector(heights_m, len(heights_m), "heights", 0, 500))
    k2 = np.interp(z, K2_Z, K2[terrain])
    V = Vb * f[0] * k2 * f[1] * f[2]
    pz = 0.6 * V**2
    red = max(f[3] * f[4] * f[5], 0.7)
    return plain({"height_m": z, "k2": k2, "design_speed_m_s": V, "pz_Pa": pz, "pd_Pa": pz * red, "notice": NOTICE})


def ec1_pressure(vb: float, heights: list, category: str = "II", rho: float = 1.25) -> dict:
    """EN 1991-1-4 peak velocity pressure with flat terrain."""
    tab = {"0": (0.003, 1.0), "I": (0.01, 1.0), "II": (0.05, 2.0), "III": (0.3, 5.0), "IV": (1.0, 10.0)}
    require(category in tab, "Terrain category must be 0, I, II, III or IV")
    z0, zm = tab[category]
    z = np.maximum(np.array(heights, float), zm)
    cr = 0.19 * (z0 / 0.05) ** 0.07 * np.log(z / z0)
    vm = cr * num(vb, "basic wind velocity", 5, 100)
    return plain({"height_m": heights, "pd_Pa": (1 + 7 / np.log(z / z0)) * 0.5 * rho * vm**2, "notice": NOTICE})


def asce7_pressure(V_m_s: float, heights: list, exposure: str = "C", kzt: float = 1.0, kd: float = 0.85) -> dict:
    """ASCE 7-16 velocity pressure times gust factor 0.85, section 26.10."""
    tab = {"B": (7.0, 365.76), "C": (9.5, 274.32), "D": (11.5, 213.36)}
    require(exposure in tab, "Exposure must be B, C or D")
    a, zg = tab[exposure]
    z = np.maximum(np.array(heights, float), 9.144 if exposure == "B" else 4.572)
    kz = 2.01 * (z / zg) ** (2 / a)
    q = 0.613 * kz * kzt * kd * num(V_m_s, "wind speed", 10, 120) ** 2
    return plain({"height_m": heights, "Kz": kz, "qz_Pa": q, "pd_Pa": 0.85 * q, "notice": NOTICE})


# ------------------------------------------------------------ earthquake


def is1893_sa(T: np.ndarray, soil: str, dynamic: bool = True) -> np.ndarray:
    """Sa/g for 5 percent damping, clause 6.4.2."""
    require(soil in ("hard", "medium", "soft"), "Soil must be hard, medium or soft")
    T = np.asarray(T, float)
    c, tc = {"hard": (1.0, 0.40), "medium": (1.36, 0.55), "soft": (1.67, 0.67)}[soil]
    s = np.where(T <= tc, 2.5, c / np.maximum(np.minimum(T, 4.0), 1e-9))
    return np.where(T < 0.10, 1 + 15 * T, s) if dynamic else s


def asce7_sa(T: np.ndarray, sds: float, sd1: float, tl: float = 8.0) -> np.ndarray:
    """ASCE 7-16 design spectrum in g, section 11.4.6."""
    T = np.asarray(T, float)
    ts, t0 = sd1 / sds, 0.2 * sd1 / sds
    t = np.maximum(T, 1e-9)
    return np.where(
        T < t0,
        sds * (0.4 + 0.6 * T / t0),
        np.where(T <= ts, sds, np.where(T <= tl, sd1 / t, sd1 * tl / t**2)),
    )


def ec8_sd(T: np.ndarray, ag: float, ground: str, q: float, kind: int = 1) -> np.ndarray:
    """EN 1998-1 design spectrum in the unit of ``ag``, clause 3.2.2.5."""
    tab = {
        1: {
            "A": (1, 0.15, 0.4, 2),
            "B": (1.2, 0.15, 0.5, 2),
            "C": (1.15, 0.2, 0.6, 2),
            "D": (1.35, 0.2, 0.8, 2),
            "E": (1.4, 0.15, 0.5, 2),
        },
        2: {
            "A": (1, 0.05, 0.25, 1.2),
            "B": (1.35, 0.05, 0.25, 1.2),
            "C": (1.5, 0.1, 0.25, 1.2),
            "D": (1.8, 0.1, 0.3, 1.2),
            "E": (1.6, 0.05, 0.25, 1.2),
        },
    }
    require(kind in tab and ground in tab[kind], "Ground type must be A to E and spectrum type 1 or 2")
    S, tb, tc, td = tab[kind][ground]
    T = np.asarray(T, float)
    t = np.maximum(T, 1e-9)
    out = np.where(
        T < tb,
        ag * S * (2 / 3 + T / tb * (2.5 / q - 2 / 3)),
        np.where(
            T <= tc,
            ag * S * 2.5 / q,
            np.where(T <= td, ag * S * 2.5 / q * tc / t, ag * S * 2.5 / q * tc * td / t**2),
        ),
    )
    return np.where(T < tb, out, np.maximum(out, 0.2 * ag))


def design_spectrum(code: str, p: dict) -> dict:
    """Period/acceleration table (m/s2) already divided by R/I, for response-spectrum analysis."""
    T = np.unique(np.r_[0, np.geomspace(0.02, 10, 120), 0.1, 0.4, 0.55, 0.67])
    if code == "IS1893":
        obj(p, ("zone", "soil", "importance", "R", "damping_factor"), ("zone", "soil", "R"), "IS 1893 data")
        Z = ZONE.get(p["zone"]) or num(p["zone"], "zone factor", 0.01, 1)
        a = Z / 2 * num(p.get("importance", 1), "I", 0.5, 2) / num(p["R"], "R", 1, 10) * is1893_sa(T, p["soil"]) * G0
    elif code == "ASCE7":
        obj(p, ("sds", "sd1", "tl", "R", "importance"), ("sds", "sd1", "R"), "ASCE 7 data")
        a = (
            asce7_sa(T, num(p["sds"], "SDS", 0.01, 5), num(p["sd1"], "SD1", 0.005, 5), p.get("tl", 8.0))
            * p.get("importance", 1.0)
            / num(p["R"], "R", 1, 10)
            * G0
        )
    else:
        require(code == "EC8", "Seismic code must be IS1893, ASCE7 or EC8")
        obj(p, ("ag_g", "ground", "q", "type", "importance"), ("ag_g", "ground", "q"), "EN 1998 data")
        a = (
            ec8_sd(
                T,
                num(p["ag_g"], "ag", 0.001, 2) * p.get("importance", 1.0),
                p["ground"],
                num(p["q"], "q", 1, 10),
                p.get("type", 1),
            )
            * G0
        )
    return plain({"code": code, "periods": T, "acceleration": a, "notice": NOTICE})


def storeys(m: ProModel, tol: float = 0.05) -> list:
    """Node groups by elevation, lowest first."""
    z = m.X[:, m.up]
    order = np.argsort(z)
    out: list = []
    for i in order:
        if out and z[i] - z[out[-1][0]] <= tol:
            out[-1].append(int(i))
        else:
            out.append([int(i)])
    return out


def _add_case(model: dict, case: dict) -> dict:
    require(all(c["id"] != case["id"] for c in model["cases"]), f"Case {case['id']} already exists")
    return {**model, "cases": [*model["cases"], case]}


SEIS = (
    "code",
    "id",
    "direction",
    "mass_source",
    "period_s",
    "building",
    "base_dimension_m",
    "eccentricity",
    "sides",
    "data",
)


def seismic_forces(model: dict, seismic: dict) -> dict:
    """Equivalent lateral force cases from the model's own mass and geometry.

    Accidental eccentricity can act either way, so two cases are made: ``id`` and ``idN``.
    Set ``sides`` to ``plus`` or ``minus`` for one of them.
    """
    p = obj(seismic, SEIS, ("code", "id", "direction", "data"), "seismic input")
    A = ProAnalysis(model)
    m = A.m
    M = A.mass(p.get("mass_source"))
    lev = storeys(m)
    base = [i for g in lev for i in g if m.fix[i, :3].all()]
    require(base, "No fully restrained base nodes")
    z0 = float(min(m.X[i, m.up] for i in base))
    above = [g for g in lev if m.X[g[0], m.up] > z0 + 0.05]
    H = float(m.X[above[-1][0], m.up] - z0)
    plan = [k for k in range(3) if k != m.up]
    ax = "XYZ".find(p["direction"].strip("+-"))
    require(ax in plan, "Direction must be a horizontal axis")
    sign = -1.0 if p["direction"].startswith("-") else 1.0
    d, code = p["data"], p["code"]
    kind = p.get("building", "steel_frame")
    B = p.get("base_dimension_m") or float(np.ptp(m.X[base][:, ax])) or 1.0
    if code == "IS1893":  # clause 7.6.2
        obj(d, ("zone", "soil", "importance", "R"), ("zone", "soil", "R"), "IS 1893 data")
        forms = {
            "concrete_frame": 0.075 * H**0.75,
            "steel_frame": 0.085 * H**0.75,
            "composite_frame": 0.080 * H**0.75,
            "infill": 0.09 * H / math.sqrt(B),
        }
        require(kind in forms, "Building must be " + ", ".join(forms))
        T = num(p.get("period_s", forms[kind]), "period", 0.01, 20)
        Z = ZONE.get(d["zone"]) or num(d["zone"], "zone factor", 0.01, 1)
        Ah = (
            Z
            / 2
            * num(d.get("importance", 1), "I", 0.5, 2)
            / num(d["R"], "R", 1, 10)
            * float(is1893_sa(T, d["soil"], False))
        )
        rho = {0.10: 0.007, 0.16: 0.011, 0.24: 0.016, 0.36: 0.024}.get(Z, 0.0)  # Table 7
        coef, k, info = max(Ah, rho), 2.0, {"Ah": Ah, "minimum": rho}
    elif code == "ASCE7":
        obj(d, ("sds", "sd1", "s1", "tl", "R", "importance"), ("sds", "sd1", "R"), "ASCE 7 data")
        ct, x = {"steel_frame": (0.0724, 0.8), "concrete_frame": (0.0466, 0.9)}.get(kind, (0.0488, 0.75))
        cu = float(np.interp(d["sd1"], [0.1, 0.15, 0.2, 0.3, 0.4], [1.7, 1.6, 1.5, 1.4, 1.4]))
        Ta = ct * H**x
        T = min(num(p.get("period_s", Ta), "period", 0.01, 20), cu * Ta)
        ri = num(d["R"], "R", 1, 10) / num(d.get("importance", 1), "I", 0.5, 2)
        top = d["sd1"] / (T * ri) if T <= d.get("tl", 8.0) else d["sd1"] * d.get("tl", 8.0) / (T * T * ri)
        lo = max(
            0.044 * d["sds"] * d.get("importance", 1),
            0.01,
            0.5 * d.get("s1", 0) / ri if d.get("s1", 0) >= 0.6 else 0,
        )
        coef = max(min(d["sds"] / ri, top), lo)
        k, info = float(np.interp(T, [0.5, 2.5], [1, 2])), {"Cs": coef, "minimum": lo, "k": 0.0}
        info["k"] = k
    else:
        require(code == "EC8", "Seismic code must be IS1893, ASCE7 or EC8")
        obj(d, ("ag_g", "ground", "q", "type", "importance"), ("ag_g", "ground", "q"), "EN 1998 data")
        ct = {"steel_frame": 0.085, "concrete_frame": 0.075}.get(kind, 0.05)
        T = num(p.get("period_s", ct * H**0.75), "period", 0.01, 20)
        sd = float(ec8_sd(T, d["ag_g"] * d.get("importance", 1.0), d["ground"], d["q"], d.get("type", 1)))
        coef, k, info = (
            sd * (0.85 if len(above) > 2 else 1.0),
            1.0,
            {"Sd_g": sd, "within_method_limit": H <= 40},
        )
    W = np.array([M[g].sum() for g in above]) * G0
    h = np.array([m.X[g[0], m.up] - z0 for g in above])
    Vb = coef * W.sum()
    Q = Vb * W * h**k / (W @ h**k)
    ecc = num(p.get("eccentricity", 0.05), "accidental eccentricity", 0, 0.3)
    oth = next(q for q in plan if q != ax)
    side = p.get("sides", "both")
    require(side in ("both", "plus", "minus"), "sides must be both, plus or minus")
    loads: dict = {1: [], -1: []}
    rows = []
    twist = False
    for g, q, w, z in zip(above, Q, W, h, strict=True):
        a = np.array(g)
        mg = M[a]
        width = float(np.ptp(m.X[a, oth]))
        f = q * mg / mg.sum()
        df = np.zeros(len(a))
        if width > 0 and ecc > 0:  # torsion as an equivalent linear force field with zero net force
            x = m.X[a, oth] - (mg @ m.X[a, oth]) / mg.sum()
            df = q * ecc * width * mg * x / (mg @ x**2)
            twist = True
        for s, nodal in loads.items():
            for i, v in zip(a, f + s * df, strict=True):
                if abs(v) > 0 and not m.fix[i, ax]:
                    r = [0.0] * 6
                    r[ax] = float(sign * v)
                    nodal.append({"node": m.ids[i], "f": r})
        rows.append({"height_m": z, "weight_N": w, "force_N": q, "accidental_moment_Nm": q * ecc * width})
    label, ids = f"{code} {p['direction']}", []
    out = model
    for s, tag in ((1, ""), (-1, "N")):
        if (s < 0 and (side == "plus" or (side == "both" and not twist))) or (s > 0 and side == "minus"):
            continue
        k = p["id"] + (tag if side == "both" else "")
        note = f" eccentricity {'+' if s > 0 else '-'}" if twist else ""
        out = _add_case(out, {"id": k, "label": label + note, "nodal": loads[s]})
        ids.append(k)
    return plain(
        {
            "model": out,
            "cases": ids,
            "period_s": T,
            "coefficient": coef,
            "seismic_weight_N": W.sum(),
            "base_shear_N": Vb,
            "storeys": rows,
            **info,
            "notice": NOTICE,
        }
    )


WIND = ("id", "direction", "code", "data", "force_coefficient", "base_level_m")


def wind_forces(model: dict, wind: dict) -> dict:
    """Storey wind forces on the projected width, shared between nodes of each level."""
    p = obj(wind, WIND, ("id", "direction", "code", "data", "force_coefficient"), "wind input")
    m = ProModel(model)
    plan = [k for k in range(3) if k != m.up]
    ax = "XYZ".find(p["direction"].strip("+-"))
    require(ax in plan, "Direction must be a horizontal axis")
    oth = next(q for q in plan if q != ax)
    sign = -1.0 if p["direction"].startswith("-") else 1.0
    lev = storeys(m)
    z0 = num(p.get("base_level_m", float(m.X[:, m.up].min())), "ground level")
    z = np.array([m.X[g[0], m.up] for g in lev]) - z0
    Cf = num(p["force_coefficient"], "force coefficient", 0.1, 5)
    d = p["data"]
    code = p["code"]
    require(code in ("IS875", "ASCE7", "EC1", "TABLE"), "Wind code must be IS875, ASCE7, EC1 or TABLE")

    def press(h: list) -> np.ndarray:
        if code == "IS875":
            return np.array(
                is875_pressure(d["basic_speed_m_s"], h, **{k: v for k, v in d.items() if k != "basic_speed_m_s"})[
                    "pd_Pa"
                ]
            )
        if code == "TABLE":
            return np.interp(h, d["height_m"], d["pressure_Pa"])
        if code == "ASCE7":
            return np.array(
                asce7_pressure(d["speed_m_s"], h, d.get("exposure", "C"), d.get("kzt", 1.0), d.get("kd", 0.85))["pd_Pa"]
            )
        return np.array(ec1_pressure(d["vb_m_s"], h, d.get("category", "II"))["pd_Pa"])

    F = np.zeros(len(lev))
    gp, gw = np.polynomial.legendre.leggauss(4)
    for k in range(len(lev) - 1):
        a, b = z[k], z[k + 1]
        w = np.array([np.ptp(m.X[lev[k], oth]), np.ptp(m.X[lev[k + 1], oth])])
        w = np.where(w <= 0, w.max(), w)
        t = (gp + 1) / 2
        q = press(np.maximum(a + t * (b - a), 0).tolist()) * Cf * (w[0] * (1 - t) + w[1] * t) * gw / 2 * (b - a)
        q = np.where(a + t * (b - a) >= 0, q, 0)
        F[k] += q @ (1 - t)
        F[k + 1] += q @ t
    nodal, rows = [], []
    for g, f, h in zip(lev, F, z, strict=True):
        a = np.array(g)
        y = m.X[a, oth]
        u = np.unique(np.round(y, 3))
        if len(u) > 1:  # tributary width along the face
            e = np.r_[u[0], (u[1:] + u[:-1]) / 2, u[-1]]
            tw = dict(zip(u, np.diff(e), strict=True))
            r = np.array([tw[v] for v in np.round(y, 3)])
            cnt = np.array([np.sum(np.abs(y - v) < 1e-3) for v in y])
            r = r / cnt
            r /= r.sum()
        else:
            r = np.full(len(a), 1 / len(a))
        for i, v in zip(a, f * r, strict=True):
            if not m.fix[i, ax] and v:
                q = [0.0] * 6
                q[ax] = float(sign * v)
                nodal.append({"node": m.ids[i], "f": q})
        rows.append({"height_m": h, "force_N": f})
    out = _add_case(model, {"id": p["id"], "label": f"{code} wind {p['direction']}", "nodal": nodal})
    return plain({"model": out, "total_force_N": F.sum(), "levels": rows, "notice": NOTICE})


# ------------------------------------------------------------ floor load


def _panels(m: ProModel, idx: list) -> list:
    """Faces of the planar beam grid at one level, as ordered node lists."""
    plan = [k for k in range(3) if k != m.up]
    nb: dict = {}
    for e in idx:
        a, b = (int(q) for q in m.conn[e])
        nb.setdefault(a, set()).add(b)
        nb.setdefault(b, set()).add(a)
    ang = {a: sorted(v, key=lambda b: math.atan2(*(m.X[b] - m.X[a])[plan[::-1]])) for a, v in nb.items()}
    used, out = set(), []
    for a in nb:
        for b in ang[a]:
            if (a, b) in used:
                continue
            f, u, v = [], a, b
            while (u, v) not in used:
                used.add((u, v))
                f.append(u)
                r = ang[v]
                w = r[(r.index(u) - 1) % len(r)]
                u, v = v, w
            P = m.X[f][:, plan]
            area = 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - P[:, 1] * np.roll(P[:, 0], -1)))
            if area > 1e-6 and len(f) >= 3 and len(set(f)) == len(f):
                out.append((f, area))
    return out


def _corners(m: ProModel, f: list) -> list:
    """Drop collinear nodes so a side may consist of several members."""
    keep = []
    for i in range(len(f)):
        a, b, c = m.X[f[i - 1]], m.X[f[i]], m.X[f[(i + 1) % len(f)]]
        if np.linalg.norm(np.cross(b - a, c - b)) > 1e-6 * np.linalg.norm(b - a) * np.linalg.norm(c - b):
            keep.append(i)
    return keep


def floor_load(model: dict, floor: dict) -> dict:
    """Convert area load on enclosed beam panels to member loads (yield-line or one-way)."""
    p = obj(
        floor,
        ("case", "level_m", "pressure_Pa", "one_way", "tolerance_m", "limits"),
        ("case", "level_m", "pressure_Pa"),
        "floor load",
    )
    m = ProModel(model)
    lv, tol = num(p["level_m"], "level"), num(p.get("tolerance_m", 0.01), "tolerance", 1e-6, 1)
    q = num(p["pressure_Pa"], "floor pressure", -1e6, 1e6)
    way = p.get("one_way")
    lim = obj(p.get("limits", {}), ("X", "Y", "Z"), (), "plan limits")
    require(way in (None, "X", "Y", "Z"), "one_way must be X, Y or Z")
    on = np.abs(m.X[:, m.up] - lv) <= tol
    idx = [e for e in range(len(m.mids)) if on[m.conn[e]].all() and m.kind[e] == 0]
    require(idx, "No beams found at this level")
    edge = {frozenset(int(v) for v in m.conn[e]): e for e in idx}
    loads, tot, area = [], 0.0, 0.0
    N = 24
    skipped = 0
    for f, A in _panels(m, idx):
        mid = m.X[f].mean(0)
        if any(not vector(v, 2, "plan limits")[0] - tol <= mid["XYZ".index(a)] <= v[1] + tol for a, v in lim.items()):
            continue
        area += A
        k = _corners(m, f)
        sides = []
        for s in range(len(k)):
            i, j = k[s], k[(s + 1) % len(k)]
            seq = [f[(i + t) % len(f)] for t in range((j - i) % len(f) + 1)]
            sides.append(seq)
        ends = [(m.X[s[0]], m.X[s[-1]]) for s in sides]
        dirs = [(b - a) / np.linalg.norm(b - a) for a, b in ends]
        normal = np.zeros(3)
        normal[m.up] = 1 if m.up == 2 else -1  # plan faces are ordered anticlockwise in (x1, x2)
        inn = [np.cross(normal, d) for d in dirs]
        bear = list(range(len(sides)))
        if way:
            v = np.eye(3)["XYZ".index(way)]
            bear = [s for s in bear if abs(dirs[s] @ v) < 0.7]
            if len(bear) < 2:
                skipped += 1
                continue
        got = 0.0
        part = []
        for s in bear:
            a0, b0 = ends[s]
            Ls = np.linalg.norm(b0 - a0)
            t = np.linspace(0, 1, N + 1)
            depth = np.full(N + 1, np.inf)
            for n, ti in enumerate(t):
                x = a0 + ti * (b0 - a0)
                for o in range(len(sides)):
                    if o == s:
                        continue
                    # distance along the inward normal until side ``o`` is nearer
                    x0 = (x - ends[o][0]) @ inn[o]
                    r = 1 - inn[s] @ inn[o]
                    if way:
                        if o in bear:
                            r = 2.0 if abs(inn[s] @ inn[o]) > 0.7 else r
                            depth[n] = min(depth[n], max(x0, 0) / 2 if abs(inn[s] @ inn[o]) > 0.7 else np.inf)
                    elif r > 1e-9:
                        depth[n] = min(depth[n], max(x0, 0) / r)
            depth[~np.isfinite(depth)] = 0
            c = 0.0
            for u, v in zip(sides[s][:-1], sides[s][1:], strict=True):
                e = edge[frozenset((u, v))]
                Le = float(np.linalg.norm(m.X[v] - m.X[u]))
                ts = np.unique(np.r_[c, t * Ls, c + Le])
                ts = ts[(ts >= c - 1e-9) & (ts <= c + Le + 1e-9)]
                h = np.interp(ts, t * Ls, depth)
                x = np.clip((ts - c) / Le, 0, 1)
                flip = int(m.conn[e, 0]) != u
                n0 = 0
                for n in range(1, len(ts)):  # merge collinear pieces
                    last = n == len(ts) - 1
                    if not last:
                        pred = h[n0] + (h[n + 1] - h[n0]) * (ts[n0 + 1 : n + 1] - ts[n0]) / (ts[n + 1] - ts[n0])
                        if np.allclose(pred, h[n0 + 1 : n + 1], atol=1e-6 * max(h.max(), 1e-9)):
                            continue
                    if x[n] - x[n0] > 1e-6 and max(h[n], h[n0]) > 1e-9:
                        part.append((e, x[n0], x[n], h[n0], h[n], flip))
                        got += (h[n] + h[n0]) / 2 * (ts[n] - ts[n0])
                    n0 = n
                c += Le
        require(got > 0, "Panel load could not be distributed")
        sc = A / got  # remove the small sampling error so each panel is exactly in balance
        for e, a, b, ha, hb, flip in part:
            if flip:
                a, b, ha, hb = 1 - b, 1 - a, hb, ha
            qa, qb = [0.0] * 3, [0.0] * 3
            qa[m.up], qb[m.up] = float(q * sc * ha), float(q * sc * hb)
            loads.append({"member": m.mids[e], "a": float(a), "b": float(b), "qa": qa, "qb": qb})
        tot += q * A
    require(loads, "No enclosed panels found at this level")
    cases = [dict(c) for c in model["cases"]]
    c = next((c for c in cases if c["id"] == p["case"]), None)
    if c is None:
        cases.append(c := {"id": p["case"]})
    c["line"] = [*c.get("line", []), *loads]
    return plain(
        {
            "model": {**model, "cases": cases},
            "panel_area_m2": area,
            "total_load_N": tot,
            "member_loads": len(loads),
            "panels_without_bearing_sides": skipped,
        }
    )


# ------------------------------------------------------------ combinations


def code_combinations(
    code: str,
    dead: list,
    live: list,
    wind: list | None = None,
    seismic: list | None = None,
    service: bool = True,
    live_seismic_factor: float | None = None,
    seismic_pairs: list | None = None,
) -> dict:
    """Strength and serviceability combinations with reversal of lateral cases."""
    W, E = wind or [], seismic or []
    for q in (dead, live, W, E):
        require(isinstance(q, list) and all(isinstance(k, str) for k in q), "Case lists must hold case names")
    require(dead, "At least one dead load case is required")
    out: list = []
    pre = code[:3].rstrip("_")

    def add(tag: str, terms: list) -> None:
        f: dict = {}
        for names, v in terms:
            for n in names:
                if v:
                    f[n] = f.get(n, 0) + v
        out.append({"id": f"{pre}-{tag}{len(out) + 1}", "factors": f})

    lat = [([k], s, "W") for k in W for s in (1, -1)]
    if seismic_pairs:  # 100 % + 30 % orthogonal rule
        for a, b in seismic_pairs:
            require(isinstance(a, str) and isinstance(b, str), "Seismic pairs hold two case names")
            lat += [((x, y, t), s, "E2") for x, y in ((a, b), (b, a)) for s in (1, -1) for t in (0.3, -0.3)]
    else:
        lat += [([k], s, "E") for k in E for s in (1, -1)]

    def side(q: tuple, v: float) -> list:
        n, s, t = q
        return [([n[0]], s * v), ([n[1]], n[2] * v)] if t == "E2" else [(n, s * v)]

    if code == "IS":  # IS 456 Table 18 / IS 875-5 / IS 800 Table 4 / IS 1893 6.3
        add("U", [(dead, 1.5), (live, 1.5)])
        for q in lat:
            add("U", [(dead, 1.2), (live, 1.2), *side(q, 1.2)])
            add("U", [(dead, 1.5), *side(q, 1.5)])
            add("U", [(dead, 0.9), *side(q, 1.5)])
        n = len(out)
        if service:
            add("S", [(dead, 1.0), (live, 1.0)])
            for q in lat:
                add("S", [(dead, 1.0), (live, 0.8), *side(q, 0.8)])
                add("S", [(dead, 1.0), *side(q, 1.0)])
    elif code == "ASCE7":
        add("U", [(dead, 1.4)])
        add("U", [(dead, 1.2), (live, 1.6)])
        for q in lat:
            add("U", [(dead, 1.2), (live, live_seismic_factor or 1.0), *side(q, 1.0)])
            add("U", [(dead, 0.9), *side(q, 1.0)])
        n = len(out)
        if service:
            add("S", [(dead, 1.0), (live, 1.0)])
            for q in lat:
                add("S", [(dead, 1.0), (live, 0.75), *side(q, 0.45 if q[2] == "W" else 0.525)])
    else:
        require(code == "EC", "Combination code must be IS, ASCE7 or EC")
        add("U", [(dead, 1.35), (live, 1.5)])
        psi2 = 0.3 if live_seismic_factor is None else live_seismic_factor
        for q in lat:
            if q[2] == "W":
                add("U", [(dead, 1.35), (live, 1.05), *side(q, 1.5)])
                add("U", [(dead, 1.35), (live, 1.5), *side(q, 0.9)])
                add("U", [(dead, 1.0), *side(q, 1.5)])
            else:
                add("U", [(dead, 1.0), (live, psi2), *side(q, 1.0)])
        n = len(out)
        if service:
            add("S", [(dead, 1.0), (live, 1.0)])
            for q in lat:
                if q[2] == "W":
                    add("S", [(dead, 1.0), (live, 0.7), *side(q, 1.0)])
    return {
        "combinations": out,
        "strength": [c["id"] for c in out[:n]],
        "service": [c["id"] for c in out[n:]],
        "notice": "Generated from commonly published factor sets. Confirm load categories and national choices.",
    }


def storey_drift(model: dict, cases: list, limit: float = 0.004, amplification: float = 1.0) -> dict:
    """Storey drift ratios from level-average displacement, with the torsional ratio."""
    A = ProAnalysis(model)
    m = A.m
    plan = [k for k in range(3) if k != m.up]
    lev = storeys(m)
    amp, lim = num(amplification, "amplification", 0.1, 20), num(limit, "drift limit", 1e-5, 0.1)
    rows = []
    col: dict = {}
    for e in range(len(m.mids)):
        if abs(m.E[e, 0, m.up]) > 0.99:
            col.setdefault(round(float(min(m.X[m.conn[e], m.up])), 2), []).append(e)
    for c in items(cases, "drift cases", 200, 1):
        U = A.combine(c)[0]["U"].reshape(-1, 6)
        for z, es in sorted(col.items()):
            for ax in plan:
                d = np.abs(U[m.conn[es, 1], ax] - U[m.conn[es, 0], ax]) * amp
                r = float((d / m.L[es]).max())
                rows.append(
                    {
                        "case": c,
                        "level_m": z,
                        "direction": "XYZ"[ax],
                        "drift_m": float(d.max()),
                        "ratio": r,
                        "torsional_ratio": float(d.max() / max(d.mean(), 1e-30)),
                        "ok": r <= lim,
                    }
                )
    require(rows, "No vertical members found for drift")
    return plain(
        {
            "rows": rows,
            "levels": len(lev),
            "max_ratio": max(r["ratio"] for r in rows),
            "limit": lim,
            "status": "PASS" if all(r["ok"] for r in rows) else "FAIL",
        }
    )


def mass_source_rule(live: list, floor_live_Pa: float) -> dict:
    """IS 1893:2016 Table 10 share of imposed load in seismic weight."""
    f = 0.25 if num(floor_live_Pa, "live load", 0, 1e5) <= 3000 else 0.5
    return {"mass_source": [{"case": k, "factor": f} for k in live]}


def grid_building(
    bays_x: list,
    bays_y: list,
    storeys_m: list,
    column: str,
    beam: str,
    material: dict | None = None,
    base: str = "fixed",
    diaphragm: bool = True,
    brace: str | None = None,
    pinned_beams: bool = False,
) -> dict:
    """Regular building model from bay and storey lists."""
    bx, by, hs = (
        vector(v, len(v), n, 0.5, 100) for v, n in ((bays_x, "bays x"), (bays_y, "bays y"), (storeys_m, "storeys"))
    )
    integer(len(hs), "storey count", 1, 120)
    require(
        len(bx) >= 1 and len(by) >= 1 and (len(bx) + 1) * (len(by) + 1) * len(hs) <= 30000,
        "Building too large",
    )
    require(base in ("fixed", "pinned"), "Base must be fixed or pinned")
    X, Y, Z = (np.r_[0, np.cumsum(v)] for v in (bx, by, hs))
    nid = lambda i, j, k: f"N{k}-{i}-{j}"
    fx = [True] * 6 if base == "fixed" else [True, True, True, False, False, True]
    R = [(i, j) for i in range(len(X)) for j in range(len(Y))]
    nodes = [
        {
            "id": nid(i, j, k),
            "xyz": [float(X[i]), float(Y[j]), float(Z[k])],
            "fix": fx if k == 0 else [False] * 6,
        }
        for k in range(len(Z))
        for i, j in R
    ]
    rel = {"release": [4, 5, 10, 11]} if pinned_beams else {}
    mem = []
    for k in range(len(hs)):
        mem += [
            {
                "id": f"C{k + 1}-{i}-{j}",
                "i": nid(i, j, k),
                "j": nid(i, j, k + 1),
                "material": "M",
                "section": "COL",
            }
            for i, j in R
        ]
        for i, j in R:
            if i < len(bx):
                mem.append(
                    {
                        "id": f"BX{k + 1}-{i}-{j}",
                        "i": nid(i, j, k + 1),
                        "j": nid(i + 1, j, k + 1),
                        "material": "M",
                        "section": "BM",
                        **rel,
                    }
                )
            if j < len(by):
                mem.append(
                    {
                        "id": f"BY{k + 1}-{i}-{j}",
                        "i": nid(i, j, k + 1),
                        "j": nid(i, j + 1, k + 1),
                        "material": "M",
                        "section": "BM",
                        **rel,
                    }
                )
        if brace:
            for n, (a, b) in enumerate(
                [((0, j), (1, j)) for j in (0, len(by))] + [((i, 0), (i, 1)) for i in (0, len(bx))]
            ):
                mem.append(
                    {
                        "id": f"D{k + 1}-{n}",
                        "i": nid(*a, k),
                        "j": nid(*b, k + 1),
                        "material": "M",
                        "section": "BR",
                        "kind": "truss",
                    }
                )
                mem.append(
                    {
                        "id": f"E{k + 1}-{n}",
                        "i": nid(*b, k),
                        "j": nid(*a, k + 1),
                        "material": "M",
                        "section": "BR",
                        "kind": "truss",
                    }
                )
    mat = {
        "id": "M",
        **(material or {"E": 2.0e11, "G": 7.7e10, "rho": 7850, "alpha": 1.2e-5, "grade": "E250"}),
    }
    sec = [{"id": "COL", "profile": column}, {"id": "BM", "profile": beam}] + (
        [{"id": "BR", "profile": brace}] if brace else []
    )
    dia = [{"id": f"F{k}", "nodes": [nid(i, j, k) for i, j in R]} for k in range(1, len(Z))] if diaphragm else []
    model = {
        "name": "Grid building",
        "units": "SI",
        "nodes": nodes,
        "materials": [mat],
        "sections": sec,
        "members": mem,
        "diaphragms": dia,
        "cases": [{"id": "SELF", "gravity": [0, 0, -G0]}],
    }
    ProModel(model)
    return {"model": model, "nodes": len(nodes), "members": len(mem)}
