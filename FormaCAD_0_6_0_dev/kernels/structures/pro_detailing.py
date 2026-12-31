"""Earthquake detailing, serviceability, anchorage, fire and fatigue checks."""

from __future__ import annotations

import math

import numpy as np

from kernels.structures.engine import plain
from kernels.structures.pro_concrete import (
    NOTICE,
    _bar,
    bar_layout,
    concrete_design,
    interaction_surface,
    physical_lengths,
    surface_capacity,
)
from kernels.structures.pro_sections import section
from kernels.structures.pro_solver import run_analysis
from kernels.structures.pro_steel import strength
from kernels.structures.schema import items, num, require

ES = 2.0e11


# ----------------------------------------------------------- serviceability


def cracked_properties(b: float, h: float, d: float, As: float, Asc: float, dc: float, m: float) -> tuple:
    """Neutral axis and inertia of a cracked rectangular section with modular ratio ``m``."""
    q = m * As + (m - 1) * Asc
    r = m * As * d + (m - 1) * Asc * dc
    x = (-q + math.sqrt(q * q + 2 * b * r)) / b
    return x, b * x**3 / 3 + m * As * (d - x) ** 2 + (m - 1) * Asc * (x - dc) ** 2


def crack_width(
    b_m: float,
    h_m: float,
    cover_m: float,
    bars: int,
    diameter_mm: float,
    M_service_Nm: float,
    fck_Pa: float,
    code: str = "IS456",
    limit_mm: float = 0.3,
    E_c_Pa: float | None = None,
) -> dict:
    """Flexural crack width: IS 456 Annex F or EN 1992-1-1 7.3.4; ACI 318 24.3 gives a bar spacing limit."""
    b, h, c = num(b_m, "width", 0.05, 10), num(h_m, "depth", 0.05, 10), num(cover_m, "clear cover", 0.01, 0.2)
    q, M, fc = (
        num(diameter_mm, "bar size", 6, 50) / 1000,
        abs(num(M_service_Nm, "service moment")),
        num(fck_Pa, "fck", 1e7, 1e8),
    )
    n = int(num(bars, "bar count", 1, 200))
    As, d = n * _bar(diameter_mm), h - c - q / 2
    f = fc / 1e6
    if code == "IS456":
        m = 280 / (3 * f / 3)
        x, I = cracked_properties(b, h, d, As, 0, 0, m)
        fs = m * M * (d - x) / I
        e1 = M * (h - x) / I / (ES / m)
        em = max(0.0, e1 - b * (h - x) ** 2 / (3 * ES * As * (d - x)))
        s = (b - 2 * c - q) / max(n - 1, 1)
        acr = math.hypot(s / 2, c + q / 2) - q / 2  # midway between bars at the tension face
        acr = max(acr, math.hypot(c + q / 2, c + q / 2) - q / 2)
        w = 3 * acr * em / (1 + 2 * (acr - c) / (h - x))
        ref = "IS 456 Annex F"
    elif code == "EC2":
        Ec = E_c_Pa or 22e9 * ((f + 8) / 10) ** 0.3
        m = ES / Ec * 2  # long-term effective modulus with creep about 1
        x, I = cracked_properties(b, h, d, As, 0, 0, m)
        fs = m * M * (d - x) / I
        hef = min(2.5 * (h - d), (h - x) / 3, h / 2)
        r = As / (b * hef)
        fct = 0.3e6 * f ** (2 / 3)
        de = max((fs - 0.4 * fct / r * (1 + ES / Ec * r)) / ES, 0.6 * fs / ES)
        w = (3.4 * c + 0.8 * 0.5 * 0.425 * q / r) * de
        ref = "EN 1992-1-1 7.3.4"
    else:
        require(code == "ACI318", "Concrete code must be IS456, ACI318 or EC2")
        m = ES / (4700e6 * math.sqrt(f))
        x, I = cracked_properties(b, h, d, As, 0, 0, m)
        fs = m * M * (d - x) / I
        s = (b - 2 * c - q) / max(n - 1, 1)
        smax = min(0.38 * 280e6 / max(fs, 1) - 2.5 * c, 0.30 * 280e6 / max(fs, 1))
        return plain(
            {
                "code": code,
                "clause": "ACI 318 24.3.2",
                "steel_stress_Pa": fs,
                "bar_spacing_m": s,
                "spacing_limit_m": smax,
                "utilization": s / max(smax, 1e-9),
                "status": "PASS" if s <= smax else "FAIL",
            }
        )
    lim = num(limit_mm, "crack limit", 0.05, 1) / 1000
    return plain(
        {
            "code": code,
            "clause": ref,
            "steel_stress_Pa": fs,
            "neutral_axis_m": x,
            "crack_width_mm": 1000 * w,
            "utilization": w / lim,
            "status": "PASS" if w <= lim else "FAIL",
        }
    )


def development_length(
    diameter_mm: float,
    fck_Pa: float,
    fy_Pa: float,
    code: str = "IS456",
    top_bar: bool = False,
    compression: bool = False,
    hook: bool = False,
    cover_m: float = 0.04,
    spacing_m: float = 0.1,
) -> dict:
    """Anchorage and lap length of a deformed bar."""
    q, f, fy = (
        num(diameter_mm, "bar size", 6, 50) / 1000,
        num(fck_Pa, "fck", 1e7, 1e8) / 1e6,
        num(fy_Pa, "fy", 2e8, 7e8),
    )
    if code == "IS456":  # 26.2.1
        t = (
            float(np.interp(min(f, 40), [15, 20, 25, 30, 35, 40], [1.0, 1.2, 1.4, 1.5, 1.7, 1.9]))
            * 1.6e6
            * (1.25 if compression else 1)
        )
        L = q * 0.87 * fy / (4 * t)
        straight = L - (16 * q if hook and not compression else 0)
        lap = max(L, 24 * q if compression else 30 * q)
        ref = "IS 456 26.2"
    elif code == "ACI318":  # 25.4.2.4, 25.4.3, 25.4.9
        if compression:
            L = max(0.24 * fy / 1e6 / math.sqrt(f), 0.043 * fy / 1e6) * q
            lap = max(0.071 * fy / 1e6 * q, 0.3)
        else:
            cb = min(cover_m + q / 2, spacing_m / 2)
            L = (
                fy
                / 1e6
                / (1.1 * math.sqrt(f))
                * (1.3 if top_bar else 1)
                * (0.8 if q < 0.02 else 1)
                / min(2.5, cb / q)
                * q
            )
            lap = 1.3 * L
        straight = (
            max(fy / 1e6 / (23 * math.sqrt(f)) * q**1.5 * 1000**0.5, 8 * q, 0.15) if hook and not compression else L
        )
        L, ref = max(L, 0.2 if compression else 0.3), "ACI 318 25.4, 25.5"
    else:
        require(code == "EC2", "Concrete code must be IS456, ACI318 or EC2")
        fbd = 2.25 * 0.21e6 * f ** (2 / 3) / 1.5 * (0.7 if top_bar else 1) * (1 if q <= 0.032 else (0.132 - q) / 0.1)
        L = q / 4 * fy / 1.15 / fbd
        straight = L * (0.7 if hook and cover_m > 3 * q else 1)
        L, lap, ref = max(L, 10 * q, 0.1), max(1.5 * L, 15 * q, 0.2), "EN 1992-1-1 8.4, 8.7"
    return plain(
        {
            "code": code,
            "clause": ref,
            "development_m": L,
            "straight_length_m": max(straight, 0.0),
            "lap_m": lap,
            "development_bar_diameters": L / q,
        }
    )


def rc_deflection(
    b_m: float,
    h_m: float,
    cover_m: float,
    tension_mm2: float,
    compression_mm2: float,
    span_m: float,
    w_dead_N_m: float,
    w_live_N_m: float,
    fck_Pa: float,
    support: str = "simple",
    code: str = "IS456",
    sustained_live: float = 0.25,
    creep: float = 1.6,
    shrinkage: float = 3.0e-4,
) -> dict:
    """Short and long-term deflection of a uniformly loaded beam, cracked section."""
    b, h, L = num(b_m, "width", 0.05, 10), num(h_m, "depth", 0.05, 10), num(span_m, "span", 0.2, 60)
    d, dc = h - num(cover_m, "cover to bar centre", 0.02, 0.3), cover_m
    As, Asc = (
        num(tension_mm2, "tension steel", 1, 1e6) / 1e6,
        num(compression_mm2, "compression steel", 0, 1e6) / 1e6,
    )
    g, p, f = (
        num(w_dead_N_m, "dead load", 0),
        num(w_live_N_m, "live load", 0),
        num(fck_Pa, "fck", 1e7, 1e8) / 1e6,
    )
    tab = {
        "simple": (5 / 384, 1 / 8, 0.125),
        "cantilever": (1 / 8, 1 / 2, 0.5),
        "continuous": (1 / 185, 1 / 14, 0.086),
        "fixed": (1 / 384, 1 / 24, 0.063),
    }
    require(support in tab, "Support must be simple, cantilever, continuous or fixed")
    kw, km, k3 = tab[support]
    Ig = b * h**3 / 12
    if code == "IS456":
        Ec, fr = 5000e6 * math.sqrt(f), 0.7e6 * math.sqrt(f)
    elif code == "ACI318":
        Ec, fr = 4700e6 * math.sqrt(f), 0.62e6 * math.sqrt(f)
    else:
        require(code == "EC2", "Concrete code must be IS456, ACI318 or EC2")
        Ec, fr = 22e9 * ((f + 8) / 10) ** 0.3, 0.3e6 * f ** (2 / 3)
    Mr = fr * Ig / (h / 2)

    def inertia(M: float, E: float) -> float:
        x, Ir = cracked_properties(b, h, d, As, Asc, dc, ES / E)
        if M <= Mr:
            return Ig
        if code == "IS456":  # Annex C-2.1
            z = d - x / 3
            return min(max(Ir / (1.2 - Mr / M * z / d * (1 - x / d)), Ir), Ig)
        if code == "ACI318":  # 24.2.3.5 (2019)
            M23 = 2 / 3 * Mr
            return Ir / (1 - (M23 / M) ** 2 * (1 - Ir / Ig)) if M > M23 else Ig
        zt = 1 - 0.5 * (Mr / M) ** 2
        return 1 / (zt / Ir + (1 - zt) / Ig)

    tot, sus = g + p, g + sustained_live * p
    Ms, Mt = km * sus * L * L, km * tot * L * L
    y = lambda w, M, E: kw * w * L**4 / (E * inertia(M, E))
    now = y(tot, Mt, Ec)
    if code == "ACI318":
        lt = y(sus, Mt, Ec) * 2.0 / (1 + 50 * Asc / (b * d))
        total = now + lt
        sh = 0.0
    else:
        Ece = Ec / (1 + num(creep, "creep coefficient", 0, 5))
        cr = kw * sus * L**4 * (1 / (Ece * inertia(max(Ms, Mt), Ece)) - 1 / (Ec * inertia(Mt, Ec)))
        pt, pc = 100 * As / (b * d), 100 * Asc / (b * d)
        k4 = (
            max(0.0, min(0.72 * (pt - pc) / math.sqrt(pt), 1.0))
            if pt < 1
            else min(0.65 * max(pt - pc, 0) / math.sqrt(pt), 1.0)
        )
        sh = k3 * k4 * num(shrinkage, "shrinkage strain", 0, 2e-3) / h * L * L
        total = now + max(cr, 0) + sh
    lim = L / 250 if support != "cantilever" else L / 125
    return plain(
        {
            "code": code,
            "immediate_m": now,
            "shrinkage_m": sh,
            "total_m": total,
            "limit_m": lim,
            "utilization": total / lim,
            "cracked": Mt > Mr,
            "status": "PASS" if total <= lim else "FAIL",
        }
    )


# ----------------------------------------------------------- ductile frames

DUCT = {
    "IS13920": {
        "over": 1.25,
        "scwb": 1.4,
        "vfac": 1.4,
        "hoop": 0.1,
        "rmax": 0.025,
        "g": 0.87,
        "code": "IS456",
    },
    "ACI318": {
        "over": 1.25,
        "scwb": 1.2,
        "vfac": 1.0,
        "hoop": 0.15,
        "rmax": 0.025,
        "g": 1.0,
        "code": "ACI318",
    },
}


def _beam_moment(As: float, b: float, d: float, fc: float, fy: float, code: str) -> float:
    a = As * fy / (0.36 / 0.42 / 2 * fc * b if code == "IS456" else 0.85 * fc * b)
    return (
        As * fy * max(d - a / 2, 0.5 * d)
        if code != "IS456"
        else As * fy * max(d - 0.42 * As * fy / (0.36 * fc * b), 0.5 * d)
    )


def ductile_frame(model: dict, code: str = "IS13920") -> dict:
    """Capacity design of a special moment frame using the bars chosen by the concrete design."""
    require(code in DUCT, "Ductile code must be IS13920 or ACI318")
    k = DUCT[code]
    d0 = {**(model.get("design") or {}), "code": k["code"]}
    model = {**model, "design": d0}
    r = concrete_design(model)
    A, res, _, _ = run_analysis(model, d0.get("analysis"))
    m = A.m
    fc, fy = d0.get("fck_Pa", 25e6), d0.get("fy_Pa", 500e6)
    f, y = fc / 1e6, fy / 1e6
    cv, cc = d0.get("cover_m", 0.03), d0.get("cover_column_m", 0.04)
    names = d0.get("strength") or list(m.combos or m.cases)
    use = [q for q in res if q["id"].removesuffix("(+)").removesuffix("(-)") in names]
    # Gravity cases are recognised by the direction of their loads, not by their names.
    grav = []
    for i, c in enumerate(m.cids):
        q = np.abs(m.F[:, i].reshape(-1, 6)[:, :3]).sum(0)
        if q[m.up] > 0 and q[m.up] >= q.sum() - q[m.up]:
            grav.append(c)
    G = (
        sum(1.2 * np.abs(A.case_actions(m.cids.index(c))[:, [0, -1], 2]).max(1) for c in grav)
        if grav
        else np.zeros(len(m.mids))
    )
    beams, ends = [], {}
    part = {k: (name, seg) for name, seg in m.raw.get("physical", {}).items() for k in seg}
    by = {q["member"]: q for q in r["beams"]}
    rows = []
    for q in r["beams"]:  # a beam that a slab mesh has cut is one beam between its columns
        name, seg = part.get(q["member"], (q["member"], [q["member"]]))
        seg = [k for k in seg if k in by]
        if len(seg) < 2:
            rows.append((q, [m.mix[q["member"]]]))
        elif seg[0] == q["member"]:
            z = [by[k]["zones"] for k in seg]
            mid = max((w for v in z for w in v), key=lambda w: w.get("bottom", {}).get("area_m2", 0))
            rows.append(({**q, "member": name, "zones": [z[0][0], mid, z[-1][2]]}, [m.mix[k] for k in seg]))
    for q, es in rows:
        e = es[0]
        if any("bottom" not in z for z in q["zones"]):
            beams.append({"member": q["member"], "status": "FAIL", "reason": "beam design failed"})
            continue
        b, h = q["size_m"]
        L = q["length_m"]
        hog = [max(q["zones"][z]["top"]["area_m2"], 1e-9) for z in (0, 2)]
        top = max(z["top"]["area_m2"] for z in q["zones"])
        need, bot = [], []
        for i, z in enumerate((0, 2)):
            v = max(q["zones"][z]["bottom"]["area_m2"], 0.5 * hog[i], 0.25 * top)
            bot.append(v)
            if v > q["zones"][z]["bottom"]["area_m2"] * 1.001:
                need.append(f"{'left' if z == 0 else 'right'} bottom steel to {v * 1e6:.0f} mm2")
        d = h - cv - 0.02
        Mh = [_beam_moment(a, b, d, fc, k["g"] * fy, k["code"]) for a in hog]
        Ms = [_beam_moment(a, b, d, fc, k["g"] * fy, k["code"]) for a in bot]
        sc = k["over"] / (1.0 if code == "ACI318" else k["over"])
        sway = k["vfac"] * sc * max(Ms[0] + Mh[1], Mh[0] + Ms[1]) / L
        V = sway + float(max(G[es[0]], G[es[-1]]))
        db = min(z["top"]["diameter_mm"] for z in q["zones"])
        sp = min(d / 4, 6 * db / 1000, k["hoop"])
        vs = V / (0.75 if code == "ACI318" else 1.0)  # concrete shear strength taken as zero in the hinge zone
        dia, legs = next(
            ((g, n) for n in (2, 4) for g in (8, 10, 12) if n * _bar(g) * k["g"] * min(fy, 500e6) * d / sp >= vs),
            (12, 4),
        )
        s1 = min(sp, legs * _bar(dia) * k["g"] * min(fy, 500e6) * d / vs)
        s1 = max(0.05, math.floor(s1 / 0.01) * 0.01)
        rmin = 0.24 * math.sqrt(f) / y if code == "IS13920" else max(0.25 * math.sqrt(f), 1.4) / y
        geo = b / h >= 0.3 and b >= (0.2 if code == "IS13920" else 0.25) and h <= L / 4
        rho = top / (b * d)
        lim = (0.625e6 * math.sqrt(f) if code == "IS13920" else 0.83 * 0.75e6 * math.sqrt(f)) * b * d
        ok = geo and rho <= k["rmax"] and V <= lim and legs * _bar(dia) * k["g"] * min(fy, 500e6) * d / s1 >= 0.999 * vs
        beams.append(
            {
                "member": q["member"],
                "capacity_shear_N": V,
                "hinge_length_m": 2 * d,
                "hoops": {"diameter_mm": dia, "legs": legs, "spacing_m": s1},
                "gravity_cases": grav,
                "elsewhere_spacing_m": math.floor(d / 2 / 0.025) * 0.025,
                "steel_ratio": rho,
                "minimum_ratio": rmin,
                "geometry_ok": geo,
                "increase": need,
                "status": "PASS" if ok else "FAIL",
            }
        )
        for i, n in enumerate((m.conn[es[0], 0], m.conn[es[-1], 1])):
            ax = m.E[e, 0] * (1 if i == 0 else -1)
            ends.setdefault(int(n), []).append(
                {"dir": ax, "hog": Mh[i], "sag": Ms[i], "As": hog[i] + bot[i], "b": b, "Vg": float(G[e])}
            )
    cols, info = [], {}
    for q in r["columns"]:
        e = m.mix[q["member"]]
        if "bars" not in q:
            cols.append({"member": q["member"], "status": "FAIL", "reason": q.get("reason", "column design failed")})
            continue
        b, h = q["size_m"]
        db = q["bars"]["diameter_mm"]
        B = bar_layout(b, h, cc, q["bars"]["count"], db)
        sf = interaction_surface(b, h, B, fc, fy, k["code"])
        N = [float(v) for u in use for v in (-u["S"][e, :, 0].max(), -u["S"][e, :, 0].min())]
        cap = []
        for ax in ((1.0, 0.0), (0.0, 1.0)):
            c = [surface_capacity(sf, n, *ax) for n in (min(N), max(N))]
            cap.append(min(c) / (0.65 if code == "ACI318" else 1.0))
        info[e] = cap, b, h
        hk = max((h - 2 * cc) / max(2, q["bars"]["count"] // 4), 0.1)
        hk = min(hk, 0.3)
        Ag, Ak = b * h, (b - 2 * cc) * (h - 2 * cc)
        sp = max(
            0.05,
            math.floor(min(min(b, h) / 4, 6 * db / 1000, 0.1 if code == "IS13920" else 0.15) / 0.01) * 0.01,
        )
        co = (0.18, 0.05) if code == "IS13920" else (0.3, 0.09)
        Ash = max(co[0] * (Ag / Ak - 1), co[1]) * sp * hk * f / min(y, 500)
        hoop = next((g for g in (8, 10, 12, 16) if _bar(g) >= Ash), 16)
        lo = max(max(b, h), q["length_m"] / 6, 0.45)
        geo = min(b, h) >= 0.3 and min(b, h) / max(b, h) >= (0.45 if code == "IS13920" else 0.4)
        cols.append(
            {
                "member": q["member"],
                "confining_hoops": {"diameter_mm": hoop, "spacing_m": sp},
                "confined_length_m": lo,
                "moment_capacity_Nm": cap,
                "geometry_ok": geo,
                "status": "PASS" if geo and _bar(hoop) >= Ash * 0.999 else "FAIL",
            }
        )
    joints = []
    tall = physical_lengths(m)
    plan = [a for a in range(3) if a != m.up]
    for n, bm in ends.items():
        ce = [e for e in info if n in m.conn[e]]
        if not ce:
            continue
        for a in plan:
            grp = [x for x in bm if abs(x["dir"][a]) > 0.7]
            if not grp:
                continue
            pos, neg = [x for x in grp if x["dir"][a] > 0], [x for x in grp if x["dir"][a] < 0]
            Mg = max(
                sum(x["hog"] for x in pos) + sum(x["sag"] for x in neg),
                sum(x["sag"] for x in pos) + sum(x["hog"] for x in neg),
            )
            Mc = sum(info[e][0][0 if abs(m.E[e, 2, a]) > 0.7 else 1] for e in ce)
            roof = len(ce) == 1 and m.X[n, m.up] >= m.X[:, m.up].max() - 1e-6
            _, b, h = info[ce[0]]
            As = max(sum(x["As"] for x in grp) / max(len(grp), 1) * (1 if len(grp) == 1 else 1.0), 0)
            T = k["over"] * fy * As if len(grp) == 2 else k["over"] * fy * As * 0.6
            Hs = sum(tall[e] for e in ce) / len(ce)
            Vj = max(T - k["vfac"] * Mg / Hs, 0.0)
            faces = len(bm)
            fj = (
                (1.5 if faces >= 4 else 1.2 if faces >= 3 else 1.0) * 1e6
                if code == "IS13920"
                else (1.7 if faces >= 4 else 1.25 if faces >= 3 else 1.0) * 0.85e6
            )
            cj = fj * math.sqrt(f) * b * h
            ratio = Mc / max(Mg, 1e-9)
            ok = (ratio >= k["scwb"] or roof) and Vj <= cj
            joints.append(
                {
                    "node": m.ids[n],
                    "direction": "XYZ"[a],
                    "column_beam_ratio": ratio,
                    "required_ratio": k["scwb"],
                    "roof_joint": roof,
                    "joint_shear_utilization": Vj / cj,
                    "status": "PASS" if ok else "FAIL",
                }
            )
    al = [*beams, *cols, *joints]
    return plain(
        {
            "code": code,
            "beams": beams,
            "columns": cols,
            "joints": joints,
            "failures": sum(q["status"] == "FAIL" for q in al),
            "scope": "Uses the longitudinal bars from the concrete design. Spans are centre to centre, which underestimates "
            "capacity shear slightly for short deep-column frames",
            "notice": NOTICE,
        }
    )


def steel_seismic(model: dict, system: str = "special_moment_frame", code: str = "IS800") -> dict:
    """Compactness, strong-column and brace slenderness rules of IS 800 section 12 or AISC 341-16."""
    require(
        system in ("special_moment_frame", "ordinary_moment_frame", "concentric_braced_frame"),
        "Unknown steel system",
    )
    require(code in ("IS800", "AISC341"), "Seismic steel code must be IS800 or AISC341")
    A, res, _, _ = run_analysis(model, (model.get("design") or {}).get("analysis"))
    m = A.m
    names = (m.raw.get("design") or {}).get("strength") or list(m.combos or m.cases)
    use = [r for r in res if r["id"].removesuffix("(+)").removesuffix("(-)") in names]
    grade = next((p.get("grade") for p in (m.raw.get("design") or {}).get("parameters", []) if p.get("grade")), None)
    rows, cap = [], {}
    hi = system != "ordinary_moment_frame"
    for e, k in enumerate(m.mids):
        s, mt = m.secs[m.msec[e]], m.mats[m.mmat[e]]
        if s.get("shape") not in ("I", "BOX", "PIPE", "C"):
            continue
        fy, _ = strength(s, {"grade": grade} if grade else {}, mt)
        E = mt["E"]
        eps, q = math.sqrt(250e6 / fy), math.sqrt(E / (1.1 * fy))
        P = max(0.0, max(float(-r["S"][e, :, 0].min()) for r in use))
        ca = min(P / (0.9 * s["A"] * fy), 1.0)
        if s["shape"] == "PIPE":
            r = [("wall", s["h"] / s["tw"], (42 * eps * eps if code == "IS800" else 0.053 * E / (1.1 * fy)))]
        elif s["shape"] == "BOX":
            r = [("flange", (s["b"] - 2 * s["tw"]) / s["tf"], 29.3 * eps if code == "IS800" else 0.65 * q)]
        else:
            bf = s["b"] / (2 if s["shape"] == "I" else 1) / s["tf"]
            hw = (s["h"] - 2 * s["tf"] - 2 * s["r"]) / s["tw"]
            if code == "IS800":
                r = [("flange", bf, (9.4 if hi else 10.5) * eps), ("web", hw, max(84 / (1 + ca), 42) * eps)]
            else:
                w = 2.57 * q * (1 - 1.04 * ca) if ca <= 0.114 else max(0.88 * q * (2.68 - ca), 1.57 * q)
                r = [("flange", bf, (0.32 if hi else 0.40) * q), ("web", hw, w)]
        u = max(a / b for _, a, b in r)
        note = [f"{n} ratio {a:.1f} above {b:.1f}" for n, a, b in r if a > b]
        brace = m.kind[e] > 0 or (0.05 < abs(m.E[e, 0, m.up]) < 0.95)
        if brace and system == "concentric_braced_frame":
            sl = float(m.L[e]) / math.sqrt(min(s["Iy"], s["Iz"]) / s["A"])
            lim = 120.0 if code == "IS800" else 200.0
            if sl > lim:
                note.append(f"brace slenderness {sl:.0f} above {lim:.0f}")
            u = max(u, sl / lim)
        cap[e] = [s["Zy"] * fy * (1 - ca), s["Zz"] * fy * (1 - ca), s["Zy"] * fy]
        rows.append(
            {
                "member": k,
                "profile": s.get("name", ""),
                "utilization": u,
                "notes": note,
                "status": "FAIL" if note else "PASS",
            }
        )
    joints = []
    if system == "special_moment_frame":
        for n in range(m.n):
            es = [e for e in np.flatnonzero((m.conn == n).any(1)) if e in cap and m.kind[e] == 0]
            col, bm = [e for e in es if abs(m.E[e, 0, m.up]) > 0.95], [e for e in es if abs(m.E[e, 0, m.up]) < 0.3]
            for a in (k for k in range(3) if k != m.up):
                g = [e for e in bm if abs(m.E[e, 0, a]) > 0.7 and not m.rel[e, [4, 10]][int(m.conn[e, 1] == n)]]
                if len(col) < 2 or not g:
                    continue
                Mc = sum(cap[e][0 if abs(m.E[e, 2, a]) > 0.7 else 1] for e in col)
                ov = 1.0 if code == "IS800" else 1.1 * 1.1
                r = Mc / (ov * sum(cap[e][2] for e in g))
                lim = 1.2 if code == "IS800" else 1.0
                joints.append(
                    {
                        "node": m.ids[n],
                        "direction": "XYZ"[a],
                        "column_beam_ratio": r,
                        "required_ratio": lim,
                        "status": "PASS" if r >= lim else "FAIL",
                    }
                )
    require(rows, "No steel members with a profile were found")
    return plain(
        {
            "code": code,
            "system": system,
            "members": rows,
            "joints": joints,
            "failures": sum(q["status"] == "FAIL" for q in [*rows, *joints]),
            "also_needed": [
                "Overstrength load combinations",
                "Qualified beam-to-column connections",
                "Column splice and panel zone checks",
                "Lateral bracing at plastic hinges",
            ],
            "notice": NOTICE,
        }
    )


# ----------------------------------------------------------- fire and fatigue

FIRE_MM = {  # IS 456:2000 Tables 16 and 16A: minutes: beam width, beam cover s.s., cont., column width, column cover, slab, slab cover s.s., cont.
    30: (200, 20, 20, 200, 40, 75, 20, 20),
    60: (200, 20, 20, 250, 40, 95, 20, 20),
    90: (200, 20, 20, 300, 40, 110, 25, 20),
    120: (200, 40, 30, 350, 40, 125, 35, 25),
    180: (240, 60, 40, 400, 40, 150, 45, 35),
    240: (280, 70, 50, 450, 40, 170, 55, 45),
}


def concrete_fire(element: str, minutes: int, size_mm: float, cover_mm: float, continuous: bool = False) -> dict:
    """Tabulated fire resistance to IS 456 cl. 21 and Table 16A."""
    require(
        minutes in FIRE_MM and element in ("beam", "column", "slab"),
        "Use beam, column or slab and 30, 60, 90, 120, 180 or 240 minutes",
    )
    t = FIRE_MM[minutes]
    w, c = {
        "beam": (t[0], t[2] if continuous else t[1]),
        "column": (t[3], t[4]),
        "slab": (t[5], t[7] if continuous else t[6]),
    }[element]
    ok = num(size_mm, "size") >= w and num(cover_mm, "cover") >= c
    return {
        "clause": "IS 456 Table 16A",
        "required_size_mm": w,
        "required_cover_mm": c,
        "status": "PASS" if ok else "FAIL",
        "note": "Cover above 40 mm needs measures against spalling",
    }


def steel_fire(
    profile: str,
    load_ratio: float,
    minutes: float,
    protection_mm: float = 0.0,
    conductivity: float = 0.12,
    density: float = 350.0,
    specific_heat: float = 1200.0,
    exposure: str = "four",
    code: str = "IS800",
) -> dict:
    """Steel temperature in the ISO 834 fire against the limiting temperature.

    Heating follows EN 1993-1-2 4.2.5; IS 800 16.4 or EN 1993-1-2 4.2.4 gives the limit.
    """
    s = section(profile)
    R, T = num(load_ratio, "load ratio in fire", 0.05, 1), num(minutes, "fire time", 5, 360)
    require(exposure in ("three", "four"), "Exposure must be three or four")
    if s["shape"] in ("I", "C"):
        per = 2 * s["h"] + (4 if exposure == "four" else 3) * s["b"] - 2 * s["tw"]
        bx = 2 * s["h"] + (2 if exposure == "four" else 1) * s["b"]
    else:
        per = bx = 2 * (s["b"] + s["h"]) if s["shape"] != "PIPE" else math.pi * s["h"]
    AV = per / s["A"]
    dp = num(protection_mm, "protection thickness", 0, 200) / 1000
    if code == "IS800":
        lim = 905 - 690 * R
    else:
        lim = 39.19 * math.log(1 / (0.9674 * max(R, 0.013) ** 3.833) - 1) + 482
    steel, t, dt, hist, tg0 = 20.0, 0.0, 2.0, [], 20.0
    while t < T * 60:
        t += dt
        gas = 20 + 345 * math.log10(8 * t / 60 + 1)
        a = steel
        ca = (
            425 + 0.773 * a - 1.69e-3 * a**2 + 2.22e-6 * a**3
            if a < 600
            else 666 + 13002 / (738 - a)
            if a < 735
            else 545 + 17820 / (a - 731)
            if a < 900
            else 650
        )
        if dp == 0:
            k = 0.9 * bx / per if s["shape"] == "I" else 1.0
            h = 25 * (gas - a) + 0.7 * 5.67e-8 * ((gas + 273) ** 4 - (a + 273) ** 4)
            steel += k * AV / (ca * 7850) * h * dt
        else:
            ph = specific_heat * density / (ca * 7850) * dp * AV
            steel += max(
                0.0,
                conductivity * AV / (dp * ca * 7850) * (gas - a) / (1 + ph / 3) * dt
                - (math.exp(ph / 10) - 1) * (gas - tg0),
            )
        tg0 = gas
        if int(t) % 300 == 0:
            hist.append([t / 60, steel])
        if steel > lim and not any(q[0] < 0 for q in hist):
            hist.append([-t / 60, steel])
    fail = next((-q[0] for q in hist if q[0] < 0), None)
    return plain(
        {
            "code": code,
            "section_factor_per_m": AV,
            "limiting_temperature_C": lim,
            "steel_temperature_C": steel,
            "resistance_min": fail or T,
            "reached_limit": fail is not None,
            "history": [q for q in hist if q[0] > 0],
            "status": "FAIL" if fail else "PASS",
        }
    )


def fatigue_life(
    detail_category_MPa: float,
    spectrum: list,
    code: str = "EC3",
    gamma: float = 1.35,
    thickness_mm: float = 16.0,
) -> dict:
    """Miner damage for ``[stress range MPa, cycles]`` blocks: EN 1993-1-9 or IS 800 section 13 curves."""
    C = num(detail_category_MPa, "detail category", 20, 200) / num(gamma, "partial factor", 1, 2)
    rows, D = [], 0.0
    kt = min(1.0, (25 / num(thickness_mm, "thickness", 1, 300)) ** 0.25)
    for q in items(spectrum, "stress spectrum", 10000, 1):
        S, n = num(q[0], "stress range MPa", 0, 1000), num(q[1], "cycles", 0, 1e12)
        if code == "EC3":
            c = C * kt
            Sd = c * (2 / 5) ** (1 / 3)
            Sl = Sd * (5 / 100) ** (1 / 5)
            N = math.inf if S <= Sl else 2e6 * (c / S) ** 3 if S >= Sd else 5e6 * (Sd / S) ** 5
        else:
            require(code == "IS800", "Fatigue code must be EC3 or IS800")
            c = C * kt  # normal stress range at 5e6 cycles
            Sl = c * (5e6 / 1e8) ** (1 / 5)
            N = math.inf if S <= Sl else 5e6 * (c / S) ** (3 if S >= c else 5)
        D += n / N if N != math.inf else 0.0
        rows.append({"range_MPa": S, "cycles": n, "allowed_cycles": None if N == math.inf else N})
    return plain(
        {
            "code": code,
            "damage": D,
            "life_factor": 1 / D if D > 0 else None,
            "blocks": rows,
            "status": "PASS" if D <= 1 else "FAIL",
            "note": "EC3 categories are strengths at 2 million cycles; IS 800 categories are strengths at 5 million cycles",
        }
    )
