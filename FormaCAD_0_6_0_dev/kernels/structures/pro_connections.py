"""Steel connection design: fin plates, moment end plates, base plates.

IS 800:2007 clause 10 and AISC 360-16 chapter J. Bolts are bearing type.
Geometry is reported so that detailing rules can be reviewed.
"""

from __future__ import annotations

import math

from kernels.structures.engine import plain
from kernels.structures.pro_sections import section
from kernels.structures.schema import integer, num, require

BOLT = {"4.6": (400e6, 240e6), "8.8": (800e6, 640e6), "10.9": (1000e6, 900e6)}
NOTICE = (
    "Design equations follow published literature for the named code. Check erection, fatigue, seismic detailing, "
    "supporting-member strength and the official clause text before use."
)
THICK = (6, 8, 10, 12, 16, 20, 25, 28, 32, 36, 40, 45, 50, 56, 63, 75, 80, 90, 100)


def _hole(d: float) -> float:
    return d + (1e-3 if d <= 0.014 else 2e-3 if d <= 0.024 else 3e-3)


def bolt_strength(d_mm: float, grade: str, t: float, fu: float, e: float, p: float, code: str) -> dict:
    """Shear, bearing and tension design strength of one bolt in single shear, threads in plane."""
    require(grade in BOLT, "Bolt grade must be 4.6, 8.8 or 10.9")
    require(code in ("IS800", "AISC360"), "Connection code must be IS800 or AISC360")
    d = num(d_mm, "bolt diameter", 10, 40) / 1000
    fub, fyb = BOLT[grade]
    d0, As = _hole(d), 0.78 * math.pi * d * d / 4
    if code == "IS800":  # 10.3.3, 10.3.4, 10.3.5
        kb = min(e / (3 * d0), p / (3 * d0) - 0.25, fub / fu, 1.0)
        require(kb > 0, "Bolt spacing too small")
        return {
            "shear_N": fub * As / (math.sqrt(3) * 1.25),
            "bearing_N": 2.5 * kb * d * t * min(fu, fub) / 1.25,
            "tension_N": min(0.9 * fub * As / 1.25, fyb * math.pi * d * d / 4 / 1.10),
            "hole_m": d0,
            "kb": kb,
        }
    Ab = math.pi * d * d / 4
    lc = min(e - d0 / 2, p - d0)
    require(lc > 0, "Bolt spacing too small")
    return {
        "shear_N": 0.75 * 0.45 * fub * Ab,
        "bearing_N": 0.75 * min(1.2 * lc * t * fu, 2.4 * d * t * fu),
        "tension_N": 0.75 * 0.75 * fub * Ab,
        "hole_m": d0,
        "kb": None,
    }


def weld_strength(leg_mm: float, fu: float, code: str) -> float:
    """Fillet weld design strength per metre length."""
    a = 0.7 * num(leg_mm, "weld leg", 3, 40) / 1000
    return a * fu / (math.sqrt(3) * 1.25) if code == "IS800" else 0.75 * 0.6 * 1.18 * fu * a


def _block(t: float, Lv: float, Lh: float, nv: float, nh: float, d0: float, fy: float, fu: float, code: str) -> float:
    Avg, Avn, Atg, Atn = Lv * t, (Lv - nv * d0) * t, Lh * t, (Lh - nh * d0) * t
    if code == "IS800":  # 6.4.1
        return min(
            Avg * fy / (math.sqrt(3) * 1.1) + 0.9 * Atn * fu / 1.25,
            0.9 * Avn * fu / (math.sqrt(3) * 1.25) + Atg * fy / 1.1,
        )
    return 0.75 * min(0.6 * fu * Avn + fu * Atn, 0.6 * fy * Avg + fu * Atn)


def fin_plate(
    beam: str,
    shear_N: float,
    bolt_mm: float = 20,
    grade: str = "8.8",
    fy_Pa: float = 250e6,
    fu_Pa: float = 410e6,
    code: str = "IS800",
    eccentricity_m: float = 0.06,
    axial_N: float = 0.0,
) -> dict:
    """Single-column bolted fin plate welded to the support."""
    s = section(beam)
    V, H = abs(num(shear_N, "shear")), abs(num(axial_N, "axial force"))
    fy, fu = num(fy_Pa, "fy", 1e8, 1e9), num(fu_Pa, "fu", 1e8, 2e9)
    d = num(bolt_mm, "bolt", 10, 40) / 1000
    d0, p, e = _hole(d), 3 * d, max(math.ceil(1.7 * _hole(d) / 0.005) * 0.005, 0.03)
    p = math.ceil(p / 0.005) * 0.005
    ecc = num(eccentricity_m, "eccentricity", 0.02, 0.5)
    clear = s["h"] - 2 * s["tf"] - 2 * s.get("r", 0) - 0.02
    best = None
    for n in range(2, 16):
        h = (n - 1) * p + 2 * e
        if h > clear:
            break
        sy2 = sum(((k - (n - 1) / 2) * p) ** 2 for k in range(n))
        R = math.hypot(V / n, H / n + V * ecc * (n - 1) / 2 * p / sy2)
        for t in (q / 1000 for q in THICK if q <= 25):
            if t < s["tw"]:
                continue
            bw, bp = (bolt_strength(bolt_mm, grade, q, fu, e, p, code) for q in (s["tw"], t))
            cap = min(bw["shear_N"], bw["bearing_N"], bp["bearing_N"])
            g = 1.1 if code == "IS800" else 1.0
            Vp = h * t * fy / math.sqrt(3) / g if code == "IS800" else 0.6 * fy * h * t
            Mp = t * h * h / 4 * fy / g * (1.0 if code == "IS800" else 0.9)
            Vn = (
                0.9 * (h - n * d0) * t * fu / (math.sqrt(3) * 1.25)
                if code == "IS800"
                else 0.75 * 0.6 * fu * (h - n * d0) * t
            )
            Vb = _block(t, h - e, e, n - 0.5, 0.5, d0, fy, fu, code)
            Vw = _block(s["tw"], h - e, e, n - 0.5, 0.5, d0, fy, fu, code)
            c = {
                "bolt_group": R / cap,
                "plate_shear": V / min(Vp, Vn),
                "plate_bending": V * ecc / Mp,
                "block_shear_plate": V / Vb,
                "block_shear_web": V / Vw,
            }
            if H > 0:
                net = (0.9 / 1.25 if code == "IS800" else 0.75) * (h - n * d0) * fu
                Np = min(h * t * fy / g * (1.0 if code == "IS800" else 0.9), net * t)
                c["plate_axial_and_bending"] = H / Np + V * ecc / Mp
                c["web_axial_net_section"] = H / (net * s["tw"])
                c["axial_tear_out"] = H / min(
                    _block(q, 2 * e, h - 2 * e, 1, n - 1, d0, fy, fu, code) for q in (t, s["tw"])
                )
            u = max(c.values())
            if u <= 1:
                best = n, t, h, c, u, cap
                break
        if best:
            break
    if not best:
        return plain(
            {
                "status": "FAIL",
                "reason": "No fin plate fits: use larger bolts, a higher grade or an end plate",
                "notice": NOTICE,
            }
        )
    n, t, h, c, u, cap = best
    q = math.hypot(V / (2 * h), H / (2 * h) + V * ecc * 3 / h**2)
    leg = next((k for k in (4, 5, 6, 8, 10, 12, 16, 20) if weld_strength(k, fu, code) >= q), None)
    return plain(
        {
            "status": "PASS" if leg else "FAIL",
            "code": code,
            "bolts": n,
            "bolt_mm": bolt_mm,
            "grade": grade,
            "pitch_m": p,
            "edge_m": e,
            "plate_m": [h, t, 2 * e + 0.02],
            "weld_leg_mm": leg,
            "bolt_capacity_N": cap,
            "checks": c,
            "utilization": u,
            "notice": NOTICE,
        }
    )


def end_plate_moment(
    beam: str,
    moment_Nm: float,
    shear_N: float,
    axial_N: float = 0.0,
    grade: str = "8.8",
    fy_Pa: float = 250e6,
    fu_Pa: float = 410e6,
    code: str = "IS800",
) -> dict:
    """Extended end plate with two bolt rows around the tension flange."""
    s = section(beam)
    require(s["shape"] == "I", "End plate design needs an I-section")
    M, V, N = abs(num(moment_Nm, "moment")), abs(num(shear_N, "shear")), num(axial_N, "axial force")
    fy, fu = num(fy_Pa, "fy", 1e8, 1e9), num(fu_Pa, "fu", 1e8, 2e9)
    F = M / (s["h"] - s["tf"]) + max(N, 0) / 2
    for db in (16, 20, 24, 27, 30, 36):
        d = db / 1000
        d0 = _hole(d)
        lv = max(1.5 * d + 0.02, 0.04)
        le = max(1.7 * d0, 0.035)
        w = max(s["b"], 2 * le + 2.5 * d + s["tw"] + 0.04)
        T = F / 4
        be = w / 2
        g = 1.1 if code == "IS800" else 1 / 0.9
        tp = math.sqrt(4 * T * lv / 2 * g / (fy * be))
        t = next((q / 1000 for q in THICK if q / 1000 >= tp), None)
        if t is None:
            continue
        n2 = min(le, 1.1 * t * math.sqrt(2 * 0.7 * BOLT[grade][0] / fy))  # prying lever, IS 800 cl. 10.4.7
        Q = max(0.0, lv / (2 * n2) * (T - 2 * 1.5 * 0.7 * BOLT[grade][0] * be * t**4 / (27 * n2 * lv**2)))
        b = bolt_strength(db, grade, t, fu, le, 2 * lv, code)
        shear = V / 8
        ut = (T + Q) / b["tension_N"]
        us = shear / min(b["shear_N"], b["bearing_N"])
        u = ut**2 + us**2 if code == "IS800" else max(ut, (ut + us) / 1.3, us)
        if u <= 1:
            q = F / (2 * s["b"] - s["tw"])
            leg = next((k for k in (5, 6, 8, 10, 12, 16, 20) if weld_strength(k, fu, code) >= q), None)
            qv = V / (2 * (s["h"] - 2 * s["tf"]))
            lw = next((k for k in (4, 5, 6, 8, 10, 12) if weld_strength(k, fu, code) >= qv), None)
            return plain(
                {
                    "status": "PASS",
                    "code": code,
                    "bolt_mm": db,
                    "grade": grade,
                    "bolts": 8,
                    "plate_m": [s["h"] + 2 * (lv + le), w, t],
                    "flange_force_N": F,
                    "prying_N": Q,
                    "bolt_tension_utilization": ut,
                    "bolt_shear_utilization": us,
                    "utilization": u,
                    "flange_weld_leg_mm": leg or "full penetration",
                    "web_weld_leg_mm": lw,
                    "column_side": "Check column flange bending, web tension, compression and shear",
                    "notice": NOTICE,
                }
            )
    return plain(
        {
            "status": "FAIL",
            "reason": "Flange force too large for one bolt group; use a haunch",
            "notice": NOTICE,
        }
    )


def base_plate(
    column: str,
    axial_N: float,
    moment_Nm: float,
    shear_N: float,
    fck_Pa: float = 25e6,
    fy_Pa: float = 250e6,
    fu_Pa: float = 410e6,
    bolt_grade: str = "4.6",
    code: str = "IS800",
    projection_m: float = 0.1,
) -> dict:
    """Base plate with rectangular bearing block and tension anchors; compression positive."""
    s = section(column)
    N, M, V = num(axial_N, "axial force"), abs(num(moment_Nm, "moment")), abs(num(shear_N, "shear"))
    fc, fy, fu = num(fck_Pa, "fck", 1e7, 1e8), num(fy_Pa, "fy", 1e8, 1e9), num(fu_Pa, "fu", 1e8, 2e9)
    pr = num(projection_m, "projection", 0.05, 0.6)
    fp = 0.45 * fc if code == "IS800" else 0.65 * 0.85 * fc
    L, B = (math.ceil((q + 2 * pr) / 0.01) * 0.01 for q in (s["h"], s["b"]))
    for _ in range(300):
        f = L / 2 - pr / 2
        a = L / 2 + f
        e = M / N if N > 0 else math.inf
        Y = L - 2 * e if N > 0 else 0.0
        if N > 0 and Y > 0 and N <= fp * B * Y:  # full or partial bearing without anchors
            T, w = 0.0, N / (B * Y)
            break
        disc = a * a - 2 * (M + N * f) / (fp * B)
        if disc >= 0:
            Y = a - math.sqrt(disc)
            T = fp * B * Y - N
            if T >= 0:
                w = fp
                break
        L, B = L + 0.02, B + 0.02
        require(L < 4, "Base plate too large; revise the column base")
    m = max((L - 0.95 * s["h"]) / 2, 0.0)
    n = max((B - 0.80 * s["b"]) / 2, 0.0)
    Mb = w * (m * m / 2 if Y >= m else Y * (m - Y / 2))
    Mn = w * n * n / 2
    x = max(m - pr / 2, 0.0)
    Mt = T * x / B
    Mu = max(Mb, Mn, Mt)
    t = math.sqrt(6 * Mu * 1.1 / (1.2 * fy)) if code == "IS800" else math.sqrt(4 * Mu / (0.9 * fy))
    t = max(t, s["tf"])
    tk = next((q / 1000 for q in THICK if q / 1000 >= t), None)
    Vf = 0.3 * (max(N, 0) + T) if code == "IS800" else 0.75 * 0.4 * (max(N, 0) + T)
    Vr = max(0.0, V - Vf)
    out = None
    for nb in (4, 6, 8, 12):
        for db in (20, 24, 30, 36):
            b = bolt_strength(db, bolt_grade, max(tk or 0.02, 0.01), fu, 1.7 * _hole(db / 1000), 3 * db / 1000, code)
            ut, us = T / (nb / 2) / b["tension_N"], Vr / nb / b["shear_N"]
            u = ut * ut + us * us if code == "IS800" else max(ut, us, (ut + us) / 1.3)
            if u <= 1:
                out = {
                    "anchors": nb,
                    "diameter_mm": db,
                    "utilization": u,
                    "embedment_m": round(max(12 * db / 1000, T / (nb / 2) / (math.pi * db / 1000 * 1.2e6)), 2),
                }
                break
        if out:
            break
    per = 2 * (2 * s["b"] + s["h"]) - 2 * s["tw"] if s["shape"] == "I" else 2 * (s["b"] + s["h"])
    q = math.hypot(M / (s["h"] * s["b"] * 2) + max(-N, 0) / per, V / (2 * s["h"]))
    leg = next((k for k in (5, 6, 8, 10, 12, 16, 20) if weld_strength(k, fu, code) >= q), None)
    return plain(
        {
            "status": "PASS" if out and tk and leg else "FAIL",
            "code": code,
            "plate_m": [L, B, tk],
            "required_thickness_m": t,
            "bearing_Pa": w,
            "bearing_limit_Pa": fp,
            "bearing_length_m": Y,
            "anchor_tension_N": T,
            "friction_N": Vf,
            "anchors": out,
            "weld_leg_mm": leg,
            "notice": NOTICE,
        }
    )


def bolted_splice(
    profile: str,
    moment_Nm: float,
    shear_N: float,
    axial_N: float = 0.0,
    bolt_mm: float = 20,
    grade: str = "8.8",
    fy_Pa: float = 250e6,
    fu_Pa: float = 410e6,
    code: str = "IS800",
) -> dict:
    """Cover-plate splice: flanges carry moment and axial force, web plates carry shear."""
    s = section(profile)
    require(s["shape"] == "I", "Splice design needs an I-section")
    M, V, N = abs(num(moment_Nm, "moment")), abs(num(shear_N, "shear")), abs(num(axial_N, "axial force"))
    fy, fu = num(fy_Pa, "fy", 1e8, 1e9), num(fu_Pa, "fu", 1e8, 2e9)
    integer(int(bolt_mm), "bolt", 10, 40)
    d = bolt_mm / 1000
    d0, p, e = _hole(d), math.ceil(3 * d / 0.005) * 0.005, math.ceil(1.7 * _hole(d) / 0.005) * 0.005
    F = M / (s["h"] - s["tf"]) + N / 2
    g = 1.1 if code == "IS800" else 1 / 0.9
    require(s["b"] >= 2 * d0 + 2 * e, "Flange too narrow for two bolts; use smaller bolts")
    net = s["b"] - 2 * d0
    tf = next(
        (
            q / 1000
            for q in THICK
            if min(s["b"] * fy / g, (0.9 * net * fu / 1.25) if code == "IS800" else 0.75 * net * fu) * q / 1000 >= F
        ),
        None,
    )
    require(tf is not None, "Flange force too large for a single cover plate")
    b = bolt_strength(bolt_mm, grade, min(tf, s["tf"]), fu, e, p, code)
    nf = max(4, 2 * math.ceil(F / min(b["shear_N"], b["bearing_N"]) / 2))
    clear = s["h"] - 2 * s["tf"] - 2 * s.get("r", 0) - 0.02
    bw = bolt_strength(bolt_mm, grade, s["tw"], fu, e, p, code)
    cap = min(2 * bw["shear_N"], bw["bearing_N"])
    for nw in range(2, 20):
        hw = (nw - 1) * p + 2 * e
        sy2 = sum(((k - (nw - 1) / 2) * p) ** 2 for k in range(nw))
        R = math.hypot(V / nw, V * (e + 0.005) * (nw - 1) / 2 * p / sy2)
        if hw > clear or R <= cap:
            break
    tw = next((q / 1000 for q in THICK if 2 * q / 1000 * hw * fy / math.sqrt(3) / g >= V), None)
    fl = F / min(
        s["b"] * s["tf"] * fy / g,
        0.9 * net * s["tf"] * fu / 1.25 if code == "IS800" else 0.75 * net * s["tf"] * fu,
    )
    ok = hw <= clear and R <= cap and fl <= 1 and tw is not None
    return plain(
        {
            "status": "PASS" if ok else "FAIL",
            **({} if tw else {"reason": "Shear too large for web cover plates"}),
            "code": code,
            "flange_force_N": F,
            "flange_plate_m": [s["b"], tf, 2 * ((nf / 2 - 1) * p + 2 * e) + 0.01],
            "flange_bolts_each_side": nf,
            "web_plates_m": [hw, tw],
            "web_bolts_each_side": nw,
            "web_bolt_utilization": R / cap,
            "net_flange_utilization": fl,
            "notice": NOTICE,
        }
    )


# ------------------------------------------------------------ further joints


def column_side(
    column: str,
    beam: str,
    moment_Nm: float,
    axial_column_N: float = 0.0,
    plate_mm: float = 20.0,
    fy_Pa: float = 250e6,
    code: str = "IS800",
    E_Pa: float = 2.0e11,
    column_end: bool = False,
    weld_leg_mm: float = 10.0,
) -> dict:
    """Column flange bending, web tension, web crippling, web buckling and panel shear at a moment joint.

    AISC 360-16 J10 equations with the partial factors of the chosen code; sizes continuity and doubler plates.
    """
    c, b = section(column), section(beam)
    require(c["shape"] == "I" and b["shape"] == "I", "Column-side checks need I-sections")
    require(code in ("IS800", "AISC360"), "Connection code must be IS800 or AISC360")
    M, fy, E = abs(num(moment_Nm, "moment")), num(fy_Pa, "fy", 1e8, 1e9), num(E_Pa, "E", 1e9, 1e12)
    dm = b["h"] - b["tf"]
    F = M / dm
    N = b["tf"] + 2 * num(plate_mm, "end plate", 0, 100) / 1000 + 2 * num(weld_leg_mm, "weld", 0, 40) / 1000
    k = c["tf"] + c["r"]
    h = c["h"] - 2 * k
    ph, py, pc = (0.9, 1.0, 0.75) if code == "AISC360" else (1 / 1.1, 1 / 1.1, 0.75)
    e = 0.5 if column_end else 1.0
    P = {
        "flange bending (J10.1)": ph * 6.25 * c["tf"] ** 2 * fy * e,
        "web yielding (J10.2)": py * fy * c["tw"] * ((2.5 if column_end else 5.0) * k + N),
        "web crippling (J10.3)": pc
        * 0.8
        * e
        * c["tw"] ** 2
        * (1 + 3 * N / c["h"] * (c["tw"] / c["tf"]) ** 1.5)
        * math.sqrt(E * fy * c["tf"] / c["tw"]),
        "web buckling (J10.5)": ph * 24 * c["tw"] ** 3 * math.sqrt(E * fy) / h * e,
    }
    a = min(abs(num(axial_column_N, "column axial force")) / (c["A"] * fy), 0.99)
    Vp = ph * 0.6 * fy * c["h"] * c["tw"] * (1.0 if a <= 0.4 else 1.4 - a)
    P["panel shear (J10.6)"] = Vp
    chk = {q: F / v for q, v in P.items()}
    out: dict = {}
    weak = min(v for q, v in P.items() if not q.startswith("panel"))
    if F > weak:
        bs = (min(c["b"], b["b"]) - c["tw"]) / 2
        need = max((F - weak) / (2 * (bs - c["r"]) * fy * ph), b["tf"] / 2, bs / (0.56 * math.sqrt(E / fy)))
        out["continuity_plates"] = {
            "width_m": bs,
            "thickness_m": next((q / 1000 for q in THICK if q / 1000 >= need), None),
            "pairs": 2,
        }
    if F > Vp:
        need = (F - Vp) / (ph * 0.6 * fy * c["h"])
        out["doubler_plate_m"] = next((q / 1000 for q in THICK if q / 1000 >= max(need, 0.006)), None)
    ok = all(
        v is not None
        for v in (
            out.get("continuity_plates", {"thickness_m": 1})["thickness_m"],
            out.get("doubler_plate_m", 1),
        )
    )
    return plain(
        {
            "code": code,
            "flange_force_N": F,
            "checks": chk,
            "utilization_unstiffened": max(chk.values()),
            **out,
            "status": "PASS" if ok else "FAIL",
            "notice": NOTICE,
        }
    )


def gusset_connection(
    brace: str,
    force_N: float,
    gusset_mm: float = 12,
    bolt_mm: float = 20,
    grade: str = "8.8",
    fy_Pa: float = 250e6,
    fu_Pa: float = 410e6,
    code: str = "IS800",
    free_length_m: float = 0.25,
    lines: int = 1,
) -> dict:
    """Bolted angle, double angle, tee or channel brace on a gusset plate, tension or compression."""
    s = section(brace)
    require(s["shape"] in ("L", "2L", "C", "2C", "T"), "Bolted gusset design covers angles, tees and channels")
    T, fy, fu = num(force_N, "force"), num(fy_Pa, "fy", 1e8, 1e9), num(fu_Pa, "fu", 1e8, 2e9)
    F, t = abs(T), num(gusset_mm, "gusset", 5, 60) / 1000
    d = num(bolt_mm, "bolt", 10, 40) / 1000
    d0 = _hole(d)
    nl = integer(lines, "bolt lines", 1, 3)
    p, e = math.ceil(3 * d / 0.005) * 0.005, math.ceil(1.7 * d0 / 0.005) * 0.005
    dbl = s["shape"] in ("2L", "2C")
    leg, tb = s["h"], (s["tf"] if s["shape"] == "T" else s["tw"])
    if s["shape"] == "T":
        leg = s["b"]
    require(leg >= (nl - 1) * p + 2 * e, "Connected leg too narrow for these bolts")
    A = s["A"]
    xb = {"L": s["b"] - s["cy"], "C": s["b"] - s["cy"], "2C": 0.02, "T": s["h"] - s["cz"]}.get(
        s["shape"]
    ) or angle_centroid(s)
    for n in range(2, 13):
        b1 = bolt_strength(bolt_mm, grade, min(t, tb * (2 if dbl else 1)), fu, e, p, code)
        cap = min(b1["shear_N"] * (2 if dbl else 1), b1["bearing_N"])
        nt = n * nl
        long = 1.0 if (n - 1) * p <= 15 * d or code != "IS800" else max(0.75, 1.075 - (n - 1) * p / (200 * d))
        r_b = F / (nt * cap * long)
        Lc = (n - 1) * p
        An = A - nl * d0 * tb * (2 if dbl else 1)
        if code == "IS800":  # 6.3.3
            w, bs = (s["b"] if s["shape"] == "L" else s.get("leg", s["b"])), leg / 2
            beta = min(max(1.4 - 0.076 * w / tb * fy / fu * (w + bs) / Lc, 0.7), 0.9 * fu * 1.1 / (fy * 1.25))
            Ago = max(A - leg * tb * (2 if dbl else 1), 0)
            Anc = leg * tb * (2 if dbl else 1) - nl * d0 * tb * (2 if dbl else 1)
            Tn, Tg = 0.9 * Anc * fu / 1.25 + beta * Ago * fy / 1.1, A * fy / 1.1
        else:
            Tn, Tg = 0.75 * An * max(0.6, 1 - xb / Lc) * fu, 0.9 * A * fy
        edge = max((leg - (nl - 1) * p) / 2, e)
        Tb = _block(tb, (n - 1) * p + e, edge, n - 0.5, 0.5, d0, fy, fu, code) * (2 if dbl else 1)
        we = min(2 * Lc * math.tan(math.radians(30)) + (nl - 1) * p, 60 * t + p)
        g = 1.1 if code == "IS800" else 1 / 0.9
        W = we * t * fy / g
        chk = {
            "bolts": r_b,
            "gusset Whitmore section": F / W,
            "gusset block shear": F / _block(t, (n - 1) * p + e, max((nl - 1) * p, e), n - 0.5, 0.5, d0, fy, fu, code),
        }
        if T > 0:
            chk |= {"member net section": F / min(Tn, Tg), "member block shear": F / Tb}
        else:
            lam = (
                0.65
                * num(free_length_m, "free length", 0.02, 3)
                / (t / math.sqrt(12))
                / (math.pi * math.sqrt(2e11 / fy))
            )
            q = 0.5 * (1 + 0.49 * (lam - 0.2) + lam * lam)
            chk["gusset buckling"] = F / (W * min(1.0, 1 / (q + math.sqrt(max(q * q - lam * lam, 0)))))
        if max(chk.values()) <= 1:
            q = F / 2 / max(we, 2 * e)
            legw = next((k for k in (5, 6, 8, 10, 12, 16) if weld_strength(k, fu, code) >= q), None)
            return plain(
                {
                    "status": "PASS",
                    "code": code,
                    "bolts_per_line": n,
                    "lines": nl,
                    "bolt_mm": bolt_mm,
                    "grade": grade,
                    "pitch_m": p,
                    "edge_m": e,
                    "gusset_m": t,
                    "whitmore_width_m": we,
                    "gusset_weld_leg_mm": legw,
                    "checks": chk,
                    "utilization": max(chk.values()),
                    "notice": NOTICE,
                }
            )
    bad = max(chk, key=chk.get)
    return plain(
        {
            "status": "FAIL",
            "checks": chk,
            "utilization": chk[bad],
            "reason": f"{bad} governs: change the gusset, bolts or member",
            "notice": NOTICE,
        }
    )


def angle_centroid(s: dict) -> float:
    """Distance from the gusset face to the centroid of one angle of a pair."""
    a, b, t = s["h"], s["leg"], s["tw"]
    return (b * t * b / 2 + (a - t) * t * t / 2) / (t * (a + b - t))


def web_cleat(
    beam: str,
    shear_N: float,
    cleat: str = "ISA100X100X10",
    bolt_mm: float = 20,
    grade: str = "8.8",
    fy_Pa: float = 250e6,
    fu_Pa: float = 410e6,
    code: str = "IS800",
) -> dict:
    """Double web cleats: bolts in double shear on the beam web and single shear on the support."""
    s, a = section(beam), section(cleat)
    require(a["shape"] == "L", "Cleat must be an angle")
    V, fy, fu = abs(num(shear_N, "shear")), num(fy_Pa, "fy", 1e8, 1e9), num(fu_Pa, "fu", 1e8, 2e9)
    d = num(bolt_mm, "bolt", 10, 40) / 1000
    d0 = _hole(d)
    p, e, t = math.ceil(3 * d / 0.005) * 0.005, math.ceil(1.7 * d0 / 0.005) * 0.005, a["tw"]
    clear = s["h"] - 2 * s["tf"] - 2 * s.get("r", 0) - 0.02
    g = a["b"] / 2 + 0.005
    for n in range(2, 16):
        h = (n - 1) * p + 2 * e
        if h > clear:
            break
        sy = sum(((k - (n - 1) / 2) * p) ** 2 for k in range(n))
        w, q = (bolt_strength(bolt_mm, grade, x, fu, e, p, code) for x in (min(s["tw"], 2 * t), t))
        R = V * math.hypot(1 / n, g * (n - 1) / 2 * p / sy)
        S = V / 2 * math.hypot(1 / n, g * (n - 1) / 2 * p / sy)
        fv = fy / math.sqrt(3) / 1.1 if code == "IS800" else 0.6 * fy
        chk = {
            "web bolts": R / min(2 * w["shear_N"], w["bearing_N"]),
            "support bolts": S / min(q["shear_N"], q["bearing_N"]),
            "cleat shear": V / (2 * h * t * fv),
            "web block shear": V / _block(s["tw"], h - e, e, n - 0.5, 0.5, d0, fy, fu, code),
        }
        if max(chk.values()) <= 1:
            return plain(
                {
                    "status": "PASS",
                    "code": code,
                    "cleats": f"2 x {a['name']}",
                    "length_m": h,
                    "web_bolts": n,
                    "support_bolts": 2 * n,
                    "bolt_mm": bolt_mm,
                    "checks": chk,
                    "utilization": max(chk.values()),
                    "notice": NOTICE,
                }
            )
    return plain(
        {
            "status": "FAIL",
            "reason": "No bolt arrangement fits the web; use larger bolts, thicker cleats or an end plate",
            "notice": NOTICE,
        }
    )


def seat_angle(
    beam: str,
    shear_N: float,
    bolt_mm: float = 20,
    grade: str = "8.8",
    fy_Pa: float = 250e6,
    fu_Pa: float = 410e6,
    code: str = "IS800",
    gap_m: float = 0.005,
) -> dict:
    """Unstiffened seat angle: web crippling, outstanding-leg bending and bolts."""
    s = section(beam)
    require(s["shape"] in ("I", "C"), "Seat design needs an I-section or channel")
    V, fy, fu = abs(num(shear_N, "shear")), num(fy_Pa, "fy", 1e8, 1e9), num(fu_Pa, "fu", 1e8, 2e9)
    g0 = 1.1 if code == "IS800" else 1.0
    b = V / (s["tw"] * fy / g0)  # stiff bearing taken at the web itself, without spread
    k = s["tf"] + s["r"]
    L = s["b"] + 0.05
    d = num(bolt_mm, "bolt", 10, 40) / 1000
    for a in (75, 90, 100, 110, 130, 150, 200):
        for t in (10, 12, 15, 18, 20, 25):
            if a < 75 or t > a / 6 or b + gap_m > a / 1000:
                continue
            ta = t / 1000
            b1 = max(b - k, ta)  # length on the seat after a 45 degree spread through the flange
            b2 = max(b1 + gap_m - 2 * ta, 0.0)  # part beyond the root of the angle
            M = max(V * b2 / b1 * b2 / 2, V * gap_m / 2)
            Mr = L * ta * ta / 4 * fy / 1.1 if code == "IS800" else 0.9 * L * ta * ta / 4 * fy
            shear = L * ta * fy / math.sqrt(3) / 1.1
            if M <= Mr and V <= shear:
                q = bolt_strength(bolt_mm, grade, ta, fu, 0.04, 3 * d, code)
                n = max(4, 2 * math.ceil(V / min(q["shear_N"], q["bearing_N"]) / 2))
                return plain(
                    {
                        "status": "PASS",
                        "code": code,
                        "seat": f"ISA{a}X{a}X{t}",
                        "length_m": L,
                        "bearing_m": b,
                        "bolts": n,
                        "bending_utilization": M / Mr,
                        "shear_utilization": V / shear,
                        "also_needed": "Top cleat for lateral stability",
                        "notice": NOTICE,
                    }
                )
    return plain(
        {
            "status": "FAIL",
            "reason": "Reaction too large for an unstiffened seat; stiffen it",
            "notice": NOTICE,
        }
    )


def hollow_joint(
    chord: str,
    brace: str,
    angle_deg: float,
    brace_force_N: float,
    fy_Pa: float = 355e6,
    kind: str = "T",
    gap_m: float = 0.03,
    chord_stress_ratio: float = 0.0,
    second_brace: str | None = None,
) -> dict:
    """Welded hollow-section T, Y, X, K or N joints to EN 1993-1-8 clause 7."""
    c, b = section(chord), section(brace)
    b2 = section(second_brace) if second_brace else b
    th = math.radians(num(angle_deg, "brace angle", 30, 90))
    fy, F, n = (
        num(fy_Pa, "fy", 1e8, 4.7e8),
        abs(num(brace_force_N, "brace force")),
        num(chord_stress_ratio, "chord stress ratio", 0, 1),
    )
    require(kind in ("T", "Y", "X", "K", "N"), "Joint kind must be T, Y, X, K or N")
    t0, si = c["tw"], math.sin(th)
    out = {}
    if c["shape"] == "PIPE":
        require(b["shape"] == "PIPE", "A circular chord here needs circular braces")
        g, be = c["h"] / 2 / t0, b["h"] / c["h"]
        kp = min(1.0, 1 - 0.3 * n * (1 + n))
        if kind in ("T", "Y"):
            out["chord face"] = g**0.2 * kp * fy * t0**2 / si * (2.8 + 14.2 * be * be)
        elif kind == "X":
            out["chord face"] = kp * fy * t0**2 / si * 5.2 / (1 - 0.81 * be)
        else:
            kg = g**0.2 * (1 + 0.024 * g**1.2 / (1 + math.exp(min(0.5 * gap_m / t0 - 1.33, 50))))
            out["chord face"] = kg * kp * fy * t0**2 / si * (1.8 + 10.2 * be)
        if b["h"] <= c["h"] - 2 * t0:
            out["punching"] = fy / math.sqrt(3) * t0 * math.pi * b["h"] * (1 + si) / (2 * si * si)
        valid = 0.2 <= be <= 1 and 10 <= c["h"] / t0 <= 50 and b["h"] / b["tw"] <= 50
    else:
        require(c["shape"] == "BOX", "Chord must be a hollow section")
        b0, h0, g = c["b"], c["h"], c["b"] / 2 / t0
        kn = lambda q: min(1.3 - 0.4 * n / q, 1.0)
        bi, hi = b["b"], b["h"]
        if kind in ("T", "Y", "X"):
            be, eta = bi / b0, hi / b0
            q = min(be, 0.85)
            face = kn(be) * fy * t0**2 / ((1 - q) * si) * (2 * eta / si + 4 * math.sqrt(1 - q))
            if b["shape"] == "PIPE":
                face *= math.pi / 4
            side = fy * t0 / si * (2 * hi / si + 10 * t0)
            if kind == "X":
                lam = 3.46 * (h0 / t0 - 2) * math.sqrt(1 / si) / (math.pi * math.sqrt(2.1e11 / fy))
                p = 0.5 * (1 + 0.21 * (lam - 0.2) + lam**2)
                side *= 0.8 * min(1.0, 1 / (p + math.sqrt(max(p * p - lam * lam, 0)))) * si
            out["chord face"] = face if be <= 0.85 else face + (side - face) * (be - 0.85) / 0.15
        else:
            be = (bi + b2["b"] + hi + b2["h"]) / (4 * b0)
            out["chord face"] = 8.9 * kn(be) * fy * t0**2 * math.sqrt(g) / si * (bi + b2["b"] + hi + b2["h"]) / (4 * b0)
            al = math.sqrt(1 / (1 + 4 * gap_m**2 / (3 * t0**2)))
            out["chord shear"] = (2 * h0 + al * b0) * t0 * fy / math.sqrt(3) / si
        if b["shape"] == "BOX":
            bf = min(10 / (b0 / t0) * fy * t0 / (fy * b["tw"]) * bi, bi)
            out["brace effective width"] = fy * b["tw"] * (2 * hi - 4 * b["tw"] + 2 * bf)
            bep = min(10 / (b0 / t0) * bi, bi)
            if bi <= b0 - 2 * t0:
                out["punching"] = fy * t0 / (math.sqrt(3) * si) * (2 * hi / si + 2 * bep)
        valid = bi / b0 >= 0.25 and b0 / t0 <= 35 and h0 / t0 <= 35
    cap = min(out.values())
    return plain(
        {
            "strengths_N": out,
            "governing": min(out, key=out.get),
            "utilization": F / cap,
            "within_validity_range": valid,
            "full_strength_weld_throat_m": 1.1 * b["tw"],
            "status": "PASS" if F <= cap and valid else "FAIL",
            "notice": NOTICE,
        }
    )
