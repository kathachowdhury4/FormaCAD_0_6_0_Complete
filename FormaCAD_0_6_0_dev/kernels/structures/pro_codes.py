"""Further national codes, timber and aluminium member design.

Steel: AS 4100, CSA S16, BS 5950-1, GB 50017, NBR 8800, Taiwan LRFD, SP 16, AIJ 2005, NTC Mexico (doubly symmetric sections).
Concrete: AS 3600, CSA A23.3, BS 8110, GB 50010, NBR 6118, NZS 3101, SP 63, NTC Mexico, AIJ (rectangular sections).
Timber: EN 1995-1-1, NDS 2018 (LRFD), IS 883. Aluminium: EN 1999-1-1, ADM 2020.
"""

from __future__ import annotations

import math

import numpy as np

from kernels.structures.engine import plain
from kernels.structures.pro_concrete import pick_bars
from kernels.structures.pro_codes_world import (
    E_WORLD,
    RC_WORLD,
    STEEL_WORLD,
    effective_area,
    japanese_beam,
    plate_limits,
    rc_block,
    rc_minimum,
    rc_shear,
    steel_capacity,
)
from kernels.structures.pro_sections import section
from kernels.structures.pro_steel import critical_moment, torsion_modulus
from kernels.structures.schema import ModelError, num, obj, require

NOTICE = (
    "Equations are written from published design literature, not from a licensed copy of the code. Confirm edition, amendments, "
    "partial factors and national choices with a qualified engineer in that country."
)
STEEL_CODES = ("AS4100", "CSAS16", "BS5950", "GB50017", *STEEL_WORLD)
RC_MORE = ("AS3600", "CSAA23", "BS8110", "GB50010", *RC_WORLD)


def _slender_ok(s: dict, fy: float, code: str) -> tuple:
    """Plasticity limits for flange outstand and web; returns class-like flags compact, yield."""
    f = fy / 1e6
    if code in STEEL_WORLD:
        q = plate_limits(code, s["shape"], E_WORLD[code], fy)
        if s["shape"] == "PIPE":
            return s["h"] / s["tw"] <= q[0], s["h"] / s["tw"] <= q[1]
        fl = (s["b"] - 2 * s["tw"]) / s["tf"] if s["shape"] == "BOX" else s["b"] / 2 / s["tf"]
        w = (s["h"] - 2 * s["tf"]) / s["tw"]
        return fl <= q[0][0] and w <= q[1][0], fl <= q[0][1] and w <= q[1][1]
    if s["shape"] == "PIPE":
        r = s["h"] / s["tw"]
        a, b = {
            "AS4100": (50 * 250 / f, 120 * 250 / f),
            "CSAS16": (13000 / f, 66000 / f),
            "BS5950": (40 * 275 / f, 140 * 275 / f),
            "GB50017": (50 * 235 / f, 100 * 235 / f),
        }[code]
        return r <= a, r <= b
    if s["shape"] == "BOX":
        fl, w = (s["b"] - 2 * s["tw"]) / s["tf"], (s["h"] - 2 * s["tf"]) / s["tw"]
        lf = {
            "AS4100": (30 * math.sqrt(250 / f), 40 * math.sqrt(250 / f)),
            "CSAS16": (525 / math.sqrt(f), 670 / math.sqrt(f)),
            "BS5950": (28 * math.sqrt(275 / f), 40 * math.sqrt(275 / f)),
            "GB50017": (30 * math.sqrt(235 / f), 40 * math.sqrt(235 / f)),
        }[code]
    else:
        fl, w = (s["b"] - s["tw"]) / 2 / s["tf"], (s["h"] - 2 * s["tf"]) / s["tw"]
        if code == "CSAS16":
            fl = s["b"] / 2 / s["tf"]
        lf = {
            "AS4100": (9 * math.sqrt(250 / f), 16 * math.sqrt(250 / f)),
            "CSAS16": (170 / math.sqrt(f), 200 / math.sqrt(f)),
            "BS5950": (10 * math.sqrt(275 / f), 15 * math.sqrt(275 / f)),
            "GB50017": (11 * math.sqrt(235 / f), 15 * math.sqrt(235 / f)),
        }[code]
    lw = {
        "AS4100": (82 * math.sqrt(250 / f), 115 * math.sqrt(250 / f)),
        "CSAS16": (1700 / math.sqrt(f), 1900 / math.sqrt(f)),
        "BS5950": (100 * math.sqrt(275 / f), 120 * math.sqrt(275 / f)),
        "GB50017": (72 * math.sqrt(235 / f), 124 * math.sqrt(235 / f)),
    }[code]
    return fl <= lf[0] and w <= lw[0], fl <= lf[1] and w <= lw[1]


def international_steel(
    profile: str,
    code: str,
    fy_Pa: float,
    length_m: float,
    actions: list,
    ky: float = 1.0,
    kz: float = 1.0,
    llt_m: float | None = None,
    moment_factor: float = 1.0,
    E_Pa: float | None = None,
    fu_Pa: float | None = None,
    duration: str = "long",
) -> dict:
    """Check an I, box or pipe member for ``[N, Vy, Vz, T, My, Mz]``; tension positive, y the major axis."""
    require(code in STEEL_CODES, "Code must be one of " + ", ".join(STEEL_CODES))
    s = section(profile)
    require(s["shape"] in ("I", "BOX", "PIPE"), "These codes are available for I-sections, boxes and pipes")
    fy, L = num(fy_Pa, "fy", 1.5e8, 7e8), num(length_m, "length", 1e-3, 100)
    E = num(
        E_Pa or {"AS4100": 2.0e11, "CSAS16": 2.0e11, "BS5950": 2.05e11, "GB50017": 2.06e11, **E_WORLD}[code],
        "E",
        1e11,
        3e11,
    )
    G, fu = E / 2.6, num(fu_Pa or 1.35 * fy, "fu", fy, 1.2e9)
    N, Vy, Vz, T, My, Mz = (num(v, "action") for v in actions)
    Lb = num(llt_m or L, "unbraced length", 1e-3, 100)
    A, ry, rz = s["A"], math.sqrt(s["Iy"] / s["A"]), math.sqrt(s["Iz"] / s["A"])
    comp, noncomp = _slender_ok(s, fy, code)
    note = [] if comp else ["not compact: elastic modulus used"] if noncomp else []
    if not noncomp:
        return plain(
            {
                "code": code,
                "status": "NOT COVERED",
                "reason": "Slender section: use IS 800, AISC 360 or EC3 design here",
                "notice": NOTICE,
            }
        )
    Zy, Zz = (s["Zy"], s["Zz"]) if comp else (s["Wy"], s["Wz"])
    lam = [ky * L / ry, kz * L / rz]
    I = s["shape"] == "I"
    hot = s.get("rolled", True)
    require(duration in ("long", "short"), "Duration long or short")
    if code == "TWLRFD" and s["shape"] == "BOX" and not hot:
        return plain(
            {
                "code": code,
                "status": "NOT COVERED",
                "reason": "Welded box columns have their own curves",
                "notice": NOTICE,
            }
        )
    Ae = effective_area(s, code, E, fy)
    if N < 0 and Ae < s["A"]:
        note.append("web beyond the compression limit: effective area used")
    if code in STEEL_WORLD:
        cf = num(moment_factor, "moment factor", 1, 3)
        cap, tau_world, more = steel_capacity(s, code, fy, fu, E, lam, Lb, (Zy, Zz), cf, duration == "short")
        note += more
    elif code == "AS4100":  # clauses 5, 6, 7
        phi = 0.9
        ab = [0.0 if I and s["tf"] <= 0.04 else 1.0 if I else -0.5] * 2
        Nc = []
        for sl, a in zip(lam, ab, strict=True):
            ln = max(sl * math.sqrt(fy / 250e6), 1e-6)
            aa = 2100 * (ln - 13.5) / (ln * ln - 15.3 * ln + 2050)
            la = max(ln + aa * a, 1e-6)
            eta = max(0.00326 * (la - 13.5), 0)
            xi = ((la / 90) ** 2 + 1 + eta) / (2 * (la / 90) ** 2)
            ac = min(xi * (1 - math.sqrt(max(1 - (90 / (xi * la)) ** 2, 0))), 1.0)
            Nc.append(phi * ac * Ae * fy)
        Nt = min(phi * A * fy, phi * 0.85 * A * fu)
        Ms, Mzc = Zy * fy, min(Zz, 1.5 * s["Wz"]) * fy
        if I:
            Mo = critical_moment(s, E, G, Lb)
            As = 0.6 * (math.sqrt((Ms / Mo) ** 2 + 3) - Ms / Mo)
            Mb = min(Ms, num(moment_factor, "moment factor", 1, 3.5) * As * Ms)
        else:
            Mb = Ms
        cap = {
            "Nt": Nt,
            "Ncy": Nc[0],
            "Ncz": Nc[1],
            "My": phi * Ms,
            "Mb": phi * Mb,
            "Mz": phi * Mzc,
            "Vz": phi * 0.6 * fy * _aw(s),
        }
    elif code == "CSAS16":  # clauses 13
        phi = 0.9
        nn = 1.34
        Nc = []
        for sl in lam:
            q = sl / math.pi * math.sqrt(fy / E)
            Nc.append(phi * Ae * fy * (1 + q ** (2 * nn)) ** (-1 / nn))
        Mp = Zy * fy
        Mb = Mp
        if I:
            Mu = critical_moment(s, E, G, Lb, num(moment_factor, "moment factor", 1, 2.5))
            Mb = min(Mp, 1.15 * Mp * (1 - 0.28 * Mp / Mu)) if Mu > 0.67 * Mp else Mu
        cap = {
            "Nt": min(phi * A * fy, 0.75 * A * fu),
            "Ncy": Nc[0],
            "Ncz": Nc[1],
            "My": phi * Mp,
            "Mb": phi * Mb,
            "Mz": phi * min(Zz, 1.5 * s["Wz"]) * fy,
            "Vz": phi * 0.66 * fy * _aw(s),
        }
    elif code == "BS5950":  # Annex B and C
        py = fy
        if I:
            a = (2.0, 3.5) if s["h"] / s["b"] > 1.2 and s["tf"] <= 0.04 else (3.5, 5.5)
        else:
            a = (2.0, 2.0) if hot else (5.5, 5.5)
        Nc = []
        for sl, r in zip(lam, a, strict=True):
            l0 = 0.2 * math.pi * math.sqrt(E / py)
            eta = max(r * (sl - l0) / 1000, 0)
            pe = math.pi**2 * E / max(sl, 1e-6) ** 2
            ph = (py + (eta + 1) * pe) / 2
            Nc.append(Ae * pe * py / (ph + math.sqrt(ph * ph - pe * py)))
        Mc = min(Zy, 1.2 * s["Wy"]) * py
        Mb = Mc
        if I:
            Mcr = critical_moment(s, E, G, Lb)
            lt = math.sqrt(math.pi**2 * E / py) * math.sqrt(Zy * py / Mcr)
            l0 = 0.4 * math.sqrt(math.pi**2 * E / py)
            eta = max((7.0 if hot else 8.0) * (lt - l0) / 1000, 0)
            pe = math.pi**2 * E / lt**2
            ph = (py + (eta + 1) * pe) / 2
            pb = min(pe * py / (ph + math.sqrt(ph * ph - pe * py)), py)
            Mb = min(Mc, pb * Zy * num(moment_factor, "moment factor", 1, 2.5))
        cap = {
            "Nt": min(A * py, 1.1 * A * fu / 1.2),
            "Ncy": Nc[0],
            "Ncz": Nc[1],
            "My": Mc,
            "Mb": Mb,
            "Mz": min(Zz, 1.2 * s["Wz"]) * py,
            "Vz": 0.6 * py * _aw(s),
        }
    else:  # GB 50017-2017: design strength f = fy/1.09 approximately
        f = fy / 1.09
        cv = ("a", "b") if I and s["h"] / s["b"] > 1.25 else ("b", "c") if I else ("a", "a") if hot else ("b", "b")
        Nc = []
        for sl, c in zip(lam, cv, strict=True):
            q = sl / math.pi * math.sqrt(fy / E)
            a1, a2, a3 = {
                "a": (0.41, 0.986, 0.152),
                "b": (0.65, 0.965, 0.300),
                "c": (0.73, 0.906 if q <= 1.05 else 1.216, 0.595 if q <= 1.05 else 0.302),
            }[c]
            if q <= 0.215:
                ph = 1 - a1 * q * q
            else:
                r = a2 + a3 * q + q * q
                ph = (r - math.sqrt(r * r - 4 * q * q)) / (2 * q * q)
            Nc.append(ph * Ae * f)
        gx, gy = (1.05, 1.20) if I else (1.05, 1.05) if s["shape"] == "BOX" else (1.15, 1.15)
        Mc = gx * s["Wy"] * f
        Mb = Mc
        if I:
            pb = critical_moment(s, E, G, Lb, num(moment_factor, "moment factor", 1, 2.5)) / (s["Wy"] * fy)
            if pb > 0.6:
                pb = min(1.07 - 0.282 / pb, 1.0)
            Mb = min(Mc, pb * s["Wy"] * f)
        cap = {
            "Nt": min(A * f, 0.7 * A * fu),
            "Ncy": Nc[0],
            "Ncz": Nc[1],
            "My": Mc,
            "Mb": Mb,
            "Mz": gy * s["Wz"] * f,
            "Vz": 0.58 * f * _aw(s),
        }
    a = max(-N, 0) / min(cap["Ncy"], cap["Ncz"]) if N < 0 else N / cap["Nt"]
    amp = ampz = 1.0
    if N < 0:
        amp, ampz = (
            1 / max(1 - -N / (0.9 * math.pi**2 * E * i / (k * L) ** 2), 0.05) for i, k in ((s["Iy"], ky), (s["Iz"], kz))
        )
    R = {
        "axial": a,
        "bending": abs(My) / cap["Mb"],
        "minor bending": abs(Mz) / cap["Mz"],
        "shear": abs(Vz) / cap["Vz"],
        "interaction": a + amp * abs(My) / cap["Mb"] + ampz * abs(Mz) / cap["Mz"],
    }
    tau = {
        "AS4100": 0.9 * 0.6 * fy,
        "CSAS16": 0.9 * 0.6 * fy,
        "BS5950": 0.6 * fy,
        "GB50017": 0.58 * fy / 1.09,
    }.get(code) or tau_world
    cap |= {"Vy": tau * _aw_minor(s), "T": tau * torsion_modulus(s, comp)}
    _side_checks(R, cap, Vy, T)
    u = max(R.values())
    return plain(
        {
            "code": code,
            "profile": s["name"],
            "capacity": cap,
            "checks": R,
            "utilization": u,
            "status": "PASS" if u <= 1 else "FAIL",
            "notes": [
                *note,
                "The interaction is a linear sum with elastic amplification about each axis",
            ],
            "notice": NOTICE,
        }
    )


def _aw_minor(s: dict) -> float:
    return {"BOX": 2 * s["b"] * s["tf"], "PIPE": 0.6 * s["A"]}.get(s["shape"], 2 * s["b"] * s["tf"])


def _side_checks(R: dict, cap: dict, Vy: float, T: float) -> None:
    """Minor-axis shear, and torsion combined with shear and bending through the yield criterion."""
    R["minor shear"] = abs(Vy) / cap["Vy"]
    if T:
        v, t = max(R["shear"], R["minor shear"]), abs(T) / cap["T"]
        R["torsion with shear and bending"] = max(v + t, R["interaction"] + (v + t) ** 2 - v**2)


def _aw(s: dict) -> float:
    return {"BOX": 2 * s["h"] * s["tw"], "PIPE": 0.6 * s["A"]}.get(s["shape"], s["h"] * s["tw"])


RC_DATA = {
    # stress factor and depth factor functions of fc in MPa; phi or material factors; neutral axis limit
    "AS3600": lambda f: (max(0.85 - 0.0015 * f, 0.67), max(0.97 - 0.0025 * f, 0.67), 0.85, 0.85, 0.36),
    "CSAA23": lambda f: (0.65 * max(0.85 - 0.0015 * f, 0.67), max(0.97 - 0.0025 * f, 0.67), 0.85, 1.0, 0.50),
    "BS8110": lambda f: (0.67 / 1.5, 0.9, 1 / 1.15, 1.0, 0.50),
    "GB50010": lambda f: (
        (0.76 * f * 0.88 * (1.0 if f <= 40 else 1 - 0.13 * (f - 40) / 40) / 1.4) / f,
        0.8,
        1 / 1.1,
        1.0,
        0.518,
    ),
}


def international_beam(
    b_m: float,
    h_m: float,
    cover_m: float,
    moment_Nm: float,
    shear_N: float,
    fc_Pa: float,
    fy_Pa: float,
    code: str,
    axial_N: float = 0.0,
    fyv_Pa: float | None = None,
    duration: str = "long",
) -> dict:
    """Rectangular beam bending and shear. ``fc`` is the cylinder strength, or the cube strength for BS 8110, GB 50010 and SP 63."""
    require(code in RC_MORE, "Code must be one of " + ", ".join(RC_MORE))
    require(duration in ("long", "short"), "Duration long or short")
    b, h, c = num(b_m, "width", 0.1, 5), num(h_m, "depth", 0.15, 10), num(cover_m, "cover", 0.015, 0.15)
    f, fy, M, V = (
        num(fc_Pa, "concrete strength", 1.5e7, 8e7) / 1e6,
        num(fy_Pa, "fy", 2e8, 6e8),
        abs(num(moment_Nm, "moment")),
        abs(num(shear_N, "shear")),
    )
    fv = num(fyv_Pa or min(fy, 5e8), "stirrup yield", 2e8, 6e8)
    if code in RC_WORLD:
        require(f <= (50 if code == "NBR6118" else 60), "Concrete strength outside the range written for this code")
    if code == "AIJRC":
        q = japanese_beam(b, h - c - 0.02, M, V, f, fy / 1e6, fv / 1e6, duration == "short")
        return _beam_result(
            code,
            b,
            h,
            c,
            q["As"],
            0.0,
            q["minimum"],
            q["asv"],
            q["smax"],
            V,
            q["Vc"],
            q["Vm"],
            axial_N,
            f,
            q["bending_ok"],
        )
    a1, g, ks, phi, kmax = rc_block(code, f, fy / 1e6) if code in RC_WORLD else RC_DATA[code](f)
    d = h - c - 0.02
    fcd, fsd = a1 * f * 1e6, fy * ks if code != "AS3600" else fy
    if code == "AS3600":
        fsd, phi = fy, 0.85
    x = kmax * d
    Ml = phi * fcd * b * g * x * (d - g * x / 2)
    Asc = 0.0
    if M <= Ml:
        a = d * (1 - math.sqrt(max(1 - 2 * M / (phi * fcd * b * d * d), 0)))
        As = fcd * b * a / fsd
    else:
        dc = c + 0.02
        fs = min(fsd, 2e11 * (0.003 if code in ("NZS3101", "NTCCMX") else 0.0033) * (1 - dc / x))
        require(fs > fcd, "Section too shallow for compression steel")
        Asc = (M - Ml) / (phi * (fs - fcd) * (d - dc))
        As = (fcd * b * g * x + Asc * (fs - fcd)) / fsd
    mn = {
        "AS3600": 0.2 * (h / d) ** 2 * 0.6 * math.sqrt(f) / (fy / 1e6) * b * d,
        "CSAA23": 0.2 * math.sqrt(f) * b * h / (fy / 1e6),
        "BS8110": 0.0013 * b * h,
        "GB50010": max(0.002, 0.45 * 0.395 * f**0.55 * 0.88 / 1.4 / (fy / 1.1 / 1e6)) * b * h,
    }.get(code) or rc_minimum(code, f, fy / 1e6, b, h, d)
    As = max(As, mn)
    r = As / (b * d)
    if code in RC_WORLD:
        vcd, Vm, lo, need, smax = rc_shear(code, f, fv / 1e6, b, d, r, V)
    elif code == "AS3600":  # 8.2.4 simplified: kv = 0.15, 36 degree truss
        ph, dv = 0.75, max(0.72 * h, 0.9 * d)
        Vc, cot = 0.15 * min(math.sqrt(f), 8) * 1e6 * b * dv, 1 / math.tan(math.radians(36))
        Vm = 0.55 * f * 1e6 * b * dv * cot / (1 + cot * cot) * ph
        lo = 0.08 * math.sqrt(f) / (fv / 1e6) * b
        need = max(V / ph - Vc, 0) / (fv * dv * cot)
        vcd, smax = ph * Vc, min(0.5 * h, 0.3)
    elif code == "CSAA23":  # 11.3.6.3 simplified: beta 0.18, 35 degrees
        dv = max(0.9 * d, 0.72 * h)
        Vc, cot = 0.65 * 0.18 * min(math.sqrt(f), 8) * 1e6 * b * dv, 1 / math.tan(math.radians(35))
        Vm, lo = 0.25 * 0.65 * f * 1e6 * b * dv, 0.06 * math.sqrt(f) / (fv / 1e6) * b
        need = max(V - Vc, 0) / (0.85 * fv * dv * cot)
        vcd, smax = Vc, min(0.7 * dv, 0.6)
    elif code == "BS8110":  # Table 3.8
        vc = 0.79 * min(100 * r, 3) ** (1 / 3) * max(0.4 / d, 1) ** 0.25 / 1.25 * (min(max(f, 25), 40) / 25) ** (1 / 3)
        Vc = vc * 1e6 * b * d
        Vm = min(0.8 * math.sqrt(f), 5) * 1e6 * b * d
        lo = 0.4e6 * b / (0.95 * fv)
        need = 0.0 if V <= Vc + 0.4e6 * b * d else (V - Vc) / (0.95 * fv * d)
        vcd, smax = Vc, 0.75 * d
    else:  # GB 50010-2010 6.3.4
        ft = 0.395 * f**0.55 * 0.88 / 1.4 * (1.0 if f <= 45 else 0.98) * 1e6
        Vc, Vm = 0.7 * ft * b * d, 0.25 * fcd * b * d
        lo = 0.24 * ft / (fv / 1.1) * b
        need = max(V - Vc, 0) / (fv / 1.1 * d)
        vcd, smax = Vc, 0.2 if h <= 0.5 else 0.25
    return _beam_result(code, b, h, c, As, Asc, mn, max(need, lo), smax, V, vcd, Vm, axial_N, f, True)


def _beam_result(code, b, h, c, As, Asc, mn, asv, smax, V, vcd, Vm, axial_N, f, bending_ok) -> dict:
    for q in (8, 10, 12, 16):
        s = min(2 * math.pi * (q / 1000) ** 2 / 4 / asv, smax)
        if s >= 0.075:
            break
    s = math.floor(s / 0.025 + 1e-9) * 0.025
    try:
        bars = pick_bars(As, b, c + 0.008)
        top = pick_bars(Asc, b, c + 0.008) if Asc else None
    except ModelError:
        bars = top = None
    ok = bending_ok and bars is not None and V <= Vm and s >= 0.05 and As <= 0.04 * b * h
    out = {
        "code": code,
        "tension_required_m2": As,
        "compression_required_m2": Asc,
        "minimum_m2": mn,
        "bars": bars,
        "top_bars": top,
        "stirrups": {"diameter_mm": q, "legs": 2, "spacing_m": s},
        "concrete_shear_N": vcd,
        "maximum_shear_N": Vm,
        "status": "PASS" if ok else "FAIL",
        "notice": NOTICE,
    }
    if abs(num(axial_N, "axial force")) > 0.1 * f * 1e6 * b * h:
        out["status"], out["reason"] = "FAIL", "Axial force too large for beam design"
    return plain(out)


# ------------------------------------------------------------ timber

TIMBER = {  # characteristic N/mm2 (EN 338, EN 14080): fmk, ft0k, fc0k, fvk, fc90k, E0mean, E005
    "C16": (16, 8.5, 17, 3.2, 2.2, 8000, 5400),
    "C24": (24, 14.5, 21, 4.0, 2.5, 11000, 7400),
    "C30": (30, 19, 24, 4.0, 2.7, 12000, 8000),
    "D30": (30, 18, 24, 3.9, 5.3, 11000, 9200),
    "D40": (40, 24, 27, 4.2, 5.5, 13000, 10900),
    "GL24h": (24, 19.2, 24, 3.5, 2.5, 11500, 9600),
    "GL28h": (28, 22.3, 28, 3.5, 2.5, 12600, 10500),
    "GL32h": (32, 25.6, 32, 3.5, 2.5, 14200, 11800),
}
NDS = {  # reference values psi: Fb, Ft, Fv, Fc, Fcp, E, Emin
    "DF-L No.1": (1000, 675, 180, 1500, 625, 1.7e6, 6.2e5),
    "DF-L No.2": (900, 575, 180, 1350, 625, 1.6e6, 5.8e5),
    "SPF No.2": (875, 450, 135, 1150, 425, 1.4e6, 5.1e5),
    "24F-1.8E": (2400, 1100, 265, 1600, 650, 1.8e6, 9.5e5),
}
IS883 = {
    "A": (18.0, 1.05, 11.7, 4.0, 12600),
    "B": (12.0, 0.64, 7.8, 2.5, 9800),
    "C": (8.5, 0.49, 4.9, 1.1, 5600),
}  # bending, shear, compression, perp, E


def timber_member(
    b_m: float,
    h_m: float,
    length_m: float,
    grade: str,
    actions: list,
    code: str = "EC5",
    llt_m: float | None = None,
    service_class: int = 1,
    duration: str = "medium",
    ky: float = 1.0,
    kz: float = 1.0,
    bearing_N: float = 0.0,
    bearing_m: float = 0.1,
    w_service_N_m: float = 0.0,
    torsion_Nm: float = 0.0,
) -> dict:
    """Rectangular timber member for ``[N, V, My, Mz]``; tension positive, depth ``h`` along the bending plane."""
    b, h, L = num(b_m, "width", 0.02, 2), num(h_m, "depth", 0.04, 4), num(length_m, "length", 0.1, 60)
    N, V, My, Mz = (num(v, "action") for v in actions)
    A, Wy, Wz, iy, iz = b * h, b * h * h / 6, h * b * b / 6, h / math.sqrt(12), b / math.sqrt(12)
    sN, sy, sz, tau = N / A, abs(My) / Wy, abs(Mz) / Wz, 1.5 * abs(V) / A
    Lb = num(llt_m or L, "unbraced length", 0.01, 60)
    if code == "EC5":
        require(grade in TIMBER, "Grade must be one of " + ", ".join(TIMBER))
        fm, ft, fc, fv, fp, E, E5 = (v * 1e6 for v in TIMBER[grade])
        gl = grade.startswith("GL")
        tab = {1: (0.6, 0.7, 0.8, 0.9, 1.1), 2: (0.6, 0.7, 0.8, 0.9, 1.1), 3: (0.5, 0.55, 0.65, 0.7, 0.9)}
        durs = ("permanent", "long", "medium", "short", "instantaneous")
        require(service_class in tab and duration in durs, "Service class 1 to 3 and duration " + ", ".join(durs))
        kd = tab[service_class][durs.index(duration)] / (1.25 if gl else 1.3)
        kh = (
            min((0.6 / h) ** 0.1, 1.1)
            if gl and h < 0.6
            else min((0.15 / h) ** 0.2, 1.3)
            if not gl and h < 0.15
            else 1.0
        )
        fmd, ftd, fcd, fvd, fpd = fm * kh * kd, ft * kd, fc * kd, fv * kd, fp * kd
        kcr = 0.67
        smc = 0.78 * b * b / (h * 0.9 * Lb) * E5
        lr = math.sqrt(fm / smc)
        kcrit = 1.0 if lr <= 0.75 else 1.56 - 0.75 * lr if lr <= 1.4 else 1 / lr**2
        bc = 0.1 if gl else 0.2
        kc = []
        for k, i in ((ky, iy), (kz, iz)):
            q = k * L / i / math.pi * math.sqrt(fc / E5)
            p = 0.5 * (1 + bc * (q - 0.3) + q * q)
            kc.append(min(1.0, 1 / (p + math.sqrt(max(p * p - q * q, 0)))))
        R = {
            "shear 6.1.7": tau / kcr / fvd,
            "bending 6.1.6": max(sy / fmd + 0.7 * sz / fmd, 0.7 * sy / fmd + sz / fmd),
            "lateral buckling 6.3.3": sy / (kcrit * fmd),
        }
        if N < 0:
            c = -sN
            R["compression 6.3.2"] = max(
                c / (kc[0] * fcd) + sy / fmd + 0.7 * sz / fmd, c / (kc[1] * fcd) + 0.7 * sy / fmd + sz / fmd
            )
            R["combined 6.3.3(6)"] = (sy / (kcrit * fmd)) ** 2 + c / (kc[1] * fcd)
        elif N > 0:
            R["tension 6.2.3"] = sN / ftd + sy / fmd + 0.7 * sz / fmd
        if bearing_N:
            R["bearing 6.1.5"] = abs(bearing_N) / (b * (bearing_m + min(0.03, bearing_m))) / fpd
        kdef = {1: 0.6, 2: 0.8, 3: 2.0}[service_class]
        wf = 5 * w_service_N_m * L**4 / (384 * E * b * h**3 / 12) * (1 + kdef)
        lim = L / 200
    elif code == "NDS":
        require(grade in NDS, "Grade must be one of " + ", ".join(NDS))
        psi = 6894.757
        Fb, Ft, Fv, Fc, Fp, E, Em = (v * psi for v in NDS[grade])
        lam = {"permanent": 0.6, "long": 0.7, "medium": 0.8, "short": 1.0, "instantaneous": 1.0}[duration]
        wet = service_class == 3
        gl = grade.startswith("24F")
        CF = 1.0 if gl else float(np.interp(h, [0.089, 0.14, 0.184, 0.235, 0.286], [1.5, 1.3, 1.2, 1.1, 1.0]))
        fb, fc = Fb * CF * 2.54 * 0.85 * lam * (0.85 if wet else 1), Fc * 2.40 * 0.90 * lam * (0.8 if wet else 1)
        ftd, fvd, fpd = (
            Ft * 2.70 * 0.80 * lam,
            Fv * 2.88 * 0.75 * lam * (0.97 if wet else 1),
            Fp * 1.67 * 0.90 * (0.67 if wet else 1),
        )
        Emn = Em * 1.76 * 0.85
        RB = math.sqrt(1.63 * Lb * h / b**2 + 3 * h * h / b**2)
        r = 1.2 * Emn / RB**2 / fb
        CL = (1 + r) / 1.9 - math.sqrt(((1 + r) / 1.9) ** 2 - r / 0.95)
        c_ = 0.9 if gl else 0.8
        CP, FE = [], []
        for k, dd in ((ky, h), (kz, b)):
            fe = 0.822 * Emn / (k * L / dd) ** 2
            r = fe / fc
            CP.append((1 + r) / (2 * c_) - math.sqrt(((1 + r) / (2 * c_)) ** 2 - r / c_))
            FE.append(fe)
        R = {"shear 3.4": tau / fvd, "bending 3.3": sy / (fb * CL) + sz / fb}
        if N < 0:
            c = -sN
            f = min(CP) * fc
            amp = lambda q: max(1 - c / q, 1e-3)
            R["compression 3.9.2"] = (
                (c / f) ** 2
                + sy / (fb * CL * amp(FE[0]))
                + sz / (fb * max(1 - c / FE[1] - (sy / (1.2 * Emn / RB**2)) ** 2, 1e-3))
            )
            R["axial 3.6"] = c / f
        elif N > 0:
            R["tension 3.9.1"] = sN / ftd + sy / fb
        if bearing_N:
            R["bearing 3.10"] = abs(bearing_N) / (b * bearing_m) / fpd
        wf, lim = 5 * w_service_N_m * L**4 / (384 * E * b * h**3 / 12) * 1.5, L / 240
    else:
        require(
            code == "IS883" and grade in IS883,
            "Timber code must be EC5, NDS or IS883; IS 883 groups are A, B and C",
        )
        fb, fv, fc, fp, E = (v * 1e6 for v in IS883[grade])
        k3 = 0.81 * (h * h + 0.0894) / (h * h + 0.0550) if h > 0.3 else 1.0
        S = max(ky * L / h, kz * L / b)
        K8 = 0.702 * math.sqrt(E / fc)
        cp = fc if S <= 11 else fc * (1 - (S / K8) ** 4 / 3) if S <= K8 else 0.329 * E / S**2
        R = {"shear 7.5.6": tau / fv, "bending 7.5.3": (sy / k3 + sz) / fb}
        if S > 50:
            R["slenderness 7.6"] = S / 50
        if N:
            R["combined 7.7"] = (-sN / cp if N < 0 else sN / fb) + (sy + sz) / fb
        if bearing_N:
            R["bearing 7.5.7"] = abs(bearing_N) / (b * bearing_m) / fp
        wf, lim = 5 * w_service_N_m * L**4 / (384 * E * b * h**3 / 12), L / 240
    if num(torsion_Nm, "torsion"):
        lo, hi = min(b, h), max(b, h)
        tt = abs(torsion_Nm) * (3 + 1.8 * lo / hi) / (hi * lo * lo)
        fs = {"EC5": lambda: fvd, "NDS": lambda: fvd, "IS883": lambda: fv}[code]()
        ks = min(1 + 0.05 * hi / lo, 1.3) if code == "EC5" else 1.0  # EN 1995-1-1 6.1.8 as amended in 2014
        R["torsion with shear"] = tt / (ks * fs) + (tau / fs) ** 2
    if w_service_N_m:
        R["final deflection"] = abs(wf) / lim
    u = max(R.values())
    gov = max(R, key=R.get)
    return plain(
        {
            "code": code,
            "grade": grade,
            "size_m": [b, h],
            "checks": R,
            "governing": gov,
            "utilization": u,
            "status": "PASS" if u <= 1 else "FAIL",
            "notes": ["IS 883 is a working-stress code: use unfactored loads"] if code == "IS883" else [],
            "notice": NOTICE,
        }
    )


# ------------------------------------------------------------ aluminium

ALU = {  # f0, fu, f0 haz, fu haz (MPa), buckling class
    "6061-T6": (240, 260, 115, 175, "A"),
    "6063-T6": (160, 195, 65, 110, "A"),
    "6082-T6": (250, 290, 125, 185, "A"),
    "5083-H116": (215, 305, 155, 275, "B"),
    "6005A-T6": (215, 255, 115, 165, "A"),
}


def aluminium_member(
    profile: str,
    alloy: str,
    length_m: float,
    actions: list,
    code: str = "EC9",
    welded: bool = False,
    ky: float = 1.0,
    kz: float = 1.0,
    llt_m: float | None = None,
) -> dict:
    """I, box or pipe aluminium member for ``[N, Vy, Vz, T, My, Mz]``; tension positive."""
    require(alloy in ALU, "Alloy must be one of " + ", ".join(ALU))
    s = section(profile)
    require(s["shape"] in ("I", "BOX", "PIPE"), "Aluminium design covers I-sections, boxes and pipes")
    f0, fu, f0h, fuh, cl = ALU[alloy]
    f0, fu = (f0h * 1e6, fuh * 1e6) if welded else (f0 * 1e6, fu * 1e6)
    E, G, L = 7.0e10, 2.7e10, num(length_m, "length", 0.01, 60)
    N, Vy, Vz, T, My, Mz = (num(v, "action") for v in actions)
    A, ry, rz = s["A"], math.sqrt(s["Iy"] / s["A"]), math.sqrt(s["Iz"] / s["A"])
    if s["shape"] == "PIPE":
        bf = 3 * math.sqrt(s["h"] / s["tw"])
        lim, bw, lw = (16, 22), 0.0, (16, 22)
    elif s["shape"] == "BOX":
        bf, bw = (s["b"] - 2 * s["tw"]) / s["tf"], 0.4 * (s["h"] - 2 * s["tf"]) / s["tw"]
        lim = lw = (16, 22)
    else:
        bf, bw, lim, lw = (
            (s["b"] - s["tw"]) / 2 / s["tf"],
            0.4 * (s["h"] - 2 * s["tf"]) / s["tw"],
            (4.5, 6),
            (16, 22),
        )
    e = math.sqrt(250e6 / f0)
    cls = max(1 + (bf / e > lim[0]) + 2 * (bf / e > lim[1]), 1 + (bw / e > lw[0]) + 2 * (bw / e > lw[1]))

    def rho(q: float, out: bool, k: float = 1.0) -> float:
        a, b = (10, 24) if out else (32, 220)
        lm = 6 if out else 22
        x = q / e * k
        return 1.0 if x <= lm else min(1.0, a / x - b / x**2)

    r = min(rho(bf, s["shape"] == "I"), rho(bw, False), 1.0)
    rc = min(rho(bf, s["shape"] == "I"), rho(bw / 0.4 if bw else 0.0, False), 1.0)
    al, l0 = (0.20, 0.10) if cl == "A" else (0.32, 0.0)
    if code == "EC9":
        g1, g2 = 1.1, 1.25
        chi = []
        for k, i in ((ky, ry), (kz, rz)):
            q = k * L / i / math.pi * math.sqrt(rc * f0 / E)
            p = 0.5 * (1 + al * (q - l0) + q * q)
            chi.append(min(1.0, 1 / (p + math.sqrt(max(p * p - q * q, 0)))))
        Nc = [c * rc * A * f0 / g1 for c in chi]
        W = s["Zy"] if cls <= 2 else s["Wy"] * r
        Wz = s["Zz"] if cls <= 2 else s["Wz"] * r
        Mc, Mzc, Mb = W * f0 / g1, Wz * f0 / g1, W * f0 / g1
        if s["shape"] == "I":
            lt = math.sqrt(W * f0 / critical_moment(s, E, G, num(llt_m or L, "unbraced length", 0.01, 60)))
            a, b0 = (0.10, 0.6) if cls <= 2 else (0.20, 0.4)
            p = 0.5 * (1 + a * (lt - b0) + lt * lt)
            Mb *= min(1.0, 1 / (p + math.sqrt(max(p * p - lt * lt, 0))))
        Nt, Vr = min(A * f0 / g1, 0.9 * A * fu / g2), _aw(s) * f0 / math.sqrt(3) / g1
    else:
        require(code == "ADM", "Aluminium code must be EC9 or ADM")
        ph = 0.9
        Bc = f0 * (1 + math.sqrt(f0 / 6.895e6 / 2250))
        Dc = Bc / 10 * math.sqrt(Bc / E)
        Cc = 0.41 * Bc / Dc
        Nc = []
        for k, i in ((ky, ry), (kz, rz)):
            q = k * L / i
            F = min(0.85 * (Bc - Dc * q), f0) if q < Cc else 0.85 * math.pi**2 * E / q**2
            Nc.append(ph * F * A * rc)
        W, Wz = min(s["Zy"], 1.5 * s["Wy"]) * (r if cls > 2 else 1), min(s["Zz"], 1.5 * s["Wz"]) * (r if cls > 2 else 1)
        Mc, Mzc, Mb = ph * W * f0, ph * Wz * f0, ph * W * f0
        if s["shape"] == "I":
            Me = critical_moment(s, E, G, num(llt_m or L, "unbraced length", 0.01, 60))
            q = math.pi * math.sqrt(E * s["Wy"] / Me)
            Mb = min(
                Mb,
                ph
                * (
                    W * f0 * (1 - q / Cc) + math.pi**2 * E * q * s["Wy"] / Cc**3
                    if q < Cc
                    else math.pi**2 * E * s["Wy"] / q**2
                ),
            )
        Nt, Vr = min(0.9 * A * f0, 0.75 * A * fu), 0.9 * 0.6 * f0 * _aw(s)
    a = -N / min(Nc) if N < 0 else N / Nt
    R = {
        "axial": a,
        "major bending": abs(My) / Mb,
        "minor bending": abs(Mz) / Mzc,
        "shear": abs(Vz) / Vr,
        "interaction": a
        + (1 / max(1 - (-N if N < 0 else 0) / (math.pi**2 * E * s["Iy"] / (ky * L) ** 2), 0.05)) * abs(My) / Mb
        + abs(Mz) / Mzc,
    }
    tr = Vr / _aw(s)
    side = {"Vy": tr * _aw_minor(s), "T": tr * torsion_modulus(s, cls <= 2)}
    _side_checks(R, side, Vy, T)
    u = max(R.values())
    return plain(
        {
            "code": code,
            "alloy": alloy,
            "class": cls,
            "capacity": {
                "Nt": Nt,
                "Ncy": Nc[0],
                "Ncz": Nc[1],
                "My": Mc,
                "Mb": Mb,
                "Mz": Mzc,
                "Vz": Vr,
                **side,
            },
            "checks": R,
            "utilization": u,
            "status": "PASS" if u <= 1 else "FAIL",
            "notes": ["whole section taken as heat-affected"] if welded else ["valid only away from welds"],
            "notice": NOTICE,
        }
    )


def other_design(model: dict, design: dict) -> dict:
    """Design all members of a model with a further steel code, timber or aluminium.

    ``design`` holds ``code`` and, as needed, ``fy_Pa``, ``grade`` or ``alloy``, length factors and strength combinations.
    """
    from kernels.structures.pro_solver import run_analysis
    from kernels.structures.pro_steel import _parameters, strength

    p = obj(
        design,
        (
            "code",
            "fy_Pa",
            "steel_grade",
            "grade",
            "alloy",
            "ky",
            "kz",
            "strength",
            "welded",
            "service_class",
            "duration",
            "analysis",
        ),
        ("code",),
        "design",
    )
    code = p["code"]
    kind = (
        "steel"
        if code in STEEL_CODES
        else "timber"
        if code in ("EC5", "NDS", "IS883")
        else "aluminium"
        if code in ("EC9", "ADM")
        else None
    )
    require(kind is not None, "Unknown code " + str(code))
    A, res, _, _ = run_analysis(model, p.get("analysis"))
    m = A.m
    par = _parameters(m, {"code": "IS800"})
    base = lambda n: n.removesuffix("(+)").removesuffix("(-)")
    names = p.get("strength") or (m.raw.get("design") or {}).get("strength") or list(m.combos or m.cases)
    use = [r for r in res if base(r["id"]) in names]
    require(use, "No strength combinations")
    rows, left = [], []
    for e, k in enumerate(m.mids):
        s, q = m.secs[m.msec[e]], par[e]
        want = ("RECT",) if kind == "timber" else ("I", "BOX", "PIPE")
        if s.get("shape") not in want:
            left.append(k)
            continue
        fk = {"ky": p.get("ky", q["ky"]), "kz": p.get("kz", q["kz"])}
        L = float(q["ly"])
        best = None
        for r in use:
            S = r["S"][e].astype(float)
            big = lambda c, S=S: float(np.abs(S[:, c]).max())
            for N in {float(S[:, 0].min()), float(S[:, 0].max())}:
                if kind == "timber":
                    t = timber_member(
                        s["b"],
                        s["h"],
                        L,
                        p.get("grade", "C24" if code == "EC5" else "DF-L No.2" if code == "NDS" else "B"),
                        [N, math.hypot(big(1), big(2)), big(4), big(5)],
                        code,
                        q["llt"],
                        p.get("service_class", 1),
                        p.get("duration", "medium"),
                        torsion_Nm=big(3),
                        **fk,
                    )
                else:
                    a = [N, big(1), big(2), big(3), big(4), big(5)]
                    if kind == "steel":
                        g = {"grade": p["steel_grade"]} if p.get("steel_grade") else {}
                        fy = p.get("fy_Pa") or strength(s, g, m.mats[m.mmat[e]])[0]
                        t = international_steel(
                            s["name"], code, fy, L, a, llt_m=q["llt"], duration=p.get("duration", "long"), **fk
                        )
                    else:
                        t = aluminium_member(
                            s["name"],
                            p.get("alloy", "6061-T6"),
                            L,
                            a,
                            code,
                            bool(p.get("welded", False)),
                            llt_m=q["llt"],
                            **fk,
                        )
                u = t.get("utilization", 9.99)
                if best is None or u > best["utilization"]:
                    c = t.get("checks", {})
                    best = {
                        "member": k,
                        "profile": s.get("name", ""),
                        "utilization": u,
                        "status": "PASS" if u <= 1 else "FAIL",
                        "clause": max(c, key=c.get) if c else t.get("reason", ""),
                        "combination": r["id"],
                        "checks": c,
                    }
        rows.append(best)
    require(rows, f"No members with a section suitable for {kind} design")
    return plain(
        {
            "code": code,
            "kind": kind,
            "members": rows,
            "failures": sum(r["status"] == "FAIL" for r in rows),
            "not_covered": left,
            "max_utilization": max(r["utilization"] for r in rows),
            "notice": NOTICE,
            "steel_mass_kg": float(sum(m.prop[:, 8] * m.prop[:, 2] * m.L)),
        }
    )
