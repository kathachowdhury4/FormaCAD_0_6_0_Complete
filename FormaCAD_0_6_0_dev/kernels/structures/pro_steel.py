"""Steel member design to IS 800:2007, AISC 360-16 (LRFD) and EN 1993-1-1.

Package axes are used throughout: y is the major bending axis and z the minor
axis (IS 800 names them the other way round). Every check records its clause.
Slender elements in bending use a conservative elastic plate-buckling
reduction instead of the full effective-section method.
"""

from __future__ import annotations

import math

import numpy as np

from kernels.structures.engine import plain
from kernels.structures.pro_sections import family, section
from kernels.structures.pro_solver import ProModel, run_analysis
from kernels.structures.schema import ModelError, items, num, obj, require

CODES = ("IS800", "AISC360", "EC3")
# grade: list of (thickness limit mm, fy MPa), fu MPa
GRADES = {
    "E250": ([(20, 250), (40, 240), (1e9, 230)], 410),
    "E300": ([(20, 300), (40, 290), (1e9, 280)], 440),
    "E350": ([(20, 350), (40, 330), (1e9, 320)], 490),
    "E410": ([(20, 410), (40, 390), (1e9, 380)], 540),
    "S235": ([(40, 235), (1e9, 215)], 360),
    "S275": ([(40, 275), (1e9, 255)], 430),
    "S355": ([(40, 355), (1e9, 335)], 490),
    "A36": ([(1e9, 248)], 400),
    "A992": ([(1e9, 345)], 450),
    "A500C": ([(1e9, 345)], 427),
}
PARAM = (
    "members",
    "ky",
    "kz",
    "ly",
    "lz",
    "llt",
    "cb",
    "net_area_ratio",
    "fy",
    "fu",
    "grade",
    "slender_c",
    "slender_t",
    "sway",
    "cantilever",
    "deflection_limit",
)


def strength(sec: dict, par: dict, mat: dict) -> tuple:
    """Yield and ultimate strength in Pa, allowing for thickness."""
    g = par.get("grade") or mat.get("grade")
    if "fy" in par or ("fy" in mat and not par.get("grade")):
        fy = num(par.get("fy", mat.get("fy")), "fy", 1e8, 1e9)
        return fy, num(par.get("fu", mat.get("fu", 1.4 * fy)), "fu", fy, 2e9)
    require(g in GRADES, "Give fy in Pa or a grade: " + ", ".join(GRADES))
    t = max(sec["tf"], sec["tw"]) * 1e3
    return next(f for lim, f in GRADES[g][0] if t <= lim) * 1e6, GRADES[g][1] * 1e6


def column_chi(lam: float, alpha: float) -> float:
    """Perry-Robertson reduction shared by IS 800 cl. 7.1.2.1 and EN 1993-1-1 6.3.1.2."""
    if lam <= 0.2:
        return 1.0
    p = 0.5 * (1 + alpha * (lam - 0.2) + lam * lam)
    return min(1.0, 1 / (p + math.sqrt(p * p - lam * lam)))


def critical_moment(s: dict, E: float, G: float, L: float, c1: float = 1.0) -> float:
    """Elastic lateral-torsional buckling moment of a doubly symmetric section."""
    a = math.pi**2 * E * s["Iz"] / L**2
    return c1 * math.sqrt(a * (G * s["J"] + math.pi**2 * E * s["Cw"] / L**2))


def _outline(s: dict) -> tuple:
    """Flange outstand, web clear depth."""
    d = s["h"] - 2 * s["tf"] - 2 * s["r"]
    if s["shape"] == "I":
        return s["b"] / 2, d
    if s["shape"] == "C":
        return s["b"], d
    return s["b"] - 2 * s["tw"], s["h"] - 2 * s["tf"]


def effective_modulus(s: dict, fy: float, internal_only: bool = False) -> float:
    """Major elastic modulus after removing buckled parts, EN 1993-1-5 clause 4.4.

    ``fy`` in Pa. The web is reduced for its own stress ratio, iterating the neutral axis.
    """
    e = math.sqrt(235e6 / fy)
    n = {"BOX": 2, "2C": 2}.get(s["shape"], 1)
    h, tf, tw = s["h"], s["tf"], s["tw"]
    hw = h - 2 * tf
    if s["shape"] == "BOX":
        c, k, rows = s["b"] - 2 * tw, 4.0, 1
    else:
        c, k, rows = (
            (s["b"] - tw) / 2 if s["shape"] == "I" else s["b"] - tw,
            0.43,
            2 if s["shape"] == "I" else 1,
        )
    lp = c / tf / (28.4 * e * math.sqrt(k))
    rho = 1.0 if lp <= 0.748 or (k > 1 and lp <= 0.673) else (lp - (0.22 if k > 1 else 0.188)) / lp**2
    loss_f = 0.0 if internal_only else (1 - min(rho, 1.0)) * c * tf * rows
    A0, I0 = s["A"], s["Iy"]
    z = h / 2  # neutral axis below the compression face
    W = s["Wy"]
    for _ in range(30):
        hc = max(z - tf, 1e-6)
        psi = -(hw - hc) / hc
        ks = 7.81 - 6.29 * psi + 9.78 * psi * psi if psi > -1 else 5.98 * (1 - psi) ** 2
        lw = hw / tw / (28.4 * e * math.sqrt(max(ks, 4.0)))
        r = 1.0 if lw <= 0.5 + math.sqrt(max(0.085 - 0.055 * psi, 0)) else (lw - 0.055 * (3 + psi)) / lw**2
        gone = max(0.0, 1 - r) * hc  # hole starts 0.4 b_eff below the flange
        top = tf + 0.4 * r * hc
        dA = loss_f + n * gone * tw
        S = loss_f * tf / 2 + n * gone * tw * (top + gone / 2)
        zn = (A0 * h / 2 - S) / (A0 - dA)
        I = (
            I0
            + A0 * (zn - h / 2) ** 2
            - loss_f * (zn - tf / 2) ** 2
            - n * (tw * gone**3 / 12 + gone * tw * (zn - top - gone / 2) ** 2)
        )
        W = I / max(zn, h - zn)
        if abs(zn - z) < 1e-7:
            break
        z = zn
    return min(W, s["Wy"])


def _built(s: dict, E: float, G: float, fy: float, fu: float, p: dict, code: str) -> dict:
    """Tees, double angles and double channels: axial members with elastic bending strength."""
    A = s["A"]
    ry, rz = math.sqrt(s["Iy"] / A), math.sqrt(s["Iz"] / A)
    sy, sz = p["ky"] * p["ly"] / ry, p["kz"] * p["lz"] / rz
    note = ["bending strength is elastic; use another section for heavy bending"]
    if s["shape"] == "2C":
        sz *= 1.10  # IS 800 cl. 7.7.1.4 battened member; also covers lacing
        note.append("battens or lacing must hold the two channels together")
        tors = sz
    else:  # flexural-torsional buckling, AISC E4
        y0 = s["y0"]
        ro2 = y0 * y0 + (s["Iy"] + s["Iz"]) / A
        H = 1 - y0 * y0 / ro2
        Fz, Fx = G * s["J"] / (A * ro2), math.pi**2 * E / max(sz, 1e-6) ** 2
        Fe = (Fx + Fz) / (2 * H) * (1 - math.sqrt(max(0.0, 1 - 4 * Fx * Fz * H / (Fx + Fz) ** 2)))
        tors = math.pi * math.sqrt(E / Fe)
        if s["shape"] == "2L":
            note.append("stitch the angles so that one angle alone is not more slender than the pair")
    if s["shape"] == "2C":
        rat = max((s["leg"] / s["tf"]) / 15.7, ((s["h"] - 2 * s["tf"]) / s["tw"]) / 42)
    elif s["shape"] == "2L":
        rat = max(s["h"], s["leg"]) / s["tw"] / 15.0
    else:
        rat = max(s["b"] / 2 / s["tf"] / 15.7, s["h"] / s["tw"] / 18.9)
    e = math.sqrt(250e6 / fy)
    red = min(1.0, (e / rat) ** 2)
    if red < 1:
        note.append("slender element: conservative strength reduction applied")
    lam1 = math.pi * math.sqrt(E / (fy * red))
    ly, lz = sy / lam1, tors / lam1
    if code == "AISC360":

        def pn(lam: float) -> float:
            return 0.9 * A * fy * red * (0.658 ** (lam * lam) if lam <= 1.5 else 0.877 / lam**2)

        g, gu, tau = 1 / 0.9, 0.75, 0.6 * fy * 0.9
    else:
        g0 = {"IS800": 1.10, "EC3": 1.0}[code]
        a = 0.49 if code == "IS800" or s["shape"] != "2L" else 0.34

        def pn(lam: float) -> float:
            return column_chi(lam, a) * A * fy * red / g0

        g, gu, tau = g0, 0.9 / 1.25, fy / math.sqrt(3) / g0
    My, Mz = s["Wy"] * fy / g * red, s["Wz"] * fy / g * red
    Mb = My if s["shape"] == "2C" else My * 0.8
    return {
        "class": 3 if red == 1 else 4,
        "fy": fy,
        "Nt": min(A * fy / g, gu * A * p["net_area_ratio"] * fu),
        "Ns": A * fy * red / g,
        "Ncy": pn(ly),
        "Ncz": pn(lz),
        "My": My,
        "Mb": Mb,
        "Mz": Mz,
        "Vz": s["Az"] * tau,
        "Vy": s["Ay"] * tau,
        "Mf": 0.0,
        "lam_y": ly,
        "lam_z": lz,
        "lam_lt": 0.0,
        "sy": sy,
        "sz": max(sz, tors),
        "note": note,
        "I": False,
    }


def web_bearing(
    profile: str,
    force_N: float,
    bearing_m: float,
    fy_Pa: float,
    code: str = "IS800",
    end: bool = False,
    E_Pa: float = 2.0e11,
    fu_Pa: float = 4.1e8,
) -> dict:
    """Unstiffened web under a concentrated flange force; sizes a pair of stiffeners when it fails."""
    s = section(profile)
    require(s["shape"] in ("I", "C"), "Web bearing needs an I-section or channel")
    F, b1 = abs(num(force_N, "force")), num(bearing_m, "bearing length", 0, 2)
    fy, E, _fu = num(fy_Pa, "fy", 1e8, 1e9), num(E_Pa, "E", 1e9, 1e12), num(fu_Pa, "fu", 1e8, 2e9)
    tw, tf, k = s["tw"], s["tf"], s["tf"] + s["r"]
    d = s["h"] - 2 * k
    if code == "IS800":  # 8.7.4 crippling with 1:2.5 spread, 8.7.3.1 buckling with 45 degree spread
        yld = (b1 + 2.5 * k * (1 if end else 2)) * tw * fy / 1.1
        lam = 2.5 * d / tw / (math.pi * math.sqrt(E / fy))
        buck = (b1 + s["h"] / 2 * (1 if end else 2)) * tw * column_chi(lam, 0.49) * fy / 1.1
        names = ("8.7.4 web crippling", "8.7.3.1 web buckling")
        fd = fy / 1.1
    elif code == "AISC360":  # J10.2, J10.3
        yld = 1.0 * fy * tw * ((2.5 if end else 5.0) * k + b1)
        c = 0.40 if end else 0.80
        buck = 0.75 * c * tw**2 * (1 + 3 * b1 / s["h"] * (tw / tf) ** 1.5) * math.sqrt(E * fy * tf / tw)
        names = ("J10.2 web local yielding", "J10.3 web crippling")
        fd = 0.9 * fy
    else:  # EN 1993-1-5 clause 6, type (a) or (c)
        require(code == "EC3", "Steel code must be IS800, AISC360 or EC3")
        hw = s["h"] - 2 * tf
        kf = min(2 + 6 * b1 / hw, 6) if end else 6.0
        Fcr = 0.9 * kf * E * tw**3 / hw
        m1, m2 = s["b"] / tw, 0.0
        for _ in range(2):
            ly = b1 + 2 * tf * (1 + math.sqrt(m1 + m2))
            if end:
                le = min(kf * E * tw * tw / (2 * fy * hw), b1)
                ly = min(ly, le + tf * math.sqrt(m1 / 2 + (le / tf) ** 2 + m2), le + tf * math.sqrt(m1 + m2))
            lf = math.sqrt(ly * tw * fy / Fcr)
            m2 = 0.02 * (hw / tf) ** 2 if lf > 0.5 else 0.0
        yld, buck = ly * tw * fy, min(1.0, 0.5 / lf) * ly * tw * fy
        names = ("6.5 yielding", "6.4 patch loading")
        fd = fy
    cap = min(yld, buck)
    out = {
        "code": code,
        "profile": s["name"],
        "strength_N": {names[0]: yld, names[1]: buck},
        "utilization": F / cap,
        "stiffener_needed": F > cap,
    }
    if F > cap:
        bs = max(0.02, math.floor((s["b"] - tw) / 2 / 0.005) * 0.005)
        for t in (6, 8, 10, 12, 16, 20, 25, 32, 40):
            ts = t / 1000
            if bs / ts > 14 * math.sqrt(250e6 / fy):
                continue
            le = 20 * tw * (1 if end else 2)
            As = 2 * bs * ts + le * tw
            I = ts * (2 * bs + tw) ** 3 / 12
            chi = column_chi(0.7 * d / math.sqrt(I / As) / (math.pi * math.sqrt(E / fy)), 0.49)
            bear = 2 * (bs - s["r"]) * ts * fd / 0.8
            if chi * As * fd >= F and bear >= F:
                out["stiffeners"] = {
                    "pairs": 1,
                    "width_m": bs,
                    "thickness_m": ts,
                    "column_strength_N": chi * As * fd,
                    "bearing_strength_N": bear,
                }
                break
        else:
            out["stiffeners"] = None
    return plain({**out, "status": "PASS" if F <= cap or out.get("stiffeners") else "FAIL", "notice": NOTICE})


def _is800(s: dict, E: float, G: float, fy: float, fu: float, p: dict) -> dict:
    g0, g1 = 1.10, 1.25
    e = math.sqrt(250e6 / fy)
    b, d = _outline(s)
    I = s["shape"] in ("I", "C")
    A, ry, rz = s["A"], math.sqrt(s["Iy"] / s["A"]), s.get("rmin", math.sqrt(s["Iz"] / s["A"]))
    note = []
    if s["shape"] == "PIPE":
        r = s["h"] / s["tw"]
        lim = (42 * e * e, 52 * e * e, 146 * e * e)
        cls = 1 + sum(r > v for v in lim)
        red = min(1.0, lim[2] / r)
        Ae = A * min(1.0, 88 * e * e / r)
    elif s["shape"] == "L":
        r = max(s["h"], s["b"]) / s["tw"]
        cls = 3 if r <= 15.7 * e else 4
        red = min(1.0, (15.7 * e / r) ** 2)
        Ae = A * min(1.0, 15.7 * e / r, 25 * e / ((s["h"] + s["b"]) / s["tw"]))
    else:
        rf, rw = b / s["tf"], d / s["tw"]
        lf = (9.4, 10.5, 15.7) if s["rolled"] else (8.4, 9.4, 13.6)
        if not I:
            lf = (29.3, 33.5, 42.0)
        # Table 2: axial compression lowers the web limits, never below 42 epsilon
        area = max(d * s["tw"] * (1 if I else 2), 1e-12)
        r1 = min(p.get("axial_ratio", 0.0) * A / area, 1.0)
        r2 = p.get("axial_ratio", 0.0)
        lw = (84 / (1 + r1), 105 / (1 + 1.5 * r1), 126 / (1 + 2 * r2))
        lw = tuple(max(v, 42.0) for v in lw)
        cf, cw = 1 + sum(rf > v * e for v in lf), 1 + sum(rw > v * e for v in lw)
        cls = max(cf, cw)
        red = min(1.0, (lf[2] * e / rf) ** 2, (lw[2] * e / rw) ** 2)
        k = 4 if I and s["shape"] == "I" else 2
        Ae = A - max(0.0, rw - 42 * e) * s["tw"] ** 2 * (1 if I else 2) - max(0.0, rf - lf[2] * e) * s["tf"] ** 2 * k
    if cls == 4 and s["shape"] in ("I", "C", "BOX"):
        red = effective_modulus(s, fy) / s["Wy"]
        note.append("slender element: effective section used for major bending")
    elif cls == 4:
        note.append("slender element: conservative strength reduction applied")
    bb_y = 1.0 if cls <= 2 else s["Wy"] / s["Zy"]
    bb_z = 1.0 if cls <= 2 else s["Wz"] / s["Zz"]
    # Buckling curves, Table 10
    a, bcv, c, dd = 0.21, 0.34, 0.49, 0.76
    if s["shape"] == "I" and s["rolled"]:
        ay, az = (a, bcv) if s["h"] / s["b"] > 1.2 and s["tf"] <= 0.040 else (bcv, c) if s["tf"] <= 0.1 else (dd, dd)
    elif s["shape"] == "I":
        ay, az = (bcv, c) if s["tf"] <= 0.04 else (c, dd)
    elif s["shape"] in ("BOX", "PIPE"):
        ay = az = a if s["rolled"] else bcv
    else:
        ay = az = c
    ly, lz = p["ky"] * p["ly"], p["kz"] * p["lz"]
    root = math.sqrt(fy * Ae / A / (math.pi**2 * E))
    sy, sz = ly / ry, lz / rz
    lam_y, lam_z = sy * root, sz * root
    if s["shape"] == "L":  # cl. 7.5.1.2, hinged, two or more bolts at each end
        q = math.sqrt(math.pi**2 * E / 250e6) * e
        lam_z = math.sqrt(0.70 + 0.60 * (sz / q) ** 2 + 5 * ((s["h"] + s["b"]) / (2 * s["tw"]) / q) ** 2)
    Pdy, Pdz = (column_chi(q, w) * Ae * fy / g0 for q, w in ((lam_y, ay), (lam_z, az)))
    cap = 1.5 if p["cantilever"] else 1.2
    Mdy = min(bb_y * s["Zy"], cap * s["Wy"]) * fy / g0 * red
    Mdz = min(bb_z * s["Zz"], cap * s["Wz"]) * fy / g0 * red
    lam_lt, Mb = 0.0, Mdy
    if I:
        Mcr = critical_moment(s, E, G, p["llt"], p["cb"])
        lam_lt = min(math.sqrt(bb_y * s["Zy"] * fy / Mcr), math.sqrt(1.2 * s["Wy"] * fy / Mcr))
        if lam_lt > 0.4:
            al = 0.21 if s["rolled"] else 0.49
            Mb = min(Mdy, column_chi(lam_lt, al) * bb_y * s["Zy"] * fy / g0 * red)
    Avz = s["Az"] if s["rolled"] or not I else d * s["tw"]
    if s["shape"] == "BOX":
        Avz, Avy = A * s["h"] / (s["b"] + s["h"]), A * s["b"] / (s["b"] + s["h"])
    else:
        Avy = s["Ay"]
    tau = fy / math.sqrt(3)
    if I and d / s["tw"] > 67 * e:  # cl. 8.4.2.2 simple post-critical, no intermediate stiffeners
        tcr = 5.35 * math.pi**2 * E / (12 * (1 - 0.09) * (d / s["tw"]) ** 2)
        lw = math.sqrt(tau / tcr)
        tau *= 1.0 if lw <= 0.8 else 1 - 0.8 * (lw - 0.8) if lw < 1.2 else 1 / lw**2
        note.append("web shear buckling governs shear strength")
    Zweb = s["tw"] * s["h"] ** 2 / 4 if I else 0.5 * s["Zy"]
    return {
        "class": cls,
        "fy": fy,
        "Nt": min(A * fy / g0, 0.9 * A * p["net_area_ratio"] * fu / g1),
        "Ns": Ae * fy / g0,
        "Ncy": Pdy,
        "Ncz": Pdz,
        "My": Mdy,
        "Mb": Mb,
        "Mz": Mdz,
        "Vz": Avz * tau / g0,
        "Vy": Avy * fy / math.sqrt(3) / g0,
        "Mf": max(0.0, (s["Zy"] - Zweb) * fy / g0) * red,
        "lam_y": lam_y,
        "lam_z": lam_z,
        "lam_lt": lam_lt,
        "sy": sy,
        "sz": sz,
        "note": note,
        "I": s["shape"] == "I",
    }


def _aisc(s: dict, E: float, G: float, fy: float, fu: float, p: dict) -> dict:
    A = s["A"]
    ry, rz = math.sqrt(s["Iy"] / A), s.get("rmin", math.sqrt(s["Iz"] / A))
    q = math.sqrt(E / fy)
    b, d = _outline(s)
    I = s["shape"] in ("I", "C")
    sy, sz = p["ky"] * p["ly"] / ry, p["kz"] * p["lz"] / rz
    note = []

    def fcr(Fe: float) -> float:
        return 0.658 ** (fy / Fe) * fy if fy / Fe <= 2.25 else 0.877 * Fe

    def comp(sl: float, tors: bool = False) -> float:
        Fe = math.pi**2 * E / max(sl, 1e-6) ** 2
        if tors and s["shape"] == "I":
            Fe = min(Fe, (math.pi**2 * E * s["Cw"] / (p["kz"] * p["lz"]) ** 2 + G * s["J"]) / (s["Iy"] + s["Iz"]))
        F = fcr(Fe)
        if s["shape"] == "PIPE":
            r = s["h"] / s["tw"]
            Ae = A if r <= 0.11 * E / fy else A * min(1.0, 0.038 * E / (fy * r) + 2 / 3)
        else:
            Ae = A
            if I:
                parts = [
                    (b, s["tf"], 0.56, 0.22, 1.49, 4 if s["shape"] == "I" else 2),
                    (d, s["tw"], 1.49, 0.18, 1.31, 1),
                ]
            elif s["shape"] == "BOX":
                parts = [(b, s["tf"], 1.40, 0.20, 1.38, 2), (d, s["tw"], 1.40, 0.20, 1.38, 2)]
            else:
                parts = [(s["h"], s["tw"], 0.45, 0.22, 1.49, 1), (s["b"], s["tw"], 0.45, 0.22, 1.49, 1)]
            for w, t, lr, c1, c2, n in parts:
                lam, lim = w / t, lr * q
                if lam > lim * math.sqrt(fy / F):
                    r = math.sqrt((c2 * lim / lam) ** 2 * fy / F)
                    Ae -= n * t * w * max(0.0, 1 - r * (1 - c1 * r))
                    if "slender element: effective area E7" not in note:
                        note.append("slender element: effective area E7")
        return 0.9 * F * Ae

    Mp = fy * s["Zy"]
    Mz = min(fy * s["Zz"], 1.6 * fy * s["Wz"])
    cls, red = 1, 1.0
    Mn = Mp
    if I:
        lf, lw = b / s["tf"], d / s["tw"]
        if lw > 5.70 * q:
            aw = min(d * s["tw"] / (s["b"] * s["tf"]), 10.0)
            red, cls = min(1.0, 1 - aw / (1200 + 300 * aw) * (lw - 5.70 * q)), 4
            require(red > 0, "Web too slender for AISC F5")
            Mn = fy * s["Wy"]
            note.append("slender web: plate girder strength F5")
        elif lw > 3.76 * q:
            cls = 3
            Mn = Mp - (Mp - fy * s["Wy"]) * (lw - 3.76 * q) / (1.94 * q)
        h0 = s["h"] - s["tf"]
        c = 1.0 if s["shape"] == "I" else h0 / 2 * math.sqrt(s["Iz"] / s["Cw"])
        rts = math.sqrt(math.sqrt(s["Iz"] * s["Cw"]) / s["Wy"])
        Lp = 1.76 * rz * q
        k = s["J"] * c / (s["Wy"] * h0)
        Lr = 1.95 * rts * E / (0.7 * fy) * math.sqrt(k + math.sqrt(k * k + 6.76 * (0.7 * fy / E) ** 2))
        L = p["llt"]
        Mb = Mn
        if L > Lr:
            F = p["cb"] * math.pi**2 * E / (L / rts) ** 2 * math.sqrt(1 + 0.078 * k * (L / rts) ** 2)
            Mb = min(Mn, F * s["Wy"])
        elif L > Lp:
            Mb = min(Mn, p["cb"] * (Mp - (Mp - 0.7 * fy * s["Wy"]) * (L - Lp) / (Lr - Lp)))
        if lf > 0.38 * q:
            cls = max(cls, 3 if lf <= q else 4)
            if lf <= q:
                fl = Mp - (Mp - 0.7 * fy * s["Wy"]) * (lf - 0.38 * q) / (0.62 * q)
                Mz = min(Mz, Mz - (Mz - 0.7 * fy * s["Wz"]) * (lf - 0.38 * q) / (0.62 * q))
            else:
                kc = min(max(4 / math.sqrt(lw), 0.35), 0.76)
                fl = 0.9 * E * kc * s["Wy"] / lf**2
                Mz = min(Mz, 0.69 * E / lf**2 * s["Wz"])
            Mn, Mb = min(Mn, fl), min(Mb, fl)
    elif s["shape"] == "BOX":
        lf, lw = b / s["tf"], d / s["tw"]
        J = math.sqrt(s["J"] * A)
        Lp, Lr = 0.13 * E * rz * J / Mp, 2 * E * rz * J / (0.7 * fy * s["Wy"])
        if lf > 1.40 * q or lw > 5.70 * q:
            cls, red = 4, min((1.40 * q / lf) ** 2, (5.70 * q / lw) ** 2, 1.0)
            note.append("slender wall: conservative reduction instead of F7 effective section")
        if lf > 1.12 * q:
            Mn = min(Mn, Mp - (Mp - fy * s["Wy"]) * min(1.0, 3.57 * lf / q - 4.0))
        if lw > 2.42 * q:
            Mn = min(Mn, Mp - (Mp - fy * s["Wy"]) * min(1.0, 0.305 * lw / q - 0.738))
        Mb = Mn
        if p["llt"] > Lr:
            Mb = min(Mn, 2 * E * p["cb"] * J * rz / p["llt"])
        elif p["llt"] > Lp and s["h"] > s["b"]:
            Mb = min(Mn, p["cb"] * (Mp - (Mp - 0.7 * fy * s["Wy"]) * (p["llt"] - Lp) / (Lr - Lp)))
    elif s["shape"] == "PIPE":
        r = s["h"] / s["tw"]
        if r > 0.07 * E / fy:
            cls = 3 if r <= 0.31 * E / fy else 4
            Mn = min(Mp, (0.021 * E / r + fy) * s["Wy"] if cls == 3 else 0.33 * E / r * s["Wy"])
        Mb = Mz = Mn
    else:
        Mn = Mb = 0.8 * fy * s["Wy"]
        Mz = 0.8 * fy * s["Wz"]
        note.append("angle bending uses 0.8 My on geometric axes")
    phi, Cv = (1.0, 1.0) if I and s["rolled"] and d / s["tw"] <= 2.24 * q else (0.9, 1.0)
    if s["shape"] != "PIPE":
        lim = 1.10 * math.sqrt((5.34 if I else 5.0) * E / fy)
        r = d / s["tw"]
        Cv = 1.0 if r <= lim else lim / r
    Aw = {"BOX": 2 * d * s["tw"], "PIPE": A / 2}.get(s["shape"], s["Az"])
    return {
        "class": cls,
        "fy": fy,
        "Nt": min(0.9 * A * fy, 0.75 * A * p["net_area_ratio"] * fu),
        "Ns": 0.9 * A * fy,
        "Ncy": comp(sy),
        "Ncz": comp(sz, True),
        "My": 0.9 * Mn * red,
        "Mb": 0.9 * Mb * red,
        "Mz": 0.9 * Mz * red,
        "Vz": phi * 0.6 * fy * Aw * Cv,
        "Vy": 0.9 * 0.6 * fy * (A / 2 if s["shape"] == "PIPE" else s["Ay"]),
        "sy": sy,
        "sz": sz,
        "note": note,
        "I": s["shape"] == "I",
        "lam_y": sy / q / math.pi,
        "lam_z": sz / q / math.pi,
        "lam_lt": 0.0,
    }


def _ec3(s: dict, E: float, G: float, fy: float, fu: float, p: dict) -> dict:
    e = math.sqrt(235e6 / fy)
    A = s["A"]
    ry, rz = math.sqrt(s["Iy"] / A), s.get("rmin", math.sqrt(s["Iz"] / A))
    I = s["shape"] in ("I", "C")
    note = []
    d = s["h"] - 2 * s["tf"] - 2 * s["r"]
    red, Ae = 1.0, A
    if s["shape"] == "PIPE":
        r = s["h"] / s["tw"]
        cls = 1 + sum(r > v * e * e for v in (50, 70, 90))
        if cls == 4:
            red = 90 * e * e / r
            Ae = A * red
    elif s["shape"] == "L":
        r = s["h"] / s["tw"]
        cls = 3 if r <= 15 * e and (s["h"] + s["b"]) / (2 * s["tw"]) <= 11.5 * e else 4
        if cls == 4:
            red = min((15 * e / r) ** 2, (11.5 * e * 2 * s["tw"] / (s["h"] + s["b"])) ** 2, 1.0)
            Ae = A * math.sqrt(red)
    else:
        if I:
            c = (s["b"] - s["tw"]) / 2 - s["r"] if s["shape"] == "I" else s["b"] - s["tw"] - s["r"]
            lf = (9, 10, 14)
        else:
            c, d, lf = s["b"] - 3 * s["tw"], s["h"] - 3 * s["tf"], (33, 38, 42)
        rf, rw = c / s["tf"], d / s["tw"]
        # Table 5.2: web limits for bending with axial compression
        nr = p.get("axial_ratio", 0.0)
        w = 0.5 * (1 + min(nr * A / (d * s["tw"] * (1 if I else 2)), 1.0))
        psi = 2 * nr - 1
        l3 = 42 / (0.67 + 0.33 * psi) if psi > -1 else 124.0
        lw = (396 / (13 * w - 1), 456 / (13 * w - 1), l3)
        cls = max(1 + sum(rf > v * e for v in lf), 1 + sum(rw > v * e for v in lw))
        red = min(1.0, (lf[2] * e / rf) ** 2, (l3 * e / rw) ** 2)

        def rho(x: float, ks: float) -> float:
            lp = x / (28.4 * e * math.sqrt(ks))
            if ks > 1:
                return 1.0 if lp <= 0.673 else (lp - 0.22) / lp**2
            return 1.0 if lp <= 0.748 else (lp - 0.188) / lp**2

        n, kf = (4 if s["shape"] == "I" else 2, 0.43) if I else (2, 4.0)
        Ae = A - (1 - rho(rw, 4.0)) * d * s["tw"] * (1 if I else 2) - (1 - rho(rf, kf)) * c * s["tf"] * n
    if cls == 4 and s["shape"] in ("I", "C", "BOX"):
        red = effective_modulus(s, fy) / s["Wy"]
        note.append("class 4: effective section to EN 1993-1-5 used for major bending")
    elif cls == 4:
        note.append("class 4 in bending: conservative strength reduction applied")
    al = {"a": 0.21, "b": 0.34, "c": 0.49, "d": 0.76}
    if s["shape"] == "I" and s["rolled"]:
        cy, cz = ("ab" if s["tf"] <= 0.04 else "bc") if s["h"] / s["b"] > 1.2 else ("bc" if s["tf"] <= 0.1 else "dd")
    elif s["shape"] == "I":
        cy, cz = "bc" if s["tf"] <= 0.04 else "cd"
    else:
        cy = cz = {"BOX": "a" if s["rolled"] else "b", "PIPE": "a", "C": "c", "L": "b"}[s["shape"]]
    lam1 = math.pi * math.sqrt(E / fy)
    sy, sz = p["ky"] * p["ly"] / ry, p["kz"] * p["lz"] / rz
    k = math.sqrt(Ae / A)
    lam_y, lam_z = sy / lam1 * k, sz / lam1 * k
    Wy, Wz = (s["Zy"], s["Zz"]) if cls <= 2 else (s["Wy"], s["Wz"])
    My, Mz = Wy * fy * red, Wz * fy * red
    lam_lt, Mb = 0.0, My
    if I:
        lam_lt = math.sqrt(Wy * fy / critical_moment(s, E, G, p["llt"], p["cb"]))
        if s["shape"] == "I":
            cv = ("a" if s["h"] / s["b"] <= 2 else "b") if s["rolled"] else ("c" if s["h"] / s["b"] <= 2 else "d")
        else:
            cv = "d"
        Mb = column_chi(lam_lt, al[cv]) * My
    if s["shape"] == "I" and s["rolled"]:
        Avz = max(A - 2 * s["b"] * s["tf"] + (s["tw"] + 2 * s["r"]) * s["tf"], (s["h"] - 2 * s["tf"]) * s["tw"])
    elif I:
        Avz = (s["h"] - 2 * s["tf"]) * s["tw"]
    else:
        Avz = {"BOX": A * s["h"] / (s["b"] + s["h"]), "PIPE": 2 * A / math.pi, "L": s["Az"]}[s["shape"]]
    Avy = A * s["b"] / (s["b"] + s["h"]) if s["shape"] == "BOX" else s["Ay"]
    tau = fy / math.sqrt(3)
    tw = tau
    if I and (s["h"] - 2 * s["tf"]) / s["tw"] > 72 * e:
        lw = (s["h"] - 2 * s["tf"]) / s["tw"] / (86.4 * e)
        tw = tau * min(1.0, 0.83 / lw)
        note.append("web shear buckling (EN 1993-1-5 clause 5) governs shear strength")
    return {
        "class": cls,
        "fy": fy,
        "Nt": min(A * fy, 0.9 * A * p["net_area_ratio"] * fu / 1.25),
        "Ns": Ae * fy,
        "Ncy": column_chi(lam_y, al[cy]) * Ae * fy,
        "Ncz": column_chi(lam_z, al[cz]) * Ae * fy,
        "My": My,
        "Mb": Mb,
        "Mz": Mz,
        "Vz": Avz * tw,
        "Vy": Avy * tau,
        "lam_y": lam_y,
        "lam_z": lam_z,
        "lam_lt": lam_lt,
        "sy": sy,
        "sz": sz,
        "note": note,
        "I": s["shape"] == "I",
        "a": min(0.5, (A - 2 * s["b"] * s["tf"]) / A) if s["shape"] == "I" else 0.5,
    }


CLAUSES = {
    "IS800": (
        "6.2/6.3 tension",
        "7.1.2 compression",
        "8.2.1 major bending",
        "8.2.2 lateral-torsional buckling",
        "8.2.1 minor bending",
        "8.4 major shear",
        "8.4 minor shear",
        "9.3.1 section interaction",
        "9.3.2.2 member interaction",
        "3.8 slenderness",
        "Table 6 deflection",
        "torsion with shear and bending (yield criterion)",
    ),
    "AISC360": (
        "D2 tension",
        "E3/E4/E7 compression",
        "F major bending",
        "F2.2 lateral-torsional buckling",
        "F6/F7/F8 minor bending",
        "G2 major shear",
        "G major/minor shear",
        "H1 interaction (tension)",
        "H1-1 interaction (compression)",
        "E2/D1 slenderness (advisory)",
        "L3 deflection",
        "H3 torsion with shear and bending",
    ),
    "EC3": (
        "6.2.3 tension",
        "6.3.1 compression",
        "6.2.5 major bending",
        "6.3.2 lateral-torsional buckling",
        "6.2.5 minor bending",
        "6.2.6 major shear",
        "6.2.6 minor shear",
        "6.2.9 section interaction",
        "6.3.3 member interaction (Annex B)",
        "slenderness (advisory)",
        "7.2 deflection",
        "6.2.7 torsion with shear and bending",
    ),
}


def torsion_modulus(s: dict, plastic: bool = False) -> float:
    """Shear stress divisor for torsion. Open shapes count uniform torsion only, a safe equilibrium state."""
    if s["shape"] == "PIPE":
        return 2 * math.pi / 4 * (s["h"] - s["tw"]) ** 2 * s["tw"]
    if s["shape"] == "BOX":
        return 2 * (s["b"] - s["tw"]) * (s["h"] - s["tf"]) * min(s["tw"], s["tf"])
    return s["J"] / max(s["tf"], s["tw"]) * (1.5 if plastic else 1.0)


def member_capacity(sec: dict, E: float, G: float, fy: float, fu: float, code: str, par: dict) -> dict:
    """Design strengths of one member for one code."""
    require(code in CODES, "Steel code must be IS800, AISC360 or EC3")
    tau = {"IS800": fy / math.sqrt(3) / 1.1, "AISC360": 0.9 * 0.6 * fy, "EC3": fy / math.sqrt(3)}[code]
    if sec.get("shape") in ("T", "2L", "2C"):
        cap = _built(sec, E, G, fy, fu, par, code)
        return {**cap, "T": torsion_modulus(sec) * tau}
    require(
        sec.get("shape") in ("I", "C", "BOX", "PIPE", "L"),
        "Steel design needs a library or parametric profile",
    )
    cap = {"IS800": _is800, "AISC360": _aisc, "EC3": _ec3}[code](sec, E, G, fy, fu, par)
    return {**cap, "T": torsion_modulus(sec, cap["class"] <= 2) * tau}


def _cm(M: np.ndarray) -> np.ndarray:
    """Equivalent uniform moment factor: end-moment ratio if linear, otherwise 1."""
    a, b = M[:, 0], M[:, -1]
    big = np.where(np.abs(a) >= np.abs(b), a, b)
    small = np.where(np.abs(a) >= np.abs(b), b, a)
    psi = np.divide(small, big, out=np.zeros_like(big), where=np.abs(big) > 1e-9)
    line = a[:, None] + (b - a)[:, None] * np.linspace(0, 1, M.shape[1])
    # Blend to 1.0 as transverse load bends the diagram away from a straight line.
    dev = np.abs(M - line).max(1) / np.maximum(np.abs(M).max(1), 1e-9)
    w = np.clip((dev - 0.02) / 0.18, 0, 1)
    return (1 - w) * np.maximum(0.6 + 0.4 * psi, 0.4) + w


def utilisation(cap: dict, S: np.ndarray, code: str, par: dict, xs_uniform: bool = True) -> np.ndarray:
    """Ratios (combination, check) from station actions (combination, station, 6)."""
    S = np.asarray(S, float)
    Nt, Nc = np.maximum(S[:, :, 0].max(1), 0), np.maximum(-S[:, :, 0].min(1), 0)
    V = np.abs(S[:, :, 1:3]).max(1)
    My, Mz = np.abs(S[:, :, 4]).max(1), np.abs(S[:, :, 5]).max(1)
    R = np.zeros((len(S), 12))
    vz = V[:, 1] / cap["Vz"]
    Mdy = np.full(len(S), cap["My"])
    Mdz = np.full(len(S), cap["Mz"])
    if code == "IS800":
        hi = vz > 0.6
        Mdy = np.where(hi, cap["My"] - np.minimum((2 * vz - 1) ** 2, 1) * (cap["My"] - min(cap["Mf"], cap["My"])), Mdy)
    elif code == "EC3":
        Mdy = np.where(vz > 0.5, cap["My"] * np.maximum(1 - np.minimum((2 * vz - 1) ** 2, 1) * 0.5, 0.01), Mdy)
    Mb = np.minimum(cap["Mb"], Mdy)
    Pc = min(cap["Ncy"], cap["Ncz"])
    R[:, 0], R[:, 1] = Nt / cap["Nt"], Nc / Pc
    R[:, 2], R[:, 3], R[:, 4] = My / Mdy, My / Mb, Mz / Mdz
    R[:, 5], R[:, 6] = vz, V[:, 0] / cap["Vy"]
    if code == "AISC360":
        for col, r in ((7, R[:, 0]), (8, R[:, 1])):
            m = My / Mb + Mz / Mdz
            on = (Nt if col == 7 else Nc) > 0
            R[:, col] = np.where(on | (Nt + Nc == 0), np.where(r >= 0.2, r + 8 / 9 * m, r / 2 + m), 0)
    else:
        n = np.maximum(Nt, Nc) / cap["Ns"]
        lin = n + My / Mdy + Mz / Mdz
        if cap["I"] and cap["class"] <= 2:
            if code == "IS800":
                a = np.minimum(1.11 * (1 - n), 1)
                b = np.where(n <= 0.2, 1.0, np.minimum(1.56 * (1 - n) * (n + 0.6), 1))
            else:
                w = cap["a"]
                a = np.minimum((1 - n) / (1 - 0.5 * w), 1)
                b = np.where(n <= w, 1.0, 1 - ((n - w) / (1 - w)) ** 2)
            ok = n < 0.999
            a, b = np.where(ok, np.maximum(a, 1e-6), 1), np.where(ok, np.maximum(b, 1e-6), 1)
            al = np.maximum(5 * n, 1.0)
            ry, rz = np.minimum(My / Mdy / a, 1e3), np.minimum(Mz / Mdz / b, 1e3)
            # Express the power law as a load-proportional style ratio, never below its members.
            R[:, 7] = np.where(ok, np.maximum.reduce([ry**2 + rz**al, ry, rz, n]), lin)
        else:
            R[:, 7] = lin
        Cy, Cz = (0.9, 0.9) if par["sway"] else (_cm(S[:, :, 4]), _cm(S[:, :, 5]))
        ny, nz = Nc / cap["Ncy"], Nc / cap["Ncz"]
        Cl = np.maximum(_cm(S[:, :, 4]), 0.4)
        ly, lz = cap["lam_y"], cap["lam_z"]
        if code == "IS800":
            kM = 1 + np.clip(ly - 0.2, 0, 0.8) * ny
            km = 1 + np.clip(lz - 0.2, 0, 0.8) * nz
            klt = 1 - np.minimum(0.1 * min(cap["lam_lt"], 1.0) * nz / (Cl - 0.25), 1)
            klt = np.maximum(klt, 1 - 0.1 * nz / (Cl - 0.25))
            e1 = nz + km * Cz * Mz / Mdz + np.clip(klt, 0, 1) * My / Mb
            e2 = ny + 0.6 * km * Cz * Mz / Mdz + kM * Cy * My / Mb
        else:
            if cap["class"] <= 2:
                kyy = Cy * (1 + np.clip(ly - 0.2, 0, 0.8) * ny)
                kzz = Cz * (1 + (np.clip(2 * lz - 0.6, 0, 1.4) if cap["I"] else np.clip(lz - 0.2, 0, 0.8)) * nz)
                kyz = 0.6 * kzz
                kzy = 1 - 0.1 * min(lz, 1) * nz / (Cl - 0.25) if cap["lam_lt"] else 0.6 * kyy
            else:
                kyy = Cy * (1 + 0.6 * min(ly, 1) * ny)
                kzz = Cz * (1 + 0.6 * min(lz, 1) * nz)
                kyz = kzz
                kzy = 1 - 0.05 * min(lz, 1) * nz / (Cl - 0.25) if cap["lam_lt"] else 0.8 * kyy
            e1 = nz + np.clip(kzy, 0, None) * My / Mb + kzz * Mz / Mdz
            e2 = ny + kyy * My / Mb + kyz * Mz / Mdz
        R[:, 8] = np.where(Nc > 0, np.maximum(e1, e2), My / Mb + Mz / Mdz)
    lim = np.where(Nc > 1e-6 * cap["Ns"], par["slender_c"], par["slender_t"])
    R[:, 9] = max(cap["sy"], cap["sz"]) / lim
    rt = np.abs(S[:, :, 3]).max(1) / cap["T"]
    v = np.maximum(R[:, 5], R[:, 6])
    both = np.maximum(v + rt, np.maximum(R[:, 7], R[:, 8]) + (v + rt) ** 2 - v**2)
    R[:, 11] = np.where(rt > 0, both, 0)
    return R


def deflection(S: np.ndarray, L: float, EIy: float, EIz: float, xs: np.ndarray) -> np.ndarray:
    """Largest deflection from the chord per combination, from moment curvature."""
    x = xs * L
    h = np.diff(x)
    out = []
    for q, EI in ((4, EIy), (5, EIz)):
        k = S[:, :, q] / EI
        th = np.concatenate([np.zeros((len(S), 1)), np.cumsum((k[:, 1:] + k[:, :-1]) / 2 * h, 1)], 1)
        inc = th[:, :-1] * h + (k[:, :-1] / 3 + k[:, 1:] / 6) * h * h
        w = np.concatenate([np.zeros((len(S), 1)), np.cumsum(inc, 1)], 1)
        out.append(w - w[:, -1:] * xs)
    return np.hypot(*out).max(1)


def _free(m: ProModel, at: dict, plates: set, ends: list) -> list:
    """Whether the first and last node of a run carry nothing but that run."""
    return [
        len(at[n]) == 1 and n not in plates and not m.fix[n, :3].any() and not m.spring[n, :3].any()
        for n in (ends[0], ends[-1])
    ]


def member_chains(m: ProModel) -> list:
    """Runs of collinear frame members that act as one beam or column, as (members, nodes) in order."""
    at: dict = {}
    for e in range(len(m.mids)):
        for n in m.conn[e]:
            at.setdefault(int(n), []).append(e)
    plates = {int(n) for q in m.pnodes for n in q} | set(m.scon.ravel().tolist())

    def through(n: int) -> bool:
        es = at[n]
        if len(es) != 2 or n in plates or m.fix[n].any() or m.spring[n].any() or m.kind[es].any():
            return False
        a, b = es
        ends = [m.rel[e, 6 * int(m.conn[e, 1] == n) + 3 : 6 * int(m.conn[e, 1] == n) + 6].any() for e in es]
        return m.msec[a] == m.msec[b] and abs(m.E[a, 0] @ m.E[b, 0]) > 0.99999 and not any(ends)

    seen: set = set()
    out = []
    for seg in m.raw.get("physical", {}).values():  # members that a mesh has cut stay one member
        es = [m.mix[k] for k in seg if k in m.mix]
        if len(es) < 2 or m.kind[es].any():
            continue
        first = m.conn[es[0]]
        ns = [int(first[0] if first[1] in m.conn[es[1]] else first[1])]
        for e in es:
            ns.append(int(m.conn[e, 1] if m.conn[e, 0] == ns[-1] else m.conn[e, 0]))
        seen |= set(es)
        out.append((es, ns, _free(m, at, plates, ns)))
    for e in np.flatnonzero(m.kind == 0):
        if int(e) in seen:
            continue
        es, ns = [int(e)], [int(n) for n in m.conn[e]]
        seen.add(int(e))
        for back in (False, True):
            if back:
                es, ns = es[::-1], ns[::-1]
            while through(ns[-1]):
                q = next((q for q in at[ns[-1]] if q not in seen), None)
                if q is None:
                    break
                es.append(int(q))
                seen.add(int(q))
                ns.append(int(m.conn[q, 1] if m.conn[q, 0] == ns[-1] else m.conn[q, 0]))
        free = _free(m, at, plates, ns)
        out.append((es, ns, free))
    return out


def _deflections(A: object, sv: list, par: list, lim0: float) -> np.ndarray:
    """Deflection ratios (result, member, local plane z/y) of whole spans.

    Spans are measured from the line between their ends. A cantilever is measured at its free tip from
    its support and uses twice its length, so L/300 for a span means L/150 for a cantilever.
    """
    m = A.m
    out = np.zeros((len(sv), len(m.mids), 2))
    if not len(m.mids):
        return out
    x = m.xs * m.L[:, None]
    h = np.diff(x, axis=1)
    limit = m.L / np.array([par[e].get("deflection_limit", lim0) for e in range(len(m.mids))])
    for i, r in enumerate(sv):
        for q, comp, col in ((0, 4, 3), (1, 5, 4)):  # chord deflection from the curvature of every member
            k = r["S"][:, :, comp] / (m.prop[:, 0] * m.prop[:, col])[:, None]
            th = np.concatenate([np.zeros((len(k), 1)), np.cumsum((k[:, 1:] + k[:, :-1]) / 2 * h, 1)], 1)
            inc = th[:, :-1] * h + (k[:, :-1] / 3 + k[:, 1:] / 6) * h * h
            w = np.concatenate([np.zeros((len(k), 1)), np.cumsum(inc, 1)], 1)
            out[i, :, q] = np.where(m.kind == 0, np.abs(w - w[:, -1:] * m.xs).max(1) / limit, 0)
    for es, ns, free in member_chains(m):
        n = np.array(ns)
        X = m.X[n]
        L = float(np.linalg.norm(X[-1] - X[0]))
        t = (np.linalg.norm(X - X[0], axis=1) / L)[:, None]
        axes = m.E[es[0], [2, 1]]  # depth direction, then width direction
        if any(free) and not all(free):
            root = -1 if free[0] else 0
            g = lambda U, n=n, root=root, axes=axes: ((v := U.reshape(-1, 6)[n, :3]) - v[root]) @ axes.T
            span = 2 * L
        elif len(es) > 1:
            g = lambda U, n=n, t=t, axes=axes: ((v := U.reshape(-1, 6)[n, :3]) - (1 - t) * v[0] - t * v[-1]) @ axes.T
            span = L
        else:
            continue
        for i, r in enumerate(sv):
            q, d = A.respond(r, g)
            w = (np.abs(q) + d).max(0)
            for e in es:
                now = w / (span / par[e].get("deflection_limit", lim0))
                own = 0.5 if span > L else 1.0  # a cantilever member's own bow also uses twice the length
                out[i, e] = np.maximum(out[i, e] * own * m.L[e] / L if span > L else out[i, e], now)
    return out


def annex_d_factors(m: ProModel, sway: bool) -> dict:
    """Effective length factors of vertical members from IS 800:2007 Annex D."""
    vert = np.abs(m.E[:, 0, m.up]) > 0.95
    frame = m.kind == 0
    plan = [k for k in range(3) if k != m.up]
    out = {}
    stiff = np.zeros((m.n, 2, 2))  # node, plane, (column, beam)
    for e in np.flatnonzero(frame):
        k = m.prop[e, 3:5] / m.L[e]
        for end in range(2):
            n = m.conn[e, end]
            if m.rel[e, 6 * end + 4] and not vert[e]:
                continue
            if vert[e]:
                for ax in range(2):  # ax 0: sway along local z using Iy
                    d = m.E[e, 2 - ax, plan]
                    stiff[n, int(abs(d[1]) > abs(d[0])), 0] += k[ax]
            else:
                d = np.abs(m.E[e, 0, plan])
                stiff[n, int(d[1] > d[0]), 1] += k[0]
    for e in np.flatnonzero(frame & vert):
        ks = []
        for ax in range(2):
            d = m.E[e, 2 - ax, plan]
            pl = int(abs(d[1]) > abs(d[0]))
            b = []
            for n in m.conn[e]:
                if m.fix[n, 3:5].all() if m.up == 2 else m.fix[n, [3, 5]].all():
                    b.append(0.0)  # fixed end
                elif m.fix[n, :3].all():
                    b.append(1.0)  # pinned base
                else:
                    c, g = stiff[n, pl]
                    b.append(c / max(c + g, 1e-30))
            s, p = b[0] + b[1], b[0] * b[1]
            if sway:
                den = 1 - 0.8 * s + 0.6 * p
                ks.append(min(10.0, math.sqrt(max(1 - 0.2 * s - 0.12 * p, 1e-9) / max(den, 1e-3))))
            else:
                ks.append((1 + 0.145 * s - 0.265 * p) / (2 - 0.364 * s - 0.247 * p))
        out[int(e)] = ks
    return out


DESIGN = (
    "code",
    "parameters",
    "strength",
    "service",
    "deflection_limit",
    "groups",
    "target",
    "effective_length",
    "second_order",
    "stiffness_factor",
    "analysis",
    "max_iterations",
)


def rated(sec: dict, mat: dict, G: float, S: np.ndarray, code: str, par: dict, cache: dict | None = None) -> tuple:
    """Capacity and ratios, with the web classified for the actual axial compression."""
    fy, fu = strength(sec, par, mat)
    n = max(0.0, -float(S[:, :, 0].min())) / (sec["A"] * fy) if S.size else 0.0
    n = min(1.0, math.ceil(n * 20) / 20) if n > 1e-6 else 0.0  # rounded up so results can be cached
    key = (sec.get("name"), sec["A"], sec["Iy"], fy, fu, mat["E"], n, *(par.get(q) for q in PARAM[1:]))
    cap = cache.get(key) if cache is not None else None
    if cap is None:
        cap = member_capacity(sec, mat["E"], G, fy, fu, code, {**par, "axial_ratio": n})
        if cache is not None:
            cache[key] = cap
    return cap, utilisation(cap, S, code, par)


def _parameters(m: ProModel, d: dict) -> list:
    base = {
        "ky": 1.0,
        "kz": 1.0,
        "cb": 1.0,
        "net_area_ratio": 1.0,
        "slender_c": 180.0,
        "slender_t": 400.0,
        "sway": False,
        "cantilever": False,
    }
    if d["code"] == "AISC360":
        base |= {"slender_c": 200.0, "slender_t": 300.0}
    par = [dict(base) for _ in m.mids]
    auto = d.get("effective_length", "user")
    require(auto in ("user", "sway", "braced"), "effective_length must be user, sway or braced")
    if auto != "user":
        for e, k in annex_d_factors(m, auto == "sway").items():
            par[e] |= {"ky": k[0], "kz": k[1], "sway": auto == "sway"}
    for seg in m.raw.get("physical", {}).values():
        e = [m.mix[k] for k in seg if k in m.mix]
        for i in e:
            par[i] |= {k: float(m.L[e].sum()) for k in ("ly", "lz")}
    for r in items(d.get("parameters", []), "design parameters", 5000):
        obj(r, PARAM, ("members",), "design parameters")
        ids = m.mids if r["members"] == "all" else r["members"]
        for k in PARAM[1:]:
            if k in r and k not in ("grade", "sway", "cantilever"):
                num(r[k], k, 1e-6, 1e10)
        for k in ids:
            require(k in m.mix, f"Design parameter for unknown member {k}")
            par[m.mix[k]].update({q: v for q, v in r.items() if q != "members"})
    for e, p in enumerate(par):
        for k in ("ly", "lz"):
            p.setdefault(k, float(m.L[e]))
        p.setdefault("llt", p["lz"])
    return par


def design_members(A: object, results: list, d: dict) -> list:
    """Check every steel member against strength and service combinations."""
    m = A.m
    code = d["code"]
    names = {r["id"] for r in results}
    base = lambda n: n[:-3] if n.endswith(("(+)", "(-)")) else n
    known = {base(n) for n in names}
    strengths = d.get("strength") or [k for k in (m.combos or m.cases)]
    service = d.get("service", [])
    for k in [*strengths, *service]:
        require(k in known, f"Design refers to unknown combination {k}")
    st = [r for r in results if base(r["id"]) in strengths]
    sv = [r for r in results if base(r["id"]) in service]
    par = _parameters(m, d)
    cache: dict = {}
    rows = []
    St = np.stack([r["S"] for r in st], 1) if st else np.zeros((len(m.mids), 0, 1, 6))
    lim0 = num(d.get("deflection_limit", 300), "deflection limit L/n", 50, 5000)
    clauses = CLAUSES[code]
    sag = _deflections(A, sv, par, lim0) if sv else None
    skipped = []
    for e, k in enumerate(m.mids):
        s = m.secs[m.msec[e]]
        if s.get("shape") in (None, "RECT", "CIRC"):
            why = "no steel profile given" if s.get("shape") is None else "solid section, not a steel profile"
            skipped.append({"member": k, "reason": why})
            continue
        mat, p = m.mats[m.mmat[e]], par[e]
        cap, R = rated(s, mat, m._g(mat), St[e], code, p, cache)
        dr = np.hypot(*sag[:, e].T) if sag is not None else np.zeros(1)
        ratios = R.max(0)
        ratios[10] = dr.max()
        use = ratios.copy()
        if code != "IS800":
            use[9] = 0  # advisory only
        q = int(np.argmax(use))
        c = sv[int(np.argmax(dr))]["id"] if q == 10 else st[int(np.argmax(R[:, q]))]["id"]
        rows.append(
            {
                "member": k,
                "profile": s.get("name", m.msec[e]),
                "utilization": float(use[q]),
                "status": "PASS" if use[q] <= 1 + 1e-9 else "FAIL",
                "clause": clauses[q],
                "combination": c,
                "class": cap["class"],
                "checks": dict(zip(clauses, ratios.tolist(), strict=True)),
                "notes": cap["note"]
                + (
                    ["torsion is resisted by uniform twisting only; check the angle of twist"]
                    if ratios[11] > 0.05 and s["shape"] not in ("BOX", "PIPE")
                    else []
                ),
                "capacity": {q: cap[q] for q in ("Nt", "Ncy", "Ncz", "My", "Mb", "Mz", "Vy", "Vz", "T")},
                "slenderness": [cap["sy"], cap["sz"]],
                "k_factors": [p["ky"], p["kz"]],
                "fy_Pa": cap["fy"],
            }
        )
    require(rows, "No members with a steel profile were found")
    d["_skipped"] = skipped
    return rows


NOTICE = (
    "Clause equations are implemented from published design literature, not checked against a licensed copy of the "
    "standard. Connections, web bearing, stiffeners, fatigue, fire and seismic detailing are outside this check. "
    "A qualified engineer must verify the results."
)


def _design_input(model: dict) -> tuple:
    d = obj(model.get("design") or {}, DESIGN, (), "design")
    d = {"code": "IS800", **d}
    require(d["code"] in CODES, "Steel code must be IS800, AISC360 or EC3")
    o = dict(d.get("analysis") or {})
    for k in ("second_order", "stiffness_factor"):
        if k in d:
            o[k] = d[k]
    if d["code"] == "AISC360":  # AISC 360 C2 requires second-order effects in every analysis
        o.setdefault("second_order", True)
    return d, o


def _warnings(d: dict, o: dict) -> list:
    out = []
    if not o.get("second_order"):
        out.append(
            "First-order analysis: AISC 360 C2 requires second-order effects, so utilisation is too low"
            if d["code"] == "AISC360"
            else "First-order analysis: switch on second_order for frames that sway"
        )
    elif d["code"] == "AISC360" and not o.get("stiffness_factor"):
        out.append(
            "Second-order analysis with full stiffness. For the direct analysis method set stiffness_factor to 0.8 "
            "and add notional loads; otherwise use sway effective length factors"
        )
    if d.get("effective_length", "user") == "user" and not d.get("parameters"):
        out.append("Effective length factors are 1.0. Set effective_length to sway for frames without bracing")
    if not d.get("service"):
        out.append("No service combinations were given, so deflection was not checked")
    if d.get("_skipped"):
        out.append(f"{len(d['_skipped'])} members were not checked; see not_checked")
    return out


def steel_design(model: dict) -> dict:
    """Analyse the model and check all steel members."""
    d, o = _design_input(model)
    A, res, summary, _ = run_analysis(model, o)
    rows = design_members(A, res, d)
    m = A.m
    mass = float(sum(m.prop[:, 8] * m.prop[:, 2] * m.L))
    return plain(
        {
            "code": d["code"],
            "members": rows,
            "failures": sum(r["status"] == "FAIL" for r in rows),
            "max_utilization": max(r["utilization"] for r in rows),
            "steel_mass_kg": mass,
            "summary": summary,
            "not_checked": d["_skipped"],
            "warnings": _warnings(d, o),
            "notice": NOTICE,
        }
    )


def select_sections(model: dict) -> dict:
    """Choose the lightest family sections, re-analysing until sizes settle."""
    d, o = _design_input(model)
    groups = items(d.get("groups", []), "design groups", 500, 1)
    target = num(d.get("target", 1.0), "target utilisation", 0.3, 1.0)
    limit = int(num(d.get("max_iterations", 12), "iterations", 1, 40))
    model = {**model, "members": [dict(r) for r in model["members"]], "sections": list(model["sections"])}
    by = {r["id"]: r for r in model["members"]}
    state = []
    for g in groups:
        obj(g, ("id", "members", "family", "sections"), ("id", "members"), "design group")
        cand = g.get("sections") or family(g.get("family", "ISMB"))
        cand = sorted(cand, key=lambda n: section(n)["A"])
        require(all(k in by for k in g["members"]) and g["members"], f"Group {g['id']}: unknown members")
        state.append({"id": g["id"], "members": g["members"], "names": cand, "k": len(cand) // 2, "floor": 0})
    seen = {s["id"] for s in model["sections"]}
    for st in state:
        for n in st["names"]:
            if f"AUTO-{n}" not in seen:
                model["sections"].append({"id": f"AUTO-{n}", "profile": n})
                seen.add(f"AUTO-{n}")
    history = []
    for it in range(1, limit + 1):
        for st in state:
            for k in st["members"]:
                by[k]["section"] = f"AUTO-{st['names'][st['k']]}"
        A, res, summary, _ = run_analysis(model, o)
        rows = {r["member"]: r for r in design_members(A, res, d)}
        history.append(
            {
                "iteration": it,
                "sizes": {st["id"]: st["names"][st["k"]] for st in state},
                "max_utilization": max(r["utilization"] for r in rows.values()),
                "steel_mass_kg": float(sum(A.m.prop[:, 8] * A.m.prop[:, 2] * A.m.L)),
            }
        )
        change = False
        for st in state:
            now = max(rows[k]["utilization"] for k in st["members"])
            pick = _lightest(A, res, d, st, target)
            if now > target:
                st["floor"] = max(st["floor"], min(st["k"] + 1, len(st["names"]) - 1))
                pick = max(pick, st["floor"])
            pick = max(pick, st["floor"])
            if pick != st["k"]:
                change = True
            st["k"] = pick
        if not change:
            break
    out = [
        {
            "id": st["id"],
            "section": st["names"][st["k"]],
            "members": len(st["members"]),
            "utilization": max(rows[k]["utilization"] for k in st["members"]),
        }
        for st in state
    ]
    final = {
        **model,
        "sections": [
            s
            for s in model["sections"]
            if not s["id"].startswith("AUTO-") or s["id"] in {r["section"] for r in model["members"]}
        ],
    }
    return plain(
        {
            "code": d["code"],
            "converged": not change,
            "iterations": it,
            "history": history,
            "groups": out,
            "members": list(rows.values()),
            "max_utilization": max(r["utilization"] for r in rows.values()),
            "failures": sum(r["status"] == "FAIL" for r in rows.values()),
            "steel_mass_kg": history[-1]["steel_mass_kg"],
            "model": final,
            "not_checked": d["_skipped"],
            "warnings": _warnings(d, o),
            "notice": NOTICE,
        }
    )


def _lightest(A: object, res: list, d: dict, st: dict, target: float) -> int:
    """Lightest candidate that passes with the current force distribution."""
    m = A.m
    par = _parameters(m, d)
    base = lambda n: n[:-3] if n.endswith(("(+)", "(-)")) else n
    names = d.get("strength") or list(m.combos or m.cases)
    S = [r["S"] for r in res if base(r["id"]) in names]
    V = [r for r in res if base(r["id"]) in d.get("service", [])]
    require(S, "No strength combinations")
    sag = _deflections(A, V, par, d.get("deflection_limit", 300)) if V else None
    for k, n in enumerate(st["names"]):
        s = section(n)
        for q in st["members"]:
            e = m.mix[q]
            mat, p = m.mats[m.mmat[e]], par[e]
            _, R = rated(s, mat, m._g(mat), np.stack([x[e] for x in S]), d["code"], p)
            top = R[:, : 10 if d["code"] == "IS800" else 9].max()
            top = max(top, R[:, 11].max())
            if sag is not None and top <= target:
                p0 = m.prop[e]
                top = max(top, np.hypot(sag[:, e, 0] * p0[3] / s["Iy"], sag[:, e, 1] * p0[4] / s["Iz"]).max())
            if top > target:
                break
        else:
            return k
    return len(st["names"]) - 1


def steel_member_check(
    profile: str,
    code: str,
    fy_Pa: float,
    fu_Pa: float,
    length_m: float,
    actions: list,
    parameters: dict | None = None,
    E_Pa: float = 2.0e11,
    G_Pa: float = 7.7e10,
) -> dict:
    """Check one member for constant actions [N, Vy, Vz, T, My, Mz]; tension positive."""
    s = section(profile)
    p = {
        "ky": 1.0,
        "kz": 1.0,
        "cb": 1.0,
        "net_area_ratio": 1.0,
        "slender_c": 180.0,
        "slender_t": 400.0,
        "sway": False,
        "cantilever": False,
        "ly": length_m,
        "lz": length_m,
        **obj(parameters or {}, PARAM[1:], (), "parameters"),
    }
    p.setdefault("llt", p["lz"])
    num(length_m, "length", 1e-3, 1000)
    if not isinstance(actions, list) or len(actions) != 6:
        raise ModelError("Six member actions are required")
    mat = {"E": num(E_Pa, "E", 1e9, 1e12)}
    p |= {"fy": num(fy_Pa, "fy", 1e8, 1e9), "fu": num(fu_Pa, "fu", 1e8, 2e9)}
    S = np.tile(np.array([num(a, "action") for a in actions], float), (1, 11, 1))
    cap, R = rated(s, mat, num(G_Pa, "G", 1e8, 1e12), S, code, p)
    R = R[0]
    use = R.copy()
    if code != "IS800":
        use[9] = 0
    q = int(np.argmax(use))
    return plain(
        {
            "code": code,
            "profile": s["name"],
            "utilization": use[q],
            "clause": CLAUSES[code][q],
            "status": "PASS" if use[q] <= 1 else "FAIL",
            "checks": dict(zip(CLAUSES[code], R.tolist(), strict=True)),
            "capacity": cap,
            "notice": NOTICE,
        }
    )
