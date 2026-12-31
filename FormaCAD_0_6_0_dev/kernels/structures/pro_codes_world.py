"""Member capacities for the Brazilian, Taiwanese, Russian, Japanese and Mexican rules, and rectangular concrete beams for six more codes.

Units are SI. Every set is written from published design literature; ``basis`` in the CAD bridge tells which source was read.
"""

from __future__ import annotations

import math

STEEL_WORLD = ("NBR8800", "TWLRFD", "SP16", "AIJ2005", "NTCMX")
RC_WORLD = ("NBR6118", "NZS3101", "SP63", "NTCCMX", "AIJRC")
E_WORLD = {"NBR8800": 2.0e11, "TWLRFD": 2.0e11, "SP16": 2.06e11, "AIJ2005": 2.05e11, "NTCMX": 2.0e11}


def plate_limits(code: str, shape: str, E: float, fy: float) -> tuple:
    """(flange compact, flange limit), (web in bending compact, limit) or the diameter limits of a pipe."""
    q = math.sqrt(E / fy)
    if shape == "PIPE":
        return {
            "SP16": (0.0, 90.0),
            "AIJ2005": (0.0, 0.114 * E / fy),
        }.get(code, (0.07 * E / fy, 0.11 * E / fy))
    if code == "SP16":  # elastic modulus only
        return (0.0, (1.2 if shape == "BOX" else 0.44) * q), (0.0, 3.5 * q)
    if code == "AIJ2005":
        return (0.0, (1.6 if shape == "BOX" else 0.53) * q), (0.0, 2.4 * q)
    return (
        ((1.12 * q, 1.40 * q), (2.42 * q, 5.70 * q)) if shape == "BOX" else ((0.38 * q, 0.56 * q), (3.76 * q, 5.70 * q))
    )


def web_compression_limit(code: str, shape: str, E: float, fy: float) -> float:
    """Clear depth over thickness up to which the web is fully effective in uniform compression."""
    f, q, box = fy / 1e6, math.sqrt(E / fy), shape == "BOX"
    return {
        "AS4100": (40 if box else 45) * math.sqrt(250 / f),
        "CSAS16": 670 / math.sqrt(f),
        "BS5950": 40 * math.sqrt(275 / f),
        "GB50017": 40 * math.sqrt(235 / f),
        "SP16": 1.30 * q,
        "AIJ2005": 1.60 * q,
    }.get(code, (1.40 if box else 1.49) * q)


def effective_area(s: dict, code: str, E: float, fy: float) -> float:
    """Gross area less the web depth beyond the limit; AS 4100, CSA S16, GB 50017 and AIJ state this method."""
    if s["shape"] == "PIPE":
        return s["A"]
    d, n = s["h"] - 2 * s["tf"], 2 if s["shape"] == "BOX" else 1
    return s["A"] - n * s["tw"] * max(d - web_compression_limit(code, s["shape"], E, fy) * s["tw"], 0)


def _peak_area(s: dict) -> float:
    """Shear force divided by the largest shear stress in the section."""
    return s["A"] / 2 if s["shape"] == "PIPE" else 2 * s["Iy"] * s["tw"] * (2 if s["shape"] == "BOX" else 1) / s["Zy"]


def _web_shear(s: dict, E: float, fy: float) -> float:
    if s["shape"] == "PIPE":
        return 1.0
    w, a = (s["h"] - 2 * s["tf"]) / s["tw"], math.sqrt(5 * E / fy)
    return 1.0 if w <= 1.10 * a else 1.10 * a / w if w <= 1.37 * a else 1.24 * (1.10 * a / w) ** 2


def _aisc_bending(s: dict, fy: float, E: float, Mp: float, Lb: float, cb: float, fr: float, mcr) -> float:
    """Plastic, inelastic and elastic lateral buckling, linear between Lp and Lr."""
    lp, Mr = 1.76 * math.sqrt(s["Iz"] / s["A"]) * math.sqrt(E / fy), (fy - fr) * s["Wy"]
    if Lb <= lp:
        return Mp
    M = mcr(Lb)
    if M <= Mr:
        return min(Mp, cb * M)
    lo, hi = lp, 1e4
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mcr(mid) > Mr else (lo, mid)
    return min(Mp, cb * (Mp - (Mp - Mr) * (Lb - lp) / max(hi - lp, 1e-9)))


def russian_phi(lam: float, curve: str) -> float:
    """SP 16.13330 clause 7.1.3 for the conditional slenderness."""
    a, b, cap = {"a": (0.03, 0.06, 3.8), "b": (0.04, 0.09, 4.4), "c": (0.04, 0.14, 5.8)}[curve]
    if lam < 0.4:
        return 1.0
    d = 9.87 * (1 - a + b * lam) + lam * lam
    p = 0.5 * (d - math.sqrt(d * d - 39.48 * lam * lam)) / lam**2
    return min(p, 1.0, 7.6 / lam**2) if lam > cap else min(p, 1.0)


def steel_capacity(
    s: dict, code: str, fy: float, fu: float, E: float, lam: list, Lb: float, Z: tuple, cf: float, short: bool
) -> tuple:
    """Capacities, minor shear stress and notes. ``lam`` holds L/r about both axes, ``Z`` the usable moduli."""
    from kernels.structures.pro_steel import critical_moment

    A, I, G = s["A"], s["shape"] == "I", E / 2.6
    Ae, q = effective_area(s, code, E, fy), [v / math.pi * math.sqrt(fy / E) for v in lam]
    av = {"BOX": 2 * s["h"] * s["tw"], "PIPE": 0.5 * A}.get(s["shape"], s["h"] * s["tw"])
    mcr = lambda L, c=1.0: critical_moment(s, E, G, L, c)
    note = []
    if code in ("NBR8800", "TWLRFD"):
        cv = _web_shear(s, E, fy)
        rolled = s.get("rolled", True)
        if code == "NBR8800":
            r, rc, x = 1 / 1.10, 1 / 1.10, [0.658 ** (v * v) if v <= 1.5 else 0.877 / v**2 for v in q]
            fr, nu = 0.3 * fy, A * fu / 1.35
        else:
            r, rc, x = 0.90, 0.85, [math.exp(-0.419 * v * v) if v <= 1.5 else 0.877 / v**2 for v in q]
            fr, nu = max(0.3 * fy, 69e6 if rolled else 114e6), 0.75 * A * fu
        Mp = min(Z[0], 1.5 * s["Wy"]) * fy
        Mb = _aisc_bending(s, fy, E, Mp, Lb, cf, fr, mcr) if I else Mp
        cap = {
            "Nt": min(r * A * fy, nu),
            "Ncy": rc * x[0] * Ae * fy,
            "Ncz": rc * x[1] * Ae * fy,
            "My": r * Mp,
            "Mb": r * Mb,
            "Mz": r * min(Z[1], 1.5 * s["Wz"]) * fy,
            "Vz": r * 0.6 * fy * av * cv,
        }
        return cap, r * 0.6 * fy, note
    if code == "NTCMX":
        n, r = 1.4, 0.9
        x = [(1 + v ** (2 * n)) ** (-1 / n) for v in q]
        Mp = min(Z[0], 1.5 * s["Wy"]) * fy
        Mb = Mp
        if I:
            Mu = mcr(Lb, cf)
            Mb = min(Mp, 1.15 * Mp * (1 - 0.28 * Mp / Mu)) if Mu > 2 / 3 * Mp else Mu
        cap = {
            "Nt": min(r * A * fy, 0.75 * A * fu),
            "Ncy": r * x[0] * Ae * fy,
            "Ncz": r * x[1] * Ae * fy,
            "My": r * Mp,
            "Mb": r * Mb,
            "Mz": r * min(Z[1], 1.5 * s["Wz"]) * fy,
            "Vz": r * 0.6 * fy * av * _web_shear(s, E, fy),
        }
        return cap, r * 0.6 * fy, ["Column exponent n = 1.4 is for hot-rolled sections"]
    if code == "SP16":
        R = fy / 1.05
        c = ("b", "c") if I else ("a", "a") if s.get("rolled", True) else ("b", "b")
        x = [russian_phi(v * math.sqrt(R / E), k) for v, k in zip(lam, c, strict=True)]
        pb = 1.0
        if I:
            pb = mcr(Lb, cf) / (s["Wy"] * R)
            pb = pb if pb <= 0.85 else min(0.68 + 0.21 * pb, 1.0)
        cap = {
            "Nt": A * R,
            "Ncy": x[0] * Ae * R,
            "Ncz": x[1] * Ae * R,
            "My": s["Wy"] * R,
            "Mb": pb * s["Wy"] * R,
            "Mz": s["Wz"] * R,
            "Vz": 0.58 * R * _peak_area(s),
        }
        note = [
            "Material factor 1.05 and working-condition factor 1.0; use the project values",
            "Eccentric compression uses an amplified sum, not the phi-e tables of SP 16",
        ]
        return cap, 0.58 * R, note
    # AIJ: allowable stress, F taken as fy; permanent loads, 1.5 times for short-term loads
    k = 1.5 if short else 1.0
    L0 = math.sqrt(math.pi**2 * E / (0.6 * fy))
    x = []
    for v in lam:
        t = v / L0
        x.append((1 - 0.4 * t * t) / (1.5 + 2 / 3 * t * t) if t <= 1 else 0.277 / t**2)
    fb = 1 / 1.5
    if I:
        lb = math.sqrt(s["Wy"] * fy / mcr(Lb, min(cf, 2.3)))
        e, p = 1 / math.sqrt(0.6), 0.3
        nu = 1.5 + 2 / 3 * (lb / e) ** 2
        fb = 1 / nu if lb <= p else (1 - 0.4 * (lb - p) / (e - p)) / nu if lb <= e else 1 / (2.17 * lb * lb)
    cap = {
        "Nt": k * A * fy / 1.5,
        "Ncy": k * x[0] * Ae * fy,
        "Ncz": k * x[1] * Ae * fy,
        "My": k * s["Wy"] * fy / 1.5,
        "Mb": k * fb * s["Wy"] * fy,
        "Mz": k * s["Wz"] * fy / 1.5,
        "Vz": k * fy / (1.5 * math.sqrt(3)) * _peak_area(s),
    }
    return (
        cap,
        k * fy / (1.5 * math.sqrt(3)),
        [
            "Allowable stresses: use unfactored load combinations",
            "Loads taken as " + ("short-term" if short else "long-term"),
        ],
    )


# ------------------------------------------------------------ concrete beams


def _interp(x: float, table: list) -> float:
    for (a, u), (b, v) in zip(table, table[1:]):
        if a <= x <= b:
            return u + (v - u) * (x - a) / (b - a)
    raise ValueError


SP63_RB = [
    (15, 8.5),
    (20, 11.5),
    (25, 14.5),
    (30, 17.0),
    (35, 19.5),
    (40, 22.0),
    (45, 25.0),
    (50, 27.5),
    (55, 30.0),
    (60, 33.0),
]
SP63_RBT = [
    (15, 0.75),
    (20, 0.90),
    (25, 1.05),
    (30, 1.15),
    (35, 1.30),
    (40, 1.40),
    (45, 1.50),
    (50, 1.60),
    (55, 1.70),
    (60, 1.80),
]


def rc_block(code: str, f: float, fy: float) -> tuple:
    """Block stress ratio, block depth ratio, steel factor, strength factor, neutral-axis limit; f and fy in MPa."""
    if code == "NBR6118":
        return 0.85 / 1.4, 0.8, 1 / 1.15, 1.0, 0.45
    if code == "NZS3101":
        xb = 0.003 / (0.003 + fy / 2e5)
        return (
            0.85 if f <= 55 else max(0.85 - 0.004 * (f - 55), 0.75),
            min(0.85, max(0.85 - 0.008 * (f - 30), 0.65)),
            1.0,
            0.85,
            0.75 * xb,
        )
    if code == "SP63":
        Rs = fy / 1.15
        return _interp(f, SP63_RB) / f, 0.8, 1 / 1.15, 1.0, 0.8 / (1 + Rs / 700) / 0.8
    xb = 0.003 / (0.003 + fy / 2e5)  # NTCCMX
    return 0.85, 0.85 if f <= 28 else max(1.05 - f / 140, 0.65), 1.0, 0.90, 0.75 * xb


def rc_minimum(code: str, f: float, fy: float, b: float, h: float, d: float) -> float:
    if code == "NBR6118":
        fctm = 0.3 * f ** (2 / 3)
        return max(0.0015, 0.8 * (b * h * h / 6) * 1.3 * fctm / (0.8 * h * fy / 1.15) / (b * h)) * b * h
    if code == "NZS3101":
        return max(math.sqrt(f) / (4 * fy), 1.4 / fy) * b * d
    if code == "SP63":
        return 0.001 * b * d
    return 0.22 * math.sqrt(f) / fy * b * d


def rc_shear(code: str, f: float, fv: float, b: float, d: float, rho: float, V: float) -> tuple:
    """Concrete part, largest shear, least and needed stirrup area per length, largest spacing. MPa and m."""
    if code == "NBR6118":  # model I
        fcd = f / 1.4
        Vc = 0.6 * 0.15 * f ** (2 / 3) * 1e6 * b * d
        Vm = 0.27 * (1 - f / 250) * fcd * 1e6 * b * d
        fd = min(fv / 1.15, 435.0)
        return (
            Vc,
            Vm,
            0.2 * 0.3 * f ** (2 / 3) / fv * b,
            max(V - Vc, 0) / (0.9 * d * fd * 1e6),
            min(0.6 * d, 0.3) if V <= 0.67 * Vm else min(0.3 * d, 0.2),
        )
    if code == "NZS3101":
        v = min(max(0.07 + 10 * rho, 0.08), 0.2) * math.sqrt(min(f, 50))
        Vc = 0.75 * v * 1e6 * b * d
        return (
            Vc,
            0.75 * min(0.2 * f, 8) * 1e6 * b * d,
            math.sqrt(f) / 16 / fv * b,
            max(V - Vc, 0) / (0.75 * fv * 1e6 * d),
            min(0.5 * d, 0.6),
        )
    if code == "SP63":  # projection taken as one effective depth
        Rb, Rbt, Rw = _interp(f, SP63_RB), _interp(f, SP63_RBT), min(0.8 * fv / 1.15, 300.0)
        Vc = 0.5 * Rbt * 1e6 * b * d
        return (
            Vc,
            0.3 * Rb * 1e6 * b * d,
            0.25 * Rbt / Rw * b,
            max(V - Vc, 0) / (0.75 * Rw * 1e6 * d),
            min(0.5 * d, 0.3),
        )
    r = math.sqrt(f)
    v = min((0.2 + 20 * rho) * 0.3, 0.16 / 0.3 * 0.3) * r if rho < 0.015 else 0.16 * r
    Vc = 0.75 * v * 1e6 * b * d
    return Vc, 0.75 * 0.8 * r * 1e6 * b * d, 0.1 * r * b / fv, max(V - Vc, 0) / (0.75 * fv * 1e6 * d), 0.5 * d


def japanese_beam(b: float, d: float, M: float, V: float, F: float, fy: float, fv: float, short: bool) -> dict:
    """AIJ allowable-stress beam, cracked elastic section with modular ratio 15. F, fy, fv in MPa."""
    k = 2.0 if short else 1.0
    fc, ft, fw = F / 3 * k, fy if short else min(fy / 1.5, 215.0), fv if short else min(fv / 1.5, 195.0)
    fs = min(F / 30, 0.49 + F / 100) * (1.5 if short else 1.0)
    xb = 15 * fc / (15 * fc + ft)
    Mb = 0.5 * fc * 1e6 * xb * (1 - xb / 3) * b * d * d
    j = 7 / 8 * d
    lo, hi = 1e-9, xb
    for _ in range(100):  # neutral axis where the steel works at ft
        x = (lo + hi) / 2
        m = ft * 1e6 / 15 * x / (1 - x) / 2 * x * (1 - x / 3) * b * d * d
        lo, hi = (x, hi) if m < M else (lo, x)
    As = M / (ft * 1e6 * d * (1 - hi / 3))
    Vc = b * j * fs * 1e6
    pw = max(0.002, 0.002 + max(V - Vc, 0) / (b * j * 0.5 * fw * 1e6))
    Vm = b * j * (fs + 0.5 * fw * (0.006 - 0.002)) * 1e6
    return {
        "As": max(As, 0.004 * b * d),
        "minimum": 0.004 * b * d,
        "balanced_Nm": Mb,
        "Vc": Vc,
        "Vm": Vm,
        "asv": pw * b,
        "smax": min(d / 2, 0.25),
        "bending_ok": M <= Mb,
    }
