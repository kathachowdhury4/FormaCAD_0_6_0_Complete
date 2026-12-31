"""Sheet-metal forming: bending springback, forming-limit diagram, blank holder, draw ratio, bend allowance."""

from __future__ import annotations

import math

import numpy as np


def springback(R_die, t, sy, E, nu=0.3, n=0.0, K=None, angle_deg=90.0, plane_strain=True) -> dict:
    """Elastic-plastic pure bending of a strip: Ri/Rf = 4 x^3 - 3 x + 1 with x = Ri sy' / (E' t) (perfectly plastic);
    for hardening (n > 0) the moment-curvature is integrated numerically and unloaded elastically."""
    Ep = E / (1 - nu**2) if plane_strain else E
    syp = sy * (2 / math.sqrt(3) if plane_strain else 1)
    Ri = R_die + t / 2
    if n == 0:
        x = Ri * syp / (Ep * t)
        ratio = 4 * x**3 - 3 * x + 1
    else:
        K = K or syp / (0.002**n)
        kap = 1 / Ri
        y = np.linspace(-t / 2, t / 2, 801)
        e = y * kap
        s = np.where(np.abs(e) <= syp / Ep, Ep * e, np.sign(e) * np.maximum(K * np.abs(e) ** n, syp))
        M = np.trapezoid(s * y, y)
        I = t**3 / 12
        kap_f = kap - M / (Ep * I)
        ratio = (1 / kap_f) / Ri if kap_f > 0 else np.inf
        ratio = 1 / ratio
    Rf = Ri / ratio
    ang_f = angle_deg * ratio
    return {"Ri": Ri, "Rf": Rf, "ratio": ratio, "final_angle_deg": ang_f, "springback_deg": angle_deg - ang_f}


def flc_keeler(t_mm, n):
    """Keeler-Brazier FLC0 (%) = (23.3 + 14.13 t) n / 0.21; left side slope ~ -1 (minor < 0), right side 0.6."""
    flc0 = (23.3 + 14.13 * t_mm) * n / 0.21 / 100
    minor = np.linspace(-0.4, 0.4, 81)
    major = np.where(minor < 0, flc0 - minor, flc0 + 0.6 * minor)
    return {"FLC0": flc0, "minor": minor, "major": major}


def flc_check(e1, e2, t_mm, n, margin=0.1) -> dict:
    f = flc_keeler(t_mm, n)
    lim = np.interp(e2, f["minor"], f["major"])
    return {
        "limit": float(lim),
        "safe": e1 <= lim - margin,
        "status": "safe" if e1 <= lim - margin else ("marginal" if e1 <= lim else "split"),
    }


def limiting_draw_ratio(r_bar, n):
    return 2.0 + 0.15 * (r_bar - 1) + 0.25 * n


def blank_holder_force(D0, d_punch, t, uts, p_bh=None):
    p = p_bh or 0.015 * uts
    return p * math.pi / 4 * (D0**2 - (d_punch + 2.2 * t) ** 2)


def draw_force(d_punch, t, uts, D0):
    return math.pi * d_punch * t * uts * (D0 / d_punch - 0.7)


def bend_allowance(angle_deg, R, t, k=0.33):
    return math.radians(angle_deg) * (R + k * t)


def verify() -> dict:
    out = {}
    s = springback(10e-3, 1e-3, 250e6, 200e9, plane_strain=False)
    out["ratio"] = s["ratio"]
    x = (10.5e-3) * 250e6 / (200e9 * 1e-3)
    out["ratio_exact"] = 4 * x**3 - 3 * x + 1
    sh = springback(10e-3, 1e-3, 250e6, 200e9, n=0.2, plane_strain=False)
    out["harden_more_sb"] = sh["springback_deg"] > s["springback_deg"]
    out["flc0"] = flc_keeler(1.0, 0.21)["FLC0"]
    out["check"] = flc_check(0.25, 0.05, 1.0, 0.21)["status"]
    out["pass"] = (
        abs(out["ratio"] - out["ratio_exact"]) < 1e-12
        and out["harden_more_sb"]
        and abs(out["flc0"] - 0.3743) < 1e-3
        and out["check"] in ("safe", "marginal", "split")
    )
    return out


def _register_upgrades():
    from kernels.engineering.civil.upgrades import Upgrade, register

    cases = [
        {"R": R, "t": t, "sy": sy, "n": n}
        for R in (5e-3, 20e-3)
        for t in (1e-3, 2e-3)
        for (sy, n) in ((250e6, 0.2), (600e6, 0.12))
    ]

    def ref(c):  # reference: through-thickness fibre integration with Swift hardening and plane strain, 4001 fibres
        Ep = 200e9 / 0.91
        syp = c["sy"] * 2 / math.sqrt(3)
        Ri = c["R"] + c["t"] / 2
        e0 = syp / Ep
        K = syp / (e0 ** c["n"]) * 1.0
        y = np.linspace(-c["t"] / 2, c["t"] / 2, 4001)
        e = y / Ri
        s = np.where(np.abs(e) <= e0, Ep * e, np.sign(e) * K * (np.abs(e)) ** c["n"] * (e0**0))
        s = np.where(np.abs(e) > e0, np.sign(e) * np.maximum(np.abs(s), syp), s)
        M = np.trapezoid(s * y, y)
        kf = 1 / Ri - M / (Ep * c["t"] ** 3 / 12)
        return 90 * (kf * Ri)

    register(
        Upgrade(
            "FORM-U1",
            "Sheet forming",
            "bent angle after springback (90 deg die)",
            lambda c: springback(c["R"], c["t"], c["sy"], 200e9, plane_strain=False)["final_angle_deg"],
            lambda c: springback(c["R"], c["t"], c["sy"], 200e9, n=c["n"], plane_strain=True)["final_angle_deg"],
            ref,
            cases,
            "deg",
            "elastic-perfectly plastic, uniaxial stress",
            "hardening, plane-strain moment-curvature",
            "Work hardening raises the bending moment and therefore springback; sheets bend in plane strain. Reference: fine "
            "through-thickness integration with power-law hardening.",
        )
    )


_register_upgrades()
