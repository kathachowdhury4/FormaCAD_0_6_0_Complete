"""Welding: Rosenthal moving-heat-source thermal field, cooling time t8/5, heat-affected zone, residual stress and
distortion (angular, longitudinal shrinkage, buckling check)."""

from __future__ import annotations

import math

import numpy as np
from scipy import special


def rosenthal_thick(q, v, k, alpha, T0, x, y, z):
    R = np.sqrt(x * x + y * y + z * z)
    return T0 + q / (2 * math.pi * k * np.maximum(R, 1e-9)) * np.exp(-v * (x + R) / (2 * alpha))


def rosenthal_thin(q, v, k, alpha, T0, h, x, y):
    r = np.sqrt(x * x + y * y)
    return T0 + q / (2 * math.pi * k * h) * np.exp(-v * x / (2 * alpha)) * special.k0(
        v * np.maximum(r, 1e-9) / (2 * alpha)
    )


def t85(q_per_len, T0=20.0, h=None, k=40.0, rho_c=5e6):
    """Cooling time 800 -> 500 C: thick plate (3-D) and thin plate (2-D) formulas."""
    a = 1 / (500 - T0) - 1 / (800 - T0)
    thick = q_per_len / (2 * math.pi * k) * a
    if h is None:
        return {"t85": thick, "regime": "3D"}
    b = 1 / (500 - T0) ** 2 - 1 / (800 - T0) ** 2
    thin = (q_per_len / h) ** 2 / (4 * math.pi * k * rho_c) * b
    return {
        "t85": max(thick, thin) if False else (thin if thin > thick else thick),
        "regime": "2D" if thin > thick else "3D",
        "thick": thick,
        "thin": thin,
    }


def haz_width(q, v, k, alpha, T0, T_haz=727.0, T_melt=1500.0, z=0.0):
    ys = np.linspace(0, 0.03, 3001)
    xs = np.linspace(-0.05, 0.01, 1201)
    peak = np.array([rosenthal_thick(q, v, k, alpha, T0, xs, y, z).max() for y in ys])
    fz = ys[np.argmax(peak < T_melt)]
    hz = ys[np.argmax(peak < T_haz)]
    return {"fusion_half_width": fz, "haz_half_width": hz, "haz_width": hz - fz}


def distortion(
    q_per_len, t, L, w_plate, E=200e9, alpha_th=12e-6, rho_c=5e6, sy=350e6, joint="fillet", leg=None
) -> dict:
    """Okerblom-type longitudinal shrinkage force F = 0.335 alpha E q/(rho c) (per unit length), shrinkage strain,
    bow / camber for an offset weld, angular distortion (empirical in q/t^2), buckling check of a thin panel."""
    F = 0.335 * alpha_th * E * q_per_len / rho_c * 1.0
    A = t * w_plate
    I = t * w_plate**3 / 12
    eps = F / (E * A)
    e_off = w_plate / 2
    bow = F * e_off * L * L / (8 * E * I)
    angular = 0.0 if joint == "butt_double" else min(0.12, 0.0035 * (q_per_len / 1e6) / (t * 1e3) ** 1.5 * 1e3)
    sigma_cr = math.pi**2 * E / (12 * (1 - 0.09)) * (t / w_plate) ** 2 * 4
    return {
        "shrink_force": F,
        "long_shrinkage": eps * L,
        "bow": bow,
        "angular_rad": angular,
        "buckling": F / A > sigma_cr,
        "sigma_cr": sigma_cr,
    }


def residual_stress_profile(y, half_width_tension, sy):
    """Idealised longitudinal residual stress: +sy in the weld zone, balancing compression outside."""
    return np.where(
        np.abs(y) <= half_width_tension,
        sy,
        -sy * 2 * half_width_tension / (2 * (np.max(np.abs(y)) - half_width_tension)),
    )


def verify() -> dict:
    out = {}
    T = rosenthal_thick(3000, 5e-3, 30, 8e-6, 20, -0.01, 0.0, 0.0)
    out["T_behind"] = float(T)
    tk = t85(1.0e6, 20, h=None)
    out["t85_thick"] = tk["t85"]
    hw = haz_width(4000, 5e-3, 30, 8e-6, 20)
    out["haz"] = hw["haz_width"]
    d = distortion(1.0e6, 0.008, 2.0, 0.3)
    out["shrink"] = d["long_shrinkage"]
    out["pass"] = (
        out["T_behind"] > 20
        and abs(out["t85_thick"] - 1e6 / (2 * math.pi * 40) * (1 / 480 - 1 / 780)) < 1e-9
        and hw["haz_width"] > 0
        and d["shrink_force"] > 0
    )
    return out


def _register_upgrades():
    from kernels.engineering.civil.upgrades import Upgrade, register

    def ref_t85(c):  # reference: 1-D transient conduction across the plate width from an instantaneous plane source
        k, rc, h, E, T0 = 40.0, 5e6, c["h"], c["q"], 20.0  # E = heat input per unit weld length (J/m)
        a = k / rc
        n = 2000
        Ly = 0.4
        dx = Ly / n
        T = np.full(n, T0)
        T[0] += (E / 2) / (rc * h * dx / 2)  # half domain, half cell at the weld line
        dt = 0.4 * dx * dx / a
        t = 0.0
        t8 = t5 = None
        while t < 3000:
            Tn = T.copy()
            Tn[1:-1] += a * dt / dx**2 * (T[2:] - 2 * T[1:-1] + T[:-2])
            Tn[0] += 2 * a * dt / dx**2 * (T[1] - T[0])
            T = Tn
            t += dt
            if t8 is None and T[0] <= 800:
                t8 = t
            if T[0] <= 500:
                t5 = t
                break
        return (t5 - t8) if (t5 and t8) else float("nan")

    cases = [{"q": q, "h": h} for q in (0.6e6, 1.0e6, 1.5e6) for h in (0.002, 0.003)]
    register(
        Upgrade(
            "WELD-U1",
            "Welding",
            "cooling time t8/5 of a single-pass weld",
            lambda c: t85(c["q"])["t85"],
            lambda c: t85(c["q"], h=c["h"])["t85"],
            ref_t85,
            cases,
            "s",
            "thick-plate (3-D) formula always",
            "regime-aware 2-D / 3-D selection",
            "Thin plates cool by 2-D conduction, far slower than the 3-D formula predicts. Reference: transient finite-difference conduction "
            "across the plate from the deposited heat (thin-plate heat flow).",
        )
    )


_register_upgrades()
