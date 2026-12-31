"""Structural mechanics: combined stress and utilisation, beam deflection, buckling, bolted and welded joints."""

from __future__ import annotations

import math

import numpy as np

from kernels.engineering.engineering_solvers._common import chk, require


def rect_section(b: float, h: float) -> dict:
    require(b > 0 and h > 0, "section dimensions must be positive")
    return {"A": b * h, "I": b * h**3 / 12, "Z": b * h**2 / 6, "r": h / math.sqrt(12)}


def utilisation(N: float, M: float, V: float, sec: dict, fy: float, shear_area: float | None = None) -> float:
    """Von Mises utilisation of axial + bending (+ shear) at the extreme fibre: sigma_vm / f_y."""
    require(fy > 0, "yield strength must be positive")
    s = abs(N) / sec["A"] + abs(M) / sec["Z"]
    tau = 1.5 * abs(V) / (shear_area or sec["A"])
    return math.sqrt(s * s + 3 * tau * tau) / fy


def beam_deflection(L: float, E: float, I: float, q: float = 0.0, P: float = 0.0, support: str = "simply") -> float:
    """Max deflection: simply supported (UDL 5qL^4/384EI, midspan load PL^3/48EI) or cantilever (qL^4/8EI, PL^3/3EI)."""
    require(L > 0 and E > 0 and I > 0, "positive span, modulus and second moment required")
    if support == "simply":
        return 5 * q * L**4 / (384 * E * I) + P * L**3 / (48 * E * I)
    return q * L**4 / (8 * E * I) + P * L**3 / (3 * E * I)


def fe_beam_deflection(L: float, E: float, I: float, q: float, ne: int) -> float:
    """Simply supported beam under UDL by Hermite finite elements (numerical cross-check of the closed form)."""
    h = L / ne
    k = (
        E
        * I
        / h**3
        * np.array(
            [
                [12, 6 * h, -12, 6 * h],
                [6 * h, 4 * h * h, -6 * h, 2 * h * h],
                [-12, -6 * h, 12, -6 * h],
                [6 * h, 2 * h * h, -6 * h, 4 * h * h],
            ]
        )
    )
    n = 2 * (ne + 1)
    K = np.zeros((n, n))
    f = np.zeros(n)
    for e in range(ne):
        s = slice(2 * e, 2 * e + 4)
        K[s, s] += k
        f[s] += q * h * np.array([0.5, h / 12, 0.5, -h / 12])
    free = [i for i in range(n) if i not in (0, n - 2)]
    u = np.zeros(n)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
    return float(np.abs(u[0::2]).max())


def buckling_load_factor(P: float, E: float, I: float, L: float, K: float, A: float, fy: float) -> float:
    """Critical load / applied load with Euler (slender) or Johnson parabola (intermediate) columns."""
    require(P > 0, "applied compressive load must be positive")
    Le = K * L
    r = math.sqrt(I / A)
    slender = Le / r
    lam_c = math.pi * math.sqrt(2 * E / fy)
    if slender >= lam_c:
        Pcr = math.pi**2 * E * I / Le**2
    else:
        Pcr = A * (fy - (fy * slender / (2 * math.pi)) ** 2 / E)
    return Pcr / P


def bolt_utilisation(
    F_axial: float,
    F_shear: float,
    d: float,
    grade_fu: float,
    preload_frac: float = 0.7,
    n_bolts: int = 1,
    mu: float = 0.3,
) -> float:
    """Bolt group: tension on tensile stress area (0.78 d^2 pi/4) and slip resistance mu * preload."""
    At = 0.78 * math.pi * d * d / 4
    Fp = preload_frac * 0.9 * grade_fu * At
    u_t = F_axial / (n_bolts * 0.9 * grade_fu * At)
    u_s = F_shear / (n_bolts * mu * max(Fp - F_axial / n_bolts, 1e-9))
    return max(u_t, u_s)


def weld_utilisation(F: float, throat: float, length: float, fu: float, beta_w: float = 0.85) -> float:
    """Fillet weld, directional simplified method: tau = F/(a L) vs f_u/(sqrt3 beta_w gamma_M2=1.25)."""
    return F / (throat * length) / (fu / (math.sqrt(3) * beta_w * 1.25))


def verify() -> dict:
    E, I, L, q = 210e9, 8.0e-6, 4.0, 5e3
    exact = 5 * q * L**4 / (384 * E * I)
    errs = [abs(fe_beam_deflection(L, E, I, q, n) - exact) / exact for n in (2, 4, 8)]
    sec = rect_section(0.1, 0.2)
    lam_c = math.pi * math.sqrt(2 * 210e9 / 355e6)
    Lt = lam_c * sec["r"]  # transition length: Euler and Johnson must agree
    pe = buckling_load_factor(1.0, 210e9, sec["I"], Lt * 1.0000001, 1.0, sec["A"], 355e6)
    pj = buckling_load_factor(1.0, 210e9, sec["I"], Lt * 0.9999999, 1.0, sec["A"], 355e6)
    return {
        "analytic_fe_matches_udl_deflection": chk(errs[-1], 1e-10),
        "analytic_cantilever_tip_load": chk(abs(beam_deflection(2, 1, 1, P=3, support="cantilever") - 8.0), 1e-12),
        "euler_johnson_continuity_at_transition": chk(abs(pe - pj) / pe, 1e-5),
        "analytic_pure_bending_utilisation": chk(abs(utilisation(0, 1e4, 0, sec, 1e6) - 1e4 / sec["Z"] / 1e6), 1e-12),
        "utilisation_monotone_in_load": chk(
            float(utilisation(0, 2e4, 0, sec, 1e6) > utilisation(0, 1e4, 0, sec, 1e6)), 1.0, "ge"
        ),
    }
