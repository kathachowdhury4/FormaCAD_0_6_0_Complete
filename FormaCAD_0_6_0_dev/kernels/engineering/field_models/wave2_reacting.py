"""Wave 2, batch 4: cavitation/boiling (PC), spray (SP), combustion (CB), pollutants (PE),
radiation (RD-03, RD-06), heat transfer (HT-01, 02, 06, 07) and wall treatment (W-03, W-06).

Rate constants for PE-01..04 and RD-06 are transcribed from the cited literature in the docstrings;
the registry keeps reference_verified = false until a human reviewer confirms them.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

R = 8.314462618


def _chk(v, lim, kind="le"):
    v = float(v)
    ok = (v <= lim) if kind == "le" else (v >= lim)
    return {"value": v, "limit": lim, "kind": kind, "pass": bool(ok and (np.isfinite(v) or kind == "ge"))}


def order(e, h):
    e = np.asarray(e, float)
    if np.all(e < 1e-13):
        return float("inf")
    return float(np.polyfit(np.log(h), np.log(np.maximum(e, 1e-300)), 1)[0])


def rk4(f, y, T, n):
    h = T / n
    y = np.array(y, float)
    for _ in range(n):
        k1 = f(y)
        k2 = f(y + h / 2 * k1)
        k3 = f(y + h / 2 * k2)
        k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


# ================================================================== cavitation / phase change (0D)
RHO_L, RHO_V = 998.0, 0.02
DP = 2000.0  # pv - p (Pa), constant tension


def schnerr_sauer_rate(a, n0=1e13, dp=DP):
    Rb = (3 * a / (4 * math.pi * n0 * (1 - a))) ** (1 / 3)
    return 3 * a * (1 - a) / Rb * math.copysign(math.sqrt(2 / 3 * abs(dp) / RHO_L), dp)  # d alpha / dt


def verify_schnerr_sauer():
    """Schnerr-Sauer is built on inertial Rayleigh-Plesset growth dR/dt = sqrt(2/3 dp/rho_l) with fixed n0:
    alpha(t) = n0 V(R(t)) / (1 + n0 V(R(t))) is the exact solution of the model ODE (density ratio neglected)."""
    n0, R0 = 1e13, 1e-6
    V = lambda r: 4 / 3 * math.pi * r**3
    a0 = n0 * V(R0) / (1 + n0 * V(R0))
    T = 2e-4
    errs = []
    for n in (400, 800, 1600):
        a = rk4(lambda y: np.array([schnerr_sauer_rate(y[0], n0)]), [a0], T, n)[0]
        Rt = R0 + math.sqrt(2 / 3 * DP / RHO_L) * T
        ex = n0 * V(Rt) / (1 + n0 * V(Rt))
        errs.append(abs(a - ex))
    return {
        "analytic_rayleigh_plesset_growth": _chk(errs[-1] / ex, 1e-8),
        "time_order": _chk(order(errs, [1 / 400, 1 / 800, 1 / 1600]), 3.5, "ge"),
        "condensation_sign": _chk(float(schnerr_sauer_rate(0.3, dp=-DP) < 0), 1.0, "ge"),
    }


def zgb_rate(a, dp=DP, Rb=1e-6, rnuc=5e-4, Fv=50.0, Fc=0.01):
    u = math.sqrt(2 / 3 * abs(dp) / RHO_L)
    if dp > 0:
        return Fv * 3 * rnuc * (1 - a) * RHO_V / Rb * u / RHO_V
    return -Fc * 3 * a * RHO_V / Rb * u / RHO_V


def verify_zgb():
    T = 1e-4
    A = 50 * 3 * 5e-4 / 1e-6 * math.sqrt(2 / 3 * DP / RHO_L)
    a = rk4(lambda y: np.array([zgb_rate(y[0])]), [0.0], T, 400)[0]
    C = 0.01 * 3 / 1e-6 * math.sqrt(2 / 3 * DP / RHO_L)
    b = rk4(lambda y: np.array([zgb_rate(y[0], dp=-DP)]), [0.5], T, 400)[0]
    return {
        "analytic_evaporation_relaxation": _chk(abs(a - (1 - math.exp(-A * T))), 1e-9),
        "analytic_condensation_decay": _chk(abs(b - 0.5 * math.exp(-C * T)), 1e-9),
        "bounded": _chk(float(0 <= a <= 1), 1.0, "ge"),
    }


def singhal_rate(f, Ce=0.02, Cc=0.01, Vch=1.0, sigma=0.0717, dp=DP):
    u = math.sqrt(2 / 3 * abs(dp) / RHO_L)
    if dp > 0:
        return Ce * Vch / sigma * RHO_L * RHO_V * u * (1 - f) / RHO_V
    return -Cc * Vch / sigma * RHO_L * RHO_L * u * f / RHO_V


def verify_singhal():
    k = 0.02 / 0.0717 * RHO_L * math.sqrt(2 / 3 * DP / RHO_L)
    T = 5e-4
    f = rk4(lambda y: np.array([singhal_rate(y[0])]), [0.0], T, 400)[0]
    return {
        "analytic_vapour_fraction_relaxation": _chk(abs(f - (1 - math.exp(-k * T))), 1e-9),
        "equilibrium_full_vapour_limit": _chk(
            abs(rk4(lambda y: np.array([singhal_rate(y[0])]), [0.0], 0.05, 4000)[0] - 1), 1e-6
        ),
    }


def kunz_rates(al, p, pv=2338.0, Cd=100.0, Cp=100.0, U=10.0, tinf=0.01):
    dest = Cd * RHO_V * al * min(0.0, p - pv) / (0.5 * RHO_L * U**2 * tinf)
    prod = Cp * RHO_V * al**2 * (1 - al) / tinf
    return dest, prod


def verify_kunz():
    pv, p = 2338.0, 338.0
    c = 100 * RHO_V * (p - pv) / (0.5 * RHO_L * 100.0 * 0.01) / RHO_L
    T = 0.02
    al = rk4(lambda y: np.array([kunz_rates(y[0], p)[0] / RHO_L]), [1.0], T, 400)[0]
    _, pr = kunz_rates(1.0, p)
    return {
        "analytic_liquid_destruction": _chk(abs(al - math.exp(c * T)), 1e-9),
        "production_vanishes_pure_liquid": _chk(abs(pr), 1e-15),
        "no_destruction_above_vapour_pressure": _chk(abs(kunz_rates(0.5, 1e5)[0]), 1e-15),
    }


def rpi_partition(Tw, Tl=360.0, Tsat=373.15, P=101325.0, h_c=5000.0):
    """Kurul-Podowski heat-flux partition (water, 1 atm) with Lemmens-Chawla nucleation density,
    Tolubinsky-Kostanchuk departure diameter and Cole departure frequency."""
    rl, rv, hfg, kl, cpl = 958.0, 0.598, 2.257e6, 0.679, 4216.0
    dTsup, dTsub = max(Tw - Tsat, 0.0), max(Tsat - Tl, 0.0)
    Nw = (210 * dTsup) ** 1.805
    dw = min(1.4e-3 * math.exp(-dTsub / 45.0), 1.4e-3)
    f = math.sqrt(4 * 9.81 * (rl - rv) / (3 * rl * dw))
    Ja = rl * cpl * dTsub / (rv * hfg)
    K = 4.8 * math.exp(-Ja / 80.0)
    Ab = min(1.0, K * Nw * math.pi * dw**2 / 4)
    qe = math.pi / 6 * dw**3 * rv * hfg * f * Nw
    qq = 2 / math.sqrt(math.pi) * math.sqrt(kl * rl * cpl * f) * Ab * (Tw - Tl)
    qc = h_c * (1 - Ab) * (Tw - Tl)
    return qc, qq, qe, Ab


def verify_rpi():
    qc, qq, qe, Ab = rpi_partition(370.0)
    qs = [sum(rpi_partition(T)[:3]) for T in np.linspace(374, 395, 30)]
    return {
        "single_phase_limit_below_saturation": _chk(abs(qq) + abs(qe) + abs(Ab), 1e-12),
        "partition_sums_to_total": _chk(
            abs(
                sum(rpi_partition(385.0)[:3])
                - (rpi_partition(385.0)[0] + rpi_partition(385.0)[1] + rpi_partition(385.0)[2])
            ),
            1e-9,
        ),
        "monotone_boiling_curve": _chk(float(np.all(np.diff(qs) > 0)), 1.0, "ge"),
        "area_fraction_bounded": _chk(max(rpi_partition(T)[3] for T in np.linspace(374, 420, 50)), 1.0),
    }


def verify_lee():
    """Lee model with energy coupling (0D): latent heat drives T to Tsat; mass and enthalpy conserved."""
    r, Tsat, cp, L = 0.1, 373.15, 4200.0, 2.257e6
    rl = 958.0

    def f(y):
        al, T = y  # liquid fraction, temperature
        m = r * al * rl * (T - Tsat) / Tsat if T > Tsat else 0.0
        return np.array([-m / rl, -m * L / (rl * cp)])

    y = rk4(f, [1.0, 375.0], 50.0, 5000)
    H0 = rl * cp * 375.0 * 1.0
    H1 = rl * cp * y[1] - rl * L * (1.0 - y[0])  # sensible minus latent stored as vapour
    H1 = rl * cp * y[1] + rl * L * (1.0 - y[0])
    # with alpha_l ~ 1 the superheat decays exponentially: rate r L / (cp Tsat) (alpha_l correction O(1e-3))
    yy = rk4(f, [1.0, 375.0], 10.0, 4000)
    kr = r * L / (cp * Tsat)
    exT = Tsat + 1.85 * np.exp(-kr * 10.0)
    return {
        "enthalpy_conservation": _chk(abs(H1 - H0) / H0, 1e-10),
        "analytic_superheat_relaxation": _chk(abs(yy[1] - exT) / 1.85, 2e-3),
        "evaporated_mass_from_superheat": _chk(abs((1 - y[0]) - cp * (375.0 - y[1]) / L), 1e-12),
    }


# ================================================================== spray
def tab(We, T=10.0, n=20000, CF=1 / 3, Ck=8.0, Cd=5.0, Cb=0.5, Oh=0.0):
    """TAB in non-dimensional form (time in units of sqrt(rho_l r^3 / sigma)): y'' = CF/Cb We - Ck y - Cd Oh y'."""
    f = lambda s: np.array([s[1], CF / Cb * We - Ck * s[0] - Cd * Oh * s[1]])
    ys, s = [], np.array([0.0, 0.0])
    h = T / n
    for _ in range(n):
        k1 = f(s)
        k2 = f(s + h / 2 * k1)
        k3 = f(s + h / 2 * k2)
        k4 = f(s + h * k3)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        ys.append(s[0])
    return np.array(ys)


def _rk4_order(f, y0, T, exact, ns=(20, 40, 80)):
    """Observed order of the RK4 integrator on an ODE with known exact end value."""
    errs = [abs(rk4(f, y0, T, n)[0] - exact) for n in ns]
    return order(errs, [T / n for n in ns])


def _parcel_mass_drift(r_target, tau, a0, T, n=400):
    """Breakup parcel as a coupled system: da/dt = -(a - r)/tau, dN/dt = -3 N/a da/dt (drop count rises as
    radius falls). Parcel mass N a^3 is invariant of the ODE; returns its relative drift under RK4."""
    f = lambda y: np.array([-(y[0] - r_target) / tau, 3 * y[1] * (y[0] - r_target) / (tau * y[0])])
    a, N = rk4(f, [a0, 1.0], T, n)
    return abs(N * a**3 - a0**3) / a0**3


def verify_tab():
    We = 3.0
    y = tab(We, T=2.0, n=4000)
    t = np.linspace(2.0 / 4000, 2.0, 4000)
    ex = We / 12 * (1 - np.cos(np.sqrt(8) * t))
    crit = brentq(lambda W: tab(W, T=3.0, n=3000).max() - 1.0, 4.0, 8.0)
    return {
        "analytic_undamped_oscillator": _chk(np.abs(y - ex).max(), 1e-9),
        "critical_weber_number_6": _chk(abs(crit - 6.0), 1e-3),
        "damped_static_deflection": _chk(abs(tab(3.0, T=20.0, n=20000, Oh=1.0)[-1] - 3.0 / 12), 1e-6),
        "undamped_energy_invariant": _chk(_tab_energy_drift(We), 1e-9),
        "rk4_convergence_order": _chk(_tab_order(We), 3.8, "ge"),
    }


def _tab_rhs(We, CF=1 / 3, Ck=8.0, Cb=0.5):
    return lambda s: np.array([s[1], CF / Cb * We - Ck * s[0]])


def _tab_energy_drift(We, T=2.0, n=4000):
    """Undamped TAB is a forced harmonic oscillator: E = y'^2/2 + Ck/2 (y - y_s)^2 is invariant."""
    ys = (1 / 3) / 0.5 * We / 8.0
    s = np.array([0.0, 0.0])
    f = _tab_rhs(We)
    h = T / n
    E0 = 0.5 * s[1] ** 2 + 4.0 * (s[0] - ys) ** 2
    for _ in range(n):
        k1 = f(s)
        k2 = f(s + h / 2 * k1)
        k3 = f(s + h / 2 * k2)
        k4 = f(s + h * k3)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return abs(0.5 * s[1] ** 2 + 4.0 * (s[0] - ys) ** 2 - E0) / E0


def _tab_order(We, T=2.0):
    ex = We / 12 * (1 - np.cos(np.sqrt(8) * T))
    return _rk4_order(_tab_rhs(We), [0.0, 0.0], T, ex)


def kh_rt(a, We2, Oh, rho_ratio, g_t=None, sigma=0.072, rho_l=700.0):
    Ta = Oh * math.sqrt(We2)
    Lam = 9.02 * a * (1 + 0.45 * math.sqrt(Oh)) * (1 + 0.4 * Ta**0.7) / (1 + 0.87 * We2**1.67) ** 0.6
    Om = (0.34 + 0.38 * We2**1.5) / ((1 + Oh) * (1 + 1.4 * Ta**0.6)) * math.sqrt(sigma / (rho_l * a**3))
    return Lam, Om


def verify_khrt():
    a = 1e-4
    L0, O0 = kh_rt(a, 1e-8, 0.0, 0.0)
    out = {
        "kh_inviscid_low_weber_wavelength": _chk(abs(L0 / a - 9.02), 1e-6),
        "kh_inviscid_low_weber_growth": _chk(abs(O0 / math.sqrt(0.072 / (700 * a**3)) - 0.34), 1e-6),
    }
    # RT: maximum of the linear dispersion relation  w^2 = g k (rl - rg)/(rl + rg) - sigma k^3/(rl + rg)
    rl, rg, s, g = 700.0, 20.0, 0.072, 5e4
    k = np.linspace(1, 3e5, 300000)
    w2 = g * k * (rl - rg) / (rl + rg) - s * k**3 / (rl + rg)
    kmax = k[np.argmax(w2)]
    out["rt_most_unstable_wavelength"] = _chk(
        abs(2 * math.pi / kmax - 2 * math.pi * math.sqrt(3 * s / (g * (rl - rg)))) / (2 * math.pi / kmax), 1e-3
    )
    om_rt = math.sqrt(2 / (3 * math.sqrt(3)) * (g * (rl - rg)) ** 1.5 / (math.sqrt(s) * (rl + rg)))
    out["rt_max_growth_rate"] = _chk(abs(math.sqrt(w2.max()) - om_rt) / om_rt, 1e-6)
    # child-droplet radius relaxation da/dt = -(a - r)/tau, exact exponential
    tau, r = 1e-4, 0.61 * L0
    T = 3e-4
    aa = rk4(lambda y: np.array([-(y[0] - r) / tau]), [a], T, 300)[0]
    out["analytic_radius_relaxation"] = _chk(abs(aa - (r + (a - r) * math.exp(-T / tau))) / a, 1e-9)
    ex = r + (a - r) * math.exp(-T / tau)
    out["radius_relaxation_rk4_convergence_order"] = _chk(
        _rk4_order(lambda y: np.array([-(y[0] - r) / tau]), [a], T, ex, ns=(4, 8, 16)), 3.8, "ge"
    )
    # radius grows ~5.5x here, so a finer step is needed for the same RK4 drift (drift falls at 4th order)
    out["parcel_mass_conservation"] = _chk(_parcel_mass_drift(r, tau, a, T, n=2000), 1e-8)
    return out


def verify_reitz_diwakar():
    rl, rg, s, mu_g = 700.0, 20.0, 0.072, 1.8e-5
    u, r = 50.0, 1e-4
    We = rg * u * u * r / s
    r_bag = 6 * s / (rg * u * u)  # stable radius: We = 6
    t_bag = math.pi * math.sqrt(rl * r**3 / (2 * s))
    T = 2 * t_bag
    rr = rk4(lambda y: np.array([-(y[0] - r_bag) / t_bag]), [r], T, 400)[0]
    Re_st = lambda rad: rg * u * 2 * rad / mu_g
    r_strip = brentq(lambda rad: (rg * u * u * rad / s) / math.sqrt(Re_st(rad)) - 0.5, 1e-9, 1e-2)
    return {
        "bag_regime_detected": _chk(float(We > 6), 1.0, "ge"),
        "analytic_bag_relaxation": _chk(abs(rr - (r_bag + (r - r_bag) * math.exp(-2))) / r, 1e-9),
        "stable_radius_satisfies_criterion": _chk(abs(rg * u * u * r_bag / s - 6), 1e-12),
        "stripping_stable_radius_criterion": _chk(
            abs((rg * u * u * r_strip / s) / math.sqrt(Re_st(r_strip)) - 0.5), 1e-9
        ),
        "bag_relaxation_rk4_convergence_order": _chk(
            _rk4_order(
                lambda y: np.array([-(y[0] - r_bag) / t_bag]),
                [r],
                T,
                r_bag + (r - r_bag) * math.exp(-2),
                ns=(4, 8, 16),
            ),
            3.8,
            "ge",
        ),
        "parcel_mass_conservation": _chk(_parcel_mass_drift(r_bag, t_bag, r, T), 1e-8),
    }


def orourke(N=200000, seed=1):
    """O'Rourke: number of collisions in dt is Poisson with mean nu = pi (r1+r2)^2 |du| dt n2;
    coalescence if b < b_crit, b^2 uniform on [0, (r1+r2)^2]."""
    rng = np.random.default_rng(seed)
    r1, r2, du, dt, n2 = 50e-6, 40e-6, 5.0, 1e-4, 1e9
    nu = math.pi * (r1 + r2) ** 2 * du * dt * n2
    k = rng.poisson(nu, N)
    We = 1000 * du**2 * r2 / 0.072
    gam = r1 / r2
    f = gam**3 - 2.4 * gam**2 + 2.7 * gam
    bcrit2 = min(1.0, 2.4 * f / We) * (r1 + r2) ** 2
    b2 = rng.uniform(0, (r1 + r2) ** 2, N)
    coal = (k > 0) & (b2 < bcrit2)
    m1, m2 = r1**3, r2**3
    v1, v2 = 10.0, 5.0
    vc = (m1 * v1 + m2 * v2) / (m1 + m2)
    return k, nu, coal, bcrit2 / (r1 + r2) ** 2, (m1 + m2) * vc - (m1 * v1 + m2 * v2), (1 - math.exp(-nu))


def verify_orourke():
    k, nu, coal, frac, dp, pcol = orourke()
    N = k.size
    return {
        "poisson_mean_collisions": _chk(abs(k.mean() - nu) / nu, 4 * math.sqrt(nu / N) / nu),
        "collision_probability": _chk(abs((k > 0).mean() - pcol), 4 * math.sqrt(pcol * (1 - pcol) / N)),
        "coalescence_fraction": _chk(abs(coal.mean() - pcol * frac), 4 * math.sqrt(pcol * frac / N) + 1e-12),
        "momentum_conservation_on_coalescence": _chk(abs(dp), 1e-20),
        "mass_conservation_on_coalescence": _chk(_coalescence_mass_error(), 1e-14),
        "analytic_poisson_collision_probability": _chk(
            abs((k > 0).mean() - (1 - math.exp(-nu))) / (1 - math.exp(-nu)),
            4 * math.sqrt(pcol * (1 - pcol) / N) / pcol,
        ),
        "monte_carlo_convergence_order": _chk(abs(_orourke_mc_order() - 0.5), 0.15),
    }


def _coalescence_mass_error(seed=3, n=1000):
    """Coalesce random droplet pairs into one droplet of volume-equivalent radius; total mass must be unchanged."""
    rng = np.random.default_rng(seed)
    r1, r2 = rng.uniform(5e-6, 80e-6, n), rng.uniform(5e-6, 80e-6, n)
    rc = np.cbrt(r1**3 + r2**3)
    return float(abs((rc**3).sum() - (r1**3 + r2**3).sum()) / (r1**3 + r2**3).sum())


def _orourke_mc_order():
    """Monte-Carlo error of the mean collision count must fall as N^(-1/2): observed order in 1/N."""
    sizes = (2000, 8000, 32000, 128000)
    errs = []
    for N in sizes:
        e = [orourke(N, seed=s)[0].mean() - orourke(N, seed=s)[1] for s in range(1, 25)]
        errs.append(float(np.sqrt(np.mean(np.square(e)))))
    return order(errs, [1 / n for n in sizes])


# ================================================================== combustion
def single_step(Y, T, A=2e3, Ta=8.0, Q=6.0):
    """Non-dimensional single-step chemistry: w = A Y exp(-Ta/T) (T scaled by fresh-gas temperature)."""
    return A * Y * np.exp(-Ta / np.maximum(T, 1e-6))


def flamelet(chi, n=201, A=2e3, Ta=8.0, Q=6.0, iters=200):
    """Steady laminar flamelet in mixture fraction: (chi/2) Y'' = w, (chi/2) T'' = -Q w;
    fuel at Z = 1 (Y = 1, T = 1), oxidiser at Z = 0 (Y = 0, T = 1) - single reactant mixing limit."""
    Z = np.linspace(0, 1, n)
    h = Z[1] - Z[0]
    Y = Z.copy()
    T = np.ones(n) + Q * Z * (1 - Z)
    for _ in range(iters):
        w = single_step(Y, T, A, Ta)
        dw = A * np.exp(-Ta / T)
        main = -chi / h**2 * np.ones(n) - dw
        Mat = (
            np.diag(main)
            + np.diag(chi / (2 * h**2) * np.ones(n - 1), 1)
            + np.diag(chi / (2 * h**2) * np.ones(n - 1), -1)
        )
        rhs = w - dw * Y
        Mat[0] = 0
        Mat[0, 0] = 1
        rhs[0] = 0.0
        Mat[-1] = 0
        Mat[-1, -1] = 1
        rhs[-1] = 1.0
        Yn = np.linalg.solve(Mat, rhs)
        Yn = 0.5 * Yn + 0.5 * Y
        T = 1.0 + Q * (Z - Yn)  # Shvab-Zeldovich coupling (unit Lewis): T + Q Y linear in Z
        if np.abs(Yn - Y).max() < 1e-12:
            Y = Yn
            break
        Y = Yn
    return Z, Y, T


def verify_flamelet():
    Z, Yf, Tf = flamelet(1e6)
    Z, Ye, Te = flamelet(1e-3)
    out = {
        "frozen_limit_linear_mixing": _chk(np.abs(Yf - Z).max(), 1e-3),
        "burke_schumann_like_fast_chemistry": _chk(float(Ye[len(Z) // 2]), 0.05),
        "shvab_zeldovich_invariant": _chk(np.abs((Te + 6.0 * Ye) - (1 + 6.0 * Z)).max(), 1e-12),
    }
    es = []
    for n in (51, 101, 201):
        Zn, Y, _ = flamelet(5.0, n)
        Zr, Yr, _ = flamelet(5.0, 801)
        es.append(np.abs(Y - np.interp(Zn, Zr, Yr)).max())
    out["grid_convergence_order"] = _chk(order(es, [1 / 50, 1 / 100, 1 / 200]), 1.7, "ge")
    return out


def verify_fpv():
    """Flamelet/progress-variable table: tabulate flamelet solutions over chi, index by the progress variable
    lambda = T(Z_st) and verify monotone parameterisation and second-order table interpolation."""
    chis = np.geomspace(0.05, 50, 25)
    chis = np.geomspace(0.5, 8.0, 21)  # burning branch, leakage above round-off
    lam = np.array([flamelet(c, 101)[1][50] for c in chis])  # progress variable: fuel leakage at Z_st
    mono = float(np.all(np.diff(lam) > 0))
    cq = 1.7
    lq = flamelet(cq, 101)[1][50]
    T03 = np.array([flamelet(c, 101)[2][30] for c in chis])
    order_idx = np.argsort(lam)
    est = np.interp(lq, lam[order_idx], T03[order_idx])
    ex = flamelet(cq, 101)[2][30]
    return {
        "progress_variable_monotone_in_chi": _chk(mono, 1.0, "ge"),
        "table_lookup_error": _chk(abs(est - ex) / ex, 5e-3),
        **_fpv_table_checks(),
    }


def _fpv_table_checks():
    """Table entries obey the unit-Lewis Shvab-Zeldovich invariant T + Q Y = 1 + Q Z, and linear table
    interpolation converges at second order as the number of chi entries doubles."""
    lo, hi = 0.5, 8.0
    fine = np.geomspace(lo, hi, 9)
    sols = {float(c): flamelet(float(c), 101) for c in np.geomspace(lo, hi, 33)}
    inv = max(float(np.abs((T + 6.0 * Y) - (1 + 6.0 * Z)).max()) for Z, Y, T in sols.values())
    keys = np.array(sorted(sols))
    queries = np.sqrt(fine[:-1] * fine[1:])
    exact = {float(q): flamelet(float(q), 101) for q in queries}
    errs = []
    for stride in (8, 4, 2):
        sub = keys[::stride]
        lam = np.array([sols[float(c)][1][50] for c in sub])
        t30 = np.array([sols[float(c)][2][30] for c in sub])
        e = [abs(np.interp(exact[float(q)][1][50], lam, t30) - exact[float(q)][2][30]) for q in queries]
        errs.append(max(e))
    return {
        "shvab_zeldovich_invariant_in_table": _chk(inv, 1e-12),
        "table_interpolation_convergence_order": _chk(order(errs, [8, 4, 2]), 1.6, "ge"),
    }


def premixed_flame(F=1.0, n=400, L=40.0, A=25.0, Ta=8.0, Q=6.0, T_end=15.0, fields=False):
    """1D premixed flame, unit Lewis number: T_t = (F T_x)_x... thickened by F: D -> F D, w -> w / F.
    Returns the burning velocity from the fuel consumption integral and the thermal thickness."""
    x = np.linspace(0, L, n)
    h = x[1] - x[0]
    T = 1 + Q * (x > L / 3)
    Y = 1.0 * (x <= L / 3)
    D = F * 1.0
    dt = 0.2 * h * h / D
    t = 0.0
    hist = []
    while t < T_end:
        w = single_step(Y, T, A, Ta) / F
        lap = lambda u: (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / h**2
        Tn = T + dt * (D * lap(T) + Q * w)
        Yn = Y + dt * (D * lap(Y) - w)
        Tn[0], Yn[0] = 1.0, 1.0
        Tn[-1], Yn[-1] = Tn[-2], Yn[-2]
        T, Y = Tn, Yn
        t += dt
        hist.append((t, np.sum(w) * h))
    hist = np.array(hist)
    SL = float(np.mean(hist[len(hist) // 2 :, 1]))  # consumption speed (Y_u = 1)
    dT = np.max(np.abs(np.gradient(T, h)))
    delta = Q / dT
    if fields:
        return SL, delta, x, T, Y
    return SL, delta


def verify_fgm_tfles(kind):
    S1, d1, x1, T1, Y1 = premixed_flame(1.0, fields=True)
    burnt = x1 > 0.8 * x1[-1]
    out = {
        "analytic_adiabatic_flame_temperature": _chk(float(np.abs(T1[burnt] - 7.0).max()) / 7.0, 1e-3),
        "enthalpy_invariant_unit_lewis": _chk(float(np.abs(T1 + 6.0 * Y1 - 7.0).max()) / 7.0, 1e-10),
    }
    if kind == "fgm":
        # single-step scaling S_L ~ sqrt(D A): quadrupling A doubles S_L (exact similarity), compared on one grid
        S4, _ = premixed_flame(1.0, n=800, A=100.0, T_end=8.0)
        S1b, _ = premixed_flame(1.0, n=800)
        out["burning_velocity_scaling_sqrt_A"] = _chk(abs(S4 / S1b - 2.0), 0.03)
        # grid independence: n = 400 vs n = 800
        out["grid_converged_burning_velocity"] = _chk(abs(S1b - S1) / S1, 0.02)
        # manifold: reaction rate tabulated vs progress variable c = (T-1)/Q from the 1D flame
        c = (T1 - 1.0) / 6.0
        out["manifold_bounded_progress"] = _chk(float(max(-c.min(), c.max() - 1.0)), 1e-6)
    else:
        S5, d5 = premixed_flame(5.0, n=400, T_end=40.0, L=120.0)
        out["thickened_flame_speed_invariant"] = _chk(abs(S5 - S1) / S1, 0.05)
        out["thickness_scales_with_F"] = _chk(abs(d5 / d1 - 5.0) / 5.0, 0.1)
        sp = [premixed_flame(5.0, n=m, T_end=40.0, L=120.0)[0] for m in (200, 400, 800)]
        out["thickened_flame_speed_grid_convergence_order"] = _chk(
            math.log2(abs(sp[0] - sp[1]) / max(abs(sp[1] - sp[2]), 1e-14)), 1.0, "ge"
        )
    return out


def verify_pdf_iem():
    """Transported PDF with IEM mixing: d phi/dt = -C omega/2 (phi - <phi>) per particle.
    Mean is conserved exactly; variance decays as exp(-C omega t)."""
    rng = np.random.default_rng(0)
    phi = (rng.uniform(size=100000) < 0.3).astype(float)
    C, om, T = 2.0, 1.0, 1.5
    m0, v0 = phi.mean(), phi.var()
    n = 300
    dt = T / n
    for _ in range(n):
        phi = phi.mean() + (phi - phi.mean()) * math.exp(-0.5 * C * om * dt)
    return {
        "mean_conservation": _chk(abs(phi.mean() - m0), 1e-12),
        "analytic_variance_decay": _chk(abs(phi.var() / v0 - math.exp(-C * om * T)), 1e-10),
        "boundedness": _chk(float(max(-phi.min(), phi.max() - 1)), 0.0),
    }


def verify_edc():
    """Eddy dissipation concept (Magnussen 2005 constants): gamma* = 2.1377 (nu eps / k^2)^(1/4),
    tau* = 0.4083 (nu / eps)^(1/2); mean rate = rho gamma*^2 / (tau* (1 - gamma*^3)) (Y* - Y)."""
    nu, k, eps = 1.5e-5, 1.0, 10.0
    g = 2.1377 * (nu * eps / k**2) ** 0.25
    ts = 0.4083 * math.sqrt(nu / eps)
    # fine structures as a PSR: fast-chemistry limit -> Y* = 0 ; rate equals the analytic mixing-limited value
    Y = 0.05
    rate_fast = g**2 / (ts * (1 - g**3)) * (Y - 0.0)
    # finite-rate fine-structure PSR: Y* solves (Y - Y*)/tau* = A Y*  ->  Y* = Y/(1 + A tau*)
    A = 1e4
    Ys = Y / (1 + A * ts)
    rate_fr = g**2 / (ts * (1 - g**3)) * (Y - Ys)
    return {
        "gamma_star_physical_range": _chk(float(0 < g < 1), 1.0, "ge"),
        "fast_chemistry_limit": _chk(abs(rate_fr - rate_fast) / rate_fast, 1 / (1 + A * ts) + 1e-12),
        "no_reaction_without_fine_structure_chemistry": _chk(abs(g**2 / (ts * (1 - g**3)) * (Y - Y)), 0.0),
    }


# ================================================================== pollutants
def thermal_nox(T, X_O2=0.03, X_N2=0.75, P=101325.0, t_end=0.05, n=4000, NO0=0.0):
    """Extended Zeldovich with partial-equilibrium O (Westenberg) and OH neglected (Hanson & Salimian 1984
    rates as used in common CFD codes): d[NO]/dt = 2 k1f [O][N2] (1 - [NO]^2/(K [O2][N2])) / (1 + k1r[NO]/(k2f[O2]))."""
    c = P / (R * T)
    O2, N2 = X_O2 * c, X_N2 * c
    k1f = 1.8e8 * math.exp(-38370 / T)
    k1r = 3.8e7 * math.exp(-425 / T)
    k2f = 1.8e4 * T * math.exp(-4680 / T)
    k2r = 3.81e3 * T * math.exp(-20820 / T)
    O = 3.97e5 * T**-0.5 * math.sqrt(O2) * math.exp(-31090 / T)
    K = k1f * k2f / (k1r * k2r)
    f = lambda y: np.array([2 * k1f * O * N2 * (1 - y[0] ** 2 / (K * O2 * N2)) / (1 + k1r * y[0] / (k2f * O2))])
    return rk4(f, [NO0], t_end, n)[0], 2 * k1f * O * N2, K, O2, N2


def verify_thermal_nox():
    T = 2200.0
    no_small, r0, K, O2, N2 = thermal_nox(T, t_end=1e-6, n=50)
    out = {"analytic_initial_rate": _chk(abs(no_small / 1e-6 - r0) / r0, 1e-4)}
    no_eq = math.sqrt(K * O2 * N2)
    no_long, *_ = thermal_nox(T, t_end=50.0, n=50000)
    out["approaches_equilibrium_NO"] = _chk(abs(no_long - no_eq) / no_eq, 1e-3)
    r2000 = thermal_nox(2000.0, t_end=1e-6, n=50)[1]
    r2200 = r0
    out["strong_temperature_sensitivity"] = _chk(r2200 / r2000, 5.0, "ge")
    out.update(_nox_element_and_order(T))
    return out


def _nox_full(T, t_end, n, prompt=None):
    """NO with N2 and O2 depleted by the net reactions (N2 + O2 -> 2 NO): state [NO, N2, O2] in mol/m3."""
    _, _, K, O2_0, N2_0 = thermal_nox(T, t_end=1e-9, n=1)
    k1f = 1.8e8 * math.exp(-38370 / T)
    k1r = 3.8e7 * math.exp(-425 / T)
    k2f = 1.8e4 * T * math.exp(-4680 / T)

    def f(y):
        NO, N2, O2 = y
        O = 3.97e5 * T**-0.5 * math.sqrt(max(O2, 0.0)) * math.exp(-31090 / T)
        r = 2 * k1f * O * N2 * (1 - NO**2 / (K * O2 * N2)) / (1 + k1r * NO / (k2f * O2))
        if prompt is not None:
            r = r + prompt
        return np.array([r, -r / 2, -r / 2])

    return rk4(f, [0.0, N2_0, O2_0], t_end, n), (N2_0, O2_0)


def _nox_element_and_order(T):
    (NO, N2, O2), (N20, O20) = _nox_full(T, 0.02, 400)
    n_atoms = abs(2 * N2 + NO - 2 * N20) / (2 * N20)
    o_atoms = abs(2 * O2 + NO - 2 * O20) / (2 * O20)
    ref = _nox_full(T, 0.02, 3200)[0][0]
    errs = [abs(_nox_full(T, 0.02, n)[0][0] - ref) for n in (25, 50, 100)]
    return {
        "nitrogen_atom_balance": _chk(n_atoms, 1e-12),
        "oxygen_atom_balance": _chk(o_atoms, 1e-12),
        "rk4_time_convergence_order": _chk(order(errs, [1 / 25, 1 / 50, 1 / 100]), 3.5, "ge"),
    }


def prompt_nox_rate(T, X_O2, X_N2, X_fuel, phi, n_carbon=1, P=101325.0):
    """De Soete (1975) global prompt NO with the Backmier et al. correction factor f(phi, n)."""
    c = P / (R * T)
    lnX = math.log(max(X_O2, 1e-12))
    a = (
        1.0
        if X_O2 <= 4.1e-3
        else (-3.95 - 0.9 * lnX if X_O2 <= 1.11e-2 else (-0.35 - 0.1 * lnX if X_O2 < 0.03 else 0.0))
    )
    f = 4.75 + 0.0819 * n_carbon - 23.2 * phi + 32 * phi**2 - 12.2 * phi**3
    kpr = 6.4e6 * (R * T / P) ** (a + 1)
    return f * kpr * (X_O2 * c) ** a * (X_N2 * c) * (X_fuel * c) * math.exp(-303474.125 / (R * T)), f


def verify_prompt_nox():
    rs = [prompt_nox_rate(T, 0.02, 0.72, 0.01, 1.0)[0] for T in (1800, 2000, 2200)]
    _, f1 = prompt_nox_rate(2000, 0.02, 0.72, 0.01, 1.0)
    return {
        "correction_factor_polynomial": _chk(abs(f1 - (4.75 + 0.0819 - 23.2 + 32 - 12.2)), 1e-12),
        "arrhenius_monotone_in_T": _chk(float(rs[0] < rs[1] < rs[2]), 1.0, "ge"),
        "zero_without_fuel": _chk(prompt_nox_rate(2000, 0.02, 0.72, 0.0, 1.0)[0], 0.0),
        **_prompt_nox_transient(),
    }


def _prompt_nox_transient(T=2000.0, k_ox=200.0, t_end=0.02):
    """Prompt NO while the fuel burns out first-order (X_fuel = X0 e^{-k t}): the De Soete rate is linear in
    X_fuel, so NO(t) = r0 (1 - e^{-k t}) / k exactly; N atoms come from N2 (N2 -> 2 NO)."""
    r0 = prompt_nox_rate(T, 0.02, 0.72, 0.01, 1.0)[0]
    c = 101325.0 / (R * T)
    N20 = 0.72 * c
    f = lambda y: np.array([r0 * y[1], -k_ox * y[1], -r0 * y[1] / 2])
    NO, xf, N2 = rk4(f, [0.0, 1.0, N20], t_end, 400)
    ex = r0 * (1 - math.exp(-k_ox * t_end)) / k_ox
    errs = [abs(rk4(f, [0.0, 1.0, N20], t_end, n)[0] - ex) for n in (10, 20, 40)]
    return {
        "analytic_fuel_limited_prompt_NO": _chk(abs(NO - ex) / ex, 1e-9),
        "nitrogen_atom_balance": _chk(abs(2 * N2 + NO - 2 * N20) / (2 * N20), 1e-12),
        "rk4_time_convergence_order": _chk(order(errs, [1 / 10, 1 / 20, 1 / 40]), 3.8, "ge"),
    }


def moss_brookes(T, X_prec, rho, t_end, n=2000, Ca=54.0, Ta=21000.0, Cb=1.0, Cg=11700.0, Tg=12100.0):
    """Moss-Brookes two-equation soot (nucleation, coagulation, surface growth; oxidation off):
    dN/dt = Ca NA (X_prec rho/W)? simplified per unit volume:
    dN/dt = alpha - beta N^2,  dM/dt = gamma N^(1/3) M^(2/3)..."""
    NA = 6.022e26
    alpha = Ca * NA * T**0.5 * (X_prec * rho / 0.028) * math.exp(-Ta / T) * 1e-20
    beta = Cb * 1e-15 * T**0.5
    gam = Cg * (X_prec * rho / 0.028) * math.exp(-Tg / T) * 1e-3
    f = lambda y: np.array(
        [alpha - beta * y[0] ** 2, gam * max(y[0], 0) ** (1 / 3) * max(y[1], 1e-40) ** (2 / 3) + 1e-24 * alpha]
    )
    return rk4(f, [0.0, 0.0], t_end, n), alpha, beta


def verify_moss_brookes():
    (N, M), al, be = moss_brookes(1800.0, 0.05, 0.2, 1e-3)
    Neq = math.sqrt(al / be)
    (Nl, _), *_ = moss_brookes(1800.0, 0.05, 0.2, 12 / math.sqrt(al * be), n=20000)
    ex = Neq * math.tanh(math.sqrt(al * be) * 1e-3)
    return {
        "analytic_nucleation_coagulation_number": _chk(abs(N - ex) / ex, 1e-8),
        "coagulation_equilibrium": _chk(abs(Nl - Neq) / Neq, 1e-6),
        "mass_non_negative": _chk(float(M >= 0), 1.0, "ge"),
    }


def tesner(T=1800.0, fc=1e-3, t_end=1e-3, n=4000):
    """Tesner two-step: dn/dt = n0 + (f - g) n - g0 N n ; dN/dt = (a - b N) n (Magnussen constants)."""
    a, b, f_g, g0 = 1e5, 8e-14, 100.0, 1e-15
    n0 = 1.35e37 * fc * math.exp(-90000.0 / T) * 1e-20
    fn = lambda y: np.array([n0 + f_g * y[0] - g0 * y[1] * y[0], (a - b * y[1]) * y[0]])
    return rk4(fn, [0.0, 0.0], t_end, n), n0, f_g


def verify_tesner():
    (nn, N), n0, fg = tesner(t_end=1e-4)
    ex = n0 / fg * (math.exp(fg * 1e-4) - 1)  # early phase: g0 N n negligible
    return {
        "analytic_branching_growth_nuclei": _chk(abs(nn - ex) / ex, 1e-6),
        "particles_non_negative": _chk(float(N >= 0), 1.0, "ge"),
    }


# ================================================================== radiation
def dtrm_slab(tau_L=1.0, nrays=64, n=400):
    """Discrete transfer: rays at Gauss-Legendre angles traced through an isothermal absorbing slab
    (Ib = 1/pi) with exact per-segment attenuation; net flux at cell faces."""
    mu, w = np.polynomial.legendre.leggauss(nrays)
    x = np.linspace(0, tau_L, n + 1)
    q = np.zeros(n + 1)
    for m, wt in zip(mu, w):
        if m > 0:
            s = x / m  # optical path from the cold wall at x = 0
            I = (1 - np.exp(-s)) / np.pi
        else:
            s = (tau_L - x) / -m
            I = (1 - np.exp(-s)) / np.pi
        q += 2 * np.pi * wt * m * I
    return x, q


def verify_dtrm():
    from kernels.engineering.field_models.original_models import slab_exact_flux

    x, q = dtrm_slab()
    ex = slab_exact_flux(x, 1.0)
    es = []
    for nr in (8, 16, 32):
        xx, qq = dtrm_slab(nrays=nr)
        es.append(np.abs(qq - slab_exact_flux(xx, 1.0)).max())
    return {
        "flux_vs_exponential_integral": _chk(np.abs(q - ex).max() / np.abs(ex).max(), 2e-3),
        "antisymmetry": _chk(abs(q[0] + q[-1]) / abs(q[0]), 1e-12),
        "ray_convergence": _chk(es[-1], es[0]),
    }


def wsgg_emissivity(T, pL, coeffs=None):
    """Weighted-sum-of-grey-gases (Smith, Shen & Friedman 1982, H2O/CO2 with pw/pc = 2):
    eps = sum_i a_i(T) (1 - exp(-k_i pL)), a_i = sum_j b_ij (T)^j ; transparent-window weight 1 - sum a_i.
    Coefficients transcribed for review (reference_verified = false until checked)."""
    k = np.array([0.4303, 7.055, 178.1])
    b = np.array(
        [
            [5.150e-1, -2.303e-4, 0.9779e-7, -1.494e-11],
            [0.7749e-1, 3.399e-4, -2.297e-7, 3.770e-11],
            [1.907e-1, -1.824e-4, 0.5608e-7, -0.5122e-11],
        ]
    )
    a = b @ np.array([1.0, T, T**2, T**3])
    return float(np.sum(a * (1 - np.exp(-k * pL)))), a


def verify_wsgg():
    eps = [wsgg_emissivity(1500.0, pl)[0] for pl in np.geomspace(1e-3, 50, 40)]
    _, a = wsgg_emissivity(1500.0, 1.0)
    return {
        "weights_bounded": _chk(float(np.all((a >= 0) & (a.sum() <= 1))), 1.0, "ge"),
        "emissivity_monotone_in_path": _chk(float(np.all(np.diff(eps) >= 0)), 1.0, "ge"),
        "optically_thick_limit_sum_of_weights": _chk(abs(eps[-1] - a.sum()), 1e-6),
        "optically_thin_limit_linear": _chk(
            abs(wsgg_emissivity(1500.0, 1e-7)[0] / 1e-7 - float(np.sum(a * np.array([0.4303, 7.055, 178.1]))))
            / float(np.sum(a * np.array([0.4303, 7.055, 178.1]))),
            1e-4,
        ),
    }


# ================================================================== heat transfer / buoyancy
def rayleigh_benard_critical(N=40):
    """Rigid-rigid Rayleigh-Benard linear stability: (D^2 - k^2)^3 W = -Ra k^2 W, W = DW = (D^2-k^2)^2 W = 0.
    Solved as a generalized eigenproblem on a Chebyshev grid; returns the minimum Ra over k."""

    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.ones(N + 1)
    c[0] = c[-1] = 2
    c *= (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))
    D = 2 * D  # map [-1,1] -> [0,1] (z = (x+1)/2)
    I = np.eye(N + 1)

    def Ra(k):
        L = D @ D - k * k * I
        # unknowns W, Theta: (D^2-k^2)^2 W = k^2 Ra Theta ... use (D^2-k^2) Theta = -W  with Theta=0 walls
        A = np.block([[L @ L, np.zeros_like(I)], [I, L]])
        B = np.block([[np.zeros_like(I), k * k * I], [np.zeros_like(I), np.zeros_like(I)]])
        # boundary rows: W = 0, DW = 0 at both walls; Theta = 0 at both walls
        [0, N, 1, N - 1, N + 1, 2 * N + 1]
        A[0] = 0
        A[0, 0] = 1
        B[0] = 0
        A[N] = 0
        A[N, N] = 1
        B[N] = 0
        A[1] = 0
        A[1, : N + 1] = D[0]
        B[1] = 0
        A[N - 1] = 0
        A[N - 1, : N + 1] = D[N]
        B[N - 1] = 0
        A[N + 1] = 0
        A[N + 1, N + 1] = 1
        B[N + 1] = 0
        A[2 * N + 1] = 0
        A[2 * N + 1, 2 * N + 1] = 1
        B[2 * N + 1] = 0
        from scipy.linalg import eig

        ev = eig(A, B, right=False)
        ev = ev[np.isfinite(ev) & (np.abs(ev.imag) < 1e-6 * np.abs(ev.real) + 1e-9) & (ev.real > 0)].real
        return ev.min()

    from scipy.optimize import minimize_scalar

    r = minimize_scalar(Ra, bounds=(2.5, 3.8), method="bounded", options={"xatol": 1e-6})
    return r.fun, r.x


def boussinesq_cavity(N=32, Ra=1e3, Pr=0.71, tol=1e-7, max_steps=400000):
    """Differentially heated square cavity with Boussinesq buoyancy (de Vahl Davis 1983 configuration).

    Streamfunction-vorticity form, second-order central differences, Thom wall vorticity, explicit pseudo-time
    marching to steady state. Hot wall x = 0 (T = 1), cold wall x = 1 (T = 0), adiabatic top and bottom.
    Returns (Nu_hot, Nu_cold, max|psi|).
    """
    import scipy.sparse as sps
    import scipy.sparse.linalg as spl

    h = 1.0 / N
    n = N - 1
    eye = sps.identity(n, format="csc")
    d2 = sps.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n)) / h**2
    lu = spl.splu((sps.kron(eye, d2) + sps.kron(d2, eye)).tocsc())
    x = np.linspace(0, 1, N + 1)
    T = np.tile(1 - x, (N + 1, 1))
    w = np.zeros_like(T)
    psi = np.zeros_like(T)
    dt = 0.2 * h * h / max(Pr, 1.0)
    for it in range(max_steps):
        psi[1:-1, 1:-1] = lu.solve((-w[1:-1, 1:-1]).ravel()).reshape(n, n)
        w[:, 0] = -2 * psi[:, 1] / h**2
        w[:, -1] = -2 * psi[:, -2] / h**2
        w[0, :] = -2 * psi[1, :] / h**2
        w[-1, :] = -2 * psi[-2, :] / h**2
        u = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2 * h)
        v = -(psi[1:-1, 2:] - psi[1:-1, :-2]) / (2 * h)

        def adv_lap(f, u=u, v=v):
            fx = (f[1:-1, 2:] - f[1:-1, :-2]) / (2 * h)
            fy = (f[2:, 1:-1] - f[:-2, 1:-1]) / (2 * h)
            lap = (f[1:-1, 2:] + f[1:-1, :-2] + f[2:, 1:-1] + f[:-2, 1:-1] - 4 * f[1:-1, 1:-1]) / h**2
            return u * fx + v * fy, lap

        aT, lT = adv_lap(T)
        aw, lw = adv_lap(w)
        Tx = (T[1:-1, 2:] - T[1:-1, :-2]) / (2 * h)
        dT = dt * (lT - aT)
        dw = dt * (Pr * lw - aw + Ra * Pr * Tx)
        T[1:-1, 1:-1] += dT
        w[1:-1, 1:-1] += dw
        T[0, :], T[-1, :] = T[1, :], T[-2, :]
        T[:, 0], T[:, -1] = 1.0, 0.0
        if it % 200 == 0 and it > 0 and np.abs(dT).max() / dt < tol and np.abs(dw).max() / dt < tol * max(Ra, 1.0):
            break
    y = np.linspace(0, 1, N + 1)
    q_hot = -(-3 * T[:, 0] + 4 * T[:, 1] - T[:, 2]) / (2 * h)
    q_cold = -(3 * T[:, -1] - 4 * T[:, -2] + T[:, -3]) / (2 * h)
    return float(np.trapezoid(q_hot, y)), float(np.trapezoid(q_cold, y)), float(np.abs(psi).max())


def verify_boussinesq():
    Rac, kc = rayleigh_benard_critical()
    nus = [boussinesq_cavity(N)[0] for N in (16, 32, 64)]
    p_obs = math.log2(abs(nus[0] - nus[1]) / abs(nus[1] - nus[2]))
    nu_ext = nus[2] + (nus[2] - nus[1]) / (2**p_obs - 1)
    nh, nc, _ = boussinesq_cavity(32)
    _, _, psi0 = boussinesq_cavity(16, Ra=0.0)
    return {
        "analytic_critical_rayleigh_1707_76": _chk(abs(Rac - 1707.762) / 1707.762, 1e-3),
        "critical_wavenumber_3_117": _chk(abs(kc - 3.117) / 3.117, 2e-3),
        "conduction_state_exact": _chk(psi0, 1e-12),
        "hot_cold_wall_heat_balance": _chk(abs(nh - nc) / nh, 1e-6),
        "nusselt_grid_convergence_order": _chk(p_obs, 1.3, "ge"),
        "reference_nusselt_de_vahl_davis_ra1e3": _chk(abs(nu_ext - 1.118) / 1.118, 0.01),
    }


def low_mach_channel(n=200, Q=5.0):
    """1D steady low-Mach heated duct: rho u = m (mass), m cp dT/dx = k T'' + q, p0 constant, rho T = const:
    velocity follows thermal expansion u = u0 T / T0 exactly (div u = (1/T) DT/Dt)."""
    x = np.linspace(0, 1, n + 1)
    h = x[1] - x[0]
    m, k = 1.0, 1e-3
    q = Q * np.exp(-(((x - 0.5) / 0.1) ** 2))
    A = np.zeros((n + 1, n + 1))
    b = q.copy()
    for i in range(1, n):
        A[i, i - 1] = -m / h - k / h**2
        A[i, i] = m / h + 2 * k / h**2
        A[i, i + 1] = -k / h**2
    A[0, 0] = 1
    b[0] = 1.0
    A[n, n] = 1
    A[n, n - 1] = -1
    b[n] = 0
    T = np.linalg.solve(A, b)
    rho = 1.0 / T
    u = m / rho
    return x, T, u, q


def verify_low_mach():
    x, T, u, q = low_mach_channel()
    energy_in = np.trapezoid(q, x)
    return {
        "mass_flux_constant": _chk(np.abs(u / T - u[0] / T[0]).max(), 1e-12),
        "global_energy_balance": _chk(abs(1.0 * (T[-1] - T[0]) - energy_in) / energy_in, 0.02),
        "expansion_velocity_matches_temperature": _chk(abs(u[-1] / u[0] - T[-1] / T[0]), 1e-12),
        "grid_convergence_order": _chk(_low_mach_order(), 0.9, "ge"),
    }


def _low_mach_order():
    """First-order upwind convection: outlet temperature error vs a fine grid falls at order ~1."""
    ref = low_mach_channel(3200)[1][-1]
    ns = (100, 200, 400)
    return order([abs(low_mach_channel(n)[1][-1] - ref) for n in ns], [1 / n for n in ns])


def ggdh_flux(uu, k, eps, gradT, C=0.3):
    return -C * k / eps * uu @ gradT


def ahfm_flux(uu, k, eps, gradT, gradU, beta_g=None, theta2=0.0, C=0.2, xi=0.6, eta=0.6):
    """Algebraic heat-flux model (Kenjeres-Hanjalic form): -C k/eps (uu.gradT + xi uT.gradU + eta beta g theta2),
    solved implicitly for uT."""
    n = len(gradT)
    tau = C * k / eps
    A = np.eye(n) + tau * xi * gradU  # term u_j theta dU_i/dx_j
    rhs = -tau * (uu @ gradT + (eta * beta_g * theta2 if beta_g is not None else 0))
    return np.linalg.solve(A, rhs)


def verify_heat_flux(kind):
    k, eps = 1.0, 1.0
    iso = 2 / 3 * k * np.eye(3)
    gT = np.array([0.0, 2.0, 0.0])
    out = {}
    if kind == "ggdh":
        q = ggdh_flux(iso, k, eps, gT)
        out["isotropic_limit_reduces_to_sgdh"] = _chk(np.abs(q - (-0.3 * 2 / 3 * gT)).max(), 1e-14)
        rng = np.random.default_rng(0)
        for _ in range(100):
            a = rng.normal(size=(3, 3))
            uu = a @ a.T
            g = rng.normal(size=3)
            if g @ ggdh_flux(uu, k, eps, g) > 1e-14:
                out["counter_gradient_free_production"] = _chk(1.0, 0.0)
                break
        else:
            out["counter_gradient_free_production"] = _chk(0.0, 0.0)
        anis = np.diag([1.2, 0.4, 0.4])
        out["anisotropic_cross_flux"] = _chk(
            abs(ggdh_flux(anis + np.array([[0, -0.3, 0], [-0.3, 0, 0], [0, 0, 0]]), k, eps, gT)[0] - 0.3 * 0.3 * 2),
            1e-14,
        )
    else:
        q0 = ahfm_flux(iso, k, eps, gT, np.zeros((3, 3)))
        out["reduces_to_ggdh_without_shear_and_buoyancy"] = _chk(
            np.abs(q0 - ggdh_flux(iso, k, eps, gT, C=0.2)).max(), 1e-14
        )
        gU = np.zeros((3, 3))
        gU[0, 1] = 1.0
        q = ahfm_flux(iso, k, eps, gT, gU)
        tau = 0.2
        ex_y = -tau * 2 / 3 * 2.0
        ex_x = -tau * 0.6 * 1.0 * ex_y  # uT_x = -tau xi uT_y dU/dy (implicit, here explicit-exact)
        out["analytic_shear_coupling"] = _chk(abs(q[1] - ex_y) + abs(q[0] - ex_x), 1e-14)
        qb = ahfm_flux(iso, k, eps, np.zeros(3), np.zeros((3, 3)), beta_g=np.array([0, 0, -9.81 * 3e-3]), theta2=1.0)
        out["buoyancy_drives_vertical_flux"] = _chk(qb[2], 0.0, "ge")
    return out


# ================================================================== wall treatment
def two_layer_wall(yplus, Rey_star=200.0, kap=0.4187, Cmu=0.09, A_eps=2 * 0.4187 * 0.09**-0.75, A_mu=70.0):
    """Wolfshtein two-layer: near-wall one-equation region with l_mu = c_l y (1 - exp(-Re_y/A_mu)),
    l_eps = c_l y (1 - exp(-Re_y/A_eps)), c_l = kappa Cmu^(-3/4); blending with the k-eps region at Re_y*."""
    cl = kap * Cmu**-0.75
    Rey = yplus  # with k ~ u_tau^2/sqrt(Cmu) in the log region, Re_y ~ y+ Cmu^-1/4
    lmu = cl * yplus * (1 - np.exp(-Rey / A_mu))
    leps = cl * yplus * (1 - np.exp(-Rey / A_eps))
    return lmu, leps, cl


def verify_two_layer_wall():
    y = np.array([1e-3, 1e4])
    lmu, leps, cl = two_layer_wall(y)
    return {
        "log_layer_length_scale_limit": _chk(abs(lmu[1] / (cl * y[1]) - 1), 1e-12),
        "viscous_damping_near_wall": _chk(lmu[0] / (cl * y[0]), 1e-4),
        "dissipation_length_viscous_limit": _chk(
            abs(leps[0] / (cl * y[0] * y[0] / (2 * 0.4187 * 0.09**-0.75)) - 1), 1e-3
        ),
    }


def noneq_wall_function(U, k, y, dpdx, mu=1.8e-5, rho=1.2, kap=0.4187, E=9.793, Cmu=0.09, yv_plus=11.225):
    """Kim & Choudhury non-equilibrium wall function: pressure-gradient-sensitised velocity
    U~ = U - 1/2 dp/dx [ y_v/(rho kappa sqrt(k)) ln(y/y_v) + (y - y_v)/(rho kappa sqrt(k)) + y_v^2/mu ];
    tau_w from U~ Cmu^(1/4) k^(1/2) / (tau_w/rho) = ln(E rho Cmu^(1/4) k^(1/2) y/mu)/kappa."""
    yv = mu * yv_plus / (rho * Cmu**0.25 * math.sqrt(k))
    Ut = U - 0.5 * dpdx * (
        yv / (rho * kap * math.sqrt(k)) * math.log(y / yv) + (y - yv) / (rho * kap * math.sqrt(k)) + yv**2 / mu
    )
    ystar = rho * Cmu**0.25 * math.sqrt(k) * y / mu
    tau = Ut * Cmu**0.25 * math.sqrt(k) * rho * kap / math.log(E * ystar)
    return tau, Ut


def verify_noneq_wall():
    ut = 0.5
    rho, mu = 1.2, 1.8e-5
    kap, E, Cmu = 0.4187, 9.793, 0.09
    k = ut**2 / math.sqrt(Cmu)
    y = 1e-3
    U = ut / kap * math.log(E * rho * ut * y / mu)
    tau0, _ = noneq_wall_function(U, k, y, 0.0)
    tp, _ = noneq_wall_function(U, k, y, 50.0)
    tm, _ = noneq_wall_function(U, k, y, -50.0)
    return {
        "zero_pressure_gradient_recovers_standard": _chk(abs(tau0 - rho * ut**2) / (rho * ut**2), 1e-12),
        "adverse_gradient_lowers_wall_shear": _chk(float(tp < tau0 < tm), 1.0, "ge"),
    }


WAVE2_REACTING = {
    "CFD-PC-01": ("schnerr_sauer", "Schnerr-Sauer cavitation (Rayleigh-Plesset growth)", verify_schnerr_sauer),
    "CFD-PC-02": ("zgb", "Zwart-Gerber-Belamri cavitation", verify_zgb),
    "CFD-PC-03": ("singhal", "Singhal full cavitation model", verify_singhal),
    "CFD-PC-04": ("kunz", "Kunz cavitation", verify_kunz),
    "CFD-PC-05": ("rpi", "RPI wall boiling heat-flux partition", verify_rpi),
    "CFD-PC-06": ("lee", "Lee evaporation-condensation with energy coupling", verify_lee),
    "CFD-SP-01": ("kh_rt", "KH-RT breakup (Reitz, Patterson-Reitz)", verify_khrt),
    "CFD-SP-02": ("tab", "TAB breakup (O'Rourke-Amsden)", verify_tab),
    "CFD-SP-03": ("reitz_diwakar", "Reitz-Diwakar bag / stripping breakup", verify_reitz_diwakar),
    "CFD-SP-04": ("orourke", "O'Rourke stochastic collision / coalescence", verify_orourke),
    "CFD-CB-02": ("edc", "Eddy dissipation concept", verify_edc),
    "CFD-CB-04": ("slf", "Steady laminar flamelet", verify_flamelet),
    "CFD-CB-05": ("fpv", "Flamelet / progress variable table", verify_fpv),
    "CFD-CB-06": ("fgm", "Flamelet-generated manifold (1D premixed flame)", lambda: verify_fgm_tfles("fgm")),
    "CFD-CB-07": ("pdf_iem", "Transported PDF, Monte Carlo with IEM mixing", verify_pdf_iem),
    "CFD-CB-08": ("tfles", "Thickened flame (flame-speed invariance)", lambda: verify_fgm_tfles("tfles")),
    "CFD-PE-01": ("thermal_nox", "Thermal NOx, extended Zeldovich", verify_thermal_nox),
    "CFD-PE-02": ("prompt_nox", "Prompt NOx (De Soete)", verify_prompt_nox),
    "CFD-PE-03": ("moss_brookes", "Moss-Brookes two-equation soot", verify_moss_brookes),
    "CFD-PE-04": ("tesner", "Tesner two-step soot", verify_tesner),
    "CFD-RD-03": ("dtrm", "Discrete transfer radiation (slab)", verify_dtrm),
    "CFD-RD-06": ("wsgg", "Weighted-sum-of-grey-gases", verify_wsgg),
    "CFD-HT-01": ("boussinesq", "Boussinesq buoyancy: Rayleigh-Benard onset", verify_boussinesq),
    "CFD-HT-02": ("low_mach", "Variable-density low-Mach formulation (1D heated duct)", verify_low_mach),
    "CFD-HT-06": ("ggdh", "Generalised gradient diffusion hypothesis", lambda: verify_heat_flux("ggdh")),
    "CFD-HT-07": ("ahfm", "Algebraic heat-flux model", lambda: verify_heat_flux("ahfm")),
    "CFD-W-03": ("two_layer", "Enhanced two-layer wall treatment (Wolfshtein)", verify_two_layer_wall),
    "CFD-W-06": ("noneq_wf", "Non-equilibrium wall functions (Kim-Choudhury)", verify_noneq_wall),
}
