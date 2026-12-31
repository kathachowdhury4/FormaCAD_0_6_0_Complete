"""Registry extension (release 1.4): solid-particle erosion, heat-exchanger fouling and aeroacoustics.

These close the three model gaps found in the 100-client-case run (no erosion, fouling or acoustic model in the
1,000-model registry). Each model is implemented as a solver with verification checks in the three evidence
categories the production gate requires: analytic, conservation and convergence.

  CFD-ER-01  Erosion: Finnie (1960) ductile angle function, DNV-RP-O501 velocity-exponent law, Lagrangian
             impact model (Stokes drag) and wall-thickness loss.
  CFD-FO-01  Fouling: Kern-Seaton (1959) deposition-removal model coupled to a counter-flow heat exchanger.
  CFD-AC-01  Aeroacoustics: Ffowcs Williams-Hawkings loading/thickness terms for compact sources (Curle 1955).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from kernels.engineering.field_models.wave2_reacting import _chk, order, rk4


# ================================================================== erosion
def finnie_angle(alpha: np.ndarray | float) -> np.ndarray:
    """Finnie (1960) ductile cutting: f = sin 2a - 3 sin^2 a for tan a <= 1/3, cos^2 a / 3 above."""
    a = np.asarray(alpha, float)
    return np.where(np.tan(a) <= 1 / 3, np.sin(2 * a) - 3 * np.sin(a) ** 2, np.cos(a) ** 2 / 3)


def erosion_ratio(v: float, alpha: float, K: float = 2.0e-9, n: float = 2.6) -> float:
    """Erosion ratio (kg wall removed per kg particles): E = K V^n f(alpha) (DNV-RP-O501 form, n = 2.6 steel)."""
    return float(K * v**n * finnie_angle(alpha))


def stagnation_impact(
    stokes: float, a: float = 1.0, y0: float = 1.0, v0: float | None = None, T: float = 200.0, n: int = 20000
) -> tuple[bool, float]:
    """Particle approaching a wall in plane stagnation flow (fluid v = -a y) with Stokes drag:
    tau y'' + y' = -a y, tau = St / a. Returns (impacts?, impact speed)."""
    tau = stokes / a
    v0 = -a * y0 if v0 is None else v0
    f = lambda s: np.array([s[1], (-a * s[0] - s[1]) / tau])  # noqa: E731
    h = T / n
    s = np.array([y0, v0])
    for _ in range(n):
        k1 = f(s)
        k2 = f(s + h / 2 * k1)
        k3 = f(s + h / 2 * k2)
        k4 = f(s + h * k3)
        s_new = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if s_new[0] < 0:
            frac = s[0] / (s[0] - s_new[0])
            return True, float(-(s[1] + frac * (s_new[1] - s[1])))
        s = s_new
    return False, 0.0


def _impact_speed_exact(stokes: float, a: float = 1.0, y0: float = 1.0) -> float:
    """Exact underdamped solution of tau y'' + y' + a y = 0 with y(0)=y0, y'(0)=-a y0: speed at first y = 0."""
    tau = stokes / a
    lam = -1 / (2 * tau)
    w = math.sqrt(4 * a * tau - 1) / (2 * tau)
    B = (-a * y0 - lam * y0) / w
    t0 = brentq(lambda t: math.exp(lam * t) * (y0 * math.cos(w * t) + B * math.sin(w * t)), 1e-9, math.pi / w)
    dy = math.exp(lam * t0) * ((lam * y0 + B * w) * math.cos(w * t0) + (lam * B - y0 * w) * math.sin(w * t0))
    return -dy


def wall_loss(flux: callable, E: float, rho_w: float, T: float, n: int) -> tuple[float, float]:
    """Wall thickness loss h(t): dh/dt = E m''(t) / rho_w, integrated with RK4 together with the eroded-mass
    accumulator dM/dt = E m''(t). Returns (thickness loss, eroded mass per area)."""
    t = [0.0]

    def f(y):
        return np.array([E * flux(t[0]) / rho_w, E * flux(t[0])])

    h = T / n
    y = np.zeros(2)
    for i in range(n):
        t[0] = i * h
        k1 = f(y)
        t[0] = i * h + h / 2
        k2 = f(y + h / 2 * k1)
        k3 = f(y + h / 2 * k2)
        t[0] = (i + 1) * h
        k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return float(y[0]), float(y[1])


def verify_erosion() -> dict:
    al = np.linspace(1e-4, math.pi / 2, 400001)
    peak = float(np.degrees(al[np.argmax(finnie_angle(al))]))
    a_switch = math.atan(1 / 3)
    branch_gap = abs((math.sin(2 * a_switch) - 3 * math.sin(a_switch) ** 2) - math.cos(a_switch) ** 2 / 3)
    st_c = brentq(lambda s: 1.0 if stagnation_impact(s, T=400.0, n=40000)[0] else -1.0, 0.15, 0.6, xtol=1e-5)
    hit, v_imp = stagnation_impact(1.0, T=20.0, n=20000)
    flux = lambda t: 0.5 * (1 + math.sin(2 * math.pi * t))  # noqa: E731  (kg/m2/s, pulsating slug flow)
    E, rho_w, T = erosion_ratio(20.0, math.radians(30)), 7800.0, 1.0
    exact_mass = E * 0.5 * T  # integral of flux over whole periods
    dh, M = wall_loss(flux, E, rho_w, T, 40)
    errs = [abs(wall_loss(flux, E, rho_w, 0.37, n)[1] - E * _flux_integral(0.37)) for n in (4, 8, 16)]
    return {
        "analytic_finnie_peak_angle_16_85_deg": _chk(abs(peak - math.degrees(0.5 * math.atan(2 / 3))), 1e-3),
        "analytic_branch_continuity": _chk(branch_gap, 1e-14),
        "analytic_velocity_exponent_law": _chk(abs(erosion_ratio(40, 0.5) / erosion_ratio(20, 0.5) - 2**2.6), 1e-12),
        "analytic_critical_stokes_number_one_quarter": _chk(abs(st_c - 0.25), 2e-3),
        "analytic_impact_speed": _chk(abs(v_imp - _impact_speed_exact(1.0)) / _impact_speed_exact(1.0), 1e-6)
        if hit
        else _chk(1.0, 0.0),
        "wall_mass_balance": _chk(abs(dh * rho_w - M) / M + abs(M - exact_mass) / exact_mass, 1e-9),
        "rk4_time_convergence_order": _chk(order(errs, [1 / 4, 1 / 8, 1 / 16]), 3.5, "ge"),
    }


def _flux_integral(T: float) -> float:
    return 0.5 * (T + (1 - math.cos(2 * math.pi * T)) / (2 * math.pi))


# ================================================================== fouling
def kern_seaton(kd: float, tau: float, T: float, n: int) -> tuple[float, float, float]:
    """dR/dt = kd - R/tau (deposition minus removal). Integrates R with the deposited and removed accumulators."""
    f = lambda y: np.array([kd - y[0] / tau, kd, y[0] / tau])  # noqa: E731
    R, dep, rem = rk4(f, [0.0, 0.0, 0.0], T, n)
    return float(R), float(dep), float(rem)


def counterflow_hx(ntu: float, cr: float, n: int = 200) -> float:
    """Counter-flow heat exchanger solved numerically (trapezoidal integration along the length, one linear
    system for both streams). Hot stream is the C_min side (C_h = 1) entering x = 0 at T = 1; cold stream
    (C_c = 1/Cr) enters x = 1 at T = 0. Energy: C_h dTh/dx = C_c dTc/dx. Returns effectiveness."""
    h = 1.0 / n
    N = n + 1
    A = np.zeros((2 * N, 2 * N))
    b = np.zeros(2 * N)
    A[0, 0], b[0] = 1.0, 1.0  # Th(0) = 1
    A[2 * N - 1, 2 * N - 1], b[2 * N - 1] = 1.0, 0.0  # Tc(1) = 0
    for i in range(n):
        # dTh/dx = -NTU (Th - Tc)   (trapezoid between i and i+1)
        r = 1 + i
        A[r, i + 1] += 1 + ntu * h / 2
        A[r, i] += -1 + ntu * h / 2
        A[r, N + i + 1] += -ntu * h / 2
        A[r, N + i] += -ntu * h / 2
        # dTc/dx = -NTU Cr (Th - Tc)  (cold flows towards x = 0)
        r = N + i
        k = ntu * cr * h / 2
        A[r, N + i + 1] += 1 - k
        A[r, N + i] += -1 - k
        A[r, i + 1] += k
        A[r, i] += k
    T = np.linalg.solve(A, b)
    return float(1.0 - T[n])  # effectiveness on the C_min (hot) side


def eps_ntu_counterflow(ntu: float, cr: float) -> float:
    e = math.exp(-ntu * (1 - cr))
    return (1 - e) / (1 - cr * e)


def verify_fouling() -> dict:
    kd, tau, T = 2e-5, 50.0, 120.0
    R, dep, rem = kern_seaton(kd, tau, T, 600)
    exact = kd * tau * (1 - math.exp(-T / tau))
    R_long = kern_seaton(kd, tau, 2000.0, 4000)[0]
    errs = [abs(kern_seaton(kd, tau, T, n)[0] - exact) for n in (6, 12, 24)]
    U0 = 1500.0
    U_f = 1 / (1 / U0 + kd * tau)  # fully fouled overall coefficient
    ntu_clean, cr = 2.0, 0.6
    ntu_f = ntu_clean * U_f / U0
    eps_num = counterflow_hx(ntu_f, cr, 400)
    hx_errs = [abs(counterflow_hx(ntu_f, cr, m) - eps_ntu_counterflow(ntu_f, cr)) for m in (25, 50, 100)]
    return {
        "analytic_kern_seaton_resistance": _chk(abs(R - exact) / exact, 1e-9),
        "asymptote_equals_deposition_times_tau": _chk(abs(R_long - kd * tau) / (kd * tau), 1e-9),
        "deposit_mass_balance": _chk(abs(R - (dep - rem)) / R, 1e-12),
        "rk4_time_convergence_order": _chk(order(errs, [1 / 6, 1 / 12, 1 / 24]), 3.5, "ge"),
        "analytic_fouled_effectiveness_eps_ntu": _chk(
            abs(eps_num - eps_ntu_counterflow(ntu_f, cr)) / eps_ntu_counterflow(ntu_f, cr), 1e-4
        ),
        "hx_grid_convergence_order": _chk(order(hx_errs, [1 / 25, 1 / 50, 1 / 100]), 1.8, "ge"),
        "fouling_lowers_effectiveness": _chk(
            float(eps_ntu_counterflow(ntu_f, cr) < eps_ntu_counterflow(ntu_clean, cr)), 1.0, "ge"
        ),
    }


# ================================================================== aeroacoustics
C0, RHO0 = 343.0, 1.2


def fwh_compact(
    obs: np.ndarray,
    t: np.ndarray,
    force: callable,
    dforce: callable | None = None,
    qdot: callable | None = None,
    dt_fd: float | None = None,
) -> np.ndarray:
    """FW-H for a stationary compact source at the origin (Curle 1955 / Farassat loading + thickness):
    p'(x,t) = 1/(4 pi) [ x_i/(c r^2) dF_i/dt + x_i/r^3 F_i ](tau) + rho0 dQ/dt(tau) / (4 pi r),  tau = t - r/c.
    dF/dt is taken from `dforce` or by a central difference with step dt_fd."""
    r = float(np.linalg.norm(obs))
    tau = t - r / C0
    F = np.array([force(s) for s in tau])
    if dforce is not None:
        dF = np.array([dforce(s) for s in tau])
    else:
        dF = np.array([(np.asarray(force(s + dt_fd)) - np.asarray(force(s - dt_fd))) / (2 * dt_fd) for s in tau])
    p = (dF @ obs / (C0 * r**2) + F @ obs / r**3) / (4 * math.pi)
    if qdot is not None:
        p = p + RHO0 * np.array([qdot(s) for s in tau]) / (4 * math.pi * r)
    return p


def spl(p: np.ndarray) -> float:
    return float(20 * math.log10(math.sqrt(np.mean(p**2)) / 20e-6))


def verify_acoustics() -> dict:
    f0, F0 = 200.0, 1.0
    w = 2 * math.pi * f0
    force = lambda s: np.array([0.0, F0 * math.sin(w * s), 0.0])  # noqa: E731  lift dipole along y
    dforce = lambda s: np.array([0.0, F0 * w * math.cos(w * s), 0.0])  # noqa: E731
    t = np.linspace(0, 10 / f0, 4001)[:-1]
    obs = np.array([0.0, 50.0, 0.0])
    p_fd = fwh_compact(obs, t, force, dt_fd=1e-6)
    p_ex = fwh_compact(obs, t, force, dforce)
    errs = []
    for d in (4e-4, 2e-4, 1e-4):
        errs.append(
            float(np.abs(fwh_compact(obs, t[:400], force, dt_fd=d) - fwh_compact(obs, t[:400], force, dforce)).max())
        )
    # far-field amplitude and 1/r decay, dipole directivity
    # amplitude from the RMS over whole periods (exact for a sampled sinusoid, unlike the sampled peak)
    amp = lambda x: float(math.sqrt(2 * np.mean(fwh_compact(x, t, force, dforce) ** 2)))  # noqa: E731
    far = F0 * w / (4 * math.pi * C0 * 400.0)
    ratio = amp(np.array([0.0, 400.0, 0.0])) * 400 / (amp(np.array([0.0, 800.0, 0.0])) * 800)
    th = math.radians(60)
    direct = amp(np.array([400 * math.sin(th), 400 * math.cos(th), 0.0])) / amp(np.array([0.0, 400.0, 0.0]))
    # acoustic power through two spheres (far field, kr >> 1): must be equal
    power = []
    for R in (400.0, 800.0):
        mu = np.polynomial.legendre.leggauss(24)
        tot = 0.0
        for x, wq in zip(*mu):
            o = np.array([R * math.sqrt(1 - x * x), R * x, 0.0])
            p = fwh_compact(o, t, force, dforce)
            tot += wq * np.mean(p**2) / (RHO0 * C0) * 2 * math.pi * R * R
        power.append(tot)
    # monopole (thickness) term: rho0 Qdot/(4 pi r) amplitude
    q = lambda s: 1e-3 * w * math.cos(w * s)  # noqa: E731
    pm = fwh_compact(np.array([0.0, 0.0, 100.0]), t, lambda s: np.zeros(3), lambda s: np.zeros(3), qdot=q)
    return {
        "analytic_dipole_far_field_amplitude": _chk(abs(amp(np.array([0.0, 400.0, 0.0])) - far) / far, 2e-5),
        "inverse_distance_decay_law": _chk(abs(ratio - 1.0), 1e-6),
        "analytic_dipole_directivity_cos_theta": _chk(abs(direct - math.cos(th)), 1e-4),
        "acoustic_energy_flux_balance": _chk(abs(power[0] - power[1]) / power[1], 1e-4),
        "analytic_monopole_amplitude": _chk(
            abs(math.sqrt(2 * np.mean(pm**2)) - RHO0 * 1e-3 * w / (4 * math.pi * 100.0))
            / (RHO0 * 1e-3 * w / (4 * math.pi * 100.0)),
            1e-6,
        ),
        "analytic_tone_spl": _chk(abs(spl(p_ex) - 20 * math.log10(np.abs(p_ex).max() / math.sqrt(2) / 20e-6)), 1e-3),
        "finite_difference_derivative_matches": _chk(float(np.abs(p_fd - p_ex).max() / np.abs(p_ex).max()), 1e-6),
        "time_derivative_convergence_order": _chk(order(errs, [4e-4, 2e-4, 1e-4]), 1.8, "ge"),
    }


WAVE2_WEAR = {
    "CFD-ER-01": (
        "erosion_finnie_dnv",
        "Solid-particle erosion: Finnie angle function + DNV velocity law, Lagrangian impact and wall loss",
        verify_erosion,
    ),
    "CFD-FO-01": (
        "fouling_kern_seaton",
        "Kern-Seaton fouling coupled to a counter-flow heat exchanger",
        verify_fouling,
    ),
    "CFD-AC-01": ("fwh_compact", "Ffowcs Williams-Hawkings / Curle compact-source aeroacoustics", verify_acoustics),
}
