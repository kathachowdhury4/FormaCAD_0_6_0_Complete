"""Independent reference solutions for the 16 equation families behind UC0001-UC3500.

Every reference uses a different method from the production kernel (closed form vs numerical, Lambert-W vs
root finding, eigen-decomposition vs matrix exponential, banded LU vs dense solve, finite elements vs formula,
numerical optimisation vs clipping, linear-power arithmetic vs decibels), so agreement is evidence that the
kernel solves its stated equation. NEUTRAL gives, per family, the upgrade-parameter values at which the upgrade
reduces to the base model (V3); CONVERGENT lists families whose reference is a refinable discretisation (V2).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad, simpson, solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import minimize_scalar
from scipy.special import lambertw


def _reliability(p: dict, v: int) -> float:
    lam, t = p["hazard"], p["time"]
    beta = p["hazard_trend"] if v else 0.0
    return math.exp(-quad(lambda s: lam + beta * s, 0, t, epsabs=1e-14)[0])  # S = exp(-integral of the hazard)


def _population(p: dict, v: int) -> float:
    r, K, N0, t = p["growth_rate"], p["capacity"], p["initial_population"], p["time"]
    amp, om = (p["capacity_amplitude"], p["capacity_frequency"]) if v else (0.0, 0.0)
    sol = solve_ivp(
        lambda s, y: [r * y[0] * (1 - y[0] / (K * (1 + amp * math.sin(om * s))))],
        (0, t),
        [N0],
        method="Radau",
        rtol=1e-12,
        atol=1e-12,
    )
    return float(sol.y[0, -1])


def _reaction(p: dict, v: int) -> float:
    k = p["rate"] * (math.exp(-p["activation_energy"] / (p["gas_constant"] * p["temperature"])) if v else 1.0)
    sol = solve_ivp(
        lambda s, y: [-k * y[0]], (0, p["time"]), [p["initial_concentration"]], method="Radau", rtol=1e-12, atol=1e-14
    )
    return float(sol.y[0, -1])


def _battery(p: dict, v: int) -> float:
    eta, f = (p["coulombic_efficiency"], p["temperature_capacity_factor"]) if v else (1.0, 1.0)
    charge = quad(lambda s: eta * p["current_amp"], 0, p["time_seconds"])[0]  # coulomb counting by integration
    return p["initial_soc"] - charge / (3600 * p["capacity_ah"] * f)


def _pv(p: dict, v: int) -> float:
    """Single-diode equation solved explicitly with the Lambert W function."""
    iph, i0, rs, a, V = (
        p["photocurrent"],
        p["saturation_current"],
        p["series_resistance"],
        p["thermal_voltage"],
        p["terminal_voltage"],
    )
    if not v:
        if rs == 0:
            return iph - i0 * math.expm1(V / a)
        arg = math.log(rs * i0 / a) + (V + rs * (iph + i0)) / a
        return iph + i0 - a / rs * _lambertw_exp(arg)
    rsh = p["shunt_resistance"]
    g = rsh / (rs + rsh)
    arg = math.log(rs * i0 * g / a) + g * (rs * (iph + i0) + V) / a
    return g * (iph + i0) - V / (rs + rsh) - a / rs * _lambertw_exp(arg)


def _lambertw_exp(x: float) -> float:
    """W(exp(x)) without overflow (asymptotic Newton iteration for large x)."""
    if x < 500:
        return float(lambertw(math.exp(x)).real)
    w = x - math.log(x)
    for _ in range(50):
        w -= (w + math.log(w) - x) / (1 + 1 / w)
    return w


def _wireless(p: dict, v: int) -> float:
    lin = lambda db: 10 ** (db / 10)  # noqa: E731
    pr_mw = (
        lin(p["tx_dbm"])
        * lin(p["tx_gain_db"])
        * lin(p["rx_gain_db"])
        / lin(p["path_loss_db"])
        / (lin(p["shadow_loss_db"]) if v else 1.0)
    )
    return 10 * math.log10(pr_mw)


def _heat(p: dict, v: int, n: int = 12) -> float:
    rho, c, k, q, T0, dt = (
        p[x] for x in ("rho", "heat_capacity", "conductivity", "source", "initial_temperature", "dt")
    )
    if v:
        k = k * (1 + p["temperature_coefficient"] * (T0 - 300))
    dx = 1 / (n - 1)
    m = n - 2
    ab = np.zeros((3, m))
    ab[0, 1:] = -k / dx**2
    ab[1, :] = rho * c / dt + 2 * k / dx**2
    ab[2, :-1] = -k / dx**2
    rhs = np.full(m, rho * c * T0 / dt + q)
    rhs[0] += k * p["left_temperature"] / dx**2
    rhs[-1] += k * p["right_temperature"] / dx**2
    return float(solve_banded((1, 1), ab, rhs).mean())  # banded LU (kernel: dense solve)


def _electrical(p: dict, v: int) -> float:
    C, G, I, v0, dt = p["capacitance"], p["conductance"], p["current"], p["initial_voltage"], p["dt"]
    al = p["nonlinear_coefficient"] if v else 0.0
    b, c0 = C + dt * G, C * v0 + dt * I  # C (v - v0) + dt (G v + al v|v| - I) = 0, closed-form root of the quadratic
    if al == 0:
        return c0 / b
    a = dt * al
    if c0 >= 0:
        return (-b + math.sqrt(b * b + 4 * a * c0)) / (2 * a)
    return (b - math.sqrt(b * b - 4 * a * c0)) / (2 * a)


def _constrained(p: dict, v: int) -> float:
    target, limit = p["target"], p["upper_bound"]
    risk, unc = (p["risk_penalty"], p["uncertainty_margin"]) if v else (0.0, 0.0)
    hi = limit - unc
    if hi <= 0:
        return 0.0
    # minimise (1 + risk) x^2 - 2 target x on [0, limit - margin] numerically (kernel: closed-form clip)
    return float(
        minimize_scalar(
            lambda x: (1 + risk) * x * x - 2 * target * x, bounds=(0, hi), method="bounded", options={"xatol": 1e-12}
        ).x
    )


def _control(p: dict, v: int) -> float:
    a, b, x, u, dt = p["a"], p["b"], p["initial_state"], p["control"], p["dt"]
    if not v:
        return float(
            solve_ivp(lambda s, y: [a * x + b * u], (0, dt), [x], rtol=1e-12, atol=1e-14).y[0, -1]
        )  # explicit-Euler step = exact for frozen rhs
    w, e, q, r, tg = (p[k] for k in ("disturbance", "disturbance_gain", "state_weight", "control_weight", "target"))
    nxt = lambda uu: x + dt * (a * x + b * uu + e * w)  # noqa: E731
    uo = minimize_scalar(
        lambda uu: q * (nxt(uu) - tg) ** 2 + r * uu * uu, bracket=(-10, 10), tol=1e-14
    ).x  # one-step optimal control
    return float(nxt(uo))


def _solid(p: dict, v: int, n: int = 8) -> float:
    E, A, L, F = p["young_modulus"], p["area"], p["length"], p["force"]
    d = p["damage"] if v else 0.0
    k = (1 - d) * E * A / (L / n)  # n linear bar elements, fixed at x=0, force at the tip
    K = np.zeros((n + 1, n + 1))
    for i in range(n):
        K[i : i + 2, i : i + 2] += k * np.array([[1, -1], [-1, 1]])
    f = np.zeros(n + 1)
    f[-1] = F
    return float(np.linalg.solve(K[1:, 1:], f[1:])[-1])


def _fluid(p: dict, v: int, n: int = 400, rule: str = "simpson") -> float:
    mu = p["viscosity"] + (p["eddy_viscosity"] if v else 0.0)
    h, G = p["channel_width"], p["pressure_gradient"]
    y = np.linspace(0, h, n + 1)
    dy = h / n
    m = n - 1
    ab = np.zeros((3, m))
    ab[0, 1:], ab[1, :], ab[2, :-1] = 1.0, -2.0, 1.0
    u = np.zeros(n + 1)
    u[1:-1] = solve_banded((1, 1), ab, np.full(m, G / mu * dy * dy))  # mu u'' = dp/dx, no-slip walls
    # finite differences are exact at the nodes for the quadratic profile and Simpson's rule integrates it exactly;
    # the trapezoid rule (rule="trapezoid") converges at O(h^2) and is used for the V2 refinement check
    return float((simpson(u, x=y) if rule == "simpson" else np.trapezoid(u, y)) / h)


def _statistical(p: dict, v: int) -> float:
    X, y = np.asarray(p["features"], float), np.asarray(p["targets"], float)
    if not v:
        Q, R = np.linalg.qr(X)
        th = np.linalg.solve(R, Q.T @ y)
    else:
        w, lam = np.sqrt(np.asarray(p["weights"], float)), p["regularization"]
        Xa = np.vstack([w[:, None] * X, math.sqrt(lam) * np.eye(X.shape[1])])  # augmented least squares
        th = np.linalg.lstsq(Xa, np.r_[w * y, np.zeros(X.shape[1])], rcond=None)[0]
    return float(np.linalg.norm(y - X @ th) / math.sqrt(len(y)))


def _energy(p: dict, v: int) -> float:
    E, Pi, Po, dt = p["initial_energy"], p["power_in"], p["power_out"], p["dt"]
    eta, loss = (p["efficiency"], p["loss_coefficient"]) if v else (1.0, 0.0)
    from scipy.optimize import brentq

    return float(
        brentq(lambda x: x - E - dt * (eta * Pi - Po - loss * x), -1e12, 1e12, xtol=1e-12)
    )  # implicit balance solved numerically


def _quantum(p: dict, v: int) -> float:
    H = np.asarray(p["hamiltonian"], complex)
    if v:
        H = H + np.asarray(p["perturbation"], complex)
    psi = np.asarray(p["initial_wavefunction"], complex)
    w, U = np.linalg.eigh(H)  # eigen-decomposition propagator (kernel: expm)
    fin = U @ (np.exp(-1j * w * p["dt"] / p["hbar"]) * (U.conj().T @ psi))
    return float(np.real(np.vdot(fin, H @ fin)))


def _semiconductor(p: dict, v: int, n: int = 16) -> float:
    eps, rho, L, vl, vr = p["permittivity"], p["charge_density"], p["length"], p["left_potential"], p["right_potential"]
    if v:
        eps = eps * (1 + p["field_coefficient"] * abs(vr - vl) / L)
    x = np.linspace(0, L, n)[1:-1]
    return float(
        np.mean(vl + (vr - vl) * x / L + rho / (2 * eps) * x * (L - x))
    )  # analytic Poisson solution at the nodes


REFERENCE = {
    "Reliability modeling": _reliability,
    "Population dynamics": _population,
    "Reaction kinetics": _reaction,
    "Battery state estimation": _battery,
    "Photovoltaic device": _pv,
    "Wireless link budget": _wireless,
    "Heat transfer": _heat,
    "Electrical networks": _electrical,
    "Constrained optimization": _constrained,
    "Control systems": _control,
    "Solid mechanics": _solid,
    "Fluid dynamics": _fluid,
    "Statistical learning": _statistical,
    "Energy balance": _energy,
    "Quantum mechanics": _quantum,
    "Semiconductor transport": _semiconductor,
}
NEUTRAL = {
    "Reliability modeling": {"hazard_trend": 0.0},
    "Population dynamics": {"capacity_amplitude": 0.0},
    "Reaction kinetics": {"activation_energy": 0.0},
    "Battery state estimation": {"coulombic_efficiency": 1.0, "temperature_capacity_factor": 1.0},
    "Photovoltaic device": {"shunt_resistance": 1e300},
    "Wireless link budget": {"shadow_loss_db": 0.0},
    "Heat transfer": {"temperature_coefficient": 0.0},
    "Electrical networks": {"nonlinear_coefficient": 0.0},
    "Constrained optimization": {"risk_penalty": 0.0, "uncertainty_margin": 0.0},
    "Solid mechanics": {"damage": 0.0},
    "Fluid dynamics": {"eddy_viscosity": 0.0},
    "Statistical learning": {"weights": None, "regularization": 0.0},
    "Energy balance": {"efficiency": 1.0, "loss_coefficient": 0.0},
    "Quantum mechanics": {"perturbation": None},
    "Semiconductor transport": {"field_coefficient": 0.0},
}
NO_NEUTRAL = {
    "Control systems": (
        "the upgrade replaces the given control by the one-step optimal control (with disturbance); "
        "no parameter value recovers the open-loop step"
    )
}
CONVERGENT = {"Fluid dynamics"}  # reference is a refinable discretisation: halving the grid must not increase the error
