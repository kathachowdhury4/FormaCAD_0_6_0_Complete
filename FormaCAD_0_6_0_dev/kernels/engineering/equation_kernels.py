"""Reduced-dimensional equation solvers, not UC-specific physical certification.
Only listed families supported. Inputs are explicit; demo inputs are not evidence."""

import math
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

SUPPORTED = {
    "Reliability modeling",
    "Population dynamics",
    "Reaction kinetics",
    "Battery state estimation",
    "Photovoltaic device",
    "Wireless link budget",
}


def required(p, *names):
    missing = [n for n in names if n not in p]
    if missing:
        raise ValueError("Missing physical inputs: " + ",".join(missing))
    return [float(p[n]) for n in names]


def solve(family, variant, p):
    if variant not in (0, 1):
        raise ValueError("one upgrade only")
    if family == "Reliability modeling":
        lam, t = required(p, "hazard", "time")
        if lam < 0 or t < 0:
            raise ValueError("nonnegative hazard and time required")
        if variant == 0:
            return math.exp(-lam * t)
        (beta,) = required(p, "hazard_trend")
        if beta < 0:
            raise ValueError("nonnegative hazard trend required")
        return math.exp(-lam * t - 0.5 * beta * t * t)
    if family == "Population dynamics":
        r, K, N0, t = required(p, "growth_rate", "capacity", "initial_population", "time")
        if r < 0 or K <= 0 or N0 <= 0 or t < 0:
            raise ValueError("invalid population parameters")
        if variant == 0:
            return K / (1 + (K / N0 - 1) * math.exp(-r * t))
        amp, omega = required(p, "capacity_amplitude", "capacity_frequency")
        if abs(amp) >= 1:
            raise ValueError("capacity must stay positive")
        f = lambda tau, y: [r * y[0] * (1 - y[0] / (K * (1 + amp * math.sin(omega * tau))))]
        sol = solve_ivp(f, (0, t), [N0], rtol=1e-9, atol=1e-11)
        if not sol.success:
            raise RuntimeError(sol.message)
        return float(sol.y[0, -1])
    if family == "Reaction kinetics":
        k, c0, t = required(p, "rate", "initial_concentration", "time")
        if min(k, c0, t) < 0:
            raise ValueError("nonnegative required")
        if variant == 0:
            return c0 * math.exp(-k * t)
        Ea, R, T = required(p, "activation_energy", "gas_constant", "temperature")
        if R <= 0 or T <= 0 or Ea < 0:
            raise ValueError("invalid Arrhenius parameters")
        # rate interpreted as pre-exponential factor for upgraded formulation
        return c0 * math.exp(-k * math.exp(-Ea / (R * T)) * t)
    if family == "Battery state estimation":
        soc, I, Q, dt = required(p, "initial_soc", "current_amp", "capacity_ah", "time_seconds")
        if not 0 <= soc <= 1 or Q <= 0 or dt < 0:
            raise ValueError("invalid SOC/capacity/time")
        if variant == 0:
            return soc - I * dt / (3600 * Q)
        eta, capacity_temp = required(p, "coulombic_efficiency", "temperature_capacity_factor")
        if not 0 < eta <= 1 or capacity_temp <= 0:
            raise ValueError("invalid efficiency/capacity factor")
        return soc - eta * I * dt / (3600 * Q * capacity_temp)
    if family == "Photovoltaic device":
        iph, i0, rs, nvt, V = required(
            p, "photocurrent", "saturation_current", "series_resistance", "thermal_voltage", "terminal_voltage"
        )
        if iph <= 0 or i0 <= 0 or rs < 0 or nvt <= 0 or V < 0:
            raise ValueError("invalid diode parameters")
        if variant == 1:
            (rsh,) = required(p, "shunt_resistance")
            if rsh <= 0:
                raise ValueError("invalid shunt resistance")
        else:
            rsh = math.inf

        def residual(I):
            arg = (V + I * rs) / nvt
            return I - iph + i0 * math.expm1(min(arg, 700)) + (V + I * rs) / rsh

        return float(brentq(residual, -iph * 10, iph + 1, xtol=1e-11))
    if family == "Wireless link budget":
        pt, gt, gr, L = required(p, "tx_dbm", "tx_gain_db", "rx_gain_db", "path_loss_db")
        if variant == 0:
            return pt + gt + gr - L
        (shadow,) = required(p, "shadow_loss_db")
        return pt + gt + gr - L - shadow
    raise NotImplementedError(family)


def numerical_check(family, p):
    a, b = solve(family, 0, p), solve(family, 1, p)
    if not all(map(math.isfinite, [a, b])):
        raise AssertionError("nonfinite")
    if family == "Reliability modeling" and not (0 <= b <= a <= 1):
        raise AssertionError("survival bounds")
    if family == "Reaction kinetics" and not (
        0 <= a <= p["initial_concentration"] and 0 <= b <= p["initial_concentration"]
    ):
        raise AssertionError("concentration bounds")
    if family == "Photovoltaic device":
        iph, i0, rs, nvt, V = required(
            p, "photocurrent", "saturation_current", "series_resistance", "thermal_voltage", "terminal_voltage"
        )
        for v, rsh in ((a, math.inf), (b, p["shunt_resistance"])):
            residual = v - iph + i0 * math.expm1((V + v * rs) / nvt) + (V + v * rs) / rsh
            if abs(residual) > 1e-7:
                raise AssertionError("diode equation residual")
    return {
        "finite": True,
        "equation_residual_checked": family == "Photovoltaic device",
        "numerical_verified": False,
        "scientifically_validated": False,
        "status": "REDUCED_EQUATION_EXECUTED_UC_VALIDATION_PENDING",
    }
