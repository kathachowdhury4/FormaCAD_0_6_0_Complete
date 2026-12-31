"""Specialist load mechanics with explicit input parameters, not national code tables."""

import typing as _sl_typing

import numpy as np
from scipy.optimize import brentq
from kernels.structures.schema import require, num, integer, vector
from kernels.structures.engine import plain


def parametric_spectrum(
    periods: "_sl_typing.Any",
    plateau_acceleration: "float | int",
    corner_periods: "_sl_typing.Any",
    zero_period_ratio: "float | int" = 0.4,
    long_period_exponent: "float | int" = 2.0,
) -> "_sl_typing.Any":
    require(isinstance(periods, list) and 1 <= len(periods) <= 2000, "Period count")
    T = np.array(vector(periods, len(periods), "period", 0, 1e5))
    require(np.all(np.diff(T) > 0), "Periods must increase")
    tb, tc, td = vector(corner_periods, 3, "corner periods", 1e-5, 1e5)
    require(tb <= tc <= td, "Corner periods order")
    a = num(plateau_acceleration, "plateau", 0, 1e4)
    r = num(zero_period_ratio, "zero period ratio", 0, 1)
    p = num(long_period_exponent, "long tail exponent", 1, 3)
    S = np.empty_like(T)
    for i, t in enumerate(T):
        S[i] = (
            a * (r + (1 - r) * t / tb)
            if t < tb
            else a
            if t <= tc
            else a * tc / t
            if t <= td
            else a * tc / td * (td / t) ** p
        )
    return plain(
        {
            "period_s": T,
            "acceleration_m_s2": S,
            "displacement_m": S * (T / (2 * np.pi)) ** 2,
            "scope": "Parameterized piecewise elastic acceleration spectrum; no site classification or national hazard factors.",
        }
    )


def directional_envelope(
    responses: "_sl_typing.Any", fraction: "float | int" = 0.3, method: "str" = "orthogonal"
) -> "_sl_typing.Any":
    require(isinstance(responses, list) and 2 <= len(responses) <= 3, "Two or three directional responses")
    rows = np.array([vector(x, len(responses[0]), "response", -1e15, 1e15) for x in responses])
    require(rows.shape[1] <= 20000, "Result limit")
    a = num(fraction, "secondary direction factor", 0, 1)
    require(method in ("orthogonal", "SRSS"), "Unknown method")
    x = np.abs(rows)
    r = np.sqrt(np.sum(x * x, axis=0)) if method == "SRSS" else np.max(x + a * (x.sum(0) - x), axis=0)
    return plain(
        {
            "negative_envelope": -r,
            "positive_envelope": r,
            "governing_primary_direction_index": np.argmax(x, axis=0),
            "scope": "Directional magnitude envelope; not an actual simultaneous signed force state. Secondary factor is supplied, not code-selected.",
        }
    )


def snow_drift(
    length: "float | int",
    base_pressure: "float | int",
    peak_extra_pressure: "float | int",
    drift_length: "float | int",
    tributary_width: "float | int",
    reverse: "bool" = False,
) -> "_sl_typing.Any":
    L = num(length, "span", 1e-5, 1e5)
    p = num(base_pressure, "base pressure", 0, 1e9)
    dp = num(peak_extra_pressure, "extra pressure", 0, 1e9)
    a = num(drift_length, "drift extent", 1e-6, L)
    w = num(tributary_width, "width", 1e-5, 1e5)
    require(type(reverse) is bool, "reverse flag")
    pts = np.array([0, a, L]) if a < L else np.array([0, L])
    q = p + dp * np.maximum(1 - pts / a, 0)
    if reverse:
        pts = L - pts[::-1]
        q = q[::-1]
    force = 0
    moment = 0
    for x, y, f, g in zip(pts, pts[1:], q, q[1:], strict=False):
        f *= w
        g *= w
        force += (y - x) * (f + g) / 2
        moment += (y - x) * (x * (2 * f + g) + y * (f + 2 * g)) / 6
    return plain(
        {
            "stations_m": pts,
            "line_load_N_m": q * w,
            "total_N": force,
            "centroid_m": moment / force if force else None,
            "scope": "Triangular drift plus uniform snow profile; pressure, width and drift extent supplied by engineer.",
        }
    )


def morison_wave(
    depth: "float | int",
    height: "float | int",
    period: "float | int",
    diameter: "float | int",
    water_density: "float | int",
    drag_coefficient: "float | int",
    inertia_coefficient: "float | int",
    stations: "int" = 40,
    phases: "int" = 36,
    gravity: "float | int" = 9.80665,
    current: "float | int" = 0.0,
) -> "_sl_typing.Any":
    h = num(depth, "depth", 0.01, 1e4)
    H = num(height, "height", 0, h)
    T = num(period, "period", 0.1, 1e4)
    D = num(diameter, "diameter", 1e-5, 1e3)
    rho = num(water_density, "density", 1, 1e5)
    Cd = num(drag_coefficient, "Cd", 0, 10)
    Cm = num(inertia_coefficient, "Cm", 0, 10)
    g = num(gravity, "g", 1, 30)
    U = num(current, "current", -20, 20)
    n = integer(stations, "stations", 4, 200)
    m = integer(phases, "phases", 4, 360)
    w = 2 * np.pi / T
    k = brentq(lambda x: g * x * np.tanh(x * h) - w * w, 1e-12, max(w * w / g * 2, 10 / h))
    require(k * D < 0.5 and k * H / 2 < 0.2, "Slender-member linear wave validity bounds exceeded")
    z = np.linspace(-h, 0, n)
    ratio = (np.exp(k * z) + np.exp(-k * (z + 2 * h))) / (-np.expm1(-2 * k * h))
    rows = []
    for phase in np.arange(m) * 2 * np.pi / m:
        u = H / 2 * w * ratio * np.cos(phase)
        acc = H / 2 * w * w * ratio * np.sin(phase)
        f = 0.5 * rho * Cd * D * (u + U) * abs(u + U) + rho * Cm * np.pi * D**2 / 4 * acc
        force = (np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(f, z)
        moment = (np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(f * (z + h), z)
        rows.append({"phase_rad": phase, "force_N": force, "mudline_moment_Nm": moment, "distributed_N_m": f})
    return plain(
        {
            "wavenumber_per_m": k,
            "depth_stations_m": z,
            "phases": rows,
            "max_force_N": max(r["force_N"] for r in rows),
            "min_force_N": min(r["force_N"] for r in rows),
            "scope": "Linear Airy wave and Morison force on fixed vertical slender cylinder; no diffraction, marine growth or nonlinear waves.",
        }
    )


def liquid_tank(
    radius: "float | int",
    liquid_height: "float | int",
    wall_thickness: "float | int",
    density: "float | int",
    gravity: "float | int" = 9.80665,
    stations: "int" = 20,
) -> "_sl_typing.Any":
    R = num(radius, "radius", 1e-5, 1e5)
    h = num(liquid_height, "height", 0, 1e5)
    t = num(wall_thickness, "wall thickness", 1e-7, R)
    rho = num(density, "density", 1, 1e5)
    g = num(gravity, "gravity", 1, 30)
    n = integer(stations, "stations", 2, 500)
    require(t / R < 0.1, "Thin shell assumption invalid")
    z = np.linspace(0, h, n)
    p = rho * g * (h - z)
    return plain(
        {
            "elevation_m": z,
            "pressure_pa": p,
            "hoop_membrane_force_N_m": p * R,
            "hoop_stress_pa": p * R / t,
            "liquid_weight_N": rho * g * np.pi * R**2 * h,
            "scope": "Hydrostatic thin circular cylindrical membrane; ignores bottom restraint, buckling, sloshing and corrosion.",
        }
    )
