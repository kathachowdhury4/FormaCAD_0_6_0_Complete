"""Service-level RC crossed-section mechanics and curvature integration."""

import typing as _sl_typing

import numpy as np
from scipy.optimize import brentq
from scipy.integrate import cumulative_trapezoid
from kernels.structures.schema import require, num, vector, items, integer
from kernels.structures.engine import plain


def rc_service_deflection(
    length: "float | int",
    stations: "_sl_typing.Any",
    moments: "_sl_typing.Any",
    width: "float | int",
    depth: "float | int",
    bars: "_sl_typing.Any",
    concrete_E: "float | int",
    steel_E: "float | int",
    tensile_strength: "float | int",
    tension_stiffening_exponent: "float | int" = 3.0,
    boundary: "str" = "simply_supported",
    creep_coefficient: "float | int" = 0.0,
) -> "_sl_typing.Any":
    L = num(length, "length", 0.001, 1e4)
    b = num(width, "width", 1e-4, 100)
    h = num(depth, "depth", 1e-4, 100)
    E = num(concrete_E, "concrete E", 1e3, 1e13)
    Es = num(steel_E, "steel E", 1e3, 1e13)
    ft = num(tensile_strength, "tension strength", 1, 1e11)
    phi = num(creep_coefficient, "creep", 0, 100)
    p = num(tension_stiffening_exponent, "interpolation exponent", 1, 10)
    require(boundary in ("simply_supported", "cantilever"), "Unsupported boundary")
    require(isinstance(stations, list) and 3 <= len(stations) <= 10000, "Stations required")
    x = np.array(vector(stations, len(stations), "stations", 0, L))
    ms = np.array(vector(moments, len(x), "moment"))
    require(x[0] == 0 and x[-1] == L and np.all(np.diff(x) > 0), "Full increasing span stations")
    r = items(bars, "reinforcement layers", 100, 1)
    z = np.array([num(v["depth_from_top"], "bar depth", 0, h, True) for v in r])
    A = np.array([num(v["area"], "bar area", 1e-10, b * h) for v in r])
    require(np.sum(A) < 0.2 * b * h, "Reinforcement area bound")
    Eeff = E / (1 + phi)
    n = Es / Eeff

    def transformed(sign: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        d = z if sign > 0 else h - z

        # Concrete compression block in the elastic cracked section. Replace
        # displaced compression concrete by (n-1)*steel area.
        def force(c: "_sl_typing.Any") -> "_sl_typing.Any":
            return b * c * c / 2 + np.sum(np.where(d < c, n - 1, n) * A * (c - d))

        c = brentq(force, 0, h)
        Icr = b * c**3 / 3 + np.sum(np.where(d < c, n - 1, n) * A * (d - c) ** 2)
        Ag = b * h + np.sum((n - 1) * A)
        cg = (b * h * h / 2 + np.sum((n - 1) * A * d)) / Ag
        Ig = b * h**3 / 12 + b * h * (h / 2 - cg) ** 2 + np.sum((n - 1) * A * (d - cg) ** 2)
        require(Icr > 0 and Ig > 0, "Invalid transformed inertia")
        return c, Icr, Ig, ft * Ig / (h - cg), d

    vals = {1: transformed(1), -1: transformed(-1)}
    cur = []
    rows = []
    for m in ms:
        c, Icr, Ig, Mcr, d = vals[1 if m >= 0 else -1]
        weight = 1 if abs(m) <= Mcr else (Mcr / abs(m)) ** p
        Ieff = weight * Ig + (1 - weight) * Icr
        k = m / (Eeff * Ieff)
        cur.append(k)
        rows.append(
            {
                "moment_Nm": m,
                "cracking_moment_Nm": Mcr,
                "cracked_neutral_axis_m": c,
                "cracked_inertia_m4": Icr,
                "effective_inertia_m4": Ieff,
                "curvature_per_m": k,
                "cracked": bool(abs(m) > Mcr),
                "fully_cracked_elastic_steel_stress_pa": Es * abs(m) / (Eeff * Icr) * (d - c),
            }
        )
    theta = cumulative_trapezoid(cur, x, initial=0)
    w = cumulative_trapezoid(theta, x, initial=0)
    if boundary == "simply_supported":
        theta -= w[-1] / L
        w -= w[-1] * x / L
    return plain(
        {
            "stations_m": x,
            "deflection_m": w,
            "rotation_rad": theta,
            "section_results": rows,
            "max_abs_deflection_m": np.max(abs(w)),
            "scope": "Prescribed moment diagram, transformed RC section, explicit empirical tension-stiffening interpolation and effective modulus. No code-specific formula, shear deflection, load redistribution or ultimate design.",
        }
    )


def rc_slender_column(
    length: "float | int",
    EI: "float | int",
    axial_force: "float | int",
    imperfection: "float | int",
    transverse_load: "float | int" = 0.0,
    elements: "int" = 40,
) -> "_sl_typing.Any":
    L = num(length, "length", 0.001, 1e4)
    P = num(axial_force, "compression", 0, 1e15)
    ei = num(EI, "effective EI", 1e-3, 1e20)
    a = num(imperfection, "initial bow", 0, L / 10)
    q = num(transverse_load, "lateral line load")
    n = integer(elements, "elements", 2, 200)
    le = L / n
    K = np.zeros((2 * (n + 1),) * 2)
    G = K.copy()
    F = np.zeros(len(K))
    ke = (
        ei
        / le**3
        * np.array(
            [
                [12, 6 * le, -12, 6 * le],
                [6 * le, 4 * le**2, -6 * le, 2 * le**2],
                [-12, -6 * le, 12, -6 * le],
                [6 * le, 2 * le**2, -6 * le, 4 * le**2],
            ]
        )
    )
    ge = (
        1
        / (30 * le)
        * np.array(
            [
                [36, 3 * le, -36, 3 * le],
                [3 * le, 4 * le**2, -3 * le, -(le**2)],
                [-36, -3 * le, 36, -3 * le],
                [3 * le, -(le**2), -3 * le, 4 * le**2],
            ]
        )
    )
    fe = q * np.array([le / 2, le**2 / 12, le / 2, -(le**2) / 12])
    for i in range(n):
        ix = np.arange(2 * i, 2 * i + 4)
        K[np.ix_(ix, ix)] += ke
        G[np.ix_(ix, ix)] += ge
        F[ix] += fe
    from scipy import linalg

    x = np.linspace(0, L, n + 1)
    w0 = np.empty(len(K))
    w0[::2] = a * np.sin(np.pi * x / L)
    w0[1::2] = a * np.pi / L * np.cos(np.pi * x / L)
    free = np.setdiff1d(np.arange(len(K)), [0, 2 * n])
    Kf = K[np.ix_(free, free)]
    Gf = G[np.ix_(free, free)]
    Pcr = linalg.eigh(Kf, Gf, subset_by_index=[0, 0], eigvals_only=True)[0]
    require(P < Pcr * 0.999, "Column at or beyond research stability limit")
    u = np.zeros(len(K))
    u[free] = linalg.solve(Kf - P * Gf, (F + P * G @ w0)[free], assume_a="pos")
    r = (K - P * G) @ u - F - P * G @ w0
    return plain(
        {
            "x_m": x,
            "initial_bow_m": w0[::2],
            "additional_displacement_m": u[::2],
            "total_displacement_m": (u + w0)[::2],
            "euler_load_N": Pcr,
            "axial_to_euler_ratio": P / Pcr,
            "relative_equilibrium": np.linalg.norm(r[free]) / max(1, np.linalg.norm((F + P * G @ w0)[free])),
            "scope": "Pinned prismatic column with supplied effective EI, initial bow and constant compression; linearized geometric stiffness, not nonlinear cracked section or national design check.",
        }
    )
