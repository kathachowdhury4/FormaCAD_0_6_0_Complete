"""Reinforcement strain compatibility and explicit detailing quantities.
No automatic design-code approval: all strain limits and material values user-supplied."""

import typing as _sl_typing

import numpy as np
from scipy.optimize import brentq
from kernels.structures.schema import require, num, integer, items
from kernels.structures.engine import plain


def rc_rectangular_capacity(
    b: "float | int",
    h: "float | int",
    bars: "_sl_typing.Any",
    concrete_strength: "float | int",
    concrete_peak_strain: "float | int",
    concrete_ultimate_strain: "float | int",
    steel_E: "float | int",
    steel_fy: "float | int",
    target_axial: "float | int",
    curvature: "float | int",
    subdivisions: "int" = 100,
) -> "_sl_typing.Any":
    b = num(b, "b", 1e-6, 100)
    h = num(h, "h", 1e-6, 100)
    fc = num(concrete_strength, "fc", 1, 1e12)
    ep = num(concrete_peak_strain, "peak", 1e-7, 0.1)
    eu = num(concrete_ultimate_strain, "ultimate", ep, 0.2, True)
    E = num(steel_E, "steel E", 1e3, 1e13)
    fy = num(steel_fy, "steel fy", 1, 1e12)
    N = num(target_axial, "axial target", -1e14, 1e14)
    k = num(curvature, "curvature", -10, 10)
    n = integer(subdivisions, "strips", 20, 5000)
    z = (np.arange(n) + 0.5) * h / n - h / 2
    A = np.full(n, b * h / n)
    Z = []
    As = []
    for r in items(bars, "reinforcement", 500, 1):
        zz = num(r["z"], "rebar coordinate", -h / 2, h / 2)
        aa = num(r["area"], "bar area", 1e-12, b * h)
        j = min(n - 1, max(0, int((zz + h / 2) * n / h)))
        A[j] -= aa
        require(A[j] > 0, "Rebar area exceeds concrete strip; adjust discretization")
        Z.append(zz)
        As.append(aa)
    Z = np.array(Z)
    As = np.array(As)

    def calc(e: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        strain = e + k * z
        x = np.maximum(-strain, 0)
        sigma = np.where(x <= ep, -fc * (2 * x / ep - (x / ep) ** 2), -fc)
        sigma = np.where(x <= eu, sigma, 0)
        ss = np.clip(E * (e + k * Z), -fy, fy)
        return A @ sigma + As @ ss, (A * z) @ sigma + (As * Z) @ ss, sigma, ss

    low = -eu + abs(k) * h / 2
    high = 0.05 - abs(k) * h / 2
    require(low < high, "Curvature outside material strain range")
    grid = np.linspace(low, high, 500)
    brackets = []
    for a, c in zip(grid, grid[1:], strict=False):
        f = calc(a)[0] - N
        g = calc(c)[0] - N
        if f == 0:
            brackets.append(a)
        elif f * g < 0:
            brackets.append(brentq(lambda e: calc(e)[0] - N, a, c, xtol=1e-14))
    roots = sorted(set(round(e, 13) for e in brackets))
    require(roots, "No equilibrium solution in supplied strain bounds")
    out = []
    for e in roots:
        axial, M, s, ss = calc(e)
        out.append(
            {
                "axial_strain": e,
                "axial_N": axial,
                "moment_Nm": M,
                "axial_residual_N": axial - N,
                "concrete_extreme_strains": [e - k * h / 2, e + k * h / 2],
                "steel_stresses_pa": ss,
            }
        )
    return plain(
        {
            "solutions": out,
            "scope": "Rectangular strip integration, compression-only parabola/plateau, steel elastic-perfectly-plastic, fixed curvature and axial equilibrium; not code strength or detailing verification",
        }
    )


def rebar_schedule(members: "_sl_typing.Any", density: "float | int" = 7850.0) -> "_sl_typing.Any":
    rho = num(density, "steel density", 1e-8, 1e5)
    out = []
    mass = 0.0
    for r in items(members, "bar groups", 10000, 1):
        d = num(r["diameter"], "bar diameter", 1e-5, 1)
        count = integer(r["count"], "bar count", 1, 1000000)
        length = num(r["straight_length"], "straight length", 0, 1e4)
        extras = num(r.get("extra_length", 0), "user bend/anchorage length", 0, 1e4)
        A = np.pi * d * d / 4
        L = length + extras
        W = count * A * L * rho
        mass += W
        out.append(
            {
                "mark": r["mark"],
                "diameter_m": d,
                "count": count,
                "cut_length_m": L,
                "total_length_m": count * L,
                "mass_kg": W,
            }
        )
    return plain(
        {
            "schedule": out,
            "total_mass_kg": mass,
            "scope": "Explicit bar quantity schedule; no automatic anchorage, lap, bending allowance, constructability, code or drawing approval",
        }
    )
