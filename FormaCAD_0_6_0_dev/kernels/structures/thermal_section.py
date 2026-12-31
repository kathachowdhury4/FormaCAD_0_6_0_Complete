"""Through-depth transient heat transfer and temperature-dependent section mechanics.

Uses explicit gas temperature histories and user material curves. Finite volume
heat balance, nonlinear convection/radiation surface flux, implicit time stepping.
"""

import typing as _sl_typing

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from kernels.structures.schema import require, num, integer, vector
from kernels.structures.engine import plain


def thermal_section_response(
    depth: "float | int",
    width: "float | int",
    cells: "int",
    conductivity: "float | int",
    density: "float | int",
    specific_heat: "float | int",
    initial_temperature_C: "float | int",
    times_s: "_sl_typing.Any",
    gas_temperature_left_C: "_sl_typing.Any",
    gas_temperature_right_C: "_sl_typing.Any",
    convection: "_sl_typing.Any",
    emissivity: "_sl_typing.Any",
    material_curve: "_sl_typing.Any",
    axial_force: "float | int" = 0.0,
    moment: "float | int" = 0.0,
    restrained_strain: "_sl_typing.Any" = None,
    restrained_curvature: "_sl_typing.Any" = None,
) -> "_sl_typing.Any":
    h = num(depth, "depth", 1e-5, 100)
    b = num(width, "width", 1e-5, 100)
    n = integer(cells, "cells", 3, 500)
    k = num(conductivity, "conductivity", 1e-6, 1e5)
    rho = num(density, "density", 1, 1e5)
    cp = num(specific_heat, "heat capacity", 1, 1e6)
    T0 = num(initial_temperature_C, "initial temperature", -200, 2000) + 273.15
    require(isinstance(times_s, list) and 2 <= len(times_s) <= 2000, "Time points")
    t = np.array(vector(times_s, len(times_s), "times", 0, 1e9))
    require(t[0] == 0 and np.all(np.diff(t) > 0), "Increasing times starting at zero")
    Tg = [
        np.array(vector(v, len(t), "gas temperature", -200, 2500)) + 273.15
        for v in (gas_temperature_left_C, gas_temperature_right_C)
    ]
    hc = np.array(vector(convection, 2, "convection", 0, 1e5))
    eps = np.array(vector(emissivity, 2, "emissivity", 0, 1))
    sigma = 5.670374419e-8
    c = material_curve
    temps = np.array(vector(c["temperature_C"], len(c["temperature_C"]), "material temperature", -200, 2500))
    require(2 <= len(temps) <= 1000 and np.all(np.diff(temps) > 0), "Material temperatures increasing")
    Es = np.array(vector(c["E_pa"], len(temps), "modulus", 1e3, 1e13))
    ys = np.array(vector(c["strength_pa"], len(temps), "strength", 1, 1e12))
    alphas = np.array(vector(c["alpha_per_K"], len(temps), "thermal expansion", -1e-3, 1e-3))
    # Integral of tabulated linear alpha, not alpha(T)*delta T.
    integ = np.r_[0, np.cumsum(0.5 * (alphas[1:] + alphas[:-1]) * np.diff(temps))]

    def expstrain(T: "_sl_typing.Any") -> "_sl_typing.Any":
        j = np.clip(np.searchsorted(temps, T, side="right") - 1, 0, len(temps) - 2)
        v = T - temps[j]
        return integ[j] + alphas[j] * v + 0.5 * (alphas[j + 1] - alphas[j]) / (temps[j + 1] - temps[j]) * v * v

    N = num(axial_force, "axial force")
    M = num(moment, "moment")
    constraints = [restrained_strain, restrained_curvature]
    for i, a in enumerate(constraints):
        if a is not None:
            constraints[i] = num(a, "prescribed generalized deformation", -1, 1)
    dx = h / n
    x = (np.arange(n) + 0.5) * dx - h / 2
    C = rho * cp * dx
    K = k / dx
    couple = 2 * K
    T = np.full(n, T0)
    A = b * dx
    P = np.column_stack([np.ones(n), x])

    def surface(cell: "_sl_typing.Any", gas: "_sl_typing.Any", j: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        def q(ts: "_sl_typing.Any") -> "_sl_typing.Any":
            return hc[j] * (gas - ts) + eps[j] * sigma * (gas**4 - ts**4)

        lo = min(cell, gas)
        hi = max(cell, gas)
        ts = lo if hi - lo < 1e-11 else brentq(lambda v: couple * (v - cell) - q(v), lo, hi)
        dq = couple * (couple / (couple + hc[j] + 4 * eps[j] * sigma * ts**3) - 1.0)
        return couple * (ts - cell), dq, ts

    def mech(T: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
        tc = T - 273.15
        require(
            np.min(tc) >= temps[0] - 1e-8 and np.max(tc) <= temps[-1] + 1e-8 and temps[0] <= T0 - 273.15 <= temps[-1],
            "Temperature outside material data, no extrapolation",
        )
        E = np.interp(tc, temps, Es)
        fy = np.interp(tc, temps, ys)
        eth = expstrain(tc) - expstrain(T0 - 273.15)
        Ksec = P.T @ (A * E[:, None] * P)
        target = np.array([N, M])
        rhs = target + P.T @ (A * E * eth)
        free = [i for i, a in enumerate(constraints) if a is None]
        fixed = [i for i, a in enumerate(constraints) if a is not None]
        q = np.zeros(2)
        for i in fixed:
            q[i] = constraints[i]
        if free:
            q[free] = np.linalg.solve(Ksec[np.ix_(free, free)], rhs[free] - Ksec[np.ix_(free, fixed)] @ q[fixed])
        stress = E * (P @ q - eth)
        result = P.T @ (A * stress)
        return {
            "axial_strain": q[0],
            "curvature_per_m": q[1],
            "reduced_EA_N": Ksec[0, 0],
            "reduced_EI_Nm2": Ksec[1, 1],
            "extension_bending_coupling_Nm": Ksec[0, 1],
            "stress_pa": stress,
            "strength_pa": fy,
            "max_elastic_strength_ratio": np.max(abs(stress) / fy),
            "section_resultants": result,
            "restraint_reaction": result - target,
        }

    history = [{"time_s": 0.0, "temperature_C": T - 273.15, "mechanics": mech(T)}]
    energy = []
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        old = T.copy()
        v = old.copy()

        def calc(
            v: "_sl_typing.Any", *, dt: "_sl_typing.Any" = dt, i: "_sl_typing.Any" = i, old: "_sl_typing.Any" = old
        ) -> "tuple[_sl_typing.Any, ...]":
            ql, dl, tl = surface(v[0], Tg[0][i], 0)
            qr, dr, tr = surface(v[-1], Tg[1][i], 1)
            q = np.zeros(n)
            delta = K * np.diff(v)
            q[:-1] += delta
            q[1:] -= delta
            q[0] += ql
            q[-1] += qr
            R = C / dt * (v - old) - q
            ab = np.zeros((3, n))
            ab[0, 1:] = ab[2, :-1] = -K
            ab[1] = C / dt + 2 * K
            ab[1, 0] = C / dt + K - dl
            ab[1, -1] = C / dt + K - dr
            return R, ab, ql, qr, tl, tr

        for _it in range(40):
            R, J, ql, qr, tl, tr = calc(v)
            scale = max(1.0, np.linalg.norm(C / dt * (v - old)), abs(ql) + abs(qr))
            if np.linalg.norm(R) < 1e-9 * scale:
                break
            dv = solve_banded((1, 1), J, -R)
            for j in range(16):
                w = v + dv / 2**j
                if np.min(w) > 0 and np.linalg.norm(calc(w)[0]) < np.linalg.norm(R):
                    v = w
                    break
            else:
                raise ValueError("Thermal Newton line search failed")
        else:
            raise ValueError("Thermal iteration failed")
        residual = C * np.sum(v - old) - dt * (ql + qr)
        energy.append(residual)
        T = v
        history.append(
            {
                "time_s": t[i],
                "temperature_C": T - 273.15,
                "surface_temperature_C": [tl - 273.15, tr - 273.15],
                "net_heat_flux_W_m2": [ql, qr],
                "energy_balance_J_m2": residual,
                "mechanics": mech(T),
            }
        )
    return plain(
        {
            "cell_depth_m": x,
            "history": history,
            "max_abs_energy_balance_J_m2": max(abs(np.array(energy))),
            "scope": "1D constant thermal-property transient heat transfer with convection and radiation, user-supplied gas history and elastic E/strength/thermal expansion curves. Section strain compatibility with optional axial/curvature restraint. No standard fire rating, spalling, plastic redistribution or buckling.",
        }
    )
