"""Explicit parameter linear viscoelasticity and age-dependent material workflows.
No built-in concrete design standard or licensed empirical database."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, vector, items
from kernels.structures.engine import plain


def kelvin_creep(
    times: "_sl_typing.Any",
    stress_increments: "_sl_typing.Any",
    E0: "float | int",
    terms: "_sl_typing.Any",
    shrinkage: "_sl_typing.Any" = None,
    age_modulus: "_sl_typing.Any" = None,
) -> "_sl_typing.Any":
    """Boltzmann superposition in discrete stress increments, Kelvin chain."""
    T = np.array(vector(times, len(times), "time", 0, 1e15))
    require(2 <= len(T) <= 5000 and np.all(np.diff(T) > 0), "Increasing time")
    ds = np.array(vector(stress_increments, len(T), "stress increments", -1e12, 1e12))
    E = num(E0, "instantaneous modulus", 1e3, 1e13)
    chains = [
        (num(r["E"], "Kelvin E", 1e3, 1e13), num(r["tau"], "retardation time", 1e-9, 1e15))
        for r in items(terms, "terms", 100)
    ]
    age = (
        np.full(len(T), E)
        if age_modulus is None
        else np.array(vector(age_modulus, len(T), "age-specific instantaneous modulus", 1e3, 1e13))
    )
    sh = (
        np.zeros(len(T))
        if shrinkage is None
        else np.array(vector(shrinkage, len(T), "supplied shrinkage strain", -0.1, 0.1))
    )
    instant = 0.0
    states = np.zeros(len(chains))
    stress = 0.0
    out = []
    for i, t in enumerate(T):
        dt = 0 if i == 0 else t - T[i - 1]
        for j, (e, tau) in enumerate(chains):
            ex = np.exp(-dt / tau)
            states[j] = states[j] * ex + stress / e * (1 - ex)
        stress += ds[i]
        instant += ds[i] / age[i]
        out.append(
            {
                "time_s": t,
                "stress_pa": stress,
                "instantaneous_strain": instant,
                "creep_strain": states.sum(),
                "shrinkage_strain": sh[i],
                "total_strain": instant + states.sum() + sh[i],
            }
        )
    return plain(
        {
            "history": out,
            "scope": "Linear Kelvin-chain creep with stress increments, spring age values supplied at loading and explicit shrinkage. Not code-specific concrete creep.",
        }
    )


def restrained_shrinkage(
    length: "float | int",
    area: "float | int",
    E: "float | int",
    shrinkage: "float | int",
    restraint_stiffness: "float | int",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    L = num(length, "length", 1e-8, 1e5)
    A = num(area, "area", 1e-12, 1e6)
    E = num(E, "E", 1e3, 1e13)
    s = num(shrinkage, "free strain", -0.1, 0.1)
    k = num(restraint_stiffness, "end restraint N/m", 0, 1e16)
    bar = E * A / L
    u = bar * s * L / (bar + k)
    N = E * A * (u / L - s)
    return {
        "free_shortening_m": s * L,
        "actual_displacement_m": u,
        "axial_force_N": N,
        "stress_pa": N / A,
        "support_reaction_N": -k * u,
        "scope": "Elastic axial member with one end fixed and linear end restraint; prescribed free shrinkage, no cracking or creep redistribution",
    }


def maturity_curve(
    times: "_sl_typing.Any",
    temperature: "_sl_typing.Any",
    datum_temperature: "float | int",
    reference_age: "float | int",
    reference_modulus: "float | int",
    exponent: "float | int",
) -> "_sl_typing.Any":
    t = np.array(vector(times, len(times), "time", 0, 1e15))
    require(2 <= len(t) <= 10000 and np.all(np.diff(t) > 0), "Time order")
    T = np.array(vector(temperature, len(t), "temperature", -273.15, 1000))
    d = num(datum_temperature, "datum", -273.15, 1000)
    ref = num(reference_age, "reference equivalent maturity K*s", 1e-8, 1e15)
    E = num(reference_modulus, "reference modulus", 1, 1e13)
    p = num(exponent, "user-fitted exponent", 0, 5)
    v = np.maximum(T - d, 0)
    m = np.r_[0, np.cumsum((v[1:] + v[:-1]) * np.diff(t) / 2)]
    mod = E * (m / ref) ** p
    return plain(
        {
            "maturity_K_s": m,
            "modulus_pa": mod,
            "scope": "Nurse-Saul-type maturity integral and supplied power-law fit; calibration and strength correlation not provided",
        }
    )
