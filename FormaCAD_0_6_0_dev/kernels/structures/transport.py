"""Coupled scalar diffusion, reaction and swelling. Conservative finite-volume
method on a 1D slab. Backward Euler and explicit nonlinear reaction Jacobian.
Physical constants and source data supplied by caller."""

import typing as _sl_typing

import numpy as np
from scipy.linalg import solve_banded
from kernels.structures.schema import require, num, integer, vector
from kernels.structures.engine import plain


def reaction_diffusion(
    length: "float | int",
    cells: "int",
    diffusivity: "float | int",
    initial: "float | int",
    boundaries: "_sl_typing.Any",
    dt: "float | int",
    steps: "int",
    decay: "float | int" = 0.0,
    reaction_rate: "float | int" = 0.0,
    capacity: "float | int" = 1.0,
    swelling_coeff: "float | int" = 0.0,
    elastic_modulus: "float | int" = None,
    restrained: "bool" = False,
) -> "_sl_typing.Any":
    L = num(length, "slab thickness", 1e-8, 1e5)
    n = integer(cells, "control volumes", 3, 3000)
    D = num(diffusivity, "diffusivity", 1e-20, 1e5)
    dx = L / n
    dt = num(dt, "dt", 1e-8, 1e12)
    nt = integer(steps, "steps", 1, 5000)
    require(n * nt <= 2e6, "History bound")
    k = num(decay, "first order reaction rate", 0, 1e12)
    r = num(reaction_rate, "second order rate", 0, 1e12)
    cap = num(capacity, "storage coefficient", 1e-12, 1e12)
    beta = num(swelling_coeff, "linear swelling coefficient", -100, 100)
    C = (
        np.full(n, num(initial, "initial", 0, 1e12))
        if type(initial) in (int, float)
        else np.array(vector(initial, n, "initial", 0, 1e12))
    )
    require(len(boundaries) == 2, "Two boundaries")
    # Flux positive into slab. Conductance at boundary half-cell for prescribed value.
    typ = []
    vals = []
    for b in boundaries:
        require(b["type"] in ("dirichlet", "flux"), "Boundary type")
        typ.append(b["type"])
        vals.append(num(b["value"], "boundary value", 0 if b["type"] == "dirichlet" else -1e12, 1e12))

    def diff(c: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        flux = D * (c[:-1] - c[1:]) / dx
        left = 2 * D / dx * (vals[0] - c[0]) if typ[0] == "dirichlet" else vals[0]
        right = 2 * D / dx * (vals[1] - c[-1]) if typ[1] == "dirichlet" else vals[1]
        a = np.r_[left, flux] - np.r_[flux, -right]
        return a, left, right

    history = [C.copy()]
    balance = []
    diag = np.full(n, 2 * D / dx)
    diag[0] = D / dx * (3 if typ[0] == "dirichlet" else 1)
    diag[-1] = D / dx * (3 if typ[1] == "dirichlet" else 1)
    for _step in range(nt):
        c = C.copy()
        for _it in range(50):
            q, l, h = diff(c)
            sink = dx * (k * c + r * c * c)
            res = cap * dx * (c - C) / dt - q + sink
            scale = max(1, np.linalg.norm(q), np.linalg.norm(sink), np.linalg.norm(cap * dx * C / dt))
            if np.linalg.norm(res) < 1e-10 * scale:
                break
            A = np.zeros((3, n))
            A[0, 1:] = A[2, :-1] = -D / dx
            A[1] = cap * dx / dt + diag + dx * (k + 2 * r * c)
            d = solve_banded((1, 1), A, -res)
            accepted = False
            for ls in range(20):
                z = c + d * 2.0 ** (-ls)
                if np.min(z) < -1e-14:
                    continue
                zz, _, _ = diff(z)
                R = cap * dx * (z - C) / dt - zz + dx * (k * z + r * z * z)
                if np.linalg.norm(R) < np.linalg.norm(res):
                    c = np.maximum(z, 0)
                    accepted = True
                    break
            require(accepted, "Transport nonlinear line search failed")
        else:
            raise ValueError("Reaction diffusion iteration failed")
        q, l, h = diff(c)
        reaction = dx * np.sum(k * c + r * c * c)
        mass_delta = cap * dx * np.sum(c - C)
        balance.append(mass_delta - dt * (l + h - reaction))
        C = c
        history.append(C.copy())
    C0 = history[0]
    e = beta * (C - C0)
    stress = None
    if elastic_modulus is not None:
        E = num(elastic_modulus, "elastic modulus", 1, 1e13)
        stress = -E * e if restrained else E * (np.mean(e) - e)
    return plain(
        {
            "x_m": (np.arange(n) + 0.5) * dx,
            "time_s": np.arange(nt + 1) * dt,
            "concentration_history": history,
            "mass_balance_absolute": balance,
            "final_eigenstrain": e,
            "restrained_stress_pa": stress,
            "scope": "1D finite-volume diffusion with first/second-order sinks, prescribed flux/value and linear swelling. Material calibration required; free case enforces uniform average axial strain only.",
        }
    )


def carbonation_depth(
    exposures: "_sl_typing.Any",
    coefficient: "float | int",
    initial_depth: "float | int" = 0.0,
    uncertainty_cv: "float | int" = 0.0,
    samples: "int" = 2000,
    seed: "int" = 72,
) -> "_sl_typing.Any":
    """Empirical square-root diffusion-front surrogate with exposure factors."""
    k = num(coefficient, "empirical coefficient m/s^0.5", 0, 10)
    x0 = num(initial_depth, "initial depth", 0, 100)
    cv = num(uncertainty_cv, "coefficient of variation", 0, 2)
    clock = 0.0
    rows = []
    for r in exposures:
        t = num(r["duration_s"], "duration", 0, 1e15)
        f = num(r["relative_factor"], "exposure multiplier", 0, 100)
        clock += t * f
        rows.append({"effective_time_s": clock, "depth_m": np.sqrt(x0 * x0 + k * k * clock)})
    n = integer(samples, "samples", 100, 100000)
    rng = np.random.default_rng(integer(seed, "seed", 0, 2**32 - 1))
    sig = np.sqrt(np.log(1 + cv * cv))
    ks = k * np.exp(rng.normal(-sig * sig / 2, sig, n))
    depth = np.sqrt(x0 * x0 + ks * ks * clock)
    return plain(
        {
            "history": rows,
            "final_quantiles_m": np.quantile(depth, [0.05, 0.5, 0.95]),
            "scope": "User-calibrated square-root empirical model, lognormal coefficient uncertainty; no concrete durability standard or service-life guarantee",
        }
    )


def phase_change(
    temperatures: "_sl_typing.Any",
    latent_heat: "float | int",
    solidus: "float | int",
    liquidus: "float | int",
    cp_solid: "float | int",
    cp_liquid: "float | int",
    E_solid: "float | int",
    E_liquid: "float | int",
) -> "_sl_typing.Any":
    T = np.array(vector(temperatures, len(temperatures), "temperature", -273.15, 1e5))
    require(1 <= len(T) <= 100000, "Temperature sample count")
    s = num(solidus, "solidus", -273.15, 1e5)
    l = num(liquidus, "liquidus", s, 1e5, True)
    L = num(latent_heat, "latent heat", 0, 1e12)
    a = num(cp_solid, "solid heat capacity", 1e-6, 1e8)
    b = num(cp_liquid, "liquid heat capacity", 1e-6, 1e8)
    Es = num(E_solid, "solid modulus", 1, 1e13)
    El = num(E_liquid, "liquid equivalent shear-free modulus approximation", 0, Es)
    f = np.clip((T - s) / (l - s), 0, 1)
    H = np.where(
        T < s,
        a * (T - s),
        np.where(
            T <= l,
            a * (T - s) + (b - a) * (T - s) ** 2 / (2 * (l - s)) + L * f,
            (a + b) * (l - s) / 2 + L + b * (T - l),
        ),
    )
    cp = np.where(T < s, a, np.where(T <= l, (1 - f) * a + f * b + L / (l - s), b))
    return plain(
        {
            "temperature": T,
            "liquid_fraction": f,
            "enthalpy_relative_J_kg": H,
            "apparent_heat_capacity": cp,
            "interpolated_modulus_pa": Es * (1 - f) + El * f,
            "scope": "Prescribed equilibrium linear phase fraction and enthalpy interpolation; no latent-heat hysteresis, metallurgical kinetics or validated structural fire model",
        }
    )
