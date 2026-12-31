"""Declared coefficient-variant semantics for the 800 family configurations.

The registry encodes a variant label (constant, linear, nonlinear,
temperature_dependent, stochastic) but no equation. This module is the single
place where this release *declares* what each label means. The declarations
are released as research definitions; the registry's reference_verified flag
stays false until a domain reviewer confirms them.

All laws are dimensionless multipliers g(...) applied to the family's base
transport coefficient: D = D0 * g.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("constant", "linear", "nonlinear", "temperature_dependent", "stochastic")

DEFINITIONS = {
    "constant": "D = D0",
    "linear": "D = D0 (1 + beta * xbar), xbar = mean spatial coordinate (linear heterogeneity)",
    "nonlinear": "D = D0 (1 + beta * u^2) (state-dependent, nonlinear PDE)",
    "temperature_dependent": "D = D0 exp(Ea (1 - 1/T)); T = u for thermal fields, "
    "T = 1 + 0.2 xbar (prescribed) otherwise",
    "stochastic": "D = D0 exp(sigma * xi(x)); xi = seeded smooth Gaussian random field "
    "(4 Fourier modes, unit variance), frozen per seed (random-coefficient PDE)",
}

DEFAULTS = {"beta": 0.5, "Ea": 1.0, "sigma": 0.3, "seed": 20251106}


def _xbar(X, dim):
    return X[:, :dim].mean(axis=1)


def random_field(X, dim, seed):
    rng = np.random.default_rng(seed)
    out = np.zeros(X.shape[0])
    for _ in range(4):
        k = rng.integers(1, 3, size=dim).astype(float)
        phase = rng.uniform(0, 2 * np.pi)
        amp = rng.normal()
        out += amp * np.cos(np.pi * (X[:, :dim] @ k) + phase)
    return out / 2.0


def multiplier(variant, u, X, dim, thermal, p=None):
    p = {**DEFAULTS, **(p or {})}
    if variant == "constant":
        return np.ones_like(u)
    if variant == "linear":
        return 1.0 + p["beta"] * _xbar(X, dim)
    if variant == "nonlinear":
        return 1.0 + p["beta"] * u * u
    if variant == "temperature_dependent":
        T = u if thermal else 1.0 + 0.2 * _xbar(X, dim)
        T = np.maximum(T, 1e-3)
        return np.exp(p["Ea"] * (1.0 - 1.0 / T))
    if variant == "stochastic":
        return np.exp(p["sigma"] * random_field(X, dim, int(p["seed"])))
    raise ValueError(f"unknown variant {variant}")
