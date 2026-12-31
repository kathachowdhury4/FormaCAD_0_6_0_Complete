"""Exact ramp integration of a small-strain isotropic generalized Maxwell solid."""

import numpy as np
from .core import require, number, vector


def maxwell_history(bulk_pa, equilibrium_shear_pa, branches, times_s, strain_history):
    """Engineering shear Voigt ordering xx yy zz xy yz zx; linear ramps from zero."""
    K = number(bulk_pa, "bulk modulus", 1e-6, 1e14)
    G = number(equilibrium_shear_pa, "equilibrium shear", 0, 1e14)
    require(1 <= len(branches) <= 50 and 1 <= len(times_s) == len(strain_history) <= 5000, "Maxwell input budget")
    times = np.array([number(t, "time", 0, 1e12) for t in times_s])
    require(times[0] > 0 and np.all(np.diff(times) > 0), "Times must be strictly increasing from zero")
    props = [
        (number(b["shear_pa"], "branch shear", 1e-6, 1e14), number(b["relaxation_s"], "relaxation time", 1e-12, 1e12))
        for b in branches
    ]
    q = np.zeros((len(props), 3, 3))
    prev = np.zeros((3, 3))
    last = 0.0
    rows = []

    def tensor(v):
        a, b, c, d, e, f = vector(v, 6, "strain", -1, 1)
        return np.array([[a, d / 2, f / 2], [d / 2, b, e / 2], [f / 2, e / 2, c]])

    for t, v in zip(times, strain_history):
        eps = tensor(v)
        dev = eps - np.trace(eps) * np.eye(3) / 3
        old = prev - np.trace(prev) * np.eye(3) / 3
        dt = t - last
        for i, (g, tau) in enumerate(props):
            r = dt / tau
            decay = np.exp(-r)
            factor = -np.expm1(-r) / r
            q[i] = decay * q[i] + 2 * g * factor * (dev - old)
        stress = K * np.trace(eps) * np.eye(3) + 2 * G * dev + q.sum(0)
        energy = (
            0.5 * K * np.trace(eps) ** 2
            + G * np.sum(dev * dev)
            + sum(np.sum(qi * qi) / (4 * g) for qi, (g, _) in zip(q, props))
        )
        rows.append(
            {"time_s": float(t), "stress_pa": stress, "branch_stress_pa": q.copy(), "stored_energy_J_m3": float(energy)}
        )
        prev = eps
        last = t
    return {
        "history": rows,
        "instantaneous_shear_pa": G + sum(g for g, _ in props),
        "scope": "linear isotropic deviatoric Maxwell branches, elastic bulk, exact piecewise-linear strain history; no finite strain or temperature shift",
        "release_authorized": False,
    }
