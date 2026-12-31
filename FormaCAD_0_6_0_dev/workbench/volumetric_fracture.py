"""Bounded 3D displacement-controlled AT2 fracture with scalar irreversible damage."""

import numpy as np
from scipy.optimize import minimize
from .core import require, number, integer, vector
from .fea import mesh_tets, _material, _ids, _fixed, _solve


def phase_field_3d(
    nodes,
    elements,
    E_pa,
    nu,
    fracture_energy_j_m2,
    length_scale_m,
    fixed,
    initial_damage=None,
    steps=4,
    alternations=80,
    tolerance=1e-7,
):
    require(len(nodes) <= 100 and len(elements) <= 300, "3D fracture mesh budget")
    x, tets = mesh_tets(nodes, elements)
    n = len(x)
    D, _, _ = _material(E_pa, nu)
    G = number(fracture_energy_j_m2, "fracture energy", 1e-8, 1e10)
    ell = number(length_scale_m, "length scale", 1e-8, 1e3)
    count = integer(steps, "load steps", 1, 100)
    limit = integer(alternations, "iterations", 1, 200)
    tol = number(tolerance, "tolerance", 1e-10, 1e-3)
    require(count * limit * len(tets) <= 400000, "Fracture work budget")
    bc = _fixed(fixed, n, 3)
    d = np.zeros(n) if initial_damage is None else np.array(vector(initial_damage, n, "damage", 0, 1))
    rows = [
        (
            t,
            _ids(t),
            t.volume / 20 * (np.ones((4, 4)) + np.eye(4)),
            t.volume * t.gradient @ t.gradient.T,
            t.volume * t.B.T @ D @ t.B,
        )
        for t in tets
    ]

    def stiffness(z):
        K = np.zeros((3 * n, 3 * n))
        for t, ix, M, Q, Ke in rows:
            a = 1 - z[t.nodes]
            K[np.ix_(ix, ix)] += Ke * (a @ M @ a / t.volume + 1e-6)
        return K

    def damage_system(u):
        H = np.zeros((n, n))
        b = np.zeros(n)
        for t, ix, M, Q, Ke in rows:
            psi = 0.5 * u[ix] @ Ke @ u[ix] / t.volume
            H[np.ix_(t.nodes, t.nodes)] += (2 * psi + G / ell) * M + G * ell * Q
            b[t.nodes] += 2 * psi * M @ np.ones(4)
        return H, b

    history = []
    for step in range(1, count + 1):
        factor = step / count
        lower = d.copy()
        trial = d.copy()
        converged = False
        for iteration in range(1, limit + 1):
            K = stiffness(trial)
            u, _, free = _solve(K, np.zeros(3 * n), {i: v * factor for i, v in bc.items()})
            H, b = damage_system(u)
            scale = max(1e-30, np.max(abs(H)), np.max(abs(b)))
            fit = minimize(
                lambda z: (0.5 * z @ H @ z - b @ z) / scale,
                trial,
                jac=lambda z: (H @ z - b) / scale,
                bounds=list(zip(lower, np.ones(n))),
                method="L-BFGS-B",
                options={"gtol": tol * 0.01, "ftol": 1e-15, "maxiter": 500},
            )
            z = np.clip(fit.x, lower, 1)
            delta = np.max(abs(z - trial))
            trial = z
            K = stiffness(z)
            r = K @ u
            eq = np.linalg.norm(r[free]) / max(1.0, np.linalg.norm(r))
            pg = np.max(abs(z - np.clip(z - (H @ z - b) / scale, lower, 1)))
            if max(delta, eq, pg) <= tol:
                converged = True
                break
        if not converged:
            break
        d = trial.copy()
        fracture = sum(
            0.5 * G * (d[t.nodes] @ M @ d[t.nodes] / ell + ell * d[t.nodes] @ Q @ d[t.nodes])
            for t, ix, M, Q, Ke in rows
        )
        history.append(
            {
                "load_factor": factor,
                "displacement_m": u.reshape(-1, 3),
                "damage": d.copy(),
                "reaction_N": r.reshape(-1, 3),
                "elastic_energy_J": float(0.5 * u @ K @ u),
                "fracture_energy_J": float(fracture),
                "equilibrium_residual": float(eq),
                "projected_damage_residual": float(pg),
                "iterations": iteration,
            }
        )
    return {
        "converged": len(history) == count,
        "history": history,
        "scope": "3D small-strain tet4 AT2 full elastic energy degradation; no tension/compression split, crack contact or mesh qualification",
        "release_authorized": False,
    }
