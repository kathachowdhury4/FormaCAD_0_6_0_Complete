"""Two-dimensional anti-plane AT2 phase-field fracture with irreversible damage."""

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from .core import require, number, integer, vector


def antiplane_phase_field(
    nodes,
    elements,
    shear_modulus_pa,
    fracture_energy_j_m2,
    length_scale_m,
    fixed_displacement,
    initial_damage=None,
    steps=10,
    residual_stiffness=1e-6,
    alternations=60,
    tolerance=1e-7,
):
    """P1 triangular Galerkin anti-plane displacement and scalar damage.

    Unit out-of-plane thickness. Alternate minimization of
    ∫ .5 μ ((1-d)^2+k) |grad w|² + Gc/(2l) d² + Gc*l/2 |grad d|².
    Bounds d_old<=d<=1 yield irreversibility at converged load increments.
    """
    require(isinstance(nodes, list) and 3 <= len(nodes) <= 200, "Phase field node count")
    require(isinstance(elements, list) and 1 <= len(elements) <= 600, "Triangle count")
    X = np.array([vector(p, 2, "node m", -1e4, 1e4) for p in nodes])
    n = len(X)
    mu = number(shear_modulus_pa, "shear modulus", 1, 1e13)
    Gc = number(fracture_energy_j_m2, "fracture energy", 1e-8, 1e10)
    ell = number(length_scale_m, "regularization length", 1e-8, 1e3)
    kappa = number(residual_stiffness, "residual stiffness", 1e-10, 0.01)
    count = integer(steps, "load steps", 1, 100)
    limit = integer(alternations, "alternate iterations", 1, 200)
    tol = number(tolerance, "convergence tolerance", 1e-10, 1e-3)
    require(count * limit * len(elements) <= 400000, "Phase-field work budget")
    rows = []
    seen = set()
    used = set()
    for raw in elements:
        require(isinstance(raw, list) and len(raw) == 3, "Triangle connectivity")
        ix = np.array([integer(i, "node index", 0, n - 1) for i in raw])
        key = tuple(sorted(ix))
        require(len(set(ix)) == 3 and key not in seen, "Duplicate/degenerate triangle")
        seen.add(key)
        used.update(ix)
        P = X[ix]
        M = np.column_stack((np.ones(3), P - P[0]))
        A = abs(np.linalg.det(M)) / 2
        require(A > 1e-16, "Degenerate triangle")
        g = np.linalg.inv(M)[1:, :].T
        mass = A / 12 * (np.ones((3, 3)) + np.eye(3))
        grad = A * g @ g.T
        rows.append((ix, A, g, mass, grad))
    require(len(used) == n, "Unused phase-field nodes")
    require(isinstance(fixed_displacement, list) and 1 <= len(fixed_displacement) <= n, "Dirichlet count")
    bc = {}
    for r in fixed_displacement:
        i = integer(r["node"], "fixed node", 0, n - 1)
        u = number(r["value_m"], "prescribed anti-plane displacement", -1e3, 1e3)
        require(i not in bc or bc[i] == u, "Conflicting boundary")
        bc[i] = u
    locked = np.array(sorted(bc))
    free = np.setdiff1d(np.arange(n), locked)
    target = np.zeros(n)
    target[locked] = [bc[i] for i in locked]
    d = np.zeros(n) if initial_damage is None else np.array(vector(initial_damage, n, "initial damage", 0, 1))
    w = np.zeros(n)
    history = []
    achieved = 0.0

    def elastic_system(damage):
        K = np.zeros((n, n))
        for ix, A, g, M, Q in rows:
            a = 1 - damage[ix]
            degraded = float(a @ M @ a) + kappa * A
            K[np.ix_(ix, ix)] += mu * degraded * g @ g.T
        return K

    def damage_system(w):
        H = np.zeros((n, n))
        b = np.zeros(n)
        for ix, A, g, M, Q in rows:
            psi = 0.5 * mu * float(np.linalg.norm(g.T @ w[ix]) ** 2)
            H[np.ix_(ix, ix)] += (2 * psi + Gc / ell) * M + Gc * ell * Q
            b[ix] += 2 * psi * M @ np.ones(3)
        return H, b

    for step in range(1, count + 1):
        load = step / count
        lower = d.copy()
        trial_d = d.copy()
        trial_w = w.copy()
        trial_w[locked] = load * target[locked]
        ok = False
        for iteration in range(1, limit + 1):
            K = elastic_system(trial_d)
            if len(free):
                try:
                    trial_w[free] = np.linalg.solve(K[np.ix_(free, free)], -K[np.ix_(free, locked)] @ trial_w[locked])
                except np.linalg.LinAlgError:
                    break
            H, b = damage_system(trial_w)
            scale = max(1.0, float(np.max(abs(H))), float(np.max(abs(b))))
            fit = minimize(
                lambda z: (0.5 * z @ H @ z - b @ z) / scale,
                trial_d,
                jac=lambda z: (H @ z - b) / scale,
                bounds=list(zip(lower, np.ones(n))),
                method="L-BFGS-B",
                options={"gtol": tol * 0.01, "ftol": 1e-15, "maxiter": 500},
            )
            new = np.clip(fit.x, lower, 1)
            change = float(np.max(abs(new - trial_d)))
            trial_d = new
            K = elastic_system(trial_d)
            r = K @ trial_w
            elastic_res = float(np.linalg.norm(r[free], ord=2)) / max(1.0, float(np.linalg.norm(r)))
            grad = (H @ trial_d - b) / scale
            projected = float(np.max(abs(trial_d - np.clip(trial_d - grad, lower, 1))))
            if change <= tol and elastic_res <= tol and projected <= tol:
                ok = True
                break
        if not ok:
            break
        w = trial_w.copy()
        d = trial_d.copy()
        achieved = load
        fracture = 0.0
        for ix, A, g, M, Q in rows:
            fracture += 0.5 * Gc * (d[ix] @ M @ d[ix] / ell + ell * d[ix] @ Q @ d[ix])
        history.append(
            {
                "load_factor": load,
                "displacement_m": w.copy(),
                "damage": d.copy(),
                "max_damage": float(max(d)),
                "elastic_energy_J_per_m": float(0.5 * w @ K @ w),
                "fracture_energy_J_per_m": float(fracture),
                "normalized_equilibrium_residual": elastic_res,
                "projected_damage_residual": projected,
                "iterations": iteration,
            }
        )
    return {
        "converged": achieved == 1.0,
        "achieved_load_factor": achieved,
        "history": history,
        "scope": "2D anti-plane mode-III AT2 phase-field with irreversible bounded damage; no 3D crack-front, tensile/compressive split or material qualification",
        "release_authorized": False,
    }
