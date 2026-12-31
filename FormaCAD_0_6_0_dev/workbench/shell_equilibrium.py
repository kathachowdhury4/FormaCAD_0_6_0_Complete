"""Bounded nonlinear faceted shell equilibrium: plane-stress membrane plus hinges."""

import numpy as np
from scipy.optimize import minimize
from .core import require, number, integer, vector, InputError
from .fea import _fixed
from .curved_shell import shell_hinge_energy


def faceted_shell_equilibrium(nodes, triangles, E_pa, nu, thickness_m, fixed, loads=None, steps=3, tolerance=1e-6):
    require(4 <= len(nodes) <= 60 and 2 <= len(triangles) <= 100, "Faceted shell budget")
    X = np.array([vector(p, 3, "node m", -1e4, 1e4) for p in nodes])
    n = len(X)
    E = number(E_pa, "Young modulus", 1, 1e13)
    v = number(nu, "Poisson ratio", -0.49, 0.49)
    h = number(thickness_m, "thickness", 1e-8, 1e3)
    tol = number(tolerance, "tolerance", 1e-9, 1e-3)
    count = integer(steps, "steps", 1, 30)
    bc = _fixed(fixed, n, 3)
    locked = np.array(sorted(bc))
    free = np.setdiff1d(np.arange(3 * n), locked)
    require(count * len(triangles) * max(1, len(free)) <= 20000, "Shell work budget")
    mu = E / (2 * (1 + v))
    lam = E * v / (1 - v * v)
    bend = E * h**3 / (12 * (1 - v * v))
    faces = []
    for raw in triangles:
        require(len(raw) == 3, "Triangle size")
        ids = np.array([integer(i, "node", 0, n - 1) for i in raw])
        p = X[ids]
        edge = p[1] - p[0]
        L = np.linalg.norm(edge)
        require(L > 1e-12, "Zero edge")
        e = edge / L
        b = p[2] - p[0]
        z = b - e * (e @ b)
        alt = np.linalg.norm(z)
        require(alt > 1e-12, "Reference triangle area")
        mat = np.array([[1, 0, 0], [1, L, 0], [1, e @ b, alt]])
        g = np.linalg.inv(mat)[1:, :].T
        faces.append((ids, L * alt / 2, g))
    shell_hinge_energy(nodes, nodes, triangles, bend)
    external = np.zeros((n, 3))
    for row in loads or []:
        external[integer(row["node"], "load node", 0, n - 1)] += vector(row["force_N"], 3, "force N", -1e12, 1e12)
    length = max(np.ptp(X, axis=0))
    rigid = np.zeros((3 * n, 6))
    for i, p in enumerate((X - X.mean(0)) / length):
        a, b, c = p
        rigid[3 * i : 3 * i + 3, :3] = np.eye(3)
        rigid[3 * i : 3 * i + 3, 3:] = [[0, c, -b], [-c, 0, a], [b, -a, 0]]
    require(np.linalg.matrix_rank(rigid[locked]) == 6, "Insufficient rigid-motion constraints")
    u = np.zeros(3 * n)
    history = []

    def internal(z):
        x = X + z.reshape(n, 3)
        energy = 0.0
        grad = np.zeros_like(x)
        for ids, A, g in faces:
            F = x[ids].T @ g
            strain = (F.T @ F - np.eye(2)) / 2
            S = lam * np.trace(strain) * np.eye(2) + 2 * mu * strain
            energy += h * A * (0.5 * lam * np.trace(strain) ** 2 + mu * np.sum(strain * strain))
            grad[ids] += h * A * g @ (F @ S).T
        hinge = shell_hinge_energy(nodes, x.tolist(), triangles, bend)
        return energy + hinge["energy_J"], (grad - hinge["nodal_force_N"]).ravel(), energy, hinge["energy_J"]

    for step in range(1, count + 1):
        factor = step / count
        trial = u.copy()
        trial[locked] = [factor * bc[i] for i in locked]
        f = factor * external.ravel()
        scale = max(1e-12, np.linalg.norm(f), E * h * length)

        def obj(y):
            z = trial.copy()
            z[free] = y
            en, g, _, _ = internal(z)
            return (en - f @ z) / (scale * length), (g - f)[free] / (scale * length)

        try:
            if len(free):
                result = minimize(
                    obj,
                    trial[free],
                    jac=True,
                    method="L-BFGS-B",
                    options={"maxiter": 300, "ftol": 1e-15, "gtol": tol * 1e-3 / max(length, 1e-12), "maxls": 40},
                )
                trial[free] = result.x
            en, g, mem, hinge = internal(trial)
        except (InputError, np.linalg.LinAlgError):
            break
        r = g - f
        res = np.linalg.norm(r[free]) / max(1.0, np.linalg.norm(g), np.linalg.norm(f))
        if res > tol:
            break
        u = trial.copy()
        history.append(
            {
                "load_factor": factor,
                "displacement_m": u.reshape(n, 3),
                "reaction_N": r.reshape(n, 3),
                "membrane_energy_J": float(mem),
                "hinge_energy_J": float(hinge),
                "normalized_residual": float(res),
            }
        )
    return {
        "converged": len(history) == count,
        "history": history,
        "scope": "quasistatic StVK plane-stress triangular membrane plus constant discrete dihedral stiffness; no general shell constitutive integration, self-contact or postbuckling guarantee",
        "release_authorized": False,
    }
