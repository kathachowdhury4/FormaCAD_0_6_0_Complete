"""Incremental finite-deformation tet4 equilibrium with committed Hencky J2 state."""

import numpy as np
from .core import require, number, integer, vector
from .fea import mesh_tets, _fixed, _ids


def plastic_tetrahedra(nodes, elements, E_pa, nu, yield_pa, hardening_pa, fixed, loads=None, steps=5, tolerance=1e-7):
    require(len(nodes) <= 40 and len(elements) <= 100, "Plastic FEM mesh budget")
    x, tets = mesh_tets(nodes, elements)
    n = len(x)
    E = number(E_pa, "Young modulus", 1, 1e13)
    v = number(nu, "Poisson ratio", -0.49, 0.49)
    y = number(yield_pa, "yield", 1, 1e12)
    H = number(hardening_pa, "hardening", 0, 1e13)
    mu = E / (2 * (1 + v))
    bulk = E / (3 * (1 - 2 * v))
    count = integer(steps, "steps", 1, 100)
    tol = number(tolerance, "tolerance", 1e-10, 1e-3)
    bc = _fixed(fixed, n, 3)
    locked = np.array(sorted(bc))
    free = np.setdiff1d(np.arange(3 * n), locked)
    require(count * max(1, len(free)) * len(tets) <= 100000, "Plastic FEM work budget")
    external = np.zeros(3 * n)
    for r in loads or []:
        i = integer(r["node"], "load node", 0, n - 1)
        external[3 * i : 3 * i + 3] += vector(r["force_N"], 3, "nodal force", -1e15, 1e15)
    state = [(np.eye(3), np.eye(3), 0.0) for t in tets]
    u = np.zeros(3 * n)
    history = []
    length = max(np.ptp(x, axis=0))
    eps = 1e-7 * length

    def assemble(a, old):
        internal = np.zeros(3 * n)
        new = []
        stress = []
        for t, (F0, be0, ep) in zip(tets, old):
            F = np.eye(3) + a[_ids(t)].reshape(4, 3).T @ t.gradient
            J = np.linalg.det(F)
            if J <= 1e-8 or np.linalg.cond(F) > 1e6:
                raise ValueError("Inadmissible deformation")
            f = np.linalg.solve(F0.T, F.T).T
            tr = f @ be0 @ f.T
            eig, Q = np.linalg.eigh((tr + tr.T) / 2)
            if min(eig) <= 1e-14:
                raise ValueError("Inadmissible elastic stretch")
            log = 0.5 * np.log(eig)
            mean = log.mean()
            dev = log - mean
            q = np.sqrt(1.5 * np.sum((2 * mu * dev) ** 2))
            dg = max(0.0, (q - y - H * ep) / (3 * mu + H))
            if dg:
                dev *= max(0.0, 1 - 3 * mu * dg / q)
            be = (Q * np.exp(2 * (mean + dev))) @ Q.T
            tau = (Q * (3 * bulk * mean + 2 * mu * dev)) @ Q.T
            P = np.linalg.solve(F, tau.T).T
            internal[_ids(t)] += (t.volume * t.gradient @ P.T).ravel()
            new.append((F, be, ep + dg))
            stress.append(tau / J)
        return internal, new, stress

    for step in range(1, count + 1):
        fac = step / count
        a = u.copy()
        a[locked] = [fac * bc[i] for i in locked]
        f = fac * external
        ok = False
        for iteration in range(1, 41):
            try:
                internal, new, stress = assemble(a, state)
            except (ValueError, np.linalg.LinAlgError):
                break
            r = internal - f
            norm = np.linalg.norm(r[free])
            scale = max(1.0, np.linalg.norm(internal), np.linalg.norm(f))
            if norm <= tol * scale:
                ok = True
                break
            J = np.empty((len(free), len(free)))
            try:
                for j, i in enumerate(free):
                    aa = a.copy()
                    aa[i] += eps
                    J[:, j] = (assemble(aa, state)[0][free] - internal[free]) / eps
                delta = np.linalg.solve(J, -r[free])
            except (ValueError, np.linalg.LinAlgError):
                break
            accepted = False
            for alpha in 2.0 ** (-np.arange(13)):
                aa = a.copy()
                aa[free] += alpha * delta
                try:
                    rr = assemble(aa, state)[0][free] - f[free]
                except (ValueError, np.linalg.LinAlgError):
                    continue
                if np.linalg.norm(rr) < norm:
                    a = aa
                    accepted = True
                    break
            if not accepted:
                break
        if not ok:
            break
        state = new
        u = a.copy()
        history.append(
            {
                "load_factor": fac,
                "displacement_m": u.reshape(n, 3),
                "reaction_N": r.reshape(n, 3),
                "cauchy_stress_pa": stress,
                "equivalent_plastic_strain": [s[2] for s in state],
                "minimum_J": float(min(np.linalg.det(s[0]) for s in state)),
                "normalized_residual": float(norm / scale),
                "iterations": iteration,
            }
        )
    return {
        "converged": len(history) == count,
        "history": history,
        "scope": "quasistatic displacement tet4 Hencky J2 with numerical tangent and line search; no consistent tangent, locking remedy or general dynamics",
        "release_authorized": False,
    }
