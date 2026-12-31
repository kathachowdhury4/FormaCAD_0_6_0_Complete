"""Total-Lagrangian truss/membrane/tet St Venant-Kirchhoff equilibrium.

Shared nodal translations couple the element families. Membranes lack bending,
bars lack rotations. StVK is objective but not a general large-strain material,
and may lose ellipticity in compression. Convergence is not certification.
"""

from __future__ import annotations
import numpy as np
from .core import require, number, integer, vector


def _constitutive(F, lam, mu):
    strain = (F.T @ F - np.eye(F.shape[1])) * 0.5
    S = lam * np.trace(strain) * np.eye(F.shape[1]) + 2 * mu * strain
    return F @ S, S, float(0.5 * lam * np.trace(strain) ** 2 + mu * np.sum(strain * strain))


def _element(F, g, lam, mu, weight):
    P, S, W = _constitutive(F, lam, mu)
    v = g @ F.T
    FF = F @ F.T
    count = len(g)
    K = np.zeros((3 * count, 3 * count))
    for a, ga in enumerate(g):
        for b, gb in enumerate(g):
            K[3 * a : 3 * a + 3, 3 * b : 3 * b + 3] = weight * (
                (ga @ S @ gb) * np.eye(3) + lam * np.outer(v[a], v[b]) + mu * ((ga @ gb) * FF + np.outer(v[b], v[a]))
            )
    return (weight * (g @ P.T)).ravel(), K, weight * W, S


def mixed_finite_strain(nodes, elements, fixed, loads, steps=10, residual_tolerance=1e-8, max_iterations=30):
    require(isinstance(nodes, list) and 2 <= len(nodes) <= 60, "Node budget")
    X = np.array([vector(x, 3, "reference position", -1e4, 1e4) for x in nodes])
    n = len(X)
    nd = 3 * n
    require(isinstance(elements, list) and 1 <= len(elements) <= 200, "Element count")
    data = []
    used = set()
    keys = set()
    for e in elements:
        kind = e["kind"]
        require(kind in ("bar", "membrane", "tet"), "Element family")
        d = {"bar": 1, "membrane": 2, "tet": 3}[kind]
        require(len(e["nodes"]) == d + 1, "Connectivity count")
        ids = [integer(i, "node index", 0, n - 1) for i in e["nodes"]]
        key = (kind, tuple(sorted(ids)))
        require(len(set(ids)) == d + 1 and key not in keys, "Duplicate/degenerate element")
        keys.add(key)
        used.update(ids)
        p = X[ids]
        D = (p[1:] - p[0]).T
        _, sv, _ = np.linalg.svd(D, full_matrices=False)
        require(sv[-1] > max(1e-10, sv[0] * 1e-9), "Degenerate reference element")
        # Thin QR basis gives local reference coordinates for lower-dimensional elements.
        # For tets use world basis so det F has the physical orientation.
        basis = np.eye(3) if d == 3 else np.linalg.qr(D, mode="reduced")[0]
        local = (p - p[0]) @ basis
        grad = np.linalg.inv(np.column_stack((np.ones(d + 1), local)))[1:, :].T
        measure = float(np.prod(sv)) / float((1, 1, 2, 6)[d])
        E = number(e["E_pa"], "Young modulus", 1, 1e13)
        if d == 1:
            lam = E
            mu = 0.0
            measure *= number(e["area_m2"], "bar area", 1e-12, 1e4)
        else:
            nu = number(e["nu"], "Poisson ratio", -0.49, 0.49)
            mu = E / (2 * (1 + nu))
            if d == 2:
                lam = E * nu / (1 - nu * nu)
                measure *= number(e["thickness_m"], "membrane thickness", 1e-8, 1e3)
            else:
                lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        ix = np.array([3 * i + j for i in ids for j in range(3)])
        data.append((kind, ids, ix, grad, lam, mu, measure))
    require(len(used) == n, "Unused nodes")
    require(
        isinstance(fixed, list) and 1 <= len(fixed) <= nd and isinstance(loads, list) and len(loads) <= 2 * nd,
        "Constraint/load count",
    )
    prescribed = {}
    for r in fixed:
        i = 3 * integer(r["node"], "fixed node", 0, n - 1) + integer(r["component"], "component", 0, 2)
        v = number(r.get("value", 0), "displacement", -1e3, 1e3)
        require(i not in prescribed or prescribed[i] == v, "Conflicting constraints")
        prescribed[i] = v
    locked = np.array(sorted(prescribed))
    free = np.setdiff1d(np.arange(nd), locked)
    target = np.zeros(nd)
    target[locked] = [prescribed[i] for i in locked]
    force = np.zeros(nd)
    for r in loads:
        i = integer(r["node"], "load node", 0, n - 1)
        force[3 * i : 3 * i + 3] += vector(r["force_N"], 3, "nodal force", -1e15, 1e15)
    count = integer(steps, "load steps", 1, 100)
    limit = integer(max_iterations, "Newton iterations", 2, 80)
    tol = number(residual_tolerance, "relative residual tolerance", 1e-12, 1e-4)
    require(count * limit * len(data) <= 400000, "Nonlinear element work budget")

    def state(u):
        Y = X + u.reshape(n, 3)
        K = np.zeros((nd, nd))
        internal = np.zeros(nd)
        energy = 0.0
        rows = []
        for kind, ids, ix, g, lam, mu, w in data:
            F = (Y[ids] - Y[ids][0]).T @ g
            s = np.linalg.svd(F, compute_uv=False)
            if s[-1] < 1e-5 or (kind == "tet" and np.linalg.det(F) <= 1e-8):
                raise FloatingPointError("Collapsed or inverted element")
            f, k, W, S = _element(F, g, lam, mu, w)
            internal[ix] += f
            K[np.ix_(ix, ix)] += k
            energy += W
            rows.append(
                {
                    "kind": kind,
                    "nodes": ids,
                    "deformation_gradient": F,
                    "principal_stretches": s,
                    "second_piola_stress_pa": S,
                    "strain_energy_J": W,
                }
            )
        return internal, K, energy, rows

    u = np.zeros(nd)
    history = []
    level = 0.0
    h = 1 / count
    attempts = 0
    max_attempts = 4 * count + 20
    while level < 1 - 1e-12 and attempts < max_attempts:
        attempts += 1
        nxt = min(1.0, level + h)
        trial = u.copy()
        trial[locked] = nxt * target[locked]
        ok = False
        for iteration in range(1, limit + 1):
            try:
                internal, K, energy, rows = state(trial)
            except FloatingPointError:
                break
            residual = internal - nxt * force
            r = residual[free]
            scale = max(1.0, float(np.linalg.norm(internal)), float(np.linalg.norm(nxt * force)))
            if np.linalg.norm(r) <= tol * scale:
                ok = True
                break
            M = K[np.ix_(free, free)]
            try:
                delta = np.linalg.solve(M, -r)
            except np.linalg.LinAlgError:
                break
            error = np.linalg.norm(r)
            for ls in range(12):
                candidate = trial.copy()
                candidate[free] += delta * 0.5**ls
                try:
                    new_internal, _, _, _ = state(candidate)
                except FloatingPointError:
                    continue
                if np.linalg.norm((new_internal - nxt * force)[free]) < error:
                    trial = candidate
                    break
            else:
                break
        if not ok:
            h *= 0.5
            if h < 1e-6:
                break
            continue
        u = trial
        level = nxt
        history.append(
            {
                "load_factor": level,
                "displacement_m": u.reshape(n, 3).copy(),
                "reaction_N": residual.reshape(n, 3),
                "scaled_equilibrium_residual": float(np.linalg.norm(r) / scale),
                "strain_energy_J": energy,
                "iterations": iteration,
                "element_results": rows,
            }
        )
        if iteration <= 5:
            h = min(1 / count, 1.5 * h)
    return {
        "converged": level >= 1 - 1e-12,
        "achieved_load_factor": level,
        "history": history,
        "attempts": attempts,
        "scope": "objective total-Lagrangian StVK axial bars, membranes and tetrahedra with common translations; no bending shells, finite-strain plasticity or unrestricted compression/instability",
        "release_authorized": False,
    }
