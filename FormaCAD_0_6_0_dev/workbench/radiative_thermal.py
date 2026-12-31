"""Steady tetrahedral conduction with convection and nonlinear radiation boundaries."""

from collections import Counter
import numpy as np
from .core import require, number, integer
from .fea import mesh_tets, _sparse, _fixed

SIGMA = 5.670374419e-8


def radiative_thermal(nodes, elements, conductivity, faces, fixed=None, loads=None, initial_K=300.0, tolerance=1e-8):
    require(len(nodes) <= 500 and len(elements) <= 2000, "Thermal mesh budget")
    x, tets = mesh_tets(nodes, elements)
    n = len(x)
    k = number(conductivity, "conductivity", 1e-8, 1e8)
    tol = number(tolerance, "tolerance", 1e-11, 1e-3)
    initial = number(initial_K, "initial temperature", 1, 1e5)
    K = _sparse(((t.nodes, k * t.volume * t.gradient @ t.gradient.T) for t in tets), n).toarray()
    counts = Counter()
    for t in tets:
        for i in range(4):
            counts[tuple(sorted(np.delete(t.nodes, i)))] += 1
    require(all(v <= 2 for v in counts.values()), "Nonmanifold thermal mesh")
    require(len(faces) <= 4000, "Boundary face budget")
    h = np.zeros(n)
    rad = np.zeros(n)
    sink = np.zeros(n)
    seen = set()
    for face in faces:
        require(len(face["nodes"]) == 3, "Boundary face size")
        ids = tuple(sorted(integer(i, "boundary node", 0, n - 1) for i in face["nodes"]))
        require(counts[ids] == 1 and ids not in seen, "Boundary face absent, interior or duplicated")
        seen.add(ids)
        a, b, c = x[list(ids)]
        A = np.linalg.norm(np.cross(b - a, c - a)) / 2
        hc = number(face.get("h_W_m2K", 0), "convection coefficient", 0, 1e8)
        emiss = number(face.get("emissivity", 0), "emissivity", 0, 1)
        amb = number(face["ambient_K"], "ambient temperature", 1, 1e5)
        h[list(ids)] += A / 3 * hc
        rad[list(ids)] += A / 3 * emiss * SIGMA
        sink[list(ids)] += A / 3 * (hc * amb + emiss * SIGMA * amb**4)
    bc = _fixed(fixed, n, 1) if fixed else {}
    require(all(1 <= v <= 1e5 for v in bc.values()), "Fixed Kelvin temperatures must be positive")
    locked = np.array(sorted(bc), dtype=int)
    free = np.setdiff1d(np.arange(n), locked)
    Q = np.zeros(n)
    for r in loads or []:
        Q[integer(r["node"], "heat node", 0, n - 1)] += number(r["watts"], "heat load", -1e12, 1e12)
    # Every connected component needs a thermal anchor.
    graph = [set() for _ in x]
    for t in tets:
        for i in t.nodes:
            graph[i].update(t.nodes)
    unseen = set(range(n))
    while unseen:
        stack = [unseen.pop()]
        comp = set(stack)
        while stack:
            for j in graph[stack.pop()] & unseen:
                unseen.remove(j)
                comp.add(j)
                stack.append(j)
        require(any(i in bc or h[i] + rad[i] > 0 for i in comp), "Unanchored thermal component")
    T = np.full(n, initial)
    T[locked] = [bc[i] for i in locked]

    def residual(T):
        return K @ T + h * T + rad * T**4 - sink - Q

    scale = max(1.0, np.linalg.norm(Q), np.linalg.norm(sink), np.linalg.norm(K @ T))
    converged = False
    for iteration in range(1, 101):
        r = residual(T)
        norm = np.linalg.norm(r[free])
        if norm <= tol * scale:
            converged = True
            break
        J = K + np.diag(h + 4 * rad * T**3)
        try:
            d = np.linalg.solve(J[np.ix_(free, free)], -r[free])
        except np.linalg.LinAlgError:
            break
        accepted = False
        for alpha in 2.0 ** (-np.arange(24)):
            candidate = T.copy()
            candidate[free] += alpha * d
            if min(candidate) < 1 or max(candidate) > 1e5:
                continue
            if np.linalg.norm(residual(candidate)[free]) < norm:
                T = candidate
                accepted = True
                break
        if not accepted:
            break
    r = residual(T)
    boundary = h * T + rad * T**4 - sink
    return {
        "converged": converged,
        "temperature_K": T if converged else None,
        "iterations": iteration,
        "normalized_residual": float(np.linalg.norm(r[free]) / scale),
        "boundary_heat_loss_W": float(boundary.sum()) if converged else None,
        "fixed_heat_reaction_W": float(r[locked].sum()) if converged else None,
        "energy_balance_error_W": float(abs(Q.sum() + r[locked].sum() - boundary.sum())) if converged else None,
        "scope": "steady isotropic tet4 conduction, lumped face convection and diffuse radiation to supplied environment; no view factors or coupled fluid dynamics",
        "release_authorized": False,
    }
