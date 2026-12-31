"""Objective elastic dihedral-hinge bending for oriented faceted shells."""

import numpy as np
from .core import require, number, vector, integer


def shell_hinge_energy(reference_nodes, current_nodes, triangles, bending_stiffness_nm):
    require(4 <= len(reference_nodes) <= 1000 and len(current_nodes) == len(reference_nodes), "Shell node budget")
    X = np.array([vector(p, 3, "reference node", -1e4, 1e4) for p in reference_nodes])
    x = np.array([vector(p, 3, "current node", -1e4, 1e4) for p in current_nodes])
    k = number(bending_stiffness_nm, "hinge stiffness", 1e-12, 1e12)
    require(2 <= len(triangles) <= 2000, "Triangle budget")
    edges = {}
    seen = set()
    for tri in triangles:
        require(len(tri) == 3, "Triangle connectivity")
        a, b, c = [integer(i, "node index", 0, len(X) - 1) for i in tri]
        key = tuple(sorted((a, b, c)))
        require(len(set(key)) == 3 and key not in seen, "Duplicate triangle")
        seen.add(key)
        for i, j, h in ((a, b, c), (b, c, a), (c, a, b)):
            edges.setdefault(tuple(sorted((i, j))), []).append((i, j, h))

    def angle(p):
        a, b, c, d = p
        e = b - a
        n1 = np.cross(e, c - a)
        n2 = np.cross(d - a, e)
        require(min(np.linalg.norm(e), np.linalg.norm(n1), np.linalg.norm(n2)) > 1e-14, "Degenerate hinge")
        u = e / np.linalg.norm(e)
        n1 /= np.linalg.norm(n1)
        n2 /= np.linalg.norm(n2)
        return np.arctan2(u @ np.cross(n1, n2), n1 @ n2)

    force = np.zeros_like(x)
    energies = []
    for pair in edges.values():
        require(len(pair) <= 2, "Nonmanifold shell edge")
        if len(pair) == 1:
            continue
        a, b, c = pair[0]
        i, j, d = pair[1]
        require((i, j) == (b, a), "Inconsistent triangle winding")
        ids = [a, b, c, d]
        rest = angle(X[ids])
        p = x[ids].copy()

        def energy(q):
            delta = angle(q) - rest
            delta = np.arctan2(np.sin(delta), np.cos(delta))
            return 0.5 * k * delta**2

        val = energy(p)
        h = 1e-6 * np.linalg.norm(p[1] - p[0])
        for i in range(4):
            for j in range(3):
                pp = p.copy()
                pm = p.copy()
                pp[i, j] += h
                pm[i, j] -= h
                force[ids[i], j] -= (energy(pp) - energy(pm)) / (2 * h)
        energies.append(
            {
                "edge": [a, b],
                "rest_angle_rad": float(rest),
                "current_angle_rad": float(angle(p)),
                "energy_J": float(val),
            }
        )
    require(bool(energies), "No internal hinges")
    return {
        "energy_J": sum(r["energy_J"] for r in energies),
        "nodal_force_N": force,
        "hinges": energies,
        "net_force_N": force.sum(0),
        "net_moment_Nm": np.cross(x - x.mean(0), force).sum(0),
        "scope": "objective discrete dihedral bending component with prescribed geometry; no membrane equilibrium, thickness integration or shell certification",
        "release_authorized": False,
    }
