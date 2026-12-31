"""Prescribed-position frictionless node-to-triangle penalty contact screen."""

from __future__ import annotations
import numpy as np
from .core import require, number, integer, vector


def node_triangle_contact(
    vertices, triangles, slave_points, normal_penalty_n_m, search_distance_m, edge_tolerance=1e-8
):
    """Project slave nodes onto oriented master triangle interiors.

    Equal/opposite master nodal forces use barycentric weights, preserving
    resultant and moment. Ambiguous edge/corner projections are unresolved.
    This is not a contact equilibrium iteration.
    """
    require(isinstance(vertices, list) and 3 <= len(vertices) <= 3000, "Master vertex count")
    V = np.array([vector(p, 3, "master vertex m", -1e5, 1e5) for p in vertices])
    require(isinstance(triangles, list) and 1 <= len(triangles) <= 3000, "Triangle count")
    require(isinstance(slave_points, list) and 1 <= len(slave_points) <= 3000, "Slave point count")
    require(len(triangles) * len(slave_points) <= 2_000_000, "Contact search budget")
    S = np.array([vector(p, 3, "slave point m", -1e5, 1e5) for p in slave_points])
    ids = []
    for t in triangles:
        require(isinstance(t, list) and len(t) == 3, "Triangle connectivity")
        row = [integer(i, "vertex index", 0, len(V) - 1) for i in t]
        require(len(set(row)) == 3, "Degenerate connectivity")
        ids.append(row)
    I = np.array(ids)
    A = V[I[:, 0]]
    B = V[I[:, 1]]
    C = V[I[:, 2]]
    e = B - A
    f = C - A
    N = np.cross(e, f)
    area = np.linalg.norm(N, axis=1)
    require(np.all(area > 1e-15), "Degenerate triangle")
    N /= area[:, None]
    ee = np.einsum("ij,ij->i", e, e)
    ff = np.einsum("ij,ij->i", f, f)
    ef = np.einsum("ij,ij->i", e, f)
    den = ee * ff - ef**2
    require(np.all(den > 1e-12 * ee * ff), "Sliver contact triangle")
    penalty = number(normal_penalty_n_m, "penalty stiffness", 1, 1e15)
    radius = number(search_distance_m, "search distance", 1e-8, 1e4)
    tol = number(edge_tolerance, "barycentric edge tolerance", 1e-12, 0.01)
    master = np.zeros_like(V)
    slave = np.zeros_like(S)
    rows = []
    for j, p in enumerate(S):
        d = p - A
        g = np.einsum("ij,ij->i", d, N)
        du = np.einsum("ij,ij->i", d, e)
        dv = np.einsum("ij,ij->i", d, f)
        u = (du * ff - dv * ef) / den
        v = (dv * ee - du * ef) / den
        w = 1 - u - v
        bary = np.column_stack((w, u, v))
        inside = np.all(bary >= -tol, axis=1) & (abs(g) <= radius)
        candidates = np.flatnonzero(inside)
        if not len(candidates):
            rows.append({"slave": j, "status": "no_interior_projection_unresolved"})
            continue
        # Reject multiple nearly equidistant facets or near-edge projections.
        order = candidates[np.argsort(abs(g[candidates]), kind="stable")]
        k = order[0]
        if np.min(bary[k]) <= tol or (
            len(order) > 1 and abs(abs(g[order[1]]) - abs(g[k])) <= max(1e-10, radius * 1e-8)
        ):
            rows.append({"slave": j, "status": "ambiguous_facet_or_edge"})
            continue
        F = penalty * max(0, -g[k]) * N[k]
        slave[j] = F
        for b, i in zip(bary[k], I[k]):
            master[i] -= b * F
        rows.append(
            {
                "slave": j,
                "triangle": int(k),
                "status": "penetrating" if g[k] < 0 else "open",
                "gap_m": float(g[k]),
                "barycentric": bary[k],
                "force_N": F,
            }
        )
    force_error = np.linalg.norm(master.sum(axis=0) + slave.sum(axis=0))
    moment_error = np.linalg.norm(np.cross(V, master).sum(axis=0) + np.cross(S, slave).sum(axis=0))
    return {
        "contacts": rows,
        "master_forces_N": master,
        "slave_forces_N": slave,
        "unresolved_count": sum("gap_m" not in r for r in rows),
        "net_force_error_N": float(force_error),
        "net_moment_error_Nm": float(moment_error),
        "scope": "oriented triangular masters, discrete prescribed slave positions, interior frictionless projection only; no edge/corner or coupled contact solve",
        "release_authorized": False,
    }
