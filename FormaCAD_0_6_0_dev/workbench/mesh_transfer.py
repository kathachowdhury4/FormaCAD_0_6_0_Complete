"""Conforming tet field interpolation and bounded interior mesh untangling."""

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from .core import require, number, integer, vector
from .fea import mesh_tets


def transfer_tet_fields(source_nodes, source_elements, nodal_fields, target_nodes, tolerance=1e-8):
    X, tets = mesh_tets(source_nodes, source_elements)
    require(isinstance(target_nodes, list) and 1 <= len(target_nodes) <= 20000, "Target point count")
    require(len(tets) * len(target_nodes) <= 4_000_000, "Point-location work budget")
    require(isinstance(nodal_fields, dict) and 1 <= len(nodal_fields) <= 20, "Nodal field count")
    fields = {}
    for name, rows in nodal_fields.items():
        require(
            isinstance(name, str) and len(name) <= 80 and isinstance(rows, list) and len(rows) == len(X),
            "Field dimensions",
        )
        dim = len(rows[0])
        require(1 <= dim <= 12, "Field component count")
        fields[name] = np.array([vector(p, dim, "field", -1e15, 1e15) for p in rows])
    tol = number(tolerance, "barycentric tolerance", 1e-12, 1e-4)
    I = np.array([t.nodes for t in tets])
    p = X[I]
    base = p[:, 0]
    D = (p[:, 1:] - base[:, None, :]).transpose(0, 2, 1)
    inv = np.linalg.inv(D)
    lo = p.min(axis=1)
    hi = p.max(axis=1)
    pad = tol * np.max(hi - lo, axis=1)
    output = []
    unresolved = 0
    for raw in target_nodes:
        q = np.array(vector(raw, 3, "target position", -1e4, 1e4))
        nearby = np.flatnonzero(np.all(q >= lo - pad[:, None], axis=1) & np.all(q <= hi + pad[:, None], axis=1))
        coords = np.einsum("ijk,ik->ij", inv[nearby], q - base[nearby])
        w = np.column_stack((1 - coords.sum(axis=1), coords))
        inside = np.all(w >= -tol, axis=1) & np.all(w <= 1 + tol, axis=1)
        ids = nearby[inside]
        weights = w[inside]
        if not len(ids):
            output.append({"status": "outside_no_extrapolation", "point_m": q})
            unresolved += 1
            continue
        # Multiple interior hits indicate invalid overlapping source cells.
        if sum(np.min(wi) > tol for wi in weights) > 1:
            output.append({"status": "overlapping_source_cells", "point_m": q})
            unresolved += 1
            continue
        hits = [{k: wi @ v[I[i]] for k, v in fields.items()} for i, wi in zip(ids, weights)]
        consistent = all(np.allclose(hit[k], hits[0][k], rtol=1e-8, atol=1e-9) for hit in hits[1:] for k in fields)
        if not consistent:
            output.append({"status": "ambiguous_field_on_interface", "point_m": q})
            unresolved += 1
            continue
        i = int(ids[0])
        wi = weights[0]
        output.append(
            {
                "status": "interpolated",
                "source_element": i,
                "barycentric": wi,
                "fields": hits[0],
                "reconstruction_error_m": float(np.linalg.norm(wi @ X[I[i]] - q)),
            }
        )
    return {
        "targets": output,
        "unresolved_count": unresolved,
        "all_transferred": unresolved == 0,
        "scope": "piecewise affine continuous nodal interpolation; not conservative integration-point history transfer or extrapolation",
        "release_authorized": False,
    }


def untangle_tetrahedra(
    reference_nodes, elements, current_nodes, movable_nodes, minimum_volume_ratio=0.05, max_iterations=150
):
    """Repair vertex positions under signed reference-volume constraints.

    Fixed nodes remain unchanged. Topology is retained; positive Jacobian
    alone does not prove global injectivity or eliminate all mesh distortion.
    """
    X, tets = mesh_tets(reference_nodes, elements)
    require(len(X) <= 150 and len(tets) <= 600, "Untangling mesh budget")
    require(isinstance(current_nodes, list) and len(current_nodes) == len(X), "Current position count")
    Y = np.array([vector(p, 3, "current node", -1e4, 1e4) for p in current_nodes])
    require(isinstance(movable_nodes, list) and 1 <= len(movable_nodes) <= min(40, len(X)), "Movable node count")
    movable = np.array(sorted(set(integer(i, "movable node", 0, len(X) - 1) for i in movable_nodes)))
    threshold = number(minimum_volume_ratio, "minimum Jacobian ratio", 1e-5, 1)
    limit = integer(max_iterations, "optimization iterations", 1, 500)
    I = np.array([t.nodes for t in tets])
    P = X[I]
    det0 = np.linalg.det((P[:, 1:] - P[:, 0, None]).transpose(0, 2, 1))
    scale = max(float(np.max(np.linalg.norm(P[:, 1:] - P[:, 0, None], axis=2))), 1e-8)

    def ratios(q):
        p = q[I]
        return np.linalg.det((p[:, 1:] - p[:, 0, None]).transpose(0, 2, 1)) / det0

    initial = ratios(Y)
    base = Y[movable].copy()

    def unpack(z):
        q = Y.copy()
        q[movable] = base + scale * z.reshape(-1, 3)
        return q

    def constraint(z):
        return ratios(unpack(z)) - threshold

    x0 = np.zeros(len(movable) * 3)
    # If current mesh is inverted, use a reference-directed alternative start;
    # SLSQP still enforces all cell constraints and minimizes actual movement.
    if np.min(initial) < threshold:
        alternative = ((X[movable] - base) / scale).ravel()
        if np.min(constraint(alternative)) > np.min(constraint(x0)):
            x0 = alternative
    if np.min(initial) >= threshold:
        return {
            "repaired": True,
            "nodes_m": Y,
            "initial_minimum_volume_ratio": float(min(initial)),
            "final_minimum_volume_ratio": float(min(initial)),
            "maximum_movement_m": 0.0,
            "iterations": 0,
            "scope": "mesh already meets local signed volume bound",
            "release_authorized": False,
        }
    fit = minimize(
        lambda z: 0.5 * float(z @ z),
        x0,
        jac=lambda z: z,
        method="SLSQP",
        constraints=[{"type": "ineq", "fun": constraint}],
        options={"maxiter": limit, "ftol": 1e-11},
    )
    q = unpack(fit.x)
    final = ratios(q)
    ok = bool(np.min(final) >= threshold - 1e-8)
    return {
        "repaired": ok,
        "nodes_m": q if ok else Y,
        "candidate_nodes_m": q,
        "initial_minimum_volume_ratio": float(min(initial)),
        "final_minimum_volume_ratio": float(min(final)) if ok else float(min(initial)),
        "candidate_minimum_volume_ratio": float(min(final)),
        "maximum_movement_m": float(np.max(np.linalg.norm(q - Y, axis=1))) if ok else 0.0,
        "iterations": int(fit.nit),
        "scope": "bounded local signed-volume repair with fixed topology; no global self-intersection repair, remeshing or qualification",
        "release_authorized": False,
    }
