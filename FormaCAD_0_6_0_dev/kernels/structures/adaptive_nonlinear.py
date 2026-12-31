"""Error-driven refinement replay for nonlinear elastic rods and T4 meshes."""

from __future__ import annotations
import copy
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse.linalg import eigsh
from kernels.structures.finite_rotation_path import (
    nonlinear_rotation_load,
    nonlinear_rotation_displacement,
    RotationPathSystem,
)
from kernels.structures.schema import require, num, integer, items, vector, indexed, ModelError
from kernels.structures.engine import plain


def _split(project: dict, marked: set[str]) -> tuple:
    """Bisect specified reference members without copying nodal loads."""
    p = copy.deepcopy(project)
    nd = {n["id"]: n for n in p["nodes"]}
    globally_fixed = [all(n["fix"][d] for n in p["nodes"]) for d in range(6)]
    # If a rotational restraint pattern cannot be inferred from all nodes,
    # retain only globally fixed axes, or free the rotations consistently.
    if sum(globally_fixed[3:]) not in (0, 2, 3):
        globally_fixed[3:] = [False] * 3
    rows = []
    lineage = {}
    used = set(nd) | {e["id"] for e in p["members"]}
    serial = 0

    def allocate(prefix: str) -> str:
        nonlocal serial
        serial += 1
        while f"{prefix}{serial}" in used:
            serial += 1
        name = f"{prefix}{serial}"
        used.add(name)
        return name

    for e in p["members"]:
        if e["id"] not in marked:
            rows.append(e)
            continue
        a, b = nd[e["i"]], nd[e["j"]]
        mid = allocate("RMN")
        p["nodes"].append(
            {
                "id": mid,
                "xyz": ((np.array(a["xyz"]) + np.array(b["xyz"])) / 2).tolist(),
                "fix": globally_fixed.copy(),
            }
        )
        c = allocate("RME")
        d = allocate("RME")
        rows.extend([{**e, "id": c, "j": mid}, {**e, "id": d, "i": mid}])
        lineage[e["id"]] = [c, d]
    p["members"] = rows
    require(len(p["nodes"]) <= 300 and len(rows) <= 500, "Refined rod project exceeds configured size")
    return p, lineage


def adaptive_rotation_path(
    project: dict,
    targets: list[float],
    rotation_limit_rad: float = 0.75,
    max_refinements: int = 4,
    control: dict | None = None,
    tolerance: float = 1e-7,
) -> dict:
    """Solve, estimate relative director change, bisect and replay the full path.

    Replay avoids invalid history transfer under plasticity. On failed
    convergence a uniform refinement is attempted. This is adaptive mesh
    replay, not state-preserving remeshing within one accepted increment.
    """
    p = copy.deepcopy(project)
    limit = num(rotation_limit_rad, "relative rotation indicator", 0.05, 2.5)
    levels = integer(max_refinements, "refinements", 0, 6)
    records = []
    final = None
    for level in range(levels + 1):
        try:
            r = (
                nonlinear_rotation_load(p, targets, tolerance=tolerance, max_iterations=35)
                if control is None
                else nonlinear_rotation_displacement(p, control, targets, tolerance=tolerance, max_iterations=35)
            )
        except ModelError as e:
            records.append(
                {
                    "level": level,
                    "nodes": len(p["nodes"]),
                    "members": len(p["members"]),
                    "status": "nonconverged",
                    "reason": str(e),
                }
            )
            if level == levels:
                break
            p, lineage = _split(p, {e["id"] for e in p["members"]})
            records[-1]["refinement_lineage"] = lineage
            continue
        ix = {k: i for i, k in enumerate(r["nodes"])}
        angle = {e["id"]: 0.0 for e in p["members"]}
        for h in r["history"]:
            orient = Rotation.from_quat(h["orientation_quaternions_xyzw"])
            for e in p["members"]:
                d = (orient[ix[e["i"]]].inv() * orient[ix[e["j"]]]).magnitude()
                angle[e["id"]] = max(angle[e["id"]], float(d))
        marked = {k for k, v in angle.items() if v > limit}
        records.append(
            {
                "level": level,
                "nodes": len(p["nodes"]),
                "members": len(p["members"]),
                "status": "solved",
                "max_relative_rotation_rad": max(angle.values()),
                "marked": sorted(marked),
                "max_relative_residual": r["max_relative_residual"],
            }
        )
        final = r
        if not marked:
            return {
                "status": "indicator_satisfied",
                "levels": records,
                "project": p,
                "result": r,
                "scope": "Reference-mesh adaptive rod bisection followed by full load-history replay; director angle is a refinement indicator, not a certified error bound",
            }
        if level < levels:
            p, lineage = _split(p, marked)
            records[-1]["refinement_lineage"] = lineage
    return {
        "status": "indicator_not_satisfied",
        "levels": records,
        "last_solved_result": final,
        "scope": "Refinement budget exhausted or convergence failed; not an unrestricted analysis claim",
    }


def nonlinear_tangent_modes(project: dict, load_factors: list[float], count: int = 3) -> dict:
    """Elastic equilibrium tangent eigenvalue screening in scaled coordinates.

    Positive/negative tangent eigenvalues indicate local energetic stiffness
    for conservative dead-force loading only; not dynamic modal frequencies.
    """
    r = nonlinear_rotation_load(project, load_factors)
    sy = RotationPathSystem(project, False)
    require(all(not any(np.isfinite(e.rod.yield_limit)) for e in sy.elements), "Elastic stability only")
    require(not np.any(sy.moment), "Screen only conservative dead translational forces")
    h = r["history"][-1]
    sy.pos = np.array(h["positions_m"])
    sy.rot = Rotation.from_quat(h["orientation_quaternions_xyzw"]).as_matrix()
    _, K, *_ = sy.evaluate(np.zeros(sy.N), h["load_factor"], 2e-5)
    A = K[sy.free, :][:, sy.free].tocsc()
    require(np.max(abs((A - A.T).data), initial=0) < 1e-8 * max(1.0, np.max(abs(A.data))), "Nonsymmetric tangent")
    n = len(sy.free)
    c = integer(count, "count", 1, min(n, 20))
    if n <= 40 or c == n:
        vals, vec = np.linalg.eigh(A.toarray())
        vals, vec = vals[:c], vec[:, :c]
    else:
        vals, vec = eigsh(A, k=c, v0=np.random.default_rng(1).random(A.shape[0]), which="SA", tol=1e-8)
        order = np.argsort(vals)
        vals, vec = vals[order], vec[:, order]
    rows = []
    for value, v in zip(vals, vec.T, strict=True):
        err = np.linalg.norm(A @ v - value * v) / max(1.0, np.linalg.norm(A @ v), abs(value))
        require(err < 1e-6, "Tangent eigen residual")
        full = np.zeros(sy.N)
        full[sy.free] = v
        rows.append({"scaled_eigenvalue": value, "relative_residual": err, "scaled_mode": full.reshape(-1, 6)})
    return plain(
        {
            "modes": rows,
            "load_factor": h["load_factor"],
            "nodes": sy.ids,
            "scope": "Symmetric equilibrium tangent screen in length-scaled coordinates; not frequencies or buckling certification",
        }
    )


def conforming_tet_bisection(nodes: list[dict], tetrahedra: list[dict], marked: list[str], displacements: dict) -> dict:
    """Conforming marked-edge T4 bisection with current displacement transfer.

    Split all incident tetrahedra sharing each selected edge; preserve reference
    and current signed volumes, transfer affine displacement at midpoints.
    No constitutive history mapping or reequilibration.
    """
    nd = indexed(items(nodes, "nodes", 10000, 4), "node")
    X = {k: np.array(vector(r["xyz"], 3, "reference xyz", -1e5, 1e5)) for k, r in nd.items()}
    require(isinstance(displacements, dict) and set(displacements) == set(X), "Displacement field must cover mesh")
    U = {k: np.array(vector(v, 3, "displacements", -1e5, 1e5)) for k, v in displacements.items()}
    es = indexed(items(tetrahedra, "tetrahedra", 20000, 1), "tetrahedron")
    require(isinstance(marked, list) and set(marked) <= set(es), "Unknown marked element")
    rows = []
    edges = set()

    def volume(a: list[str], current: bool = False) -> float:
        P = np.array([X[k] + U[k] if current else X[k] for k in a])
        return float(np.linalg.det(P[1:] - P[0]) / 6)

    for e in es.values():
        a = e["nodes"]
        require(len(a) == 4 and len(set(a)) == 4 and set(a) <= set(X), "Invalid T4 connectivity")
        require(volume(a) > 1e-15 and volume(a, True) > 1e-15, "Inverted reference/current tetrahedron")
        rows.append({**e, "origin": e["id"]})
        if e["id"] in marked:
            pairs = [tuple(sorted((i, j))) for k, i in enumerate(a) for j in a[k + 1 :]]
            edges.add(max(pairs, key=lambda e: np.linalg.norm((X[e[0]] + U[e[0]]) - (X[e[1]] + U[e[1]]))))
    before = [sum(volume(e["nodes"], c) for e in rows) for c in (False, True)]
    serial = 0
    for a, b in sorted(edges):
        # Each selected original edge is bisected everywhere it still occurs.
        if not any(a in e["nodes"] and b in e["nodes"] for e in rows):
            continue
        serial += 1
        mid = f"RM{serial}"
        require(mid not in X, "Generated ID collision")
        X[mid] = (X[a] + X[b]) / 2
        U[mid] = (U[a] + U[b]) / 2
        updated = []
        for e in rows:
            old = e["nodes"]
            if a not in old or b not in old:
                updated.append(e)
                continue
            for k in (a, b):
                child = [mid if j == k else j for j in old]
                require(volume(child) > 1e-16 and volume(child, True) > 1e-16, "Refined child inverted")
                updated.append({**e, "nodes": child})
        rows = updated
        require(len(rows) <= 50000 and len(X) <= 20000, "Refined T4 size budget")
    after = [sum(volume(e["nodes"], c) for e in rows) for c in (False, True)]
    require(
        all(abs(a - b) < 1e-9 * max(1.0, abs(a)) for a, b in zip(before, after, strict=True)),
        "Volume transfer error",
    )
    lineage = {}
    output = []
    for i, e in enumerate(rows):
        name = f"RT{i + 1}"
        origin = e.pop("origin")
        lineage.setdefault(origin, []).append(name)
        output.append({**e, "id": name})
    return plain(
        {
            "nodes": [{"id": k, "xyz": v} for k, v in X.items()],
            "tetrahedra": output,
            "displacements": U,
            "lineage": lineage,
            "reference_volume_before_after": [before[0], after[0]],
            "current_volume_before_after": [before[1], after[1]],
            "scope": "Conforming T4 edge bisection with affine displacement transfer; boundary/load/material-state transfer and reequilibration require explicit solver integration",
        }
    )
