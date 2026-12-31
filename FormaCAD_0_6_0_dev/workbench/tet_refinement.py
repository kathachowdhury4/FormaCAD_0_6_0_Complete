"""Conforming edge-star tetrahedral bisection with affine nodal transfer."""

from __future__ import annotations
from itertools import combinations
import numpy as np
from .core import require, integer, vector
from .fea import mesh_tets


def refine_tetrahedra(nodes, elements, marked_elements, nodal_fields=None, displacement_m=None, max_elements=20000):
    """Bisect the longest deformed edge of marked cells, including its entire star.

    Topology must be conforming on entry. No smoothing, coarsening, crack
    enrichment or replacement of an inverted mesh is attempted.
    """
    X, records = mesh_tets(nodes, elements)
    require(len(elements) <= 10000 and len(nodes) <= 5000, "Refinement input budget")
    require(
        isinstance(marked_elements, list) and 1 <= len(marked_elements) <= min(len(elements), 500),
        "Marked element count",
    )
    selected = sorted({integer(i, "marked element", 0, len(elements) - 1) for i in marked_elements})
    cap = integer(max_elements, "element budget", len(elements), 40000)
    U = (
        np.zeros_like(X)
        if displacement_m is None
        else np.array([vector(p, 3, "displacement m", -1e5, 1e5) for p in displacement_m])
    )
    require(U.shape == X.shape, "Displacement count")
    Y = X + U

    def det(p):
        return float(np.linalg.det((p[1:] - p[0]).T))

    def quality(p):
        lengths = sum(float((p[a] - p[b]) @ (p[a] - p[b])) for a, b in combinations(range(4), 2))
        return 12 * (3 * abs(det(p)) / 6) ** (2 / 3) / lengths if lengths else 0.0

    ref = []
    deformed = []
    cells = []
    for i, t in enumerate(records):
        ids = t.nodes.tolist()
        d = det(X[ids])
        v = det(Y[ids])
        require(d * v > 0 and abs(v) > abs(d) * 1e-10, "Inverted or collapsed deformed element")
        if d < 0:
            ids[0], ids[1] = ids[1], ids[0]
        ref.append(abs(d) / 6)
        deformed.append(abs(v) / 6)
        cells.append((i, ids))
    fields = nodal_fields or {}
    require(isinstance(fields, dict) and len(fields) <= 12, "Nodal fields")
    values = {}
    for name, rows in fields.items():
        require(
            isinstance(name, str) and len(name) <= 80 and isinstance(rows, list) and len(rows) == len(X), "Field shape"
        )
        dim = len(rows[0])
        require(1 <= dim <= 6, "Field component count")
        values[name] = [np.array(vector(r, dim, "field component", -1e15, 1e15)) for r in rows]
    xyz = [p.copy() for p in X]
    disp = [p.copy() for p in U]
    midpoints = []
    split_parents = set()
    for parent in selected:
        if parent in split_parents:
            continue
        ids = next(ids for i, ids in cells if i == parent)
        a, b = max(
            combinations(ids, 2), key=lambda ab: np.linalg.norm((xyz[ab[0]] + disp[ab[0]]) - (xyz[ab[1]] + disp[ab[1]]))
        )
        affected = sum(a in row and b in row for _, row in cells)
        if len(cells) + affected > cap:
            break
        m = len(xyz)
        xyz.append((xyz[a] + xyz[b]) / 2)
        disp.append((disp[a] + disp[b]) / 2)
        for field in values.values():
            field.append((field[a] + field[b]) / 2)
        midpoints.append({"node": m, "edge": [a, b]})
        next_cells = []
        for original, row in cells:
            if a not in row or b not in row:
                next_cells.append((original, row))
                continue
            split_parents.add(original)
            left = [m if j == b else j for j in row]
            right = [m if j == a else j for j in row]
            next_cells.extend(((original, left), (original, right)))
        cells = next_cells
    xyz = np.array(xyz)
    disp = np.array(disp)
    current = xyz + disp
    rv = np.zeros(len(elements))
    dv = np.zeros(len(elements))
    qmin = 1.0
    for i, ids in cells:
        r = det(xyz[ids])
        d = det(current[ids])
        require(r > 0 and d > 0, "Refinement generated inverted element")
        rv[i] += r / 6
        dv[i] += d / 6
        qmin = min(qmin, quality(current[ids]))
    er = float(np.max(abs(rv - np.array(ref)) / np.array(ref)))
    ed = float(np.max(abs(dv - np.array(deformed)) / np.array(deformed)))
    require(er <= 1e-7 and ed <= 1e-7, "Cellwise conservation check failed")
    return {
        "nodes_m": xyz,
        "displacement_m": disp,
        "elements": [r for _, r in cells],
        "parent_element": [i for i, _ in cells],
        "nodal_fields": {k: np.array(v) for k, v in values.items()},
        "inserted_midpoints": midpoints,
        "all_marks_refined": all(i in split_parents for i in selected),
        "unrefined_marks": [i for i in selected if i not in split_parents],
        "max_relative_reference_volume_error": er,
        "max_relative_deformed_volume_error": ed,
        "minimum_deformed_quality": qmin,
        "initial_minimum_deformed_quality": min(quality(Y[t.nodes]) for t in records),
        "scope": "conforming edge-star refinement of valid tetrahedra with midpoint nodal transfer; not arbitrary remeshing of tangled meshes",
        "release_authorized": False,
    }
