"""Conservative piecewise-constant tetrahedral intersection remap."""

from itertools import combinations
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from .core import require, vector
from .fea import mesh_tets


def _intersection(a, b):
    origin = a[0]
    scale = max(np.ptp(np.vstack((a, b)), axis=0))
    a = (a - origin) / scale
    b = (b - origin) / scale
    planes = []
    for p in (a, b):
        inv = np.linalg.inv(np.column_stack((np.ones(4), p)))
        for col in inv.T:
            planes.append(col / np.linalg.norm(col[1:]))
    H = np.array(planes)
    pts = []
    for ids in combinations(range(8), 3):
        A = H[list(ids), 1:]
        if abs(np.linalg.det(A)) < 1e-12:
            continue
        q = np.linalg.solve(A, -H[list(ids), 0])
        if np.min(H[:, 0] + H[:, 1:] @ q) >= -1e-10:
            pts.append(q)
    if len(pts) < 4:
        return 0.0
    try:
        return float(ConvexHull(np.array(pts)).volume * scale**3)
    except QhullError:
        return 0.0


def conservative_tet_remap(source_nodes, source_elements, source_values, target_nodes, target_elements):
    require(len(source_elements) * len(target_elements) <= 10000, "Intersection work budget")
    x, s = mesh_tets(source_nodes, source_elements)
    y, t = mesh_tets(target_nodes, target_elements)
    v = np.array(vector(source_values, len(s), "source cell averages", -1e20, 1e20))
    overlap = np.zeros((len(t), len(s)))
    for i, tt in enumerate(t):
        a = y[tt.nodes]
        for j, ss in enumerate(s):
            b = x[ss.nodes]
            if np.any(a.max(0) < b.min(0)) or np.any(b.max(0) < a.min(0)):
                continue
            overlap[i, j] = _intersection(a, b)
    sv = np.array([q.volume for q in s])
    tv = np.array([q.volume for q in t])
    tc = overlap.sum(1) / tv
    sc = overlap.sum(0) / sv
    complete = bool(np.max(abs(tc - 1)) <= 1e-7 and np.max(abs(sc - 1)) <= 1e-7)
    averages = overlap @ v / tv
    return {
        "target_values": [float(a) if abs(c - 1) <= 1e-7 else None for a, c in zip(averages, tc)],
        "source_coverage": sc,
        "target_coverage": tc,
        "source_integral": float(sv @ v),
        "overlap_integral": float(np.sum(overlap @ v)),
        "complete_coverage": complete,
        "conservation_error": float(abs(sv @ v - np.sum(overlap @ v))),
        "scope": "intersection-volume remap of cell averages on nonoverlapping tetrahedral partitions; incomplete coverage flagged, no extrapolation",
        "release_authorized": False,
    }
