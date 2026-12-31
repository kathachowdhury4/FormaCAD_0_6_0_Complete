"""Independent continuous swept-ball centerline gouge screening against exact B-rep.

Distance to a closed solid is 1-Lipschitz. Interval bounds certify separation
only where the numerical OCCT distance and tolerance leave sufficient margin.
Near-tangent intervals are reported as unresolved rather than passed.
"""

from __future__ import annotations
import numpy as np
import cadquery as cq
from .cad import build
from .core import require, number, integer, vector


def ball_gouge(document, centers, tool_radius_mm, clearance_mm=0, tolerance_mm=0.01, max_depth=12):
    solid, _ = build(document["features"], document.get("parameters"))
    require(isinstance(centers, list) and 2 <= len(centers) <= 10000, "Ball path point count")
    p = np.array([vector(v, 3, "ball center") for v in centers])
    radius = number(tool_radius_mm, "ball radius", 0.001, 1000)
    clearance = number(clearance_mm, "clearance", 0, 1000)
    tol = number(tolerance_mm, "geometric tolerance", 1e-6, 1)
    depth = integer(max_depth, "subdivision depth", 0, 18)
    required = radius + clearance
    cache = {}
    limit = 100000

    def distance(q):
        key = tuple(q)
        if key not in cache:
            require(len(cache) < limit, "Gouge query budget")
            v = cq.Vector(*map(float, q))
            cache[key] = 0.0 if solid.isInside(v, tol / 10) else float(solid.distance(cq.Vertex.makeVertex(*key)))
        return cache[key]

    rows = []
    gouges = 0
    uncertain = 0
    minimum = float("inf")
    for i, (a, b) in enumerate(zip(p, p[1:])):
        stack = [(a, b, distance(a), distance(b), 0)]
        segment_min = min(stack[0][2:4])
        status = "separation_bounded"
        checks = 0
        while stack:
            l, r, dl, dr, k = stack.pop()
            checks += 1
            segment_min = min(segment_min, dl, dr)
            if min(dl, dr) < required - tol:
                status = "gouge_or_clearance_violation"
                break
            length = float(np.linalg.norm(r - l))
            # Combine endpoint Lipschitz cones. Conservative numerical allowance.
            lower = max(0.0, max(dl, dr) - length, min(dl, dr) - length / 2, (dl + dr - length) / 2)
            if lower >= required + tol:
                continue
            if k >= depth or length <= tol:
                status = "unresolved_near_contact"
                continue
            mid = (l + r) / 2
            dm = distance(mid)
            segment_min = min(segment_min, dm)
            if dm < required - tol:
                status = "gouge_or_clearance_violation"
                break
            stack.append((mid, r, dm, dr, k + 1))
            stack.append((l, mid, dl, dm, k + 1))
        gouges += status == "gouge_or_clearance_violation"
        uncertain += status == "unresolved_near_contact"
        minimum = min(minimum, segment_min)
        rows.append(
            {"segment": i, "status": status, "sample_min_distance_mm": segment_min, "subinterval_checks": checks}
        )
    return {
        "segments": rows,
        "gouge_segments": gouges,
        "unresolved_segments": uncertain,
        "separation_screen_pass": gouges == 0 and uncertain == 0,
        "sample_min_clearance_mm": minimum - radius,
        "distance_queries": len(cache),
        "qualified_for_machine": False,
        "scope": "full ball only, model distance with numerical margin; no shank, holder, stock-removal history or controller qualification",
    }
