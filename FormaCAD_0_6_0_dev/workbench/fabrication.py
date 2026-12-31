"""Layer slicing, laser profile geometry and tool-access planning.

B-rep sections are exact; paths are sampled linear approximations with bounded
chord input. Outputs are geometric proposals, not machine-ready programmes.
"""

from __future__ import annotations
import math
import numpy as np
import cadquery as cq
from .core import require, number, vector
from .cad import build
from .cam import boundary_distance


def _sample_wire(wire, step):
    edges = list(wire.Edges())
    require(bool(edges), "Empty section wire")
    polylines = []
    for e in edges:
        n = max(1, math.ceil(e.Length() / step))
        require(n <= 20000, "Curve sampling budget")
        path = [np.array(e.positionAt(i / n).toTuple()) for i in range(n + 1)]
        polylines.append(path)
    result = polylines.pop(0)
    # Topological edges may not be in geometric traversal order.
    while polylines:
        ends = [(np.linalg.norm(result[-1] - p[0]), i, False) for i, p in enumerate(polylines)] + [
            (np.linalg.norm(result[-1] - p[-1]), i, True) for i, p in enumerate(polylines)
        ]
        d, i, flip = min(ends)
        require(d < max(1e-6, step * 1e-3), "Disconnected section edge")
        path = polylines.pop(i)
        if flip:
            path = path[::-1]
        result.extend(path[1:])
    require(np.linalg.norm(result[-1] - result[0]) < max(1e-6, step * 1e-3), "Open section wire")
    # Remove adjacent zero-length pairs to avoid degeneracy in line clipping.
    points = []
    for p in result[:-1]:
        if not points or np.linalg.norm(p - points[-1]) > 1e-8:
            points.append(p)
    require(len(points) >= 3, "Degenerate section polygon")
    return [[float(p[0]), float(p[1])] for p in points]


def section_loops(solid, z, step):
    cut = cq.Workplane("XY").newObject([solid]).section(z)
    if not cut.vals():
        return []
    loops = []
    for obj in cut.vals():
        for w in obj.Wires():
            try:
                loops.append(_sample_wire(w, step))
            except ValueError:
                raise
    # section may return coincident faces; avoid duplicate curves via normalized rounded signature.
    unique = []
    seen = set()
    for p in loops:
        sig = tuple(sorted((round(x, 7), round(y, 7)) for x, y in p))
        if sig not in seen:
            unique.append(p)
            seen.add(sig)
    return unique


def _scan(loops, y):
    crossings = []
    for ring in loops:
        for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
            if (y0 <= y < y1) or (y1 <= y < y0):
                crossings.append(x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    crossings.sort()
    require(len(crossings) % 2 == 0, "Invalid parity in section scan")
    return [(a, b) for a, b in zip(crossings[::2], crossings[1::2]) if b - a > 1e-7]


def infill(loops, spacing, angle_deg=0, margin=0):
    require(bool(loops), "No loops")
    spacing = number(spacing, "infill spacing", 0.01, 1000)
    angle = math.radians(number(angle_deg, "infill angle", -360, 360))
    c, s = math.cos(angle), math.sin(angle)
    R = np.array([[c, -s], [s, c]])
    rotated = [(np.array(p) @ R).tolist() for p in loops]
    ymin = min(y for ring in rotated for x, y in ring)
    ymax = max(y for ring in rotated for x, y in ring)
    count = math.ceil((ymax - ymin) / spacing)
    require(count <= 20000, "Infill line budget")
    lines = []
    for k in range(count):
        y = ymin + (k + 0.5) * spacing
        if y >= ymax:
            break
        segs = _scan(rotated, y)
        if k % 2:
            segs = segs[::-1]
        for a, b in segs:
            # Margin clips path endpoints along scan direction only; not a full nozzle-radius offset.
            a += margin
            b -= margin
            if b <= a:
                continue
            q = np.array([[a, y], [b, y]]) @ R.T
            lines.append(q[::-1].tolist() if k % 2 else q.tolist())
    return lines


def slice_model(document, layer_mm, line_spacing_mm, chord_mm=0.25):
    solid, _ = build(document["features"], document.get("parameters"))
    b = solid.BoundingBox()
    dh = number(layer_mm, "layer", 0.02, 100)
    spacing = number(line_spacing_mm, "line spacing", 0.05, 100)
    chord = number(chord_mm, "curve sample distance", 0.01, 20)
    count = math.ceil(b.zlen / dh)
    require(count <= 1000, "Layer count exceeds budget")
    rows = []
    volume = 0.0
    path_length = 0.0
    for i in range(count):
        lower = b.zmin + i * dh
        upper = min(b.zmax, lower + dh)
        z = (lower + upper) / 2
        loops = section_loops(solid, z, chord)
        if not loops:
            continue
        paths = infill(loops, spacing, 90 * (i % 2))
        # Area integral of alternating scan rows, independently compare solid volume.
        area = sum(math.dist(*line) for line in paths) * spacing
        volume += area * (upper - lower)
        length = sum(math.dist(*line) for line in paths) + sum(
            sum(math.dist(a, b) for a, b in zip(r, r[1:] + r[:1])) for r in loops
        )
        path_length += length
        rows.append(
            {
                "layer": i,
                "sample_z_mm": z,
                "height_mm": upper - lower,
                "perimeters": [r + [r[0]] for r in loops],
                "infill": paths,
                "scan_area_mm2": area,
            }
        )
        require(sum(len(r["infill"]) for r in rows) <= 100000, "Total infill budget")
    actual = solid.Volume()
    return {
        "layers": rows,
        "layer_count": len(rows),
        "estimated_volume_mm3": volume,
        "exact_volume_mm3": actual,
        "relative_volume_error": abs(volume - actual) / actual,
        "path_length_mm": path_length,
        "qualified_for_machine": False,
        "scope": "mid-layer section contours and alternating line infill; no supports, extrusion flow, nozzle offset or machine qualification",
    }


def sheet_profile(document, z_mm, kerf_mm=0.15, chord_mm=0.2):
    solid, _ = build(document["features"], document.get("parameters"))
    z = number(z_mm, "section height")
    kerf = number(kerf_mm, "kerf", 0, 10)
    chord = number(chord_mm, "sample spacing", 0.01, 20)
    cut = cq.Workplane("XY").newObject([solid]).section(z)
    require(bool(cut.vals()), "No cut section")
    # Offset each closed OCC wire. Determine offset direction by nesting parity;
    # positive/negative sign depends on wire orientation, so compare wire area.
    wires = []
    for obj in cut.vals():
        wires.extend(obj.Wires())
    loops = [_sample_wire(w, chord) for w in wires]
    if kerf == 0:
        return {"loops": loops, "qualified_for_machine": False, "scope": "uncompensated planar cutting geometry"}
    result = []

    def area(poly):
        return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]))) / 2

    for i, (w, poly) in enumerate(zip(wires, loops)):
        ref = poly[0]
        depth = sum(boundary_distance(ref, p) > 1e-5 for j, p in enumerate(loops) if j != i)
        target = area(poly)
        outer = depth % 2 == 0
        choices = []
        for sign in (-1, 1):
            try:
                offs = w.offset2D(sign * kerf / 2, "arc")
                require(len(offs) == 1, "Offset split")
                p = _sample_wire(offs[0], chord)
                a = area(p)
                if (a > target) == outer:
                    choices.append((abs(a - target), p))
            except Exception:
                continue
        require(bool(choices), "Unable to construct reliable kerf offset")
        result.append(min(choices, key=lambda v: v[0])[1])
    return {
        "loops": result,
        "kerf_mm": kerf,
        "qualified_for_machine": False,
        "scope": "section-based kerf compensation proposal; lead-in, heat effects, nested stock and machine checks separate",
    }


def tool_access(points, axes, fixture_boxes, tool_length_mm, holder_radius_mm):
    from .cam import box, intersects_segment_box

    require(1 <= len(points) == len(axes) <= 20000, "Tool pose count")
    length = number(tool_length_mm, "tool length", 0.01, 1000)
    radius = number(holder_radius_mm, "holder radius", 0.01, 1000)
    boxes = [box(b, "fixture") for b in fixture_boxes]
    blocked = []
    for i, (p, a) in enumerate(zip(points, axes)):
        p = np.asarray(vector(p, 3, "TCP"))
        a = np.asarray(vector(a, 3, "axis", -1, 1))
        norm = np.linalg.norm(a)
        require(norm > 1e-9, "Zero axis")
        a /= norm
        end = p + a * length
        for j, (lo, hi) in enumerate(boxes):
            expanded = (np.asarray(lo) - radius, np.asarray(hi) + radius)
            if intersects_segment_box(p, end, expanded):
                blocked.append({"pose": i, "fixture": j})
    return {
        "blocked": blocked,
        "sampled_pose_pass": not blocked,
        "qualified_for_machine": False,
        "scope": "conservative capsule vs fixture AABB at sampled poses only",
    }
