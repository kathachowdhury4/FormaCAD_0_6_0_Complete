"""Conservative topology correspondence and bounded surface/nesting proposals."""

from __future__ import annotations
import math
import numpy as np
import cadquery as cq
from scipy.optimize import linear_sum_assignment
from .core import require, number, integer, digest, vector
from .direct import face_signatures
from .industrial_geometry import nurbs_surface
from .cad import polygon


def face_correspondence(before, after, center_tolerance_mm=2.0, area_relative_tolerance=0.25, ambiguity_margin=0.05):
    """One-to-one face candidate correspondence; ambiguous identities stay unresolved."""
    center = number(center_tolerance_mm, "center tolerance", 1e-8, 1e5)
    area = number(area_relative_tolerance, "area tolerance", 1e-8, 1)
    margin = number(ambiguity_margin, "ambiguity margin", 1e-6, 1)
    a = face_signatures(before)["faces"]
    b = face_signatures(after)["faces"]
    require(len(a) * len(b) <= 250000, "Topology correspondence budget")
    n, m = len(a), len(b)
    costs = np.full((n, m), np.inf)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if x["surface"] != y["surface"]:
                continue
            cd = np.linalg.norm(np.array(x["center_mm"]) - y["center_mm"]) / center
            ad = abs(x["area_mm2"] - y["area_mm2"]) / max(x["area_mm2"], y["area_mm2"]) / area
            if cd > 1 or ad > 1:
                continue
            if "normal" in x and np.dot(x["normal"], y["normal"]) < 0.99:
                continue
            costs[i, j] = (cd + ad) / 2
    matrix = np.full((n, m + n), 2.0)
    matrix[:, :m] = np.where(np.isfinite(costs), costs, 1e6)
    ii, jj = linear_sum_assignment(matrix)
    matched = []
    unresolved = []
    used = set()
    for i, j in zip(ii, jj):
        if j >= m or not np.isfinite(costs[i, j]):
            unresolved.append({"before": a[i]["signature"], "reason": "no_candidate"})
            continue
        alternatives = np.r_[np.delete(costs[i, :], j), np.delete(costs[:, j], i)]
        if len(alternatives) and np.min(alternatives) <= costs[i, j] + margin:
            unresolved.append({"before": a[i]["signature"], "reason": "ambiguous_correspondence"})
            continue
        matched.append(
            {
                "before": a[i]["signature"],
                "after": b[j]["signature"],
                "cost": float(costs[i, j]),
                "exact_signature": a[i]["signature"] == b[j]["signature"],
            }
        )
        used.add(j)
    return {
        "before_sha256": digest(before),
        "after_sha256": digest(after),
        "matches": matched,
        "unresolved_before": unresolved,
        "unmatched_after": [r["signature"] for j, r in enumerate(b) if j not in used],
        "all_resolved": not unresolved and len(used) == m,
        "scope": "Advisory geometric matching only; split/merged faces and changed design intent require review.",
        "release_authorized": False,
    }


def surface_ball_raster(surface, u_count, v_count, radius_mm, normal_side=1):
    """NURBS ball-center raster proposal with sampled offset singularity screening."""
    require(
        isinstance(surface, dict)
        and set(surface) == {"control_points", "weights", "u_knots", "v_knots", "u_degree", "v_degree"},
        "Surface fields",
    )
    nu = integer(u_count, "U samples", 2, 100)
    nv = integer(v_count, "V passes", 2, 100)
    radius = number(radius_mm, "ball radius", 1e-5, 1000)
    require(type(normal_side) is int and normal_side in (-1, 1), "Normal side must be ±1")
    du = integer(surface["u_degree"], "U degree", 1, 5)
    dv = integer(surface["v_degree"], "V degree", 1, 5)
    uk = surface["u_knots"]
    vk = surface["v_knots"]
    require(len(uk) > 2 * du and len(vk) > 2 * dv, "Knot count")
    u = np.linspace(uk[du], uk[-du - 1], nu)
    v = np.linspace(vk[dv], vk[-dv - 1], nv)
    params = [[float(x), float(y)] for y in v for x in u]
    rows = nurbs_surface(**surface, parameters=params)["samples"]
    passes = []
    issues = []
    max_chord = 0.0
    for j in range(nv):
        path = []
        for i, r in enumerate(rows[j * nu : (j + 1) * nu]):
            if not r["regular"] or not r["two_sided_c2_at_knot"]:
                issues.append({"uv": r["uv"], "reason": "irregular_or_low_continuity"})
                continue
            H = r["mean_curvature_per_mm"]
            K = r["gaussian_curvature_per_mm2"]
            delta = math.sqrt(max(0, H * H - K))
            principal = [H + delta, H - delta]
            if any(1 - normal_side * radius * k <= 1e-6 for k in principal):
                issues.append({"uv": r["uv"], "reason": "offset_focal_or_curvature_limit"})
            center = r["point_mm"] + normal_side * radius * r["normal"]
            path.append(
                {
                    "uv": r["uv"],
                    "contact_mm": r["point_mm"],
                    "ball_center_mm": center,
                    "normal": normal_side * r["normal"],
                }
            )
        if j % 2:
            path.reverse()
        for a, b in zip(path, path[1:]):
            max_chord = max(max_chord, float(np.linalg.norm(a["ball_center_mm"] - b["ball_center_mm"])))
        passes.append(path)
    return {
        "passes": passes,
        "sample_issues": issues,
        "max_sample_chord_mm": max_chord,
        "local_sample_screen_pass": not issues,
        "release_authorized": False,
        "scope": "Untrimmed regular patch ball centers; no global gouge, holder, machine-axis or chord-error certification.",
    }


def polygon_nesting(sheet_mm, parts, gap_mm, edge_mm, grid_mm=2, attempt_budget=4000):
    """Irregular planar nesting with exact CAD face overlap/distance at candidate poses."""
    W, H = vector(sheet_mm, 2, "sheet", 0.001, 1e5)
    gap = number(gap_mm, "gap", 0.001, 1e3)
    edge = number(edge_mm, "edge", 0, 1e3)
    step = number(grid_mm, "search pitch", 0.01, 1e4)
    budget = integer(attempt_budget, "placement work budget", 1, 20000)
    require(isinstance(parts, list) and 1 <= len(parts) <= 50, "Part families")
    shapes = []
    ids = set()
    for row in parts:
        id = row["id"]
        require(isinstance(id, str) and id and id not in ids, "Duplicate part ID")
        ids.add(id)
        pts = polygon(row["polygon"])
        require(len(pts) <= 100, "Polygon complexity")
        face = cq.Face.makeFromWires(cq.Wire.makePolygon([cq.Vector(x, y, 0) for x, y in pts], close=True))
        require(face.isValid() and face.Area() > 1e-8, "Invalid polygon face")
        qty = integer(row.get("quantity", 1), "quantity", 1, 100)
        angles = row.get("angles_deg", [0, 90, 180, 270])
        require(isinstance(angles, list) and 1 <= len(angles) <= 12, "Orientation count")
        variants = []
        for angle in angles:
            angle = number(angle, "rotation", -360, 360)
            f = face.rotate((0, 0, 0), (0, 0, 1), angle)
            b = f.BoundingBox()
            theta = math.radians(angle)
            rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
            outline = np.array(pts) @ rotation.T - np.array([b.xmin, b.ymin])
            variants.append((angle, f.translate((-b.xmin, -b.ymin, 0)), b.xlen, b.ylen, outline))
        shapes.extend((id, i, face.Area(), variants) for i in range(qty))
    require(len(shapes) <= 100, "Total parts budget")
    shapes.sort(key=lambda x: -x[2])
    placed = []
    records = []
    missing = []
    attempts = 0
    for id, idx, area, variants in shapes:
        found = False
        for angle, f, w, h, outline in variants:
            if found or attempts >= budget:
                break
            if w + 2 * edge > W + 1e-8 or h + 2 * edge > H + 1e-8:
                continue
            nx = math.floor((W - 2 * edge - w) / step) + 1
            ny = math.floor((H - 2 * edge - h) / step) + 1
            for j in range(ny):
                if found or attempts >= budget:
                    break
                for i in range(nx):
                    if attempts >= budget:
                        break
                    attempts += 1
                    x = edge + i * step
                    y = edge + j * step
                    candidate = f.translate((x, y, 0))
                    # Exact topology distance alone can miss nested faces; also reject positive overlap.
                    if any(candidate.distance(q) < gap - 1e-7 or candidate.intersect(q).Area() > 1e-8 for q in placed):
                        continue
                    placed.append(candidate)
                    records.append(
                        {
                            "id": id,
                            "instance": idx,
                            "rotation_deg": angle,
                            "translation_mm": [x, y],
                            "outline_mm": outline + np.array([x, y]),
                            "area_mm2": area,
                        }
                    )
                    found = True
                    break
        if not found:
            missing.append({"id": id, "instance": idx, "reason": "budget_or_no_grid_placement"})
    return {
        "placements": records,
        "unplaced": missing,
        "attempts": attempts,
        "all_placed": not missing,
        "utilization": sum(r["area_mm2"] for r in records) / (W * H),
        "release_authorized": False,
        "scope": "Grid-search irregular planar polygons, supplied allowed orientations, exact face distance and overlap checks; not globally optimal.",
    }
