"""Bounded production planning checks; never issue machine release."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, integer, vector, digest
from .cad import build


def topology_audit(document, mesh_tolerance_mm=0.1):
    """Exact B-rep quantities plus mesh manifold edge incidence."""
    tol = number(mesh_tolerance_mm, "mesh tolerance", 0.001, 10)
    shape, _ = build(document["features"], document.get("parameters"))
    vertices, triangles = shape.tessellate(tol)
    require(len(triangles) <= 500000, "Mesh audit triangle budget")
    # Merge coincident tessellation vertices at a tolerance far below the
    # tessellation error; this does not repair the underlying B-rep.
    eps = min(tol * 1e-4, 1e-6)
    ids = {}
    index = []
    coords = []
    for v in vertices:
        p = (v.x, v.y, v.z)
        key = tuple(round(a / eps) for a in p)
        if key not in ids:
            ids[key] = len(coords)
            coords.append(p)
        index.append(ids[key])
    edges = {}
    degenerate = 0
    vol = 0.0
    area = 0.0
    pts = np.array(coords)
    for tri in triangles:
        a, b, c = [index[i] for i in tri]
        if len({a, b, c}) < 3:
            degenerate += 1
            continue
        p, q, r = pts[[a, b, c]]
        cross = np.cross(q - p, r - p)
        ar = np.linalg.norm(cross) / 2
        if ar <= eps**2:
            degenerate += 1
            continue
        area += ar
        vol += float(p @ np.cross(q, r)) / 6
        for u, v in ((a, b), (b, c), (c, a)):
            key = tuple(sorted((u, v)))
            count, direction = edges.get(key, (0, 0))
            edges[key] = (count + 1, direction + (1 if u < v else -1))
    boundary = sum(count == 1 for count, d in edges.values())
    nonmanifold = sum(count > 2 for count, d in edges.values())
    inconsistent = sum(count == 2 and d != 0 for count, d in edges.values())
    exact = shape.Volume()
    return {
        "document_sha256": digest(document),
        "solid_count": len(shape.Solids()),
        "valid_brep": shape.isValid(),
        "brep_volume_mm3": exact,
        "mesh_signed_volume_mm3": vol,
        "relative_mesh_volume_error": abs(abs(vol) - exact) / exact,
        "mesh_area_mm2": area,
        "brep_area_mm2": shape.Area(),
        "triangles": len(triangles),
        "boundary_edges": boundary,
        "nonmanifold_edges": nonmanifold,
        "inconsistent_edges": inconsistent,
        "degenerate_triangles": degenerate,
        "mesh_screen_pass": bool(triangles) and boundary == nonmanifold == inconsistent == degenerate == 0,
        "release_authorized": False,
        "scope": "mesh incidence and volume diagnostic; not a CAD healing or self-intersection guarantee",
    }


def turning_stock(stock_diameter_mm, profile, radial_pass_mm, allowance_mm=0):
    """Generate radial depth-stage envelopes for an axisymmetric stepped blank.

    Deliberately no controller code or tooling collision claim. Each section
    is a constant diameter cylinder; abrupt shoulders require a separate tool
    nose/access and approach verification.
    """
    dia = number(stock_diameter_mm, "stock diameter", 0.01, 1e5)
    depth = number(radial_pass_mm, "radial pass", 0.001, 1e4)
    allowance = number(allowance_mm, "radial allowance", 0, 1e3)
    require(isinstance(profile, list) and 1 <= len(profile) <= 500, "Turning profile section count")
    out = []
    removed = 0.0
    previous = None
    for row in profile:
        z0 = number(row["z_start_mm"], "start")
        z1 = number(row["z_end_mm"], "end")
        require(
            z1 > z0 and (previous is None or abs(z0 - previous) <= 1e-8), "Contiguous ordered axial sections required"
        )
        target = number(row["diameter_mm"], "target diameter", 0.001, dia) + 2 * allowance
        require(target <= dia, "Finished envelope plus allowance exceeds stock")
        passes = math.ceil((dia - target) / (2 * depth))
        require(passes <= 500, "Radial stage budget")
        stages = [max(target, dia - 2 * depth * i) for i in range(1, passes + 1)]
        removal = math.pi / 4 * (dia**2 - target**2) * (z1 - z0)
        removed += removal
        out.append(
            {
                "z_start_mm": z0,
                "z_end_mm": z1,
                "rough_diameter_mm": target,
                "radial_stages_diameter_mm": stages,
                "removed_volume_mm3": removal,
            }
        )
        previous = z1
    return {
        "sections": out,
        "removed_volume_mm3": removed,
        "release_authorized": False,
        "scope": "axisymmetric stepped turning depth envelope; no tool-nose compensation, access, shoulder clearance, feeds or NC release",
    }


def sheet_nesting(sheet_mm, parts, gap_mm=0, edge_mm=0):
    """Deterministic rectangular shelf packing with grain-aware rotation.

    The result is a feasible placement heuristic, not a global optimum.
    """
    W, H = vector(sheet_mm, 2, "sheet size", 0.01, 1e5)
    g = number(gap_mm, "gap", 0, 1e4)
    e = number(edge_mm, "edge", 0, 1e4)
    require(W > 2 * e and H > 2 * e, "No usable sheet area")
    require(isinstance(parts, list) and 1 <= len(parts) <= 300, "Part types")
    items = []
    seen = set()
    for row in parts:
        key = row["id"]
        require(isinstance(key, str) and key and key not in seen, "Unique part ID required")
        seen.add(key)
        w, h = vector(row["size_mm"], 2, "part size", 0.01, 1e5)
        rotate = row.get("allow_rotate", False)
        require(type(rotate) is bool, "Rotation permission must be boolean")
        qty = integer(row.get("quantity", 1), "quantity", 1, 1000)
        require(len(items) + qty <= 2000, "Packing item budget")
        items.extend((key, j, w, h, rotate) for j in range(qty))
    items.sort(key=lambda v: (-max(v[2], v[3]), -v[2] * v[3], v[0], v[1]))
    shelves = []
    placed = []
    unplaced = []
    for key, j, w, h, rotate in items:
        orientations = [(w, h, False)] + ([(h, w, True)] if rotate and w != h else [])
        choices = []
        for k, s in enumerate(shelves):
            for a, b, rot in orientations:
                if b <= s["height"] and s["next_x"] + a <= W - e:
                    choices.append((W - e - s["next_x"] - a, k, a, b, rot))
        if choices:
            _, k, a, b, rot = min(choices)
            s = shelves[k]
        else:
            y = e if not shelves else shelves[-1]["y"] + shelves[-1]["height"] + g
            fits = [(b, a, rot) for a, b, rot in orientations if e + a <= W - e and y + b <= H - e]
            if not fits:
                unplaced.append({"id": key, "instance": j})
                continue
            b, a, rot = min(fits)
            s = {"y": y, "height": b, "next_x": e}
            shelves.append(s)
        placed.append(
            {
                "id": key,
                "instance": j,
                "x_mm": s["next_x"],
                "y_mm": s["y"],
                "width_mm": a,
                "height_mm": b,
                "rotated": rot,
            }
        )
        s["next_x"] += a + g
    return {
        "placements": placed,
        "unplaced": unplaced,
        "utilization": sum(p["width_mm"] * p["height_mm"] for p in placed) / (W * H),
        "all_placed": not unplaced,
        "release_authorized": False,
        "scope": "rectangular shelf packing with clearance; no irregular shapes, common lines, kerf or thermal distortion optimization",
    }
