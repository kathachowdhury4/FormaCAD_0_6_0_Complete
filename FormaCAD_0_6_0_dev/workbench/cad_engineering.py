"""Independent CAD engineering workflows: routing, change verification, BOM and reverse engineering."""

from __future__ import annotations
import math
import numpy as np
import cadquery as cq
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
from .cad import build, properties, mesh, shape_of
from .core import require, number, integer, vector, clean, digest, InputError


def pipe_route(points, outer_diameter_mm, wall_mm, bend_radius_mm, density_kg_m3=7850):
    """Constant-radius tangent elbows and swept annular section, no fabricated bend qualification."""
    require(isinstance(points, list) and 2 <= len(points) <= 100, "Route point count")
    p = np.asarray([vector(q, 3, "route point") for q in points])
    d = number(outer_diameter_mm, "outer diameter", 0.01, 1e4)
    r = d / 2
    t = number(wall_mm, "wall", 0.001, r - 1e-6)
    R = number(bend_radius_mm, "centerline bend radius", r + 1e-6, 1e5)
    segments = np.diff(p, axis=0)
    length = np.linalg.norm(segments, axis=1)
    require(np.all(length > 1e-7), "Coincident route points")
    unit = segments / length[:, None]
    setback = np.zeros(len(p))
    bends = {}
    for i in range(1, len(p) - 1):
        u, v = unit[i - 1], unit[i]
        theta = math.acos(float(np.clip(u @ v, -1, 1)))
        if theta < 1e-7:
            continue
        require(theta < math.pi - 1e-5, "Route reverses direction")
        a = R * math.tan(theta / 2)
        setback[i] = a
        before = p[i] - a * u
        after = p[i] + a * v
        normal = (v - (v @ u) * u) / math.sin(theta)
        center = before + R * normal
        mid = center + R * (-normal * math.cos(theta / 2) + u * math.sin(theta / 2))
        bends[i] = (before, mid, after, theta)
    require(
        np.all(length - setback[:-1] - setback[1:] > 1e-7),
        "Bend tangents overlap: increase segment length or reduce radius",
    )
    edges = []
    cursor = p[0]
    rows = []
    centerline = 0.0

    def V(q):
        return cq.Vector(*map(float, q))

    for i in range(1, len(p)):
        end = bends[i][0] if i in bends else p[i]
        if np.linalg.norm(end - cursor) > 1e-8:
            seg = float(np.linalg.norm(end - cursor))
            centerline += seg
            edges.append(cq.Edge.makeLine(V(cursor), V(end)))
            rows.append({"kind": "straight", "length_mm": seg})
        if i in bends:
            a, m, b, theta = bends[i]
            edges.append(cq.Edge.makeThreePointArc(V(a), V(m), V(b)))
            arc = R * theta
            centerline += arc
            cursor = b
            rows.append({"kind": "elbow", "angle_deg": math.degrees(theta), "radius_mm": R, "length_mm": arc})
        else:
            cursor = p[i]
    wire = cq.Wire.assembleEdges(edges)
    plane = cq.Plane(origin=tuple(p[0]), normal=tuple(unit[0]))
    try:
        solid = shape_of(cq.Workplane(plane).circle(r).circle(r - t).sweep(wire, isFrenet=False))
    except Exception as exc:
        raise InputError("Pipe sweep failed or self-intersects") from exc
    expected = math.pi * (r * r - (r - t) ** 2) * centerline
    require(
        abs(solid.Volume() - expected) <= max(1e-5, expected * 1e-5),
        "Pipe volume inconsistent with centerline; possible route overlap",
    )
    return {
        "centerline_length_mm": centerline,
        "bend_schedule": rows,
        "properties": properties(solid, density_kg_m3),
        "mesh": mesh(solid),
        "qualified": False,
    }


def model_difference(before, after, tolerance_mm3=0.001):
    """Exact Boolean volume comparison for two solids in the same coordinate frame."""
    a, _ = build(before["features"], before.get("parameters"))
    b, _ = build(after["features"], after.get("parameters"))
    tol = number(tolerance_mm3, "volume tolerance", 1e-10, 1e9)
    added = b.cut(a).Volume()
    removed = a.cut(b).Volume()
    common = a.intersect(b).Volume()
    require(
        abs(a.Volume() - common - removed) <= max(tol, 1e-7 * a.Volume())
        and abs(b.Volume() - common - added) <= max(tol, 1e-7 * b.Volume()),
        "Boolean volume reconciliation failed",
    )
    return {
        "before_mm3": a.Volume(),
        "after_mm3": b.Volume(),
        "added_mm3": added,
        "removed_mm3": removed,
        "common_mm3": common,
        "changed": added + removed > tol,
        "before_sha256": digest(before),
        "after_sha256": digest(after),
        "invalidates_cam": added + removed > tol,
    }


def design_check(document, rules):
    """Explicit model checks and evidence; not a jurisdictional engineering certification."""
    require(isinstance(rules, list) and 1 <= len(rules) <= 100, "Rule count")
    solid, history = build(document["features"], document.get("parameters"))
    p = properties(solid, document.get("density", 7850))
    values = {k: p[k] for k in ("volume_mm3", "area_mm2", "mass_kg", "solids", "faces", "edges")}
    values.update(zip(("width_mm", "depth_mm", "height_mm"), p["dimensions_mm"]))
    rows = []
    seen = set()
    for rule in rules:
        key = rule["id"]
        metric = rule["metric"]
        require(isinstance(key, str) and key not in seen and metric in values, "Rule identity or metric")
        seen.add(key)
        lo = number(rule["min"], "minimum", -1e15, 1e15)
        hi = number(rule["max"], "maximum", lo, 1e15)
        value = values[metric]
        rows.append({"id": key, "metric": metric, "measured": value, "min": lo, "max": hi, "pass": lo <= value <= hi})
    return {
        "rules": rows,
        "all_pass": all(r["pass"] for r in rows),
        "revision_sha256": digest(document),
        "qualified": False,
    }


def assembly_bom(components):
    """Nested assembly quantities and mass rollup; detects recursion and duplicate part definitions."""
    require(isinstance(components, list) and 1 <= len(components) <= 200, "Component definition count")
    definitions = {}
    for c in components:
        key = c["id"]
        require(isinstance(key, str) and key not in definitions, "Duplicate component ID")
        definitions[key] = c
        require(("document" in c) != ("children" in c), "Either part document or subassembly children required")
    referenced = set()
    for c in components:
        for child in c.get("children", []):
            require(child["id"] in definitions, "Unknown component reference")
            referenced.add(child["id"])
    roots = set(definitions) - referenced
    require(bool(roots), "No root: cyclic assembly")
    sums = {}
    masses = {}
    visited = set()

    def walk(key, mult, path):
        require(key not in path and len(path) < 30 and mult <= 1e9, "Cyclic or oversized assembly")
        visited.add(key)
        c = definitions[key]
        if "document" in c:
            if key not in masses:
                s, _ = build(c["document"]["features"], c["document"].get("parameters"))
                masses[key] = properties(s, c.get("density_kg_m3", 7850))["mass_kg"]
            sums[key] = sums.get(key, 0) + mult
        else:
            require(1 <= len(c["children"]) <= 200, "Child count")
            for child in c["children"]:
                walk(child["id"], mult * integer(child.get("quantity", 1), "quantity", 1, 100000), path | {key})

    for root in sorted(roots):
        walk(root, 1, set())
    require(len(visited) == len(definitions), "Disconnected cyclic assembly")
    rows = [
        {"id": k, "quantity": v, "unit_mass_kg": masses[k], "total_mass_kg": v * masses[k]}
        for k, v in sorted(sums.items())
    ]
    return {"roots": sorted(roots), "bom": rows, "total_mass_kg": sum(r["total_mass_kg"] for r in rows)}


def sphere_fit(points, tolerance_mm=0.05):
    """Geometric sphere least squares with residual and conditioning diagnostics."""
    require(isinstance(points, list) and 6 <= len(points) <= 100000, "Scan point count")
    p = np.array([vector(x, 3, "scan point") for x in points])
    origin = p.mean(axis=0)
    q = p - origin
    a = np.column_stack((2 * q, np.ones(len(q))))
    b = np.sum(q * q, axis=1)
    z, _, rank, s = np.linalg.lstsq(a, b, rcond=None)
    require(rank == 4 and s[-1] > s[0] * 1e-10, "Scan coverage insufficient for sphere")
    r2 = z[3] + z[:3] @ z[:3]
    require(r2 > 0, "Invalid fitted sphere")
    result = least_squares(
        lambda v: np.linalg.norm(q - v[:3], axis=1) - v[3],
        np.r_[z[:3], math.sqrt(r2)],
        bounds=([-np.inf] * 3 + [1e-9], [np.inf] * 4),
        max_nfev=100,
    )
    require(result.success, "Sphere fit convergence failed")
    dev = result.fun
    tol = number(tolerance_mm, "fit tolerance", 1e-7, 1e5)
    center = result.x[:3] + origin
    radius = result.x[3]
    return clean(
        {
            "center_mm": center,
            "radius_mm": radius,
            "rms_mm": float(np.sqrt(np.mean(dev * dev))),
            "max_error_mm": float(max(abs(dev))),
            "fit_pass": bool(max(abs(dev)) <= tol),
            "candidate_feature": {"type": "sphere", "at": center, "radius": radius},
            "source": "scan least squares; fit confidence is not dimensional inspection certification",
        }
    )


def scan_registration(reference, observed, max_iterations=40, trim_fraction=0.9, tolerance_mm=0.0001):
    """Trimmed point-to-point ICP, local rigid registration with no scale fitting."""
    require(6 <= len(reference) <= 50000 and 6 <= len(observed) <= 50000, "Scan point budget")
    a = np.array([vector(p, 3, "reference") for p in reference])
    b = np.array([vector(p, 3, "observed") for p in observed])
    require(
        np.linalg.matrix_rank(a - a.mean(0)) >= 2 and np.linalg.matrix_rank(b - b.mean(0)) >= 2, "Degenerate point sets"
    )
    n = integer(max_iterations, "iteration budget", 1, 100)
    frac = number(trim_fraction, "trim fraction", 0.5, 1)
    tol = number(tolerance_mm, "convergence tolerance", 1e-8, 1)
    tree = cKDTree(a)
    rotation = np.eye(3)
    translation = a.mean(0) - b.mean(0)
    history = []
    converged = False
    for _ in range(n):
        aligned = b @ rotation.T + translation
        dist, idx = tree.query(aligned)
        keep = np.argsort(dist)[: max(6, int(len(b) * frac))]
        x = aligned[keep]
        y = a[idx[keep]]
        xc = x.mean(0)
        yc = y.mean(0)
        require(
            np.linalg.matrix_rank(x - xc) >= 2 and np.linalg.matrix_rank(y - yc) >= 2,
            "Correspondence coverage insufficient",
        )
        u, _, vt = np.linalg.svd((x - xc).T @ (y - yc))
        R = vt.T @ u.T
        if np.linalg.det(R) < 0:
            vt[-1] *= -1
            R = vt.T @ u.T
        T = yc - R @ xc
        rotation = R @ rotation
        translation = R @ translation + T
        rms = float(np.sqrt(np.mean(dist[keep] ** 2)))
        history.append(rms)
        if np.linalg.norm(T) <= tol and np.linalg.norm(R - np.eye(3)) <= tol:
            converged = True
            break
    d, _ = tree.query(b @ rotation.T + translation)
    return clean(
        {
            "rotation": rotation,
            "translation_mm": translation,
            "converged": converged,
            "rms_all_mm": float(np.sqrt(np.mean(d * d))),
            "max_error_mm": float(d.max()),
            "iteration_rms_mm": history,
            "scope": "local ICP; symmetric/repeated geometry may have multiple solutions",
        }
    )


def multi_bend_sheet(width_mm, thickness_mm, flanges_mm, bends, k_factor=0.33):
    """Planar chain of tangent cylindrical bends, constant thickness and width.

    Flanges are straight tangent lengths, bends are signed degrees and inner
    radii. Flat length is straight lengths plus neutral-axis allowance.
    """
    width = number(width_mm, "sheet width", 0.01, 1e5)
    t = number(thickness_mm, "sheet thickness", 0.001, 100)
    require(
        isinstance(flanges_mm, list)
        and isinstance(bends, list)
        and 1 <= len(bends) <= 30
        and len(flanges_mm) == len(bends) + 1,
        "Bend sequence",
    )
    flanges = [number(v, "straight flange length", 0.001, 1e5) for v in flanges_mm]
    k = number(k_factor, "K factor", 0, 1)
    pt = np.zeros(2)
    heading = 0.0
    edges = []
    rows = []
    flat = 0.0
    mid_length = 0.0

    def vec(v):
        return cq.Vector(float(v[0]), float(v[1]), 0)

    for i, length in enumerate(flanges):
        u = np.array([math.cos(heading), math.sin(heading)])
        end = pt + length * u
        edges.append(cq.Edge.makeLine(vec(pt), vec(end)))
        pt = end
        flat += length
        mid_length += length
        if i >= len(bends):
            continue
        angle = math.radians(number(bends[i]["angle_deg"], "bend angle", -179.9, 179.9))
        require(abs(angle) > 1e-6, "Zero bend angle")
        radius = number(bends[i]["inner_radius_mm"], "inner radius", 0.001, 1e5)
        mid = radius + t / 2
        sign = math.copysign(1, angle)
        n = np.array([-u[1], u[0]]) * sign
        center = pt + mid * n

        def rotate(v, a):
            return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ v

        half = center + rotate(pt - center, angle / 2)
        end = center + rotate(pt - center, angle)
        edges.append(cq.Edge.makeThreePointArc(vec(pt), vec(half), vec(end)))
        allowance = (radius + k * t) * abs(angle)
        rows.append(
            {
                "bend": i + 1,
                "angle_deg": math.degrees(angle),
                "inner_radius_mm": radius,
                "bend_allowance_mm": allowance,
                "flat_bend_center_mm": flat + allowance / 2,
            }
        )
        flat += allowance
        mid_length += mid * abs(angle)
        heading += angle
        pt = end
    wire = cq.Wire.assembleEdges(edges)
    # Initial travel is +X; rectangle thickness lies in the XY bend plane,
    # width lies along global Z throughout the planar sweep.
    plane = cq.Plane(origin=(0, 0, 0), xDir=(0, 1, 0), normal=(1, 0, 0))
    try:
        solid = shape_of(cq.Workplane(plane).rect(t, width).sweep(wire, isFrenet=False))
    except Exception as exc:
        raise InputError("Multi-bend sheet sweep failed") from exc
    expected = mid_length * t * width
    require(
        abs(solid.Volume() - expected) <= max(1e-6, expected * 1e-6),
        "Sheet volume mismatch; potential self-intersection",
    )
    return {
        "flat_length_mm": flat,
        "flat_width_mm": width,
        "bend_table": rows,
        "properties": properties(solid),
        "mesh": mesh(solid),
        "qualified": False,
        "scope": "single planar bend chain with tangent-length flanges; no reliefs, branching flanges, springback or tooling sequence qualification",
    }


def housing_draft_screen(document, pull_axis=(0, 0, 1), minimum_draft_deg=2, samples_per_face=5):
    """Sample face normals relative to a mold pull direction.

    Reports draft bands only; visibility, mold parting, undercut topology and
    tooling design remain distinct manufacturing constraints.
    """
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Pnt2d
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON

    solid, _ = build(document["features"], document.get("parameters"))
    axis = np.array(vector(pull_axis, 3, "pull axis"))
    require(np.linalg.norm(axis) > 1e-9, "Pull axis")
    axis /= np.linalg.norm(axis)
    threshold = number(minimum_draft_deg, "draft minimum", 0, 45)
    n = integer(samples_per_face, "face sample density", 2, 15)
    require(len(solid.Faces()) * n * n <= 30000, "Draft sample budget")
    rows = []
    for i, face in enumerate(solid.Faces()):
        surf = BRepAdaptor_Surface(face.wrapped)
        vals = []
        for u in np.linspace(surf.FirstUParameter(), surf.LastUParameter(), n + 2)[1:-1]:
            for v in np.linspace(surf.FirstVParameter(), surf.LastVParameter(), n + 2)[1:-1]:
                classifier = BRepClass_FaceClassifier(face.wrapped, gp_Pnt2d(float(u), float(v)), 1e-7)
                if classifier.State() not in (TopAbs_IN, TopAbs_ON):
                    continue
                p = BRepLProp_SLProps(surf, float(u), float(v), 1, 1e-7)
                if not p.IsNormalDefined():
                    continue
                q = p.Normal()
                normal = np.array([q.X(), q.Y(), q.Z()])
                if face.wrapped.Orientation() == TopAbs_REVERSED:
                    normal = -normal
                vals.append(math.degrees(math.asin(float(np.clip(normal @ axis, -1, 1)))))
        if vals:
            rows.append(
                {
                    "face": i,
                    "sample_count": len(vals),
                    "min_signed_draft_deg": min(vals),
                    "max_signed_draft_deg": max(vals),
                    "below_absolute_minimum": sum(abs(v) < threshold for v in vals),
                }
            )
        else:
            rows.append({"face": i, "sample_count": 0, "unresolved": True})
    return {
        "faces": rows,
        "low_draft_faces": sum(r.get("below_absolute_minimum", 0) > 0 for r in rows),
        "unresolved_faces": sum(r.get("unresolved", False) for r in rows),
        "qualified": False,
        "scope": "sampled signed face normals, not a mold release or undercut proof",
    }


def harness_route(nodes, channels, circuits, obstacles=None):
    """Discrete cable harness routing with channel occupancy and continuity checks.

    Routes shortest available path on caller-supplied channel network, with
    no path through occupied obstacles, bundle-area limits and DC voltage drop.
    Does not solve continuous cable deformation or minimum-bend-radius geometry.
    """
    from heapq import heappop, heappush
    from .cam import box, intersects_segment_box

    require(
        2 <= len(nodes) <= 5000 and 1 <= len(channels) <= 10000 and 1 <= len(circuits) <= 1000, "Harness network budget"
    )
    coords = {}
    for n in nodes:
        key = n["id"]
        require(isinstance(key, str) and key not in coords, "Duplicate harness node")
        coords[key] = vector(n["xyz"], 3, "node coordinate")
    links = {}
    adj = {k: [] for k in coords}
    boxes = [box(x, "harness obstacle") for x in (obstacles or [])]
    require(len(boxes) <= 50, "Obstacle count")
    for channel in channels:
        key = channel["id"]
        a, b = channel["a"], channel["b"]
        require(
            isinstance(key, str) and key not in links and a in coords and b in coords and a != b, "Channel identity"
        )
        length = math.dist(coords[a], coords[b])
        require(length > 1e-7, "Zero channel length")
        area = number(channel["usable_area_mm2"], "channel usable area", 0.001, 1e6)
        radius = number(channel.get("clearance_mm", 0), "channel clearance", 0, 1e4)
        blocked = any(
            intersects_segment_box(coords[a], coords[b], ([x - radius for x in lo], [x + radius for x in hi]))
            for lo, hi in boxes
        )
        links[key] = {
            "ends": (a, b),
            "length": length,
            "area": area,
            "used": 0.0,
            "blocked": blocked,
            "clearance": radius,
        }
        if not blocked:
            adj[a].append((b, key))
            adj[b].append((a, key))
    rows = []
    seen = set()
    for c in circuits:
        ident = c["id"]
        a, b = c["from"], c["to"]
        require(ident not in seen and a in coords and b in coords and a != b, "Circuit identity or endpoint")
        seen.add(ident)
        outer = number(c["outer_diameter_mm"], "wire diameter", 0.001, 1000)
        conductor = number(c["conductor_area_mm2"], "conductor area", 0.000001, math.pi * outer**2 / 4)
        area = math.pi * outer**2 / 4
        current = number(c.get("current_a", 0), "current magnitude", 0, 1e6)
        resistivity = number(c.get("resistivity_ohm_m", 1.724e-8), "resistivity", 1e-12, 1)
        voltage_limit = number(c.get("voltage_drop_max_v", 1e6), "voltage drop limit", 0, 1e6)
        dist = {a: 0.0}
        prev = {}
        queue = [(0.0, a)]
        while queue:
            d, node = heappop(queue)
            if d > dist[node]:
                continue
            if node == b:
                break
            for nxt, k in adj[node]:
                e = links[k]
                if e["used"] + area > e["area"] + 1e-10:
                    continue
                gap = max(e["clearance"], outer / 2)
                if any(
                    intersects_segment_box(coords[node], coords[nxt], ([x - gap for x in lo], [x + gap for x in hi]))
                    for lo, hi in boxes
                ):
                    continue
                val = d + e["length"]
                if val < dist.get(nxt, float("inf")):
                    dist[nxt] = val
                    prev[nxt] = (node, k)
                    heappush(queue, (val, nxt))
        if b not in dist:
            rows.append({"id": ident, "routed": False, "reason": "No remaining feasible channel route"})
            continue
        route = [b]
        edges = []
        current_node = b
        while current_node != a:
            previous, key = prev[current_node]
            edges.append(key)
            route.append(previous)
            current_node = previous
        length = dist[b]
        resistance = resistivity * (length / 1000) / (conductor * 1e-6)
        drop = current * resistance
        if drop > voltage_limit:
            rows.append(
                {"id": ident, "routed": False, "reason": "Voltage drop exceeds bound", "estimated_drop_v": drop}
            )
            continue
        for key in edges:
            links[key]["used"] += area
        rows.append(
            {
                "id": ident,
                "routed": True,
                "node_path": route[::-1],
                "channel_path": edges[::-1],
                "length_mm": length,
                "resistance_ohm": resistance,
                "voltage_drop_v": drop,
                "copper_loss_w": current**2 * resistance,
            }
        )
    return {
        "circuits": rows,
        "channels": [
            {"id": k, "used_area_mm2": e["used"], "available_area_mm2": e["area"], "blocked": e["blocked"]}
            for k, e in links.items()
        ],
        "all_routed": all(x["routed"] for x in rows),
        "qualified": False,
        "scope": "greedy capacity-aware graph routing; no harness thermal/ampacity, bend, connector or electrical standard certification",
    }
