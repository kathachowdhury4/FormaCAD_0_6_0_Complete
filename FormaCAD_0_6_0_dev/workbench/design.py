"""Advanced design: constrained assemblies, analytic sheet metal, surfacing and frames.

Geometry comes from OpenCascade; assembly constraints are solved over SE(3)
using a bounded nonlinear least-squares system. Unresolved or colliding
assemblies are explicitly distinguished from solved assemblies.
"""

from __future__ import annotations
from copy import deepcopy
from itertools import combinations
import math
import numpy as np
import cadquery as cq
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .core import require, number, integer, vector, digest, InputError
from .cad import build, properties, mesh, shape_of


def _unit(raw, label):
    v = np.array(vector(raw, 3, label))
    n = np.linalg.norm(v)
    require(n > 1e-10, f"Degenerate {label}")
    return v / n


def _pose(part):
    t = np.array(vector(part.get("translation", [0, 0, 0]), 3, "translation"))
    r = np.array(vector(part.get("rotation_vector_deg", [0, 0, 0]), 3, "rotation vector", -360, 360)) * math.pi / 180
    return np.r_[t, r]


def constrained_assembly(parts, mates, tolerance_mm=0.001, tolerance_angle_deg=0.01):
    require(isinstance(parts, list) and 1 <= len(parts) <= 30, "Assembly part count")
    require(isinstance(mates, list) and len(mates) <= 200, "Mate count")
    tol = number(tolerance_mm, "linear tolerance", 1e-7, 10)
    atol = math.radians(number(tolerance_angle_deg, "angular tolerance", 1e-5, 10))
    originals = []
    initial = []
    ids = {}
    fixed = {}
    for i, p in enumerate(parts):
        identifier = p["id"]
        require(isinstance(identifier, str) and identifier not in ids, "Duplicate part ID")
        ids[identifier] = i
        s, _ = build(p["document"]["features"], p["document"].get("parameters"))
        originals.append(s)
        initial.append(_pose(p))
        if p.get("fixed", False):
            fixed[i] = initial[-1]
    require(bool(fixed), "At least one grounded component required")
    movable = [i for i in range(len(parts)) if i not in fixed]
    initial = np.array(initial)

    # Residual units are explicitly normalized; angular constraints use vector
    # difference/cross products rather than discontinuous Euler angles.
    def allposes(x):
        poses = initial.copy()
        if movable:
            poses[movable] = np.reshape(x, (-1, 6))
        return poses

    def local(p, anchor, axis):
        rot = Rotation.from_rotvec(p[3:])
        return rot.apply(anchor) + p[:3], rot.apply(axis)

    prepared = []
    for m in mates:
        require(m["a"] in ids and m["b"] in ids and m["a"] != m["b"], "Invalid mate component")
        kind = m["kind"]
        require(
            kind in ("coincident", "distance", "parallel", "perpendicular", "concentric", "plane", "angle"),
            "Unsupported mate",
        )
        pa = np.array(vector(m.get("point_a", [0, 0, 0]), 3, "anchor A"))
        pb = np.array(vector(m.get("point_b", [0, 0, 0]), 3, "anchor B"))
        na = _unit(m.get("axis_a", [0, 0, 1]), "axis A")
        nb = _unit(m.get("axis_b", [0, 0, 1]), "axis B")
        prepared.append((ids[m["a"]], ids[m["b"]], kind, pa, pb, na, nb, m))

    def residual(x):
        poses = allposes(x)
        out = []
        for a, b, k, pa, pb, na, nb, m in prepared:
            p, u = local(poses[a], pa, na)
            q, v = local(poses[b], pb, nb)
            d = q - p
            if k == "coincident":
                out.extend(d / tol)
            elif k == "distance":
                out.append((np.linalg.norm(d) - number(m["distance_mm"], "mate distance", 0, 1e6)) / tol)
            elif k == "parallel":
                out.extend((u - v if m.get("aligned", True) else u + v) / atol)
            elif k == "perpendicular":
                out.append(np.dot(u, v) / atol)
            elif k == "angle":
                out.append((np.dot(u, v) - math.cos(math.radians(number(m["angle_deg"], "angle", 0, 180)))) / atol)
            elif k == "concentric":
                out.extend((u - v if m.get("aligned", True) else u + v) / atol)
                out.extend((d - u * np.dot(d, u)) / tol)
            elif k == "plane":
                out.extend((u + v if m.get("opposed", True) else u - v) / atol)
                out.append((np.dot(d, u) - number(m.get("offset_mm", 0), "plane offset")) / tol)
        return np.array(out or [0.0])

    x0 = initial[movable].ravel()
    if movable:
        result = least_squares(residual, x0, max_nfev=1000, xtol=1e-11, ftol=1e-11, gtol=1e-11)
        poses = allposes(result.x)
        res = result.fun
        singular = np.linalg.svd(result.jac, compute_uv=False)
        rank = int(np.sum(singular > max(1e-6, (singular[0] if len(singular) else 0) * 1e-8)))
        success = result.success
    else:
        poses = initial
        res = residual([])
        rank = 0
        success = True
    unsolved = 6 * len(movable) - rank
    normalized = float(np.max(np.abs(res)))
    placed = []
    records = []
    for p, s, pose in zip(parts, originals, poses):
        angle = np.linalg.norm(pose[3:])
        if angle > 1e-12:
            s = s.rotate((0, 0, 0), tuple(pose[3:] / angle), math.degrees(angle))
        s = s.translate(tuple(pose[:3]))
        placed.append(s)
        records.append(
            {
                "id": p["id"],
                "translation": pose[:3].tolist(),
                "rotation_vector_deg": np.degrees(pose[3:]).tolist(),
                "properties": properties(s),
                "mesh": mesh(s),
            }
        )
    conflicts = []
    for a, b in combinations(range(len(parts)), 2):
        v = placed[a].intersect(placed[b]).Volume()
        if v > 1e-6:
            conflicts.append({"a": parts[a]["id"], "b": parts[b]["id"], "overlap_mm3": v})
    return {
        "components": records,
        "mate_pass": bool(success and normalized <= 1),
        "max_normalized_residual": normalized,
        "remaining_dof": unsolved,
        "interferences": conflicts,
        "clearance_pass": not conflicts,
        "status": "solved" if success and normalized <= 1 and not unsolved and not conflicts else "review_required",
    }


def configurations(document, variants):
    require(isinstance(variants, list) and 1 <= len(variants) <= 100, "Configuration count")
    keys = set(document.get("parameters", {}))
    seen = set()
    rows = []
    for v in variants:
        name = v["name"]
        require(isinstance(name, str) and name and name not in seen, "Configuration name conflict")
        seen.add(name)
        changes = v.get("parameters", {})
        require(isinstance(changes, dict) and set(changes) <= keys, "Unknown configuration parameter")
        d = deepcopy(document)
        d["parameters"] = {**d.get("parameters", {}), **changes}
        try:
            s, h = build(d["features"], d["parameters"])
            rows.append(
                {
                    "name": name,
                    "status": "valid",
                    "properties": properties(s),
                    "revision_sha256": digest(d),
                    "feature_history": h,
                }
            )
        except Exception as exc:
            rows.append({"name": name, "status": "invalid", "reason": str(exc)[:160]})
    return {"variants": rows, "all_valid": all(r["status"] == "valid" for r in rows)}


def single_bend(width, flange_a, flange_b, thickness, radius, angle_deg=90, k_factor=0.33):
    """Exact annular bend cross-section with tangent flanges, neutral-axis flat length.
    Flange lengths are straight tangent-to-end dimensions, not outside setback dimensions.
    """
    w = number(width, "width", 0.01, 10000)
    a = number(flange_a, "flange A", 0.01, 10000)
    b = number(flange_b, "flange B", 0.01, 10000)
    t = number(thickness, "thickness", 0.01, 100)
    r = number(radius, "inner bend radius", 0.01, 1000)
    angle = math.radians(number(angle_deg, "bend angle", 1, 175))
    k = number(k_factor, "K factor", 0, 1)
    ro = r + t

    def point(rad, theta):
        return (rad * math.sin(theta), rad * (1 - math.cos(theta)))

    # Center is on (0, ro) so inner and outer arcs share a center.
    def arc(rad, theta):
        return (rad * math.sin(theta), ro - rad * math.cos(theta))

    p0 = arc(ro, 0)
    p1 = arc(ro, angle)
    q0 = arc(r, 0)
    q1 = arc(r, angle)
    tangent = np.array([math.cos(angle), math.sin(angle)])
    ep = tuple(np.array(p1) + b * tangent)
    eq = tuple(np.array(q1) + b * tangent)
    cross = (
        cq.Workplane("XZ")
        .moveTo(-a, p0[1])
        .lineTo(*p0)
        .threePointArc(arc(ro, angle / 2), p1)
        .lineTo(*ep)
        .lineTo(*eq)
        .lineTo(*q1)
        .threePointArc(arc(r, angle / 2), q0)
        .lineTo(-a, q0[1])
        .close()
        .extrude(w)
    )
    solid = shape_of(cross)
    allowance = angle * (r + k * t)
    flat = a + b + allowance
    return {
        "flat_length_mm": flat,
        "flat_width_mm": w,
        "bend_allowance_mm": allowance,
        "bend_line_mm": a + allowance / 2,
        "flat_area_mm2": flat * w,
        "geometry": properties(solid),
        "mesh": mesh(solid),
        "bend_table": [{"angle_deg": angle_deg, "radius_mm": r, "thickness_mm": t, "k_factor": k}],
        "scope": "single cylindrical bend; springback, corner relief and tool qualification separate",
    }


def freeform(points, tolerance=0.01, thickness=None):
    """Tensor-product B-spline approximation through a rectangular point grid."""
    require(isinstance(points, list) and 3 <= len(points) <= 60, "Surface row count")
    n = len(points[0])
    require(3 <= n <= 60 and all(len(row) == n for row in points), "Rectangular point grid required")
    pts = [[cq.Vector(*vector(p, 3, "surface point")) for p in row] for row in points]
    tol = number(tolerance, "surface fitting tolerance", 1e-5, 10)
    face = cq.Face.makeSplineApprox(pts, tol=tol, minDeg=1, maxDeg=3)
    require(face.isValid(), "Invalid fitted surface")
    result = {"area_mm2": face.Area(), "mesh": mesh(face, max(0.01, tol)), "surface_type": face.geomType()}
    # Quantify nearest point-to-surface deviations, not just a fitting input tolerance.
    errors = [face.distance(cq.Vertex.makeVertex(p.x, p.y, p.z)) for row in pts for p in row]
    result.update(
        max_point_deviation_mm=float(max(errors)), rms_point_deviation_mm=float(np.sqrt(np.mean(np.square(errors))))
    )
    if thickness is not None:
        solid = shape_of(face.thicken(number(thickness, "surface thickness", 0.001, 100)))
        result["solid"] = properties(solid)
        result["solid_mesh"] = mesh(solid)
    return result


def frame_members(nodes, members):
    require(isinstance(nodes, list) and 2 <= len(nodes) <= 200, "Frame node count")
    pts = [np.array(vector(n, 3, "frame node")) for n in nodes]
    require(isinstance(members, list) and 1 <= len(members) <= 150, "Frame member count")
    shapes = []
    records = []
    for i, m in enumerate(members):
        a = integer(m["a"], "node A", 0, len(pts) - 1)
        b = integer(m["b"], "node B", 0, len(pts) - 1)
        d = pts[b] - pts[a]
        length = float(np.linalg.norm(d))
        require(length > 0.01, "Zero frame member length")
        normal = d / length
        plane = cq.Plane(origin=tuple(pts[a]), normal=tuple(normal))
        if m["section"] == "rectangular":
            w = number(m["width"], "width", 0.01, 1000)
            h = number(m["height"], "height", 0.01, 1000)
            t = number(m.get("wall", 0), "wall", 0, min(w, h) / 2 - 0.001)
            work = cq.Workplane(plane).rect(w, h)
            if t:
                work = work.rect(w - 2 * t, h - 2 * t)
        elif m["section"] == "circular":
            r = number(m["radius"], "radius", 0.01, 1000)
            t = number(m.get("wall", 0), "wall", 0, r - 0.001)
            work = cq.Workplane(plane).circle(r)
            if t:
                work = work.circle(r - t)
        else:
            raise InputError("Unsupported frame section")
        solid = shape_of(work.extrude(length))
        shapes.append(solid)
        records.append(
            {
                "id": m.get("id", str(i)),
                "length_mm": length,
                "volume_mm3": solid.Volume(),
                "mass_kg": solid.Volume() * 1e-9 * number(m.get("density", 7850), "density", 0.001, 1e6),
                "mesh": mesh(solid),
            }
        )
    return {
        "members": records,
        "total_length_mm": sum(r["length_mm"] for r in records),
        "total_untrimmed_mass_kg": sum(r["mass_kg"] for r in records),
        "scope": "untrimmed member geometry and cut list; weld joint coping and structural design separately required",
    }
