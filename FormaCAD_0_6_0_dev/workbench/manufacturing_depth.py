"""Offline geometric manufacturing proposals; no controller or release approval."""

from __future__ import annotations
import math
import numpy as np
import cadquery as cq
from .core import require, number, integer, vector
from .cad import polygon
from .cam import boundary_distance, segment_distance_2d
from .cam_engineering import cutting_conditions, trajectory_timing
from .industrial_geometry import nurbs_surface


def _face(points):
    pts = polygon(points)
    require(len(pts) <= 200, "Polygon complexity")
    wire = cq.Wire.makePolygon([cq.Vector(x, y, 0) for x, y in pts], close=True)
    face = cq.Face.makeFromWires(wire)
    require(face.isValid() and face.Area() > 1e-8, "Invalid planar boundary")
    return pts, face


def _merge(intervals):
    out = []
    for lo, hi in sorted(intervals):
        if hi < lo:
            continue
        if out and lo <= out[-1][1] + 1e-10:
            out[-1] = (out[-1][0], max(hi, out[-1][1]))
        else:
            out.append((lo, hi))
    return out


def _subtract(intervals, blocked):
    result = []
    for lo, hi in intervals:
        cursor = lo
        for a, b in blocked:
            if b <= cursor:
                continue
            if a >= hi:
                break
            if a > cursor:
                result.append((cursor, min(a, hi)))
            cursor = max(cursor, b)
            if cursor >= hi:
                break
        if cursor < hi:
            result.append((cursor, hi))
    return result


def _inside_intervals(poly, y):
    crossings = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        if (a[1] <= y < b[1]) or (b[1] <= y < a[1]):
            crossings.append(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
    crossings.sort()
    require(len(crossings) % 2 == 0, "Invalid scanline intersection parity")
    return list(zip(crossings[::2], crossings[1::2]))


def _edge_capsule(a, b, y, r):
    """Horizontal intersection with the radius-r swept disk along an edge."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    delta = b - a
    length = np.linalg.norm(delta)
    require(length > 1e-10, "Degenerate boundary edge")
    intervals = []
    for p in (a, b):
        dy = y - p[1]
        if abs(dy) <= r:
            dx = math.sqrt(max(0, r * r - dy * dy))
            intervals.append((p[0] - dx, p[0] + dx))
    normal = r * np.array([-delta[1], delta[0]]) / length
    poly = [a + normal, b + normal, b - normal, a - normal]
    xs = []
    for p, q in zip(poly, poly[1:] + poly[:1]):
        if min(p[1], q[1]) - 1e-10 <= y <= max(p[1], q[1]) + 1e-10:
            if abs(p[1] - q[1]) < 1e-10:
                if abs(y - p[1]) < 1e-10:
                    xs.extend([p[0], q[0]])
            else:
                xs.append(p[0] + (y - p[1]) * (q[0] - p[0]) / (q[1] - p[1]))
    if xs:
        intervals.append((min(xs), max(xs)))
    return intervals


def island_pocket_raster(outer, holes, tool_radius_mm, stepover_mm, clearance_mm=0, max_rows=2000):
    """Clip cutter-center scanlines against exact segment capsules around all loops."""
    tool_radius = number(tool_radius_mm, "tool radius", 1e-4, 1e4)
    r = tool_radius + number(clearance_mm, "clearance", 0, 1e3)
    pitch = number(stepover_mm, "stepover", 1e-4, 2 * tool_radius)
    budget = integer(max_rows, "scanline count", 1, 10000)
    outer, face = _face(outer)
    require(isinstance(holes, list) and len(holes) <= 30, "Island count")
    islands = []
    faces = []
    for h in holes:
        poly, solid = _face(h)
        require(
            abs(solid.intersect(face).Area() - solid.Area()) <= 1e-8 * max(1.0, solid.Area()), "Island outside pocket"
        )
        require(all(boundary_distance(p, outer) > 1e-8 for p in poly), "Island touches or crosses outer boundary")
        require(
            all(solid.intersect(q).Area() <= 1e-10 and solid.distance(q) > 1e-8 for q in faces),
            "Overlapping/touching islands",
        )
        islands.append(poly)
        faces.append(solid)
    edges = [(a, b) for p in [outer, *islands] for a, b in zip(p, p[1:] + p[:1])]
    ymin = min(p[1] for p in outer) + r
    ymax = max(p[1] for p in outer) - r
    if ymax < ymin:
        return {
            "paths": [],
            "feasible": False,
            "reason": "tool does not fit in vertical span",
            "release_authorized": False,
        }
    count = max(1, math.ceil((ymax - ymin) / pitch) + 1)
    require(count <= budget and count * len(edges) <= 2_000_000, "Pocket work budget")
    paths = []
    length = 0.0
    min_clear = None
    for row, y in enumerate(np.linspace(ymin, ymax, count)):
        inside = _inside_intervals(outer, y)
        forbidden = []
        for p in islands:
            forbidden += _inside_intervals(p, y)
        # Inflate the forbidden region very slightly; numerical tangency is not
        # accepted if the independent distance check cannot confirm clearance.
        for a, b in edges:
            forbidden += _edge_capsule(a, b, float(y), r + 1e-7)
        segments = _subtract(inside, _merge(forbidden))
        if row % 2:
            segments = segments[::-1]
        for lo, hi in segments:
            if hi - lo <= 1e-7:
                continue
            a = [float(lo), float(y)]
            b = [float(hi), float(y)]
            mid = [(lo + hi) / 2, float(y)]
            require(
                boundary_distance(mid, outer) > 0 and all(boundary_distance(mid, p) < 0 for p in islands),
                "Centerline region check failed",
            )
            clearance = min(segment_distance_2d(a, b, c, d) for c, d in edges)
            require(clearance >= r - 1e-8, "Independent cutter clearance check failed")
            min_clear = clearance if min_clear is None else min(min_clear, clearance)
            paths.append([b, a] if row % 2 else [a, b])
            length += hi - lo
    return {
        "paths": paths,
        "feasible": bool(paths),
        "cut_length_mm": length,
        "minimum_centerline_clearance_mm": min_clear,
        "scanlines": count,
        "release_authorized": False,
        "scope": "Planar independent cutting segments; retract between segments. No linking motion, stock removal or controller qualification.",
    }


def engagement_feed_schedule(positions, engagements, tool, machine, axis_velocity_mm_s, axis_acceleration_mm_s2):
    """Per-segment cutting-condition and axis-motion screen from supplied engagement."""
    require(isinstance(positions, list) and 2 <= len(positions) <= 5000, "Path position count")
    require(isinstance(engagements, list) and len(engagements) == len(positions) - 1, "Engagement per segment required")
    require(isinstance(tool, dict) and isinstance(machine, dict), "Tool and machine maps required")
    caps = []
    for row in engagements:
        caps.append(
            cutting_conditions(
                diameter_mm=tool["diameter_mm"],
                flutes=tool["flutes"],
                cutting_speed_m_min=tool["cutting_speed_m_min"],
                chip_load_mm=tool["chip_load_mm"],
                radial_depth_mm=row["radial_depth_mm"],
                axial_depth_mm=row["axial_depth_mm"],
                specific_force_n_mm2=tool["specific_force_n_mm2"],
                machine=machine,
            )
        )
    timing = trajectory_timing(positions, [c["feed_mm_min"] for c in caps], axis_velocity_mm_s, axis_acceleration_mm_s2)
    rows = []
    for i, (c, t) in enumerate(zip(caps, timing["segments"])):
        ratio = t["peak_mm_s"] * 60 / c["feed_mm_min"]
        rows.append(
            {
                "segment": i,
                "limiting_feed_mm_min": c["feed_mm_min"],
                "achievable_peak_feed_mm_min": t["peak_mm_s"] * 60,
                "estimated_peak_power_kw": c["average_power_kw"] * ratio,
                "estimated_peak_torque_nm": c["average_torque_nm"] * ratio,
                "estimated_max_chip_mm": c["max_chip_mm"] * ratio,
                "limiting_factor": c["limited_by"],
            }
        )
    return {
        "segments": rows,
        "timing": timing,
        "rpm": caps[0]["rpm"],
        "release_authorized": False,
        "scope": "Offline model using supplied engagement; exact-stop direction changes; no measured coefficients, chatter or controller qualification.",
    }


def surface_seam(
    left,
    right,
    left_edge="u_max",
    right_edge="u_min",
    reverse=False,
    samples=21,
    position_tol_mm=1e-5,
    angle_tol_deg=0.01,
    curvature_tol_per_mm=0.001,
):
    """Sample G0/G1/G2 between rational surface boundaries in physical coordinates."""
    n = integer(samples, "seam samples", 3, 200)
    pt = number(position_tol_mm, "position tolerance", 1e-9, 10)
    at = number(angle_tol_deg, "normal angle tolerance", 1e-8, 45)
    ct = number(curvature_tol_per_mm, "curvature tolerance", 1e-9, 1e3)
    require(type(reverse) is bool, "Reverse option must be boolean")

    def evaluate(surface, edge, rev):
        require(edge in ("u_min", "u_max", "v_min", "v_max"), "Unknown seam boundary")
        du = integer(surface["u_degree"], "degree U", 1, 5)
        dv = integer(surface["v_degree"], "degree V", 1, 5)
        u, v = surface["u_knots"], surface["v_knots"]
        ur = (u[du], u[-du - 1])
        vr = (v[dv], v[-dv - 1])
        t = np.linspace(0, 1, n)
        if rev:
            t = t[::-1]
        uv = (
            [[ur[edge.endswith("max")], float(vr[0] + s * (vr[1] - vr[0]))] for s in t]
            if edge.startswith("u")
            else [[float(ur[0] + s * (ur[1] - ur[0])), vr[edge.endswith("max")]] for s in t]
        )
        return nurbs_surface(**surface, parameters=uv)["samples"]

    aa = evaluate(left, left_edge, False)
    bb = evaluate(right, right_edge, reverse)
    rows = []
    for a, b in zip(aa, bb):
        pos = float(np.linalg.norm(a["point_mm"] - b["point_mm"]))
        row = {"position_error_mm": pos, "G0": pos <= pt, "G1": False, "G2": False}
        if a["regular"] and b["regular"]:
            dot = float(np.dot(a["normal"], b["normal"]))
            angle = math.degrees(math.acos(np.clip(abs(dot), 0, 1)))
            row.update(normal_angle_deg=angle, G1=bool(row["G0"] and angle <= at))
            if a["two_sided_c2_at_knot"] and b["two_sided_c2_at_knot"]:
                # Pull back the second fundamental form into ambient coordinates.
                def shape(r, sign):
                    P = np.column_stack((r["du"], r["dv"]))
                    N = sign * r["normal"]
                    II = np.array([[N @ r["duu"], N @ r["duv"]], [N @ r["duv"], N @ r["dvv"]]])
                    inv = np.linalg.pinv(P)
                    return inv.T @ II @ inv

                error = float(np.linalg.norm(shape(a, 1) - shape(b, 1 if dot >= 0 else -1), ord=2))
                row.update(curvature_operator_error_per_mm=error, G2=bool(row["G1"] and error <= ct))
        rows.append(row)
    return {
        "samples": rows,
        "sampled_G0": all(r["G0"] for r in rows),
        "sampled_G1": all(r["G1"] for r in rows),
        "sampled_G2": all(r["G2"] for r in rows),
        "release_authorized": False,
        "scope": "Sampled boundary position, tangent-plane and physical curvature-operator agreement; no global class-A or trimmed-network proof.",
    }


def fixture_equilibrium(contacts, force_n, moment_n_mm, origin_mm=(0, 0, 0), friction_sides=8):
    """Static rigid-body fixture equilibrium using an inscribed friction pyramid.

    Each contact ray has nonnegative weight and its normal component is one.
    Per-contact normal capacity limits the sum of weights. A feasible LP is a
    conservative static friction screen; no preload/stiffness or dynamic claim.
    """
    from scipy.optimize import linprog

    require(isinstance(contacts, list) and 1 <= len(contacts) <= 100, "Contact count")
    sides = integer(friction_sides, "friction pyramid sides", 4, 32)
    origin = np.array(vector(origin_mm, 3, "reference origin"))
    force = np.array(vector(force_n, 3, "applied force", -1e12, 1e12))
    moment = np.array(vector(moment_n_mm, 3, "applied moment", -1e15, 1e15))
    columns = []
    caps = []
    ids = set()
    for c in contacts:
        ident = c["id"]
        require(isinstance(ident, str) and ident not in ids, "Unique contact identity")
        ids.add(ident)
        pos = np.array(vector(c["point_mm"], 3, "contact point")) - origin
        normal = np.array(vector(c["normal"], 3, "contact normal", -1, 1))
        norm = np.linalg.norm(normal)
        require(norm > 1e-10, "Zero contact normal")
        normal /= norm
        mu = number(c["friction"], "friction coefficient", 0, 2)
        cap = number(c["max_normal_n"], "normal capacity", 0, 1e12)
        caps.append(cap)
        seed = np.eye(3)[np.argmin(abs(normal))]
        u = np.cross(normal, seed)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        for angle in np.linspace(0, 2 * math.pi, sides, endpoint=False):
            ray = normal + mu * (math.cos(angle) * u + math.sin(angle) * v)
            columns.append(np.r_[ray, np.cross(pos, ray)])
    A = np.column_stack(columns)
    ub = np.zeros((len(contacts), len(columns)))
    for i in range(len(contacts)):
        ub[i, i * sides : (i + 1) * sides] = 1
    rhs = -np.r_[force, moment]
    # Scale moment and force rows independently for numerical conditioning.
    scale = np.maximum(1, np.maximum(np.max(abs(A), axis=1), abs(rhs)))
    result = linprog(
        np.ones(len(columns)),
        A_ub=ub,
        b_ub=caps,
        A_eq=A / scale[:, None],
        b_eq=rhs / scale,
        bounds=(0, None),
        method="highs",
    )
    if not result.success:
        return {
            "feasible": False,
            "reason": "no verified static equilibrium",
            "solver_status": int(result.status),
            "release_authorized": False,
        }
    residual = A @ result.x - rhs
    rows = []
    for i, c in enumerate(contacts):
        weights = result.x[i * sides : (i + 1) * sides]
        wrench = A[:, i * sides : (i + 1) * sides] @ weights
        rows.append(
            {
                "id": c["id"],
                "normal_load_n": float(sum(weights)),
                "reaction_n": wrench[:3],
                "reaction_moment_n_mm": wrench[3:],
            }
        )
    ok = bool(np.max(np.abs(residual) / scale) <= 1e-7 and np.all(ub @ result.x <= np.array(caps) + 1e-7))
    return {
        "feasible": ok,
        "contacts": rows,
        "force_residual_n": residual[:3],
        "moment_residual_n_mm": residual[3:],
        "release_authorized": False,
        "scope": "Static rigid friction-pyramid equilibrium with user-supplied force, capacity and friction; not dynamic or clamp certification.",
    }
