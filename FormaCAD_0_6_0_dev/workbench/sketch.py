"""2D parametric entity sketch with dimensioned circles, arcs and line constraints.

Numerical rank reports local remaining degrees of freedom, not proof of a
globally unique solution. Profile generation requires contiguous ordered edges.
"""

from __future__ import annotations
import math
import numpy as np
from scipy.optimize import least_squares
import cadquery as cq
from .core import require, number, vector, clean, InputError
from .cad import properties, mesh, shape_of


def solve(entities, constraints, linear_tolerance_mm=1e-5, angle_tolerance_deg=0.001):
    require(isinstance(entities, list) and 1 <= len(entities) <= 100, "Sketch entities budget")
    require(isinstance(constraints, list) and 1 <= len(constraints) <= 300, "Sketch constraints budget")
    length_tol = number(linear_tolerance_mm, "linear tolerance", 1e-9, 1)
    angular_tol = math.radians(number(angle_tolerance_deg, "angular tolerance", 1e-7, 10))
    models = {}
    initial = []
    low = []
    high = []
    for e in entities:
        key = e["id"]
        kind = e["kind"]
        require(isinstance(key, str) and key not in models and 0 < len(key) <= 80, "Entity identity")
        start = len(initial)
        if kind == "line":
            a = vector(e["start"], 2, "line start")
            b = vector(e["end"], 2, "line end")
            require(math.dist(a, b) > 1e-8, "Zero length line")
            values = [*a, *b]
            lo = [-1e6] * 4
            hi = [1e6] * 4
        elif kind == "circle":
            a = vector(e["center"], 2, "circle center")
            values = [*a, number(e["radius"], "radius", 1e-6, 1e6)]
            lo = [-1e6, -1e6, 1e-6]
            hi = [1e6] * 3
        elif kind == "arc":
            a = vector(e["center"], 2, "arc center")
            s = math.radians(number(e["start_deg"], "start angle", -3600, 3600))
            delta = math.radians(number(e["sweep_deg"], "positive CCW sweep", 0.0001, 359.9999))
            values = [*a, number(e["radius"], "radius", 1e-6, 1e6), s, delta]
            lo = [-1e6, -1e6, 1e-6, -100 * math.pi, 1e-6]
            hi = [1e6, 1e6, 1e6, 100 * math.pi, 2 * math.pi - 1e-6]
        else:
            raise InputError("Unsupported sketch entity")
        initial.extend(values)
        low.extend(lo)
        high.extend(hi)
        models[key] = (kind, slice(start, start + len(values)))

    def entity(x, key):
        require(key in models, "Unknown sketch entity")
        kind, ids = models[key]
        return kind, x[ids]

    def point(x, ref):
        k, v = entity(x, ref["entity"])
        role = ref["point"]
        if k == "line":
            require(role in ("start", "end", "midpoint"), "Line point role")
            return v[:2] if role == "start" else v[2:] if role == "end" else (v[:2] + v[2:]) / 2
        if role == "center":
            return v[:2]
        require(k == "arc" and role in ("start", "end", "midpoint"), "Circular point role")
        t = v[3] + v[4] * {"start": 0, "midpoint": 0.5, "end": 1}[role]
        return v[:2] + v[2] * np.array([math.cos(t), math.sin(t)])

    def line(x, key):
        k, v = entity(x, key)
        require(k == "line", "Line entity required")
        return v[:2], v[2:]

    def circular(x, key):
        k, v = entity(x, key)
        require(k in ("circle", "arc"), "Circular entity required")
        return v[:2], v[2]

    def unit(v):
        # A regularized denominator avoids an undefined residual at a trial
        # iterate; collapsed final entities are separately rejected.
        return v / max(float(np.linalg.norm(v)), 1e-12)

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    constraint_ranges = []

    def residual(x):
        out = []
        ranges = []
        for c in constraints:
            first = len(out)
            kind = c["kind"]
            if kind == "fix_point":
                out.extend((point(x, c["a"]) - vector(c["value"], 2, "fixed point")) / length_tol)
            elif kind in ("coincident", "distance", "horizontal_distance", "vertical_distance"):
                d = point(x, c["b"]) - point(x, c["a"])
                if kind == "coincident":
                    out.extend(d / length_tol)
                elif kind == "distance":
                    out.append((np.linalg.norm(d) - number(c["value"], "distance", 0, 1e6)) / length_tol)
                else:
                    out.append(
                        (d[0 if kind == "horizontal_distance" else 1] - number(c["value"], "signed distance"))
                        / length_tol
                    )
            elif kind in ("horizontal", "vertical", "length"):
                a, b = line(x, c["entity"])
                d = b - a
                if kind == "length":
                    out.append((np.linalg.norm(d) - number(c["value"], "length", 1e-6, 1e6)) / length_tol)
                else:
                    out.append(d[1 if kind == "horizontal" else 0] / length_tol)
            elif kind in ("parallel", "perpendicular", "angle", "equal_length"):
                a, b = line(x, c["a"])
                d, e = line(x, c["b"])
                u = b - a
                v = e - d
                if kind == "equal_length":
                    out.append((np.linalg.norm(u) - np.linalg.norm(v)) / length_tol)
                elif kind == "parallel":
                    out.append(cross(unit(u), unit(v)) / angular_tol)
                elif kind == "perpendicular":
                    out.append((unit(u) @ unit(v)) / angular_tol)
                else:
                    target = math.radians(number(c["value"], "signed angle", -180, 180))
                    actual = math.atan2(cross(u, v), u @ v)
                    delta = actual - target
                    out.append(math.atan2(math.sin(delta), math.cos(delta)) / angular_tol)
            elif kind in ("radius", "diameter", "arc_length"):
                _, r = circular(x, c["entity"])
                if kind == "radius":
                    actual = r
                elif kind == "diameter":
                    actual = 2 * r
                else:
                    entity_kind, data = entity(x, c["entity"])
                    require(entity_kind == "arc", "Arc length requires an arc")
                    actual = r * data[4]
                out.append((actual - number(c["value"], kind, 1e-6, 1e7)) / length_tol)
            elif kind in ("concentric", "equal_radius", "circle_tangent"):
                p, r = circular(x, c["a"])
                q, s = circular(x, c["b"])
                if kind == "concentric":
                    out.extend((p - q) / length_tol)
                elif kind == "equal_radius":
                    out.append((r - s) / length_tol)
                else:
                    contact = c.get("contact", "external")
                    require(contact in ("external", "internal"), "Tangency mode")
                    desired = r + s if contact == "external" else abs(r - s)
                    out.append((np.linalg.norm(p - q) - desired) / length_tol)
            elif kind == "line_tangent":
                a, b = line(x, c["line"])
                center, r = circular(x, c["circle"])
                side = number(c.get("side", 1), "tangent side", -1, 1)
                require(abs(side) == 1, "Tangent side ±1")
                out.append((cross(unit(b - a), center - a) - side * r) / length_tol)
            elif kind == "point_on_circle":
                p = point(x, c["point"])
                center, r = circular(x, c["circle"])
                out.append((np.linalg.norm(p - center) - r) / length_tol)
            elif kind in ("point_on_line", "point_on_segment", "midpoint_on_line"):
                p = point(x, c["point"])
                a, b = line(x, c["line"])
                d = b - a
                if kind == "midpoint_on_line":
                    out.extend((p - (a + b) / 2) / length_tol)
                else:
                    out.append(cross(unit(d), p - a) / length_tol)
                    if kind == "point_on_segment":
                        projection = (p - a) @ unit(d)
                        length = np.linalg.norm(d)
                        out.append(max(0.0, -projection, projection - length) / length_tol)
            elif kind == "symmetric_points":
                p = point(x, c["a"])
                q = point(x, c["b"])
                a, b = line(x, c["axis"])
                u = unit(b - a)
                out.append(cross(u, (p + q) / 2 - a) / length_tol)
                out.append((q - p) @ u / length_tol)
            else:
                raise InputError("Unknown sketch constraint " + str(kind))
            ranges.append((first, len(out)))
        constraint_ranges[:] = ranges
        return np.array(out)

    result = least_squares(
        residual,
        np.asarray(initial),
        bounds=(low, high),
        max_nfev=2500,
        x_scale="jac",
        ftol=1e-11,
        xtol=1e-11,
        gtol=1e-11,
    )
    rows = []
    degenerate = False
    for key, (kind, ids) in models.items():
        v = result.x[ids]
        row = {"id": key, "kind": kind}
        if kind == "line":
            row.update(start=v[:2], end=v[2:])
            degenerate |= np.linalg.norm(v[2:] - v[:2]) <= 1e-7
        else:
            row.update(center=v[:2], radius=v[2])
            if kind == "arc":
                row.update(start_deg=math.degrees(v[3]), sweep_deg=math.degrees(v[4]))
        rows.append(row)
    # Relative tolerance accounts for dimensional residual scaling.
    singular = np.linalg.svd(result.jac, compute_uv=False)
    rank = int(np.sum(singular > max(1e-7, singular[0] * 1e-8)))
    error = float(np.max(np.abs(result.fun)))
    passed = bool(error <= 1 and not degenerate)
    # Re-evaluate at accepted point to recover row ranges (finite differences
    # may have left the latest callback at a different trial point).
    residual(result.x)
    diagnostics = []
    for i, (lo, hi) in enumerate(constraint_ranges):
        e = float(np.max(np.abs(result.fun[lo:hi])))
        diagnostics.append(
            {"index": i, "kind": constraints[i]["kind"], "max_normalized_residual": e, "within_tolerance": e <= 1}
        )
    return clean(
        {
            "entities": rows,
            "constraint_pass": passed,
            "max_normalized_residual": error,
            "remaining_dof": len(initial) - rank,
            "local_rank": rank,
            "constraint_diagnostics": diagnostics,
            "status": "fully_constrained"
            if passed and rank == len(initial)
            else "underconstrained"
            if passed
            else "conflicting_or_unsolved",
        }
    )


def extrude_profile(entities, loops, height_mm):
    """Extrude sketch wire(s); first loop outer, subsequent loops inner voids."""
    require(isinstance(entities, list) and 1 <= len(entities) <= 200, "Entity count")
    require(isinstance(loops, list) and 1 <= len(loops) <= 100, "Sketch loop count")
    table = {e["id"]: e for e in entities}
    require(len(table) == len(entities), "Duplicate entity")
    wires = []
    seen = set()

    def p(v):
        return cq.Vector(*vector(v, 2, "sketch point"), 0)

    for loop in loops:
        require(isinstance(loop, list) and len(loop) >= 1, "Loop entity list")
        edges = []
        for ident in loop:
            require(ident in table and ident not in seen, "Repeated or missing wire entity")
            seen.add(ident)
            e = table[ident]
            kind = e["kind"]
            if kind == "line":
                edge = cq.Edge.makeLine(p(e["start"]), p(e["end"]))
            elif kind == "circle":
                require(len(loop) == 1, "Full circle must form its own loop")
                edge = cq.Edge.makeCircle(number(e["radius"], "radius", 1e-6, 1e6), p(e["center"]))
            elif kind == "arc":
                a = number(e["start_deg"], "arc start", -10000, 10000)
                span = number(e["sweep_deg"], "arc sweep", 0.0001, 359.9999)
                edge = cq.Edge.makeCircle(
                    number(e["radius"], "radius", 1e-6, 1e6), p(e["center"]), cq.Vector(0, 0, 1), a, a + span
                )
            else:
                raise InputError("Invalid wire entity")
            edges.append(edge)
        try:
            wire = cq.Wire.assembleEdges(edges)
        except Exception as exc:
            raise InputError("Disconnected sketch profile") from exc
        require(wire.IsClosed() and wire.isValid(), "Profile loop must be closed and valid")
        wires.append(wire)
    h = number(height_mm, "extrusion height", 1e-5, 1e5)
    try:
        solid = shape_of(cq.Solid.extrudeLinear(wires[0], wires[1:], cq.Vector(0, 0, h)))
    except Exception as exc:
        raise InputError("Self-intersecting or invalid profile extrusion") from exc
    return {"properties": properties(solid), "mesh": mesh(solid), "loop_count": len(wires)}
