"""Manufacturing engineering: bounded rest machining, machine-motion screening and feed planning.

All outputs are offline proposals. Machine setup, controller behavior and
independent qualification are required before machine execution.
"""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, integer, vector, clean
from .cam import box, intersects_segment_box


def cutting_conditions(
    diameter_mm,
    flutes,
    cutting_speed_m_min,
    chip_load_mm,
    radial_depth_mm,
    axial_depth_mm,
    specific_force_n_mm2,
    machine,
):
    """Conservative average-force/power and chip-thinning feed estimate."""
    d = number(diameter_mm, "tool diameter", 0.01, 1000)
    z = integer(flutes, "flutes", 1, 100)
    vc = number(cutting_speed_m_min, "cutting speed", 0.01, 20000)
    fz = number(chip_load_mm, "chip load", 1e-6, 10)
    ae = number(radial_depth_mm, "radial engagement", 0.00001, d)
    ap = number(axial_depth_mm, "axial depth", 0.00001, 1000)
    kc = number(specific_force_n_mm2, "specific cutting force", 1, 1e6)
    rpm = min(1000 * vc / (math.pi * d), number(machine["rpm_max"], "spindle limit", 1, 1e6))
    angle = math.acos(1 - 2 * ae / d)
    thickness_factor = math.sin(min(angle, math.pi / 2))
    nominal = fz * z * rpm / max(thickness_factor, 0.1)
    max_feed = number(machine["feed_max_mm_min"], "feed limit", 0.01, 1e6)
    power = number(machine["cutting_power_kw"], "available cutting power", 0.0001, 1e5)
    torque = number(machine["torque_nm"], "available torque", 0.001, 1e6)
    available_kw = min(power, torque * rpm * 2 * math.pi / 60 / 1000)
    # P = Kc * material removal rate / 60e6 (kW; mm^3/min).
    power_feed = available_kw * 60e6 / (kc * ae * ap)
    feed = min(nominal, max_feed, power_feed)
    mrr = ae * ap * feed
    required = kc * mrr / 60e6
    return {
        "rpm": rpm,
        "feed_mm_min": feed,
        "cutting_speed_m_min": math.pi * d * rpm / 1000,
        "max_chip_mm": feed / (z * rpm) * thickness_factor,
        "engagement_deg": math.degrees(angle),
        "mrr_mm3_min": mrr,
        "average_power_kw": required,
        "average_torque_nm": required * 1000 / (rpm * 2 * math.pi / 60),
        "limited_by": min(
            {"nominal_chip": nominal, "machine_feed": max_feed, "power_or_torque": power_feed},
            key=lambda k: {"nominal_chip": nominal, "machine_feed": max_feed, "power_or_torque": power_feed}[k],
        ),
        "qualified": False,
    }


def trajectory_timing(
    positions, requested_feed_mm_min, axis_velocity_mm_s, axis_acceleration_mm_s2, corner_tolerance_mm=0.001
):
    """Axis-projected acceleration/velocity limits for polyline machining motion.

    Stops at direction changes; collinear vertices carry speed through.
    This intentionally does not claim jerk-limited controller interpolation.
    """
    require(isinstance(positions, list) and 2 <= len(positions) <= 50000, "Trajectory point count")
    p = np.asarray([vector(q, 3, "position") for q in positions])
    delta = np.diff(p, axis=0)
    L = np.linalg.norm(delta, axis=1)
    require(np.all(L > 1e-9), "Duplicate trajectory position")
    u = delta / L[:, None]
    vmax = np.array(vector(axis_velocity_mm_s, 3, "axis speed", 1e-6, 1e5))
    acc = np.array(vector(axis_acceleration_mm_s2, 3, "axis acceleration", 1e-6, 1e6))
    if isinstance(requested_feed_mm_min, list):
        require(len(requested_feed_mm_min) == len(L), "Per-segment feed count")
        feed = np.array([number(x, "requested feed", 0.001, 1e7) for x in requested_feed_mm_min]) / 60
    else:
        feed = np.full(len(L), number(requested_feed_mm_min, "requested feed", 0.001, 1e7) / 60)
    # At a non-collinear corner stop, rather than silently cutting the corner.
    number(corner_tolerance_mm, "corner tolerance", 0, 10)
    proj = np.abs(u)
    v = np.minimum(feed, np.min(vmax / np.maximum(proj, 1e-15), axis=1))
    a = np.min(acc / np.maximum(proj, 1e-15), axis=1)
    junction = np.zeros(len(p))
    for i in range(1, len(p) - 1):
        if np.linalg.norm(u[i] - u[i - 1]) <= 1e-10:
            junction[i] = min(v[i - 1], v[i])
    for i in range(len(L)):
        junction[i + 1] = min(junction[i + 1], math.sqrt(junction[i] ** 2 + 2 * a[i] * L[i]))
    for i in reversed(range(len(L))):
        junction[i] = min(junction[i], math.sqrt(junction[i + 1] ** 2 + 2 * a[i] * L[i]))
    rows = []
    total = 0.0
    for i, l in enumerate(L):
        start, end = junction[i : i + 2]
        peak = min(v[i], math.sqrt(a[i] * l + (start**2 + end**2) / 2))
        accel_dist = max(0.0, (peak**2 - start**2) / (2 * a[i]))
        decel_dist = max(0.0, (peak**2 - end**2) / (2 * a[i]))
        cruise = max(0.0, l - accel_dist - decel_dist)
        duration = (peak - start) / a[i] + (peak - end) / a[i] + cruise / peak
        total += duration
        rows.append(
            {
                "segment": i,
                "distance_mm": float(l),
                "entry_mm_s": float(start),
                "exit_mm_s": float(end),
                "peak_mm_s": float(peak),
                "acceleration_mm_s2": float(a[i]),
                "duration_s": float(duration),
            }
        )
    return {
        "segments": rows,
        "cycle_time_s": float(total),
        "path_mm": float(sum(L)),
        "qualified": False,
        "scope": "trapezoidal motion, exact stop on noncollinear vertices; excludes spindle/tool-change dwell and controller look-ahead",
    }


def translation_machine_screen(positions, components, obstacles, axis_bounds, clearance_mm=0):
    """Continuous swept-AABB screen for translating linear-axis machine components.

    Components are given relative to the axis reference pose. Does not model
    rotary links, flexible cables, machine dynamics or exact mesh collision.
    """
    require(
        2 <= len(positions) <= 50000 and 1 <= len(components) <= 30 and 1 <= len(obstacles) <= 50,
        "Machine screen budget",
    )
    require((len(positions) - 1) * len(components) * len(obstacles) <= 1000000, "Collision pair budget")
    p = [vector(x, 3, "axis position") for x in positions]
    limits = box(axis_bounds, "axis bounds")
    clearance = number(clearance_mm, "clearance", 0, 1000)
    moving = [(q["id"], box(q["bounds"], "moving body")) for q in components]
    stationary = [(q["id"], box(q["bounds"], "stationary body")) for q in obstacles]
    findings = []
    count = 0
    for i, (a, b) in enumerate(zip(p, p[1:])):
        if any(not limits[0][j] <= x[j] <= limits[1][j] for x in (a, b) for j in range(3)):
            count += 1
            if len(findings) < 500:
                findings.append({"segment": i, "reason": "axis limit"})
        for name, (lo, hi) in moving:
            for target, (l, h) in stationary:
                expanded = ([l[j] - hi[j] - clearance for j in range(3)], [h[j] - lo[j] + clearance for j in range(3)])
                if intersects_segment_box(a, b, expanded):
                    count += 1
                    if len(findings) < 500:
                        findings.append(
                            {"segment": i, "component": name, "obstacle": target, "reason": "swept envelope overlap"}
                        )
    return {
        "screen_pass": count == 0,
        "issue_count": count,
        "issues": findings,
        "qualified_for_machine": False,
        "scope": "continuous translation of caller-supplied AABBs; no rotary machine digital twin",
    }


def rest_raster(
    stock_height, target_height, cell_mm, tool_radius_mm, depth_mm, remaining_threshold_mm=0.01, origin_mm=(0, 0)
):
    """Conservative grid-cell flat-end rest-removal proposal for 2.5D stock.

    Grid cells are uniform height prisms. A cut center is permitted only if
    every potentially intersected target cell is at or below the cut plane.
    All disconnected strokes retract separately; no automatic NC output.
    """
    require(
        isinstance(stock_height, list) and isinstance(target_height, list) and 2 <= len(stock_height) <= 300,
        "Stock grid rows",
    )
    nx = len(stock_height[0])
    require(2 <= nx <= 300 and len(target_height) == len(stock_height), "Stock grid dimensions")
    s = np.array([vector(row, nx, "stock heights", -1e6, 1e6) for row in stock_height])
    t = np.array([vector(row, nx, "target heights", -1e6, 1e6) for row in target_height])
    step = number(cell_mm, "cell size", 0.001, 1000)
    r = number(tool_radius_mm, "tool radius", 0.001, 1000)
    z = number(depth_mm, "cut height", -1e6, 1e6)
    eps = number(remaining_threshold_mm, "remaining threshold", 1e-9, 1000)
    origin = vector(origin_mm, 2, "grid origin")
    require(np.all(s >= t - eps), "Stock grid already under target")
    q = int(math.ceil(r / step + 0.5))
    require(q <= 40, "Tool footprint budget")
    offsets = []
    for j in range(-q, q + 1):
        for i in range(-q, q + 1):
            # Minimum distance from center to cell box, conservative.
            if math.hypot(max(0, abs(i) - 0.5) * step, max(0, abs(j) - 0.5) * step) <= r + 1e-12:
                offsets.append((j, i))
    # For a continuous horizontal segment between adjacent centers, the
    # footprint is the capsule, not just disks at each endpoint.
    capsule = []
    for j in range(-q, q + 1):
        for i in range(-q, q + 2):
            dx = max(0, -(i + 0.5), i - 0.5 - 1)
            if math.hypot(dx * step, max(0, abs(j) - 0.5) * step) <= r + 1e-12:
                capsule.append((j, i))
    ny, nx = s.shape
    require(ny * nx * max(len(offsets), len(capsule)) <= 25_000_000, "Rest screen operation budget")
    allowed = np.zeros_like(s, dtype=bool)
    active = np.zeros_like(s, dtype=bool)

    def footprint(y, x, ofs):
        ijs = [(y + j, x + i) for j, i in ofs]
        return ijs if all(0 <= j < ny and 0 <= i < nx for j, i in ijs) else None

    for y in range(ny):
        for x in range(nx):
            ids = footprint(y, x, offsets)
            if ids and all(t[j, i] <= z + 1e-10 for j, i in ids):
                allowed[y, x] = True
                active[y, x] = any(s[j, i] > z + eps for j, i in ids)
    lines = []
    covered = set()
    for y in range(ny):
        x = 0
        while x < nx:
            if not active[y, x]:
                x += 1
                continue
            start = end = x
            covered.update(footprint(y, x, offsets) or ())
            while end + 1 < nx and active[y, end + 1]:
                ids = footprint(y, end, capsule)
                if ids is None or any(t[j, i] > z + 1e-10 for j, i in ids):
                    break
                covered.update(ids)
                end += 1
            coords = [[origin[0] + (i + 0.5) * step, origin[1] + (y + 0.5) * step, z] for i in (start, end)]
            if y % 2:
                coords.reverse()
            lines.append({"points_mm": coords if start != end else coords[:1], "requires_retract": True})
            x = end + 1
    # Report conservative lower and upper estimates: partially swept cells
    # are never treated as fully cleared merely because they were touched.
    potential = sum(max(0, float(s[j, i] - max(t[j, i], z))) for j, i in covered) * step**2
    required = float(np.maximum(s - np.maximum(t, z), 0).sum() * step**2)
    return {
        "strokes": lines,
        "permitted_centers": int(allowed.sum()),
        "touched_cells": len(covered),
        "potential_removal_upper_mm3": potential,
        "requested_removal_mm3": required,
        "qualified_for_machine": False,
        "scope": "cell-height target and conservative capsule screen; no continuous B-rep stock assurance",
    }


def scallop_spacing(ball_radius_mm, scallop_mm, curvature_radius_mm=None):
    """Planar ball-end scallop relation and conservative curvature heuristic."""
    r = number(ball_radius_mm, "ball radius", 0.001, 1e4)
    h = number(scallop_mm, "scallop", 1e-8, r)
    effective = r
    if curvature_radius_mm is not None:
        R = number(curvature_radius_mm, "absolute surface curvature radius", r + 1e-6, 1e9)
        # Convex relative-curvature estimate. A curved surface needs local
        # exact contact analysis, not a globally certified stepover.
        effective = 1 / (1 / r + 1 / R)
        require(h < effective, "Scallop too large for effective curvature")
    step = 2 * math.sqrt(2 * effective * h - h * h)
    return {
        "stepover_mm": step,
        "effective_radius_mm": effective,
        "scallop_mm": h,
        "qualified": False,
        "scope": "exact planar cross section; optional convex local curvature approximation",
    }


def peck_drill(holes, top_z, bottom_z, safe_z, peck_mm, feed_mm_min, tool, rpm, rapid_mm_min=1500):
    """Explicit expanded drilling motions with full retraction per peck.

    Neutral move sequence (not controller-specific canned cycle). Clearance,
    machine and fixture verification are separately mandatory.
    """
    require(isinstance(holes, list) and 1 <= len(holes) <= 1000, "Hole count")
    top = number(top_z, "stock top")
    bottom = number(bottom_z, "hole bottom", -1e7, top - 1e-6)
    safe = number(safe_z, "safe Z", top + 1e-6, 1e7)
    peck = number(peck_mm, "peck", 0.001, 1e5)
    feed = number(feed_mm_min, "feed", 0.001, 1e5)
    rapid = number(rapid_mm_min, "rapid", 0.001, 1e6)
    tid = integer(tool, "tool", 1, 9999)
    speed = number(rpm, "rpm", 1, 100000)
    count = math.ceil((top - bottom) / peck)
    require(count * len(holes) <= 10000, "Peck operation budget")
    rows = []
    prev = None
    duration = 0.0

    def add(kind, q):
        nonlocal prev, duration
        q = [*q, 0, 0, 0]
        if q == prev:
            return
        if prev is not None:
            duration += math.dist(prev[:3], q[:3]) / (feed if kind == "feed" else rapid) * 60
        rows.append({"kind": kind, "end": q, "tool": tid, "rpm": speed, "feed": feed if kind == "feed" else rapid})
        prev = q

    for h in holes:
        x, y = vector(h, 2, "hole center")
        add("rapid", [x, y, safe])
        for i in range(1, count + 1):
            depth = max(bottom, top - i * peck)
            # Feed from stock top, never rapid into unverified material.
            add("rapid", [x, y, top])
            add("feed", [x, y, depth])
            add("rapid", [x, y, safe])
    from .nc import post

    return {
        "moves": rows,
        "program_preview": post(rows),
        "cycle_estimate_s": duration,
        "pecks_per_hole": count,
        "qualified_for_machine": False,
    }


def rotary_envelope(poses, components, obstacles, clearance_mm=0):
    """Conservative swept envelope for rigid components moving along XYZ plus A/C rotations.

    Pose orientation Rz(C) Rx(A), linear interpolation of angles and position.
    Bounds use the midpoint orientation and a proven displacement bound based
    on total angular travel and local vertex radius. Ambiguous overlaps are
    reported, not treated as confirmed physical collisions or safe motion.
    """
    from scipy.spatial.transform import Rotation
    from itertools import product

    require(
        2 <= len(poses) <= 10000 and 1 <= len(components) <= 20 and 1 <= len(obstacles) <= 50, "Rotary screen budget"
    )
    require((len(poses) - 1) * len(components) * len(obstacles) <= 200000, "Rotary pair budget")
    clearance = number(clearance_mm, "clearance", 0, 1000)
    p = np.array([vector(x, 5, "X Y Z A C pose") for x in poses])
    shells = []
    for item in components:
        lo, hi = box(item["bounds"], "body bounds")
        corners = np.array(list(product(*zip(lo, hi))))
        shells.append((item["id"], corners, float(np.max(np.linalg.norm(corners, axis=1)))))
    targets = [(q["id"], box(q["bounds"], "obstacle")) for q in obstacles]
    issues = []
    count = 0
    for i, (a, b) in enumerate(zip(p, p[1:])):
        mid = (a + b) / 2
        R = Rotation.from_euler("z", mid[4], degrees=True) * Rotation.from_euler("x", mid[3], degrees=True)
        # Path-induced rotation variation is bounded by sum of joint travel.
        theta = math.radians(abs(b[3] - a[3]) + abs(b[4] - a[4])) / 2
        translation = np.abs(b[:3] - a[:3]) / 2
        for name, corners, radius in shells:
            center = R.apply(corners) + mid[:3]
            rotational_error = 2 * radius * math.sin(min(math.pi, theta) / 2)
            margin = translation + rotational_error + clearance
            lo = center.min(axis=0) - margin
            hi = center.max(axis=0) + margin
            for obs, (l, h) in targets:
                if np.all(lo <= h) and np.all(hi >= l):
                    count += 1
                    if len(issues) < 500:
                        issues.append(
                            {
                                "segment": i,
                                "component": name,
                                "obstacle": obs,
                                "reason": "possible swept rotary envelope overlap",
                            }
                        )
    return {
        "screen_pass": count == 0,
        "issue_count": count,
        "issues": issues,
        "qualified_for_machine": False,
        "scope": "conservative rigid A/C envelope under specified interpolation; no machine linkage or controller qualification",
    }


def tapered_wire_path(lower_profile, upper_profile, lower_z, upper_z, max_wire_angle_deg, clearance_mm=0):
    """Synchronized upper/lower polygon path for explicitly corresponding wire stations.

    Caller supplies compensated profile station pairs; no automatic kerf side,
    wire lag, spark gap or anti-collision controller behavior is assumed.
    """
    require(
        isinstance(lower_profile, list)
        and len(lower_profile) == len(upper_profile)
        and 3 <= len(lower_profile) <= 5000,
        "Corresponding profile station count",
    )
    lower = np.array([vector(q, 2, "lower profile") for q in lower_profile])
    upper = np.array([vector(q, 2, "upper profile") for q in upper_profile])
    z0 = number(lower_z, "lower Z")
    z1 = number(upper_z, "upper Z", z0 + 1e-6, 1e7)
    maximum = number(max_wire_angle_deg, "wire taper angle", 0, 89)
    clearance = number(clearance_mm, "clearance", 0, 1e5)
    require(
        np.all(np.linalg.norm(np.roll(lower, -1, axis=0) - lower, axis=1) > 1e-8)
        and np.all(np.linalg.norm(np.roll(upper, -1, axis=0) - upper, axis=1) > 1e-8),
        "Repeated stations or explicitly duplicated closure",
    )
    # For linearly interpolated corresponding positions, lateral offset norm
    # is convex; maximum taper on each segment is achieved at an endpoint.
    delta = upper - lower
    angles = np.degrees(np.arctan2(np.linalg.norm(delta, axis=1), z1 - z0))
    rows = [
        {
            "lower_mm": [*a, z0],
            "upper_mm": [*b, z1],
            "wire_angle_deg": float(v),
            "wire_length_mm": float(math.hypot(z1 - z0, np.linalg.norm(b - a))),
        }
        for a, b, v in zip(lower, upper, angles)
    ]
    rows.append(rows[0])
    return clean(
        {
            "stations": rows,
            "max_angle_deg": float(angles.max()),
            "angle_screen_pass": float(angles.max()) <= maximum,
            "required_clearance_mm": clearance,
            "qualified_for_machine": False,
            "scope": "linear synchronized paired station geometry; no feed, spark-gap compensation or machine command",
        }
    )


def operation_template(template, parameters, job):
    """Validated numerical parameter bindings for reusable machining operations.

    Expands a declarative template against a supplied setup and recomputes
    the local toolpath verifier, without executing arbitrary scripts.
    """
    from .cad import resolve_parameters
    from .cam import path_plan
    from .core import digest
    import copy

    require(isinstance(template, dict) and set(template) == {"id", "parameters", "operations"}, "Template structure")
    require(isinstance(template["id"], str) and 0 < len(template["id"]) <= 80, "Template ID")
    schema = template["parameters"]
    require(
        isinstance(schema, dict)
        and 1 <= len(schema) <= 100
        and isinstance(parameters, dict)
        and set(parameters) == set(schema),
        "Parameter contract",
    )
    env = {}
    for key, r in schema.items():
        require(isinstance(key, str) and key.isidentifier(), "Parameter name")
        lo = number(r["min"], "parameter minimum", -1e7, 1e7)
        hi = number(r["max"], "parameter maximum", lo, 1e7)
        env[key] = number(parameters[key], key, lo, hi)
    ops = resolve_parameters(template["operations"], env)
    require(isinstance(ops, list) and 1 <= len(ops) <= 100, "Template operation count")
    proposed = copy.deepcopy(job)
    proposed["operations"] = ops
    plan = path_plan(proposed)
    return {
        "template_id": template["id"],
        "template_sha256": digest(template),
        "parameters": env,
        "job": proposed,
        "plan": plan,
        "qualified_for_machine": False,
        "requires_review": True,
    }
