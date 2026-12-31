"""Continuous conservative capsule screens and bounded robot path planning."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, integer, vector
from .cam import box


def segment_box_distance(a, b, lo, hi):
    """Exact piecewise quadratic segment/AABB separation (floating point)."""
    a, b, lo, hi = map(lambda x: np.asarray(x, dtype=float), (a, b, lo, hi))
    d = b - a
    breaks = [0.0, 1.0]
    for j in range(3):
        if abs(d[j]) > 1e-15:
            for edge in (lo[j], hi[j]):
                t = (edge - a[j]) / d[j]
                if 0 < t < 1:
                    breaks.append(float(t))
    breaks = sorted(set(breaks))
    best = math.inf

    def value(t):
        p = a + t * d
        return float(np.linalg.norm(np.maximum(np.maximum(lo - p, p - hi), 0)))

    for l, r in zip(breaks, breaks[1:]):
        p = a + (l + r) / 2 * d
        below = p < lo
        above = p > hi
        active = below | above
        bound = np.where(below, lo, hi)
        den = float(d[active] @ d[active])
        t = np.clip(float(d[active] @ (bound[active] - a[active])) / den, l, r) if den > 0 else l
        best = min(best, value(l), value(r), value(t))
    return best


def _segment_distance(a, b, c, d):
    """Minimum between two closed 3D segments using boundary and interior candidates."""
    a, b, c, d = map(np.asarray, (a, b, c, d))
    u = b - a
    v = d - c
    w = a - c

    def point_segment(p, x, y):
        n = y - x
        den = float(n @ n)
        t = np.clip(float((p - x) @ n) / den, 0, 1) if den else 0
        return float(np.linalg.norm(p - x - t * n))

    best = min(point_segment(a, c, d), point_segment(b, c, d), point_segment(c, a, b), point_segment(d, a, b))
    A = np.column_stack((u, -v))
    if np.linalg.matrix_rank(A) == 2:
        x = np.linalg.lstsq(A, -w, rcond=None)[0]
        if np.all(x >= 0) and np.all(x <= 1):
            best = min(best, float(np.linalg.norm(w + A @ x)))
    return best


def _unit(q):
    v = np.array(vector(q, 3, "axis", -1, 1))
    mag = np.linalg.norm(v)
    require(mag > 1e-10, "Zero rotation axis")
    return v / mag


def _slerp(a, b):
    dot = float(np.clip(a @ b, -1, 1))
    angle = math.atan2(float(np.linalg.norm(np.cross(a, b))), dot)
    require(angle < math.pi - 1e-8, "Antipodal axes require an intermediate orientation")
    if angle == 0:
        return (lambda t: a), 0.0
    tangent = np.cross(np.cross(a, b), a)
    tangent /= np.linalg.norm(tangent)
    return (lambda t: math.cos(t * angle) * a + math.sin(t * angle) * tangent), angle


def _screen_interval(distance, lipschitz, tolerance, max_depth, budget):
    """A distance lower bound on each subinterval, unresolved fails closed."""
    stack = [(0.0, 1.0, 0)]
    queries = 0
    minimum = math.inf
    uncertain = False
    while stack:
        l, r, depth = stack.pop()
        if queries >= budget:
            return {
                "status": "unresolved_budget",
                "queries": queries,
                "sample_minimum_mm": None if minimum == math.inf else minimum,
            }
        mid = (l + r) / 2
        d = distance(mid)
        queries += 1
        minimum = min(minimum, d)
        if d < -tolerance:
            return {"status": "envelope_intersection", "queries": queries, "sample_minimum_mm": minimum}
        if d - lipschitz * (r - l) / 2 >= tolerance:
            continue
        if depth >= max_depth:
            uncertain = True
            continue
        stack.extend(((mid, r, depth + 1), (l, mid, depth + 1)))
    return {
        "status": "unresolved_near_contact" if uncertain else "separation_bounded",
        "queries": queries,
        "sample_minimum_mm": minimum,
    }


def tool_assembly_clearance(
    poses, components, obstacles, clearance_mm=0, tolerance_mm=0.001, max_depth=14, query_budget=30000
):
    """Sweep compound axial capsules along linear TCP and spherical axis interpolation.

    Capsules are *supplied conservative envelopes*, not inferred machine CAD.
    Their spherical ends may overestimate true solids. Intersection means an
    unsafe envelope, not proof of actual material collision.
    """
    require(isinstance(poses, list) and 2 <= len(poses) <= 1000, "Pose count")
    require(isinstance(components, list) and 1 <= len(components) <= 20, "Component count")
    require(isinstance(obstacles, list) and 1 <= len(obstacles) <= 30, "Obstacle count")
    tol = number(tolerance_mm, "tolerance", 1e-7, 1)
    gap = number(clearance_mm, "clearance", 0, 1000)
    depth = integer(max_depth, "subdivision depth", 0, 18)
    budget = integer(query_budget, "query budget", 1, 100000)
    obstacles = [tuple(map(np.array, box(o, "obstacle"))) for o in obstacles]
    parts = []
    ids = set()
    for c in components:
        key = c["id"]
        require(isinstance(key, str) and key not in ids, "Unique component id")
        ids.add(key)
        z0 = number(c["start_mm"], "axial start", -2000, 2000)
        z1 = number(c["end_mm"], "axial end", z0, 2000)
        radius = number(c["radius_mm"], "envelope radius", 0.001, 1000)
        parts.append((key, z0, z1, radius))
    require(budget * len(parts) * len(obstacles) <= 5_000_000, "Compound envelope evaluation budget")
    point = [(np.array(vector(p["tcp"], 3, "TCP")), _unit(p["axis"])) for p in poses]
    rows = []
    used = 0
    max_extent = max(max(abs(a), abs(b)) for _, a, b, _ in parts)
    for idx, ((a, na), (b, nb)) in enumerate(zip(point, point[1:])):
        orient, angle = _slerp(na, nb)
        bound = float(np.linalg.norm(b - a)) + max_extent * angle

        def distance(t):
            p = a + t * (b - a)
            n = orient(t)
            return min(
                segment_box_distance(p + z0 * n, p + z1 * n, lo, hi) - radius - gap
                for _, z0, z1, radius in parts
                for lo, hi in obstacles
            )

        result = _screen_interval(distance, bound, tol, depth, max(0, budget - used))
        used += result["queries"]
        rows.append({"segment": idx, **result, "motion_lipschitz_mm": bound})
    return {
        "segments": rows,
        "screen_pass": all(r["status"] == "separation_bounded" for r in rows),
        "distance_sample_count": used,
        "qualified_for_machine": False,
        "release_authorized": False,
        "scope": "Continuous conservative axial capsule envelopes against boxes along defined TCP/axis interpolation; not controller motion or full machine geometry.",
    }


class _Robot:
    """DH chain with one supplied enclosing capsule per origin-to-origin link."""

    def __init__(self, dh, obstacles, clearance):
        require(isinstance(dh, list) and 2 <= len(dh) <= 8, "Link count")
        self.rows = []
        self.limits = []
        self.radii = []
        for p in dh:
            a = number(p["a_mm"], "DH a")
            d = number(p["d_mm"], "DH d")
            alpha = math.radians(number(p["alpha_deg"], "DH alpha", -360, 360))
            offset = math.radians(number(p.get("offset_deg", 0), "DH offset", -720, 720))
            lo, hi = vector(p["limits_deg"], 2, "joint limits", -720, 720)
            require(lo < hi, "Invalid joint limits")
            self.rows.append((a, d, alpha, offset))
            self.limits.append((lo, hi))
            self.radii.append(number(p["radius_mm"], "link envelope radius", 0.001, 1000))
        self.limits = np.radians(np.asarray(self.limits))
        require(isinstance(obstacles, list) and len(obstacles) <= 30, "Obstacle count")
        self.obstacles = [tuple(map(np.array, box(b, "obstacle"))) for b in obstacles]
        self.clearance = clearance
        self.reach = sum(math.hypot(a, d) for a, d, _, _ in self.rows)
        require(self.reach > 1e-8, "Degenerate robot")

    def state(self, values):
        q = np.radians(vector(values, len(self.rows), "joint angles", -720, 720))
        require(np.all(q >= self.limits[:, 0]) and np.all(q <= self.limits[:, 1]), "Joint limit violation")
        return q

    def origins(self, q):
        T = np.eye(4)
        points = [T[:3, 3].copy()]
        for angle, (a, d, alpha, offset) in zip(q, self.rows):
            t = angle + offset
            c, s = math.cos(t), math.sin(t)
            ca, sa = math.cos(alpha), math.sin(alpha)
            T = T @ np.array([[c, -s * ca, s * sa, a * c], [s, c * ca, -c * sa, a * s], [0, sa, ca, d], [0, 0, 0, 1]])
            points.append(T[:3, 3].copy())
        return points

    def distance(self, q):
        p = self.origins(q)
        dist = []
        for i, r in enumerate(self.radii):
            dist.extend(segment_box_distance(p[i], p[i + 1], lo, hi) - r - self.clearance for lo, hi in self.obstacles)
            for j in range(i + 2, len(self.radii)):
                dist.append(_segment_distance(p[i], p[i + 1], p[j], p[j + 1]) - r - self.radii[j] - self.clearance)
        return min(dist, default=1e12)

    def screen(self, a, b, tol, depth, budget):
        # Every link endpoint speed <= total reach * sum joint angular rates.
        # Pair separation can change at most twice that bound.
        bound = 2 * self.reach * float(np.sum(np.abs(b - a)))
        return _screen_interval(lambda t: self.distance(a + t * (b - a)), bound, tol, depth, budget)


def robot_path(
    dh,
    start_deg,
    goal_deg,
    obstacles,
    clearance_mm=0,
    tolerance_mm=0.01,
    max_depth=12,
    iterations=500,
    step_deg=15,
    seed=0,
    query_budget=30000,
):
    """Deterministic seeded joint-space RRT with continuous edge certification."""
    gap = number(clearance_mm, "clearance", 0, 1000)
    tol = number(tolerance_mm, "tolerance", 1e-7, 1)
    depth = integer(max_depth, "depth", 0, 16)
    limit = integer(iterations, "iterations", 1, 5000)
    step = math.radians(number(step_deg, "extension step", 0.1, 90))
    budget = integer(query_budget, "query budget", 1, 100000)
    seed = integer(seed, "seed", 0, 2**32 - 1)
    robot = _Robot(dh, obstacles, gap)
    n = len(dh)
    require(
        budget * max(1, n * len(obstacles) + (n - 1) * (n - 2) // 2) <= 5_000_000, "Robot collision evaluation budget"
    )
    start = robot.state(start_deg)
    goal = robot.state(goal_deg)
    if budget < 2:
        return {"feasible": False, "reason": "endpoint query budget exhausted", "release_authorized": False}
    if min(robot.distance(start), robot.distance(goal)) < tol:
        return {"feasible": False, "reason": "endpoint envelope clearance insufficient", "release_authorized": False}
    nodes = [start]
    parents = [None]
    used = 2
    rng = np.random.default_rng(seed)
    checks = []

    def connect(a, b):
        nonlocal used
        result = robot.screen(a, b, tol, depth, max(0, budget - used))
        used += result["queries"]
        return result["status"] == "separation_bounded", result

    ok, _ = connect(start, goal)
    if ok:
        route = [start, goal]
    else:
        route = None
        for i in range(limit):
            if used >= budget:
                break
            target = goal if i % 5 == 0 else rng.uniform(robot.limits[:, 0], robot.limits[:, 1])
            j = int(np.argmin([np.linalg.norm(x - target) for x in nodes]))
            d = target - nodes[j]
            norm = np.linalg.norm(d)
            if norm < 1e-10:
                continue
            q = nodes[j] + d * min(1.0, step / norm)
            good, _ = connect(nodes[j], q)
            if not good:
                continue
            nodes.append(q)
            parents.append(j)
            good, _ = connect(q, goal)
            if good:
                route = [goal]
                idx = len(nodes) - 1
                while idx is not None:
                    route.append(nodes[idx])
                    idx = parents[idx]
                route.reverse()
                break
    if route is None:
        return {
            "feasible": False,
            "reason": "no certified path within work budget",
            "nodes": len(nodes),
            "queries": used,
            "release_authorized": False,
        }
    for a, b in zip(route, route[1:]):
        good, result = connect(a, b)
        checks.append(result)
        if not good:
            return {
                "feasible": False,
                "reason": "final path could not be independently re-screened within allowance",
                "queries": used,
                "release_authorized": False,
            }
    return {
        "feasible": True,
        "joint_path_deg": [np.degrees(q) for q in route],
        "link_origins_mm": [robot.origins(q) for q in route],
        "edge_checks": checks,
        "nodes": len(nodes),
        "queries": used,
        "release_authorized": False,
        "scope": "DH origin-to-origin supplied capsule envelopes; nonadjacent self-contact and boxes; adjacent link contact, cables, dynamic limits and calibration excluded.",
    }


def blended_polyline(
    positions, corner_tolerance_mm, acceleration_mm_s2, requested_feed_mm_min, chord_tolerance_mm=0.01
):
    """Circular tangent fillets of a 3D polyline with conservative corner deviation."""
    require(isinstance(positions, list) and 2 <= len(positions) <= 1000, "Path point count")
    p = np.array([vector(q, 3, "position") for q in positions])
    delta = np.diff(p, axis=0)
    length = np.linalg.norm(delta, axis=1)
    require(np.all(length > 1e-8), "Coincident waypoints")
    unit = delta / length[:, None]
    tol = number(corner_tolerance_mm, "corner tolerance", 1e-6, 100)
    acc = number(acceleration_mm_s2, "acceleration", 1e-6, 1e8)
    feed = number(requested_feed_mm_min, "feed", 0.001, 1e6)
    chord = number(chord_tolerance_mm, "chord tolerance", 1e-6, 10)
    pieces = []
    cursor = p[0]
    stops = []
    corners = []
    sample_count = 0
    for i in range(1, len(p) - 1):
        u, v = unit[i - 1], unit[i]
        theta = math.acos(float(np.clip(u @ v, -1, 1)))
        if theta < 1e-7:
            continue
        if theta > math.pi - 1e-5:
            pieces.append({"kind": "line", "start": cursor, "end": p[i]})
            cursor = p[i]
            stops.append(i)
            continue
        half = theta / 2
        tan = math.tan(half)
        sec_minus = 2 * math.sin(half / 2) ** 2 / math.cos(half)
        # Each endpoint uses at most 45% of its adjacent segment; fillets never overlap.
        R = min(tol / sec_minus, 0.45 * min(length[i - 1], length[i]) / tan)
        setback = R * tan
        start = p[i] - setback * u
        end = p[i] + setback * v
        inward = (v - (v @ u) * u) / math.sin(theta)
        center = start + R * inward
        count = max(1, math.ceil(theta / min(math.pi / 12, 2 * math.acos(max(-1.0, 1 - min(chord, R) / R)))))
        sample_count += count + 1
        require(count <= 10000 and sample_count <= 100000, "Arc subdivision/output budget")
        a = start - center
        # radial vector a, tangent vector u
        pts = [center + a * math.cos(t) + R * u * math.sin(t) for t in np.linspace(0, theta, count + 1)]
        pts[0] = start
        pts[-1] = end
        pieces.extend(
            [
                {"kind": "line", "start": cursor, "end": start},
                {
                    "kind": "arc",
                    "points": pts,
                    "radius_mm": R,
                    "arc_length_mm": R * theta,
                    "sagitta_mm": R * (1 - math.cos(theta / (2 * count))),
                    "centripetal_speed_cap_mm_min": min(feed, 60 * math.sqrt(acc * R)),
                },
            ]
        )
        corners.append({"waypoint": i, "deviation_bound_mm": R * sec_minus, "radius_mm": R})
        cursor = end
    pieces.append({"kind": "line", "start": cursor, "end": p[-1]})
    return {
        "pieces": pieces,
        "corners": corners,
        "required_stops": stops,
        "release_authorized": False,
        "scope": "Geometric circular fillets and centripetal velocity caps; no complete tangential acceleration, jerk, stock or controller collision qualification.",
    }


def ac_machine_clearance(
    poses, tool_length_mm, components, obstacles, clearance_mm=0, tolerance_mm=0.001, max_depth=14, query_budget=30000
):
    """Continuous ideal A/C machine-axis-linear capsule screen.

    Machine pose is [X,Y,Z,A,C], XYZ at the ideal rotary pivot. The TCP is
    pivot minus tool_length * axis. This is not the TCP-linear motion screen.
    """
    from .motion_maturity import _axis

    require(isinstance(poses, list) and 2 <= len(poses) <= 2000, "Axis pose count")
    P = np.array([vector(row, 5, "machine pose") for row in poses])
    L = number(tool_length_mm, "tool length", 0.01, 2000)
    require(isinstance(components, list) and 1 <= len(components) <= 20, "Component count")
    require(isinstance(obstacles, list) and 1 <= len(obstacles) <= 30, "Obstacle count")
    gap = number(clearance_mm, "clearance", 0, 1000)
    tol = number(tolerance_mm, "tolerance", 1e-7, 1)
    depth = integer(max_depth, "depth", 0, 18)
    budget = integer(query_budget, "query budget", 1, 100000)
    boxes = [tuple(map(np.array, box(o, "obstacle"))) for o in obstacles]
    parts = []
    for c in components:
        z0 = number(c["start_mm"], "axial start", -2000, 2000)
        z1 = number(c["end_mm"], "axial end", z0, 2000)
        parts.append((z0 - L, z1 - L, number(c["radius_mm"], "radius", 0.001, 1000)))
    require(budget * len(parts) * len(boxes) <= 5_000_000, "A/C envelope evaluation budget")
    extent = max(max(abs(a), abs(b)) for a, b, _ in parts)
    used = 0
    rows = []
    for i, (a, b) in enumerate(zip(P, P[1:])):
        delta = b - a
        angle = math.radians(abs(delta[3]) + abs(delta[4]))
        bound = float(np.linalg.norm(delta[:3])) + extent * angle

        def distance(t):
            q = a + t * delta
            n = _axis(q[3], q[4])
            return min(
                segment_box_distance(q[:3] + z0 * n, q[:3] + z1 * n, lo, hi) - r - gap
                for z0, z1, r in parts
                for lo, hi in boxes
            )

        result = _screen_interval(distance, bound, tol, depth, max(0, budget - used))
        used += result["queries"]
        rows.append({"segment": i, **result, "motion_lipschitz_mm": bound})
    return {
        "segments": rows,
        "screen_pass": all(r["status"] == "separation_bounded" for r in rows),
        "queries": used,
        "release_authorized": False,
        "scope": "Ideal intersecting A/C axis-linear machine interpolation with supplied axial capsule envelopes; no proprietary controller or calibrated machine model.",
    }


def nc_trace_match(
    program,
    expected,
    start=None,
    position_tolerance_mm=0.001,
    rotary_tolerance_deg=0.001,
    feed_tolerance=0.001,
    rpm_tolerance=0.01,
):
    """Independent supported NC modal trace compared to an expected linear motion sequence.

    A one-to-one ordered comparison is deliberately required. Arc segmentation
    and inserted moves are not silently considered equivalent.
    """
    from .nc import interpret

    require(isinstance(expected, list) and 1 <= len(expected) <= 100000, "Expected move count")
    pos = number(position_tolerance_mm, "position tolerance", 1e-8, 10)
    rot = number(rotary_tolerance_deg, "rotary tolerance", 1e-8, 10)
    feedtol = number(feed_tolerance, "feed tolerance", 0, 100)
    rpmtol = number(rpm_tolerance, "spindle tolerance", 0, 100)
    ref_start = np.array(vector(start or [0] * 6, 6, "start"))
    parsed = interpret(program, start=ref_start.tolist())
    motions = parsed["motions"]
    issues = []
    max_xyz = 0.0
    max_rot = 0.0
    if len(motions) != len(expected):
        issues.append({"reason": "motion_count_mismatch", "observed": len(motions), "expected": len(expected)})
    for i, (got, want) in enumerate(zip(motions, expected)):
        end = np.array(vector(want["end"], 6, "expected end"))
        kind = want["kind"]
        require(kind in ("feed", "rapid"), "Expected motion type")
        tool = integer(want.get("tool", 1), "expected tool", 1, 9999)
        rpm = number(want.get("rpm", 3000), "expected spindle", 1, 1e6)
        error = np.maximum(np.abs(np.array(got["end"]) - end), np.abs(np.array(got["start"]) - ref_start))
        max_xyz = max(max_xyz, float(np.max(error[:3])))
        max_rot = max(max_rot, float(np.max(error[3:])))
        reasons = []
        if np.max(error[:3]) > pos or np.max(error[3:]) > rot:
            reasons.append("position_or_start_mismatch")
        if got["kind"] != kind:
            reasons.append("motion_type_mismatch")
        if got["tool"] != tool:
            reasons.append("tool_mismatch")
        direction = want.get("spindle_direction", "cw")
        require(direction in ("cw", "ccw"), "Expected spindle direction")
        if not got["spindle_on"] or got.get("spindle_direction") != direction or abs(got["spindle_rpm"] - rpm) > rpmtol:
            reasons.append("spindle_mismatch")
        if kind == "feed" and (
            got["feed_mm_min"] is None
            or abs(got["feed_mm_min"] - number(want["feed"], "expected feed", 0.001, 1e6)) > feedtol
        ):
            reasons.append("feed_mismatch")
        if got["arc_error_bound_mm"] > 0:
            reasons.append("unexpected_arc")
        if reasons:
            issues.append({"move": i, "line": got["line"], "reasons": reasons})
        ref_start = end
    if not parsed["program_end"]:
        issues.append({"reason": "program_end_missing"})
    return {
        "matches": not issues,
        "issues": issues,
        "maximum_axis_error_mm": max_xyz,
        "maximum_rotary_error_deg": max_rot,
        "observed_motion_count": len(motions),
        "release_authorized": False,
        "scope": "Ordered comparison of supported linear NC modal motions, not controller-specific qualification or equivalence of arbitrary toolpaths.",
    }
