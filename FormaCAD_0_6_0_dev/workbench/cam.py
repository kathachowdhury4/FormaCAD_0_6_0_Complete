"""2.5D CAM planning and conservative verification. NC output is simulation-only."""

from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import numpy as np
from .core import require, number, vector, digest, InputError
from .cad import polygon
from .science import invoke


@dataclass(frozen=True)
class Move:
    kind: str
    end: tuple[float, float, float]
    feed: float
    operation: int


def box(row, label):
    lo = vector(row[0], 3, label)
    hi = vector(row[1], 3, label)
    require(all(a < b for a, b in zip(lo, hi)), f"{label} needs increasing bounds")
    return lo, hi


def inside(point, bounds, margin=0):
    return all(a + margin <= p <= b - margin for p, a, b in zip(point, *bounds))


def levels(top, bottom, step):
    require(bottom < top, "Depth must be below top")
    n = math.ceil((top - bottom) / step)
    require(n <= 300, "Depth pass budget")
    return [max(bottom, top - step * (i + 1)) for i in range(n)]


def boundary_distance(p, poly):
    p = np.array(p)
    d = math.inf
    inclusion = False
    for a, b in zip(poly, poly[1:] + poly[:1]):
        a = np.array(a)
        b = np.array(b)
        v = b - a
        t = np.clip(np.dot(p - a, v) / np.dot(v, v), 0, 1)
        d = min(d, float(np.linalg.norm(p - a - t * v)))
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]:
            inclusion = not inclusion
    return d if inclusion else -d


def segment_distance_2d(a, b, c, d):
    """Exact finite-segment distance in 2D up to floating-point precision."""
    a, b, c, d = (np.asarray(p, dtype=float) for p in (a, b, c, d))
    ab = b - a
    cd = d - c
    cross = lambda u, v: float(u[0] * v[1] - u[1] * v[0])
    denom = cross(ab, cd)
    if abs(denom) > 1e-15 * max(1.0, np.linalg.norm(ab) * np.linalg.norm(cd)):
        t = cross(c - a, cd) / denom
        u = cross(c - a, ab) / denom
        if 0 <= t <= 1 and 0 <= u <= 1:
            return 0.0

    def point_segment(p, x, y):
        v = y - x
        norm = float(v @ v)
        t = float(np.clip((p - x) @ v / norm, 0, 1)) if norm else 0.0
        return float(np.linalg.norm(p - x - t * v))

    return min(point_segment(a, c, d), point_segment(b, c, d), point_segment(c, a, b), point_segment(d, a, b))


def verify_pocket_segment(a, b, poly, radius):
    """Centerline remains inside and a circular cutter clears all boundary edges."""
    if min(boundary_distance(a, poly), boundary_distance(b, poly)) < radius - 1e-4:
        return False
    return all(segment_distance_2d(a, b, c, d) >= radius - 1e-4 for c, d in zip(poly, poly[1:] + poly[:1]))


def intersects_segment_box(start, end, bounds):
    """Exact segment vs AABB slab test (used with expanded conservative holder/cutter box)."""
    low, high = bounds
    t0, t1 = 0.0, 1.0
    for a, b, l, h in zip(start, end, low, high):
        d = b - a
        if abs(d) < 1e-12:
            if a < l or a > h:
                return False
        else:
            u, v = sorted(((l - a) / d, (h - a) / d))
            t0 = max(t0, u)
            t1 = min(t1, v)
            if t0 > t1:
                return False
    return True


def screen_moves(moves, start, stock, machine, fixtures, safe, radius, tool_length, holder_radius, holder_length):
    """Axis limits, low rapids, clamps and holder for a list of (kind, end point)."""
    issues = []
    a = start
    slo, shi = stock
    # Holder and cutter are conservatively enclosed by swept rectangular prisms.
    bodies = [
        (
            f"{part}_fixture_collision",
            {"fixture": n},
            ((lo[0] - r, lo[1] - r, lo[2] - zhi), (hi[0] + r, hi[1] + r, hi[2] - zlo)),
        )
        for n, (lo, hi) in enumerate(fixtures)
        for part, r, zlo, zhi in (
            ("cutter", radius, 0, tool_length),
            ("holder", holder_radius, tool_length, tool_length + holder_length),
        )
    ]
    # The tool holder must not penetrate unmachined stock.
    bodies.append(
        (
            "holder_stock_collision",
            {},
            (
                (slo[0] - holder_radius, slo[1] - holder_radius, slo[2] - tool_length - holder_length),
                (shi[0] + holder_radius, shi[1] + holder_radius, shi[2] - tool_length),
            ),
        )
    )
    for index, (kind, b) in enumerate(moves):
        if not (inside(a, machine) and inside(b, machine)):
            issues.append({"move": index, "failure": "axis_limit"})
        if kind == "rapid" and abs(a[0] - b[0]) + abs(a[1] - b[1]) > 1e-8 and min(a[2], b[2]) < safe - 1e-8:
            issues.append({"move": index, "failure": "rapid_below_clearance"})
        issues += [
            {"move": index, "failure": name, **extra}
            for name, extra, expanded in bodies
            if intersects_segment_box(a, b, expanded)
        ]
        a = b
    return issues


def path_plan(job):
    stock = box(job["stock"], "stock bounds")
    machine = box(job["machine"], "machine bounds")
    require(inside(stock[0], machine) and inside(stock[1], machine), "Stock outside machine")
    top = stock[1][2]
    safe = number(job["safe_z"], "safe Z", top + 0.01, machine[1][2])
    diameter = number(job["tool_diameter"], "diameter", 0.01, 500)
    radius = diameter / 2
    tool_length = number(job.get("tool_length", 40), "tool length", 0.1, 1000)
    holder_radius = number(job.get("holder_radius", radius * 1.5), "holder radius", radius, 500)
    holder_length = number(job.get("holder_length", 40), "holder length", 0.1, 1000)
    rapid = number(job.get("rapid", 3000), "rapid", 1, 100000)
    feed = number(job["feed"], "feed", 1, 100000)
    plunge = number(job.get("plunge", feed / 3), "plunge", 1, feed)
    rpm = number(job.get("rpm", 3000), "spindle", 1, 100000)
    ops = job["operations"]
    require(isinstance(ops, list) and 1 <= len(ops) <= 100, "Operation count")
    moves = []
    position = (stock[0][0], stock[0][1], safe)
    start = position
    fixtures = [box(b, "fixture bounds") for b in job.get("fixtures", [])]
    require(len(fixtures) <= 50, "Fixture budget")

    def add(kind, xyz, f, idx):
        nonlocal position
        p = tuple(float(v) for v in xyz)
        if p != position:
            moves.append(Move(kind, p, f, idx))
            position = p
        require(len(moves) <= 30000, "Move budget")

    def traverse(path, z, idx, closed=False):
        p = list(path)
        require(len(p) > 0, "Empty path")
        if closed:
            p.append(p[0])
        x, y = p[0]
        add("rapid", (position[0], position[1], safe), rapid, idx)
        add("rapid", (x, y, safe), rapid, idx)
        add("cut", (x, y, z), plunge, idx)
        for x, y in p[1:]:
            add("cut", (x, y, z), feed, idx)
        add("rapid", (position[0], position[1], safe), rapid, idx)

    for i, o in enumerate(ops):
        strategy = o["strategy"]
        bottom = number(o["depth"], "cut Z", stock[0][2], top - 0.001)
        passes = levels(top, bottom, number(o["stepdown"], "stepdown", 0.01, 500))
        if strategy in ("pocket", "zigzag", "contour"):
            poly = polygon(o["boundary"])
            require(
                all(stock[0][0] <= x <= stock[1][0] and stock[0][1] <= y <= stock[1][1] for x, y in poly),
                "Pocket boundary outside stock",
            )
            stepover = number(o.get("stepover", diameter * 0.45), "stepover", 0.01, diameter * 0.75)
            raw = invoke(
                "engineering.pocket_contour" if strategy != "zigzag" else "engineering.pocket_zigzag",
                {"boundary": poly, "tool_d": diameter, "stepover": stepover},
            )["result"]
            require(bool(raw), "No tool fits inside boundary")
            if strategy == "contour":
                raw = raw[:1]
            closed = strategy != "zigzag"
            # Verify the whole finite cutter-center segment against every boundary edge.
            for path in raw:
                path = list(path)
                segments = list(zip(path, path[1:] + ([path[0]] if closed else [])))
                for a, b in segments:
                    if not verify_pocket_segment(a, b, poly, radius):
                        raise InputError(
                            "Toolpath cannot be verified inside pocket; unsupported polygon or excessive cutter offset"
                        )
            for z in passes:
                for path in raw:
                    traverse(path, z, i, closed)
        elif strategy == "drill":
            holes = o["holes"]
            require(1 <= len(holes) <= 500, "Hole count")
            for pt in holes:
                x, y = vector(pt, 2, "hole center")
                require(
                    stock[0][0] + radius <= x <= stock[1][0] - radius
                    and stock[0][1] + radius <= y <= stock[1][1] - radius,
                    "Hole outside stock",
                )
                for z in passes:
                    traverse([(x, y)], z, i)
        elif strategy == "face":
            xmin, ymin = stock[0][:2]
            xmax, ymax = stock[1][:2]
            stepover = number(o.get("stepover", diameter * 0.5), "stepover", 0.01, diameter * 0.75)
            count = math.ceil((ymax - ymin) / stepover) + 1
            require(count <= 1000, "Face path budget")
            paths = [[(xmin - radius, y), (xmax + radius, y)] for y in np.linspace(ymin, ymax, count)]
            for z in passes:
                for path in paths:
                    traverse(path, z, i)
        else:
            raise InputError(f"Unsupported strategy: {strategy}")
    issues = screen_moves(
        [(m.kind, m.end) for m in moves],
        start,
        stock,
        machine,
        fixtures,
        safe,
        radius,
        tool_length,
        holder_radius,
        holder_length,
    )
    prev = start
    seconds = 0.0
    cut_mm = 0.0
    rapid_mm = 0.0
    for m in moves:
        dist = math.dist(prev, m.end)
        seconds += 60 * dist / m.feed
        if m.kind == "cut":
            cut_mm += dist
        else:
            rapid_mm += dist
        prev = m.end
    # Exact emitted coordinate motions are compared with the planned trajectory in tests.
    nc = None
    if not issues:
        lines = [
            "(SIMULATION ONLY - NOT MACHINE QUALIFIED)",
            "G21 G90 G17",
            f"G0 X{start[0]:.4f} Y{start[1]:.4f} Z{start[2]:.4f}",
            f"M3 S{rpm:.0f}",
        ]
        for m in moves:
            code = "G0" if m.kind == "rapid" else "G1"
            x, y, z = m.end
            lines.append(f"{code} X{x:.4f} Y{y:.4f} Z{z:.4f}" + (f" F{m.feed:.3f}" if m.kind == "cut" else ""))
        lines.extend(["M5", "M30"])
        nc = "\n".join(lines) + "\n"
    return {
        "moves": [asdict(m) for m in moves],
        "start": start,
        "issues": issues[:500],
        "issue_count": len(issues),
        "geometric_screen_pass": not issues,
        "qualified_for_machine": False,
        "nc_preview": nc,
        "cycle_estimate_s": seconds,
        "cut_mm": cut_mm,
        "rapid_mm": rapid_mm,
        "job_sha256": digest(job),
    }


def inspection(characteristics, measurements):
    require(isinstance(characteristics, list) and 1 <= len(characteristics) <= 1000, "Characteristics")
    rows = []
    seen = set()
    for c in characteristics:
        i = c["id"]
        require(isinstance(i, str) and i not in seen, "Duplicate characteristic")
        seen.add(i)
        lower = number(c["lower_mm"], "lower")
        upper = number(c["upper_mm"], "upper")
        require(lower <= upper, "Inverted tolerance")
        m = measurements.get(i)
        if m is None:
            rows.append({"id": i, "status": "missing"})
            continue
        v = number(m["value_mm"], "measurement")
        u = number(m["uncertainty_mm"], "uncertainty", 0, 1e5)
        state = (
            "pass"
            if v - u >= lower and v + u <= upper
            else ("fail" if v + u < lower or v - u > upper else "indeterminate")
        )
        rows.append({"id": i, "value_mm": v, "uncertainty_mm": u, "status": state})
    return {"characteristics": rows, "accepted": all(r["status"] == "pass" for r in rows)}


def stock_preview(job, plan, cell_mm=1.0):
    """Height-field approximation for vertical flat-end cutting only, no qualification."""
    lo, hi = box(job["stock"], "stock")
    step = number(cell_mm, "cell mm", 0.1, 50)
    nx, ny = math.ceil((hi[0] - lo[0]) / step), math.ceil((hi[1] - lo[1]) / step)
    require(nx * ny <= 200000, "Stock grid budget")
    xs = lo[0] + (np.arange(nx) + 0.5) * (hi[0] - lo[0]) / nx
    ys = lo[1] + (np.arange(ny) + 0.5) * (hi[1] - lo[1]) / ny
    h = np.full((ny, nx), hi[2])
    r = job["tool_diameter"] / 2
    prev = np.array(plan["start"])
    count = 0
    for m in plan["moves"]:
        end = np.array(m["end"])
        if m["kind"] == "cut":
            samples = max(1, math.ceil(np.linalg.norm(end - prev) / max(step / 2, 0.1)))
            count += samples
            require(count <= 200000, "Stock simulation sample limit")
            for t in np.linspace(0, 1, samples + 1):
                x, y, z = prev + (end - prev) * t
                ix = np.where(np.abs(xs - x) <= r)[0]
                iy = np.where(np.abs(ys - y) <= r)[0]
                if ix.size and iy.size:
                    sel = (xs[ix][None, :] - x) ** 2 + (ys[iy][:, None] - y) ** 2 <= r * r
                    sub = h[np.ix_(iy, ix)]
                    sub[sel] = np.minimum(sub[sel], z)
                    h[np.ix_(iy, ix)] = sub
        prev = end
    area = (hi[0] - lo[0]) * (hi[1] - lo[1]) / (nx * ny)
    return {
        "removed_mm3": float(((hi[2] - h) * area).sum()),
        "height_mm": h.tolist(),
        "grid": [nx, ny],
        "approximate": True,
        "scope": "vertical flat-end tool height field; no remaining-stock guarantee",
    }
