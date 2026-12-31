"""Outline of a turned part: from a CAD model or typed in, with the grooves that a normal tool cannot reach."""

from __future__ import annotations

import math

import cadquery as cq
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from shapely.geometry import LineString, Polygon

from .core import number, require, vector
from .part_view import arc_steps, turned, view_of, wire_ring

STEEP = math.tan(math.radians(20))
Profile = list[list[float]]  # [z, radius], z falling from the front face at 0


def _axis(part: dict) -> tuple[np.ndarray, np.ndarray]:
    """Axis of the round faces with the largest area."""
    groups: list[tuple[np.ndarray, np.ndarray, float]] = []
    for f in view_of(part).shape.Faces():
        kind = f.geomType()
        if kind not in ("CYLINDER", "CONE"):
            continue
        s = BRepAdaptor_Surface(f.wrapped)
        a = (s.Cylinder() if kind == "CYLINDER" else s.Cone()).Axis()
        d = np.array([a.Direction().X(), a.Direction().Y(), a.Direction().Z()])
        at = np.array([a.Location().X(), a.Location().Y(), a.Location().Z()])
        d = d if tuple(np.round(d, 6)) > tuple(np.round(-d, 6)) else -d
        at = at - d * (at @ d)
        for k, (d2, at2, area) in enumerate(groups):
            if np.linalg.norm(d - d2) < 1e-6 and np.linalg.norm(at - at2) < 1e-4:
                groups[k] = (d2, at2, area + f.Area())
                break
        else:
            groups.append((d, at, f.Area()))
    require(bool(groups), "The part has no round faces, so it is not a turned part")
    d, at, _ = max(groups, key=lambda g: g[2])
    return d, at


def outline_of(part: dict, front: str = "end") -> dict:
    """Outer and inner outline of a round part. ``front`` is the end that points away from the chuck."""
    require(front in ("end", "start"), "The front must be 'end' or 'start'")
    d, at = _axis(part)
    axis = d if front == "end" else -d
    placed = turned(part, tuple(float(v) for v in axis))
    view = view_of(placed)
    from .part_view import turn_matrix

    x, y, _ = turn_matrix(axis) @ at
    size = view.width + 10 * max(abs(x), abs(y), 1)
    plane = cq.Face.makePlane(2 * size, 2 * size, cq.Vector(x, y, (view.low + view.high) / 2), cq.Vector(0, 1, 0))
    region = Polygon()
    for f in view.shape.intersect(plane).Faces():
        rings = [wire_ring(w, 0.001) for w in [f.outerWire(), *f.innerWires()]]
        flat = [np.column_stack([r[:, 2] - view.high, r[:, 0] - x]) for r in rings]
        region = region.union(Polygon(flat[0], flat[1:]).buffer(0))
    length = view.high - view.low
    half = region.intersection(Polygon([(1, 0), (1, size), (-length - 1, size), (-length - 1, 0)]))
    require(not half.is_empty, "The part has no material above its axis")
    outer, inner = _sides(half, length)
    round_volume = _turned_volume(half)
    return {
        "outer": outer,
        "inner": inner,
        "length_mm": length,
        "round": abs(round_volume - view.shape.Volume()) < 0.002 * round_volume,
        "round_volume_mm3": round_volume,
        "part_volume_mm3": view.shape.Volume(),
        "axis": axis.tolist(),
        "axis_at": at.tolist(),
    }


def _turned_volume(half: Polygon) -> float:
    """Volume of a half section turned around the axis (rule of Pappus)."""
    parts = half.geoms if hasattr(half, "geoms") else [half]
    return sum(2 * math.pi * p.centroid.y * p.area for p in parts if p.area > 0)


def _sides(half, length: float) -> tuple[Profile, Profile]:
    """Highest and lowest radius of the section along z, as outlines."""
    if hasattr(half, "geoms"):
        half = max(half.geoms, key=lambda p: p.area)
    ring = np.array(half.exterior.coords)[:-1]
    front = np.where(ring[:, 0] > -1e-6)[0]
    back = np.where(ring[:, 0] < -length + 1e-6)[0]
    require(len(front) and len(back), "The section does not reach both ends of the part")
    top_front, top_back = front[ring[front, 1].argmax()], back[ring[back, 1].argmax()]
    low_front, low_back = front[ring[front, 1].argmin()], back[ring[back, 1].argmin()]
    if not half.exterior.is_ccw:
        ring = ring[::-1]
        n = len(ring) - 1
        top_front, top_back, low_front, low_back = (n - k for k in (top_front, top_back, low_front, low_back))
    walk = lambda a, b: ring[a : b + 1] if a <= b else np.concatenate([ring[a:], ring[: b + 1]])
    # against the clock with z to the right: the upper side runs from the front to the back
    outer = walk(top_front, top_back)
    inner = walk(low_back, low_front)[::-1]
    clean = lambda p: [[float(z) + 0.0, float(max(r, 0.0))] for z, r in _plain(p)]
    outer, inner = clean(outer), clean(inner)
    return outer, [] if max(r for _, r in inner) < 1e-4 else inner


def _plain(points: np.ndarray) -> np.ndarray:
    """Without points on straight pieces."""
    line = LineString(points).simplify(1e-5)
    return np.array(line.coords)


def read_profile(rows, label: str, length: float | None = None) -> Profile:
    """Check a typed outline: z falls from 0, the radius is positive. A third value is the corner."""
    require(isinstance(rows, list) and 2 <= len(rows) <= 5000, f"The {label} needs at least two points")
    out = [list(vector(p, 3 if isinstance(p, (list, tuple)) and len(p) == 3 else 2, label, -1e5, 1e5)) for p in rows]
    require(all(a[0] >= b[0] - 1e-9 for a, b in zip(out, out[1:])), f"The {label} must run from the front to the chuck")
    require(all(p[1] >= 0 for p in out), f"The {label} has a negative radius")
    if length is not None:
        require(out[-1][0] >= -length - 1e-6, f"The {label} is longer than the part")
    return out


def with_corner(points: Profile, chord: float = 0.002) -> Profile:
    """Typed outline with optional third value: radius (positive) or chamfer (negative) at the corner."""
    out: Profile = []
    for k, row in enumerate(points):
        size = number(row[2], "corner", -1e3, 1e3) if len(row) > 2 else 0.0
        if size == 0 or k in (0, len(points) - 1):
            out.append(list(row[:2]))
            continue
        a, b, c = (np.array(points[j][:2], float) for j in (k - 1, k, k + 1))
        u, v = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        angle = math.acos(float(np.clip(u @ v, -1, 1)))
        require(1e-3 < angle < math.pi - 1e-3, "A corner value needs a real corner")
        cut = -size if size < 0 else size / math.tan(angle / 2)
        require(cut <= min(np.linalg.norm(a - b), np.linalg.norm(c - b)) + 1e-9, "The corner is larger than its sides")
        p, q = b + u * cut, b + v * cut
        if size < 0:
            out += [p.tolist(), q.tolist()]
            continue
        centre = b + (u + v) / np.linalg.norm(u + v) * size / math.sin(angle / 2)
        n = arc_steps(size, math.pi - angle, chord)
        first, turn = math.atan2(*(p - centre)[::-1]), math.pi - angle
        way = 1 if (p - centre)[0] * (q - centre)[1] - (p - centre)[1] * (q - centre)[0] > 0 else -1
        out += [
            (
                centre + size * np.array([math.cos(first + way * turn * i / n), math.sin(first + way * turn * i / n)])
            ).tolist()
            for i in range(n + 1)
        ]
    return out


def grooves(outer: Profile, smallest: float = 0.15) -> list[dict]:
    """Places where the radius falls steeply towards the chuck: a normal right-hand tool cannot follow there."""
    out, i = [], 0
    while i < len(outer) - 1:
        (z0, r0), (z1, r1) = outer[i], outer[i + 1]
        if r0 - r1 < smallest or (r0 - r1) < STEEP * (z0 - z1):
            i += 1
            continue
        j, low = i + 1, r1
        while j < len(outer) - 1 and outer[j][1] < r0 - 1e-6:
            low = min(low, outer[j][1])
            if (
                outer[j + 1][1] - outer[j][1] > smallest
                and (outer[j + 1][1] - outer[j][1]) >= STEEP * (outer[j][0] - outer[j + 1][0])
                and outer[j + 1][1] >= r0 - 1e-6
            ):
                j += 1
                break
            j += 1
        out.append(
            {
                "from_z": z0,
                "to_z": outer[j][0],
                "bottom_radius": low,
                "top_radius": min(r0, outer[j][1]) if outer[j][1] >= r0 - 1e-6 else r0,
                "open_end": outer[j][1] < r0 - 1e-6,
                "points": [list(p) for p in outer[i : j + 1]],
            }
        )
        i = j
    return out


def without_grooves(outer: Profile, found: list[dict]) -> Profile:
    """The outline that the turning tool follows: grooves are bridged at the height of their edges."""
    rows = [list(p) for p in outer]
    for g in found:
        out = []
        for z, r in rows:
            inside = g["to_z"] - 1e-9 <= z <= g["from_z"] + 1e-9
            out.append([z, max(r, g["top_radius"]) if inside else r])
        rows = out
    kept = [rows[0]]
    for p in rows[1:]:
        if p != kept[-1]:
            kept.append(p)
    return kept
