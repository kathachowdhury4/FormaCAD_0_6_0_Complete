"""Turning jobs for the screen: outline, blank, tools and operations become motions, checks and a lathe program.

Coordinates are (radius, z). z is 0 at the finished front face and falls towards the chuck. Every motion is the
motion of the programmed point of the tool: the tip where the two edges of the insert would meet, the left corner
of a grooving blade, the point of a drill. The nose radius is compensated here, so the control must not do it again.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from threading import Lock

import numpy as np
from shapely.affinity import translate
from shapely.geometry import LineString, MultiPoint, Polygon, box as rectangle
from shapely.ops import unary_union

from .arc_fit import fit_arcs
from .core import InputError, clean, digest, integer, number, require, vector
from .cutting_data import MATERIALS, SOURCE, material, round_down
from .part_features import THREADS
from .turning_outline import grooves, outline_of, read_profile, with_corner, without_grooves
from .turning_tools import _insert, bore_profile, thread_program, turn_profile, turning_post

KINDS = {
    "turning": "Outside insert",
    "boring": "Boring bar",
    "grooving": "Grooving blade",
    "threading": "Threading insert",
    "drill": "Drill",
}
CONTROLLERS = ("fanuc_t", "siemens_t")
CLEAR = 2.0
MOVE_LIMIT = 40_000
REAL_THICKNESS = 0.004  # mm; thinner skins in the section are chords of arcs
Point = tuple[float, float]


# ---- tools --------------------------------------------------------------------------------


@dataclass(frozen=True)
class LatheTool:
    """One tool with the outline of its cutting part and its holder, relative to the programmed point (z, radius)."""

    id: int
    name: str
    kind: str
    row: dict
    cutting: Polygon
    holder: Polygon

    @property
    def nose(self) -> float:
        return float(self.row.get("nose_radius_mm", 0.0))


def _insert_row(row: dict) -> dict:
    return {
        "shape": row.get("shape", "C"),
        "nose_radius_mm": number(row["nose_radius_mm"], "nose radius", 0.05, 10),
        "edge_length_mm": number(row.get("edge_length_mm", 12), "edge length", 1, 60),
        "cutting_edge_angle_deg": number(row.get("cutting_edge_angle_deg", 95), "cutting edge angle", 30, 120),
    }


def read_tool(row: dict) -> LatheTool:
    kind = row.get("kind")
    require(kind in KINDS, f"Lathe tool must be one of {', '.join(KINDS)}")
    if kind in ("turning", "boring"):
        insert = _insert_row(row)
        r = insert["nose_radius_mm"]
        shape = translate(_insert(insert)[0].simplify(0.001), r, r)
        if kind == "turning":
            holder = rectangle(3.0, insert["edge_length_mm"] * 0.75, 28.0, 90.0)
        else:
            bar = number(row["bar_diameter_mm"], "bar diameter", 1, 500)
            reach = number(row["reach_mm"], "reach of the bar", 1, 2000)
            from shapely.affinity import scale

            shape = scale(shape, 1, -1, origin=(0, 0)).intersection(rectangle(-1, -bar * 0.6, 60, 1))
            holder = rectangle(1.5, -bar, reach, -0.4).union(rectangle(reach, -bar - 20, reach + 60, 20))
    elif kind == "grooving":
        width, depth = number(row["width_mm"], "blade width", 0.2, 50), number(row["depth_mm"], "blade depth", 0.2, 500)
        shape = rectangle(0, 0, width, depth)
        side = min(0.15, width * 0.1)
        holder = rectangle(side, depth * 0.5, width - side, depth).union(rectangle(side, depth, 26.0, depth + 80.0))
    elif kind == "threading":
        size = number(row.get("edge_length_mm", 3), "edge length", 0.2, 40)
        half = size * math.tan(math.radians(30))
        inside = row.get("inside", False)
        up = -1 if inside else 1
        shape = Polygon([(0, 0), (half, up * size), (-half, up * size)])
        thick = number(row.get("bar_diameter_mm", 8), "bar diameter", 1, 200)
        holder = rectangle(-half, -size - thick, 90.0, -size) if inside else rectangle(-half, size, 24.0, size + 70.0)
    else:
        radius = number(row["diameter_mm"], "drill diameter", 0.1, 500) / 2
        flute = number(row["flute_mm"], "cutting length", 0.5, 3000)
        point = radius / math.tan(math.radians(number(row.get("tip_angle_deg", 140), "point angle", 60, 180) / 2))
        shape = Polygon([(0, 0), (point, radius), (flute, radius), (flute, 0)])
        holder = rectangle(flute, 0, flute + 50, radius + 8)
    return LatheTool(
        integer(row["id"], "tool number", 1, 99), str(row.get("name") or KINDS[kind])[:60], kind, row, shape, holder
    )


# ---- job ------------------------------------------------------------------------------------


@dataclass
class Lathe:
    """The checked job with the finished section and the blank."""

    job: dict
    outer: list
    inner: list
    length: float
    blank_radius: float
    blank_front: float
    blank_bore: float
    chuck_z: float
    limit_rpm: float
    tools: dict[int, LatheTool]
    rapid: float

    @property
    def section(self) -> Polygon:
        """Finished part, one side of the axis."""
        lower = [[p[0], p[1]] for p in reversed(self.inner)] if self.inner else [[-self.length, 0.0], [0.0, 0.0]]
        if self.inner and self.inner[-1][0] > -self.length + 1e-6:
            lower = [[-self.length, 0.0], *lower]
        return Polygon([*self.outer, *lower]).buffer(0)

    @property
    def blank(self) -> Polygon:
        back = self.chuck_z - number(self.job["blank"].get("clamped_mm", 25), "clamped length", 1, 1e4)
        return rectangle(back, self.blank_bore, self.blank_front, self.blank_radius)

    @property
    def chuck(self) -> Polygon:
        jaw = number(self.job["chuck"].get("jaw_mm", 30), "jaw length", 1, 1000)
        return rectangle(
            self.chuck_z - jaw - 60,
            self.blank_radius,
            self.chuck_z,
            number(self.job["chuck"]["radius_mm"], "chuck radius", 1, 5000),
        )


def read_job(job: dict) -> Lathe:
    require(isinstance(job, dict) and job.get("kind") == "turning", "This is not a turning job")
    part = job["profile"]
    outer = with_corner(read_profile(part["outer"], "outer outline"))
    inner = with_corner(read_profile(part["inner"], "inner outline")) if part.get("inner") else []
    length = -outer[-1][0]
    require(abs(outer[0][0]) < 1e-6 and length > 0.1, "The outer outline must start at z = 0 and have a length")
    require(not inner or abs(inner[0][0]) < 1e-6, "The inner outline must start at z = 0")
    blank = job["blank"]
    radius = number(blank["diameter_mm"], "blank diameter", 0.1, 1e4) / 2
    require(radius >= max(r for _, r in outer) - 1e-6, "The blank is thinner than the part")
    bore = number(blank.get("bore_mm", 0), "bore of the blank", 0, 2 * radius - 0.1) / 2
    require(
        not bore or (inner and bore <= min(r for _, r in inner) + 1e-6),
        "The bore of the blank is larger than the bore of the part",
    )
    chuck_z = number(job["chuck"]["z_mm"], "chuck position", -1e5, -length)
    rows = job["tools"]
    require(isinstance(rows, list) and 1 <= len(rows) <= 60, "Tool list size")
    tools = [read_tool(r) for r in rows]
    require(len({t.id for t in tools}) == len(tools), "Two tools have the same number")
    return Lathe(
        job, outer, inner, length, radius, number(blank.get("front_mm", 1), "allowance at the front", 0, 1000), bore, chuck_z,
        number(job.get("max_rpm", 3000), "speed limit", 10, 20000), {t.id: t for t in tools}, number(job.get("rapid", 10000), "rapid", 10, 1e5),
    )  # fmt: skip


@dataclass
class Path:
    """Motions of one operation. A motion is (kind, radius, z, feed per turn, arc or None)."""

    moves: list[tuple] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def add(self, kind: str, to: Point, feed: float = 0.0, arc: dict | None = None) -> None:
        r, z = float(to[0]), float(to[1])
        require(r >= -20 and math.isfinite(r) and math.isfinite(z), "Motion outside the lathe")
        self.moves.append((kind, r, z, float(feed), arc))
        require(len(self.moves) <= MOVE_LIMIT, "The operation has too many motions")

    def rapid(self, r: float, z: float) -> None:
        self.add("rapid", (r, z))

    def cut(self, r: float, z: float, feed: float) -> None:
        self.add("cut", (r, z), feed)


def _safe(q: Lathe) -> Point:
    return q.blank_radius + 5.0, q.blank_front + 5.0


def _go_home(q: Lathe, path: Path, inside: bool = False) -> None:
    r, z = _safe(q)
    if inside and path.moves:
        path.rapid(path.moves[-1][1], z)
    path.rapid(r, path.moves[-1][2] if path.moves and not inside else z)
    path.rapid(r, z)


def _values(op: dict, name: str, low: float, high: float, default: float | None = None) -> float:
    value = op.get(name, default)
    require(value is not None, f"Missing value {name}")
    return number(value, name.replace("_", " "), low, high)


def _kind(tool: LatheTool, kind: str) -> None:
    require(tool.kind == kind, f"This operation needs: {KINDS[kind]}")


# ---- operations --------------------------------------------------------------------------------


def _face(q: Lathe, op: dict, tool: LatheTool) -> Path:
    _kind(tool, "turning")
    path, feed = Path(), _values(op, "feed_mm_rev", 0.001, 5)
    step = _values(op, "depth_mm", 0.01, 20)
    keep = _values(op, "allowance_mm", 0, 10, 0.0)
    cuts = max(1, math.ceil((q.blank_front - keep) / step - 1e-9)) if q.blank_front > keep + 1e-9 else 1
    end = q.blank_bore - 1.0 if q.blank_bore else -tool.nose * 0.6
    _start(q, path)
    for k in range(cuts):
        z = q.blank_front - (q.blank_front - keep) * (k + 1) / cuts
        path.rapid(q.blank_radius + CLEAR, z)
        path.cut(end, z, feed)
        path.cut(end, z + 1.0, feed * 3)
        path.rapid(q.blank_radius + CLEAR, z + 1.0)
    _go_home(q, path)
    return path


def _start(q: Lathe, path: Path) -> None:
    path.rapid(*_safe(q))


def _turn(q: Lathe, tool: LatheTool, depth: float, feed: float, allowance: float) -> dict:
    profile = without_grooves(q.outer, grooves(q.outer))
    if profile[0][1] > 1e-6:
        # the outline starts at the front face, so that its first corner is rounded by the nose and not cut off
        profile = [[0.0, profile[0][1]], *profile[1:]]
    extra = [*profile, [q.length * -1 - 0.0, profile[-1][1]]]
    return turn_profile(_falling(extra), q.blank_radius, _insert_row(tool.row), depth, feed, allowance)


def _falling(rows: list) -> list:
    out = [rows[0]]
    for p in rows[1:]:
        if math.dist(p, out[-1]) > 1e-7:
            out.append(p)
    return out


def _rough(q: Lathe, op: dict, tool: LatheTool) -> Path:
    _kind(tool, "turning")
    path, feed = Path(), _values(op, "feed_mm_rev", 0.001, 5)
    allowance, nose = _values(op, "allowance_mm", 0, 10, 0.3), tool.nose
    found = _turn(q, tool, _values(op, "depth_mm", 0.01, 30), feed, allowance)
    _start(q, path)
    front = q.blank_front + CLEAR
    for (z0, r), (z1, _) in found["rough_passes"]:
        if z1 > q.blank_front - nose or r - nose < 0:
            continue
        del z0
        path.rapid(r - nose, front)
        path.cut(r - nose, z1 - nose, feed)
        path.cut(r - nose + 0.7, z1 - nose + 0.7, feed)
        path.rapid(r - nose + 0.7, front)
    centre = LineString(found["finish_center_path"])
    if allowance > 0:
        # one pass along the outline takes the steps away and leaves an even allowance
        moved = [centre.offset_curve(s * allowance, quad_segs=32) for s in (1, -1)]
        line = max(
            (m for m in moved if m.geom_type == "LineString"), key=lambda m: m.interpolate(0.5, normalized=True).y
        )
        _follow(q, path, [(r - nose, z - nose) for z, r in _one_way(line)], feed, front, start_above=False)
    _go_home(q, path)
    return path


def _one_way(line: LineString) -> list:
    points = list(line.coords)
    return points if points[0][0] >= points[-1][0] else points[::-1]


def _follow(q: Lathe, path: Path, points: list[Point], feed: float, front: float, start_above: bool) -> None:
    """Enter from the front, follow a line, leave outwards."""
    points = [p for p in points if p[1] <= front]
    points = _trim(points, q.blank_bore)
    path.rapid(points[0][0], front)
    for step in fit_arcs(points):
        if "center" in step:
            path.add("cut", step["to"], feed, {"center": step["center"], "clockwise": not step["clockwise"]})
        else:
            path.add("cut", step["to"], feed)
    r, z = points[-1]
    path.cut(max(r + 1.0, q.blank_radius + CLEAR), z, feed)
    path.rapid(q.blank_radius + CLEAR, front)
    del start_above


def _trim(points: list[Point], bore: float) -> list[Point]:
    """The face of the part is made by facing; the line starts just below the outer edge of the face."""
    top = next((k for k in range(1, len(points)) if points[k][1] < points[0][1] - 1e-3), 1)
    first = points[top - 1]
    start = (max(first[0] - 1.0, bore * 0.0 - 1.0), first[1])
    return [start, *points[top - 1 :]]


def _finish(q: Lathe, op: dict, tool: LatheTool) -> Path:
    _kind(tool, "turning")
    path, feed, nose = Path(), _values(op, "feed_mm_rev", 0.001, 5), tool.nose
    found = _turn(q, tool, 1.0, feed, 0.0)
    _start(q, path)
    _follow(
        q,
        path,
        [(r - nose, z - nose) for z, r in _one_way(LineString(found["finish_center_path"]))],
        feed,
        q.blank_front + CLEAR,
        True,
    )
    _go_home(q, path)
    big = [a for a in found["unreachable_areas"] if a["depth_mm"] > 1.5 * nose]
    path.notes += [f"The insert cannot reach z {a['z_range'][0]:.1f} to {a['z_range'][1]:.1f}" for a in big]
    path.notes.append(
        f"Expected roughness Ra {found['theoretical_roughness_um']['Ra']:.1f} µm from feed and nose radius"
    )
    return path


def _groove(q: Lathe, op: dict, tool: LatheTool) -> Path:
    _kind(tool, "grooving")
    path, feed = Path(), _values(op, "feed_mm_rev", 0.001, 2)
    z0, z1 = _values(op, "from_z", -1e5, 1e3), _values(op, "to_z", -1e5, 1e3)
    bottom = _values(op, "bottom_diameter_mm", 0, 1e4) / 2
    top = _values(op, "top_diameter_mm", 0, 1e4, 2 * q.blank_radius) / 2
    width = float(tool.row["width_mm"])
    require(z0 > z1 and top > bottom, "The groove needs a width and a depth")
    require(width <= z0 - z1 + 1e-6, f"The blade of {width:g} mm is wider than the groove of {z0 - z1:g} mm")
    require(top - bottom <= float(tool.row["depth_mm"]) + 1e-6, "The groove is deeper than the blade is long")
    peck = _values(op, "peck_mm", 0.05, 100, max(width, 0.5))
    places = max(1, math.ceil((z0 - z1 - width) / (0.8 * width) - 1e-9) + 1) if z0 - z1 > width + 1e-6 else 1
    left = [z1] if places == 1 else np.linspace(z0 - width, z1, places)
    out = max(top, q.blank_radius) + CLEAR if op.get("full_retract", True) else top + CLEAR
    _start(q, path)
    path.rapid(out, _safe(q)[1])
    rest = 0.0 if places == 1 else 0.05
    for z in left:
        path.rapid(out, float(z))
        path.rapid(top + 0.5, float(z))
        depth = top
        while depth > bottom + rest + 1e-9:
            depth = max(depth - peck, bottom + rest)
            path.cut(depth, float(z), feed)
            if depth > bottom + rest + 1e-9:
                path.cut(depth + min(0.3, peck / 2), float(z), feed * 3)
        path.cut(top + 0.5, float(z), feed * 5)
        path.rapid(out, float(z))
    if places > 1:
        # one light cut along the bottom takes the rest and the marks between the plunges
        path.rapid(out, z0 - width)
        path.rapid(top + 0.5, z0 - width)
        path.cut(bottom, z0 - width, feed)
        path.cut(bottom, z1, feed)
        path.cut(top + 0.5, z1, feed * 5)
        path.rapid(out, z1)
    _go_home(q, path)
    return path


def _thread(q: Lathe, op: dict, tool: LatheTool) -> Path:
    _kind(tool, "threading")
    inside = bool(op.get("inside", False))
    require(bool(tool.row.get("inside", False)) == inside, "Inside and outside threads need different tools")
    pitch = _values(op, "pitch_mm", 0.05, 20)
    z0, z1 = _values(op, "from_z", -1e5, 1e3), _values(op, "to_z", -1e5, 1e3)
    radius = _values(op, "diameter_mm", 0.5, 1e4) / 2
    rpm = min(_values(op, "rpm", 1, 20000), q.limit_rpm)
    found = thread_program(
        radius, pitch, z0 - z1, rpm, _values(op, "first_depth_mm", 0.01, 5, 0.25), external=not inside
    )
    path = Path()
    _start(q, path)
    out = radius + CLEAR if not inside else radius - found["thread_depth_mm"] - CLEAR
    require(out > 0, "The thread is too small for an inside tool")
    if inside:
        path.rapid(out, _safe(q)[1])
    begin = z0 + max(found["run_in_mm"], 2 * pitch)
    # an open thread ends in the groove or at a shoulder: the run-out must fit there
    end = z1 - min(found["run_out_mm"], _values(op, "run_out_mm", 0, 100, found["run_out_mm"]))
    for p in found["passes"]:
        side = p["start_z_mm"] - found["run_in_mm"]
        path.rapid(out, begin + side)
        path.rapid(p["radius_mm"], begin + side)
        path.add("thread", (p["radius_mm"], end), pitch)
        path.rapid(out, end)
    _go_home(q, path, inside)
    path.notes.append(f"{len(found['passes'])} passes, thread depth {found['thread_depth_mm']:.3f} mm")
    if found["run_out_mm"] > z1 - end + 1e-6:
        path.notes.append(
            f"At {rpm:.0f} 1/min the slide needs {found['run_out_mm']:.2f} mm to stop; the free run-out is {z1 - end:.2f} mm"
        )
    return path


def _drill(q: Lathe, op: dict, tool: LatheTool) -> Path:
    _kind(tool, "drill")
    path, feed = Path(), _values(op, "feed_mm_rev", 0.001, 5)
    end = _values(op, "to_z", -1e5, -0.01)
    require(-end <= float(tool.row["flute_mm"]), "The hole is deeper than the cutting length of the drill")
    peck = _values(op, "peck_mm", 0.05, 1e4, 3 * float(tool.row["diameter_mm"]))
    _start(q, path)
    path.rapid(0.0, _safe(q)[1])
    top = q.blank_front
    path.rapid(0.0, top + CLEAR)
    done = top
    while done > end + 1e-9:
        stop = max(done - peck, end)
        if done < top:
            path.rapid(0.0, done + 0.5)
        path.cut(0.0, stop, feed)
        path.rapid(0.0, top + CLEAR)
        done = stop
    _go_home(q, path, True)
    return path


def _bore(q: Lathe, op: dict, tool: LatheTool) -> Path:
    _kind(tool, "boring")
    require(bool(q.inner), "The part has no bore")
    path, feed, nose = Path(), _values(op, "feed_mm_rev", 0.001, 5), tool.nose
    start = _values(op, "start_diameter_mm", 0.1, 1e4) / 2
    finish = bool(op.get("finish", False))
    allowance = 0.0 if finish else _values(op, "allowance_mm", 0, 5, 0.3)
    profile, floor = [list(p) for p in q.inner], None
    if profile[-1][1] < start - 1e-9:
        profile = _open_part(profile, start)
        floor = profile[-1][0] if profile else 0.0
    require(len(profile) >= 2, "The drill already made this bore")
    if floor is not None:
        # the wall at the bottom needs depth behind it, so that the insert stops in front of it
        profile.append([floor - 4 * nose - 1.0, start])
    found = bore_profile(
        _falling(profile),
        start,
        _insert_row(tool.row),
        float(tool.row["bar_diameter_mm"]),
        _values(op, "depth_mm", 0.01, 20, 1.0),
        feed,
        allowance,
    )
    require(found["bar_fits"], "The boring bar is too thick for this bore")
    front = q.blank_front + CLEAR
    _start(q, path)
    path.rapid(max(start - 0.5, 0.0), _safe(q)[1])
    if not finish:
        for (_, r), (z1, _) in found["rough_passes"]:
            if z1 > q.blank_front - nose:
                continue
            z1 = max(z1 - nose, floor if floor is not None else -1e9)
            path.rapid(r + nose, front)
            path.cut(r + nose, z1, feed)
            path.cut(r + nose - 0.5, z1 + 0.5, feed)
            path.rapid(r + nose - 0.5, front)
    centre = LineString(found["finish_center_path"])
    if not finish and allowance > 0:
        moved = [centre.offset_curve(s * allowance, quad_segs=32) for s in (1, -1)]
        centre = min(
            (m for m in moved if m.geom_type == "LineString"), key=lambda m: m.interpolate(0.5, normalized=True).y
        )
    points = [(r + nose, z - nose) for z, r in _one_way(centre)]
    top = next((k for k in range(1, len(points)) if points[k][1] < points[0][1] - 1e-3), 1)
    points = points[top - 1 :]
    if floor is not None:
        points = [p for p in points if p[1] >= floor - 1e-6]
    path.rapid(points[0][0], front)
    for step in fit_arcs([(points[0][0], front), *points]):
        arc = {"center": step["center"], "clockwise": not step["clockwise"]} if "center" in step else None
        path.add("cut", step["to"], feed, arc)
    r, z = points[-1]
    path.cut(max(r - 0.5, start - 0.5), z, feed)
    _go_home(q, path, True)
    return path


def _open_part(profile: list, start: float) -> list:
    """The part of the inner outline that is wider than the start hole."""
    out = []
    for a, b in zip(profile, profile[1:]):
        if a[1] >= start - 1e-9:
            out.append(a)
        if a[1] >= start > b[1]:
            share = (a[1] - start) / (a[1] - b[1])
            out.append([a[0] + (b[0] - a[0]) * share, start])
            break
    return out


def _part_off(q: Lathe, op: dict, tool: LatheTool) -> Path:
    _kind(tool, "grooving")
    path, feed = Path(), _values(op, "feed_mm_rev", 0.001, 2)
    width = float(tool.row["width_mm"])
    z = -q.length - width - _values(op, "allowance_mm", 0, 10, 0.0)
    inner = min((r for p, r in q.inner if p <= -q.length + 1e-6), default=0.0) if q.inner else 0.0
    end = max(inner - 0.5, 0.0) if inner > 0 else -0.2
    require(q.blank_radius - max(end, 0) <= float(tool.row["depth_mm"]) + 1e-6, "The blade is too short to part off")
    require(z > q.chuck_z + 1.0, "The parting blade would touch the chuck; let the bar stick out more")
    _start(q, path)
    path.rapid(q.blank_radius + CLEAR, _safe(q)[1])
    path.rapid(q.blank_radius + CLEAR, z)
    path.cut(max(end, 0.0) + 2.0 if end + 2 < q.blank_radius else end, z, feed)
    path.cut(end, z, feed * 0.5)
    path.rapid(q.blank_radius + CLEAR, z)
    _go_home(q, path)
    return path


STRATEGIES = {
    "face": _face,
    "rough": _rough,
    "finish": _finish,
    "groove": _groove,
    "thread": _thread,
    "drill": _drill,
    "bore": _bore,
    "part_off": _part_off,
}


# ---- plan, times and checks --------------------------------------------------------------------------


def _arc_points(a: Point, b: Point, arc: dict, count: int = 24) -> np.ndarray:
    """Points of an arc in (radius, z)."""
    c = np.array(arc["center"], float)
    u, v = np.array(a, float) - c, np.array(b, float) - c
    # clockwise is meant in the usual picture with z to the right and the radius upwards
    first, last = math.atan2(u[0], u[1]), math.atan2(v[0], v[1])
    turn = last - first
    if arc["clockwise"] and turn > 0:
        turn -= 2 * math.pi
    if not arc["clockwise"] and turn < 0:
        turn += 2 * math.pi
    t = first + turn * np.linspace(0, 1, count + 1)
    radius = np.linalg.norm(u) + (np.linalg.norm(v) - np.linalg.norm(u)) * np.linspace(0, 1, count + 1)
    return np.column_stack([c[0] + radius * np.sin(t), c[1] + radius * np.cos(t)])


def _track(a: Point, move: tuple) -> np.ndarray:
    kind, r, z, _, arc = move
    return _arc_points(a, (r, z), arc) if arc else np.array([a, (r, z)], float)


def _speed(op: dict, limit: float) -> dict:
    if op["strategy"] in ("thread", "drill"):
        return {"rpm": min(_values(op, "rpm", 1, 20000), limit)}
    return {"vc_m_min": _values(op, "vc_m_min", 0.5, 3000)}


def _seconds(track: np.ndarray, kind: str, feed: float, speed: dict, limit: float, rapid: float) -> float:
    """Time of one motion; at constant cutting speed the spindle turns faster towards the axis, up to the limit."""
    total = 0.0
    for a, b in zip(track, track[1:]):
        length = float(np.linalg.norm(b - a))
        if kind == "rapid":
            total += 60 * length / rapid
            continue
        if "rpm" in speed:
            total += 60 * length / (feed * speed["rpm"])
            continue
        k = 1000 * speed["vc_m_min"] / (2 * math.pi)
        edge = k / limit  # radius below which the speed limit holds
        r0, r1 = sorted((max(a[0], 0.0), max(b[0], 0.0)))
        if r1 - r0 < 1e-9:
            total += 60 * length / feed * max(r0, edge) / k
            continue
        slow = max(min(edge, r1) - r0, 0.0)
        area = slow * edge + (r1 * r1 - max(r0, edge) ** 2) / 2 * (r1 > edge)
        total += 60 * length / feed * area / k / (r1 - r0)
    return total


def _sweep(shape: Polygon, track: np.ndarray) -> Polygon:
    """Area that a tool outline covers along a line; the outline is taken as its convex hull."""
    corners = np.array(shape.convex_hull.exterior.coords)[:-1]
    rows = []
    for a, b in zip(track, track[1:]):
        rows.append(MultiPoint(np.vstack([corners + a[::-1], corners + b[::-1]])).convex_hull)
    return unary_union(rows)


def _volume(area) -> float:
    """Volume of a section turned around the axis."""
    parts = area.geoms if hasattr(area, "geoms") else [area]
    return sum(2 * math.pi * p.centroid.y * p.area for p in parts if p.geom_type == "Polygon")


def _pieces(area) -> list[dict]:
    parts = area.geoms if hasattr(area, "geoms") else [area]
    rows = [
        {
            "z": [p.bounds[0], p.bounds[2]],
            "radius": [p.bounds[1], p.bounds[3]],
            "area_mm2": p.area,
            "volume_mm3": _volume(p),
            "ring": [list(c) for c in p.exterior.coords],
        }
        for p in parts
        if p.geom_type == "Polygon" and p.area > 1e-5 and 2 * p.area / p.length > REAL_THICKNESS
    ]
    return sorted(rows, key=lambda r: -r["volume_mm3"])


class _Checker:
    """Removes material in the section and looks for contacts."""

    def __init__(self, q: Lathe):
        self.q, self.stock, self.chuck = q, q.blank, q.chuck
        self.shown = None
        self.findings: list[dict] = []
        self.removed: dict[int, float] = {}

    def open_thread(self, op: dict) -> None:
        """The thread itself takes material that the section does not show; the insert may stand in it."""
        pitch, radius = float(op["pitch_mm"]), float(op["diameter_mm"]) / 2
        a, b = sorted((float(op["from_z"]), float(op["to_z"])))
        low, high = (radius - 0.02, radius + pitch) if op.get("inside") else (radius - pitch, radius + 0.02)
        self.shown = self.stock.difference(rectangle(a - 0.01, low, b + 0.01, high))

    def move(self, index: int, op: int, tool: LatheTool, track: np.ndarray, kind: str) -> None:
        above = track.copy()
        cutting = _sweep(tool.cutting, above)
        holder = _sweep_parts(tool.holder, above)
        note = lambda failure, area: self.findings.append(
            {"move": index, "operation": op, "failure": failure, "area_mm2": float(area)}
        )
        upper = rectangle(-1e6, 0, 1e6, 1e6)
        hit = cutting.intersection(self.chuck).area + holder.intersection(self.chuck).area
        if hit > 1e-3:
            note("tool_meets_chuck", hit)
        stock = self.shown if self.shown is not None else self.stock
        if kind in ("rapid", "thread"):
            depth = cutting.intersection(stock).area
            if depth > 0.02:
                note("rapid_through_material" if kind == "rapid" else "insert_meets_shoulder", depth)
        elif kind == "cut":
            before = _volume(self.stock)
            self.stock = self.stock.difference(cutting.intersection(upper))
            self.removed[op] = self.removed.get(op, 0.0) + before - _volume(self.stock)
        depth = holder.intersection(stock if kind != "cut" else self.stock).area
        if depth > 0.02:
            note("holder_in_material", depth)


def _sweep_parts(shape: Polygon, track: np.ndarray):
    """Sweep of a holder that is not convex: each rectangle on its own."""
    from shapely import constrained_delaunay_triangles

    if abs(shape.convex_hull.area - shape.area) < 1e-9:
        return _sweep(shape, track)
    return unary_union([_sweep(t, track) for t in constrained_delaunay_triangles(shape).geoms])


_PLANS: OrderedDict[tuple[str, str], dict] = OrderedDict()
_LOCK = Lock()


def plan_turning(job: dict, controller: str = "fanuc_t") -> dict:
    """Motions, times, material check and program of a turning job."""
    require(controller in CONTROLLERS, "Unknown lathe controller")
    key = (digest(job), controller)
    with _LOCK:
        if key in _PLANS:
            _PLANS.move_to_end(key)
            return deepcopy(_PLANS[key])
    result = clean(_plan(job, controller))
    with _LOCK:
        _PLANS[key] = result
        while len(_PLANS) > 6:
            _PLANS.popitem(last=False)
    return deepcopy(result)


def _plan(job: dict, controller: str) -> dict:
    q = read_job(job)
    rows = job["operations"]
    require(isinstance(rows, list) and len(rows) <= 60, "Operation count")
    checker, moves, summary, neutral = _Checker(q), [], [], []
    at: Point = _safe(q)
    tool_now = None
    changes = 0
    for index, op in enumerate(rows):
        entry = {
            "index": index,
            "name": str(op.get("name") or op.get("strategy")),
            "first": len(moves),
            "count": 0,
            "seconds": 0.0,
            "notes": [],
            "error": None,
            "issues": 0,
        }
        summary.append(entry)
        if op.get("enabled", True) is False:
            entry["notes"].append("Switched off")
            continue
        try:
            require(op.get("strategy") in STRATEGIES, f"Unsupported operation: {op.get('strategy')}")
            tool = q.tools.get(op.get("tool"))
            require(tool is not None, "The tool of this operation is not in the list")
            path, speed = STRATEGIES[op["strategy"]](q, op, tool), _speed(op, q.limit_rpm)
        except (InputError, KeyError) as exc:
            entry["error"] = str(exc) if isinstance(exc, InputError) else f"Missing value {exc}"
            continue
        entry["notes"] = path.notes
        if tool.id != tool_now:
            changes += 1
            tool_now = tool.id
        neutral += [{"op": "tool", "number": tool.id}, {"op": "speed", **speed}]
        if not moves:
            neutral.append({"op": "coolant", "on": True})
        found = len(checker.findings)
        checker.shown = None
        if op["strategy"] == "thread":
            checker.open_thread(op)
        for m in path.moves:
            track = _track(at, m)
            seconds = _seconds(track, m[0], m[3], speed, q.limit_rpm, q.rapid)
            checker.move(len(moves), index, tool, track, m[0])
            row = {
                "kind": m[0],
                "to": [m[1], m[2]],
                "feed": m[3],
                "operation": index,
                "tool": tool.id,
                "seconds": seconds,
            }
            if m[4]:
                row["arc"] = m[4]
            moves.append(row)
            neutral.append(_neutral(m))
            entry["seconds"] += seconds
            at = (m[1], m[2])
        entry["count"] = len(moves) - entry["first"]
        entry["issues"] = len(checker.findings) - found
        entry["removed_mm3"] = checker.removed.get(index, 0.0)
    machine = _on_machine(q, job, checker, moves, changes)
    return {
        **_result(q, job, checker, moves, summary, changes),
        **machine,
        **_program(neutral, controller, q, summary, checker, moves),
        "controller": controller,
    }


def _on_machine(q: Lathe, job: dict, checker: _Checker, moves: list, changes: int) -> dict:
    """Travel of X and Z and the time with acceleration and jerk. X is the diameter direction, as a radius here."""
    from .machine_model import Machine, motion_times

    if not moves:
        return {"machine_seconds": 0.0, "travel_used": {}}
    machine = Machine.read({"type": "mill3", "dynamics": {**(job.get("dynamics") or {}), "rapid_mm_min": q.rapid}})
    ends = np.array([[*_safe(q), 0.0], *[[*m["to"], 0.0] for m in moves]])
    size = np.linalg.norm(np.diff(ends, axis=0), axis=1)
    plain = np.array([m["seconds"] for m in moves])
    # the length of an arc is longer than its chord; the feed is taken so that the plain time stays right
    feeds = np.where(plain > 1e-12, size / np.maximum(plain, 1e-12) * 60, q.rapid)
    rapid = np.array([m["kind"] == "rapid" for m in moves])
    stops = np.concatenate([[False], rapid[1:] != rapid[:-1]])
    seconds = motion_times(ends, np.maximum(feeds, 1e-3), rapid, machine, stops)
    used = {
        "X": [float(2 * ends[:, 0].min()), float(2 * ends[:, 0].max())],
        "Z": [float(ends[:, 1].min()), float(ends[:, 1].max())],
    }
    travel = {}
    for k, column, scale in (("X", 0, 2.0), ("Z", 1, 1.0)):
        low, high = vector(
            (job.get("travel") or {}).get(k, [-40, 400] if k == "X" else [-600, 200]), 2, f"travel of {k}", -1e5, 1e5
        )
        require(low < high, f"The travel of {k} needs increasing limits")
        travel[k] = [low, high]
        for index in np.where((scale * ends[1:, column] < low - 1e-9) | (scale * ends[1:, column] > high + 1e-9))[0][
            :20
        ]:
            checker.findings.append(
                {"move": int(index), "operation": moves[index]["operation"], "failure": "axis_limit", "area_mm2": 0.0}
            )
    change = changes * machine.dynamics["tool_change_s"] / 2
    return {"machine_seconds": float(seconds.sum() + change), "travel_used": used, "travel": travel}


def _neutral(m: tuple) -> dict:
    kind, r, z, feed, arc = m
    if kind == "rapid":
        return {"op": "rapid", "to": [r, z]}
    if kind == "thread":
        return {"op": "thread", "to": [r, z], "lead": feed}
    if arc:
        return {"op": "arc", "to": [r, z], "center": list(arc["center"]), "cw": bool(arc["clockwise"]), "f": feed}
    return {"op": "feed", "to": [r, z], "f": feed}


def _result(q: Lathe, job: dict, checker: _Checker, moves: list, summary: list, changes: int) -> dict:
    part = q.section
    zone = rectangle(-q.length, 0, 1e6, 1e6)
    left = checker.stock.intersection(zone).difference(part)
    lost = part.difference(checker.stock)
    rest, over = _pieces(left), _pieces(lost)
    failed = [e for e in summary if e["error"]]
    return {
        "moves": moves,
        "start": list(_safe(q)),
        "operations": summary,
        "seconds": sum(e["seconds"] for e in summary),
        "tool_changes": changes,
        "findings": checker.findings[:200],
        "finding_count": len(checker.findings),
        "remaining_mm3": sum(p["volume_mm3"] for p in rest),
        "overcut_mm3": sum(p["volume_mm3"] for p in over),
        "rest_pieces": rest[:20],
        "overcut_pieces": over[:20],
        "blank_mm3": _volume(q.blank),
        "part_mm3": _volume(part),
        "removed_mm3": _volume(q.blank) - _volume(checker.stock),
        "no_overcut": not over,
        "finished": not over and not rest,
        "screen_pass": bool(moves) and not failed and not checker.findings and not over,
        "section": [list(c) for c in part.exterior.coords],
        "tool_shapes": {
            str(t.id): {"cutting": _ring_of(t.cutting), "holder": _rings_of(t.holder)} for t in q.tools.values()
        },
        "job_sha256": digest(job),
        "qualified_for_machine": False,
        "scope": "exact sweep of the tool outline in the section of a round part; threads are not removed; bending and chips are not included",
    }


def _ring_of(p: Polygon) -> list:
    return [list(c) for c in p.convex_hull.simplify(0.002).exterior.coords][:-1]


def _rings_of(p) -> list:
    return [[list(c) for c in p.exterior.coords][:-1]]


def _program(neutral: list, controller: str, q: Lathe, summary: list, checker: _Checker, moves: list) -> dict:
    out = {"program": None, "program_note": "", "line_of_move": []}
    if not moves:
        return {**out, "program_note": "Add an operation first."}
    if any(e["error"] for e in summary) or checker.findings:
        return {**out, "program_note": "No program is written while an operation has an error or a finding."}
    # a face cut passes the axis by a part of the nose radius; the control gets the same small negative radius
    try:
        posted = turning_post([*neutral, {"op": "end"}], controller, q.limit_rpm)
    except InputError as exc:
        return {**out, "program_note": f"The program could not be written: {exc}"}
    if not posted["trace_matches"]:
        return {**out, "program_note": "The program differs from the planned motions and is held back."}
    text = posted["program"].rstrip("\n").split("\n")
    head = (
        "(PROPOSAL - CHECK ON THE MACHINE - NOT RELEASED)"
        if controller == "fanuc_t"
        else "; PROPOSAL - CHECK ON THE MACHINE - NOT RELEASED"
    )
    lines = [
        k + 1 for k, line in enumerate(text) if line.startswith(("G0 X", "G1 X", "G2 X", "G3 X", "G32 X", "G33 X"))
    ]
    return {
        "program": "\n".join([head, *text]) + "\n",
        "program_note": "Read back and compared: all motions agree. Nose radius is compensated in the path, so keep G40. Not released for a machine.",
        "line_of_move": lines if len(lines) == len(moves) else [],
    }


# ---- proposal ------------------------------------------------------------------------------------------


def _next_bar(diameter: float) -> float:
    step = 1 if diameter < 20 else 2 if diameter < 50 else 5
    return float(math.ceil((diameter + 1.0) / step) * step)


def propose_turning(
    profile: dict,
    material_key: str = "steel",
    name: str = "Turned part",
    bore_of_blank_mm: float = 0.0,
    part_off: bool = True,
) -> dict:
    """Blank, chuck, tools and operations for an outline. Every value can be changed."""
    m = material(material_key)
    outer = with_corner(read_profile(profile["outer"], "outer outline"))
    inner = with_corner(read_profile(profile["inner"], "inner outline")) if profile.get("inner") else []
    length, largest = -outer[-1][0], max(r for _, r in outer)
    require(length > 0, "The outline has no length")
    bar = _next_bar(2 * largest)
    box = _Bench(m)
    ops: list[dict] = box.ops
    found = grooves(outer)
    vc, small = m.vc_turn, largest < 12
    rough = box.tool(
        "turning",
        "Rough insert 80°",
        shape="C",
        nose_radius_mm=0.4 if small else 0.8,
        edge_length_mm=9 if small else 12,
        cutting_edge_angle_deg=95,
    )
    depth = round(min(2.0, max(0.5, largest * 0.08)), 2)
    box.add("face", "Face the front", rough, vc_m_min=vc * 0.8, feed_mm_rev=0.15, depth_mm=1.0)
    box.add(
        "rough",
        "Rough the outside",
        rough,
        vc_m_min=vc * 0.8,
        feed_mm_rev=0.15 if small else 0.25,
        depth_mm=depth,
        allowance_mm=0.3,
    )
    if inner:
        _propose_bore(box, m, inner, length, bore_of_blank_mm, part_off)
    fine = box.tool(
        "turning", "Finish insert 55°", shape="D", nose_radius_mm=0.4, edge_length_mm=11, cutting_edge_angle_deg=93
    )
    box.add("finish", "Finish the outside", fine, vc_m_min=vc, feed_mm_rev=0.1)
    for g in found:
        _propose_groove(box, m, g, length)
    _propose_thread(box, m, outer, found)
    stick = length + 1.0
    if part_off:
        width = 2.0 if largest <= 12 else 3.0
        blade = box.tool("grooving", f"Parting blade {width:g}", width_mm=width, depth_mm=round(bar / 2 + 2, 1))
        box.add("part_off", "Part off", blade, vc_m_min=vc * 0.4, feed_mm_rev=0.06)
        stick += width + 5
    return clean(
        {
            "kind": "turning",
            "name": name,
            "material": material_key,
            "profile": {"outer": profile["outer"], "inner": profile.get("inner") or []},
            "blank": {
                "diameter_mm": bar,
                "front_mm": 1.0,
                "bore_mm": bore_of_blank_mm,
                "clamped_mm": max(20.0, round(0.6 * bar, 0)),
            },
            "chuck": {
                "z_mm": -round(stick, 2),
                "radius_mm": round(max(1.6 * bar, bar / 2 + 40), 1),
                "jaw_mm": max(18.0, round(0.5 * bar, 0)),
            },
            "max_rpm": 3000 if bar > 40 else 4000,
            "rapid": 10000,
            "tools": box.tools,
            "operations": ops,
            "values_source": SOURCE,
        }
    )


class _Bench:
    """Collects tools and lines of a turning proposal."""

    def __init__(self, m):
        self.m, self.tools, self.ops = m, [], []

    def tool(self, kind: str, name: str, **values) -> int:
        for t in self.tools:
            if t["kind"] == kind and t["name"] == name:
                return t["id"]
        self.tools.append({"id": len(self.tools) + 1, "name": name, "kind": kind, **values})
        return self.tools[-1]["id"]

    def add(self, strategy: str, name: str, tool: int, **values) -> None:
        self.ops.append(
            {
                "id": f"t{len(self.ops) + 1}",
                "name": name,
                "strategy": strategy,
                "tool": tool,
                **{k: round(v, 4) if isinstance(v, float) else v for k, v in values.items()},
            }
        )


def _propose_bore(box: _Bench, m, inner: list, length: float, blank_bore: float, part_off: bool) -> None:
    smallest = min(r for _, r in inner)
    full = next((k for k in range(len(inner)) if inner[k][1] < 1e-6), None)
    through = full is None and inner[-1][0] <= -length + 1e-6
    depth_z = inner[-1][0] if full is None else inner[full][0]
    round_part = min(r for _, r in inner[:full]) if full else smallest
    drill = blank_bore
    if blank_bore == 0:
        exact = (
            len({round(r, 4) for _, r in inner[:full]}) == 1
            and abs(20 * round_part - round(20 * round_part)) < 1e-6
            and full is None
        )
        size = 2 * round_part if exact else math.floor((2 * round_part - 0.6) * 2) / 2
        require(size >= 1, "The bore is too small for a drill")
        point = size / 2 / math.tan(math.radians(70))
        end = depth_z - (point + 1 if through else 0)
        flute = round(-end + size, 1)
        t = box.tool("drill", f"Drill {size:g}", diameter_mm=round(size, 3), flute_mm=flute, tip_angle_deg=140)
        box.add(
            "drill",
            f"Drill ⌀ {size:g}",
            t,
            rpm=round_down(min(1000 * m.vc_drill / (math.pi * size), 4000)),
            feed_mm_rev=round(min(m.fn_share * size, 0.35), 3),
            to_z=end,
            peck_mm=round(3 * size, 1),
        )
        drill = size
        if exact:
            return
    bar = round(max(min(0.7 * drill, 32), 2.0), 1)
    t = box.tool(
        "boring",
        f"Boring bar {bar:g}",
        shape="T",
        nose_radius_mm=0.2 if drill < 10 else 0.4,
        edge_length_mm=round(min(6.0, bar * 0.45), 2),
        cutting_edge_angle_deg=93,
        bar_diameter_mm=bar,
        reach_mm=round(length + 12, 1),
    )
    box.add(
        "bore",
        "Rough the bore",
        t,
        vc_m_min=m.vc_turn * 0.6,
        feed_mm_rev=0.1,
        depth_mm=round(min(1.0, bar * 0.1), 2),
        allowance_mm=0.2,
        start_diameter_mm=drill,
    )
    box.add(
        "bore", "Finish the bore", t, vc_m_min=m.vc_turn * 0.7, feed_mm_rev=0.06, start_diameter_mm=drill, finish=True
    )
    del part_off


def _propose_groove(box: _Bench, m, g: dict, length: float) -> None:
    end = max(g["to_z"], -length)
    wide = g["from_z"] - end
    width = next((w for w in (6.0, 5.0, 4.0, 3.0, 2.0, 1.5, 1.0) if w <= wide + 1e-6), None)
    if width is None:
        return
    depth = g["top_radius"] - g["bottom_radius"]
    blade = box.tool(
        "grooving", f"Grooving blade {width:g}", width_mm=width, depth_mm=round(max(depth + 2, 3 * width), 1)
    )
    box.add(
        "groove",
        f"Groove {wide:.1f} × {depth:.1f}",
        blade,
        vc_m_min=m.vc_turn * 0.5,
        feed_mm_rev=0.08,
        from_z=g["from_z"],
        to_z=end,
        bottom_diameter_mm=2 * g["bottom_radius"],
        top_diameter_mm=2 * g["top_radius"],
        peck_mm=width,
    )


def _propose_thread(box: _Bench, m, outer: list, found: list) -> None:
    """A thread is only a guess from the diameter, so the line starts switched off."""
    for (z0, r0), (z1, r1) in zip(outer, outer[1:]):
        size = next((t for t in THREADS if abs(2 * r0 - float(t[0][1:])) < 0.02), None)
        relief = next((g for g in found if abs(g["from_z"] - z1) < 1e-6), None)
        if size and abs(r0 - r1) < 1e-9 and z0 > -3.5 and relief and z0 - z1 > size[1] * 3:
            name, pitch = size[0], size[1]
            t = box.tool("threading", f"Thread insert {pitch:g}", edge_length_mm=round(0.9 * pitch, 2))
            room = relief["from_z"] - relief["to_z"]
            rpm = round_down(min(1000 * m.vc_turn * 0.4 / (math.pi * 2 * r0), 1500))
            box.add(
                "thread",
                f"Thread {name}",
                t,
                diameter_mm=2 * r0,
                pitch_mm=pitch,
                from_z=0.0,
                to_z=z1,
                rpm=rpm,
                first_depth_mm=round(0.2 * pitch**0.5, 3),
                run_out_mm=round(max(min(room / 2, room - 0.52 * pitch - 0.2), 0.1), 3),
                enabled=False,
            )
            return


def turning_from_part(part: dict, material_key: str = "steel", front: str = "auto") -> dict:
    """Outline and proposal for a CAD part. The front is the end from which more of the outline can be turned."""
    require(front in ("auto", "end", "start"), "Front must be auto, end or start")
    options = [outline_of(part, f) for f in (("end", "start") if front == "auto" else (front,))]
    score = lambda o: sum(
        (g["top_radius"] - g["bottom_radius"]) * (g["from_z"] - g["to_z"]) for g in grooves(o["outer"])
    )
    best = min(options, key=score)
    job = propose_turning(best, material_key, part.get("name", "Turned part"))
    job["part"] = part
    job["outline"] = {k: best[k] for k in ("round", "round_volume_mm3", "part_volume_mm3", "axis", "axis_at")}
    return clean(job)


__all__ = ["MATERIALS", "plan_turning", "propose_turning", "turning_from_part", "vector"]
