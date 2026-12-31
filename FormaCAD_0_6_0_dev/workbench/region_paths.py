"""Milling and drilling paths that take their limits from the part itself.

``floor`` finishes level faces with their walls, ``rough`` clears the whole part level by level, ``outline``
follows the outer shape, ``window`` cuts an opening, ``corners`` cleans what a larger tool left, ``bore`` mills round
holes, ``hole`` drills and taps, ``chamfer`` breaks edges. The tool centre never comes closer to the part than
its radius, because each path is an offset of the shadow of the part.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import LineString, Point, Polygon, box as rectangle
from shapely.ops import linemerge, unary_union

from .core import InputError, integer, number, require, vector
from .part_features import face_key
from .part_view import PartView, edge_points, flat_region, polygons, quad_segs, view_of

RAMP = math.tan(math.radians(3))
ROUGH_CHORD, FINE_CHORD = 0.004, 0.001
CLEAR = 1.0
LEVEL_LIMIT = 200


@dataclass(frozen=True)
class Cutter:
    """What the path needs to know about the tool."""

    radius: float
    flute: float
    feed: float
    plunge: float
    rapid: float
    safe: float
    top: float


class Mover:
    """Adds safe approach, ramps and links to flat cutting lines."""

    def __init__(self, path, cutter: Cutter):
        self.path, self.cutter = path, cutter

    @property
    def at(self) -> tuple[float, float, float]:
        return self.path.moves[-1][1] if self.path.moves else self.path.start

    def retract(self) -> None:
        x, y, z = self.at
        if z < self.cutter.safe - 1e-9:
            self.path.add("rapid", (x, y, self.cutter.safe), self.cutter.rapid)

    def over(self, x: float, y: float, z: float) -> None:
        """Stand above a point; the last part goes down in rapid to ``z``, which must be free."""
        self.retract()
        self.path.add("rapid", (x, y, self.cutter.safe), self.cutter.rapid)
        self.path.add("rapid", (x, y, min(z, self.cutter.safe)), self.cutter.rapid)

    def cut(self, points: Iterable, feed: float | None = None) -> None:
        for p in points:
            self.path.add("cut", p, feed or self.cutter.feed)

    def ramp(self, line: np.ndarray, start: float, end: float, closed: bool) -> None:
        """Go down along the line itself, at three degrees. On a long line only its first part is used, to and fro."""
        size = np.linalg.norm(np.diff(line, axis=0), axis=1)
        length, leg = float(size.sum()), max((start - end) / RAMP / 2, 2 * self.cutter.radius)
        if length > leg:
            line, closed, length = _first_part(line, size, leg), False, leg
        rounds = max(1, math.ceil((start - end) / (max(length, 1e-6) * RAMP) - 1e-6))
        require(rounds <= 2000, "The way down is too steep for this tool; use a smaller step down")
        run = [line if closed or k % 2 == 0 else line[::-1] for k in range(rounds)]
        if not closed and rounds % 2:
            run.append(line[::-1])  # the cut begins at the start of the line
        path = np.concatenate([r if k == 0 else r[1:] for k, r in enumerate(run)])
        done = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        z = start + (end - start) * done / max(done[-1], 1e-12)
        self.cut(((*p, h) for p, h in zip(path[1:], z[1:])), self.cutter.plunge)


def _first_part(line: np.ndarray, size: np.ndarray, length: float) -> np.ndarray:
    """The beginning of a line, up to a length."""
    done = np.concatenate([[0], np.cumsum(size)])
    k = int(np.searchsorted(done, length - 1e-9))
    share = (length - done[k - 1]) / max(size[k - 1], 1e-12)
    return np.vstack([line[:k], line[k - 1] + share * (line[k] - line[k - 1])])


def levels_between(top: float, bottom: float, step: float, stops: Iterable[float] = ()) -> list[float]:
    """Cutting heights from the top to the bottom; each stop is a height of its own."""
    require(bottom < top - 1e-9, "The bottom must be below the top")
    marks = sorted({round(s, 9) for s in stops if bottom < s < top - 1e-6} | {bottom}, reverse=True)
    out, at = [], top
    for mark in marks:
        n = max(1, math.ceil((at - mark) / step - 1e-6))
        out += [at + (mark - at) * (i + 1) / n for i in range(n)]
        at = mark
    require(len(out) <= LEVEL_LIMIT, "Too many levels; use a larger step down")
    return out


def _lines(region) -> list[LineString]:
    parts = region.geoms if hasattr(region, "geoms") else [region]
    out = [p for q in parts for p in (_lines(q) if hasattr(q, "geoms") else [q])]
    return [p for p in out if p.geom_type in ("LineString", "LinearRing") and p.length > 1e-6]


def _climb(ring: LineString, keep) -> LineString:
    """Material on the right hand of a clockwise cutter: the part lies to the right of the motion."""
    line = LineString(ring.coords)
    a, b = np.array(line.interpolate(0.0).coords[0]), np.array(line.interpolate(min(1e-3, line.length / 2)).coords[0])
    way = (b - a) / max(np.linalg.norm(b - a), 1e-12)
    right = Point(*(a + np.array([way[1], -way[0]]) * 0.01))
    return line if keep.is_empty or keep.distance(right) <= keep.distance(Point(*a)) else line.reverse()


def _open_rings(rings, zone, keep) -> Iterator[LineString]:
    """Pieces of the rings inside the zone, in climb direction. A complete ring stays closed."""
    for ring in _lines(rings):
        inside = LineString(ring.coords).intersection(zone)
        pieces = _lines(linemerge(inside) if inside.geom_type == "MultiLineString" else inside)
        for piece in pieces:
            if piece.length > 0.02:
                yield _climb(piece, keep)


def clearing_lines(material, keep, radius: float, allowance: float, stepover: float) -> list[LineString]:
    """Tool centre lines that remove ``material`` and stay away from ``keep``, inner lines first."""
    zone = material.buffer(radius * 0.999, quad_segs=32)
    away = radius + allowance
    rows: list[list[LineString]] = []
    for k in range(4000):
        chord = FINE_CHORD if k == 0 else ROUGH_CHORD
        distance = away + k * stepover
        border = keep.buffer(distance, quad_segs=quad_segs(distance, chord)) if not keep.is_empty else Polygon()
        if border.is_empty:
            break
        lines = list(_open_rings(border.boundary, zone, keep))
        if not lines and zone.difference(border).area < 1e-6:
            break
        rows.append(lines)
    if keep.is_empty:
        rows.append(_parallel(zone, stepover, radius))
    done = unary_union([line.buffer(radius, quad_segs=16) for row in rows for line in row] or [Polygon()])
    room = zone.difference(keep.buffer(away, quad_segs=32)) if not keep.is_empty else zone
    rest = material.difference(done).buffer(-0.005 * radius)
    middle = [line for p in polygons(rest) for line in _through(p, room, radius)]
    return [*middle, *(line for row in reversed(rows) for line in _near_order(row))]


def _parallel(zone, stepover: float, radius: float) -> list[LineString]:
    """Straight lines over a free area, along its longer side."""
    x0, y0, x1, y1 = zone.bounds
    along_x = x1 - x0 >= y1 - y0
    a, b = (y0, y1) if along_x else (x0, x1)
    first, last = a + radius, b - radius
    if last < first:
        first = last = (a + b) / 2
    out = []
    for n, v in enumerate(np.linspace(first, last, max(1, math.ceil((last - first) / stepover)) + 1)):
        line = LineString([(x0 - 1, v), (x1 + 1, v)] if along_x else [(v, y0 - 1), (v, y1 + 1)])
        out += [p if n % 2 == 0 else p.reverse() for p in _lines(line.intersection(zone))]
    return out


def _through(spot: Polygon, room, radius: float) -> list[LineString]:
    """Line through the middle of a spot that the rings do not touch."""
    c = list(spot.minimum_rotated_rectangle.exterior.coords)
    if len(c) < 5:
        return []
    mid = lambda p, q: ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
    ends = (
        (mid(c[0], c[1]), mid(c[2], c[3]))
        if math.dist(c[0], c[1]) < math.dist(c[1], c[2])
        else (mid(c[1], c[2]), mid(c[3], c[0]))
    )
    line = LineString(ends)
    if line.length < radius * 0.6:
        x, y = spot.representative_point().coords[0]
        line = LineString([(x - radius * 0.3, y), (x + radius * 0.3, y)])
    return [p for p in _lines(line.intersection(room)) if p.length > radius * 0.1]


def _near_order(lines: list[LineString]) -> list[LineString]:
    """Each next line starts near the end of the last one."""
    left, out = list(lines), []
    while left:
        end = Point(out[-1].coords[-1]) if out else Point(left[0].coords[0])
        k = min(
            range(len(left)),
            key=lambda i: end.distance(Point(left[i].coords[0])) if not left[i].is_closed else end.distance(left[i]),
        )
        out.append(left.pop(k))
    return out


def _start_near(line: LineString, point, blank) -> LineString:
    """Turn a closed line so that it starts outside the blank or else near a point."""
    if not line.is_closed:
        return line
    p = np.array(line.coords)[:-1]
    away = shapely.distance(shapely.points(p), blank)
    score = away * 1e3 - np.hypot(*(p - np.array(point[:2])).T)
    k = int(score.argmax())
    return LineString(np.vstack([p[k:], p[: k + 1]]))


def _approach(mover: Mover, p: np.ndarray, z: float, keep, high: float) -> None:
    """Come down one millimetre beside the wall, because the wall may still carry its allowance."""
    here = Point(*p)
    if keep.is_empty or keep.distance(here) > mover.cutter.radius + 1.0:
        return mover.over(*p, z)
    near = np.array(shapely.ops.nearest_points(keep, here)[0].coords[0])
    gap = p - near
    beside = p + gap / max(np.linalg.norm(gap), 1e-9)
    if keep.distance(Point(*beside)) >= keep.distance(here) + 0.9:
        mover.over(*beside, z)
    else:
        mover.over(*p, high)
    return mover.cut([(*p, z)])


def run_level(mover: Mover, lines: list[LineString], z: float, above: float, blank, keep, allowance: float) -> None:
    """Cut the lines at one height. ``above`` is the height of the material before this level."""
    c, blank_top = mover.cutter, mover.cutter.top
    limit = keep.buffer(c.radius + allowance - 1e-3, quad_segs=32) if not keep.is_empty else Polygon()
    for line in lines:
        line = _start_near(line, mover.at, blank)
        p = np.array(line.coords)
        x, y, h = mover.at
        link = LineString([(x, y), tuple(p[0])])
        joined = (
            abs(h - z) < 1e-9 and link.length < 3 * c.radius and not link.crosses(limit) and not limit.contains(link)
        )
        if joined and link.length > 1e-9:
            mover.cut([(*p[0], z)])
        elif not joined:
            _approach(mover, p[0], above + CLEAR, keep, max(blank_top, above) + CLEAR)
            if blank.distance(Point(*p[0])) >= c.radius * 0.99:
                # beside the blank the way down is free, so the cutting feed is allowed
                mover.cut([(*p[0], z)])
            else:
                mover.ramp(p, above + CLEAR, z, line.is_closed)
        mover.cut((*q, z) for q in p[1:])
        if line.is_closed and line.length > c.radius:
            # a short overlap leaves no mark at the start
            mover.cut([(*line.interpolate(min(0.5, line.length / 4)).coords[0], z)])


# ---- strategies: each fills one path -----------------------------------------------------------


def _cutter(job: dict, tool, safe: float) -> Cutter:
    return Cutter(
        tool.radius,
        tool.flute,
        tool.feed,
        tool.plunge,
        number(job.get("rapid", 3000), "rapid", 1, 1e5),
        safe,
        job["stock"][1][2],
    )


def _blank(job: dict):
    (x0, y0, _), (x1, y1, _) = job["stock"]
    return rectangle(x0, y0, x1, y1)


def _stepover(op: dict, tool) -> float:
    return number(op.get("stepover", tool.diameter * 0.45), "step over", 0.01, tool.diameter * 0.5)


def _view(job: dict) -> PartView:
    require(isinstance(job.get("part"), dict), "This operation needs the part model")
    return view_of(job["part"])


def _keep(view: PartView, z: float):
    return view.shadow(z + 1e-4)


def _face_region(view: PartView, names: list[str]) -> tuple[object, float]:
    require(isinstance(names, list) and names, "Choose a level face first")
    faces = [f for n in names for f in face_key(view, n)]
    heights = {round(f.Center().z, 5) for f in faces}
    level = all(f.geomType() == "PLANE" and f.normalAt().z > 1 - 1e-9 for f in faces)
    require(level and len(heights) == 1, "The faces must be level, look up and have the same height")
    return unary_union([flat_region(f) for f in faces]), faces[0].Center().z


def _covers(lines: list[LineString], region, radius: float) -> float:
    """Share of a region that the tool sweeps along the lines."""
    if not lines:
        return 0.0
    return region.intersection(unary_union([q.buffer(radius, quad_segs=16) for q in lines])).area / region.area


def _fits(lines: list, what: str) -> None:
    require(bool(lines), f"The tool is too large for {what}")


def floor(job: dict, op: dict, tool, mover: Mover) -> None:
    """Finish level faces and the walls around them."""
    view = _view(job)
    region, z = _face_region(view, op["faces"])
    keep, wall = _keep(view, z), number(op.get("allowance", 0), "wall allowance", 0, 100)
    bottom = z + number(op.get("floor_allowance", 0), "floor allowance", 0, 100)
    top = number(op.get("top", job["stock"][1][2]), "top", bottom + 1e-6, 1e5)
    if op.get("whole", False):
        region = unary_union([region, _blank(job).difference(keep)])
    lines = clearing_lines(region, keep, tool.radius, wall, _stepover(op, tool))
    # a tool exactly as wide as the slot has no room of its own; give it two thousandths
    wider = clearing_lines(region, keep.buffer(-0.002), tool.radius, wall, _stepover(op, tool)) if not wall else []
    if _covers(wider, region, tool.radius) > _covers(lines, region, tool.radius) + 0.02:
        lines = wider
    _fits(lines, "this place")
    above = top
    for level in levels_between(top, bottom, number(op.get("stepdown", tool.diameter / 2), "step down", 0.01, 500)):
        run_level(mover, lines, level, above, _blank(job), keep, wall)
        above = level
    mover.retract()


def rough(job: dict, op: dict, tool, mover: Mover) -> None:
    """Clear everything around the part, level by level from above."""
    view, blank = _view(job), _blank(job)
    side = number(op.get("allowance", 0.3), "wall allowance", 0, 100)
    under = number(op.get("floor_allowance", 0.2), "floor allowance", 0, 100)
    top = job["stock"][1][2]
    bottom = number(op.get("depth", view.low), "bottom", job["stock"][0][2], top - 1e-6)
    step = number(op.get("stepdown", tool.diameter / 2), "step down", 0.01, 500)
    above = top
    stops = [z + under for z in view.floors()]
    missed = 0.0
    for z in levels_between(top, bottom, step, stops):
        keep = _keep(view, z - under)
        material = blank.difference(keep.buffer(side, quad_segs=32))
        # areas that no centre of the tool can clear stay for a smaller tool
        open_area = material.buffer(-tool.radius * 0.98).buffer(tool.radius * 0.98) if tool.radius > 0 else material
        beside = material.intersection(blank.boundary.buffer(tool.radius * 2))
        reach = unary_union([open_area, beside])
        lines = clearing_lines(reach, keep, tool.radius, side, _stepover(op, tool)) if reach.area > 1e-6 else []
        missed = max(missed, material.difference(reach).area)
        run_level(mover, lines, z, above, blank, keep, side)
        above = z
    _fits(mover.path.moves, "every area of this part")
    mover.retract()
    if missed > tool.radius**2:
        mover.path.notes.append("Narrow places stay for a smaller tool")


def outline(job: dict, op: dict, tool, mover: Mover) -> None:
    """Follow the outer shape down to a depth."""
    view = _view(job)
    depth = number(op["depth"], "bottom", -1e5, 1e5)
    keep = unary_union([Polygon(p.exterior) for p in polygons(view.shadow(max(depth, view.low)))])
    side = number(op.get("allowance", 0), "wall allowance", 0, 100)
    distance = tool.radius + side
    top = number(op.get("top", job["stock"][1][2]), "top", depth + 1e-6, 1e5)
    grown = keep.buffer(distance, quad_segs=quad_segs(distance))
    lines = [_climb(LineString(p.exterior.coords), keep) for p in polygons(grown)]
    above = top
    for z in levels_between(top, depth, number(op.get("stepdown", tool.flute), "step down", 0.01, 500)):
        for line in lines:
            line = _start_near(line, mover.at, _blank(job))
            _lead(mover, line, keep, z, above)
        above = z
    mover.retract()


def _lead(mover: Mover, line: LineString, keep, z: float, above: float) -> None:
    """Enter and leave a closed line from the side that is away from the part."""
    p = np.array(line.coords)
    way = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
    side = np.array([-way[1], way[0]])
    if keep.distance(Point(*(p[0] + side * 0.01))) < keep.distance(Point(*p[0])):
        side = -side
    entry = p[0] + side * (mover.cutter.radius + 1) - way * 1.0
    leave = p[-1] + side * 1.0 + way * 1.0
    mover.over(*entry, above + CLEAR)
    mover.cut([(*entry, z)], mover.cutter.plunge)
    mover.cut((*q, z) for q in p)
    mover.cut([(*line.interpolate(min(1.0, line.length / 4)).coords[0], z), (*leave, z)])
    mover.retract()


def window(job: dict, op: dict, tool, mover: Mover) -> None:
    """Cut an opening through the part. It is found by a point inside it."""
    view = _view(job)
    at = Point(*vector(op["at"], 2, "point in the opening"))
    depth = number(op["depth"], "bottom", -1e5, 1e5)
    whole = view.shadow(view.low)
    region = next((Polygon(r) for p in polygons(whole) for r in p.interiors if Polygon(r).contains(at)), None)
    require(region is not None, "There is no opening at this point any more")
    side = number(op.get("allowance", 0), "wall allowance", 0, 100)
    top = number(op.get("top", job["stock"][1][2]), "top", depth + 1e-6, 1e5)
    if op.get("walls_only", False):
        lines = [
            _climb(LineString(p.exterior.coords), whole)
            for p in polygons(region.buffer(-(tool.radius + side), quad_segs=quad_segs(tool.radius)))
        ]
    else:
        lines = clearing_lines(region, whole, tool.radius, side, _stepover(op, tool))
    _fits(lines, "this opening")
    above = top
    for z in levels_between(top, depth, number(op.get("stepdown", tool.diameter / 2), "step down", 0.01, 500)):
        run_level(mover, lines, z, above, _blank(job), whole, side)
        above = z
    mover.retract()


def corners(job: dict, op: dict, tool, mover: Mover) -> None:
    """Clean the corners and narrow places that a larger tool could not reach."""
    view = _view(job)
    before = number(op["after_diameter_mm"], "diameter of the larger tool", tool.diameter + 1e-6, 1000) / 2
    if op.get("faces"):
        region, z = _face_region(view, op["faces"])
        keep = _keep(view, z)
    else:
        at = Point(*vector(op["at"], 2, "point in the opening"))
        keep = view.shadow(view.low)
        region = next((Polygon(r) for p in polygons(keep) for r in p.interiors if Polygon(r).contains(at)), None)
        require(region is not None, "There is no opening at this point any more")
        z = number(op["depth"], "bottom", -1e5, 1e5)
    top = number(op.get("top", job["stock"][1][2]), "top", z + 1e-6, 1e5)
    room = region.buffer(before, quad_segs=64).difference(keep.buffer(before, quad_segs=quad_segs(before)))
    left = region.difference(room.buffer(before + 0.002, quad_segs=quad_segs(before)))
    left = unary_union([p for p in polygons(left) if p.area > 1e-3])
    require(not left.is_empty, "The larger tool leaves nothing here; this line is not needed")
    # a thin rim joins the new cut to the old one
    material = left.buffer(min(tool.radius * 0.5, 0.5)).difference(keep)
    lines = clearing_lines(material, keep, tool.radius, 0.0, _stepover(op, tool))
    _fits(lines, "these corners")
    above = top
    for level in levels_between(top, z, number(op.get("stepdown", tool.diameter / 2), "step down", 0.01, 500)):
        run_level(mover, lines, level, above, _blank(job), keep, 0.0)
        above = level
    mover.retract()


def rest(job: dict, op: dict, tool, mover: Mover) -> None:
    """Rough only what a larger tool left: narrow places and round corners on every level."""
    view, blank = _view(job), _blank(job)
    before = number(op["after_diameter_mm"], "diameter of the larger tool", tool.diameter + 1e-6, 1000) / 2
    side = number(op.get("allowance", 0.3), "wall allowance", 0, 100)
    under = number(op.get("floor_allowance", 0.2), "floor allowance", 0, 100)
    top = job["stock"][1][2]
    bottom = number(op.get("depth", view.low), "bottom", job["stock"][0][2], top - 1e-6)
    above, found = top, False
    stops = [z + under for z in view.floors()]
    for z in levels_between(top, bottom, number(op.get("stepdown", tool.diameter / 2), "step down", 0.01, 500), stops):
        keep = _keep(view, z - under)
        material = blank.difference(keep.buffer(side, quad_segs=32))
        room = blank.buffer(before).difference(keep.buffer(before + side, quad_segs=32))
        left = material.difference(room.buffer(before + 0.02, quad_segs=32))
        left = unary_union([p for p in polygons(left) if p.area > 0.02 * tool.radius**2])
        if not left.is_empty:
            zone = left.buffer(min(tool.radius * 0.5, 0.5)).difference(keep.buffer(side, quad_segs=32))
            lines = clearing_lines(zone, keep, tool.radius, side, _stepover(op, tool))
            # a hole hardly wider than the tool would need an endless ramp; drilling is the better way there
            lines = [q for q in lines if q.length > 1.5 * tool.radius]
            found = found or bool(lines)
            run_level(mover, lines, z, above, blank, keep, side)
        above = z
    require(found, "The larger tool leaves nothing that this tool can reach")
    mover.retract()


def _places(op: dict) -> list[tuple[float, float]]:
    rows = op["holes"]
    require(isinstance(rows, list) and 1 <= len(rows) <= 500, "Hole count")
    return [vector(p, 2, "hole centre") for p in rows]


def bore(job: dict, op: dict, tool, mover: Mover) -> None:
    """Mill a round hole or a counterbore on a helix, then clean the floor."""
    radius = number(op["diameter_mm"], "hole diameter", 0.1, 5000) / 2
    require(radius >= tool.radius + 0.01, "The tool is too large for this hole")
    top, depth = number(op["top"], "top", -1e5, 1e5), number(op["depth"], "bottom", -1e5, 1e5)
    pitch = number(op.get("stepdown", tool.diameter / 4), "step down", 0.01, tool.flute)
    require(depth < top, "The bottom must be below the top")
    over = _stepover(op, tool)
    rings = [radius - tool.radius]
    while rings[-1] > tool.radius:
        rings.append(max(rings[-1] - over, 0.4 * tool.radius))
    for x, y in _places(op):
        mover.over(x, y, top + CLEAR)
        for r in reversed(rings):
            _helix(mover, (x, y), r, top + 0.2, depth, pitch)
            mover.cut([(x, y, depth)])
            mover.path.add("rapid", (x, y, top + CLEAR), mover.cutter.rapid)
        mover.retract()


def _helix(mover: Mover, at: tuple[float, float], r: float, top: float, depth: float, pitch: float) -> None:
    """Down on a helix and once around at the bottom, against the clock (climb cut)."""
    n = max(16, quad_segs(r) * 4)
    turns = max(1, math.ceil((top - depth) / pitch))
    require(turns * n <= 40_000, "The helix is too long; use a larger step down")
    angle = 2 * math.pi * np.arange(1, turns * n + 1) / n
    ring = lambda a, z: (at[0] + r * math.cos(a), at[1] + r * math.sin(a), z)
    mover.cut([ring(0, top)], mover.cutter.plunge)
    mover.cut((ring(a, top + (depth - top) * (k + 1) / len(angle)) for k, a in enumerate(angle)))
    mover.cut((ring(2 * math.pi * (k + 1) / n, depth) for k in range(n)))


def hole(job: dict, op: dict, tool, mover: Mover) -> None:
    """Drill, spot, ream or tap. ``depth`` is where the full diameter ends; a through hole goes past it."""
    cycle = op.get("cycle", "drill")
    require(cycle in ("drill", "spot", "ream", "tap", "sink"), "Unknown drilling cycle")
    require((tool.kind == "tap") == (cycle == "tap"), "A thread needs a tap, and a tap only cuts threads")
    require(cycle in ("spot", "sink", "tap") or tool.kind in ("drill", "reamer"), "This cycle needs a drill or reamer")
    top, depth = number(op["top"], "top", -1e5, 1e5), number(op["depth"], "bottom", -1e5, 1e5)
    require(depth < top, "The bottom must be below the top")
    # a drill reaches the full diameter at the depth, so its point lies deeper; a sink gives the point itself
    end = depth - (tool.tip_height if cycle == "drill" else 0.0) - (0.5 if op.get("through", False) else 0.0)
    peck = number(op.get("peck", max(3 * tool.diameter, 1e-3)), "peck depth", 0.01, 1e4)
    c = mover.cutter
    for x, y in _places(op):
        mover.over(x, y, top + CLEAR)
        if cycle == "tap":
            pitch = number(op["pitch_mm"], "pitch", 0.05, 50)
            mover.cut([(x, y, end)], tool.rpm * pitch)
            mover.cut([(x, y, top + CLEAR + pitch)], tool.rpm * pitch)
        else:
            _pecks(mover, (x, y), top, end, peck, c)
        mover.retract()


def _pecks(mover: Mover, at: tuple[float, float], top: float, end: float, peck: float, c: Cutter) -> None:
    done = top
    while done > end + 1e-9:
        stop = max(done - peck, end)
        if done < top:
            mover.path.add("rapid", (*at, done + 0.5), c.rapid)
        mover.cut([(*at, stop)], c.feed)
        mover.path.add("rapid", (*at, top + CLEAR), c.rapid)
        done = stop


def chamfer(job: dict, op: dict, tool, mover: Mover) -> None:
    """Break edges with a pointed mill whose angle fits the faces."""
    view = _view(job)
    require(tool.kind == "chamfer_mill", "A chamfer needs a chamfer mill")
    half = math.radians(tool.tip_angle / 2)
    lines, depth = [], None
    for name in op["faces"]:
        for face in face_key(view, name):
            slope, low, line = _chamfer_edge(face)
            require(
                abs(slope - half) < math.radians(0.6),
                f"The mill has {tool.tip_angle:g} degrees, the face needs {2 * math.degrees(slope):.1f}",
            )
            lines.append(line)
            depth = low if depth is None else depth
            require(abs(low - depth) < 1e-3, "These chamfers have different heights; use one line for each")
    # the point goes below the edge, so that the cutting edge covers the whole face
    under = number(op.get("below_edge", min(1.0, tool.radius * 0.25)), "distance below the edge", 0, tool.radius)
    inner = tool.tip_radius + under * math.tan(half)
    z = depth - under
    keep = view.shadow(depth + 1e-4)
    for line in _offset_away(lines, inner, view.shadow(depth - 1e-3)):
        _check_chamfer(view, line, tool, z, half)
        p = np.array(line.coords)
        mover.over(*p[0], view.high + CLEAR)
        if line.is_closed:
            _lead(mover, _climb(line, keep), keep, z, view.high)
        else:
            mover.cut([(*p[0], z)], mover.cutter.plunge)
            mover.cut((*q, z) for q in p[1:])
        mover.retract()


def _chamfer_edge(face) -> tuple[float, float, LineString]:
    """Slope to the tool axis, height and line of the lower edge of a chamfer face."""
    from .part_features import NamedFace, _slope

    slope = _slope(NamedFace("", face, face.geomType(), 0, 0))
    require(slope is not None, "This face is not a chamfer")
    edges = [(edge_points(e), e) for e in face.Edges()]
    level = [(p, e) for p, e in edges if np.ptp(p[:, 2]) < 1e-5]
    require(bool(level), "This face is not a chamfer")
    low = min(p[0][2] for p, _ in level)
    rows = [LineString(p[:, :2]) for p, _ in level if p[0][2] < low + 1e-5]
    merged = linemerge(rows) if len(rows) > 1 else rows[0]
    require(merged.geom_type == "LineString", "The lower edge of this chamfer has gaps")
    return math.radians(slope), low, merged


def _offset_away(lines: list[LineString], distance: float, solid) -> list[LineString]:
    """Lower edges moved away from the material; joined edges give one line."""
    merged = linemerge(lines) if len(lines) > 1 else lines[0]
    out = []
    for line in merged.geoms if hasattr(merged, "geoms") else [merged]:
        ring = line.is_closed
        body = Polygon(line) if ring else None
        if ring:
            outside = solid.intersection(body).area > 0.5 * body.area
            grown = body.buffer(distance if outside else -distance, quad_segs=quad_segs(distance))
            require(not grown.is_empty, "The chamfer mill is too large for this edge")
            out += [LineString(p.exterior.coords) for p in polygons(grown)]
            continue
        sides = [line.offset_curve(s * distance, quad_segs=quad_segs(distance)) for s in (1, -1)]
        middle = [solid.distance(q.interpolate(0.5, normalized=True)) for q in sides]
        out.append(sides[0] if middle[0] > middle[1] else sides[1])
    return out


def _check_chamfer(view: PartView, line: LineString, tool, z: float, half: float) -> None:
    """The cone and the shank must not cut anything beside the chamfer."""
    for height in np.linspace(z + 1e-3, view.high, 12):
        radius = min(tool.tip_radius + (height - z) * math.tan(half), tool.radius)
        depth = line.buffer(max(radius - 0.01, 1e-3), quad_segs=32).intersection(view.shadow(height)).area
        require(depth < 0.02 * line.length + 1e-3, "The chamfer mill would cut the part beside this edge")


STRATEGIES = {
    "floor": floor,
    "rough": rough,
    "rest": rest,
    "outline": outline,
    "window": window,
    "corners": corners,
    "bore": bore,
    "hole": hole,
    "chamfer": chamfer,
}
MILLS = {"floor", "rough", "rest", "outline", "window", "corners", "bore"}


def region_path(path, job: dict, op: dict, tool, safe: float) -> None:
    """Fill the path of one operation."""
    name = op["strategy"]
    require(name not in MILLS or tool.kind == "flat_end", "This operation needs an end mill")
    try:
        STRATEGIES[name](job, op, tool, Mover(path, _cutter(job, tool, safe)))
    except shapely.errors.GEOSException as exc:
        raise InputError("The shape of this area could not be calculated") from exc


__all__ = ["STRATEGIES", "clearing_lines", "integer", "levels_between", "region_path"]
