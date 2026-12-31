"""Machining features of a part seen from one tool direction (+Z).

Every feature lists the faces it finishes, by their lasting names. The planner turns the part to each
possible direction, reads the features there and then chooses the directions it needs.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field

import cadquery as cq
import numpy as np
import shapely
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopExp import TopExp
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from shapely.geometry import LineString, Point, Polygon

from .part_view import PartView, exact_box, flat_region, polygons

# coarse metric threads: nominal size, pitch, core drill, clearance hole of the medium series
THREADS = (
    ("M3", 0.5, 2.5, 3.4),
    ("M4", 0.7, 3.3, 4.5),
    ("M5", 0.8, 4.2, 5.5),
    ("M6", 1.0, 5.0, 6.6),
    ("M8", 1.25, 6.8, 9.0),
    ("M10", 1.5, 8.5, 11.0),
    ("M12", 1.75, 10.2, 13.5),
    ("M16", 2.0, 14.0, 17.5),
    ("M20", 2.5, 17.5, 22.0),
    ("M24", 3.0, 21.0, 26.0),
)
KIND_NAMES = {
    "top": "Top face",
    "through_hole": "Through hole",
    "blind_hole": "Blind hole",
    "counterbore": "Counterbored hole",
    "countersink": "Countersunk hole",
    "pocket": "Pocket",
    "slot": "Slot",
    "step": "Step",
    "level": "Level face",
    "boss": "Boss",
    "window": "Opening",
    "outline": "Outer shape",
    "chamfer": "Chamfer",
    "surface": "Free surface",
}
CHAMFER_LIMIT = 6.0


@dataclass
class Feature:
    """One group of faces that is made together. Heights are absolute in the setup."""

    kind: str
    faces: list[str]
    top: float
    bottom: float
    data: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return KIND_NAMES[self.kind]

    def row(self) -> dict:
        return {**asdict(self), "name": self.name}


@dataclass(frozen=True)
class NamedFace:
    """A face with its lasting name and the facts that the recognition needs."""

    key: str
    face: cq.Face
    kind: str
    low: float
    high: float


def face_key(view: PartView, key: str) -> list[cq.Face]:
    """Faces behind a key: a name, or ``name#2`` for one piece of a split face."""
    names = view.solid.names
    if key in names:
        return names[key]
    name, _, piece = key.rpartition("#")
    if name in names and piece.isdigit() and int(piece) < len(names[name]):
        return [names[name][int(piece)]]
    return view.faces(key)


def named_faces(view: PartView) -> list[NamedFace]:
    """Each face once, under its first name."""
    rows, seen = [], []
    for name, group in sorted(view.solid.names.items()):
        for k, f in enumerate(group):
            if any(f.isSame(o) for o in seen):
                continue
            seen.append(f)
            low, high = exact_box(f)
            rows.append(NamedFace(name if len(group) == 1 else f"{name}#{k}", f, f.geomType(), low[2], high[2]))
    return rows


# ---- holes ------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Ring:
    """Round inside face: radius at the lower and the upper end, and the share of the full turn."""

    key: str
    low: float
    high: float
    r_low: float
    r_high: float
    turn: float


def _round_inside(row: NamedFace) -> tuple[tuple[float, float], _Ring] | None:
    if row.kind not in ("CYLINDER", "CONE"):
        return None
    s = BRepAdaptor_Surface(row.face.wrapped)
    body = s.Cylinder() if row.kind == "CYLINDER" else s.Cone()
    axis = body.Axis()
    if abs(abs(axis.Direction().Z()) - 1) > 1e-9:
        return None
    x, y = axis.Location().X(), axis.Location().Y()
    middle = row.face.positionAt(
        (s.FirstUParameter() + s.LastUParameter()) / 2, (s.FirstVParameter() + s.LastVParameter()) / 2
    )
    normal = row.face.normalAt(middle)
    if normal.x * (middle.x - x) + normal.y * (middle.y - y) >= 0:
        return None
    if row.kind == "CYLINDER":
        r_low = r_high = body.Radius()
    else:
        radius_at = lambda z: abs(
            body.RefRadius() + (z - axis.Location().Z()) * axis.Direction().Z() * math.tan(body.SemiAngle())
        )
        r_low, r_high = radius_at(row.low), radius_at(row.high)
    turn = abs(s.LastUParameter() - s.FirstUParameter()) / (2 * math.pi)
    return (x, y), _Ring(row.key, row.low, row.high, r_low, r_high, turn)


def _full_rings(rings: list[_Ring]) -> list[_Ring]:
    """Pieces of the same round face joined; faces that do not close the circle are left out."""
    groups: dict[tuple, list[_Ring]] = defaultdict(list)
    for r in rings:
        groups[tuple(round(v, 4) for v in (r.r_low, r.r_high)) if r.r_low == r.r_high else (r.low, r.high)].append(r)
    out = []
    for group in groups.values():
        group.sort(key=lambda r: r.low)
        spans: list[list[_Ring]] = []
        for r in group:
            if spans and r.low <= max(q.high for q in spans[-1]) + 1e-4:
                spans[-1].append(r)
            else:
                spans.append([r])
        for span in spans:
            low, high = min(r.low for r in span), max(r.high for r in span)
            covered = sum(r.turn * (r.high - r.low) for r in span) / max(high - low, 1e-9)
            if covered > 0.97:
                a, b = min(span, key=lambda r: r.low), max(span, key=lambda r: r.high)
                out.append(_Ring("|".join(r.key for r in span), low, high, a.r_low, b.r_high, 1.0))
    return sorted(out, key=lambda r: -r.high)


def thread_for(diameter: float) -> dict | None:
    """Thread whose core drill has this diameter. The size alone does not prove a thread."""
    for size, pitch, core, _ in THREADS:
        if abs(diameter - core) < 0.02:
            also = [s for s, _, _, free in THREADS if abs(free - core) < 0.02]
            return {"size": size, "pitch_mm": pitch, "core_mm": core, "sure": not also}
    return None


def holes(view: PartView, rows: list[NamedFace]) -> list[Feature]:
    """Drilled holes that are open to the top, with their stages."""
    axes: list[tuple[tuple[float, float], list[_Ring]]] = []
    for row in rows:
        found = _round_inside(row)
        if not found:
            continue
        place, ring = found
        group = next((g for p, g in axes if math.dist(p, place) < 1e-4), None)
        if group is None:
            axes.append((place, [ring]))
        else:
            group.append(ring)
    out = []
    for place, rings in axes:
        out += _stacks(view, rows, place, _full_rings(rings))
    return out


def _stacks(view: PartView, rows: list[NamedFace], place: tuple[float, float], rings: list[_Ring]) -> list[Feature]:
    """Split the round faces on one axis where solid air or a wider stage lies between them."""
    out: list[Feature] = []
    stack: list[_Ring] = []
    for ring in [*rings, None]:
        joined = ring and (
            not stack or (abs(stack[-1].low - ring.high) < 1e-3 and ring.r_high <= stack[-1].r_low + 1e-6)
        )
        if joined:
            stack.append(ring)
            continue
        if stack and _open_above(view, place, stack):
            out.append(_hole(view, rows, place, stack))
        stack = [ring] if ring else []
    return out


def _open_above(view: PartView, place: tuple[float, float], stack: list[_Ring]) -> bool:
    narrow = min(max(r.r_low, r.r_high) for r in stack)
    return (
        view.shadow(stack[0].high + 1e-4).distance(Point(place)) >= narrow * 0.999 or stack[0].high >= view.high - 1e-6
    )


def _hole(view: PartView, rows: list[NamedFace], place: tuple[float, float], stack: list[_Ring]) -> Feature:
    x, y = place
    top, bottom = stack[0].high, stack[-1].low
    tip = stack[-1] if len(stack) > 1 and stack[-1].r_low < 1e-3 else None
    stages = stack[:-1] if tip else stack
    full = stages[-1].low
    below = cq.Edge.makeLine(cq.Vector(x, y, bottom - 1e-3), cq.Vector(x, y, min(view.low, bottom) - 1))
    through = (
        tip is None and not view.shape.isInside(cq.Vector(x, y, bottom - 1e-3)) and view.shape.distance(below) > 1e-6
    )
    keys = [k for r in stack for k in r.key.split("|")]
    reach = max(max(r.r_low, r.r_high) for r in stack) + 1e-4
    for q in rows:
        c = q.face.Center()
        if q.kind == "PLANE" and math.dist((c.x, c.y), place) < 1e-4 and bottom - 1e-4 <= c.z < top - 1e-6:
            (x0, y0, _), (x1, y1, _) = exact_box(q.face)
            if q.face.normalAt().z > 1 - 1e-9 and max(x1 - x0, y1 - y0) / 2 <= reach + 0.01:
                keys.append(q.key)
    steps = [
        {"top": r.high, "bottom": r.low, "diameter_mm": 2 * r.r_low, "upper_diameter_mm": 2 * r.r_high} for r in stages
    ]
    straight = [s for s in steps if abs(s["diameter_mm"] - s["upper_diameter_mm"]) < 1e-6]
    core = straight[-1] if straight else steps[-1]
    conical = steps[0]["upper_diameter_mm"] > steps[0]["diameter_mm"] + 1e-6
    kind = (
        "countersink"
        if conical
        else "counterbore"
        if len({round(s["diameter_mm"], 4) for s in straight}) > 1
        else "through_hole"
        if through
        else "blind_hole"
    )
    data = {
        "at": [x, y],
        "diameter_mm": core["diameter_mm"],
        "steps": steps,
        "through": through,
        "full_depth": full,
        "tip": bool(tip),
        "thread": thread_for(core["diameter_mm"]),
    }
    return Feature(kind, keys, top, bottom, data)


# ---- floors, walls and openings ------------------------------------------------------------


def _touch(line, area, tolerance: float = 0.05) -> float:
    """Share of a line that lies on the edge of an area."""
    if area.is_empty or line.length == 0:
        return 0.0
    return line.intersection(area.buffer(tolerance)).length / line.length


def _shape_of_pocket(region: Polygon) -> tuple[float, float, bool]:
    """Length, width and whether both ends are round."""
    box = region.minimum_rotated_rectangle
    c = list(box.exterior.coords)
    sides = sorted((math.dist(c[0], c[1]), math.dist(c[1], c[2])))
    width, length = sides
    round_ends = abs(region.area - (length * width - width**2 * (1 - math.pi / 4))) < 0.01 * region.area
    return length, width, round_ends


def _wall_top(view: PartView, region: Polygon, z: float) -> float:
    """Height up to which the walls around a floor stand."""
    line, base, top = region.exterior, _touch(region.exterior, view.shadow(z + 1e-4)), z
    for a, b in view._levels:
        if b <= z + 1e-6:
            continue
        if _touch(line, view.shadow((a + b) / 2), 0.2) < 0.8 * base:
            break
        top = b
    return top


def floors(view: PartView, rows: list[NamedFace], used: set[str]) -> list[Feature]:
    """Level faces that look up: top face, pockets, slots and steps, with the bosses on them."""
    out = []
    for row in rows:
        if row.kind != "PLANE" or row.key in used or row.face.normalAt().z < 1 - 1e-9:
            continue
        z, region = row.face.Center().z, flat_region(row.face)
        above = view.shadow(z + 1e-4)
        if region.difference(above.buffer(1e-3)).area < 0.05 * region.area:
            continue  # hidden from above
        outer = polygons(region)[0]
        closed = _touch(outer.exterior, above)
        islands = [Polygon(r) for r in outer.interiors if _touch(LineString(r.coords), above) > 0.9]
        length, width, round_ends = _shape_of_pocket(outer)
        data = {
            "area_mm2": region.area,
            "length_mm": length,
            "width_mm": width,
            "closed": closed,
            "islands": len(islands),
            "corner_radius_mm": corner_radius(view, outer, z) if closed > 0.02 else None,
        }
        if closed > 0.98:
            kind = "slot" if round_ends and length > 1.5 * width else "pocket"
        elif closed > 0.02:
            kind = "slot" if _two_walls(outer, above) else "step"
        else:
            kind = "top" if z >= view.high - 1e-6 else "level"
        top = _wall_top(view, outer, z) if closed > 0.02 else z
        out.append(Feature(kind, [row.key], top, z, data))
        if islands:
            peak = max(view_height(view, i) for i in islands)
            out.append(Feature("boss", [], peak, z, {"count": len(islands), "floor": row.key}))
    return out


def view_height(view: PartView, region: Polygon) -> float:
    """Highest point of the part inside a region."""
    middle = region.buffer(-1e-3)
    for a, b in reversed(view._levels):
        if view.shadow((a + b) / 2).intersects(middle):
            return b
    return view.low


def _two_walls(region: Polygon, above) -> bool:
    """Two long walls that face each other, with an open end."""
    c = list(region.minimum_rotated_rectangle.exterior.coords)
    sides = sorted((LineString(p) for p in zip(c, c[1:])), key=lambda s: s.length)
    if region.area < 0.9 * region.minimum_rotated_rectangle.area:
        return False
    long, short = sides[2:], sides[:2]
    if abs(long[0].length - short[0].length) < 1e-6:
        pairs = [(sides[0], sides[2]), (sides[1], sides[3])]
        return any(min(_touch(a, above), _touch(b, above)) > 0.9 for a, b in pairs)
    pair = lambda s: min(_touch(s[0], above), _touch(s[1], above)) > 0.9
    return pair(long) or pair(short)


def corner_radius(view: PartView, region: Polygon, z: float) -> float | None:
    """Smallest inside corner radius of the walls; 0 for a sharp corner, None without a corner."""
    ring = shapely.polygons(region.exterior.coords)
    near = view.shadow(z + 1e-3)
    points = [Point(p) for p in ring.exterior.coords[:-1]]
    small = None
    # a circle of radius r fits into every corner when opening the region with r changes nothing
    if _touch(region.exterior, near) < 0.02 or len(points) < 3:
        return None
    size = math.sqrt(region.area)
    for r in np.geomspace(0.2, max(size / 2, 0.4), 24):
        opened = region.buffer(-r, quad_segs=32).buffer(r * 1.0005, quad_segs=32)
        lost = region.difference(opened.union(region.boundary.buffer(0.01)))
        if lost.intersection(near.buffer(0.05)).area > 1e-3 * r * r:
            break
        small = float(r)
    return small or 0.0


def openings(view: PartView, rows: list[NamedFace], hole_rows: list[Feature]) -> list[Feature]:
    """The outer shape, and openings through the part that are not round holes."""
    whole = view.shadow(view.low)
    upright = [r for r in rows if r.kind != "PLANE" or abs(r.face.normalAt().z) < 1e-7]
    out = []
    for region in polygons(whole):
        out.append(Feature("outline", _faces_on(upright, LineString(region.exterior.coords)), view.high, view.low, {}))
        for ring in region.interiors:
            inside = Polygon(ring)
            middle = inside.centroid
            if any(
                math.dist(h.data["at"], (middle.x, middle.y)) < 0.02
                and abs(inside.area - math.pi / 4 * h.data["diameter_mm"] ** 2) < 0.02 * inside.area
                for h in hole_rows
            ):
                continue
            length, width, round_ends = _shape_of_pocket(inside)
            keys = _faces_on(upright, LineString(ring.coords))
            data = {
                "ring": [list(p) for p in ring.coords[:-1]],
                "length_mm": length,
                "width_mm": width,
                "round_ends": round_ends,
                "corner_radius_mm": corner_radius(view, inside, view.low),
            }
            highs = [r.high for r in upright if r.key in keys]
            out.append(Feature("window", keys, max(highs, default=view.high), view.low, data))
    return out


def _faces_on(rows: list[NamedFace], line: LineString) -> list[str]:
    zone = line.buffer(0.01)
    keys = []
    for r in rows:
        if not PartView._upright(r.face):
            continue
        points = [e.positionAt(t) for e in r.face.Edges() for t in (0.0, 0.5, 1.0)]
        if all(zone.contains(Point(p.x, p.y)) for p in points):
            keys.append(r.key)
    return keys


# ---- chamfers and free surfaces ---------------------------------------------------------------


def _neighbours(view: PartView, rows: list[NamedFace]) -> dict[str, list[tuple[NamedFace, cq.Edge]]]:
    """Faces that share an edge with each face."""
    table = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(view.shape.wrapped, TopAbs_EDGE, TopAbs_FACE, table)
    out: dict[str, list] = defaultdict(list)
    for row in rows:
        for e in row.face.Edges():
            if not table.Contains(e.wrapped):
                continue
            for other in table.FindFromKey(e.wrapped):
                near = next((q for q in rows if q.face.wrapped.IsSame(other)), None)
                if near and near.key != row.key:
                    out[row.key].append((near, e))
    return out


def _slope(row: NamedFace) -> float | None:
    """Angle between a sloped flat or conical face and the tool axis, in degrees; None for other faces."""
    if row.kind == "PLANE":
        nz = row.face.normalAt().z
    elif row.kind == "CONE":
        nz = row.face.normalAt(row.face.Center() if row.face.geomType() == "PLANE" else None).z
    else:
        return None
    return math.degrees(math.asin(min(1, max(-1, nz)))) if 0.17 < nz < 0.985 else None


def chamfers(view: PartView, rows: list[NamedFace], used: set[str]) -> list[Feature]:
    """Narrow sloped faces between a level face and an upright wall, joined when they are alike."""
    near = _neighbours(view, rows)
    groups: dict[tuple, list[NamedFace]] = defaultdict(list)
    for row in rows:
        slope = None if row.key in used else _slope(row)
        if slope is None or row.high - row.low > CHAMFER_LIMIT:
            continue
        ends = near[row.key]
        upper = [q for q, e in ends if min(e.startPoint().z, e.endPoint().z) > row.high - 1e-5]
        lower = [q for q, e in ends if max(e.startPoint().z, e.endPoint().z) < row.low + 1e-5]
        level = any(q.kind == "PLANE" and q.face.normalAt().z > 1 - 1e-9 for q in upper)
        if level and any(PartView._upright(q.face) for q in lower):
            groups[round(row.low, 4), round(row.high, 4), round(slope, 2)].append(row)
    return [
        Feature("chamfer", [r.key for r in group], high, low, {"angle_deg": slope, "width_mm": high - low})
        for (low, high, slope), group in sorted(groups.items())
    ]


def free_surfaces(view: PartView, rows: list[NamedFace], used: set[str]) -> list[Feature]:
    """Sloped and curved faces that a ball mill can finish from above."""
    keys, low, high, bend = [], math.inf, -math.inf, math.inf
    for row in rows:
        if row.key in used or view._upright(row.face):
            continue
        points, normals = _samples(row.face)
        if row.kind == "PLANE" and normals[0][2] > 1 - 1e-9 or not (normals[:, 2] > 1e-3).any():
            continue
        if (normals[:, 2] < -0.02).any() or not _seen(view, points, normals):
            continue
        keys.append(row.key)
        low, high = min(low, row.low), max(high, row.high)
        bend = min(bend, _hollow_radius(row))
    if not keys:
        return []
    return [Feature("surface", keys, high, low, {"smallest_radius_mm": bend if math.isfinite(bend) else None})]


def _hollow_radius(row: NamedFace) -> float:
    """Radius of a hollow round face; a larger ball does not fit into it."""
    s = BRepAdaptor_Surface(row.face.wrapped)
    radius = {
        "CYLINDER": lambda: s.Cylinder().Radius(),
        "SPHERE": lambda: s.Sphere().Radius(),
        "TORUS": lambda: s.Torus().MinorRadius(),
    }.get(row.kind)
    if radius is None:
        return math.inf
    p, n = _samples(row.face)
    k = len(p) // 2
    # step along the normal: on a hollow face the centre lies outside the material
    if row.kind == "TORUS":
        t = s.Torus()
        axis = np.array([getattr(t.Axis().Direction(), a)() for a in "XYZ"])
        middle = np.array([getattr(t.Location(), a)() for a in "XYZ"])
        flat = (p[k] - middle) - axis * ((p[k] - middle) @ axis)
        centre = middle + flat / np.linalg.norm(flat) * t.MajorRadius()
    elif row.kind == "SPHERE":
        centre = np.array([getattr(s.Sphere().Location(), a)() for a in "XYZ"])
    else:
        a = s.Cylinder().Axis()
        axis = np.array([getattr(a.Direction(), q)() for q in "XYZ"])
        base = np.array([getattr(a.Location(), q)() for q in "XYZ"])
        centre = base + axis * ((p[k] - base) @ axis)
    return radius() if (centre - p[k]) @ n[k] > 0 else math.inf


def _samples(face: cq.Face, count: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Points inside a face with their outward normals."""
    points, triangles = face.tessellate(0.1, 0.3)
    v = np.array([p.toTuple() for p in points])
    middles = v[np.array(triangles)].mean(1)
    pick = middles[np.linspace(0, len(middles) - 1, min(len(middles), count * count)).astype(int)]
    out, normals = [], []
    for p in pick:
        q = cq.Vertex.makeVertex(*p)
        n = face.normalAt(q.Center())
        out.append(p)
        normals.append(n.toTuple())
    return np.array(out), np.array(normals)


def _seen(view: PartView, points: np.ndarray, normals: np.ndarray) -> bool:
    """At least four fifths of the sample points have free sky above them."""
    start = points + 0.03 * normals
    blocked = sum(bool(view.mesh.ray_cast(tuple(q), (q[0], q[1], view.high + 1))) for q in start)
    return blocked <= 0.2 * len(points)


def recognise(view: PartView) -> list[Feature]:
    """All features that can be reached from above."""
    rows = named_faces(view)
    found = holes(view, rows)
    used = {k for f in found for k in f.faces}
    found += floors(view, rows, used)
    found += openings(view, rows, [f for f in found if "at" in f.data])
    used = {k for f in found for k in f.faces}
    found += chamfers(view, rows, used)
    used |= {k for f in found for k in f.faces}
    found += free_surfaces(view, rows, used)
    return found


def upright_seen(view: PartView, rows: list[NamedFace] | None = None) -> set[str]:
    """Upright walls that a cutter from above can touch over their full height."""
    out = set()
    for row in rows or named_faces(view):
        if not view._upright(row.face):
            continue
        points, normals = _samples(row.face)
        if _seen(view, np.column_stack([points[:, :2], np.full(len(points), row.low + 1e-3)]), normals):
            out.add(row.key)
    return out
