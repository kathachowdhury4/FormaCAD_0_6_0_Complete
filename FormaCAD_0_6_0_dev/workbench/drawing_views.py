"""Projected views of solids: exact curves with hidden lines, sections, and anchors for dimensions."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cadquery as cq
import numpy as np
import shapely
import shapely.ops
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepLib import BRepLib
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from .core import InputError, number, require

ROOT2, ROOT3 = math.sqrt(2), math.sqrt(3)
# direction to the viewer and direction to the right
FRAMES = {
    "front": ((0, -1, 0), (1, 0, 0)),
    "back": ((0, 1, 0), (-1, 0, 0)),
    "top": ((0, 0, 1), (1, 0, 0)),
    "bottom": ((0, 0, -1), (1, 0, 0)),
    "right": ((1, 0, 0), (0, 1, 0)),
    "left": ((-1, 0, 0), (0, -1, 0)),
    "iso": ((1 / ROOT3, -1 / ROOT3, 1 / ROOT3), (1 / ROOT2, 1 / ROOT2, 0)),
}
SECTION_FRAMES = {"y": "front", "x": "right", "z": "top"}
CURVE_LIMIT = 30_000
DEFLECTION = 0.02


@dataclass
class Curve:
    """One drawn curve in the plane of the view, in mm of the part."""

    layer: str  # visible, smooth or hidden
    kind: str  # line, circle, arc or path
    points: list[tuple[float, float]] = field(default_factory=list)
    centre: tuple[float, float] = (0.0, 0.0)
    radius: float = 0.0
    start: float = 0.0  # degrees, counter-clockwise
    end: float = 360.0

    def outline(self) -> np.ndarray:
        if self.kind in ("line", "path"):
            return np.array(self.points)
        a = np.radians(np.linspace(self.start, self.end, 49))
        return np.array(self.centre) + self.radius * np.column_stack([np.cos(a), np.sin(a)])


@dataclass
class Placed:
    """A solid in the drawing with the names of its edges and round faces."""

    shape: cq.Shape
    edges: list[tuple[str, cq.Edge]]
    owner: str = ""


class Projection:
    """Coordinates of one view direction."""

    def __init__(self, kind: str) -> None:
        require(kind in FRAMES, f"Unknown view {kind}")
        self.eye, self.right = (np.array(v, float) for v in FRAMES[kind])
        self.up = np.cross(self.eye, self.right)

    def flat(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        return np.array([p @ self.right, p @ self.up])

    def depth(self, p) -> float:
        return float(np.asarray(p, float) @ self.eye)


def hidden_line_curves(shape: cq.Shape, projection: Projection, hidden: bool) -> list[Curve]:
    """Curves of a view with visible and hidden parts. A hidden line under a visible one is left out."""
    algorithm = HLRBRep_Algo()
    algorithm.Add(shape.wrapped)
    frame = gp_Ax2(gp_Pnt(), gp_Dir(*projection.eye.tolist()), gp_Dir(*projection.right.tolist()))
    algorithm.Projector(HLRAlgo_Projector(frame))
    algorithm.Update()
    algorithm.Hide()
    found = HLRBRep_HLRToShape(algorithm)
    groups = [
        ("visible", found.VCompound()),
        ("visible", found.OutLineVCompound()),
        ("smooth", found.Rg1LineVCompound()),
    ]
    if hidden:
        groups += [("hidden", found.HCompound()), ("hidden", found.OutLineHCompound())]
    curves = []
    for layer, compound in groups:
        if compound.IsNull():
            continue
        BRepLib.BuildCurves3d_s(compound, 1e-4)
        curves += [c for e in cq.Shape.cast(compound).Edges() if (c := _curve(e, layer)) is not None]
        require(len(curves) <= CURVE_LIMIT, "This view has too many lines; draw fewer parts")
    require(any(c.layer == "visible" for c in curves), "The view shows nothing")
    return _without_covered(_joined_circles(curves))


def _curve(edge: cq.Edge, layer: str) -> Curve | None:
    curve = BRepAdaptor_Curve(edge.wrapped)
    first, last = curve.FirstParameter(), curve.LastParameter()
    at = lambda t: (curve.Value(t).X(), curve.Value(t).Y())
    if curve.GetType() == GeomAbs_Line:
        a, b = at(first), at(last)
        return Curve(layer, "line", [a, b]) if math.dist(a, b) > 1e-6 else None
    if curve.GetType() == GeomAbs_Circle:
        circle = curve.Circle()
        centre = (circle.Location().X(), circle.Location().Y())
        return _arc(layer, centre, circle.Radius(), [at(t) for t in np.linspace(first, last, 9)])
    sampler = GCPnts_QuasiUniformDeflection(curve, DEFLECTION)
    require(sampler.IsDone(), "A curve of the view could not be drawn")
    points = [(sampler.Value(i).X(), sampler.Value(i).Y()) for i in range(1, sampler.NbPoints() + 1)]
    if len(points) < 2 or max(math.dist(points[0], q) for q in points) < 1e-6:
        return None
    return _straight_or_round(layer, [at(t) for t in np.linspace(first, last, 17)]) or Curve(layer, "path", points)


def _straight_or_round(layer: str, points: list) -> Curve | None:
    """A free curve that is a straight line or a circle after all."""
    p = np.array(points)
    chord = p[-1] - p[0]
    length = np.linalg.norm(chord)
    if length > 1e-6:
        off = np.abs(np.cross(np.column_stack([p - p[0], np.zeros(len(p))]), [*chord / length, 0])[:, 2])
        if off.max() < 1e-5:
            return Curve(layer, "line", [tuple(p[0]), tuple(p[-1])])
    system = np.column_stack([2 * p, np.ones(len(p))])
    solution, _, rank, _ = np.linalg.lstsq(system, (p**2).sum(axis=1), rcond=1e-12)
    if rank < 3:
        return None
    centre = solution[:2]
    radius = math.sqrt(max(solution[2] + centre @ centre, 0))
    if np.abs(np.linalg.norm(p - centre, axis=1) - radius).max() > 1e-4 or radius > 1e4:
        return None
    return _arc(layer, tuple(centre), radius, points)


def _arc(layer: str, centre: tuple, radius: float, points: list) -> Curve:
    angle = np.unwrap([math.atan2(y - centre[1], x - centre[0]) for x, y in points])
    if abs(angle[-1] - angle[0]) > 2 * math.pi - 1e-6:
        return Curve(layer, "circle", centre=centre, radius=radius)
    low, high = sorted((math.degrees(angle[0]), math.degrees(angle[-1])))
    return Curve(layer, "arc", centre=centre, radius=radius, start=low, end=high)


def _joined_circles(curves: list[Curve]) -> list[Curve]:
    """Arcs that close a full circle together become one circle."""
    out, arcs = [], {}
    for c in curves:
        if c.kind == "arc":
            arcs.setdefault((c.layer, *(round(v, 4) for v in (*c.centre, c.radius))), []).append(c)
        else:
            out.append(c)
    for rows in arcs.values():
        if sum(c.end - c.start for c in rows) >= 360 - 1e-3:
            out.append(Curve(rows[0].layer, "circle", centre=rows[0].centre, radius=rows[0].radius))
        else:
            out += rows
    return out


def _without_covered(curves: list[Curve]) -> list[Curve]:
    """Each place is drawn once: visible lines win over smooth ones, and both win over hidden ones."""
    out: list[Curve] = []
    drawn: dict[tuple, list[tuple[float, float]]] = {}
    seen: set[tuple] = set()
    for layer in ("visible", "smooth", "hidden"):
        rows = [c for c in curves if c.layer == layer]
        straight: dict[tuple, list[tuple[float, float]]] = {}
        for c in rows:
            if c.kind == "line":
                key, span = _carrier(c.points)
                straight.setdefault(key, []).append(span)
            elif (key := _round_key(c)) not in seen:
                seen.add(key)
                out.append(c)
        for key, spans in straight.items():
            for low, high in _open_spans(spans, drawn.get(key, [])):
                out.append(Curve(layer, "line", _on_carrier(key, low, high)))
        for key, spans in straight.items():
            drawn.setdefault(key, []).extend(spans)
    return out


def _carrier(points: list) -> tuple[tuple, tuple[float, float]]:
    """The endless line below a straight curve as (angle, offset), and the span on it."""
    (x0, y0), (x1, y1) = points
    angle = round(math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180, 4) % 180
    ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    offset = round((-uy * (x0 + x1) + ux * (y0 + y1)) / 2, 3)
    ends = sorted((ux * x + uy * y for x, y in points))
    return (angle, offset + 0.0), (ends[0], ends[1])


def _on_carrier(key: tuple, low: float, high: float) -> list[tuple[float, float]]:
    ux, uy = math.cos(math.radians(key[0])), math.sin(math.radians(key[0]))
    return [(ux * t - uy * key[1], uy * t + ux * key[1]) for t in (low, high)]


def _open_spans(spans: list, taken: list, slack: float = 0.02) -> list[tuple[float, float]]:
    """Spans joined with each other, without the places that are taken already."""
    joined: list[list[float]] = []
    for low, high in sorted(spans):
        if joined and low <= joined[-1][1] + slack:
            joined[-1][1] = max(joined[-1][1], high)
        else:
            joined.append([low, high])
    rest = [tuple(q) for q in joined]
    for a, b in taken:
        rest = [
            p
            for low, high in rest
            for p in ((low, min(high, a - slack)), (max(low, b + slack), high))
            if p[1] - p[0] > slack
        ]
    return rest


def _round_key(c: Curve) -> tuple:
    if c.kind == "path":
        middle = c.points[len(c.points) // 2]
        return tuple(round(v, 2) for q in (*sorted([c.points[0], c.points[-1]]), middle) for v in q)
    return tuple(round(v, 3) for v in (*c.centre, c.radius, c.start % 360, c.end - c.start))


# -- sections ------------------------------------------------------------------------------------
def cut_open(shape: cq.Shape, axis: str, at: float) -> cq.Shape:
    """The part of the solid behind the cutting plane, seen by the viewer."""
    require(axis in SECTION_FRAMES, "The section direction must be x, y or z")
    b = shape.BoundingBox()
    low, high = np.array([b.xmin, b.ymin, b.zmin]) - 1, np.array([b.xmax, b.ymax, b.zmax]) + 1
    k = "xyz".index(axis)
    at = number(at, "section position", -1e6, 1e6)
    require(low[k] + 1 < at < high[k] - 1, f"The section at {axis.upper()} {at:g} does not meet the part")
    if axis == "y":
        low[k] = at  # the viewer stands at -Y
    else:
        high[k] = at
    keep = cq.Solid.makeBox(*(high - low).tolist(), cq.Vector(*low.tolist()))
    result = shape.intersect(keep)
    require(result.Volume() > 1e-9, "Nothing is left behind the section")
    return result


def cut_faces(shape: cq.Shape, axis: str, at: float, projection: Projection) -> list[shapely.Polygon]:
    """Outlines with holes of the material that the plane cuts."""
    k = "xyz".index(axis)
    out = []
    for face in shape.Faces():
        if face.geomType() != "PLANE" or abs(abs(face.normalAt().toTuple()[k]) - 1) > 1e-9:
            continue
        if abs(face.Center().toTuple()[k] - at) > 1e-6:
            continue
        rings = [_ring(w, projection) for w in (face.outerWire(), *face.innerWires())]
        polygon = shapely.Polygon(rings[0], rings[1:])
        out.append(polygon if polygon.is_valid else polygon.buffer(0))
    return out


def _ring(wire: cq.Wire, projection: Projection) -> list[tuple[float, float]]:
    points = []
    for edge in cq.Wire.assembleEdges(wire.Edges()).Edges() if len(wire.Edges()) > 1 else wire.Edges():
        count = 2 if edge.geomType() == "LINE" else 65
        line = [projection.flat(edge.positionAt(t).toTuple()) for t in np.linspace(0, 1, count)]
        points.append([tuple(p) for p in line])
    return _chained(points)


def _chained(pieces: list[list]) -> list:
    """Put edge pieces in order, whatever their directions are."""
    chain = list(pieces[0])
    rest = pieces[1:]
    while rest:
        k, turned = min(
            ((i, back) for i in range(len(rest)) for back in (False, True)),
            key=lambda q: math.dist(chain[-1], rest[q[0]][-1 if q[1] else 0]),
        )
        piece = rest.pop(k)
        chain += (piece[::-1] if turned else piece)[1:]
    return chain


def hatch(polygons: list, scale: float, spacing_mm: float = 2.5, angle: float = 45) -> list[Curve]:
    """Hatch lines with a fixed distance on paper."""
    lines = []
    step = spacing_mm / scale
    way = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    side = np.array([-way[1], way[0]])
    for polygon in polygons:
        if polygon.is_empty:
            continue
        x0, y0, x1, y1 = polygon.bounds
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        reach, across = corners @ way, corners @ side
        count = math.ceil((across.max() - across.min()) / step)
        require(count < 5000, "The hatching is too fine; choose a larger scale")
        start = math.ceil(across.min() / step)
        rows = [
            shapely.LineString([side * k * step + way * reach.min(), side * k * step + way * reach.max()])
            for k in range(start, start + count + 1)
        ]
        for piece in shapely.get_parts(shapely.intersection(shapely.MultiLineString(rows), polygon)):
            if piece.geom_type == "LineString" and piece.length > 1e-6:
                lines.append(Curve("hatch", "line", list(piece.coords)))
    return lines


# -- anchors -------------------------------------------------------------------------------------
def anchors_of(solids: list[Placed], projection: Projection, keep=None) -> list[dict]:
    """Points, straight lines and circles that a dimension can hold on to, named by the edge of the part."""
    rows: dict[tuple, dict] = {}
    for solid in solids:
        count: dict[str, int] = {}
        for name, edge in solid.edges:
            n = count[name] = count.get(name, -1) + 1
            ref = {"edge": name, **({"n": n} if n else {}), **({"part": solid.owner} if solid.owner else {})}
            for row in _edge_anchors(edge, projection, keep):
                rows.setdefault(_anchor_key(row), {**row, "ref": {**ref, "at": row.pop("role")}})
    return list(rows.values())


def _anchor_key(row: dict) -> tuple:
    flat = [round(v, 4) for k in ("p", "a", "b") if k in row for v in row[k]]
    return (row["kind"], *flat, round(row.get("r", 0), 4))


def _edge_anchors(edge: cq.Edge, projection: Projection, keep) -> list[dict]:
    kind = edge.geomType()
    ends = sorted([edge.positionAt(0).toTuple(), edge.positionAt(1).toTuple()], key=lambda q: [round(v, 6) for v in q])
    middle = edge.positionAt(0.5).toTuple()
    if keep is not None and not all(keep(q) for q in (*ends, middle)):
        return []
    closed = math.dist(*ends) < 1e-7
    flat = [projection.flat(q).tolist() for q in ends]
    rows = [] if closed else [{"kind": "point", "p": q, "role": r} for q, r in zip(flat, "ab")]
    if kind == "LINE" and math.dist(*flat) > 1e-6:
        rows.append({"kind": "line", "a": flat[0], "b": flat[1], "role": "line"})
    if kind == "CIRCLE":
        circle = BRepAdaptor_Curve(edge.wrapped).Circle()
        centre = [getattr(circle.Location(), k)() for k in "XYZ"]
        normal = np.array([getattr(circle.Axis().Direction(), k)() for k in "XYZ"])
        middle_flat = projection.flat(centre).tolist()
        rows.append({"kind": "point", "p": middle_flat, "role": "centre"})
        if abs(abs(normal @ projection.eye) - 1) < 1e-7:
            rows.append({"kind": "circle", "p": middle_flat, "r": circle.Radius(), "full": closed, "role": "circle"})
        elif abs(normal @ projection.eye) < 1e-7 and closed:
            along = np.cross(normal, projection.eye) * circle.Radius()
            a, b = (projection.flat(np.array(centre) + s * along).tolist() for s in (-1, 1))
            rows.append({"kind": "line", "a": a, "b": b, "role": "side"})
    return rows


def axis_lines(solid: cq.Shape, projection: Projection, keep_ends=None) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Axes of full round faces: (start, end, radius). Start equals end when the viewer looks along the axis."""
    from .scene import _curved

    rows = {}
    for face in solid.Faces():
        if face.geomType() not in ("CYLINDER", "CONE"):
            continue
        circles = [e for e in face.Edges() if e.geomType() == "CIRCLE" and e.IsClosed()]
        if not circles:
            continue
        data = _curved(face)
        axis, at = np.array(data["axis"]), np.array(data["axis_at"])
        along = [(np.array(v.toTuple()) - at) @ axis for v in face.Vertices()]
        ends = [at + axis * min(along), at + axis * max(along)]
        if keep_ends is not None and not keep_ends(*ends):
            continue
        radius = max(e.radius() for e in circles)
        a, b = (projection.flat(q) for q in ends)
        if np.linalg.norm(b - a) > 1e-6 and abs(axis @ projection.eye) > 1e-6:
            continue
        key = tuple(np.round([*min(a.tolist(), b.tolist()), *max(a.tolist(), b.tolist())], 3))
        if key not in rows or rows[key][2] < radius:
            rows[key] = (a, b, radius)
    return list(rows.values())


def curve_bounds(curves: list[Curve]) -> tuple[np.ndarray, np.ndarray]:
    points = np.vstack([c.outline() for c in curves if c.layer in ("visible", "smooth")])
    if not len(points):
        raise InputError("The view shows nothing")
    return points.min(axis=0), points.max(axis=0)
