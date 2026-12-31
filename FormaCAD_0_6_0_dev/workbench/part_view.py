"""A part seen along one tool direction: heights, cross sections and shadow as flat regions.

A milling cutter that comes from +Z must stay away from everything at and above its tip. That area is the
shadow of the part. All 2.5D operations of the plan take their limits from here, so a change of the part
changes the paths as well.
"""

from __future__ import annotations

import atexit
import math
from collections import OrderedDict
from threading import Lock

import cadquery as cq
import numpy as np
import shapely
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from .core import digest, require
from .identity import NamedSolid, named_build

CHORD = 0.001
MESH_CHORD = 0.002
MESH_ANGLE = 0.1
SMOOTH_STEP = 0.4
SECTION_LIMIT = 400


def arc_steps(radius: float, angle: float, chord: float = CHORD) -> int:
    """Number of chords that keep an arc within the tolerance."""
    if radius <= chord:
        return 4
    return max(2, math.ceil(abs(angle) / (2 * math.acos(max(1 - chord / radius, -1)))))


def quad_segs(radius: float, chord: float = CHORD) -> int:
    """Chords for each quarter circle of an offset."""
    return max(8, min(256, arc_steps(radius, math.pi / 2, chord)))


def edge_points(edge: cq.Edge, chord: float = CHORD) -> np.ndarray:
    """Points on an edge in its parameter direction; straight edges give their two ends."""
    kind = edge.geomType()
    if kind == "LINE":
        count = 1
    elif kind == "CIRCLE":
        radius = edge.radius()
        count = max(arc_steps(radius, edge.Length() / radius, chord), 4)
    else:
        count = int(np.clip(math.ceil(edge.Length() / 0.15), 12, 400))
    curve = BRepAdaptor_Curve(edge.wrapped)
    points = [curve.Value(u) for u in np.linspace(curve.FirstParameter(), curve.LastParameter(), count + 1)]
    return np.array([(p.X(), p.Y(), p.Z()) for p in points])


def wire_ring(wire: cq.Wire, chord: float = CHORD) -> np.ndarray:
    """Closed outline of a wire, first point not repeated."""
    pieces = [edge_points(e, chord) for e in wire.Edges()]
    if len(pieces) == 1:
        return pieces[0][:-1]
    # both ends of all pieces, so that the next piece is found in one step
    ends = np.array([[p[0], p[-1]] for p in pieces])
    left = np.ones(len(pieces), bool)
    left[0] = False
    away = lambda q: np.where(left[:, None], np.linalg.norm(ends - q, axis=2), np.inf)
    first = pieces[0] if away(ends[0, 1]).min() <= away(ends[0, 0]).min() + 1e-9 else pieces[0][::-1]
    ring = [first]
    while left.any():
        k, side = divmod(int(away(ring[-1][-1]).argmin()), 2)
        left[k] = False
        ring.append(pieces[k] if side == 0 else pieces[k][::-1])
    return np.concatenate([r[:-1] for r in ring])


def flat_region(face: cq.Face, chord: float = CHORD) -> Polygon:
    """A horizontal face as a flat region."""
    return shapely.make_valid(
        Polygon(wire_ring(face.outerWire(), chord)[:, :2], [wire_ring(w, chord)[:, :2] for w in face.innerWires()])
    )


def exact_box(shape: cq.Shape) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Lowest and highest corner without the tolerance that the kernel adds."""
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
    values = [round(v, 6) + 0.0 for v in box.Get()]
    return tuple(values[:3]), tuple(values[3:])


def polygons(region) -> list[Polygon]:
    """Closed areas of any flat result, largest first."""
    if region.is_empty:
        return []
    parts = region.geoms if hasattr(region, "geoms") else [region]
    out = [q for p in parts for q in (polygons(p) if hasattr(p, "geoms") else [p]) if q.geom_type == "Polygon"]
    return sorted((orient(p) for p in out if p.area > 1e-9), key=lambda p: -p.area)


def _area(cross):
    """Flat region of the solid kernel; holes run the other way round and take material away."""
    rings = sorted((Polygon(p) for p in cross.to_polygons() if len(p) >= 3), key=lambda r: -r.area)
    full = [r for r in rings if r.exterior.is_ccw and r.area > 1e-7]
    holes = [r for r in rings if not r.exterior.is_ccw and r.area > 1e-7]
    out = []
    for outer in full:
        # a hole belongs to the smallest outline around it
        own = [h for h in holes if h.area < outer.area and outer.contains(h.representative_point())]
        inner = [f for f in full if f is not outer and f.area < outer.area and outer.contains(f.representative_point())]
        own = [h for h in own if not any(f.contains(h.representative_point()) and f.area > h.area for f in inner)]
        out.append(shapely.make_valid(Polygon(outer.exterior.coords, [h.exterior.coords for h in own])))
    return unary_union(out) if out else Polygon()


def region_of(rings: list[Polygon]):
    return MultiPolygon(rings) if len(rings) > 1 else rings[0] if rings else Polygon()


class PartView:
    """Cross sections of a solid at the heights where its shape changes, calculated once and kept."""

    def __init__(self, solid: NamedSolid):
        self.solid, self.shape = solid, solid.shape
        self.box_low, self.box_high = exact_box(self.shape)
        self.low, self.high = self.box_low[2], self.box_high[2]
        (x0, y0, _), (x1, y1, _) = self.box_low, self.box_high
        self.width = 2 * max(x1 - x0, y1 - y0) + 10
        self.middle = ((x0 + x1) / 2, (y0 + y1) / 2)
        self._levels = self._find_levels()
        self._shadows: dict[float, object] = {}
        self._mesh = None

    def _find_levels(self) -> list[tuple[float, float]]:
        """Bands (from, to). Inside a band the section is constant, or the band is thin."""
        marks = {round(self.low, 6), round(self.high, 6)}
        sloped: list[tuple[float, float]] = []
        for f in self.shape.Faces():
            marks.update(round(v.Z, 6) for v in f.Vertices())
            lo, hi = (round(p[2], 6) for p in exact_box(f))
            if not self._upright(f) and hi - lo > 1e-5:
                marks.update({lo, hi})
                sloped.append((lo, hi))
        self._sloped = sloped
        rows = sorted(marks)
        out: list[tuple[float, float]] = []
        for a, b in zip(rows, rows[1:]):
            if b - a < 1e-5:
                continue
            n = 1 if self._constant(a, b) else math.ceil((b - a) / SMOOTH_STEP)
            out += [(a + (b - a) * i / n, a + (b - a) * (i + 1) / n) for i in range(n)]
        require(len(out) <= SECTION_LIMIT, "The part has too many different heights for the plan")
        return out

    @staticmethod
    def _upright(face: cq.Face) -> bool:
        kind = face.geomType()
        if kind == "PLANE":
            return abs(face.normalAt().z) < 1e-7
        if kind == "CYLINDER":
            return abs(abs(BRepAdaptor_Surface(face.wrapped).Cylinder().Axis().Direction().Z()) - 1) < 1e-9
        return False

    @property
    def mesh(self):
        """Closed triangle solid of the part; its corner points lie on the exact surfaces."""
        if self._mesh is None:
            from .solid_stock import solid_of_shape

            self._mesh = solid_of_shape(self.shape, MESH_CHORD, MESH_ANGLE)
        return self._mesh

    def _constant(self, a: float, b: float) -> bool:
        return not any(lo < b - 1e-6 and hi > a + 1e-6 for lo, hi in self._sloped)

    def shadow(self, z: float):
        """Area covered by the part at and above a height."""
        key = round(max(z, self.low - 1), 5)
        if key not in self._shadows:
            above = self.mesh if key <= self.low else self.mesh.trim_by_plane((0, 0, 1), key)
            self._shadows[key] = _area(above.project()) if not above.is_empty() else Polygon()
        return self._shadows[key]

    def faces(self, name: str) -> list[cq.Face]:
        require(name in self.solid.names, f"The part has no face {name}")
        return self.solid.names[name]

    def floors(self) -> list[float]:
        """Heights of all level faces that look up."""
        return sorted(
            {
                round(f.Center().z, 6)
                for f in self.shape.Faces()
                if f.geomType() == "PLANE" and f.normalAt().z > 1 - 1e-9
            }
        )


_VIEWS: OrderedDict[str, PartView] = OrderedDict()
_LOCK = Lock()
# the solid kernel complains at the end of the program when solids are still kept
atexit.register(_VIEWS.clear)


def view_of(part: dict) -> PartView:
    """Prepared view of a part document; the last ones are kept."""
    key = digest({"features": part["features"], "parameters": part.get("parameters")})
    with _LOCK:
        if key in _VIEWS:
            _VIEWS.move_to_end(key)
            return _VIEWS[key]
    view = PartView(named_build(part))
    with _LOCK:
        _VIEWS[key] = view
        while len(_VIEWS) > 8:
            _VIEWS.popitem(last=False)
    return view


def turned(part: dict, axis: tuple[float, float, float]) -> dict:
    """The part placed so that ``axis`` points up. Face names stay the same."""
    from .core import vector

    n = np.array(vector(axis, 3, "tool direction", -1, 1))
    require(abs(np.linalg.norm(n) - 1) < 1e-6, "The tool direction must have length 1")
    turn, angle = up_turn(n)
    if angle == 0:
        return part
    rotate = {"id": "Setup turn", "op": "rotate", "axis": turn.tolist(), "angle": angle}
    return {**part, "features": [*part["features"], rotate]}


def up_turn(n: np.ndarray) -> tuple[np.ndarray, float]:
    """Axis and angle in degrees that bring a direction to +Z."""
    if n[2] > 1 - 1e-12:
        return np.array([1.0, 0, 0]), 0.0
    if n[2] < -1 + 1e-12:
        return np.array([1.0, 0, 0]), 180.0
    axis = np.cross(n, [0, 0, 1.0])
    return axis / np.linalg.norm(axis), math.degrees(math.acos(np.clip(n[2], -1, 1)))


def turn_matrix(n) -> np.ndarray:
    """Rotation from part to setup coordinates, the same as ``turned``."""
    axis, angle = up_turn(np.array(n, float))
    a = math.radians(angle)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


__all__ = [
    "CHORD",
    "LineString",
    "PartView",
    "flat_region",
    "polygons",
    "quad_segs",
    "turned",
    "turn_matrix",
    "view_of",
]
