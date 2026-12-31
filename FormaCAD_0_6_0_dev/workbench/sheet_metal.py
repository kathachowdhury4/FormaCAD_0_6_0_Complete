"""Sheet metal: a base sheet with edge flanges and cut-outs, folded as a solid and unfolded as a flat pattern.

Each flat piece is a panel with its own plane. A bend is a part of a cylinder between two panels. Its flat length
is the arc at the neutral axis: angle x (inner radius + K x thickness). The outline of a panel ends where the bend
starts, so all lengths are straight lengths.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Any

import cadquery as cq
import numpy as np
import shapely
import shapely.affinity

from .cad import polygon, shape_of
from .core import InputError, number, require, vector

LIMIT_PANELS = 60


@dataclass
class Panel:
    """A flat piece. The sheet lies between 0 and the thickness along ``n`` from the origin."""

    id: str
    outline: list[tuple[float, float]]  # counter-clockwise in the plane of the panel
    origin: np.ndarray
    x: np.ndarray
    y: np.ndarray
    n: np.ndarray
    flat_origin: np.ndarray  # the same frame in the flat pattern
    flat_x: np.ndarray
    flat_y: np.ndarray
    taken: dict[int, list[Bend]] = field(default_factory=dict)
    notches: list = field(default_factory=list)
    cuts: list[dict] = field(default_factory=list)

    def world(self, p, h: float = 0.0) -> np.ndarray:
        return self.origin + self.x * p[0] + self.y * p[1] + self.n * h

    def flat(self, p) -> np.ndarray:
        return self.flat_origin + self.flat_x * p[0] + self.flat_y * p[1]

    def edge(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        require(0 <= i < len(self.outline), f"{self.id} has no edge {i}")
        return np.array(self.outline[i]), np.array(self.outline[(i + 1) % len(self.outline)])

    def area(self) -> shapely.Polygon:
        shape = shapely.Polygon(self.outline)
        return shape.difference(shapely.union_all(self.notches)) if self.notches else shape


@dataclass
class Bend:
    id: str
    parent: str
    edge: int
    start: np.ndarray  # both ends of the bend line in the parent plane, along the outline
    end: np.ndarray
    angle: float  # degrees
    radius: float
    up: bool
    k_factor: float
    allowance: float
    height: float

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))


def neutral_factor(row: dict, radius: float, thickness: float) -> float:
    """K factor: a fixed value, or the rule of DIN 6935 from the ratio of radius and thickness."""
    if row.get("k_rule", "fixed") == "din6935":
        ratio = radius / thickness
        return 0.5 if ratio > 5 else max(0.0, (0.65 + 0.5 * math.log10(ratio)) / 2)
    require(row.get("k_rule", "fixed") == "fixed", "The K rule must be fixed or din6935")
    return number(row.get("k_factor", 0.44), "K factor", 0, 0.5)


class SheetPart:
    """Panels and bends of one sheet-metal part."""

    def __init__(self, row: dict) -> None:
        self.row = row
        self.t = number(row.get("thickness"), "sheet thickness", 0.05, 50)
        self.radius = number(row.get("radius", self.t), "inner bend radius", 0.01, 1000)
        self.panels: dict[str, Panel] = {}
        self.bends: list[Bend] = []
        eye = np.eye(3)
        base = Panel("base", _base_outline(row.get("base")), np.zeros(3), *eye, np.zeros(2), eye[0][:2], eye[1][:2])
        self.panels["base"] = base
        flanges = row.get("flanges", [])
        require(isinstance(flanges, list) and len(flanges) < LIMIT_PANELS, f"At most {LIMIT_PANELS} flanges")
        for f in flanges:
            self._flange(f)
        for c in row.get("cutouts", []):
            self._cutout(c)
        self._check_flat()

    # -- flanges ---------------------------------------------------------------------------------
    def _flange(self, f: dict) -> None:
        key = f.get("id")
        require(isinstance(key, str) and key and key not in self.panels, f"Flange name {key} is missing or used twice")
        host = self.panels.get(f.get("on", "base"))
        require(host is not None, f"Flange {key}: {f.get('on')} does not exist")
        edge = f.get("edge")
        require(type(edge) is int, f"Flange {key}: choose an edge")
        a, b = host.edge(edge)
        side = float(np.linalg.norm(b - a))
        way = (b - a) / side
        left = number(f.get("start", 0), f"start of {key}", 0, 1e4)
        right = number(f.get("end", 0), f"end of {key}", 0, 1e4)
        require(side - left - right > self.t, f"Flange {key}: the edge of {side:.4g} mm leaves no width")
        a, b = a + way * left, b - way * right
        self._free_edge(host, edge, a, b, key)
        bend = self._bend(f, key, host, edge, a, b)
        out = np.array([way[1], -way[0]])
        self._relief(host, a, b, way, out, left, right)
        self._fold(host, bend, way, out)
        host.taken.setdefault(edge, []).append(bend)
        self.bends.append(bend)

    def _free_edge(self, host: Panel, edge: int, a, b, key: str) -> None:
        require(host.id == "base" or edge != 0, f"Flange {key}: this edge is the bend of {host.id}")
        way = (b - a) / np.linalg.norm(b - a)
        for other in host.taken.get(edge, []):
            low, high = sorted(((other.start - a) @ way, (other.end - a) @ way))
            require(
                high <= 1e-9 or low >= np.linalg.norm(b - a) - 1e-9,
                f"Flange {key}: this edge carries {other.id} already",
            )

    def _bend(self, f: dict, key: str, host: Panel, edge: int, a, b) -> Bend:
        angle = number(f.get("angle", 90), f"angle of {key}", 1, 175)
        radius = number(f.get("radius", self.radius), f"radius of {key}", 0.01, 1000)
        height = number(f.get("height"), f"length of {key}", 0.01, 1e4)
        up = f.get("up", True)
        require(type(up) is bool, f"Flange {key}: up must be true or false")
        k = neutral_factor(self.row, radius, self.t)
        allowance = math.radians(angle) * (radius + k * self.t)
        return Bend(key, host.id, edge, a, b, angle, radius, up, k, allowance, height)

    def _relief(self, host: Panel, a, b, way, out, left: float, right: float) -> None:
        """Notch beside a bend that ends inside an edge, so that the sheet can fold without tearing."""
        relief = self.row.get("relief") or {}
        width = number(relief.get("width", max(self.t, 1.0)), "relief width", 0.01, 100)
        depth = number(relief.get("depth", self.t + self.radius), "relief depth", 0.01, 200)
        for point, sign, room in ((a, -1, left), (b, 1, right)):
            if room > 1e-9:
                w = min(width, room)
                corner = point + way * sign * w
                ring = [point + out, corner + out, corner - out * depth, point - out * depth]
                host.notches.append(shapely.Polygon(ring).buffer(0))

    def _fold(self, host: Panel, bend: Bend, way, out) -> None:
        """The panel behind the bend, in space and in the flat pattern."""
        space = lambda v: host.x * v[0] + host.y * v[1]
        turn = math.radians(bend.angle)
        e, m, n = space(way), space(out), host.n
        sign = 1 if bend.up else -1
        new_y = m * math.cos(turn) + n * sign * math.sin(turn)
        new_n = n * math.cos(turn) - m * sign * math.sin(turn)
        # the centre of the bend lies above the sheet for an upward bend and below it for a downward one
        reach = self.t + bend.radius if bend.up else -bend.radius
        corner = host.world(bend.end) + n * reach - new_n * reach
        flat = lambda v: host.flat_x * v[0] + host.flat_y * v[1]
        rectangle = [(0.0, 0.0), (bend.length, 0.0), (bend.length, bend.height), (0.0, bend.height)]
        self.panels[bend.id] = Panel(
            bend.id, rectangle, corner, -e, new_y, new_n,
            host.flat(bend.end) + flat(out) * bend.allowance, -flat(way), flat(out),
        )  # fmt: skip

    # -- cut-outs --------------------------------------------------------------------------------
    def _cutout(self, c: dict) -> None:
        key = str(c.get("id", "Cut-out"))
        panel = self.panels.get(c.get("on", "base"))
        require(panel is not None, f"{key}: {c.get('on')} does not exist")
        if "radius" in c:
            centre = vector(c.get("center"), 2, f"centre of {key}")
            radius = number(c["radius"], f"radius of {key}", 0.01, 1e4)
            shape = shapely.Point(centre).buffer(radius, quad_segs=64)
            row = {"id": key, "center": centre, "radius": radius}
        else:
            points = polygon(c.get("points"))
            shape = shapely.Polygon(points)
            require(shape.is_valid, f"{key}: the outline crosses itself")
            row = {"id": key, "points": points}
        whole = panel.area()
        require(shape.intersects(whole), f"{key} lies outside of {panel.id}")
        require(whole.difference(shape).geom_type == "Polygon", f"{key} cuts {panel.id} into pieces")
        for bend in [b for rows in panel.taken.values() for b in rows]:
            line = shapely.LineString([bend.start, bend.end])
            require(not shape.intersects(line), f"{key} cuts the bend of {bend.id}; move it into the flat part")
        if panel.id != "base":
            require(shape.bounds[1] > 1e-9, f"{key} cuts the bend of {panel.id}; move it into the flat part")
        for other in panel.cuts:
            require(not shape.intersects(other["shape"]), f"{key} and {other['id']} overlap")
        panel.cuts.append({**row, "shape": shape})

    # -- folded ----------------------------------------------------------------------------------
    def solid(self) -> cq.Shape:
        pieces = [self._panel_solid(p) for p in self.panels.values()] + [self._bend_solid(b) for b in self.bends]
        total = sum(p.Volume() for p in pieces)
        result = pieces[0] if len(pieces) == 1 else pieces[0].fuse(*pieces[1:])
        result = shape_of(result)
        solids = result.Solids()
        require(len(solids) == 1, "The folded sheet falls into several pieces")
        missing = total - result.Volume()
        require(missing <= 1e-6 * total, f"The folded sheet runs into itself (shared volume {missing:.4g} mm³)")
        return solids[0]

    def _panel_solid(self, p: Panel) -> cq.Shape:
        area = p.area()
        wire = lambda ring: cq.Wire.makePolygon([cq.Vector(*p.world(q)) for q in list(ring.coords)[:-1]], close=True)
        normal = cq.Vector(*p.n)
        solid = cq.Solid.extrudeLinear(wire(area.exterior), [wire(r) for r in area.interiors], normal * self.t)
        for c in p.cuts:
            foot = cq.Vector(*p.world(c.get("center", (0, 0)), -self.t))
            if "radius" in c:
                tool = cq.Solid.makeCylinder(c["radius"], 3 * self.t, foot, normal)
            else:
                ring = [cq.Vector(*p.world(q, -self.t)) for q in c["points"]]
                tool = cq.Solid.extrudeLinear(cq.Wire.makePolygon(ring, close=True), [], normal * (3 * self.t))
            solid = solid.cut(tool)
        return solid.Solids()[0]

    def _bend_solid(self, b: Bend) -> cq.Shape:
        p = self.panels[b.parent]
        a, e = p.world(b.start), p.world(b.end)
        corners = [a, e, e + p.n * self.t, a + p.n * self.t]
        middle = p.n * (self.t + b.radius if b.up else -b.radius)
        wire = cq.Wire.makePolygon([cq.Vector(*q) for q in corners], close=True)
        # this direction of the axis turns the material outwards
        ends = (e + middle, a + middle) if b.up else (a + middle, e + middle)
        solid = cq.Solid.revolve(wire, [], b.angle, cq.Vector(*ends[0]), cq.Vector(*ends[1]))
        return solid

    # -- unfolded --------------------------------------------------------------------------------
    def bend_area(self, b: Bend) -> shapely.Polygon:
        p = self.panels[b.parent]
        out = self.panels[b.id].flat_y * b.allowance
        a, e = p.flat(b.start), p.flat(b.end)
        return shapely.Polygon([a, a + out, e + out, e])

    @staticmethod
    def _flat_panel(p: Panel) -> shapely.Polygon:
        shape = p.area()
        matrix = [p.flat_x[0], p.flat_y[0], p.flat_x[1], p.flat_y[1], *p.flat_origin]
        return shapely.affinity.affine_transform(shape, matrix)

    def _check_flat(self) -> None:
        """The flat pattern must not overlap itself."""
        rows = [(p.id, self._flat_panel(p)) for p in self.panels.values()]
        rows += [(f"bend of {b.id}", self.bend_area(b)) for b in self.bends]
        tree = shapely.STRtree([r[1] for r in rows])
        for i, (name, shape) in enumerate(rows):
            for j in tree.query(shape):
                if j > i and shape.intersection(rows[j][1]).area > 1e-6 * self.t:
                    raise InputError(f"The flat pattern overlaps itself: {name} and {rows[j][0]}. Shorten one of them.")

    def flat_outline(self) -> shapely.Polygon:
        """Outer contour with all notches; cut-outs are kept apart, so round ones stay round."""
        pieces = [self._flat_panel(p) for p in self.panels.values()] + [self.bend_area(b) for b in self.bends]
        whole = shapely.union_all([p.buffer(1e-7, join_style="mitre") for p in pieces]).buffer(
            -1e-7, join_style="mitre"
        )
        require(whole.geom_type == "Polygon", "The flat pattern falls into several pieces")
        return shapely.simplify(whole, 1e-6)

    def flat_cuts(self) -> list[dict]:
        out = []
        for p in self.panels.values():
            for c in p.cuts:
                if "radius" in c:
                    out.append({"id": c["id"], "center": p.flat(c["center"]).tolist(), "radius": c["radius"]})
                else:
                    out.append({"id": c["id"], "points": [p.flat(q).tolist() for q in c["points"]]})
        return out

    def flat_area(self) -> float:
        cut = 0.0
        for p in self.panels.values():
            for c in p.cuts:
                inside = p.area().contains(c["shape"])
                exact = math.pi * c["radius"] ** 2 if "radius" in c else c["shape"].area
                cut += exact if inside else p.area().intersection(c["shape"]).area
        return self.flat_outline().area - cut

    def bend_table(self) -> list[dict]:
        rows = []
        for n, b in enumerate(self.bends, 1):
            p = self.panels[b.parent]
            out = self.panels[b.id].flat_y * b.allowance / 2
            turn = math.radians(b.angle)
            setback = (b.radius + self.t) * math.tan(turn / 2)
            rows.append(
                {
                    "number": n, "id": b.id, "on": b.parent, "angle_deg": b.angle, "direction": "up" if b.up else "down",
                    "radius_mm": b.radius, "k_factor": b.k_factor, "length_mm": b.length,
                    "allowance_mm": b.allowance, "deduction_mm": 2 * setback - b.allowance,
                    "line": [(p.flat(b.start) + out).tolist(), (p.flat(b.end) + out).tolist()],
                }
            )  # fmt: skip
        return rows

    def warnings(self) -> list[str]:
        """Guide values of the workshop; they do not stop the design."""
        out = []
        for b in self.bends:
            least = b.radius + 2 * self.t
            if b.height < least:
                out.append(f"{b.id} is short: {b.height:g} mm. A common guide value is at least {least:.3g} mm.")
            for c in self.panels[b.parent].cuts:
                gap = c["shape"].distance(shapely.LineString([b.start, b.end]))
                if gap < 2 * self.t:
                    out.append(
                        f"{c['id']} is {gap:.3g} mm from the bend of {b.id}. A common guide value is {2 * self.t:.3g} mm."
                    )
            for c in self.panels[b.id].cuts:
                if c["shape"].bounds[1] < 2 * self.t:
                    out.append(
                        f"{c['id']} is {c['shape'].bounds[1]:.3g} mm from its bend. A common guide value is {2 * self.t:.3g} mm."
                    )
        return out

    def free_edges(self) -> list[dict]:
        """Edges that can carry a flange, in space at half thickness."""
        rows = []
        for p in self.panels.values():
            for i in range(len(p.outline)):
                if (p.id != "base" and i == 0) or p.taken.get(i):
                    continue
                a, b = p.edge(i)
                rows.append(
                    {"on": p.id, "edge": i, "a": p.world(a, self.t / 2).tolist(), "b": p.world(b, self.t / 2).tolist()}
                )
        return rows


def _base_outline(base: Any) -> list[tuple[float, float]]:
    require(isinstance(base, dict), "The base sheet needs a size or an outline")
    if "points" in base:
        points = polygon(base["points"])
        require(shapely.Polygon(points).is_valid, "The outline of the base sheet crosses itself")
        area = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(points, points[1:] + points[:1], strict=True))
        return points if area > 0 else points[::-1]
    w, d = (number(base.get(k), f"{k} of the base sheet", 0.1, 1e4) for k in ("width", "depth"))
    return [(0.0, 0.0), (w, 0.0), (w, d), (0.0, d)]


def sheet_solid(row: dict) -> cq.Shape:
    """Folded solid of a sheet-metal shape row."""
    return SheetPart(row).solid()


def face_roles(row: dict, shape: cq.Shape) -> list[tuple[str, cq.Face]]:
    """Names of the faces from the panel or bend that made them, so they stay when sizes change."""
    part = SheetPart(row)
    count: dict[str, int] = {}
    out = []
    for f in sorted(shape.Faces(), key=lambda q: tuple(np.round(q.Center().toTuple(), 6))):
        role = _role(part, f)
        count[role] = count.get(role, 0) + 1
        out.append((role if count[role] == 1 else f"{role}.{count[role]}", f))
    return out


def _role(part: SheetPart, face: cq.Face) -> str:
    middle = np.array(face.Center().toTuple())
    if face.geomType() == "CYLINDER":
        for b in part.bends:
            p = part.panels[b.parent]
            axis = p.world(b.start) + p.n * (part.t + b.radius if b.up else -b.radius)
            along = (p.world(b.end) - p.world(b.start)) / b.length
            v = np.array(face.Vertices()[0].toTuple()) - axis
            gap = float(np.linalg.norm(v - along * (v @ along)))
            for name, r in (("inside", b.radius), ("outside", b.radius + part.t)):
                if abs(gap - r) < 1e-5 and -1e-6 < v @ along < b.length + 1e-6:
                    return f"{b.id}-bend-{name}"
        return "hole"
    normal = np.array(face.normalAt().toTuple())
    for p in part.panels.values():
        q = middle - p.origin
        x, y, h = q @ p.x, q @ p.y, q @ p.n
        if abs(abs(normal @ p.n) - 1) < 1e-7 and min(abs(h), abs(h - part.t)) < 1e-5:
            if p.area().distance(shapely.Point(x, y)) < 1e-5:
                return f"{p.id}-{'top' if h > part.t / 2 else 'bottom'}"
        if abs(normal @ p.n) < 1e-7 and abs(h - part.t / 2) < 1e-5:
            for i in range(len(p.outline)):
                a, b = p.edge(i)
                if shapely.LineString([a, b]).distance(shapely.Point(x, y)) < 1e-5:
                    return f"{p.id}-edge{i}"
            if p.area().distance(shapely.Point(x, y)) < 1e-5:
                return f"{p.id}-cut"
    return "side"


# -- workflows -----------------------------------------------------------------------------------
def sheet_metal_part(shape: dict, density: float | None = None) -> dict[str, Any]:
    """Flat pattern, bend table and checks of a sheet-metal part. The folded volume proves the pattern."""
    require(isinstance(shape, dict), "The sheet needs its sizes")
    part = SheetPart(shape)
    folded = part.solid().Volume()
    outline = part.flat_outline()
    x0, y0, x1, y1 = outline.bounds
    area = part.flat_area()
    # the bend zones change their volume when the neutral axis is not in the middle; the rest must be equal
    bends = sum(math.radians(b.angle) / 2 * ((b.radius + part.t) ** 2 - b.radius**2) * b.length for b in part.bends)
    expected = (area - sum(b.allowance * b.length for b in part.bends)) * part.t + bends
    require(abs(folded - expected) <= 1e-5 * folded, "The flat pattern does not match the folded part")
    return {
        "thickness_mm": part.t,
        "flat": {
            "outline": [list(p) for p in list(outline.exterior.coords)[:-1]],
            "holes": [[list(p) for p in list(r.coords)[:-1]] for r in outline.interiors],
            "cutouts": part.flat_cuts(),
            "bounds": [x0, y0, x1, y1],
            "size_mm": [x1 - x0, y1 - y0],
            "area_mm2": area,
            "cut_length_mm": _cut_length(part, outline),
        },
        "bends": part.bend_table(),
        "edges": part.free_edges(),
        "panels": [
            {"id": p.id, "frame": {k: getattr(p, k).tolist() for k in ("origin", "x", "y", "n")}, "outline": p.outline}
            for p in part.panels.values()
        ],
        "folded_volume_mm3": folded,
        "mass_kg": None if density is None else folded * 1e-9 * number(density, "density kg/m3", 1e-5, 1e6),
        "warnings": part.warnings(),
        "scope": "springback, tool access and the exact K factor of the machine need a bend test",
    }


def _cut_length(part: SheetPart, outline: shapely.Polygon) -> float:
    total = outline.length
    for c in part.flat_cuts():
        total += 2 * math.pi * c["radius"] if "radius" in c else shapely.Polygon(c["points"]).length
    return total


def flat_pattern_file(shape: dict) -> dict[str, str]:
    """Flat pattern as DXF in mm: contour, cut-outs and bend lines on their own layers."""
    import base64

    import ezdxf

    part = SheetPart(shape)
    outline = part.flat_outline()
    doc = ezdxf.new("R2010", setup=True)
    doc.units = 4
    for name, color, kind in (
        ("CUT", 7, "CONTINUOUS"),
        ("BEND_UP", 3, "DASHED"),
        ("BEND_DOWN", 1, "DASHDOT"),
        ("TEXT", 8, "CONTINUOUS"),
    ):
        doc.layers.new(name, dxfattribs={"color": color, "linetype": kind})
    space = doc.modelspace()
    for ring in (outline.exterior, *outline.interiors):
        space.add_lwpolyline(list(ring.coords)[:-1], close=True, dxfattribs={"layer": "CUT"})
    for c in part.flat_cuts():
        if "radius" in c:
            space.add_circle(c["center"], c["radius"], dxfattribs={"layer": "CUT"})
        else:
            space.add_lwpolyline(c["points"], close=True, dxfattribs={"layer": "CUT"})
    for row in part.bend_table():
        a, b = row["line"]
        space.add_line(a, b, dxfattribs={"layer": f"BEND_{row['direction'].upper()}"})
        words = f"{row['number']}: {row['angle_deg']:g} deg {row['direction']} R{row['radius_mm']:g}"
        way = np.array(b) - np.array(a)
        angle = math.degrees(math.atan2(way[1], way[0]))
        angle = angle - 180 if angle > 90 else angle + 180 if angle <= -90 else angle
        size = max(1.0, min(3.0, float(np.linalg.norm(way)) / 20))
        spot = (np.array(a) + np.array(b)) / 2
        text = space.add_text(words, dxfattribs={"layer": "TEXT", "height": size, "rotation": angle})
        text.set_placement(tuple(spot), align=ezdxf.enums.TextEntityAlignment.BOTTOM_CENTER)
    stream = io.StringIO()
    doc.write(stream)
    return {"base64": base64.b64encode(stream.getvalue().encode()).decode(), "format": "DXF"}
