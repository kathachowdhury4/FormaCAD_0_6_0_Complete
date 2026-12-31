"""Drawing sheet of a part or an assembly: views, sections, dimensions, tolerances, tables and title block.

The drawing is stored with the project as choices only: which views, where, and which edges a dimension holds.
Every line and every number comes from the solid at the time of drawing, so the sheet follows the model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cadquery as cq
import numpy as np

from . import drawing_marks as marks
from .collision import placed
from .core import InputError, number, require
from .drawing_marks import Sheet, plain
from .drawing_views import (
    SECTION_FRAMES,
    Curve,
    Placed,
    Projection,
    anchors_of,
    axis_lines,
    curve_bounds,
    cut_faces,
    cut_open,
    hatch,
    hidden_line_curves,
)
from .hole_list import Hole, holes_of
from .part_store import STORE, BuiltPart

SIZES = {"A4": (297, 210), "A3": (420, 297), "A2": (594, 420), "A1": (841, 594), "A0": (1189, 841)}
SCALES = (50, 20, 10, 5, 2, 1, 1 / 2, 1 / 5, 1 / 10, 1 / 20, 1 / 50, 1 / 100, 1 / 200, 1 / 500, 1 / 1000)
MARGIN_LEFT, MARGIN = 20.0, 10.0
TITLE_W, TITLE_H = 180.0, 42.0
GAP_X, GAP_Y = 38.0, 30.0
NAMES = {
    "front": "Front", "back": "Back", "top": "Top", "bottom": "Bottom", "left": "Left", "right": "Right",
    "iso": "3D view", "section": "Section",
}  # fmt: skip
MAX_PARTS = 300


@dataclass
class View:
    """One view with its curves in mm of the part and its place on the sheet."""

    id: str
    kind: str
    row: dict
    projection: Projection
    curves: list[Curve]
    low: np.ndarray
    high: np.ndarray
    hatched: list = field(default_factory=list)
    keep: Any = None
    at: np.ndarray = field(default_factory=lambda: np.zeros(2))
    scale: float = 1.0
    label: str = ""
    anchors: list[dict] = field(default_factory=list)

    @property
    def size(self) -> np.ndarray:
        return self.high - self.low

    def paper(self, p) -> np.ndarray:
        """Point of the view plane on the sheet."""
        return self.at + self.scale * (np.asarray(p, float) - (self.low + self.high) / 2)

    @property
    def box(self) -> tuple[np.ndarray, np.ndarray]:
        return self.paper(self.low), self.paper(self.high)


@dataclass
class Subject:
    """What is drawn: one part, or the placed parts of an assembly."""

    shape: cq.Shape
    solids: list[Placed]
    part: BuiltPart | None
    parts_list: dict | None = None
    centres: dict[str, np.ndarray] = field(default_factory=dict)


def _subject(document: dict, assembly: dict | None) -> Subject:
    if not assembly:
        part = STORE.of_document(document)
        return Subject(part.shape, [Placed(part.shape, _named_edges(part))], part)
    from .assembly_studio import Assembly, parts_list

    work = Assembly(assembly.get("parts"), assembly.get("components"), assembly.get("mates"))
    require(len(work.bodies) <= MAX_PARTS, f"A drawing shows at most {MAX_PARTS} placed parts")
    work.mechanism.solve()
    solids, centres = [], {}
    for body in work.bodies:
        part = work.part_of[body.id]
        move = placed(part.shape, body.turn, body.at)
        edges = [(n, cq.Shape.cast(e.wrapped.Moved(_location(body)))) for n, e in _named_edges(part)]
        solids.append(Placed(move, edges, body.id))
        centres[body.id] = body.point(part.centre)
    return Subject(cq.Compound.makeCompound([s.shape for s in solids]), solids, None, parts_list(work), centres)


def _location(body):
    from OCP.gp import gp_Trsf

    move = gp_Trsf()
    move.SetValues(*[float(v) for row in np.column_stack([body.turn, body.at]) for v in row])
    return cq.Location(move).wrapped


def _named_edges(part: BuiltPart) -> list:
    return [(n, e) for n, e in part.solid.edges() if not n.endswith("|seam")]


class Drawing:
    """Builds one sheet."""

    def __init__(self, document: dict, drawing: dict, assembly: dict | None) -> None:
        require(isinstance(drawing, dict), "Drawing settings must be an object")
        self.row = drawing
        self.warnings: list[str] = []
        self.sheet = Sheet()
        size = drawing.get("size", "A3")
        require(size in SIZES, "Sheet size must be A4, A3, A2, A1 or A0")
        self.size_name = size
        self.width, self.height = SIZES[size]
        self.third = drawing.get("projection", "first") == "third"
        self.subject = _subject(document, assembly if drawing.get("subject") == "assembly" else None)
        self.document = document
        self.holes = holes_of(self.subject.part) if self.subject.part else []
        self.values: list[dict] = []
        self.used: dict[tuple, float] = {}
        self.beside = True
        self.views = [self._view(i, v) for i, v in enumerate(drawing.get("views") or self._standard_views())]
        require(len({v.id for v in self.views}) == len(self.views), "Two views have the same name")
        self._arrange()

    def _standard_views(self) -> list[dict]:
        side = "right" if self.third else "left"
        return [{"id": k, "kind": k} for k in ("front", "top", side, "iso")]

    # -- views -----------------------------------------------------------------------------------
    def _view(self, index: int, row: dict) -> View:
        kind = row.get("kind")
        require(kind in NAMES, f"Unknown view {kind}")
        solids = self.subject.solids
        shape, hatched, keep, label = self.subject.shape, [], None, ""
        frame = kind
        if kind == "section":
            axis, at = row.get("axis", "y"), row.get("at")
            require(axis in SECTION_FRAMES, "The section direction must be x, y or z")
            frame = SECTION_FRAMES[axis]
            low, high = _bounds(shape)
            k = "xyz".index(axis)
            at = float(low[k] + high[k]) / 2 if at is None else number(at, "section position", -1e6, 1e6)
            projection = Projection(frame)
            cut = []
            for n, solid in enumerate(solids):
                a, b = _bounds(solid.shape)
                if a[k] + 1e-6 < at < b[k] - 1e-6:
                    piece = cut_open(solid.shape, axis, at)
                    cut.append(piece)
                    hatched.append((cut_faces(piece, axis, at, projection), 45 if n % 2 == 0 else 135, n))
                elif (a[k] >= at - 1e-6) == (axis == "y") and (axis == "y" or b[k] <= at + 1e-6):
                    cut.append(solid.shape)
            require(bool(hatched), f"The section at {axis.upper()} {plain(at)} does not meet the part")
            shape = cq.Compound.makeCompound(cut) if len(cut) > 1 else cut[0]
            sign = 1 if axis == "y" else -1
            keep = lambda p, k=k, at=at, sign=sign: sign * (p[k] - at) > -1e-6
            letter = str(row.get("letter") or "A")[:2]
            row = {**row, "at": at, "axis": axis, "letter": letter}
            label = f"{letter}–{letter}"
        projection = Projection(frame)
        hidden = row.get("hidden", kind not in ("iso", "section"))
        require(type(hidden) is bool, "hidden must be true or false")
        curves = hidden_line_curves(shape, projection, hidden)
        view = View(str(row.get("id") or f"{kind}{index}"), kind, row, projection, curves, *curve_bounds(curves))
        view.hatched, view.keep = hatched, keep
        view.label = label
        view.anchors = anchors_of(solids, projection, keep)
        return view

    def _find(self, *kinds: str) -> View | None:
        return next((v for k in kinds for v in self.views if v.kind == k), None)

    def _arrange(self) -> None:
        """Scale and places. A place given by the user stays; the others follow the rules of projection."""
        scale = self.row.get("scale")
        if scale in (None, "", "auto"):
            best = []
            for beside in (True, False):  # further views stand in their own column or in their own row
                self.beside = beside
                best.append(next((s for s in SCALES if self._fits(s)), 0))
            scale, self.beside = max(best), best[0] >= best[1]
            require(scale > 0, "The part is too large for this sheet even at 1:1000")
        self.scale = number(scale, "drawing scale", 1e-4, 1000)
        for v in self.views:
            v.scale = number(v.row["scale"], "scale of a view", 1e-4, 1000) if v.row.get("scale") else self.scale
        auto = self._automatic_places(self.scale)
        for v in self.views:
            place = v.row.get("place")
            v.at = np.array([number(q, "view place", -2000, 3000) for q in place]) if place else auto[v.id]
        for i, a in enumerate(self.views):
            low, high = a.box
            if low[0] < 5 or low[1] < 5 or high[0] > self.width - 5 or high[1] > self.height - 5:
                self.warnings.append(f"{self._name(a)} does not fit on the sheet. Choose a smaller scale.")
            for b in self.views[:i]:
                la, ha = b.box
                if np.all(low < ha) and np.all(high > la):
                    self.warnings.append(f"{self._name(a)} and {self._name(b)} overlap. Drag one of them.")

    def _name(self, v: View) -> str:
        return (
            f"Section {v.label}" if v.kind == "section" else f"{NAMES[v.kind]} view" if v.kind != "iso" else "3D view"
        )

    def _columns(self) -> tuple[list[list[View | None]], list[View]]:
        """Rows of the view grid from top to bottom, and the views outside of it."""
        front = self._find("front", "back") or self.views[0]
        above = self._find("top" if self.third else "bottom")
        below = self._find("bottom" if self.third else "top")
        after = self._find("right" if self.third else "left")
        before = self._find("left" if self.third else "right")
        grid = [[None, above, None], [before, front, after], [None, below, None]]
        seen: list[View] = []
        for row in grid:
            for k, v in enumerate(row):
                if v is not None and any(v is s for s in seen):
                    row[k] = None
                elif v is not None:
                    seen.append(v)
        rest = [v for v in self.views if not any(v is s for s in seen)]
        for i in (0, 2, 0, 2):  # free corners take the 3D view and sections
            for k in (2, 0):
                if rest and grid[i][k] is None and any(grid[i]) and (k == 2 or before is not None):
                    grid[i][k] = rest.pop(0)
        if rest and not any(grid[0]) and not any(grid[2]):
            grid[2][1] = rest.pop(0)
        return grid, rest

    def _measures(self, scale: float) -> tuple[list, list, list, list[View]]:
        grid, rest = self._columns()
        own = lambda v: v.size * (v.row.get("scale") or scale)
        widths = [max((own(r[k])[0] for r in grid if r[k] is not None), default=0) for k in range(3)]
        heights = [max((own(v)[1] for v in r if v is not None), default=0) for r in grid]
        if rest and self.beside:
            widths.append(max(own(v)[0] for v in rest))
            heights[1] = max(heights[1], sum(own(v)[1] + GAP_Y for v in rest) - GAP_Y - sum(heights[::2]))
        elif rest:
            heights.append(max(own(v)[1] for v in rest))
            widths[2] = max(widths[2], sum(own(v)[0] + GAP_X for v in rest) - GAP_X - sum(widths[:2]))
        return grid, widths, heights, rest

    def _room(self) -> tuple[float, float]:
        """Free width and height beside the title block and the tables."""
        height = self.height - 2 * MARGIN - TITLE_H - self._list_height()
        return self.width - MARGIN_LEFT - MARGIN - self._table_width(), height

    def _list_height(self) -> float:
        rows = (
            len(self.subject.parts_list["rows"]) if self.subject.parts_list and self.row.get("parts_list", True) else 0
        )
        return (rows + 1) * 6.0 + 2 if rows else 0.0

    def _table_width(self) -> float:
        return 96.0 if self.row.get("hole_table") and self.holes else 0.0

    def _fits(self, scale: float) -> bool:
        _, widths, heights, _ = self._measures(scale)
        used = lambda sizes, gap: sum(sizes) + gap * (sum(s > 0 for s in sizes) + 0.4)
        width, height = self._room()
        return used(widths, GAP_X) <= width and used(heights, GAP_Y) <= height

    def _automatic_places(self, scale: float) -> dict[str, np.ndarray]:
        grid, widths, heights, rest = self._measures(scale)
        room_w, room_h = self._room()
        spread = lambda sizes, room, gap: max(gap, (room - sum(sizes)) / (sum(s > 0 for s in sizes) + 1))
        gap_x = min(spread(widths, room_w, GAP_X * 0.8), GAP_X * 1.6)
        gap_y = min(spread(heights, room_h, GAP_Y * 0.8), GAP_Y * 1.6)
        places = {}
        x = MARGIN_LEFT + gap_x * 0.85
        centres = []
        for w in widths:
            centres.append(x + w / 2)
            x += w + gap_x if w > 0 else 0
        y = self.height - MARGIN - gap_y * 0.85
        for r, h in zip([*grid, []], [*heights, 0], strict=False):
            for k, v in enumerate(r):
                if v is not None:
                    places[v.id] = np.array([centres[k], y - h / 2])
            y -= h + gap_y if h > 0 else 0
        x, y = MARGIN_LEFT + gap_x * 0.85, y if not self.beside else self.height - MARGIN - gap_y * 0.85
        for v in rest:
            w, h = v.size * (v.row.get("scale") or scale)
            if self.beside:
                places[v.id] = np.array([centres[3], y - h / 2])
                y -= h + gap_y
            else:
                places[v.id] = np.array([x + w / 2, y + heights[3] + gap_y - heights[3] / 2])
                x += w + gap_x
        return places

    # -- drawing ---------------------------------------------------------------------------------
    def draw(self) -> dict[str, Any]:
        self._frame()
        for v in self.views:
            self.sheet.group = f"view:{v.id}"
            self._curves(v)
            self._axes(v)
            self._label(v)
        self.sheet.group = None
        if self.row.get("auto_size", True):
            self._overall()
        if self.row.get("auto_holes", True):
            self._hole_marks()
        self._section_marks()
        self._user_marks()
        if self.subject.parts_list is not None:
            self._parts()
        return {
            "sheet": {"size": self.size_name, "width": self.width, "height": self.height, "scale": self.scale},
            "marks": self.sheet.marks,
            "views": [self._view_row(v) for v in self.views],
            "values": self.values,
            "holes": [{"text": h.words(), "at": list(h.at), "through": h.through} for h in self.holes],
            "warnings": self.warnings,
        }

    def _view_row(self, v: View) -> dict:
        low, high = v.box
        anchors = []
        for a in v.anchors:
            row = {"kind": a["kind"], "ref": a["ref"]}
            row.update({k: [round(float(q), 3) for q in v.paper(a[k])] for k in ("p", "a", "b") if k in a})
            if "r" in a:
                row.update(r=round(a["r"] * v.scale, 3), full=a["full"])
            anchors.append(row)
        return {
            "id": v.id, "kind": v.kind, "name": self._name(v), "at": v.at.tolist(), "scale": v.scale,
            "box": [*low.tolist(), *high.tolist()], "anchors": anchors, "section_at": v.row.get("at"),
            "axis": v.row.get("axis"),
        }  # fmt: skip

    def _curves(self, v: View) -> None:
        for polygons, angle, _ in v.hatched:
            for c in hatch(polygons, v.scale, 2.5, angle):
                self._curve(v, c)
        for c in v.curves:
            self._curve(v, c)

    def _curve(self, v: View, c: Curve) -> None:
        if c.kind == "circle":
            self.sheet.circle(v.paper(c.centre), c.radius * v.scale, c.layer)
        elif c.kind == "arc":
            self.sheet.arc(v.paper(c.centre), c.radius * v.scale, c.start, c.end, c.layer)
        else:
            self.sheet.line([v.paper(p) for p in c.points], c.layer)

    def _axes(self, v: View) -> None:
        if v.kind == "iso":
            return
        for solid in self.subject.solids:
            for a, b, radius in axis_lines(solid.shape, v.projection, self._shown_axis(v)):
                pa, pb = v.paper(a), v.paper(b)
                length = float(np.linalg.norm(pb - pa))
                if length < 1e-6:
                    r = radius * v.scale + 2
                    self.sheet.line([pa - [r, 0], pa + [r, 0]], "centre")
                    self.sheet.line([pa - [0, r], pa + [0, r]], "centre")
                else:
                    way = (pb - pa) / length * 2.5
                    self.sheet.line([pa - way, pb + way], "centre")

    @staticmethod
    def _shown_axis(v: View):
        """In a section only axes in the cutting plane or through it are drawn."""
        if v.kind != "section":
            return None
        k, at = "xyz".index(v.row["axis"]), v.row["at"]
        return lambda a, b: min(a[k], b[k]) - 1e-6 <= at <= max(a[k], b[k]) + 1e-6

    def _label(self, v: View) -> None:
        low, high = v.box
        own = f"  {scale_text(v.scale)}" if abs(v.scale - self.scale) > 1e-12 else ""
        if v.kind == "section":
            self.sheet.text(((low[0] + high[0]) / 2, high[1] + 5), v.label + own, 3.5)
        elif own:
            self.sheet.text(((low[0] + high[0]) / 2, high[1] + 5), own.strip(), 3.0)

    def _section_marks(self) -> None:
        """Cutting line with arrows in a view that shows the plane as a line."""
        for v in (q for q in self.views if q.kind == "section"):
            k = "xyz".index(v.row["axis"])
            normal = np.eye(3)[k]
            host = next(
                (q for q in self.views if q.kind not in ("iso", "section") and abs(q.projection.eye @ normal) < 1e-9),
                None,
            )
            if host is None:
                continue
            across = host.projection.flat(normal)
            low, high = host.box
            line = host.paper(across * v.row["at"] + (np.ones(2) - np.abs(across)) * (host.low + host.high) / 2)
            way = np.array([-across[1], across[0]])
            half = np.abs(way) @ (high - low) / 2 + 6
            look = -host.projection.flat(v.projection.eye)
            ends = [line + way * s * (half + self._used_side(host, way * s)) for s in (-1, 1)]
            self.sheet.line(ends, "cut")
            for s in (-1, 1):
                end = line + way * s * (half + self._used_side(host, way * s))
                self.sheet.line([end - look * 7, end], "visible")
                self.sheet.arrow(end, look)
                self.sheet.text(end - look * 10 - np.array([0, 1.7]) + way * s * 2.5, v.row["letter"], 3.5)

    def _used_side(self, v: View, way: np.ndarray) -> float:
        """Room that dimensions take on the left of a view or above it."""
        side = "left" if way[0] < -0.5 else "top" if way[1] > 0.5 else ""
        return self.used.get((v.id, side), 0.0)

    # -- automatic dimensions --------------------------------------------------------------------
    def _linear(self, key: str, v: View, a, b, way, place, tolerance=None, prefix: str = "") -> None:
        """Dimension between two points of the view plane; ``place`` is on the sheet."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        value = abs(float((b - a) @ np.asarray(way, float)))
        suffix, upper, lower = self._limits(tolerance, value, key)
        text = prefix + plain(value) + suffix
        self.sheet.group = key
        self.sheet.dimension = {
            "a": v.paper(a).tolist(), "b": v.paper(b).tolist(), "way": [float(q) for q in way],
            "place": [float(q) for q in place], "scale": v.scale, "text": text, "upper": upper, "lower": lower,
        }  # fmt: skip
        marks.linear_dimension(self.sheet, v.paper(a), v.paper(b), way, place, text, (upper, lower))
        self.sheet.dimension = self.sheet.group = None
        self.values.append({"id": key, "value": value, "text": text, "unit": "mm"})

    def _overall(self) -> None:
        off = set(self.row.get("without", []))
        front = self._find("front", "back") or self.views[0]
        low, high = front.box
        deep = self._find("left", "right") or self._find("top", "bottom")
        rows = [
            (
                "width",
                front,
                front.low,
                [front.high[0], front.low[1]],
                (1, 0),
                (low[0] + high[0], 2 * low[1] - 20),
                0.5,
            ),
            (
                "height",
                front,
                front.low,
                [front.low[0], front.high[1]],
                (0, 1),
                (2 * low[0] - 20, low[1] + high[1]),
                0.5,
            ),
        ]
        if deep is not None and deep is not front:
            dl, dh = deep.box
            if deep.kind in ("left", "right"):
                rows.append(
                    ("depth", deep, deep.low, [deep.high[0], deep.low[1]], (1, 0), (dl[0] + dh[0], 2 * dl[1] - 20), 0.5)
                )
            else:
                rows.append(
                    ("depth", deep, deep.low, [deep.low[0], deep.high[1]], (0, 1), (2 * dl[0] - 20, dl[1] + dh[1]), 0.5)
                )
        for name, v, a, b, way, place, half in rows:
            if v.kind == "iso" or f"auto:{name}" in off:
                continue
            self._linear(f"auto:{name}", v, a, b, way, np.array(place) * half)

    def _hole_views(self) -> dict[int, View]:
        """For each hole a view that looks along its axis, best from the open side."""
        found = {}
        for i, hole in enumerate(self.holes):
            straight = [
                v for v in self.views if v.kind != "iso" and abs(v.projection.eye @ np.array(hole.axis)) > 1 - 1e-6
            ]
            open_side = [v for v in straight if v.projection.eye @ np.array(hole.axis) > 0]
            if straight:
                found[i] = (open_side or straight)[0]
        return found

    def _hole_marks(self) -> None:
        shown = self._hole_views()
        lost = len(self.holes) - len(shown)
        if lost:
            self.warnings.append(f"{lost} {'hole has' if lost == 1 else 'holes have'} no view along the axis.")
        for v in self.views:
            mine = [self.holes[i] for i in shown if shown[i] is v]
            if not mine:
                continue
            if self.row.get("hole_table"):
                self._hole_table(v, mine)
            else:
                self._hole_places(v, mine)
                self._hole_callouts(v, mine)

    def _hole_places(self, v: View, holes: list[Hole]) -> None:
        """Distances from the left and the lower edge of the view to the hole centres."""
        off = set(self.row.get("without", []))
        low, high = v.box
        centres = np.array([v.projection.flat(h.at) for h in holes])
        for k, way in ((0, (1, 0)), (1, (0, 1))):
            values = sorted({round(float(c[k]), 4) for c in centres} - {round(float(v.low[k]), 4)})
            if len(values) > 5:
                self.warnings.append(
                    f"{NAMES[v.kind]} view: too many hole places for single dimensions; use the hole table."
                )
                continue
            level = 0
            for value in values:
                hole = min((c for c in centres if abs(c[k] - value) < 1e-3), key=lambda c: -c[1] if k == 0 else c[0])
                key = f"auto:{v.id}:{'xy'[k]}:{plain(value)}"
                if key in off:
                    continue
                shift = 9 + 7 * level
                place = np.array([(low[0] + v.paper(hole)[0]) / 2, high[1] + shift])
                if k == 1:
                    place = np.array([low[0] - shift, (low[1] + v.paper(hole)[1]) / 2])
                corner = [v.low[0], v.high[1]] if k == 0 else [v.low[0], v.low[1]]
                self._linear(key, v, corner, hole, way, place)
                self.used[v.id, "left" if k else "top"] = shift
                level += 1

    def _hole_callouts(self, v: View, holes: list[Hole]) -> None:
        off = set(self.row.get("without", []))
        low, high = v.box
        groups: dict[tuple, list[Hole]] = {}
        for h in holes:
            groups.setdefault(h.key, []).append(h)
        level = high[1] - 4
        for n, rows in enumerate(groups.values()):
            key = f"auto:{v.id}:hole{n + 1}"
            words = (f"{len(rows)}× " if len(rows) > 1 else "") + rows[0].words()
            self.values.append({"id": key, "value": rows[0].steps[-1].diameter, "text": words, "unit": "mm"})
            if key in off:
                continue
            spot = max((v.paper(v.projection.flat(h.at)) for h in rows), key=lambda q: (q[0], q[1]))
            radius = rows[0].steps[0].diameter / 2 * v.scale
            lines = _wrapped(words)
            place = np.array([high[0] + 5, level])
            way = (place - spot) / np.linalg.norm(place - spot)
            self.sheet.group = key
            marks.leader(self.sheet, spot + way * radius, place, lines[0])
            for i, line in enumerate(lines[1:], 1):
                self.sheet.text(
                    place + np.array([3.8, -marks.TEXT / 2 - 4.5 * i]), line, marks.TEXT, "start", 0, "dimension"
                )
            self.sheet.group = None
            level -= 9 + 4.5 * (len(lines) - 1)

    def _hole_table(self, v: View, holes: list[Hole]) -> None:
        letter = chr(65 + sum(1 for r in self.values if r["id"].startswith("table:")))
        rows = [["Hole", f"X {NAMES[v.kind].lower()}", "Y", "Size"]]
        low, _ = v.box
        origin = v.low
        for n, h in enumerate(sorted(holes, key=lambda q: (q.key, *np.round(v.projection.flat(q.at), 3))), 1):
            centre = v.projection.flat(h.at)
            tag = f"{letter}{n}"
            rows.append([tag, plain(centre[0] - origin[0]), plain(centre[1] - origin[1]), h.words()])
            r = h.steps[0].diameter / 2 * v.scale
            self.sheet.text(
                v.paper(centre) + np.array([r * 0.75 + 0.8, r * 0.75 + 0.8]), tag, 2.5, "start", 0, "dimension"
            )
        self.sheet.circle(low, 1.2, "dimension")
        self.sheet.text(low + np.array([1.5, -4]), "0, 0", 2.2, "start", 0, "dimension")
        self.values.append({"id": f"table:{v.id}", "value": len(holes), "text": f"{len(holes)} holes", "unit": ""})
        start = getattr(self, "_table_top", self.height - MARGIN - 4)
        bottom = marks.table(self.sheet, self.width - MARGIN - 94, start, [12, 18, 18, 44], rows, 5.5)
        self._table_top = bottom - 5
        if bottom < MARGIN + TITLE_H + self._list_height():
            self.warnings.append("The hole table is longer than the sheet. Choose a larger sheet.")

    # -- marks of the user -----------------------------------------------------------------------
    def _user_marks(self) -> None:
        for name, rows, draw in (
            ("Dimension", self.row.get("dimensions"), self._user_dimension),
            ("Datum", self.row.get("datums"), self._user_datum),
            ("Tolerance", self.row.get("frames"), self._user_frame),
            ("Note", self.row.get("notes"), self._user_note),
        ):
            require(rows is None or isinstance(rows, list) and len(rows) <= 500, f"Too many rows: {name}")
            for row in rows or []:
                try:
                    draw(row)
                except InputError as exc:
                    self.warnings.append(f"{name} {row.get('letter') or row.get('id', '')}: {exc}")
                finally:
                    self.sheet.group = self.sheet.dimension = None
        self._check_tolerances()

    def _anchor(self, row: dict, ref: dict) -> tuple[View, dict]:
        v = next((q for q in self.views if q.id == row.get("view")), None)
        require(v is not None, "its view is not on the sheet any more")
        hit = next((a for a in v.anchors if a["ref"] == ref), None)
        if hit is None:  # anchors at one place share one entry, so look for the place itself
            hit = self._same_place(v, ref)
        require(hit is not None, "the edge it holds is not in the model any more")
        return v, hit

    def _same_place(self, v: View, ref: dict) -> dict | None:
        solids = [s for s in self.subject.solids if s.owner == ref.get("part", "")]
        return next((a for a in anchors_of(solids, v.projection, v.keep) if a["ref"] == ref), None)

    @staticmethod
    def _text_place(v: View, row: dict) -> np.ndarray:
        """Place of a text beside its view. It keeps its distance from the outline when the scale changes."""
        place = np.array([number(q, "place", -3000, 3000) for q in row.get("place", (0, 0))])
        if row.get("half"):
            old = np.array([number(q, "view size", 1e-6, 1e4) for q in row["half"]])
            new = v.size * v.scale / 2
            place = np.where(np.abs(place) > old, place + np.sign(place) * (new - old), place * new / old)
        return v.at + place

    def _user_dimension(self, row: dict) -> None:
        refs = row.get("on")
        require(isinstance(refs, list) and 1 <= len(refs) <= 2, "one or two edges are needed")
        found = [self._anchor(row, r) for r in refs]
        v = found[0][0]
        a = found[0][1]
        b = found[1][1] if len(found) == 2 else None
        place = self._text_place(v, row)
        key, tolerance = f"dim:{row['id']}", row.get("tolerance")
        self.sheet.group = key
        if b is None and a["kind"] == "circle":
            self._round(key, v, a, place, tolerance)
        elif b is None:
            require(a["kind"] == "line", "a second point is needed")
            self._between(key, v, np.array(a["a"]), np.array(a["b"]), row.get("way", "along"), place, tolerance)
        elif a["kind"] == b["kind"] == "line":
            self._two_lines(key, v, a, b, place, tolerance)
        elif "line" in (a["kind"], b["kind"]):
            line, point = (a, b) if a["kind"] == "line" else (b, a)
            p, q = np.array(line["a"]), np.array(line["b"])
            u = (q - p) / np.linalg.norm(q - p)
            normal = np.array([-u[1], u[0]])
            c = np.array(point["p"])
            self._linear(key, v, c - normal * ((c - p) @ normal), c, normal, place, tolerance)
        else:
            self._between(key, v, np.array(a["p"]), np.array(b["p"]), row.get("way", "along"), place, tolerance)

    def _limits(self, tolerance: dict | None, value: float, key: str) -> tuple[str, str, str]:
        """Text of the tolerance. A wrong tolerance is reported, and the dimension stays without it."""
        try:
            return marks.tolerance_of(tolerance, value)
        except InputError as exc:
            self.warnings.append(f"Dimension {key.split(':')[-1]}: {exc}")
            return "", "", ""

    def _between(self, key, v, a, b, way, place, tolerance) -> None:
        require(way in ("along", "h", "v"), "the direction must be along, h or v")
        u = {"h": np.array([1.0, 0]), "v": np.array([0, 1.0])}.get(way)
        if u is None:
            require(np.linalg.norm(b - a) > 1e-9, "both points are at the same place in this view")
            u = (b - a) / np.linalg.norm(b - a)
        require(abs((b - a) @ u) > 1e-9, "the distance in this direction is zero")
        self._linear(key, v, a, b, u, place, tolerance)

    def _two_lines(self, key, v, a, b, place, tolerance) -> None:
        p, q = (np.array(a["a"]), np.array(a["b"])), (np.array(b["a"]), np.array(b["b"]))
        u, w = ((r[1] - r[0]) / np.linalg.norm(r[1] - r[0]) for r in (p, q))
        turn = u[0] * w[1] - u[1] * w[0]
        if abs(turn) < 1e-7:
            normal = np.array([-u[1], u[0]])
            foot = p[0] + normal * ((q[0] - p[0]) @ normal)
            require(abs((q[0] - p[0]) @ normal) > 1e-9, "both edges lie on one line")
            near = q[0] if np.linalg.norm(q[0] - foot) < np.linalg.norm(q[1] - foot) else q[1]
            self._linear(key, v, p[0], near, normal, place, tolerance)
            return
        d = q[0] - p[0]
        corner = p[0] + u * ((d[0] * w[1] - d[1] * w[0]) / turn)
        c = v.paper(corner)
        rays = [math.degrees(math.atan2(*(s * r)[::-1])) % 360 for r in (u, w) for s in (1, -1)]
        want = math.degrees(math.atan2(*(place - c)[::-1])) % 360
        rays.sort()
        k = next((i for i in range(4) if (want - rays[i]) % 360 < (rays[(i + 1) % 4] - rays[i]) % 360), 0)
        start, end = rays[k], rays[k] + (rays[(k + 1) % 4] - rays[k]) % 360
        value = end - start
        suffix, upper, lower = self._limits(tolerance, value, key)
        text = f"{plain(value, 2)}°{suffix}" + (f" {upper} {lower}" if upper or lower else "")
        marks.angle_dimension(self.sheet, c, start, end, place, text)
        self.values.append({"id": key, "value": value, "text": text, "unit": "°"})

    def _round(self, key, v, a, place, tolerance) -> None:
        full = a.get("full", True)
        value = a["r"] * (2 if full else 1)
        suffix, upper, lower = self._limits(tolerance, value, key)
        text = ("Ø" if full else "R") + plain(value) + suffix
        centre = v.paper(a["p"])
        way = place - centre
        length = float(np.linalg.norm(way))
        way = way / length if length > 1e-6 else np.array([1.0, 0])
        marks.leader(self.sheet, centre + way * a["r"] * v.scale, place, text, (upper, lower))
        self.values.append({"id": key, "value": value, "text": text, "unit": "mm"})

    def _tip(self, row: dict) -> tuple[View, np.ndarray, np.ndarray]:
        """Where a leader ends on its edge, nearest to its text."""
        v, a = self._anchor(row, row.get("on"))
        place = self._text_place(v, row)
        if a["kind"] == "circle":
            c = v.paper(a["p"])
            way = place - c
            return v, c + way / max(np.linalg.norm(way), 1e-9) * a["r"] * v.scale, place
        if a["kind"] == "line":
            p, q = v.paper(a["a"]), v.paper(a["b"])
            t = float(np.clip((place - p) @ (q - p) / ((q - p) @ (q - p)), 0.05, 0.95))
            return v, p + (q - p) * t, place
        return v, v.paper(a["p"]), place

    def _user_datum(self, row: dict) -> None:
        letter = str(row.get("letter", ""))
        require(len(letter) == 1 and letter.isalpha(), "one letter is needed")
        _, tip, place = self._tip(row)
        self.sheet.group = f"datum:{letter}"
        marks.datum_mark(self.sheet, tip, place, letter)

    def _user_frame(self, row: dict) -> None:
        _, tip, place = self._tip(row)
        self.sheet.group = f"frame:{row['id']}"
        marks.control_frame(self.sheet, tip, place, row)

    def _user_note(self, row: dict) -> None:
        text = str(row.get("text", ""))[:200]
        require(bool(text), "the note is empty")
        self.sheet.group = f"note:{row.get('id')}"
        if row.get("on"):
            _, tip, place = self._tip(row)
            marks.leader(self.sheet, tip, place, text)
        else:
            at = [number(q, "place", -3000, 3000) for q in row.get("place", (30, 30))]
            self.sheet.text(at, text, marks.TEXT, "start")

    def _check_tolerances(self) -> None:
        """Datums and tolerances must make sense on the faces that they name."""
        if self.subject.part is None:
            return
        frames = [{**r, "face": f} for r in self.row.get("frames") or [] if (f := self._face_of(r))]
        datums = {r["letter"]: f for r in self.row.get("datums") or [] if (f := self._face_of(r)) and r.get("letter")}
        if not frames and not datums:
            return
        from .design_rules import check_gdt

        keys = ("id", "kind", "value_mm", "face", "datums", "modifier")
        result = check_gdt(self.subject.part.document, datums, [{k: r[k] for k in keys if r.get(k)} for r in frames])
        for issue in result["issues"]:
            who = f"Tolerance {issue['tolerance']}" if "tolerance" in issue else f"Datum {issue['datum']}"
            self.warnings.append(f"{who}: {issue['issue']}")

    def _face_of(self, row: dict) -> str | None:
        """The face that the viewer sees as this line: a flat face from the side or a round one along its axis."""
        v = next((q for q in self.views if q.id == row.get("view")), None)
        if v is None or not isinstance(row.get("on"), dict):
            return None
        names = str(row["on"].get("edge", "")).split("|")
        for face in self.subject.part.scene["faces"]:
            if face["name"] not in names:
                continue
            if face["type"] == "PLANE" and abs(np.array(face["plane"]["normal"]) @ v.projection.eye) < 1e-6:
                return face["name"]
            if face["type"] == "CYLINDER" and abs(np.array(face["axis"]) @ v.projection.eye) > 1 - 1e-6:
                return face["name"]
        return None

    # -- frame, title block and parts list -------------------------------------------------------
    def _frame(self) -> None:
        s = self.sheet
        s.box(MARGIN_LEFT, MARGIN, self.width - MARGIN_LEFT - MARGIN, self.height - 2 * MARGIN, "frame")
        x0, y0 = self.width - MARGIN - TITLE_W, MARGIN
        s.box(x0, y0, TITLE_W, TITLE_H, "frame")
        t = self.row.get("title") or {}
        require(isinstance(t, dict), "The title block must be an object")
        part = self.subject.part
        mass = self.subject.parts_list["total_mass_kg"] if self.subject.parts_list else part.facts.get("mass_kg")
        cells = [
            (0, 28, 110, 14, "Title", t.get("title") or self.document.get("name") or "", 4.5),
            (110, 28, 70, 14, "Number", t.get("number", ""), 4.0),
            (0, 14, 60, 14, "Material", t.get("material", ""), 3.0),
            (60, 14, 50, 14, "General tolerance", t.get("general_tolerance", ""), 3.0),
            (110, 14, 35, 14, "Mass", f"{plain(mass, 4)} kg" if mass else "", 3.0),
            (145, 14, 35, 14, "Projection", "", 3.0),
            (0, 0, 32, 14, "Drawn", t.get("drawn_by", ""), 3.0),
            (32, 0, 32, 14, "Checked", t.get("checked_by", ""), 3.0),
            (64, 0, 26, 14, "Date", t.get("date", ""), 3.0),
            (90, 0, 20, 14, "Revision", t.get("revision", ""), 3.0),
            (110, 0, 25, 14, "Scale", scale_text(self.scale), 3.5),
            (135, 0, 20, 14, "Sheet", self.size_name, 3.5),
            (155, 0, 25, 14, "Unit", "mm", 3.5),
        ]
        for x, y, w, h, label, value, size in cells:
            s.box(x0 + x, y0 + y, w, h, "frame_thin")
            s.text((x0 + x + 1.5, y0 + y + h - 3.5), label, 1.9, "start", 0, "label")
            s.text((x0 + x + 1.5, y0 + y + 3), marks.fitted(value, w - 3, size), size, "start")
        self._projection_sign(x0 + 145 + 17.5, y0 + 14 + 5.5)

    def _projection_sign(self, x: float, y: float) -> None:
        """Cone and its end view in the order of the projection method."""
        cone, rings = (x - 6, x + 6) if not self.third else (x + 6, x - 6)
        s = self.sheet
        small, large = (-1, 1) if not self.third else (-1, 1)
        s.line(
            [
                (cone + 4 * small, y - 1.6),
                (cone + 4 * large, y - 3.2),
                (cone + 4 * large, y + 3.2),
                (cone + 4 * small, y + 1.6),
                (cone + 4 * small, y - 1.6),
            ],
            "dimension",
        )
        s.circle((rings, y), 3.2, "dimension")
        s.circle((rings, y), 1.6, "dimension")
        s.line([(x - 12, y), (x + 12, y)], "centre")

    def _parts(self) -> None:
        rows = self.subject.parts_list["rows"]
        if self.row.get("parts_list", True):
            lines = [["No.", "Part", "Quantity", "Mass, kg", "Total, kg"]]
            lines += [
                [
                    str(r["position"]),
                    r["name"],
                    str(r["quantity"]),
                    *("–" if r[k] is None else plain(r[k], 4) for k in ("mass_kg", "total_mass_kg")),
                ]
                for r in rows
            ]
            top = MARGIN + TITLE_H + self._list_height() - 2
            marks.table(self.sheet, self.width - MARGIN - TITLE_W, top, [14, 90, 22, 27, 27], lines, 6.0)
        if self.row.get("balloons", True):
            v = self._find("iso") or self.views[0]
            low, high = v.box
            middle = (low + high) / 2
            taken: list[np.ndarray] = []
            for r in rows:
                tip = v.paper(v.projection.flat(self.subject.centres[r["components"][0]]))
                way = tip - middle
                way = way / np.linalg.norm(way) if np.linalg.norm(way) > 1 else np.array([0.7, 0.7])
                reach = min(((high - middle) + 9) / np.maximum(np.abs(way), 1e-6))
                spot = middle + way * reach
                while any(np.linalg.norm(spot - q) < 9 for q in taken):
                    spot = spot + np.array([9.5, 0])
                taken.append(spot)
                u = (tip - spot) / np.linalg.norm(tip - spot)
                self.sheet.line([spot + u * 4, tip], "dimension")
                self.sheet.circle(tip, 0.6, "dimension")
                self.sheet.circle(spot, 4, "dimension")
                self.sheet.text(spot - np.array([0, 1.5]), str(r["position"]), 3)


def _wrapped(words: str) -> list[str]:
    """A long callout gets one line for each step."""
    if marks.text_width(words, marks.TEXT) <= 34:
        return [words]
    parts = words.split(", ")
    return [p + ("," if i < len(parts) - 1 else "") for i, p in enumerate(parts)]


def _bounds(shape: cq.Shape) -> tuple[np.ndarray, np.ndarray]:
    b = shape.BoundingBox()
    return np.array([b.xmin, b.ymin, b.zmin]), np.array([b.xmax, b.ymax, b.zmax])


def scale_text(scale: float) -> str:
    return f"{plain(scale)}:1" if scale > 1 else f"1:{plain(1 / scale)}"


def make_drawing(document: dict, drawing: dict | None = None, assembly: dict | None = None) -> dict[str, Any]:
    """All marks of the sheet in mm on paper, with anchors for new dimensions."""
    return Drawing(document, drawing or {}, assembly).draw()


def export_drawing(document: dict, format: str, drawing: dict | None = None, assembly: dict | None = None) -> dict:
    """The same sheet as a PDF or DXF file at true scale."""
    import base64

    from .drawing_export import to_dxf, to_pdf

    require(format in ("PDF", "DXF"), "Choose PDF or DXF")
    sheet = make_drawing(document, drawing, assembly)
    raw = to_pdf(sheet, str(document.get("name") or "Drawing")) if format == "PDF" else to_dxf(sheet)
    return {"base64": base64.b64encode(raw).decode(), "format": format, "warnings": sheet["warnings"]}
