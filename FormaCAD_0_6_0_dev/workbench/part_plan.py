"""A complete machining plan for a part, from its shape alone.

The part is read from several sides. The planner takes the side that shows most of it, then the sides that are
still needed, and writes the operations of each setup in the usual order. Every operation is a normal line of
the job, so the user can change all of it. ``plan_proof`` then removes the material and compares with the part.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .core import InputError, clean, digest, integer, number, require
from .cutting_data import CONE_ANGLES, MATERIALS, MILL_SIZES, SOURCE, ToolBox, material, spindle_of
from .part_features import Feature, face_key, named_faces, recognise, upright_seen
from .part_view import PartView, flat_region, polygons, quad_segs, turn_matrix, turned, up_turn, view_of
from .region_paths import clearing_lines

SIDES = ((0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))
TURN = "Setup turn"
DRILL_LIMIT = 20.0
FINISH = 0.3
FLOOR_FINISH = 0.2


@dataclass
class Side:
    """The part seen from one tool direction."""

    axis: tuple[float, float, float]
    view: PartView
    features: list[Feature]
    faces: set[str]


@dataclass
class Setup:
    """One clamping or one position of the rotary axes."""

    id: str
    side: Side
    stock: list[list[float]]
    first: bool
    flip: bool
    angles: dict | None = None
    lines: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _axis_word(axis) -> str:
    k = int(np.argmax(np.abs(axis)))
    if abs(axis[k]) < 1 - 1e-6:
        return "tilted"
    return {
        "+x": "from the right",
        "-x": "from the left",
        "+y": "from the back",
        "-y": "from the front",
        "+z": "from above",
        "-z": "from below",
    }[("+" if axis[k] > 0 else "-") + "xyz"[k]]


def read_side(part: dict, axis) -> Side:
    """Features and reachable faces from one direction."""
    view = view_of(turned(part, tuple(axis)))
    features = recognise(view)
    faces = {k for f in features for k in f.faces} | upright_seen(view)
    return Side(tuple(float(v) for v in axis), view, features, faces)


def _normals(view: PartView, missing: set[str]) -> list[tuple]:
    """Directions that could reach the missing faces: their normals and the axes of round holes."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    out: list[tuple] = []
    for row in named_faces(view):
        if row.key not in missing:
            continue
        if row.kind == "PLANE":
            found = [np.array(row.face.normalAt().toTuple())]
        elif row.kind in ("CYLINDER", "CONE"):
            s = BRepAdaptor_Surface(row.face.wrapped)
            d = (s.Cylinder() if row.kind == "CYLINDER" else s.Cone()).Axis().Direction()
            found = [np.array([d.X(), d.Y(), d.Z()]) * k for k in (1, -1)]
        else:
            found = []
        for n in found:
            n = np.where(np.abs(n) < 1e-9, 0, n)
            if not any(np.allclose(n, o, atol=1e-6) for o in out):
                out.append(tuple(float(v) for v in n))
    return out


def choose_sides(part: dict, main: tuple | None, limit: int, tick: Callable[[], None]) -> tuple[list[Side], set[str]]:
    """The main side and the further sides that are needed, best first; also the faces no side reaches."""
    base = view_of(part)
    every = {r.key for r in named_faces(base)}
    sides = {a: read_side(part, a) for a in SIDES[:2]}
    tick()
    if len(sides[SIDES[0]].faces | sides[SIDES[1]].faces) < len(every) - 0.5:
        extra = _normals(base, every - sides[SIDES[0]].faces - sides[SIDES[1]].faces)
        for a in extra[:12]:
            if a not in sides:
                sides[a] = read_side(part, a)
                tick()
    if main is not None and main not in sides:
        sides[main] = read_side(part, main)
    # a blank is clamped on a flat side, so the first direction is one of the six main ones
    first = main or max((a for a in sides if a in SIDES), key=lambda a: (round(_worth(sides[a]), 3), a == SIDES[0]))
    chosen, done = [sides[first]], set(sides[first].faces)
    while len(chosen) < limit:
        rest = {a: len(s.faces - done) for a, s in sides.items()}
        best = max(rest, key=lambda a: (rest[a], _worth(sides[a])))
        if rest[best] == 0:
            break
        chosen.append(sides[best])
        done |= sides[best].faces
    return chosen, every - done


def _worth(side: Side) -> float:
    """Number of reachable faces; each feature that is not only the outer shape counts too."""
    return len(side.faces) + 0.5 * sum(f.kind not in ("outline", "top") for f in side.features)


# ---- operations of one setup ----------------------------------------------------------------------


class Writer:
    """Writes the lines of one setup with tools that fit."""

    def __init__(self, setup: Setup, box: ToolBox, done: set[str], cap: float):
        self.setup, self.box, self.done, self.cap = setup, box, done, cap
        self.view = setup.side.view
        self.rough_size: float | None = None

    def add(self, strategy: str, name: str, tool: dict, why: str, **values) -> None:
        self.setup.lines.append(
            {
                "id": f"{self.setup.id}-{len(self.setup.lines) + 1}",
                "name": name,
                "strategy": strategy,
                "tool": tool["id"],
                "why": why,
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in values.items()},
            }
        )

    def new(self, kind: str | tuple[str, ...]) -> list[Feature]:
        """Features of a kind with at least one face that no earlier setup has finished."""
        kinds = (kind,) if isinstance(kind, str) else kind
        return [f for f in self.setup.side.features if f.kind in kinds and set(f.faces) - self.done]

    # tools

    def _covered(self, region, z: float, diameter: float) -> float:
        """Share of a floor that a cutter can sweep without touching the walls."""
        keep = self.view.shadow(z + 1e-4)
        r = diameter / 2
        room = region.buffer(r * 0.999).difference(keep.buffer(r - 1e-3, quad_segs=32))
        return region.intersection(room.buffer(r, quad_segs=32)).area / region.area

    def _clean(self, region, z: float, diameter: float) -> bool:
        """True when a mill leaves no corner behind."""
        keep, r = self.view.shadow(z + 1e-4), diameter / 2
        room = region.buffer(r * 0.999).difference(keep.buffer(r - 4e-3, quad_segs=64))
        return region.difference(room.buffer(r + 0.01, quad_segs=64)).area < 0.004 * diameter**2

    def floor_tool(self, region, z: float, depth: float, limit: float) -> float | None:
        """Largest standard mill that reaches almost the whole floor and is long enough for the walls."""
        for d in reversed(MILL_SIZES):
            if d <= limit and depth <= 5 * d + 2 and self._covered(region, z, d) > 0.97:
                return float(d)
        return None

    def small_tool(self, region, z: float, depth: float, limit: float) -> float | None:
        """Largest mill below ``limit`` that cleans the corners; for sharp corners a thin one that is still stiff."""
        fits = [d for d in MILL_SIZES if d < limit and depth <= 5 * d + 2]
        for d in reversed(fits):
            if self._clean(region, z, d):
                return float(d)
        stiff = [d for d in fits if d >= max(2.0, depth / 4)]
        return float(stiff[0]) if stiff else None

    # groups of lines

    def roughing(self) -> None:
        view, stock = self.view, self.setup.stock
        size = min(stock[1][0] - stock[0][0], stock[1][1] - stock[0][1])
        depth = view.high - view.low
        limit = min(self.cap, max(3.0, size / 4))
        fits = [d for d in MILL_SIZES if d <= limit and depth <= 5 * d + 2]
        require(bool(fits), "The part is too deep for the standard end mills of this size; clamp it on another side")
        d = float(fits[-1])
        self.rough_size = d
        curved = any(f.kind == "surface" for f in self.setup.side.features)
        self.add(
            "rough",
            "Rough the part",
            self.box.mill(d, depth),
            "Largest mill that suits the blank",
            stepdown=min(d / 2, 6.0) if not curved else min(d / 6, 2.0),
            stepover=round(d * 0.45, 2),
            allowance=FINISH,
            floor_allowance=FLOOR_FINISH,
            depth=view.low,
        )

    def base_face(self) -> None:
        """Mill the holding stock off and finish the lower side."""
        tops = [f for f in self.setup.side.features if f.kind == "top"]
        if not tops:
            return
        size = min(self.setup.stock[1][0] - self.setup.stock[0][0], self.setup.stock[1][1] - self.setup.stock[0][1])
        d = float([m for m in MILL_SIZES if m <= min(self.cap, max(3.0, size / 3))][-1])
        faces = [k for f in tops for k in f.faces]
        top = self.setup.stock[1][2]
        self.add(
            "floor",
            "Remove the holding stock",
            self.box.mill(d, 1),
            "The part was held here in the first setup",
            faces=faces,
            whole=True,
            top=top,
            stepdown=round(d / 4, 2),
            stepover=round(d * 0.45, 2),
            floor_allowance=min(FLOOR_FINISH, (top - self.view.high) / 2),
        )
        self.add(
            "floor",
            "Finish the lower side",
            self.box.mill(d, 1),
            "One light cut over the whole face",
            faces=faces,
            whole=True,
            top=self.view.high + FLOOR_FINISH,
            stepdown=1.0,
            stepover=round(d * 0.4, 2),
        )

    def level_faces(self) -> None:
        """Finish top faces, steps, pockets and slots, from high to low."""
        for f in sorted(self.new(("top", "level", "step", "pocket", "slot")), key=lambda f: -f.bottom):
            region = unary_union([flat_region(q) for k in f.faces for q in face_key(self.view, k)])
            depth = f.top - f.bottom
            limit = self.rough_size or self.cap
            d = self.floor_tool(region, f.bottom, depth, limit)
            if d is None:
                self.setup.notes.append(f"{f.name} at height {f.bottom:g}: no standard mill fits")
                continue
            cleared = (
                self.rough_size is not None
                and self._covered(region, f.bottom, self.rough_size + 2 * FINISH + 0.1) > 0.97
            )
            closed = f.data.get("closed", 0)
            values = {"faces": f.faces, "stepover": round(d * 0.45, 2)}
            word = f"{f.name} {f.data['length_mm']:.0f} × {f.data['width_mm']:.0f}"
            if cleared or f.kind == "top":
                high = f.bottom + FLOOR_FINISH if self.rough_size else self.setup.stock[1][2]
                self.add(
                    "floor",
                    f"Finish {word}",
                    self.box.mill(d, depth),
                    "Floor and walls to size",
                    top=max(high, f.bottom + 0.01),
                    stepdown=d / 2,
                    **values,
                )
            else:
                high = max(f.top, self._stock_over(f))
                tight = f.data["width_mm"] < d + 2 * FINISH + 0.1
                if not tight and high - f.bottom > d / 4:
                    self.add(
                        "floor",
                        f"Rough {word}",
                        self.box.mill(d, depth),
                        "Too narrow for the roughing mill" if self.rough_size else "First cut in this setup",
                        top=high,
                        stepdown=round(d / 4 if closed > 0.8 else d / 2, 2),
                        allowance=FINISH / 2,
                        floor_allowance=FLOOR_FINISH / 2,
                        **values,
                    )
                    high = f.bottom + FLOOR_FINISH / 2
                self.add(
                    "floor",
                    f"Finish {word}",
                    self.box.mill(d, depth),
                    "The mill is as wide as the slot" if tight else "Floor and walls to size",
                    top=high,
                    stepdown=round(d / 4, 2),
                    **values,
                )
            self._corners(f, region, d, {"faces": f.faces}, word)

    def _stock_over(self, f: Feature) -> float:
        return self.setup.stock[1][2] if self.rough_size is None else f.top

    def _corners(self, f: Feature, region, d: float, where: dict, word: str) -> None:
        """A second, smaller mill where the first one leaves the corners round."""
        depth = f.top - f.bottom
        if depth <= 0 or self._clean(region, f.bottom, d):
            return
        small = self.small_tool(region, f.bottom, depth, d)
        if small is None:
            self.setup.notes.append(f"{word}: the corners stay round with radius {d / 2:g} mm")
            return
        sharp = not self._clean(region, f.bottom, small)
        why = (
            f"Sharp corners cannot be milled; radius {small / 2:g} mm stays"
            if sharp
            else "The larger mill does not fit into the corners"
        )
        self.add(
            "corners",
            f"Corners of {word}",
            self.box.mill(small, depth),
            why,
            after_diameter_mm=d,
            top=f.top,
            stepdown=round(small / 2, 2),
            stepover=round(small * 0.4, 2),
            **where,
        )

    def windows(self) -> None:
        for f in self.new("window"):
            region = Polygon(f.data["ring"])
            spot = region.representative_point()
            depth = f.top - self.view.low + self._below()
            d = self.floor_tool(region, self.view.low, depth, self.rough_size or self.cap)
            if d is None:
                self.setup.notes.append("An opening is too narrow for the standard mills")
                continue
            cleared = (
                self.rough_size is not None
                and self._covered(region, self.view.low, self.rough_size + 2 * FINISH + 0.1) > 0.97
            )
            word = f"Opening {f.data['length_mm']:.0f} × {f.data['width_mm']:.0f}"
            where = {"at": [round(spot.x, 4), round(spot.y, 4)], "depth": self.view.low - self._below()}
            if not cleared:
                self.add(
                    "window",
                    f"Rough {word}",
                    self.box.mill(d, depth),
                    "Too narrow for the roughing mill",
                    top=f.top,
                    stepdown=round(d / 4, 2),
                    stepover=round(d * 0.45, 2),
                    allowance=FINISH / 2,
                    **where,
                )
            tool = self.box.mill(d, depth)
            self.add(
                "window",
                f"Finish {word}",
                tool,
                "Walls to size",
                top=f.top,
                stepdown=round(min(depth, tool["flute_mm"]), 2),
                walls_only=True,
                **where,
            )
            g = Feature("window", f.faces, f.top, self.view.low, f.data)
            self._corners(g, region, d, where, word)

    def _below(self) -> float:
        """How far a cutter may go below the part: only into holding stock."""
        return min(0.3, max(self.view.low - self.setup.stock[0][2] - 0.2, 0.0))

    def outer_shape(self) -> None:
        if not self.new("outline") or not self.setup.first:
            return
        depth = self.view.high - self.view.low + self._below()
        shape = unary_union([Polygon(p.exterior) for p in polygons(self.view.shadow(self.view.low))])
        limit = self.rough_size or self.cap
        fits = [d for d in MILL_SIZES if d <= limit and depth <= 5 * d + 2]
        lost = lambda d: (
            shape.buffer(d / 2, quad_segs=quad_segs(d / 2)).buffer(-d / 2, quad_segs=quad_segs(d / 2)).area - shape.area
        )
        good = [d for d in fits if lost(d) < 0.02 * d]
        d = float(good[-1] if good else fits[0] if lost(fits[0]) < 0.5 * lost(fits[-1]) else fits[-1])
        tool = self.box.mill(d, depth)
        why = "Climb cut around the part" if good else f"Inside corners keep radius {d / 2:g} mm"
        self.add(
            "outline",
            "Finish the outer shape",
            tool,
            why,
            depth=self.view.low - self._below(),
            top=self.view.high,
            stepdown=round(min(depth, tool["flute_mm"]), 2),
        )

    def drilling(self) -> None:
        groups: dict[tuple, list[Feature]] = defaultdict(list)
        for f in _joined(self.new(("through_hole", "blind_hole", "counterbore", "countersink"))):
            steps = tuple(
                (
                    round(s["diameter_mm"], 3),
                    round(s["upper_diameter_mm"], 3),
                    round(s["top"], 3),
                    round(s["bottom"], 3),
                )
                for s in f.data["steps"]
            )
            groups[(f.kind, steps, f.data["through"], f.data["tip"], round(f.bottom, 3))].append(f)
        for rows in groups.values():
            try:
                self._hole_group(rows)
            except InputError as exc:
                self.setup.notes.append(f"{rows[0].name} ⌀ {rows[0].data['diameter_mm']:g}: {exc}")

    def _hole_group(self, rows: list[Feature]) -> None:
        f = rows[0]
        steps, size = f.data["steps"], round(f.data["diameter_mm"], 4)
        at = [[round(v, 4) for v in q.data["at"]] for q in rows]
        count = f"{len(rows)} × " if len(rows) > 1 else ""
        straight = [s for s in steps if abs(s["diameter_mm"] - s["upper_diameter_mm"]) < 1e-6]
        top = steps[0]["top"]
        core = min(straight or steps, key=lambda s: s["diameter_mm"])
        depth = top - core["bottom"]
        clear_top = max(top, self._stock_over(f)) if self.rough_size is None else top + FLOOR_FINISH
        drilled = size <= DRILL_LIMIT and abs(size * 10 - round(size * 10)) < 0.011 and size >= 0.5
        if drilled:
            flat = not f.data["through"] and not f.data["tip"]
            self.add(
                "hole",
                f"Drill {count}⌀ {size:g}",
                self.box.drill(size, depth),
                "Through the part"
                if f.data["through"]
                else "The point stops on the floor"
                if flat
                else "Full depth, then the point",
                holes=at,
                top=clear_top,
                depth=self._drill_depth(core["bottom"], size, flat),
                through=f.data["through"],
                peck=round(3 * size, 2),
            )
            if flat and not f.data["thread"]:
                self._flat_floor(at, size, core["bottom"], depth, count)
        else:
            bottom = core["bottom"] - (self._below() if f.data["through"] else 0)
            try:
                self._mill_round(
                    at, size, clear_top, bottom, depth, f"Mill {count}⌀ {size:g}", "No standard drill for this diameter"
                )
            except InputError:
                self._nearest_drill(f, at, size, clear_top, core["bottom"], depth, count)
        for s in straight:
            if s["diameter_mm"] > size + 1e-6:
                self._mill_round(
                    at,
                    s["diameter_mm"],
                    clear_top,
                    s["bottom"],
                    top - s["bottom"],
                    f"Counterbore {count}⌀ {s['diameter_mm']:g}",
                    "Flat floor for the screw head",
                )
        for s in steps:
            if s not in straight:
                self._sink(at, s, count)
        self._thread(f, at, count, core)

    def _nearest_drill(
        self, f: Feature, at: list, size: float, top: float, bottom: float, depth: float, count: str
    ) -> None:
        """The next smaller standard drill, when neither a drill nor a mill fits exactly."""
        near = math.floor(size * 10 + 1e-6) / 10
        require(0.5 <= near <= DRILL_LIMIT, "no standard drill or mill fits")
        self.add(
            "hole",
            f"Drill {count}⌀ {near:g}",
            self.box.drill(near, depth),
            f"Next smaller drill; the model shows ⌀ {size:g}",
            holes=at,
            top=top,
            depth=self._drill_depth(bottom, near, not f.data["through"] and not f.data["tip"]),
            through=f.data["through"],
            peck=round(3 * near, 2),
        )
        self.setup.notes.append(
            f"⌀ {size:g} is no standard size: the hole stays {size - near:.2f} mm smaller, ream it or use a special drill"
        )

    @staticmethod
    def _drill_depth(bottom: float, size: float, flat: bool) -> float:
        """Depth of the full diameter. On a flat floor the point of 140 degrees ends at the floor."""
        return bottom + (size / 2 / math.tan(math.radians(70)) if flat else 0.0)

    def _flat_floor(self, at: list, size: float, bottom: float, depth: float, count: str) -> None:
        sizes = [d for d in MILL_SIZES if 0.5 * size <= d < size - 0.05 and depth <= 5 * d + 2]
        if sizes:
            point = size / 2 / math.tan(math.radians(70))
            self.add(
                "bore",
                f"Flatten {count}⌀ {size:g}",
                self.box.mill(float(sizes[-1]), depth),
                "The part has a flat floor here",
                holes=at,
                diameter_mm=size,
                top=bottom + point,
                depth=bottom,
                stepdown=round(sizes[-1] / 8, 2),
            )
        else:
            self.setup.notes.append(f"⌀ {size:g}: the cone of the drill stays on the floor")

    def _mill_round(self, at: list, size: float, top: float, bottom: float, depth: float, name: str, why: str) -> None:
        limit = min(self.cap, self.rough_size or self.cap)
        sizes = [d for d in MILL_SIZES if d < 0.85 * size and d <= limit and depth <= 5 * d + 2]
        require(bool(sizes), "no standard mill is thin and long enough")
        d = float(sizes[-1])
        self.add(
            "bore",
            name,
            self.box.mill(d, depth),
            why,
            holes=at,
            diameter_mm=round(size, 4),
            top=top,
            depth=bottom,
            stepdown=round(d / 5, 2),
            stepover=round(d * 0.45, 2),
        )

    def _sink(self, at: list, s: dict, count: str) -> None:
        low, high = s["diameter_mm"] / 2, s["upper_diameter_mm"] / 2
        height = s["top"] - s["bottom"]
        angle = 2 * math.degrees(math.atan2(high - low, height))
        standard = next((a for a in CONE_ANGLES if abs(a - angle) < 0.6), None)
        require(standard is not None, f"no standard countersink has {angle:.0f} degrees")
        tool = self.box.cone(standard, 2 * high + 0.2)
        tip = s["bottom"] - (low - tool["tip_diameter_mm"] / 2) / math.tan(math.radians(standard / 2))
        self.add(
            "hole",
            f"Countersink {count}⌀ {2 * high:g}",
            tool,
            f"Cone of {standard} degrees",
            holes=at,
            top=s["top"],
            depth=tip,
            cycle="sink",
            peck=1000.0,
        )

    def _thread(self, f: Feature, at: list, count: str, core: dict) -> None:
        thread = f.data["thread"]
        if not thread:
            return
        depth = core["bottom"] + (0 if f.data["through"] else 2 * thread["pitch_mm"])
        nominal = float(thread["size"][1:])
        length = core["top"] - depth
        if length < nominal * 0.5:
            return
        tool = self.box.tap(thread["size"], nominal, thread["pitch_mm"], steps_depth(f))
        self.add(
            "hole",
            f"Tap {count}{thread['size']}",
            tool,
            "The diameter is the core hole of this thread"
            if thread["sure"]
            else "The diameter fits a core hole and a clearance hole; switch on if it is a thread",
            holes=at,
            top=core["top"],
            depth=depth,
            cycle="tap",
            pitch_mm=thread["pitch_mm"],
            enabled=bool(thread["sure"]),
        )

    def curved(self) -> None:
        for f in self.new("surface"):
            depth = f.top - f.bottom
            limit = min(self.cap, 2 * (f.data["smallest_radius_mm"] or 1e9) * 0.98)
            fits = [d for d in MILL_SIZES if d <= limit and depth <= 5 * d + 2 and d >= 2]
            if not fits:
                self.setup.notes.append("A hollow surface is too small for the standard ball mills")
                continue
            d = float(min(fits[-1], 10.0))
            # a scallop of 0.01 mm between two lines on flat ground
            step = round(math.sqrt(8 * d / 2 * 0.01), 2)
            self.add(
                "surface",
                "Finish the free surfaces",
                self.box.mill(d, depth, "ball_end"),
                "Scallop height about 0.01 mm",
                faces=[k for k in f.faces if k not in self.done],
                stepover=step,
                direction="x",
            )

    def edges(self) -> None:
        for f in self.new("chamfer"):
            angle = 2 * f.data["angle_deg"]
            standard = next((a for a in CONE_ANGLES if abs(a - angle) < 1.0), None)
            if standard is None:
                self.setup.notes.append(f"No standard chamfer mill has {angle:.0f} degrees")
                continue
            under = 0.5
            width = 2 * (f.top - f.bottom + under + 0.3) * math.tan(math.radians(standard / 2)) + 0.4
            self.add(
                "chamfer",
                f"Chamfer {f.data['width_mm']:.1f} mm",
                self.box.cone(standard, width),
                "All equal edges in one line",
                faces=f.faces,
                below_edge=under,
            )


def _joined(rows: list[Feature]) -> list[Feature]:
    """Equal plain holes on one axis, as in the two arms of a fork, are drilled in one stroke."""
    out: list[Feature] = []
    for f in sorted(rows, key=lambda f: -f.top):
        plain = len(f.data["steps"]) == 1
        above = next(
            (
                o
                for o in out
                if plain
                and len(o.data["steps"]) == 1
                and o.data["through"]
                and math.dist(o.data["at"], f.data["at"]) < 1e-3
                and abs(o.data["diameter_mm"] - f.data["diameter_mm"]) < 1e-6
            ),
            None,
        )
        if above is None:
            out.append(f)
            continue
        step = {**f.data["steps"][0], "top": above.top}
        out[out.index(above)] = Feature(f.kind, above.faces + f.faces, above.top, f.bottom, {**f.data, "steps": [step]})
    return out


def steps_depth(f: Feature) -> float:
    return f.data["steps"][0]["top"] - f.data["steps"][-1]["bottom"]


def write_setup(setup: Setup, box: ToolBox, done: set[str], cap: float) -> None:
    w = Writer(setup, box, done, cap)
    if setup.first:
        w.roughing()
    elif setup.flip:
        w.base_face()
        done.update(k for f in setup.side.features if f.kind == "top" for k in f.faces)
    w.level_faces()
    w.windows()
    w.outer_shape()
    w.drilling()
    w.curved()
    w.edges()


# ---- the job ---------------------------------------------------------------------------------------------


def _blank(view: PartView, margin: float, top: float, grip: float) -> list[list[float]]:
    lo, hi = view.box_low, view.box_high
    rnd = lambda v: round(float(v), 4)
    return [
        [rnd(lo[0] - margin), rnd(lo[1] - margin), rnd(view.low - grip)],
        [rnd(hi[0] + margin), rnd(hi[1] + margin), rnd(view.high + top)],
    ]


def _turn_feature(axis) -> dict | None:
    turn, angle = up_turn(np.array(axis, float))
    return None if angle == 0 else {"id": TURN, "op": "rotate", "axis": turn.tolist(), "angle": angle}


def _setup_name(k: int, setup: Setup) -> str:
    word = _axis_word(setup.side.axis)
    if setup.angles is not None:
        return f"Setup {k}, {word}, {' '.join(f'{a} {v:.4g}°' for a, v in setup.angles.items())}"
    return f"Setup {k}, {word}"


def plan_part(
    part: dict,
    material_key: str = "aluminium",
    margin_mm: float = 2.0,
    top_mm: float = 1.0,
    grip_mm: float = 6.0,
    main_direction: list | None = None,
    largest_tool_mm: float = 16.0,
    spindle: dict | None = None,
    max_setups: int = 6,
    machine_model: dict | None = None,
    tick: Callable[[], None] = lambda: None,
) -> dict:
    """Setups, tools and operations for a whole part. Every value can be changed afterwards."""
    require(isinstance(part, dict) and part.get("features"), "A part with features is needed")
    m, limits = material(material_key), spindle_of(spindle)
    margin, top = number(margin_mm, "side allowance", 0, 100), number(top_mm, "top allowance", 0, 100)
    grip = number(grip_mm, "holding stock", 0, 100)
    require(grip == 0 or grip >= 1, "Holding stock must be 0 or at least 1 mm")
    cap = number(largest_tool_mm, "largest end mill", 1, 20)
    main = None
    if main_direction is not None:
        n = np.array(main_direction, float)
        require(
            n.shape == (3,) and np.isfinite(n).all() and np.linalg.norm(n) > 1e-6,
            "The main direction needs three numbers",
        )
        main = tuple(float(v) for v in n / np.linalg.norm(n))
    part = {**part, "features": [f for f in part["features"] if f.get("id") != TURN]}
    solids = len(view_of(part).shape.Solids())
    require(solids == 1, f"The plan needs one solid body; this part has {solids}")
    count = integer(max_setups, "number of setups", 1, 8)
    sides, missing = choose_sides(part, main, count, tick)
    first = sides[0]
    below = tuple(-v for v in first.axis)
    if grip > 0 and not any(np.allclose(s.axis, below, atol=1e-6) for s in sides[1:]):
        sides.insert(1, read_side(part, below))
        missing -= sides[1].faces
    turned_sides = _rotary_sides(machine_model, first.axis, sides[1:])
    flips = lambda s: np.allclose(s.axis, below, atol=1e-6)
    # positions of the rotary axes come before the part is clamped again
    sides[1:] = sorted(sides[1:], key=lambda s: (s.axis not in turned_sides, not flips(s)))
    box = ToolBox(m, limits)
    blank = _blank(first.view, margin, top, grip)
    setups, done = [], set()
    for k, side in enumerate(sides):
        flip = k > 0 and np.allclose(side.axis, below, atol=1e-6)
        stock = blank if k == 0 else _blank(side.view, margin if flip and grip else 0.0, grip if flip else 0.0, 0.0)
        setup = Setup(f"s{k + 1}", side, stock, k == 0, flip and grip > 0, angles=turned_sides.get(side.axis))
        write_setup(setup, box, done, cap)
        done |= side.faces
        if setup.lines or k == 0:
            setups.append(setup)
        tick()
    if grip == 0:
        # without holding stock the lower side is a face of the blank
        missing -= {
            r.key
            for r in named_faces(first.view)
            if r.kind == "PLANE" and r.face.normalAt().z < -1 + 1e-9 and r.low <= first.view.low + 1e-6
        }
    job = _job(part, setups, box, m, material_key, limits, blank, missing)
    return clean({**job, **({"machine_model": machine_model} if machine_model else {})})


def _rotary_sides(machine_model: dict | None, first: tuple, sides: list[Side]) -> dict[tuple, dict]:
    """Directions that the rotary axes reach without clamping again, with their angles."""
    if not machine_model:
        return {}
    from .machine_model import Machine

    machine, out = Machine.read(machine_model), {}
    for s in sides:
        direction = turn_matrix(first) @ np.array(s.axis)
        found = machine.angles(direction) if machine.axes else None
        # below the horizon the spindle would meet the table
        if found is not None and direction[2] > -0.2:
            out[s.axis] = dict(zip(machine.axes, found))
    return out


def _job(
    part: dict, setups: list[Setup], box: ToolBox, m, key: str, limits: dict, blank: list, missing: set[str]
) -> dict:
    rows = []
    for k, s in enumerate(setups):
        (x0, y0, z0), (x1, y1, z1) = s.stock
        rows.append(
            {
                "id": s.id,
                "name": _setup_name(k + 1, s),
                "kind": "rotary" if s.angles is not None else "clamp",
                "angles": s.angles,
                "axis": list(s.side.axis),
                "turn": _turn_feature(s.side.axis),
                "stock": s.stock,
                "safe_z": round(z1 + 10, 3),
                "machine": [[x0 - 250, y0 - 250, z0 - 150], [x1 + 250, y1 + 250, z1 + 350]],
                "fixtures": [],
                "operations": s.lines,
                "notes": s.notes,
                "features": [f.row() for f in s.side.features],
            }
        )
    first = rows[0]
    return {
        "name": part.get("name", "part"),
        "part": turned_part(part, first["turn"]),
        "source_model_sha256": digest(part),
        "material": key,
        "material_name": m.name,
        "spindle": limits,
        "blank": blank,
        "rapid": 8000,
        "post": {"arcs": True},
        "tools": box.rows,
        "setups": rows,
        "setup": first["id"],
        "faces_not_reached": sorted(missing),
        "values_source": SOURCE,
        **{k: first[k] for k in ("stock", "safe_z", "machine", "fixtures", "operations")},
    }


def turned_part(part: dict, turn: dict | None) -> dict:
    base = [f for f in part["features"] if f.get("id") != TURN]
    return {**part, "features": [*base, turn] if turn else base}


SETUP_KEYS = ("stock", "safe_z", "machine", "fixtures", "operations")


def setup_jobs(job: dict) -> list[dict]:
    """One normal job for each setup. The open setup takes its lines from the job itself."""
    rows = job.get("setups")
    if not rows:
        return [job]
    require(isinstance(rows, list) and 1 <= len(rows) <= 12, "Setup count")
    require(len({r["id"] for r in rows}) == len(rows), "Two setups have the same number")
    require(any(r["id"] == job.get("setup") for r in rows), "The open setup is not in the list")
    shared = {k: v for k, v in job.items() if k not in ("setups", *SETUP_KEYS, "part")}
    out = []
    for r in rows:
        source = job if r["id"] == job["setup"] else r
        values = {k: source.get(k, [] if k == "fixtures" else None) for k in SETUP_KEYS}
        out.append(
            {
                **shared,
                "setup": r["id"],
                "setup_name": r["name"],
                "setup_kind": r.get("kind", "clamp"),
                "axis": r["axis"],
                "part": turned_part(job["part"], r.get("turn")),
                **values,
            }
        )
    return out


__all__ = ["MATERIALS", "clearing_lines", "plan_part", "setup_jobs", "turn_matrix"]
