"""Learned estimate of cutting time and force for roughing, to rank thousands of choices before the full planner.

The core estimate is a formula: the length of one planned level, scaled to all levels and settings, and chip load times specific force. The learned model
corrects it. Both are measured on parts and settings that were never used for training. The best choices are then
planned in full, and only those results are shown as time and force.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from shapely.ops import unary_union

from .core import InputError, clean, integer, number, require
from .cutting_choice import cutting_values
from .cutting_data import MATERIALS, ToolBox, material, spindle_of
from .part_view import PartView, view_of
from .program import Path, Tool
from .region_paths import Cutter, Mover, clearing_lines, levels_between, rectangle, region_path, run_level
from .tree_model import TreeModel

SHAPE = ("blank_area", "height", "volume", "outer_length", "level_count", "mean_wall", "part_share", "narrow", "aspect")
SETTINGS = ("diameter", "depth_share", "width_share", "feed", "plunge_share", "rapid", "safe_gap", "levels", "log_core")
TIME_MODEL, FORCE_MODEL = "rough_time_model", "rough_force_model"
CLEARLY_BETTER = 0.8


def shape_values(view: PartView, stock: list) -> dict[str, float]:
    """Facts of part and blank that decide how long roughing takes."""
    (x0, y0, z0), (x1, y1, z1) = stock
    area, height = (x1 - x0) * (y1 - y0), z1 - view.low
    marks = np.linspace(view.low + 1e-3, view.high - 1e-3, 6)
    shadows = [view.shadow(float(z)) for z in marks]
    walls = [s.length for s in shadows]
    small = float(np.mean([s.buffer(5).buffer(-5).area - s.area for s in shadows])) / area
    return {
        "blank_area": area,
        "height": height,
        "volume": area * (z1 - z0) - view.shape.Volume() - area * (view.low - z0),
        "outer_length": 2 * (x1 - x0 + y1 - y0),
        "level_count": float(len(view.floors())),
        "mean_wall": float(np.mean(walls)),
        "part_share": float(np.mean([s.area for s in shadows])) / area,
        "narrow": small,
        "aspect": (x1 - x0) / (y1 - y0),
    }


class SampledLevels:
    """Roughing time without a full plan: one level of the planner in each band of height, scaled to the settings."""

    WALL, FLOOR = 0.3, 0.2  # what roughing leaves
    SAMPLE, DEEP = 0.3, 0.5  # step over and depth of the sample level, as shares of the diameter

    def __init__(self, view: PartView, stock: list):
        (x0, y0, _), (x1, y1, z1) = stock
        self.view, self.blank, self.top = view, rectangle(x0, y0, x1, y1), z1
        self.floors = sorted({float(z) for z in view.floors()})
        marks = sorted({view.low, *self.floors, z1})
        # a high band may hold sloped walls, so it is cut into pieces
        self.edges = np.unique(
            np.concatenate(
                [
                    np.linspace(p, q, 1 + max(1, min(4, int(5 * (q - p) / (z1 - view.low)))))
                    for p, q in zip(marks, marks[1:])
                ]
            )
        )
        self._known: dict[float, np.ndarray] = {}

    def bands(self, d: float) -> np.ndarray:
        """Lengths on cutting level, along the wall, down beside the blank, on ramps, in rapid; and strokes. By band."""
        if d not in self._known:
            self._known[d] = np.array(
                [self._sample(d, (low + high) / 2) for low, high in zip(self.edges, self.edges[1:])]
            )
        return self._known[d]

    def _sample(self, d: float, z: float) -> tuple[float, ...]:
        """One level of the real planner with one step over; its lengths are then scaled."""
        r, keep = d / 2, self.view.shadow(z)
        material = self.blank.difference(keep.buffer(self.WALL, quad_segs=32))
        reach = unary_union(
            [material.buffer(-0.98 * r).buffer(0.98 * r), material.intersection(self.blank.boundary.buffer(d))]
        )
        if reach.area < 1e-6:
            return (0.0,) * 6
        path = Path((*self.blank.bounds[:2], 0.0))
        mover = Mover(path, Cutter(r, 10 * d, 3.0, 2.0, 1.0, 0.0, 0.0))
        lines = [q for q in clearing_lines(reach, keep, r, self.WALL, self.SAMPLE * d) if q.length > r]
        run_level(mover, lines, -self.DEEP * d, 0.0, self.blank, keep, self.WALL)
        ends = np.array([path.start, *(m[1] for m in path.moves)])
        size, feed = np.linalg.norm(np.diff(ends, axis=0), axis=1), np.array([m[2] for m in path.moves])
        first = keep.buffer(r + self.WALL).boundary.intersection(reach.buffer(r)).length
        falls = np.diff(ends[:, 2]) < -1e-9
        beside, strokes = size[(feed == 3) & falls].sum(), ((feed == 1) & falls).sum()
        return size[(feed == 3) & ~falls].sum(), first, beside, size[feed == 2].sum(), size[feed == 1].sum(), strokes

    def minutes(self, s: dict) -> float:
        bands = self.bands(s["d"])
        stops = [z + self.FLOOR for z in self.floors]
        total, above = 0.0, self.top
        more = self.SAMPLE * s["d"] / s["ae"]
        for z in levels_between(self.top, self.view.low, s["ap"], stops):
            k = min(max(int(np.searchsorted(self.edges, z - self.FLOOR + 1e-4, side="right")) - 1, 0), len(bands) - 1)
            cut, first, beside, plunge, rapid, strokes = bands[k]
            deep = (above - z + 1) / (self.DEEP * s["d"] + 1)
            total += (min(cut, first) + max(cut - first, 0) * more) / s["feed"]
            total += beside * deep * more / s["feed"] + plunge * deep / s["plunge"]
            total += (rapid + 2 * strokes * (s["gap"] + self.top - above)) / s["rapid"]
            above = z
        return max(total, 1e-4)


def row_of(shape: dict, room: SampledLevels, s: dict) -> list[float]:
    """Input of the learned time model; sizes as logarithms."""
    logs = [math.log(max(shape[k], 1e-6)) for k in ("blank_area", "height", "volume", "outer_length")]
    rest = [
        shape["level_count"],
        math.log(max(shape["mean_wall"], 1.0)),
        shape["part_share"],
        shape["narrow"],
        math.log(shape["aspect"]),
    ]
    levels = shape["height"] / s["ap"]
    own = [
        math.log(s["d"]),
        s["ap"] / s["d"],
        s["ae"] / s["d"],
        math.log(s["feed"]),
        s["plunge"] / s["feed"],
        math.log(s["rapid"]),
        s["gap"],
        math.log(levels),
        math.log(room.minutes(s)),
    ]
    return [*logs, *rest, *own]


def planned_minutes(part: dict, stock: list, s: dict, safe: float, rapid: float) -> float:
    """Roughing time from the full planner."""
    tool = {
        "id": 1,
        "kind": "flat_end",
        "diameter_mm": s["d"],
        "flute_mm": 5 * s["d"] + 60,
        "length_mm": 5 * s["d"] + 60,
        "holder_radius_mm": s["d"],
        "holder_length_mm": 40,
        "feed_mm_min": s["feed"],
        "plunge_mm_min": s["plunge"],
        "rpm": 3000,
    }
    op = {
        "strategy": "rough",
        "tool": 1,
        "stepdown": s["ap"],
        "stepover": s["ae"],
        "allowance": 0.3,
        "floor_allowance": 0.2,
        "depth": view_of(part).low,
    }
    path = Path((stock[0][0], stock[0][1], safe))
    # the same path as in the program; the text of the program is not needed for the time
    region_path(path, {"part": part, "stock": stock, "rapid": rapid}, op, Tool.read(tool), safe)
    ends = np.array([path.start, *(m[1] for m in path.moves)])
    return float((np.linalg.norm(np.diff(ends, axis=0), axis=1) / np.array([m[2] for m in path.moves])).sum())


FORCE_INPUT = ("diameter", "teeth", "vc", "fz_share", "ap_share", "ae_share", "kc11", "mc", "log_core")


def force_core(material_key: str, d: float, teeth: int, fz: float, ap: float, ae: float) -> float:
    """Specific force times the chip section of the teeth that cut at once, at the thickest chip."""
    m = MATERIALS[material_key]
    top = fz * math.sin(min(math.acos(1 - 2 * min(ae / d, 1)), math.pi / 2))
    return (
        m.kc11 * max(top, 1e-4) ** (1 - m.mc) * ap * max(1.0, teeth * math.acos(1 - 2 * min(ae / d, 1)) / (2 * math.pi))
    )


def force_row(material_key: str, d: float, teeth: int, vc: float, fz: float, ap: float, ae: float) -> list[float]:
    m = MATERIALS[material_key]
    return [
        math.log(d),
        float(teeth),
        vc / m.vc_mill,
        fz / d,
        ap / d,
        ae / d,
        m.kc11,
        m.mc,
        math.log(force_core(material_key, d, teeth, fz, ap, ae)),
    ]


@lru_cache(maxsize=2)
def model(name: str) -> TreeModel:
    return TreeModel.load(name)


def _estimate(name: str, rows: np.ndarray) -> tuple[np.ndarray, bool]:
    """Learned correction of the logarithm of the core value, when it was clearly better on unseen data."""
    m = model(name)
    better = m.facts["learned_error"] <= CLEARLY_BETTER * m.facts["core_error"]
    core = rows[:, -1]
    return (core + m.predict(rows)[:, 0] if better else core), better


def rank_roughing(
    part: dict,
    stock: list,
    material_key: str = "aluminium",
    safe_gap_mm: float = 10.0,
    rapid_mm_min: float = 8000.0,
    spindle: dict | None = None,
    choices: int = 4000,
    confirm: int = 4,
    bending_limit_mm: float = 0.05,
    seed: int = 3,
    present: dict | None = None,
) -> dict:
    """Rank many settings of tool, speed, feed, depth and width in milliseconds; plan the best ones in full."""
    m, limits = material(material_key), spindle_of(spindle)
    count, full = integer(choices, "number of choices", 100, 20000), integer(confirm, "number of full plans", 1, 8)
    gap, rapid = number(safe_gap_mm, "safe distance", 0.1, 500), number(rapid_mm_min, "rapid", 10, 1e6)
    view = view_of(part)
    shape, room = shape_values(view, stock), SampledLevels(view, stock)
    height, rng = view.high - view.low, np.random.default_rng(integer(seed, "seed", 0, 2**31 - 1))
    box, size = ToolBox(m, limits), min(stock[1][0] - stock[0][0], stock[1][1] - stock[0][1])
    tools = []
    for d in (4, 5, 6, 8, 10, 12, 16, 20):
        if d <= size / 3 and height <= 5 * d + 2:
            tools.append(box.mill(float(d), height))
    require(bool(tools), "No standard end mill is long enough for this part")
    pick = rng.integers(0, len(tools), count)
    settings, times, forces = [], [], []
    for k in range(count):
        t = tools[pick[k]]
        d = t["diameter_mm"]
        vc, fz = m.vc_mill * rng.uniform(0.4, 1.4), m.fz_share * d * rng.uniform(0.4, 1.8)
        ap, ae = (
            min(d * float(np.exp(rng.uniform(math.log(0.08), math.log(2.0)))), t["flute_mm"], height),
            d * rng.uniform(0.08, 0.5),
        )
        rpm = min(1000 * vc / (math.pi * d), limits["rpm_max"])
        feed = min(rpm * t["flutes"] * fz, limits["feed_max_mm_min"])
        s = {
            "d": d,
            "ap": ap,
            "ae": ae,
            "feed": feed,
            "plunge": feed / 3,
            "rapid": rapid,
            "gap": gap,
            "vc": math.pi * d * rpm / 1000,
            "fz": feed / rpm / t["flutes"],
            "tool": t,
        }
        settings.append(s)
        times.append(row_of(shape, room, s))
        forces.append(force_row(material_key, d, t["flutes"], s["vc"], s["fz"], ap, ae))
    minutes, learned_time = _estimate(TIME_MODEL, np.array(times))
    force, learned_force = _estimate(FORCE_MODEL, np.array(forces))
    from .milling_stability import tool_spring

    stiff = np.array([tool_spring(s["d"], s["tool"]["length_mm"])["stiffness_n_mm"] for s in settings])
    bend = np.exp(force) / stiff
    order = np.argsort(np.where(bend <= bending_limit_mm, minutes, minutes + 50))
    base = {"part": part, "stock": stock, "safe": stock[1][2] + gap, "rapid": rapid}
    rows, tried = [], 0
    for k in order[:60]:
        if len(rows) >= full:
            break
        tried += 1
        s = settings[k]
        row = _confirm(material_key, base, s, spindle, bending_limit_mm)
        if row is None:
            continue
        rows.append(
            {**row, "estimated_minutes": float(math.exp(minutes[k])), "estimated_force_N": float(math.exp(force[k]))}
        )
    require(
        bool(rows),
        "None of the best estimates kept all limits in the full calculation; use a stiffer tool or a smaller part",
    )
    best = min(rows, key=lambda r: r["minutes"])
    out = {"choices": count, "full_plans": rows, "checked_in_full": tried, "best": best, "tools": box.rows}
    if present:
        out["present"] = present
    f, g = model(TIME_MODEL).facts, model(FORCE_MODEL).facts
    out["held_out"] = {
        "time": _errors(f, learned_time),
        "force": _errors(g, learned_force),
        "trained_on": f["trained_on"],
    }
    return clean(out)


def _errors(facts: dict, used: bool) -> dict:
    return {
        "core_error": facts["core_error"],
        "learned_error": facts["learned_error"],
        "used": "learned" if used else "core",
        "tests": facts["tests"],
    }


def _confirm(material_key: str, base: dict, s: dict, spindle: dict | None, bending: float) -> dict | None:
    """Full force, chatter and tool life, then the full plan; None when a limit is broken."""
    t = s["tool"]
    values = cutting_values(
        material_key,
        s["d"],
        t["flutes"],
        t["flute_mm"],
        t["length_mm"],
        s["vc"],
        s["fz"],
        s["ap"],
        s["ae"],
        spindle=spindle,
        bending_limit_mm=bending,
    )
    if not values["allowed"]:
        return None
    try:
        minutes = planned_minutes(base["part"], base["stock"], s, base["safe"], base["rapid"])
    except InputError:
        return None
    return {
        "tool": t,
        "minutes": minutes,
        "peak_force_N": values["peak_force_N"],
        "tightest_limit": values["tightest_limit"],
        "values": {
            "rpm": values["rpm"],
            "feed_mm_min": values["feed_mm_min"],
            "stepdown": s["ap"],
            "stepover": s["ae"],
            "plunge_mm_min": values["feed_mm_min"] / 3,
        },
    }


__all__ = ["rank_roughing", "shape_values"]
