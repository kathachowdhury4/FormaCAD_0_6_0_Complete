"""Parametric machine tools: axes, travel, bodies, inverse motion, contacts and time with acceleration and jerk.

Machine coordinates have their origin in the middle of the table top. X, Y and Z are the place of the spindle nose
(Z is its height above the table). Rotary tables turn the work, a rotary head turns the tool. The blank stands
in the middle of the table on a riser; both can be moved.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass

import manifold3d as mf
import numpy as np

from .core import InputError, clean, digest, number, require, vector
from .five_axis import KINEMATICS, inverse
from .machine_twin import _rot
from .part_plan import setup_jobs
from .part_view import turn_matrix
from .program import Tool, job_tools, plan_program
from .solid_stock import Solid

MACHINES = {
    "mill3": {
        "name": "3-axis mill",
        "rotary": None,
        "travel": {"X": [-400, 400], "Y": [-250, 250], "Z": [100, 700]},
    },
    "mill4": {
        "name": "4-axis mill, A table",
        "rotary": "A",
        "travel": {"X": [-400, 400], "Y": [-250, 250], "Z": [100, 750], "A": [-360, 360]},
    },
    "table_ac": {
        "name": "5-axis mill, A/C table",
        "rotary": "table_AC",
        "travel": {"X": [-350, 350], "Y": [-300, 300], "Z": [100, 750], "A": [-120, 30], "C": [-36000, 36000]},
    },
    "head_b_table_c": {
        "name": "5-axis mill, B head and C table",
        "rotary": "head_B_table_C",
        "travel": {"X": [-500, 500], "Y": [-350, 350], "Z": [100, 800], "B": [-110, 110], "C": [-36000, 36000]},
    },
}
DYNAMICS = {
    "rapid_mm_min": 30_000.0,
    "rapid_deg_min": 9_000.0,
    "acceleration_mm_s2": 4_000.0,
    "acceleration_deg_s2": 800.0,
    "jerk_mm_s3": 40_000.0,
    "jerk_deg_s3": 8_000.0,
    "corner_mm": 0.01,
    "tool_change_s": 6.0,
}
SHAPE = {
    "table_radius_mm": 200.0,
    "riser_mm": 60.0,
    "axis_height_mm": 40.0,
    "nose_radius_mm": 45.0,
    "head_length_mm": 260.0,
    "head_width_mm": 220.0,
    "pivot_mm": 180.0,
}
LINEAR = ("X", "Y", "Z")
POSE_LIMIT = 3500
CONTACT = 0.5  # mm3; smaller overlaps are touching faces


@dataclass(frozen=True)
class Machine:
    """One machine with its limits."""

    type: str
    name: str
    rotary: str | None
    travel: dict[str, tuple[float, float]]
    dynamics: dict[str, float]
    shape: dict[str, float]
    offset: tuple[float, float]

    @property
    def axes(self) -> list[str]:
        """Rotary axes, the one next to the work first."""
        if self.rotary is None:
            return []
        return ["A"] if self.rotary == "A" else [k[0] for k in KINEMATICS[self.rotary]]

    @property
    def tilting_head(self) -> bool:
        return self.rotary not in (None, "A") and KINEMATICS[self.rotary][1][2] > 0

    @classmethod
    def read(cls, row: dict | None) -> "Machine":
        row = row or {"type": "mill3"}
        require(row.get("type") in MACHINES, f"Machine must be one of {', '.join(MACHINES)}")
        base = MACHINES[row["type"]]
        travel = {}
        for k, standard in base["travel"].items():
            low, high = vector(row.get("travel", {}).get(k, standard), 2, f"travel of {k}", -1e6, 1e6)
            require(low < high, f"The travel of {k} needs increasing limits")
            travel[k] = (low, high)
        extra = set(row.get("travel", {})) - set(travel)
        require(not extra, f"This machine has no axis {', '.join(sorted(extra))}")
        read = lambda table, given, low: {
            k: number(given.get(k, v), k.replace("_", " "), low, 1e7) for k, v in table.items()
        }
        return cls(
            row["type"],
            str(row.get("name") or base["name"])[:80],
            base["rotary"],
            travel,
            read(DYNAMICS, row.get("dynamics", {}), 1e-4),
            read(SHAPE, row.get("shape", {}), 0.0),
            vector(row.get("offset_mm", [0, 0]), 2, "place of the blank", -1e4, 1e4),
        )

    # ---- rotary motion

    def angles(self, axis: np.ndarray, last: tuple[float, ...] | None = None) -> tuple[float, ...] | None:
        """Rotary positions that bring a tool direction of the work to the tool; None when out of reach."""
        n = np.asarray(axis, float) / np.linalg.norm(axis)
        if self.rotary is None:
            return () if n[2] > 1 - 1e-9 else None
        found = self._solutions(n)
        last = last or (0.0,) * len(self.axes)
        good = []
        for q in found:
            options = [[]]
            for k, v in zip(self.axes, q):
                low, high = self.travel[k]
                near = last[self.axes.index(k)]
                # a free turn of the table may add full turns
                turns = {round((near - v) / 360) + d for d in (-1, 0, 1)} | {0, 1, -1}
                values = [v + 360 * t for t in turns if low - 1e-6 <= v + 360 * t <= high + 1e-6]
                options = [[*o, w] for o in options for w in values]
            good += [tuple(o) for o in options]
        return min(good, key=lambda q: sum(abs(a - b) for a, b in zip(q, last))) if good else None

    def _solutions(self, n: np.ndarray) -> list[tuple[float, ...]]:
        if self.rotary == "A":
            # the table turns about X; the work direction must stand square to X
            return [(math.degrees(math.atan2(n[1], n[2])),)] if abs(n[0]) < 1e-6 else []
        if n[2] > 1 - 1e-12:
            return [(0.0, 0.0)]
        return [(a, b) for a, b, _ in inverse(n, KINEMATICS[self.rotary])]

    def matrices(self, q: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rotation of the work, its shift in the machine, and the direction of the tool in the machine."""
        eye, up = np.eye(3), np.array([0, 0, 1.0])
        pivot = np.array([0, 0, self.shape["axis_height_mm"]])
        if self.rotary is None:
            return eye, np.zeros(3), up
        if self.rotary == "A":
            turn = _rot(np.array([1.0, 0, 0]), math.radians(q[0]))
            return turn, pivot - turn @ pivot, up
        (_, u, s1), (_, w, s2) = KINEMATICS[self.rotary]
        first = _rot(np.array(u, float), math.radians(-s1 * q[0])) if s1 < 0 else eye
        if s2 < 0:
            second = _rot(np.array(w, float), math.radians(q[1]))
            return second @ first, pivot - second @ pivot, up
        return first, np.zeros(3), _rot(np.array(w, float), math.radians(s2 * q[1])) @ up


# ---- poses of a job --------------------------------------------------------------------------------------


@dataclass
class Poses:
    """Tip, tool direction and axis positions at the end of each move, in machine coordinates."""

    tips: np.ndarray
    directions: np.ndarray
    rotary: np.ndarray
    axes: np.ndarray
    turns: list[np.ndarray]
    shifts: list[np.ndarray]


def base_setup(job: dict) -> tuple[dict, dict]:
    """The open setup and the clamping it belongs to: a rotary setup keeps the clamping of the one before."""
    rows = setup_jobs(job)
    if "setups" not in job:
        return job, job
    index = next(k for k, r in enumerate(rows) if r["setup"] == job["setup"])
    kinds = [r.get("kind", "clamp") for r in job["setups"]]
    first = index
    while first > 0 and kinds[first] == "rotary":
        first -= 1
    return rows[index], rows[first]


def mount(machine: Machine, base: dict) -> np.ndarray:
    """Shift that puts the blank on the riser in the middle of the table."""
    (x0, y0, z0), (x1, y1, _) = base["stock"]
    return np.array(
        [machine.offset[0] - (x0 + x1) / 2, machine.offset[1] - (y0 + y1) / 2, machine.shape["riser_mm"] - z0]
    )


def poses_of(
    machine: Machine, plan: dict, tools: dict[int, Tool], to_base: np.ndarray, shift: np.ndarray
) -> tuple[Poses, list[dict]]:
    """Axis positions of every move. Directions that the machine cannot reach are listed."""
    n = len(plan["moves"])
    tips, dirs, rotary, axes = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, len(machine.axes))), np.zeros((n, 3))
    turns, shifts, missing = [], [], []
    last: tuple[float, ...] = (0.0,) * len(machine.axes)
    cache: dict[tuple, tuple] = {}
    for k, m in enumerate(plan["moves"]):
        direction = to_base @ np.array(m.get("axis", (0, 0, 1)), float)
        found = machine.angles(direction, last)
        if found is None:
            if len(missing) < 50:
                missing.append(
                    {
                        "move": k,
                        "operation": m["operation"],
                        "kind": "direction",
                        "text": "The machine cannot bring the tool to this direction",
                    }
                )
            found = last
        last = found
        if found not in cache:
            cache[found] = machine.matrices(found)
        turn, place, tool_up = cache[found]
        tip = turn @ (to_base @ np.array(m["end"], float) + shift) + place
        tool = tools[m["tool"]]
        reach = tool.length + tool.holder_length
        if machine.tilting_head:
            d = machine.shape["pivot_mm"]
            axes[k] = tip + (reach + d) * tool_up - np.array([0, 0, d])
        else:
            axes[k] = tip + reach * tool_up
        tips[k], dirs[k], rotary[k] = tip, tool_up, found
        turns.append(turn)
        shifts.append(place)
    return Poses(tips, dirs, rotary, axes, turns, shifts), missing


# ---- time ---------------------------------------------------------------------------------------------------


def _ramp_time(change: np.ndarray, a: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Time to change the speed with limited acceleration and jerk."""
    full = a * a / j
    return np.where(change >= full, change / a + a / j, 2 * np.sqrt(np.maximum(change, 0) / j))


def _reach_speed(v0: float, length: float, a: float, j: float) -> float:
    """Highest speed after a length when the speed starts at v0. The mean speed of a smooth ramp is the middle."""
    low, high = v0, v0 + math.sqrt(2 * a * length) + 1e-9
    for _ in range(26):
        v = (low + high) / 2
        d = v - v0
        t = d / a + a / j if d >= a * a / j else 2 * math.sqrt(max(d, 0) / j)
        if (v0 + v) / 2 * t <= length:
            low = v
        else:
            high = v
    return low


def motion_times(
    points: np.ndarray,
    feeds: np.ndarray,
    rapid: np.ndarray,
    machine: Machine,
    stops: np.ndarray,
    tip_length: np.ndarray | None = None,
) -> np.ndarray:
    """Time of each move in seconds with look-ahead. ``points`` are axis positions, first row the start.

    Every axis keeps its speed, acceleration and jerk. At a corner the speed is the one at which the path may be
    rounded by the corner tolerance; at a stop the speed is zero.
    """
    d = machine.dynamics
    linear = points.shape[1] - len(machine.axes)
    top = np.array([d["rapid_mm_min"] / 60] * linear + [d["rapid_deg_min"] / 60] * len(machine.axes))
    acc = np.array([d["acceleration_mm_s2"]] * linear + [d["acceleration_deg_s2"]] * len(machine.axes))
    jerk = np.array([d["jerk_mm_s3"]] * linear + [d["jerk_deg_s3"]] * len(machine.axes))
    step = np.diff(points, axis=0)
    size = np.linalg.norm(step, axis=1)
    length = np.where(size > 1e-12, size, 1.0)
    unit = step / length[:, None]
    share = np.maximum(np.abs(unit), 1e-12)
    limit = np.min(top / share, axis=1)
    a, j = np.min(acc / share, axis=1), np.min(jerk / share, axis=1)
    # the feed belongs to the tool tip; the axes may have to move further or less
    ratio = size / np.maximum(tip_length, 1e-9) if tip_length is not None else np.ones(len(size))
    want = np.where(rapid, limit, np.where(tip_length is None, feeds / 60, feeds / 60 * np.maximum(ratio, 1e-9)))
    speed = np.minimum(want, limit)
    n = len(size)
    corner = np.zeros(n + 1)
    cos = np.clip((unit[1:] * unit[:-1]).sum(1), -1, 1)
    half = np.sqrt((1 - cos) / 2)  # sine of half the turn
    slow = np.minimum(a[1:], a[:-1])
    with np.errstate(divide="ignore"):
        radius = d["corner_mm"] * np.sqrt((1 + cos) / 2) / np.maximum(1 - np.sqrt((1 + cos) / 2), 1e-12)
    corner[1:-1] = np.where(half < 1e-6, np.inf, np.sqrt(slow * radius))
    corner[1:-1] = np.minimum(corner[1:-1], np.minimum(speed[1:], speed[:-1]))
    corner[1:-1][stops[1:]] = 0.0
    corner[1:-1][(size[1:] < 1e-9) | (size[:-1] < 1e-9)] = 0.0
    for k in range(n):
        if size[k] > 1e-9 and corner[k + 1] > corner[k]:
            corner[k + 1] = min(corner[k + 1], _reach_speed(corner[k], size[k], a[k], j[k]))
    for k in range(n - 1, -1, -1):
        if size[k] > 1e-9 and corner[k] > corner[k + 1]:
            corner[k] = min(corner[k], _reach_speed(corner[k + 1], size[k], a[k], j[k]))
    v0, v1 = corner[:-1], corner[1:]
    low, high = np.maximum(v0, v1), speed.copy()
    high = np.maximum(high, low)
    way = lambda v: (v0 + v) / 2 * _ramp_time(v - v0, a, j) + (v1 + v) / 2 * _ramp_time(v - v1, a, j)
    full = way(high) <= size
    lo, hi = low.copy(), high.copy()
    for _ in range(40):
        mid = (lo + hi) / 2
        fits = way(mid) <= size
        lo, hi = np.where(fits, mid, lo), np.where(fits, hi, mid)
    peak = np.where(full, high, lo)
    rest = np.maximum(size - way(peak), 0)
    time = _ramp_time(peak - v0, a, j) + _ramp_time(peak - v1, a, j) + rest / np.maximum(peak, 1e-9)
    return np.where(size > 1e-9, time, 0.0)


# ---- bodies and contacts --------------------------------------------------------------------------------------


def _box(lo, hi) -> dict:
    return {"kind": "box", "lo": [float(v) for v in lo], "hi": [float(v) for v in hi]}


def _tube(radius: float, z0: float, z1: float) -> dict:
    return {"kind": "cylinder", "radius": float(radius), "lo": [0, 0, float(z0)], "hi": [0, 0, float(z1)]}


def machine_bodies(machine: Machine, stock: list | None = None) -> dict[str, list[dict]]:
    """Simple shapes for each moving part. ``fixed`` stands still, ``tilt`` and ``table`` carry the work."""
    s = machine.shape
    r, nose, head, width = s["table_radius_mm"], s["nose_radius_mm"], s["head_length_mm"], s["head_width_mm"]
    out: dict[str, list[dict]] = {"fixed": [], "tilt": [], "table": [], "head": []}
    if machine.rotary is None:
        size = [machine.travel["X"][1] - machine.travel["X"][0] + 100, machine.travel["Y"][1] - machine.travel["Y"][0]]
        out["fixed"] = [_box([-size[0] / 2, -size[1] / 2, -60], [size[0] / 2, size[1] / 2, 0])]
    elif machine.rotary == "A":
        out["fixed"] = [_box([-r - 120, -r * 0.7, -r], [-r - 10, r * 0.7, s["axis_height_mm"] + 80])]
        out["table"] = [_box([-r, -r * 0.5, -40], [r, r * 0.5, 0])]
    elif machine.tilting_head:
        out["fixed"] = [_box([-r - 60, -r - 60, -120], [r + 60, r + 60, -42])]
        out["table"] = [_tube(r, -40, 0)]
    else:
        z = s["axis_height_mm"]
        side = r + 30
        out["fixed"] = [
            _box([side + 10, -110, -r - 120], [side + 110, 110, z + 60]),
            _box([-side - 110, -110, -r - 120], [-side - 10, 110, z + 60]),
        ]
        out["tilt"] = [
            _box([-side, -r * 0.55, -110], [side, r * 0.55, -42]),
            _box([r + 5, -60, -60], [side, 60, z + 50]),
            _box([-side, -60, -60], [-r - 5, 60, z + 50]),
        ]
        out["table"] = [_tube(r, -40, 0)]
    if stock and s["riser_mm"] > 0:
        # the riser is a little smaller than the blank, so that a cutter may pass its rim
        half = [max((b - a) * 0.4, 5.0) for a, b in zip(stock[0][:2], stock[1][:2])]
        x, y = machine.offset
        riser = _box([x - half[0], y - half[1], 0], [x + half[0], y + half[1], s["riser_mm"]])
        out["table" if machine.axes else "fixed"].append(riser)
    out["head"] = [_tube(nose, 0, 70), _box([-width / 2, -width / 2, 70], [width / 2, width / 2, 70 + head])]
    return out


def _solid(row: dict) -> Solid:
    lo, hi = row["lo"], row["hi"]
    if row["kind"] == "box":
        return Solid.cube(tuple(b - a for a, b in zip(lo, hi))).translate(tuple(lo))
    return Solid.cylinder(hi[2] - lo[2], row["radius"], row["radius"], 48).translate((0, 0, lo[2]))


def _join(rows: list[dict]) -> Solid | None:
    return Solid.batch_boolean([_solid(r) for r in rows], mf.OpType.Add) if rows else None


def _place(turn: np.ndarray, shift: np.ndarray) -> np.ndarray:
    return np.column_stack([turn, shift])


def _near(a: Solid, b: Solid) -> bool:
    p, q = a.bounding_box(), b.bounding_box()
    return all(p[k] < q[k + 3] and q[k] < p[k + 3] for k in range(3))


def contacts(
    machine: Machine,
    plan: dict,
    poses: Poses,
    tools: dict[int, Tool],
    work: dict[str, Solid],
    shift: np.ndarray,
    to_base: np.ndarray,
    stock: list,
    tick=lambda: None,
) -> tuple[list[dict], int]:
    """Contacts of head, holder and tool with table, clamps and work at the end and in the middle of the moves."""
    bodies = machine_bodies(machine, stock)
    fixed, tilt, table, head = (_join(bodies[k]) for k in ("fixed", "tilt", "table", "head"))
    n = len(plan["moves"])
    moving = [k for k in range(n)]
    every = max(1, math.ceil(len(moving) / POSE_LIMIT))
    chosen = moving[::every]
    holders: dict[int, tuple[Solid, Solid]] = {}
    found: list[dict] = []
    seen: set[tuple] = set()
    names = {"head": "Spindle head", "holder": "Tool holder", "tool": "Tool"}
    count = 0
    for k in chosen:
        m = plan["moves"][k]
        tool = tools[m["tool"]]
        if tool.id not in holders:
            up = tool.length + tool.holder_length
            holders[tool.id] = (
                Solid.cylinder(tool.holder_length, tool.holder_radius, tool.holder_radius, 32).translate(
                    (0, 0, tool.length)
                ),
                Solid.cylinder(up, tool.radius * 0.98, tool.radius * 0.98, 24),
            )
        lean = _between(poses.directions[k])
        tip = poses.tips[k]
        nose = tip + (tool.length + tool.holder_length) * poses.directions[k]
        holder, shank = (s.transform(_place(lean, tip)) for s in holders[tool.id])
        spindle = head.transform(_place(lean, nose))
        turn, place = poses.turns[k], poses.shifts[k]
        seat = _place(turn, place)
        whole = _place(turn @ to_base, turn @ shift + place)
        carried = {
            "table": table and table.transform(seat),
            "clamp": work.get("clamps") and work["clamps"].transform(seat),
        }
        targets = {
            "machine frame": fixed,
            "tilting table": tilt and tilt.transform(_tilt_only(machine, poses.rotary[k])),
            "table": carried["table"],
            "clamp": carried["clamp"],
            "work": work["part"].transform(whole),
        }
        count += 1
        for key, body in (("head", spindle), ("holder", holder), ("tool", shank)):
            for name, other in targets.items():
                if other is None or (key == "tool" and name == "work") or (m["operation"], key, name) in seen:
                    continue
                if _near(body, other) and (body ^ other).volume() > CONTACT:
                    seen.add((m["operation"], key, name))
                    found.append(
                        {
                            "move": k,
                            "operation": m["operation"],
                            "kind": "collision",
                            "text": f"{names[key]} meets the {name}",
                        }
                    )
        if count % 200 == 0:
            tick()
    return found, len(chosen)


def _tilt_only(machine: Machine, q: np.ndarray) -> np.ndarray:
    """Place of the cradle, which follows the outer rotary axis only."""
    if len(q) < 2 or machine.tilting_head:
        return _place(np.eye(3), np.zeros(3))
    (_, _, _), (_, w, _) = KINEMATICS[machine.rotary]
    turn = _rot(np.array(w, float), math.radians(q[1]))
    pivot = np.array([0, 0, machine.shape["axis_height_mm"]])
    return _place(turn, pivot - turn @ pivot)


def _between(direction: np.ndarray) -> np.ndarray:
    """Rotation from +Z to a direction."""
    return turn_matrix(np.asarray(direction, float) / np.linalg.norm(direction)).T


# ---- simulation ------------------------------------------------------------------------------------------------


def _work_solids(job: dict, base: dict, shift: np.ndarray) -> dict[str, Solid]:
    """Finished part and clamps in the setup and on the table."""
    from .solid_stock import solid_of_shape

    out: dict[str, Solid] = {}
    if isinstance(job.get("part"), dict):
        from .part_view import view_of

        out["part"] = solid_of_shape(view_of(job["part"]).shape, 0.05, 0.3)
    else:
        lo, hi = (np.array(v, float) for v in job["stock"])
        out["part"] = Solid.cube(tuple(hi - lo)).translate(tuple(lo))
    rows = [_box(f[0], f[1]) for f in base.get("fixtures", [])]
    clamps = _join(rows)
    if clamps is not None:
        out["clamps"] = clamps.translate(tuple(shift))
    return out


def simulate(job: dict, machine: dict | None = None, contacts_wanted: bool = True, tick=lambda: None) -> dict:
    """Move the machine through the open setup: axis positions, travel, contacts and a realistic time."""
    m = Machine.read(machine)
    now, base = base_setup(job)
    plan = plan_program({k: v for k, v in now.items() if k != "setups"})
    require(bool(plan["moves"]), plan["program_note"] or "The setup has no motions")
    tools = job_tools(now)
    axis_now, axis_base = now.get("axis") or (0, 0, 1), base.get("axis") or (0, 0, 1)
    to_base = turn_matrix(axis_base) @ turn_matrix(axis_now).T
    shift = mount(m, base)
    poses, warnings = poses_of(m, plan, tools, to_base, shift)
    positions = np.column_stack([poses.axes, poses.rotary]) if m.axes else poses.axes
    names = [*LINEAR, *m.axes]
    warnings += _travel(m, plan, positions, names)
    moves = plan["moves"]
    tool_ids = np.array([q["tool"] for q in moves])
    change = np.concatenate([[False], tool_ids[1:] != tool_ids[:-1]])
    rapid = np.array([q["kind"] == "rapid" for q in moves])
    # every tool change starts from its own first position
    points = np.vstack([positions[:1], positions])
    tips = np.array([q["end"] for q in moves], float)
    tip_length = np.concatenate([[0.0], np.linalg.norm(np.diff(tips, axis=0), axis=1)])
    points_time = motion_times(
        points,
        np.array([q["feed"] for q in moves], float),
        rapid,
        m,
        np.concatenate([[False], rapid[1:] != rapid[:-1]]) | change,
        tip_length,
    )
    points_time[change] = 0.0
    seconds = points_time + change * m.dynamics["tool_change_s"]
    checked = 0
    if contacts_wanted:
        hit, checked = contacts(
            m, plan, poses, tools, _work_solids(now, base, shift), shift, to_base, base["stock"], tick
        )
        warnings += hit
    warnings.sort(key=lambda w: w["move"])
    end = np.cumsum(seconds)
    for w in warnings:
        w["seconds"] = float(end[w["move"]])
    per_op: dict[int, float] = {}
    for q, t in zip(moves, seconds):
        per_op[q["operation"]] = per_op.get(q["operation"], 0.0) + float(t)
    return clean(
        {
            "machine": {
                "type": m.type,
                "name": m.name,
                "axes": names,
                "travel": {k: list(v) for k, v in m.travel.items()},
                "tilting_head": m.tilting_head,
                "rotary": m.rotary,
                "axis_height_mm": m.shape["axis_height_mm"],
            },
            "bodies": machine_bodies(m, base["stock"]),
            "shift": shift,
            "to_base": to_base,
            "axis_values": _pack(positions),
            "times": _pack(end),
            "moves": len(moves),
            "seconds": float(end[-1]),
            "plain_seconds": plan["seconds"],
            "seconds_by_operation": {str(k): v for k, v in per_op.items()},
            "used": {k: [float(positions[:, i].min()), float(positions[:, i].max())] for i, k in enumerate(names)},
            "warnings": warnings[:200],
            "warning_count": len(warnings),
            "clear": not warnings,
            "poses_checked": checked,
            "job_sha256": digest(job),
            "qualified_for_machine": False,
            "scope": "simple bodies for head, table and cradle; contacts are looked for at the ends of the moves; the real machine and its control decide",
        }
    )


def _pack(values: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(values, "<f4").tobytes()).decode("ascii")


def _travel(m: Machine, plan: dict, positions: np.ndarray, names: list[str]) -> list[dict]:
    """First move of each operation that leaves the travel of an axis, with the largest excess."""
    out = []
    ops = np.array([q["operation"] for q in plan["moves"]])
    for i, k in enumerate(names):
        low, high = m.travel[k]
        excess = np.maximum(positions[:, i] - high, low - positions[:, i])
        for op in np.unique(ops[excess > 1e-6]):
            where = np.where((ops == op) & (excess > 1e-6))[0]
            unit = "mm" if k in LINEAR else "°"
            out.append(
                {
                    "move": int(where[0]),
                    "operation": int(op),
                    "kind": "travel",
                    "axis": k,
                    "excess": float(excess[where].max()),
                    "text": f"{k} leaves its travel by {excess[where].max():.1f} {unit}",
                }
            )
    return out


def reachable(machine: dict | None = None, axis: list | None = None, step_deg: float = 10.0) -> dict:
    """Tool directions that the rotary axes can reach, for the dome on the screen, and the angles for one direction."""
    m = Machine.read(machine)
    step = number(step_deg, "step", 2, 45)
    rows = []
    for tilt in np.arange(0, 180 + 1e-9, step):
        around = max(1, round(360 * math.sin(math.radians(tilt)) / step)) if tilt % 180 else 1
        for k in range(around):
            a, t = 2 * math.pi * k / around, math.radians(float(tilt))
            n = [math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)]
            rows.append({"direction": n, "reached": m.angles(np.array(n)) is not None})
    out = {"machine": m.name, "axes": m.axes, "directions": rows, "share": sum(r["reached"] for r in rows) / len(rows)}
    if axis is not None:
        n = np.array(vector(axis, 3, "direction", -1e3, 1e3))
        require(np.linalg.norm(n) > 1e-9, "The direction needs a length")
        found = m.angles(n / np.linalg.norm(n))
        out["angles"] = dict(zip(m.axes, found)) if found is not None else None
        out["reached"] = found is not None
    return clean(out)


__all__ = ["InputError", "MACHINES", "Machine", "motion_times", "reachable", "simulate"]
