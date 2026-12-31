"""Machining programs with several tools, for the interactive 3D screen.

A job lists the stock, clamps, tools and operations. ``plan_program`` turns it into one
list of moves, screens each move and writes the controller program. ``verify_program``
removes the material on a height map, independently of the planner, and reports gouges,
rest material, holder contact and rapid moves through material.
"""

from __future__ import annotations

import base64
import math
import re
from collections import OrderedDict
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from threading import Lock

import numpy as np
from scipy import ndimage

from .cam import box, path_plan, screen_moves
from .controller_posts import KITS, post_and_check
from .core import InputError, clean, digest, integer, number, require

TOOL_KINDS = {
    "flat_end": "End mill",
    "ball_end": "Ball end mill",
    "drill": "Drill",
    "chamfer_mill": "Chamfer mill",
    "tap": "Tap",
    "reamer": "Reamer",
}
MOVE_LIMIT = 60_000
GRID_LIMIT = 250_000
Point = tuple[float, float, float]


@dataclass(frozen=True)
class Tool:
    """One cutter with its holder; all lengths in mm."""

    id: int
    name: str
    kind: str
    diameter: float
    flute: float
    length: float
    holder_radius: float
    holder_length: float
    feed: float
    plunge: float
    rpm: float
    tip_angle: float = 180.0
    tip_radius: float = 0.0

    @property
    def radius(self) -> float:
        return self.diameter / 2

    @property
    def tip_height(self) -> float:
        """Length of the pointed end; 0 for a flat tool."""
        if self.tip_angle >= 180:
            return 0.0
        return (self.radius - self.tip_radius) / math.tan(math.radians(self.tip_angle / 2))

    @classmethod
    def read(cls, row: dict) -> "Tool":
        require(
            isinstance(row, dict) and row.get("kind") in TOOL_KINDS, f"Tool kind must be one of {', '.join(TOOL_KINDS)}"
        )
        diameter = number(row["diameter_mm"], "tool diameter", 0.05, 500)
        length = number(row["length_mm"], "tool length", 0.1, 2000)
        feed = number(row["feed_mm_min"], "tool feed", 1, 100_000)
        return cls(
            integer(row["id"], "tool number", 1, 9999),
            str(row.get("name") or f"{TOOL_KINDS[row['kind']]} {diameter:g}")[:80],
            row["kind"],
            diameter,
            number(row.get("flute_mm", length), "cutting length", 0.05, length),
            length,
            number(row.get("holder_radius_mm", diameter), "holder radius", diameter / 2, 1000),
            number(row.get("holder_length_mm", 40), "holder length", 0.01, 2000),
            feed,
            number(row.get("plunge_mm_min", feed / 3), "plunge feed", 0.1, feed),
            number(row["rpm"], "spindle speed", 1, 200_000),
            number(row.get("tip_angle_deg", 90 if row["kind"] == "chamfer_mill" else 180), "point angle", 20, 180),
            number(row.get("tip_diameter_mm", 0), "point diameter", 0, diameter) / 2,
        )


@dataclass
class Path:
    """Moves of one operation. Each move is (kind, end point, feed, tool axis, rotary angles)."""

    start: Point
    moves: list[tuple] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def add(self, kind: str, end: Iterable[float], feed: float, axis=None, rotary=None) -> None:
        point = tuple(float(v) for v in end)
        last = self.moves[-1][1] if self.moves else self.start
        if point != last or axis is not None:
            self.moves.append((kind, point, float(feed), axis, rotary))
        require(len(self.moves) <= MOVE_LIMIT, "The operation has too many moves")


def job_tools(job: dict) -> dict[int, Tool]:
    """Tools of the job. An older job with one cutter is read as a job with tool 1."""
    rows = job.get("tools")
    if rows is None:
        diameter = job["tool_diameter"]
        drills = all(o.get("strategy") == "drill" for o in job["operations"])
        rows = [
            {
                "id": 1,
                "kind": "drill" if drills else "flat_end",
                "diameter_mm": diameter,
                "length_mm": job.get("tool_length", 40),
                "holder_radius_mm": job.get("holder_radius", diameter * 0.75),
                "holder_length_mm": job.get("holder_length", 40),
                "feed_mm_min": job["feed"],
                "plunge_mm_min": job.get("plunge", job["feed"] / 3),
                "rpm": job.get("rpm", 3000),
            }
        ]
    require(isinstance(rows, list) and 1 <= len(rows) <= 100, "Tool list size")
    tools = [Tool.read(r) for r in rows]
    require(len({t.id for t in tools}) == len(tools), "Two tools have the same number")
    return {t.id: t for t in tools}


def _part(job: dict) -> dict:
    require(isinstance(job.get("part"), dict), "This operation needs the part model")
    return job["part"]


# ---- operations -------------------------------------------------------------------------


def _prismatic(job: dict, op: dict, tool: Tool, safe: float) -> Path:
    """Facing, pockets, contours and drilling by the 2.5D planner."""
    require(op["strategy"] == "drill" or tool.kind != "drill", "A drill can only drill")
    row = {k: v for k, v in op.items() if k not in ("tool", "id", "name", "enabled")}
    result = path_plan(
        {
            "stock": job["stock"],
            "machine": job["machine"],
            "safe_z": safe,
            "tool_diameter": tool.diameter,
            "tool_length": tool.length,
            "holder_radius": tool.holder_radius,
            "holder_length": tool.holder_length,
            "rapid": job.get("rapid", 3000),
            "feed": tool.feed,
            "plunge": tool.plunge,
            "rpm": tool.rpm,
            "fixtures": job.get("fixtures", []),
            "operations": [row],
        }
    )
    path = Path(tuple(result["start"]))
    for m in result["moves"]:
        path.add(m["kind"], m["end"], m["feed"])
    return path


def _drop(path: Path, x: float, y: float, z: float, top: float, safe: float, rapid: float, plunge: float) -> None:
    """Go to a start point: rapid above everything, then feed from just above the stock."""
    px, py, _ = path.moves[-1][1] if path.moves else path.start
    path.add("rapid", (px, py, safe), rapid)
    path.add("rapid", (x, y, safe), rapid)
    path.add("rapid", (x, y, min(safe, top + 1)), rapid)
    path.add("cut", (x, y, z), plunge)


def _adaptive(job: dict, op: dict, tool: Tool, safe: float) -> Path:
    """Roughing with bounded engagement; steep entries are replaced by a helix."""
    from .adaptive_clearing import adaptive_levels

    require(tool.kind == "flat_end", "Adaptive roughing needs a flat end mill")
    lo, hi = box(job["stock"], "stock bounds")
    stock = {
        "features": [
            {
                "id": "S",
                "op": "base",
                "shape": {
                    "type": "box",
                    "width": hi[0] - lo[0],
                    "depth": hi[1] - lo[1],
                    "height": hi[2] - lo[2],
                    "at": list(lo),
                },
            }
        ]
    }
    result = adaptive_levels(
        _part(job),
        stock,
        tool.radius,
        op.get("stepdown", tool.diameter / 2),
        op.get("engagement_deg", 60),
        op.get("allowance", 0),
        op.get("floor_allowance", 0),
        bottom_z=op.get("depth"),
    )
    rapid = number(job.get("rapid", 3000), "rapid", 1, 100_000)
    path = Path((lo[0], lo[1], safe))
    previous = hi[2]
    for level in result["levels"]:
        z = level["z_mm"]
        for entry in level.get("entries", []):
            radius = entry["radius_mm"]
            if entry.get("from_outside") or radius <= 0:
                continue
            x, y = entry["center"]
            _drop(path, x + radius, y, previous + 0.5, hi[2], safe, rapid, tool.plunge)
            turns = max(1, math.ceil((previous + 0.5 - z) / (2 * math.pi * radius * math.tan(math.radians(3)))))
            require(turns <= 400, "The helical entry is too long; use a smaller step down")
            for k in range(1, turns * 24 + 1):
                a = 2 * math.pi * k / 24
                path.add(
                    "cut",
                    (
                        x + radius * math.cos(a),
                        y + radius * math.sin(a),
                        previous + 0.5 + (z - previous - 0.5) * k / (turns * 24),
                    ),
                    tool.plunge,
                )
            for k in range(1, 25):
                a = 2 * math.pi * k / 24
                path.add("cut", (x + radius * math.cos(a), y + radius * math.sin(a), z), tool.feed)
        for raw in level.get("paths", []):
            line = [p[:2] for p in _straighten([(float(p[0]), float(p[1]), z) for p in raw], 0.004)]
            _drop(path, *line[0], z, hi[2], safe, rapid, tool.plunge)
            for p in line[1:]:
                path.add("cut", (*p, z), tool.feed)
        previous = z
    x, y, _ = path.moves[-1][1] if path.moves else path.start
    path.add("rapid", (x, y, safe), rapid)
    if not result["complete"]:
        path.notes.append("Some material cannot be reached with this tool; add a smaller tool")
    return path


def drop_heights(
    grid: "Grid", vertices: np.ndarray, triangles: np.ndarray, radius: float, ball: bool, edges: bool = True
) -> np.ndarray:
    """Tip height at which a falling tool first touches the mesh, for every cell centre.

    Exact for each triangle: contact on the inside of the triangle, on its three edges and in its corners.
    Without ``edges`` only the inside counts.
    """
    tip = np.full((grid.nx, grid.ny), -np.inf)
    corners = vertices[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    sizes = np.linalg.norm(normals, axis=1)
    for points, normal, size in zip(corners, normals, sizes):
        if size < 1e-12 or normal[2] <= 1e-9 * size:
            continue
        n = normal / size
        flat = math.hypot(n[0], n[1])
        shift = radius * n[:2] if ball else (radius * n[:2] / flat if flat > 1e-12 else np.zeros(2))
        a, b, c = points
        w = grid.window(
            points[:, 0].min() + min(shift[0], 0),
            points[:, 0].max() + max(shift[0], 0),
            points[:, 1].min() + min(shift[1], 0),
            points[:, 1].max() + max(shift[1], 0),
        )
        x, y = grid.centres(w)
        px, py = x - shift[0], y - shift[1]
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        u = ((px - a[0]) * (c[1] - a[1]) - (py - a[1]) * (c[0] - a[0])) / area
        v = ((b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])) / area
        z = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]) + (radius * n[2] - radius if ball else 0.0)
        tip[w] = np.maximum(tip[w], np.where((u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9), z, -np.inf))
    if not edges:
        return tip
    for i, j in np.unique(
        np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1), axis=0
    ):
        a, b = vertices[i], vertices[j]
        w = grid.window(
            min(a[0], b[0]) - radius, max(a[0], b[0]) + radius, min(a[1], b[1]) - radius, max(a[1], b[1]) + radius
        )
        x, y = grid.centres(w)
        step = b - a
        length = math.hypot(step[0], step[1])
        dx, dy = x - a[0], y - a[1]
        if length < 1e-9:
            gap = dx * dx + dy * dy
            z = max(a[2], b[2]) + (np.sqrt(np.maximum(radius * radius - gap, 0)) - radius if ball else 0.0)
            tip[w] = np.maximum(tip[w], np.where(gap <= radius * radius, z, -np.inf))
            continue
        along = (dx * step[0] + dy * step[1]) / length
        room = radius * radius - ((dx * step[1] - dy * step[0]) / length) ** 2
        half = np.sqrt(np.maximum(room, 0))
        slope = step[2] / length
        best = along + (half * slope / math.sqrt(1 + slope * slope) if ball else half * np.sign(slope))
        at = np.clip(best, 0, length)
        touch = room - (at - along) ** 2
        z = a[2] + slope * at + (np.sqrt(np.maximum(touch, 0)) - radius if ball else 0.0)
        tip[w] = np.maximum(tip[w], np.where((room >= 0) & (touch >= -1e-9), z, -np.inf))
    return tip


def _surface(job: dict, op: dict, tool: Tool, safe: float) -> Path:
    """Parallel finishing of the whole top side or of one face without cutting into any other face."""
    require(tool.kind != "drill", "Surface finishing needs an end mill")
    grid = Grid.for_job(job, op.get("cell", max(0.05, min(tool.radius / 6, 0.4))), margin=tool.diameter)
    chord = 0.01
    vertices, triangles = _mesh(_part(job), chord)
    # chords lie inside round faces, so the tool stays that much higher
    tip = drop_heights(grid, vertices, triangles, tool.radius, tool.kind == "ball_end") + chord
    names = op.get("faces") or ([op["face"]] if op.get("face") else [])
    if names:
        zone = np.logical_or.reduce([grid.face_zone(_part(job), n) for n in names])
        if tool.kind == "ball_end":
            # a ball touches beside its tip on a slope, so the tool centre has to go past the rim of the face
            own = np.maximum.reduce([grid.face_contacts(_part(job), n, tool.radius) for n in names])
            zone = np.isfinite(own) & (own + chord >= tip - 0.01)
    else:
        zone = np.isfinite(grid.raster(vertices, triangles))
    require(bool(zone.any()), "The face is not visible from above")
    stepover = number(op.get("stepover", tool.diameter / 10), "stepover", 0.01, tool.diameter)
    line_step = max(1, round(stepover / grid.cell))
    rapid = number(job.get("rapid", 3000), "rapid", 1, 100_000)
    top = max(job["stock"][1][2], float(vertices[:, 2].max()))
    path = Path((job["stock"][0][0], job["stock"][0][1], safe))
    along_x = op.get("direction", "x") == "x"
    heights, area = (tip.T, zone.T) if along_x else (tip, zone)
    floor = number(op.get("depth", job["stock"][0][2]), "lowest height", -1e5, 1e5)
    heights = np.maximum(heights, floor)
    rows = np.where(area.any(1))[0]
    for n, i in enumerate(range(rows.min(), rows.max() + 1, line_step)):
        cells = np.where(area[i])[0]
        if not len(cells):
            continue
        for run in np.split(cells, np.where(np.diff(cells) > 1)[0] + 1):
            run = run if n % 2 == 0 else run[::-1]
            points = [grid.point(j, i, heights[i, j]) if along_x else grid.point(i, j, heights[i, j]) for j in run]
            points = _straighten(points, 0.003)
            _drop(path, *points[0], top, safe, rapid, tool.plunge)
            for p in points[1:]:
                path.add("cut", p, tool.feed)
    x, y, _ = path.moves[-1][1]
    path.add("rapid", (x, y, safe), rapid)
    if line_step * grid.cell > stepover * 1.01:
        path.notes.append(f"The step over is rounded to {line_step * grid.cell:.2f} mm")
    return path


def _mesh(part: dict, chord: float) -> tuple[np.ndarray, np.ndarray]:
    from .cad import build

    solid, _ = build(part["features"], part.get("parameters"))
    points, triangles = solid.tessellate(chord, 0.1)
    require(len(triangles) <= 200_000, "The part is too detailed for this operation")
    return np.array([p.toTuple() for p in points]), np.array(triangles, int)


def _straighten(points: list[Point], tolerance: float) -> list[Point]:
    """Drop points that lie on a straight line between their neighbours."""
    if len(points) < 3:
        return points
    keep, stack, array = {0, len(points) - 1}, [(0, len(points) - 1)], np.array(points)
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        line = array[b] - array[a]
        inner = array[a + 1 : b] - array[a]
        away = np.linalg.norm(np.cross(inner, line), axis=1) / max(np.linalg.norm(line), 1e-12)
        k = int(away.argmax())
        if away[k] > tolerance:
            keep.add(a + 1 + k)
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return [points[k] for k in sorted(keep)]


def _five_axis_machine(job: dict):
    """Machine of the job; an A/C table when none is chosen."""
    from .machine_model import Machine

    machine = Machine.read(job.get("machine_model") or {"type": "table_ac", "travel": {"A": [-110, 110]}})
    require(len(machine.axes) == 2, f"{machine.name} has no two rotary axes; choose a 5-axis machine")
    return machine


def _leave(tip: np.ndarray, axis: np.ndarray, tool: Tool, safe: float) -> tuple[np.ndarray, np.ndarray]:
    """Two points of a retract: a short way back along the tool, then straight up to the safe height."""
    require(axis[2] > 0.0, "The tool would come from below; this setup cannot retract upwards")
    near = tip + axis * max(2 * tool.radius, 5.0)
    return near, np.array([near[0], near[1], max(near[2], safe)])


def _guided_axes(job: dict, op: dict, tool: Tool, machine) -> tuple[dict, list[str]]:
    """Axes led by lead and side angle, turned away from contacts and averaged along the path."""
    from .axis_smoothing import ToolBody, plan_guided, read_guide

    body = ToolBody(tool.radius, tool.length, tool.holder_radius, tool.holder_length)
    step, over = (
        number(op.get("step", 2), "point distance", 0.05, 100),
        number(op.get("stepover", 1), "step over", 0.02, 100),
    )
    result = plan_guided(_part(job), op["face"], body, machine, read_guide(op), step, over, job.get("fixtures", []))
    require(
        bool(result["passes"]),
        "No point of this face can be reached with these limits; allow more tilt or use a longer tool",
    )
    before, after = result["turn_before_deg_mm"], result["turn_after_deg_mm"]
    return result, [
        f"Largest turn of the tool axis: {before:.1f}, after smoothing {after:.1f} degrees for each mm",
        f"Largest step of a rotary axis between two points: {result['largest_rotary_step_deg']:.1f} degrees",
    ]


def _five_axis(job: dict, op: dict, tool: Tool, safe: float) -> Path:
    """Ball finishing of one face with a tilted tool; the planner checks ball and shank against the part."""
    from .five_axis import KINEMATICS, plan_surface

    require(tool.kind == "ball_end", "Five-axis finishing needs a ball end mill")
    require(isinstance(op.get("face"), str), "Five-axis finishing needs a face")
    machine = _five_axis_machine(job)
    first, second = (k[0] for k in KINEMATICS[machine.rotary])
    notes = []
    if op.get("axis_mode") == "guided":
        result, notes = _guided_axes(job, op, tool, machine)
    else:
        result = plan_surface(
            _part(job),
            op["face"],
            tool.radius,
            tool.length,
            tool.radius,
            kinematics=machine.rotary,
            limits={k: list(machine.travel[k]) for k in machine.axes},
            step_mm=op.get("step", 2),
            stepover_mm=op.get("stepover", 1),
            tilts_deg=op.get("tilts_deg", [0, 10, 20, 30]),
            fixtures=job.get("fixtures", []),
        )
        result = {**result, "blocked": len(result["blocked"]), "unreachable": len(result["unreachable"])}
    rapid = number(job.get("rapid", 3000), "rapid", 1, 100_000)
    path = Path((job["stock"][0][0], job["stock"][0][1], safe))
    for line in result["passes"]:
        ends = [_leave(np.array(q["tcp"]), np.array(q["axis"]), tool, safe) for q in (line[0], line[-1])]
        turn = [[line[0][first], line[0][second]], [line[-1][first], line[-1][second]]]
        path.add("rapid", ends[0][1], rapid, line[0]["axis"], turn[0])
        path.add("rapid", ends[0][0], rapid, line[0]["axis"], turn[0])
        path.add("cut", line[0]["tcp"], tool.plunge, line[0]["axis"], turn[0])
        for q in line[1:]:
            path.add("cut", q["tcp"], tool.feed, q["axis"], [q[first], q[second]])
        path.add("rapid", ends[1][0], rapid, line[-1]["axis"], turn[1])
        path.add("rapid", ends[1][1], rapid, line[-1]["axis"], turn[1])
    path.notes += notes
    if result["status"] != "complete":
        path.notes.append(
            f"{result['blocked'] + result['unreachable']} points of the face cannot be reached without contact"
        )
    return path


def _region(job: dict, op: dict, tool: Tool, safe: float) -> Path:
    """Paths that take their limits from the shape of the part."""
    from .region_paths import region_path

    path = Path((job["stock"][0][0], job["stock"][0][1], safe))
    region_path(path, job, op, tool, safe)
    return path


REGION = ("floor", "rough", "rest", "outline", "window", "corners", "bore", "hole", "chamfer")
STRATEGIES: dict[str, Callable[[dict, dict, Tool, float], Path]] = {
    **dict.fromkeys(REGION, _region),
    **{k: _prismatic for k in ("face", "pocket", "zigzag", "contour", "drill")},
    "adaptive": _adaptive,
    "surface": _surface,
    "five_axis": _five_axis,
}


# ---- program ----------------------------------------------------------------------------

_PLANS: OrderedDict[tuple[str, str], dict] = OrderedDict()
_PLANS_LOCK = Lock()


def plan_program(job: dict, controller: str = "fanuc_31i") -> dict:
    """All moves of a job with times, findings and the checked controller program.

    The last plans are kept, because the screen asks for the same job again when it checks the material.
    """
    require(isinstance(job, dict), "Job must be an object")
    key = (digest(job), controller)
    with _PLANS_LOCK:
        if key in _PLANS:
            _PLANS.move_to_end(key)
            return deepcopy(_PLANS[key])
    result = _plan(job, controller)
    with _PLANS_LOCK:
        _PLANS[key] = result
        while len(_PLANS) > 6:
            _PLANS.popitem(last=False)
    return deepcopy(result)


def _plan(job: dict, controller: str) -> dict:
    require(controller in KITS, "Unknown controller")
    tools = job_tools(job)
    lo, hi = box(job["stock"], "stock bounds")
    safe = number(job["safe_z"], "safe height", hi[2] + 0.01, 1e5)
    rapid = number(job.get("rapid", 3000), "rapid", 1, 100_000)
    rows = job["operations"]
    require(isinstance(rows, list) and len(rows) <= 100, "Operation count")
    moves: list[dict] = []
    summary, issues = [], []
    position: Point = (lo[0], lo[1], safe)
    for index, op in enumerate(rows):
        label = str(op.get("name") or op.get("strategy"))
        entry = {
            "index": index,
            "name": label,
            "strategy": op.get("strategy"),
            "first": len(moves),
            "count": 0,
            "seconds": 0.0,
            "cut_mm": 0.0,
            "issues": 0,
            "notes": [],
            "error": None,
        }
        summary.append(entry)
        if op.get("enabled", True) is False:
            entry["notes"].append("Switched off")
            continue
        try:
            require(op.get("strategy") in STRATEGIES, f"Unsupported strategy: {op.get('strategy')}")
            tool = tools.get(op.get("tool", min(tools)))
            require(tool is not None, "The tool of this operation is not in the list")
            tool = _with_values(tool, op)
            path = STRATEGIES[op["strategy"]](job, op, tool, safe)
        except (InputError, KeyError) as exc:
            entry["error"] = str(exc) if isinstance(exc, InputError) else f"Missing value {exc}"
            continue
        require(len(moves) + len(path.moves) <= MOVE_LIMIT, "The program has too many moves")
        entry["tool"] = tool.id
        entry["notes"] = path.notes
        found = _screen(job, path, tool, safe)
        entry["issues"] = len(found)
        issues += [{**f, "move": f["move"] + len(moves) + 1, "operation": index} for f in found]
        for kind, end, feed, axis, rotary in [("rapid", path.start, rapid, None, None), *path.moves]:
            length = math.dist(position, end)
            entry["seconds"] += 60 * length / feed
            entry["cut_mm"] += length if kind == "cut" else 0
            row = {"kind": kind, "end": end, "feed": feed, "operation": index, "tool": tool.id, "rpm": tool.rpm}
            if axis is not None:
                row.update(axis=[float(v) for v in axis], rotary=[float(v) for v in rotary])
            moves.append(row)
            position = end
        entry["count"] = len(moves) - entry["first"]
    failed = [e for e in summary if e["error"]]
    result = {
        "start": (lo[0], lo[1], safe),
        "moves": moves,
        "operations": summary,
        "issues": issues[:500],
        "issue_count": len(issues),
        "screen_pass": bool(moves) and not issues and not failed,
        "seconds": sum(e["seconds"] for e in summary),
        "cut_mm": sum(e["cut_mm"] for e in summary),
        "tool_changes": sum(a["tool"] != b["tool"] for a, b in zip(moves, moves[1:])),
        "controller": controller,
        "program": None,
        "program_note": "",
        "line_of_move": [],
        "job_sha256": digest(job),
        "qualified_for_machine": False,
    }
    if not result["screen_pass"]:
        result["program_note"] = (
            "No program is written while an operation has an error or a finding."
            if moves or failed
            else "Add an operation first."
        )
        return clean(result)
    try:
        posted = _post(job, result, tools, controller)
    except InputError as exc:
        result["program_note"] = f"This controller cannot take the program: {exc}"
        return clean(result)
    if posted["trace_matches"]:
        result.update(
            program=posted["program"],
            program_sha256=posted["program_sha256"],
            line_of_move=_line_index(posted["program"], moves),
            program_note="Read back and compared: all motions agree. Not released for a machine."
            + posted.get("note", ""),
        )
    else:
        result["program_note"] = "The program differs from the planned motions and is held back."
    return clean(result)


def _with_values(tool: Tool, op: dict) -> Tool:
    """Speed and feed of the operation where it has its own, else those of the tool."""
    feed = number(op.get("feed_mm_min", tool.feed), "feed of the operation", 0.1, 100_000)
    plunge = min(number(op.get("plunge_mm_min", tool.plunge), "plunge feed of the operation", 0.1, 100_000), feed)
    return replace(
        tool, rpm=number(op.get("rpm", tool.rpm), "speed of the operation", 1, 200_000), feed=feed, plunge=plunge
    )


def _screen(job: dict, path: Path, tool: Tool, safe: float) -> list[dict]:
    """Axis limits, clamps and holder. Tilted moves are checked by their own planner, here only for the limits."""
    machine, stock = box(job["machine"], "machine bounds"), box(job["stock"], "stock bounds")
    fixtures = [box(b, "clamp bounds") for b in job.get("fixtures", [])]
    if any(m[3] is not None for m in path.moves):
        return [
            {"move": i, "failure": "axis_limit"}
            for i, m in enumerate(path.moves)
            if not all(a <= v <= b for v, a, b in zip(m[1], *machine))
        ]
    require(all(a <= v <= b for corner in stock for v, a, b in zip(corner, *machine)), "Stock outside machine")
    return screen_moves(
        [(m[0], m[1]) for m in path.moves],
        path.start,
        stock,
        machine,
        fixtures,
        safe,
        tool.radius,
        tool.length,
        tool.holder_radius,
        tool.holder_length,
    )


def _post(job: dict, result: dict, tools: dict[int, Tool], controller: str) -> dict:
    """The plain kit, or the kit with the user's settings, rotary axis names and the tilted plane of the setup."""
    rotary = (job.get("setup_kind") or _open_setup(job).get("kind")) == "rotary"
    letters = _rotary_letters(job)
    if not (job.get("post") or rotary or letters != {"A": "A", "C": "C"}):
        return post_and_check(_neutral(result, tools), controller)
    from .post_editor import post_with_settings

    return post_with_settings(_neutral(result, tools), post_job(job, result, tools, controller))


def _open_setup(job: dict) -> dict:
    return next((s for s in job.get("setups") or [] if s["id"] == job.get("setup")), {})


def _rotary_letters(job: dict) -> dict[str, str]:
    """Names of the tilting and the turning axis on the machine of the job."""
    if not job.get("machine_model"):
        return {"A": "A", "C": "C"}
    from .machine_model import Machine

    axes = Machine.read(job["machine_model"]).axes
    return {"A": axes[1], "C": axes[0]} if len(axes) == 2 else {"A": "A", "C": "C"}


def post_job(job: dict, result: dict, tools: dict[int, Tool], controller: str):
    """Settings, tool names and plane for the text of the open setup."""
    from .post_editor import PostJob, PostSettings

    plane = None
    if (job.get("setup_kind") or _open_setup(job).get("kind")) == "rotary":
        require(bool(job.get("setups")), "the program of a rotary setup is written from the whole job")
        from .machine_model import base_setup
        from .part_view import turn_matrix

        now, base = base_setup(job)
        plane = turn_matrix(base["axis"]) @ turn_matrix(now["axis"]).T
    names, last = [], None
    for m in result["moves"]:
        if m["tool"] != last:
            last = m["tool"]
            names.append(f"T{last} {tools[last].name} - {result['operations'][m['operation']]['name']}")
    settings = PostSettings.read(job.get("post"), KITS[controller]["family"])
    return PostJob(controller, settings, tuple(names), plane, tuple(_rotary_letters(job).items()))


def compare_program(job: dict, program: str, controller: str = "fanuc_31i", limit_mm: float = 0.005) -> dict:
    """Read any program text for this job and compare its motions with the plan."""
    from .post_editor import compare_text

    plan = plan_program(job, controller)
    require(bool(plan["moves"]), plan["program_note"] or "The job has no motions")
    return clean(
        compare_text(plan["moves"], plan["start"], program, post_job(job, plan, job_tools(job), controller), limit_mm)
    )


def _neutral(result: dict, tools: dict[int, Tool]) -> list[dict]:
    """Moves in the neutral form that every controller kit understands."""
    out: list[dict] = [{"op": "wcs", "index": 1}]
    tool, tilted, rpm = None, False, None
    for m in result["moves"]:
        if m["tool"] == tool and m["rpm"] != rpm:
            rpm = m["rpm"]
            if tilted:
                out.append({"op": "tcp", "on": False})
                tilted = False
            out.append({"op": "spindle", "rpm": rpm})
        if m["tool"] != tool:
            if tilted:
                out.append({"op": "tcp", "on": False})
                tilted = False
            t = tools[m["tool"]]
            tool, rpm = t.id, m["rpm"]
            out += [
                {"op": "tool", "number": t.id, "radius_mm": t.radius, "length_mm": t.length},
                {"op": "spindle", "rpm": m["rpm"]},
                {"op": "coolant", "on": True},
            ]
        if ("axis" in m) != tilted:
            tilted = "axis" in m
            out.append({"op": "tcp", "on": tilted})
        if tilted:
            out.append({"op": "move5", "to": list(m["end"]), "rot": [m["rotary"][1], m["rotary"][0]], "f": m["feed"]})
        else:
            out.append(
                {"op": "rapid", "to": list(m["end"])}
                if m["kind"] == "rapid"
                else {"op": "feed", "to": list(m["end"]), "f": m["feed"]}
            )
    if tilted:
        out.append({"op": "tcp", "on": False})
    require(len(out) < 20_000, "more than 20,000 lines; split it into several programs")
    return [*out, {"op": "coolant", "on": False}, {"op": "end"}]


def _line_index(program: str, moves: list[dict]) -> list[int]:
    """Line of the program text at which each move ends."""
    lines, at, position = [], 0, [0.0, 0.0, 0.0]
    text = program.split("\n")
    for m in moves:
        # a move inside an arc has no end of its own in the text, so the search ahead is short
        for k in range(at, min(at + 80, len(text))):
            trial = list(position)
            for axis, value in re.findall(r"(?<![A-Z])([XYZ])=?([+-]?\d*\.?\d+)", text[k]):
                trial["XYZ".index(axis)] = float(value)
            if trial != position or k == at:
                position = trial
            if max(abs(a - b) for a, b in zip(position, m["end"])) < 0.0015:
                at = k
                break
        lines.append(at)
    return lines


# ---- independent material check -----------------------------------------------------------


@dataclass(frozen=True)
class Grid:
    """Regular height map over the stock."""

    x0: float
    y0: float
    nx: int
    ny: int
    cell: float
    low: float

    @classmethod
    def for_job(cls, job: dict, cell: float | None, margin: float = 0.0) -> "Grid":
        lo, hi = box(job["stock"], "stock bounds")
        width, depth = hi[0] - lo[0] + 2 * margin, hi[1] - lo[1] + 2 * margin
        finest = math.sqrt(width * depth / GRID_LIMIT) * 1.001
        cell = max(number(cell, "cell size", 0.001, 100), finest) if cell else max(finest, max(width, depth) / 300)
        return cls(
            lo[0] - margin, lo[1] - margin, math.ceil(width / cell - 1e-9), math.ceil(depth / cell - 1e-9), cell, lo[2]
        )

    def point(self, i: int, j: int, z: float) -> Point:
        return self.x0 + (i + 0.5) * self.cell, self.y0 + (j + 0.5) * self.cell, float(z)

    def window(self, x0: float, x1: float, y0: float, y1: float) -> tuple[slice, slice]:
        a, b = (max(0, math.floor((v - o) / self.cell)) for v, o in ((x0, self.x0), (y0, self.y0)))
        return slice(a, max(a, min(self.nx, math.ceil((x1 - self.x0) / self.cell) + 1))), slice(
            b, max(b, min(self.ny, math.ceil((y1 - self.y0) / self.cell) + 1))
        )

    def centres(self, w: tuple[slice, slice]) -> tuple[np.ndarray, np.ndarray]:
        return (self.x0 + (np.arange(w[0].start, w[0].stop) + 0.5) * self.cell)[:, None], (
            self.y0 + (np.arange(w[1].start, w[1].stop) + 0.5) * self.cell
        )[None, :]

    def raster(self, vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
        """Highest point of the triangles over each cell centre."""
        out = np.full((self.nx, self.ny), -np.inf)
        for a, b, c in vertices[triangles]:
            area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if abs(area) < 1e-12:
                continue
            w = self.window(min(a[0], b[0], c[0]), max(a[0], b[0], c[0]), min(a[1], b[1], c[1]), max(a[1], b[1], c[1]))
            x, y = self.centres(w)
            u = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / area
            v = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / area
            z = np.where(
                (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9), a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]), -np.inf
            )
            out[w] = np.maximum(out[w], z)
        return out

    def part_height(self, part: dict) -> np.ndarray:
        height = self.raster(*_mesh(part, min(0.02, self.cell / 4)))
        return np.where(np.isfinite(height), height, self.low)

    def face_contacts(self, part: dict, name: str, radius: float) -> np.ndarray:
        """Tip heights at which a falling ball touches the inside of the named face."""
        from .part_features import face_key
        from .part_view import view_of

        tip = np.full((self.nx, self.ny), -np.inf)
        for f in face_key(view_of(part), name):
            points, triangles = f.tessellate(0.01, 0.1)
            corners, index = np.array([p.toTuple() for p in points]), np.array(triangles, int)
            tip = np.maximum(tip, drop_heights(self, corners, index, radius, True, edges=False))
        return tip

    def face_zone(self, part: dict, name: str) -> np.ndarray:
        """Cells from which the named face is the first thing seen from above."""
        from .part_features import face_key
        from .part_view import view_of

        top = np.full((self.nx, self.ny), -np.inf)
        for f in face_key(view_of(part), name):
            points, triangles = f.tessellate(min(0.05, self.cell / 4), 0.1)
            top = np.maximum(top, self.raster(np.array([p.toTuple() for p in points]), np.array(triangles, int)))
        return np.isfinite(top) & (top >= self.part_height(part) - 0.02)


def _tool_heights(
    grid: Grid, w: tuple[slice, slice], a: np.ndarray, b: np.ndarray, radius: float, ball: bool
) -> np.ndarray:
    """Lowest height of the tool surface over each cell during one straight move."""
    x, y = grid.centres(w)
    step = b - a
    length = math.hypot(step[0], step[1])
    dx, dy = x - a[0], y - a[1]
    if length < 1e-9:
        gap = dx * dx + dy * dy
        z = min(a[2], b[2])
        lift = radius - np.sqrt(np.maximum(radius * radius - gap, 0)) if ball else 0.0
        return np.where(gap <= radius * radius, z + lift, np.inf)
    along = (dx * step[0] + dy * step[1]) / length
    side = (dx * step[1] - dy * step[0]) ** 2 / length**2
    half = np.sqrt(np.maximum(radius * radius - side, 0))
    first, last = np.clip(along - half, 0, length), np.clip(along + half, 0, length)
    touched = (side <= radius * radius) & (along + half >= 0) & (along - half <= length)
    slope = step[2] / length
    if not ball:
        z = a[2] + slope * (first if slope > 0 else last)
        return np.where(touched, z, np.inf)
    # the tilted cylinder of a ball path: exact lowest point, held inside the move
    best = np.clip(along + (half * -slope / math.sqrt(1 + slope * slope)), first, last)
    gap = side + (along - best) ** 2
    return np.where(touched, a[2] + slope * best + radius - np.sqrt(np.maximum(radius * radius - gap, 0)), np.inf)


def tap_operations(job: dict) -> set[int]:
    """Lines that cut threads. The part model has no thread shape, so they take no material in the checks."""
    return {k for k, o in enumerate(job["operations"]) if o.get("cycle") == "tap"}


def _cutting_heights(grid: Grid, w: tuple[slice, slice], a: np.ndarray, b: np.ndarray, tool: Tool) -> np.ndarray:
    """Lowest height of the cutting edges over each cell; pointed tools rise with the distance from the path."""
    z = _tool_heights(grid, w, a, b, tool.radius, tool.kind == "ball_end")
    if tool.tip_height <= 0 or tool.kind == "ball_end":
        return z
    x, y = grid.centres(w)
    step = b - a
    flat = step[0] ** 2 + step[1] ** 2
    share = np.clip(((x - a[0]) * step[0] + (y - a[1]) * step[1]) / flat, 0, 1) if flat > 1e-18 else 0.0
    gap = np.hypot(x - a[0] - share * step[0], y - a[1] - share * step[1])
    low = a[2] + share * step[2] if flat > 1e-18 else min(a[2], b[2])
    rise = np.clip(gap - tool.tip_radius, 0, None) / math.tan(math.radians(tool.tip_angle / 2))
    return np.where(np.isfinite(z), low + rise, np.inf)


def cut_height_map(
    plan: dict, tools: dict[int, Tool], grid: Grid, height: np.ndarray, tolerance: float, no_cut: set[int] = frozenset()
) -> tuple[list[dict], dict[int, float]]:
    """Take the material of every move from a height map and list what must not happen. ``height`` is changed."""
    findings: list[dict] = []
    removed: dict[int, float] = {}
    previous, top = np.array(plan["start"], float), float(height.max(initial=-1e9))
    note = lambda index, m, failure, depth: findings.append(
        {"move": index, "operation": m["operation"], "failure": failure, "depth_mm": float(depth)}
    )
    for index, m in enumerate(plan["moves"]):
        end, tool = np.array(m["end"], float), tools[m["tool"]]
        low, high = np.minimum(previous, end), np.maximum(previous, end)
        if low[2] < top and m["operation"] not in no_cut:
            w = grid.window(low[0] - tool.radius, high[0] + tool.radius, low[1] - tool.radius, high[1] + tool.radius)
            z = _cutting_heights(grid, w, previous, end, tool)
            before = height[w]
            depth = float((before - z).max(initial=-np.inf))
            if m["kind"] == "rapid" and depth > tolerance:
                note(index, m, "rapid_through_material", depth)
            if m["kind"] == "cut" and z.size:
                if depth > tool.flute + tolerance:
                    note(index, m, "deeper_than_cutting_length", depth)
                after = np.minimum(before, z)
                removed[m["operation"]] = (
                    removed.get(m["operation"], 0.0) + float((before - after).sum()) * grid.cell**2
                )
                height[w] = after
            if low[2] + tool.length < top:
                reach = max(tool.radius, tool.holder_radius)
                w = grid.window(low[0] - reach, high[0] + reach, low[1] - reach, high[1] + reach)
                holder = _tool_heights(grid, w, previous, end, tool.holder_radius, False) + tool.length
                depth = float((height[w] - holder).max(initial=-np.inf))
                if depth > tolerance:
                    note(index, m, "holder_in_material", depth)
        previous = end
    return findings, removed


def verify_program(job: dict, cell_mm: float | None = None, tolerance_mm: float = 0.05) -> dict:
    """Cut the stock move by move and compare the result with the part."""
    plan = plan_program(job)
    require(bool(plan["moves"]), plan["program_note"] or "The program has no moves")
    require(
        not any("axis" in m for m in plan["moves"]),
        "The material check covers vertical tools only; switch the five-axis operations off",
    )
    tolerance = number(tolerance_mm, "tolerance", 0.001, 10)
    tools, grid = job_tools(job), Grid.for_job(job, cell_mm)
    lo, hi = box(job["stock"], "stock bounds")
    height = np.full((grid.nx, grid.ny), float(hi[2]))
    first = height.copy()
    findings, removed = cut_height_map(plan, tools, grid, height, tolerance, tap_operations(job))
    result = {
        "cell_mm": grid.cell,
        "grid": [grid.nx, grid.ny],
        "origin": [grid.x0, grid.y0],
        "findings": findings[:200],
        "finding_count": len(findings),
        "removed_mm3": float((first - height).sum() * grid.cell**2),
        "removed_by_operation": {str(k): v for k, v in removed.items()},
        "job_sha256": digest(job),
        "qualified_for_machine": False,
        "scope": "vertical tools on a height map; undercuts are not seen and details smaller than one cell can be missed",
    }
    if isinstance(job.get("part"), dict):
        part = grid.part_height(job["part"])
        # one neighbour cell is allowed at steep walls, where a cell centre can fall on either side
        gouge = ndimage.minimum_filter(part, 3) - height
        rest = height - ndimage.maximum_filter(part, 3)
        # below the stock there is nothing left to compare
        result.update(
            gouge_mm=float(max(gouge.max(), 0)),
            gouge_cells=int((gouge > tolerance).sum()),
            rest_mm=float(max(rest.max(), 0)),
            rest_cells=int((rest > tolerance).sum()),
            rest_mm3=float(np.maximum(height - part, 0).sum() * grid.cell**2),
            part_height=_pack(part),
            finished=bool((rest <= tolerance).all()),
            gouge_free=bool((gouge <= tolerance).all()),
            part_inside_stock=bool(part.max() <= hi[2] + 1e-6),
        )
    result["safe"] = not findings and result.get("gouge_free", True) and plan["screen_pass"]
    return clean(result)


def _pack(values: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(values, "<f4").tobytes()).decode("ascii")


# ---- proposals from the model -----------------------------------------------------------


def propose_job(part: dict, margin_mm: float = 2.0) -> dict:
    """A first job for a part: stock, tools, roughing, floors and holes. The planner reviews every line."""
    from .scene import model_scene

    scene = model_scene(part)
    (x0, y0, z0), (x1, y1, z1) = scene["properties"]["bounds_mm"]
    margin = number(margin_mm, "stock margin", 0, 200)
    stock = [[x0 - margin, y0 - margin, z0], [x1 + margin, y1 + margin, z1 + min(margin, 2)]]
    holes: dict[float, dict] = {}
    for f in scene["faces"]:
        if f["type"] == "CYLINDER" and f["inside"] and abs(abs(f["axis"][2]) - 1) < 1e-6:
            holes.setdefault(round(2 * f["radius"], 4), {"points": {}})["points"][
                round(f["axis_at"][0], 4), round(f["axis_at"][1], 4)
            ] = f["name"]
    size = min(x1 - x0, y1 - y0)
    mill = max(2.0, min(20.0, float(round(size / 6))))
    height = z1 - z0
    length = height + margin + 15
    tools = [
        {
            "id": 1,
            "name": f"End mill {mill:g}",
            "kind": "flat_end",
            "diameter_mm": mill,
            "flute_mm": length,
            "length_mm": length,
            "holder_radius_mm": max(12.0, mill),
            "holder_length_mm": 40,
            "feed_mm_min": 600,
            "plunge_mm_min": 200,
            "rpm": 6000,
        }
    ]
    operations = [
        {
            "id": "op1",
            "name": "Rough the part",
            "strategy": "adaptive",
            "tool": 1,
            "stepdown": round(min(mill / 2, height / 2), 3),
            "allowance": 0,
        }
    ]
    for diameter, row in sorted(holes.items()):
        if diameter > 25:
            continue
        number_ = len(tools) + 1
        tools.append(
            {
                "id": number_,
                "name": f"Drill {diameter:g}",
                "kind": "drill",
                "diameter_mm": diameter,
                "flute_mm": length,
                "length_mm": length,
                "holder_radius_mm": max(10.0, diameter),
                "holder_length_mm": 40,
                "feed_mm_min": 150,
                "plunge_mm_min": 150,
                "rpm": 2500,
            }
        )
        depth = min(min(e["bottom"] for e in _hole_ends(scene, name)) for name in row["points"].values())
        operations.append(
            {
                "id": f"op{len(operations) + 1}",
                "name": f"Drill {len(row['points'])} × {diameter:g}",
                "strategy": "drill",
                "tool": number_,
                "holes": [list(p) for p in row["points"]],
                "depth": depth,
                "stepdown": max(0.5, diameter),
            }
        )
    return clean(
        {
            "name": part.get("name", "part"),
            "part": part,
            "source_model_sha256": digest(part),
            "stock": stock,
            "machine": [[x0 - 200, y0 - 200, z0 - 100], [x1 + 200, y1 + 200, z1 + 300]],
            "safe_z": stock[1][2] + 10,
            "rapid": 5000,
            "fixtures": [],
            "tools": tools,
            "operations": operations,
        }
    )


def _hole_ends(scene: dict, name: str) -> list[dict]:
    """Lowest edge height of a hole face, from the drawn edges."""
    lines = np.frombuffer(base64.b64decode(scene["lines"]), "<f4").reshape(-1, 3)
    rows = [lines[e["first"] : e["first"] + e["count"], 2] for e in scene["edges"] if name in e["name"].split("|")]
    return (
        [{"bottom": float(min(r.min() for r in rows))}]
        if rows
        else [{"bottom": scene["properties"]["bounds_mm"][0][2]}]
    )


def with_defaults(job: dict) -> dict:
    """A copy of an older job in the form of the 3D screen."""
    out = deepcopy(job)
    if "tools" not in out:
        tool = next(iter(job_tools(out).values()))
        out["tools"] = [
            {
                "id": tool.id,
                "name": tool.name,
                "kind": tool.kind,
                "diameter_mm": tool.diameter,
                "flute_mm": tool.flute,
                "length_mm": tool.length,
                "holder_radius_mm": tool.holder_radius,
                "holder_length_mm": tool.holder_length,
                "feed_mm_min": tool.feed,
                "plunge_mm_min": tool.plunge,
                "rpm": tool.rpm,
            }
        ]
        for i, op in enumerate(out["operations"]):
            op.update(tool=tool.id, id=op.get("id", f"op{i + 1}"), name=op.get("name", op["strategy"].capitalize()))
    return out
