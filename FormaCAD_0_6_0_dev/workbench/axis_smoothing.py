"""Simultaneous five-axis finishing with a guided tool axis.

The axis leans forward and sideways against the surface normal by two angles that the user gives, and it never
leaves a cone around the setup direction. Where shank or holder would touch the part or a clamp, the axis turns
away by the smallest angle that is free. Then the directions are averaged along the path, as far as everything
stays free. The ball always touches the same point, so the shape of the surface does not change.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .core import number, require
from .five_axis import _surface
from .machine_model import Machine, _between, _near
from .solid_stock import Solid, solid_of_shape

WIDTHS_MM = (16.0, 8.0, 4.0, 2.0)
CLEARANCE_MM = 0.2
GOUGE_MM = 0.02
SIDEWAYS_LIMIT = 85.0  # the ball still touches with its round part


@dataclass(frozen=True)
class ToolBody:
    """Ball, shank and holder of one tool."""

    ball: float
    length: float
    holder_radius: float
    holder_length: float

    def solids(self) -> tuple[Solid, Solid]:
        start = self.ball * 1.7
        shank = Solid.cylinder(self.length - start, self.ball * 0.985, self.ball * 0.985, 28).translate((0, 0, start))
        wide = self.holder_radius + CLEARANCE_MM
        return shank, Solid.cylinder(self.holder_length, wide, wide, 28).translate((0, 0, self.length))


class Obstacles:
    """Part and clamps as one solid."""

    def __init__(self, shape, fixtures, body: ToolBody):
        self.solid = solid_of_shape(shape, 0.01, 0.15)
        for lo, hi in fixtures:
            size = tuple(float(b) - float(a) for a, b in zip(lo, hi))
            self.solid = self.solid + Solid.cube(size).translate(tuple(float(v) for v in lo))
        self.parts, self.body = body.solids(), body
        inner = max(body.ball - GOUGE_MM, body.ball * 0.9)
        self.ball = Solid.sphere(inner, 40)
        self.high = self.solid.bounding_box()[5]

    def free(self, tip: np.ndarray, axis: np.ndarray) -> bool:
        """Shank and holder stay clear of everything."""
        place = np.column_stack([_between(axis), tip])
        for part in self.parts:
            moved = part.transform(place)
            if _near(moved, self.solid) and (moved ^ self.solid).volume() > 1e-4:
                return False
        return True

    def ball_free(self, centre: np.ndarray) -> bool:
        """The ball does not cut a neighbouring face."""
        moved = self.ball.translate(tuple(float(v) for v in centre))
        return (moved ^ self.solid).volume() <= 1e-4


@dataclass(frozen=True)
class Guide:
    """How the axis is led along the surface; angles in degrees."""

    lead: float
    side: float
    limit: float

    def axis(self, normal: np.ndarray, feed: np.ndarray) -> np.ndarray:
        """Normal turned forward and sideways, kept inside the cone around +Z."""
        t = feed - normal * (feed @ normal)
        t = t / np.linalg.norm(t)
        s = np.cross(normal, t)
        a = normal + math.tan(math.radians(self.lead)) * t + math.tan(math.radians(self.side)) * s
        return self.inside(a / np.linalg.norm(a))

    def inside(self, a: np.ndarray) -> np.ndarray:
        lean = math.degrees(math.acos(np.clip(a[2], -1, 1)))
        if lean <= self.limit:
            return a
        flat = np.array([a[0], a[1], 0.0])
        size = np.linalg.norm(flat)
        flat = flat / size if size > 1e-9 else np.array([1.0, 0, 0])
        r = math.radians(self.limit)
        return math.sin(r) * flat + math.cos(r) * np.array([0, 0, 1.0])

    def others(self, normal: np.ndarray, wanted: np.ndarray) -> list[np.ndarray]:
        """Further axes, nearest to the wanted one first."""
        side = np.cross(wanted, [0, 0, 1.0])
        side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([1.0, 0, 0])
        up = np.cross(side, wanted)
        out = []
        for angle in (6, 12, 20, 30, 42, 56, 70):
            for turn in range(0, 360, 30):
                q, w = math.radians(angle), math.radians(turn)
                a = math.cos(q) * wanted + math.sin(q) * (math.cos(w) * side + math.sin(w) * up)
                if self.allowed(a, normal):
                    out.append(a)
        return out

    def allowed(self, a: np.ndarray, normal: np.ndarray) -> bool:
        return a[2] >= math.cos(math.radians(self.limit)) - 1e-6 and a @ normal >= math.cos(
            math.radians(SIDEWAYS_LIMIT)
        )


def _averaged(points: np.ndarray, axes: np.ndarray, width: float) -> np.ndarray:
    """Weighted mean of the directions along the path."""
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    weight = np.exp(-0.5 * ((way[:, None] - way[None, :]) / width) ** 2)
    out = weight @ axes
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def _kink(points: np.ndarray, axes: np.ndarray) -> float:
    """Largest turn of the tool in degrees for each millimetre of path."""
    if len(points) < 2:
        return 0.0
    step = np.maximum(np.linalg.norm(np.diff(points, axis=0), axis=1), 0.05)
    angle = np.degrees(np.arccos(np.clip((axes[1:] * axes[:-1]).sum(1), -1, 1)))
    return float((angle / step).max())


def rotary_track(machine: Machine, axes: np.ndarray, last: tuple | None) -> list[tuple] | None:
    """Rotary positions along a pass without a jump to the other solution; None when one is out of reach."""
    out = []
    for a in axes:
        found = machine.angles(a, last)
        if found is None:
            return None
        if last is not None and a[2] > 1 - 1e-9:
            # straight above the table its turn is free, so it stays where it is
            found = (last[0], *found[1:])
        out.append(found)
        last = found
    return out


def plan_guided(
    document: dict,
    face: str,
    body: ToolBody,
    machine: Machine,
    guide: Guide,
    step: float,
    stepover: float,
    fixtures=(),
    point_limit: int = 6000,
) -> dict:
    """Passes over one face with contact point, tip, axis and rotary positions."""
    solid, passes, _ = _surface(document, face, step, stepover)
    require(bool(passes), "The face has no points that can be reached")
    count = sum(map(len, passes))
    require(count <= point_limit, f"The face needs {count} tool points; choose a larger step or step over")
    world = Obstacles(solid.shape, fixtures, body)
    r = body.ball
    out, blocked, lost = [], 0, 0
    before = after = largest = 0.0
    last: tuple | None = None
    for run in passes:
        for piece, bad in _pieces(run, r, world, guide, machine):
            blocked += bad
            if len(piece) < 2:
                lost += len(piece)
                continue
            contact, centre, normal, axes = (np.array([p[k] for p in piece]) for k in range(4))
            before = max(before, _kink(contact, axes))
            axes, angles = _smoothest(contact, centre, normal, axes, r, world, guide, machine, last)
            if angles is None:
                lost += len(piece)
                continue
            after = max(after, _kink(contact, axes))
            last = angles[-1]
            steps = np.abs(np.diff(np.array(angles), axis=0))
            largest = max(largest, float(steps.max()))
            out.append(
                [
                    {"contact": p, "tcp": c - r * a, "axis": a, **{k: float(v) for k, v in zip(machine.axes, q)}}
                    for p, c, a, q in zip(contact, centre, axes, angles)
                ]
            )
    return {
        "status": "complete" if out and not blocked and not lost else "partial" if out else "infeasible",
        "passes": out,
        "blocked": blocked,
        "unreachable": lost,
        "axes": machine.axes,
        "turn_before_deg_mm": before,
        "turn_after_deg_mm": after,
        "largest_rotary_step_deg": largest,
    }


def _pieces(run: list, r: float, world: Obstacles, guide: Guide, machine: Machine):
    """Runs of points with a free axis; each with the number of points left out before it."""
    piece, bad = [], 0
    for p, n, t, _ in run:
        centre = p + r * n
        axis = _free_axis(centre, n, t, r, world, guide, machine) if world.ball_free(centre) else None
        if axis is not None:
            piece.append((p, centre, n, axis))
            continue
        bad += 1
        if piece:
            yield piece, bad
            piece, bad = [], 0
    yield piece, bad


def _free_axis(centre, n, t, r: float, world: Obstacles, guide: Guide, machine: Machine) -> np.ndarray | None:
    wanted = guide.axis(n, t)
    good = lambda a: guide.allowed(a, n) and machine.angles(a) is not None and world.free(centre - r * a, a)
    if good(wanted):
        return wanted
    return next((a for a in guide.others(n, wanted) if good(a)), None)


def _smoothest(contact, centre, normal, axes, r, world: Obstacles, guide: Guide, machine: Machine, last):
    """The strongest averaging that keeps every point free, else the axes as they are."""
    for width in WIDTHS_MM:
        tried = _averaged(contact, axes, width)
        if not all(guide.allowed(a, n) for a, n in zip(tried, normal)):
            continue
        angles = rotary_track(machine, tried, last)
        if angles is not None and all(world.free(c - r * a, a) for c, a in zip(centre, tried)):
            return tried, angles
    return axes, rotary_track(machine, axes, last)


def read_guide(op: dict) -> Guide:
    return Guide(
        number(op.get("lead_deg", 10), "lead angle", -45, 60),
        number(op.get("side_deg", 0), "side angle", -60, 60),
        number(op.get("largest_tilt_deg", 60), "largest tilt", 1, 89),
    )


__all__ = ["Guide", "Obstacles", "ToolBody", "plan_guided", "read_guide", "rotary_track"]
