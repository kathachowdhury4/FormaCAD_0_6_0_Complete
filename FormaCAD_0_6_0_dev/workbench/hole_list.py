"""Round holes of a part: axis, steps of diameter, depth, and whether they go through."""

from __future__ import annotations

from dataclasses import dataclass

import cadquery as cq
import numpy as np

from .part_store import BuiltPart


@dataclass(frozen=True)
class Step:
    """One diameter of a hole between two heights along the axis."""

    diameter: float
    low: float
    high: float
    face: str


@dataclass(frozen=True)
class Hole:
    """Steps on one axis. ``axis`` points out of the material at the open side."""

    at: tuple[float, float, float]  # point on the axis at the opening
    axis: tuple[float, float, float]
    steps: tuple[Step, ...]  # from the opening inwards
    through: bool

    @property
    def key(self) -> tuple:
        """Equal for holes of the same size and direction."""
        top = self.steps[0].high
        sizes = tuple((round(s.diameter, 4), round(top - s.low, 4)) for s in self.steps)
        return (sizes, self.through, tuple(np.round(np.abs(self.axis), 6)))

    def words(self) -> str:
        """Callout: the diameters from the opening inwards with their depth."""
        from .drawing_marks import plain

        parts, top = [], self.steps[0].high
        for i, step in enumerate(self.steps):
            last = i == len(self.steps) - 1
            depth = "through" if last and self.through else f"{plain(top - step.low)} deep"
            parts.append(f"Ø{plain(step.diameter)} {'' if depth == 'through' else '× '}{depth}")
        return ", ".join(parts)


def holes_of(part: BuiltPart) -> list[Hole]:
    rows: dict[tuple, list[Step]] = {}
    lines: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    for face in part.scene["faces"]:
        if face["type"] != "CYLINDER" or not face["inside"]:
            continue
        solid_face = part.solid.names[face["name"]][face["piece"]]
        if not _full_turn(solid_face):
            continue
        axis = np.array(face["axis"])
        axis = axis * np.sign(axis[int(np.argmax(np.abs(axis)))])
        foot = np.array(face["axis_at"]) - axis * (np.array(face["axis_at"]) @ axis)
        key = tuple(np.round([*axis, *foot], 4) + 0.0)
        along = [np.array(v.toTuple()) @ axis for v in solid_face.Vertices()]
        rows.setdefault(key, []).append(Step(2 * face["radius"], min(along), max(along), face["name"]))
        lines[key] = (foot, axis)
    holes = []
    for key, steps in rows.items():
        holes += _split(part, *lines[key], steps)
    return sorted(holes, key=lambda h: (h.key, tuple(np.round(h.at, 4))))


def _full_turn(face: cq.Face) -> bool:
    turn = sum(e.Length() / e.radius() for e in face.Edges() if e.geomType() == "CIRCLE" and e.radius() > 0)
    return bool(turn > 2 * np.pi - 1e-3)


def _split(part: BuiltPart, foot: np.ndarray, axis: np.ndarray, steps: list[Step]) -> list[Hole]:
    """Steps that follow each other without a gap are one hole."""
    steps = sorted(steps, key=lambda s: s.low)
    groups = [[steps[0]]]
    for step in steps[1:]:
        if step.low - groups[-1][-1].high < 1e-4:
            groups[-1].append(step)
        else:
            groups.append([step])
    holes = []
    for group in groups:
        low, high = group[0].low, group[-1].high
        open_low = not _filled(part, foot + axis * (low - 1e-3 * (high - low)))
        open_high = not _filled(part, foot + axis * (high + 1e-3 * (high - low)))
        # a stepped through hole is described from its wide side
        upward = open_high and not (open_low and group[0].diameter > group[-1].diameter)
        way = axis if upward else -axis
        row = group[::-1] if upward else [Step(s.diameter, -s.high, -s.low, s.face) for s in group]
        top = foot + axis * (high if upward else low)
        holes.append(Hole(tuple(top), tuple(way), tuple(row), open_low and open_high))
    return holes


def _filled(part: BuiltPart, point: np.ndarray) -> bool:
    return any(s.isInside(cq.Vector(*point.tolist()), 1e-6) for s in part.shape.Solids())
