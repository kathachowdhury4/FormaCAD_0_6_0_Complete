"""Bodies from a sketch that is turned about a line, moved along a path, or joined with further outlines.

All sizes are in the coordinates of the sketch: two in its plane and the third along its normal.
"""

from __future__ import annotations

import math

import cadquery as cq
import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_RightCorner, BRepBuilderAPI_Transformed
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipeShell, BRepOffsetAPI_ThruSections

from .cad import profile_regions, profile_wire
from .core import InputError, number, require, vector

KINDS = ("turned", "swept", "lofted")


def surface_solid(row: dict) -> cq.Shape:
    """Solid of a turned, swept or lofted sketch in the local plane."""
    kind = row["type"]
    try:
        solids = {"turned": _turned, "swept": _swept, "lofted": _lofted}[kind](row)
    except InputError:
        raise
    except Exception as exc:
        raise InputError(f"The {kind} body cannot be made with these outlines") from exc
    return solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)


def _regions(row: dict) -> list:
    loops = row.get("loops")
    require(isinstance(loops, list) and 1 <= len(loops) <= 60, "The sketch needs at least one closed shape")
    return profile_regions(loops)


def _outline(loop: dict) -> np.ndarray:
    if "points" in loop:
        return np.array(loop["points"], float)
    t = np.linspace(0, 2 * math.pi, 73)
    return np.array(loop["center"]) + loop["radius"] * np.column_stack([np.cos(t), np.sin(t)])


def _turned(row: dict) -> list[cq.Shape]:
    axis = row.get("axis") or {}
    at = np.array(vector(axis.get("at", (0, 0)), 2, "point on the axis"))
    way = np.array(vector(axis.get("way", (0, 1)), 2, "direction of the axis"))
    require(np.linalg.norm(way) > 1e-9, "The axis needs a direction")
    way = way / np.linalg.norm(way)
    angle = number(row.get("angle", 360), "angle", 0.1, 360)
    side = np.concatenate([(_outline(q) - at) @ np.array([-way[1], way[0]]) for q in row["loops"]])
    require(
        side.min() > -1e-7 or side.max() < 1e-7, "The sketch lies on both sides of the axis. Move the axis to its edge."
    )
    a, b = (cq.Vector(*at, 0), cq.Vector(*(at + way), 0))
    return [cq.Solid.revolve(outer, holes, angle, a, b) for outer, holes in _regions(row)]


def _swept(row: dict) -> list[cq.Shape]:
    points = row.get("path")
    require(isinstance(points, list) and 2 <= len(points) <= 100, "The path needs 2 to 100 points")
    points = [vector(q, 3, "point of the path") for q in points]
    require(
        all(math.dist(a, b) > 1e-6 for a, b in zip(points, points[1:], strict=False)),
        "Two points of the path are equal",
    )
    first = np.subtract(points[1], points[0])
    require(abs(first[2]) > 1e-6 * np.linalg.norm(first), "The path must leave the plane of the sketch")
    smooth = row.get("smooth", True)
    require(type(smooth) is bool, "smooth must be true or false")
    vectors = [cq.Vector(*q) for q in points]
    path = cq.Wire.assembleEdges([smooth_path(points)]) if smooth and len(points) > 2 else cq.Wire.makePolygon(vectors)
    out = []
    for outer, holes in _regions(row):
        body = _pipe(outer, path, smooth)
        for hole in holes:
            body = body.cut(_pipe(hole, path, smooth))
        out += body.Solids()
    return out


def smooth_path(points: list) -> cq.Edge:
    """Curve through all points that starts square to the sketch, so the first cross-section is the sketch itself."""
    start = cq.Vector(0, 0, math.copysign(1, points[1][2] - points[0][2]))
    last = np.subtract(points[-1], points[-2])
    return cq.Edge.makeSpline(
        [cq.Vector(*q) for q in points], tangents=[start, cq.Vector(*(last / np.linalg.norm(last)))]
    )


def _pipe(wire: cq.Wire, path: cq.Wire, smooth: bool) -> cq.Shape:
    maker = BRepOffsetAPI_MakePipeShell(path.wrapped)
    maker.SetTransitionMode(BRepBuilderAPI_Transformed if smooth else BRepBuilderAPI_RightCorner)
    maker.SetMode(False)  # turns as little as possible along the path
    maker.Add(wire.wrapped, False, False)
    maker.Build()
    require(maker.IsDone() and maker.MakeSolid(), "The sketch cannot follow this path; use wider curves")
    return cq.Shape.cast(maker.Shape())


def _lofted(row: dict) -> list[cq.Shape]:
    sections = row.get("sections")
    require(isinstance(sections, list) and 1 <= len(sections) <= 30, "Add at least one further outline")
    loops = row.get("loops")
    require(isinstance(loops, list) and len(loops) == 1, "A loft starts from exactly one closed shape")
    heights = [0.0] + [number(s.get("height"), "height of an outline", -1e5, 1e5) for s in sections]
    steps = np.diff(heights)
    require(bool((steps > 1e-6).all() or (steps < -1e-6).all()), "The outlines must follow each other in height")
    ruled = row.get("ruled", False)
    require(type(ruled) is bool, "ruled must be true or false")
    maker = BRepOffsetAPI_ThruSections(True, ruled, 1e-6)
    maker.CheckCompatibility(True)
    for loop, height in zip([loops[0], *(s.get("loop") for s in sections)], heights, strict=True):
        wire = profile_wire(loop)
        maker.AddWire(wire.translate(cq.Vector(0, 0, height)).wrapped)
    maker.Build()
    require(maker.IsDone(), "These outlines cannot be joined")
    return cq.Shape.cast(maker.Shape()).Solids()
