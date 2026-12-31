"""Pattern placements: linear, rectangular, circular, mirrored and referenced axes, with exclusions."""

from __future__ import annotations
import math
import numpy as np
from OCP.gp import gp_Trsf, gp_Vec, gp_Ax1, gp_Pnt, gp_Dir
from .core import require, number, integer, vector, InputError


def placements(f, tools_axis=None):
    """Return [(instance index, gp_Trsf)] for all instances that are not excluded."""
    layout = f.get("layout", "linear")
    if layout == "mirror":
        return [(1, _mirrored(f))]
    count = integer(f["count"], "pattern count", 1, 100)
    rows = []

    def shift(v):
        t = gp_Trsf()
        t.SetTranslation(gp_Vec(*map(float, v)))
        return t

    if layout in ("linear", "rectangular"):
        pitch = np.array(vector(f["pitch"], 3, "pitch"))
        require(np.linalg.norm(pitch) > 1e-8 or count == 1, "Pattern pitch")
        if layout == "linear":
            require("pitch2" not in f and "count2" not in f, "A second pitch needs the rectangular layout")
        if layout == "linear":
            rows = [shift(i * pitch) for i in range(count)]
        else:
            other = np.array(vector(f["pitch2"], 3, "second pitch"))
            m = integer(f["count2"], "second pattern count", 1, 100)
            require(count * m <= 400, "Pattern instance budget")
            require(
                m == 1
                or count == 1
                or np.linalg.norm(np.cross(pitch, other))
                > 1e-8 * np.linalg.norm(pitch) * max(np.linalg.norm(other), 1e-30),
                "Pattern directions must be independent",
            )
            rows = [shift(i * pitch + j * other) for j in range(m) for i in range(count)]
    elif layout == "circular":
        if "axis_feature" in f:
            require(
                tools_axis is not None and "axis" not in f and "origin" not in f,
                "Axis reference replaces axis and origin",
            )
            origin, axis = tools_axis(f["axis_feature"])
        else:
            origin, axis = vector(f.get("origin", [0, 0, 0]), 3, "origin"), vector(f.get("axis", [0, 0, 1]), 3, "axis")
        require(np.linalg.norm(axis) > 1e-8, "Rotation axis")
        step = number(f.get("step_deg", 360 / count), "angular step", -360, 360)
        require(abs(step) > 1e-8 or count == 1, "Zero angular pitch")
        for i in range(count):
            t = gp_Trsf()
            if i:
                t.SetRotation(gp_Ax1(gp_Pnt(*map(float, origin)), gp_Dir(*map(float, axis))), math.radians(i * step))
            rows.append(t)
    else:
        raise InputError("Unsupported feature pattern layout")
    ex = f.get("exclude_indices", [])
    require(
        isinstance(ex, list) and all(type(j) is int and 0 <= j < len(rows) for j in ex) and len(ex) == len(set(ex)),
        "Invalid pattern exclusions",
    )
    return [(i, t) for i, t in enumerate(rows) if i not in ex]


def _mirrored(f):
    """Mirror image at a plane parallel to two axes, at a given place."""
    from OCP.gp import gp_Ax2

    plane = f.get("plane", "YZ")
    require(plane in ("XY", "YZ", "XZ"), "Mirror plane")
    at = number(f.get("at", 0), "mirror position", -1e6, 1e6)
    normal = [0.0 if k in plane else 1.0 for k in "XYZ"]
    t = gp_Trsf()
    t.SetMirror(gp_Ax2(gp_Pnt(*(at * n for n in normal)), gp_Dir(*normal)))
    return t
