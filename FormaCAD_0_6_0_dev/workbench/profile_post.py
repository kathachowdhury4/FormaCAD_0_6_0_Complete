"""Explicit neutral NC profile emission with independent modal replay audit."""

from __future__ import annotations
import numpy as np
from .core import require, number, integer, vector
from .nc import AXES
from .motion_depth import nc_trace_match


def verified_linear_post(
    moves, profile, start=None, position_tolerance_mm=0.001, rotary_tolerance_deg=0.001, feed_tolerance=0.01
):
    """Offline absolute or incremental mm/inch linear NC preview.

    A profile only selects supported neutral modal syntax, not a proprietary
    controller. Incremental coordinates compensate previous rounding errors.
    """
    require(isinstance(moves, list) and 1 <= len(moves) <= 10000, "Post motion count")
    require(
        isinstance(profile, dict)
        and set(profile)
        <= {"units", "distance_mode", "axes", "coordinate_precision", "feed_precision", "line_numbers"},
        "Unknown profile field",
    )
    units = profile.get("units", "mm")
    mode = profile.get("distance_mode", "absolute")
    require(units in ("mm", "inch") and mode in ("absolute", "incremental"), "Post modal profile")
    axes = profile.get("axes", "XYZABC")
    require(
        isinstance(axes, str) and 1 <= len(axes) <= 6 and len(set(axes)) == len(axes) and set(axes) <= set(AXES),
        "Axis whitelist",
    )
    prec = integer(profile.get("coordinate_precision", 5), "coordinate decimals", 3, 6)
    fp = integer(profile.get("feed_precision", 4), "feed decimals", 2, 6)
    numbered = profile.get("line_numbers", False)
    require(type(numbered) is bool, "Line numbering flag")
    scale = np.array([25.4 if units == "inch" else 1.0] * 3 + [1.0] * 3)
    initial = np.array(vector(start or [0] * 6, 6, "initial axis pose"))
    actual = initial.copy()
    pos_tol = number(position_tolerance_mm, "position tolerance", 1e-8, 10)
    rot_tol = number(rotary_tolerance_deg, "rotary tolerance", 1e-8, 10)
    ft = number(feed_tolerance, "feed tolerance", 0, 100)
    lines = [
        "(OFFLINE PROFILE PREVIEW - NOT MACHINE QUALIFIED)",
        ("G20" if units == "inch" else "G21") + " " + ("G90" if mode == "absolute" else "G91") + " G17 G94 G54",
    ]
    last_tool = None
    last_rpm = None
    last_dir = None
    for op in moves:
        end = np.array(vector(op["end"], 6, "axis pose"))
        kind = op["kind"]
        require(kind in ("rapid", "feed"), "Unsupported move")
        tool = integer(op.get("tool", 1), "tool", 1, 9999)
        rpm = number(op.get("rpm", 3000), "rpm", 1, 1e6)
        direction = op.get("spindle_direction", "cw")
        require(direction in ("cw", "ccw"), "Spindle direction")
        if tool != last_tool:
            lines.extend(["M5", f"T{tool} M6", f"S{rpm:.3f} " + ("M3" if direction == "cw" else "M4")])
        elif direction != last_dir:
            lines.extend(["M5", f"S{rpm:.3f} " + ("M3" if direction == "cw" else "M4")])
        elif rpm != last_rpm:
            lines.append(f"S{rpm:.3f}")
        last_tool, last_rpm, last_dir = tool, rpm, direction
        text = ["G0" if kind == "rapid" else "G1"]
        for i, key in enumerate(AXES):
            if key not in axes:
                require(abs(end[i] - initial[i]) < 1e-12, "Motion requested on disabled axis")
                continue
            value = (end[i] if mode == "absolute" else end[i] - actual[i]) / scale[i]
            formatted = f"{value:.{prec}f}"
            rounded = float(formatted) * scale[i]
            actual[i] = rounded if mode == "absolute" else actual[i] + rounded
            text.append(key + formatted)
        if kind == "feed":
            feed = number(op["feed"], "feed mm/min", 0.01, 1e6)
            text.append(f"F{feed / scale[0]:.{fp}f}")
        lines.append(" ".join(text))
    lines += ["M5", "M30"]
    if numbered:
        lines = [line if line.startswith("(") else f"N{i * 10} {line}" for i, line in enumerate(lines, 1)]
    program = "\n".join(lines) + "\n"
    audit = nc_trace_match(
        program,
        moves,
        start=initial.tolist(),
        position_tolerance_mm=pos_tol,
        rotary_tolerance_deg=rot_tol,
        feed_tolerance=ft,
    )
    return {
        "program": program,
        "profile": {
            "units": units,
            "distance_mode": mode,
            "axes": axes,
            "coordinate_precision": prec,
            "feed_precision": fp,
            "line_numbers": numbered,
        },
        "audit": audit,
        "matches_requested_trace": audit["matches"],
        "scope": "neutral supported RS-274 linear profile only; unit/modal replay, not machine-specific post, kinematics, collision or controller validation",
        "release_authorized": False,
    }
