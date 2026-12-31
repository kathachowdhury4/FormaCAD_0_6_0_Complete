"""Bounded planar trochoidal centerline proposal for a straight slot."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number


def straight_slot_trochoid(
    slot_length_mm,
    slot_width_mm,
    tool_radius_mm,
    loop_radius_mm,
    maximum_pitch_mm,
    chord_tolerance_mm=0.01,
    wall_allowance_mm=0,
    feed_mm_min=500,
    normal_acceleration_mm_s2=500,
):
    """Generate continuous forward-advanced loops inside a rectangle.

    x=x0+p*theta/(2*pi)+R*sin(theta), y=R*cos(theta). Independent
    second-derivative bound gives chord error <= R*dtheta^2/8.
    Conservative rectangle containment also applies to each straight chord.
    """
    length = number(slot_length_mm, "slot length", 0.01, 1e6)
    width = number(slot_width_mm, "slot width", 0.01, 1e6)
    tool = number(tool_radius_mm, "tool radius", 0.001, 1e5)
    R = number(loop_radius_mm, "loop radius", 1e-4, 1e5)
    pitch = number(maximum_pitch_mm, "maximum pitch", 1e-4, 1e5)
    chord = number(chord_tolerance_mm, "chord tolerance", 1e-6, 10)
    allowance = number(wall_allowance_mm, "wall allowance", 0, 1e5)
    feed = number(feed_mm_min, "requested feed", 0.01, 1e6)
    accel = number(normal_acceleration_mm_s2, "normal acceleration", 0.01, 1e7)
    margin = tool + allowance + R
    require(width / 2 >= margin and length > 2 * margin, "Cutter envelope cannot fit slot")
    length_travel = length - 2 * margin
    loops = int(math.ceil(length_travel / pitch))
    require(loops <= 5000, "Loop count budget")
    actual_pitch = length_travel / loops
    advance = actual_pitch / (2 * math.pi)
    # Bound speed away from zero; exact equality is a cycloidal cusp.
    lower_speed = abs(R - advance)
    require(lower_speed >= 1e-5 * max(R, advance), "Near-cusp trochoid; change pitch/radius")
    divisions = max(12, int(math.ceil(2 * math.pi / math.sqrt(8 * chord / R))))
    require(loops * divisions + 1 <= 150000, "Toolpath sample budget")
    th = np.linspace(0, 2 * math.pi * loops, loops * divisions + 1)
    coords = np.column_stack((margin + advance * th + R * np.sin(th), R * np.cos(th)))
    # |curvature| <= |r''|/|r'|^2; conservative for every phase.
    kappa = R / lower_speed**2
    speed_cap = 60 * math.sqrt(accel / kappa)
    xlo = float(coords[:, 0].min() - tool)
    xhi = float(coords[:, 0].max() + tool)
    ylo = float(coords[:, 1].min() - tool)
    yhi = float(coords[:, 1].max() + tool)
    return {
        "points_mm": coords,
        "loop_count": loops,
        "pitch_mm": actual_pitch,
        "chord_error_bound_mm": R * (2 * math.pi / divisions) ** 2 / 8,
        "curvature_upper_per_mm": kappa,
        "feed_cap_mm_min": min(feed, speed_cap),
        "polyline_length_mm": float(np.sum(np.linalg.norm(np.diff(coords, axis=0), axis=1))),
        "continuous_tool_envelope_bounds_mm": [[allowance, -R - tool], [length - allowance, R + tool]],
        "sampled_tool_envelope_bounds_mm": [[xlo, ylo], [xhi, yhi]],
        "slot_containment_screen": True,
        "release_authorized": False,
        "scope": "straight rectangular slot planar continuous centerline; no entry, axial passes, computed material engagement, controller or machine qualification",
    }
