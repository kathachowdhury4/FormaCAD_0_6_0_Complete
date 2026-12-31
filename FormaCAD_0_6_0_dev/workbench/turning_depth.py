"""Bounded axisymmetric grooving and ideal threading geometry proposals."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, integer, vector


def radial_groove(
    stock_diameter_mm,
    stock_z_mm,
    groove_z_mm,
    root_diameter_mm,
    insert_width_mm,
    max_radial_pass_mm,
    axial_overlap=0.25,
    wall_allowance_mm=0,
    root_allowance_mm=0,
):
    """Plunge a rectangular insert at overlapping locations with radius steps.

    Stock and feature are axial intervals in mm. No corner radius, workholding,
    insert relief, deflection, chip evacuation or cutting feed is inferred.
    """
    R = number(stock_diameter_mm, "stock diameter", 0.01, 1e5) / 2
    root = number(root_diameter_mm, "root diameter", 0.01, 2 * R) / 2
    z0, z1 = vector(stock_z_mm, 2, "stock axial span")
    a, b = vector(groove_z_mm, 2, "groove axial span")
    require(z0 <= a < b <= z1, "Groove outside stock")
    w = number(insert_width_mm, "insert width", 0.001, 1e4)
    step = number(max_radial_pass_mm, "radial pass", 0.001, 1e4)
    overlap = number(axial_overlap, "axial overlap fraction", 0, 0.95)
    wall = number(wall_allowance_mm, "wall allowance", 0, 1e4)
    radial = number(root_allowance_mm, "root allowance", 0, R)
    left = a + wall
    right = b - wall
    finish = root + radial
    require(right - left >= w and finish < R, "Insert cannot fit remaining groove")
    travel = max(0.0, right - left - w)
    nx = max(1, int(math.ceil(travel / (w * (1 - overlap)))) + 1 if travel else 1)
    nr = int(math.ceil((R - finish) / step))
    require(nx * nr <= 20000, "Groove pass budget")
    centers = np.linspace(left + w / 2, right - w / 2, nx)
    radii = np.linspace(R, finish, nr + 1)[1:]
    cuts = [
        {
            "z_center_mm": float(z),
            "radius_start_mm": R if i == 0 else float(radii[i - 1]),
            "radius_end_mm": float(r),
            "insert_interval_mm": [float(z - w / 2), float(z + w / 2)],
        }
        for i, r in enumerate(radii)
        for z in centers
    ]
    return {
        "passes": cuts,
        "axial_centers_mm": centers,
        "radial_levels_mm": radii,
        "finished_radius_mm": finish,
        "removed_annular_volume_mm3": math.pi * (R**2 - finish**2) * (right - left),
        "scope": "rectangular axisymmetric groove envelope, ideal full-width radial plunges; no complete entry/retract moves, machine post or cutting qualification",
        "release_authorized": False,
    }


def thread_helix(
    major_diameter_mm,
    root_diameter_mm,
    pitch_mm,
    axial_span_mm,
    starts=1,
    hand="right",
    radial_passes=5,
    chord_tolerance_mm=0.02,
    spindle_rpm=300,
):
    """Ideal cylindrical helical centerline tracks for multi-start threading.

    Each track has lead = pitch * starts and phase shifts 2*pi/starts.
    Radius-depth passes partition the requested depth; no insert geometry or
    CNC threading cycle is emitted.
    """
    R = number(major_diameter_mm, "major diameter", 0.01, 1e5) / 2
    r = number(root_diameter_mm, "root diameter", 0.01, 2 * R) / 2
    require(r < R, "Thread depth must be positive")
    pitch = number(pitch_mm, "pitch", 0.001, 1e4)
    a, b = vector(axial_span_mm, 2, "axial span")
    require(b > a, "Increasing axial span required")
    count = integer(starts, "thread starts", 1, 16)
    passes = integer(radial_passes, "radial passes", 1, 100)
    require(hand in ("left", "right"), "Thread hand")
    sign = 1 if hand == "right" else -1
    chord = number(chord_tolerance_mm, "chord tolerance", 1e-6, 10)
    rpm = number(spindle_rpm, "spindle speed", 0.01, 1e5)
    lead = pitch * count
    turns = (b - a) / lead
    angle = 2 * math.pi * turns
    n = max(1, int(math.ceil(angle / min(math.pi / 6, math.sqrt(8 * chord / R)))))
    require((n + 1) * count * passes <= 150000, "Thread sample budget")
    theta = np.linspace(0, angle, n + 1)
    z = a + lead * theta / (2 * math.pi)
    rows = []
    for i, radius in enumerate(np.linspace(R, r, passes + 1)[1:]):
        for start in range(count):
            t = sign * theta + 2 * math.pi * start / count
            P = np.column_stack((radius * np.cos(t), radius * np.sin(t), z))
            rows.append({"pass": i + 1, "start": start + 1, "radius_mm": radius, "points_mm": P})
    return {
        "tracks": rows,
        "lead_mm": lead,
        "pitch_mm": pitch,
        "turns_per_start": turns,
        "axial_feed_mm_min": lead * rpm,
        "chord_error_bound_mm": R * (angle / n) ** 2 / 8,
        "scope": "ideal multi-start cylindrical helix geometry and kinematic feed relation; no tool profile, entry/retract, spindle synchronization or controller qualification",
        "release_authorized": False,
    }
