"""Stability of milling after the zero-order frequency solution for two bending directions of the tool."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .core import integer, number, require

STEEL_CARBIDE_E = 580_000.0  # N/mm2
CARBIDE_DENSITY = 14.5e-9  # t/mm3
HOLDER_STIFFNESS = 40_000.0  # N/mm, a usual spindle and holder in series with the tool
PROCESS_DAMPING = 200.0  # N s/m for each mm of edge at 1 m/s, a careful value for the rubbing of the tool flank


@dataclass(frozen=True)
class Spring:
    """The softest vibration of the tool tip; equal in x and y."""

    frequency_hz: float
    stiffness_n_mm: float
    damping: float

    @classmethod
    def read(cls, row: dict) -> "Spring":
        return cls(
            number(row["frequency_hz"], "natural frequency", 0.1, 1e6),
            number(row["stiffness_n_mm"], "tool stiffness", 1e-3, 1e9),
            number(row.get("damping", 0.03), "damping ratio", 1e-4, 0.5),
        )


def tool_spring(diameter_mm: float, length_mm: float) -> dict:
    """Bending of a round carbide tool with the usual compliance of the holder. An estimate, not a measurement."""
    d, length = number(diameter_mm, "diameter", 0.1, 500), number(length_mm, "tool length", 0.1, 2000)
    core = 0.8 * d
    bending = 3 * STEEL_CARBIDE_E * (math.pi * core**4 / 64) / length**3
    stiffness = 1 / (1 / bending + 1 / HOLDER_STIFFNESS)
    # a third of the bending mass moves with the tip, and part of the holder with it
    mass = 0.243 * CARBIDE_DENSITY * math.pi / 4 * core**2 * length + 1.5e-4
    return {
        "frequency_hz": math.sqrt(stiffness / mass) / (2 * math.pi),
        "stiffness_n_mm": stiffness,
        "damping": 0.04,
        "source": "estimated from diameter and length; a tap test on the machine is better",
    }


def direction_factors(start: float, end: float, kr: float) -> tuple[float, float, float, float]:
    """Mean direction factors of the cutting force between the entry and the exit angle."""
    at = lambda p: (
        0.5 * (math.cos(2 * p) - 2 * kr * p + kr * math.sin(2 * p)),
        0.5 * (-math.sin(2 * p) - 2 * p + kr * math.cos(2 * p)),
        0.5 * (-math.sin(2 * p) + 2 * p + kr * math.cos(2 * p)),
        0.5 * (-math.cos(2 * p) - 2 * kr * p - kr * math.sin(2 * p)),
    )
    return tuple(b - a for a, b in zip(at(start), at(end)))


def stability_curves(
    spring: Spring,
    teeth: int,
    kt: float,
    kr: float,
    engagement: tuple[float, float],
    samples: int = 700,
    lobes: int = 50,
):
    """Speed and limit depth for each lobe over the chatter frequency."""
    integer(teeth, "teeth", 1, 50)
    require(
        0 <= engagement[0] < engagement[1] <= math.pi + 1e-9, "Engagement angles must lie between 0 and 180 degrees"
    )
    axx, axy, ayx, ayy = direction_factors(*engagement, kr)
    ratio = np.concatenate(
        [np.linspace(0.3, 0.98, samples // 3), np.linspace(0.98, 1.25, samples), np.linspace(1.25, 3.0, samples // 3)]
    )
    omega = 2 * math.pi * spring.frequency_hz * ratio
    g = 1 / (spring.stiffness_n_mm * (1 - ratio**2 + 2j * spring.damping * ratio))
    a0, a1 = g * g * (axx * ayy - axy * ayx), g * (axx + ayy)
    root = np.sqrt(a1 * a1 - 4 * a0)
    speeds, depths = [], []
    for sign in (1, -1):
        value = (-a1 + sign * root) / (2 * a0)
        real, imag = value.real, value.imag
        with np.errstate(divide="ignore", invalid="ignore"):
            kappa = imag / real
            depth = -2 * math.pi * real / (teeth * kt) * (1 + kappa**2)
        phase = np.pi - 2 * np.arctan(kappa)
        good = np.isfinite(depth) & (depth > 0)
        for k in range(lobes):
            period = (phase + 2 * math.pi * k) / omega
            speeds.append(np.where(good & (period > 0), 60 / (teeth * period), np.nan))
            depths.append(np.where(good, depth, np.nan))
    return np.array(speeds), np.array(depths)


def limit_depth(spring: Spring, teeth: int, kt: float, kr: float, engagement: tuple[float, float], rpm: float) -> float:
    """Largest stable depth of cut at one speed: the lowest lobe there."""
    speeds, depths = stability_curves(spring, teeth, kt, kr, engagement)
    a, b = speeds[:, :-1], speeds[:, 1:]
    hit = np.isfinite(a) & np.isfinite(b) & ((a - rpm) * (b - rpm) <= 0) & (np.abs(a - b) < 0.2 * rpm)
    if not hit.any():
        return math.inf
    share = np.where(hit, (rpm - a) / np.where(a == b, 1, b - a), 0)
    depth = depths[:, :-1] + share * (depths[:, 1:] - depths[:, :-1])
    return float(np.nanmin(np.where(hit, depth, np.nan)))


def damped_limit(
    spring: Spring, teeth: int, kt: float, kr: float, engagement: tuple[float, float], rpm: float, vc_m_min: float
) -> float:
    """Limit depth with the rubbing of the flank on the waves of the surface, which calms slow cuts.

    The rubbing grows with the depth itself, so the depth is found step by step from below.
    """
    in_cut = teeth * (engagement[1] - engagement[0]) / (2 * math.pi)
    mass = spring.stiffness_n_mm * 1000 / (2 * math.pi * spring.frequency_hz) ** 2
    critical = 2 * math.sqrt(spring.stiffness_n_mm * 1000 * mass)
    depth, damping = 0.0, spring.damping
    for _ in range(12):
        found = limit_depth(Spring(spring.frequency_hz, spring.stiffness_n_mm, damping), teeth, kt, kr, engagement, rpm)
        if not math.isfinite(found) or found <= depth * 1.02:
            return max(found, depth)
        depth = found
        damping = min(spring.damping + 0.5 * PROCESS_DAMPING * depth * in_cut / (vc_m_min / 60) / critical, 0.3)
    return depth
