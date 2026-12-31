"""Usual cutting values and standard tools for the first plan.

The numbers are middle values of the ranges that text books and tool makers publish for coated carbide tools.
They are a start, not a guarantee: the values of the tool supplier and a trial cut come first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .core import number, require

SOURCE = "middle of generally published ranges for coated carbide; replace them with the values of your tool supplier"


@dataclass(frozen=True)
class Material:
    """Specific cutting force after Kienzle, usual speeds and feeds, and tool life after Taylor."""

    name: str
    kc11: float  # N/mm2 at 1 mm chip thickness
    mc: float
    vc_mill: float  # m/min
    fz_share: float  # feed per tooth as a share of the diameter
    vc_drill: float
    fn_share: float  # drill feed per turn as a share of the diameter
    vc_turn: float
    flutes: int
    taylor_n: float  # V * T^n = C
    life_min: float  # life at the usual speed
    tensile_mpa: float

    @property
    def taylor_c(self) -> float:
        return self.vc_mill * self.life_min**self.taylor_n


MATERIALS = {
    "aluminium": Material("Aluminium alloy", 700, 0.25, 300, 0.010, 120, 0.022, 400, 3, 0.35, 60, 310),
    "steel": Material("Carbon steel", 1700, 0.25, 150, 0.006, 80, 0.018, 220, 4, 0.25, 30, 650),
    "stainless": Material("Stainless steel", 2000, 0.21, 90, 0.005, 45, 0.014, 150, 4, 0.22, 25, 600),
    "cast_iron": Material("Grey cast iron", 1100, 0.28, 140, 0.007, 80, 0.022, 200, 4, 0.25, 30, 250),
    "titanium": Material("Titanium alloy", 1400, 0.23, 60, 0.004, 35, 0.012, 60, 4, 0.20, 25, 950),
    "plastic": Material("Hard plastic", 200, 0.20, 300, 0.012, 100, 0.025, 350, 2, 0.40, 120, 70),
}
MILL_SIZES = (1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20)
CONE_ANGLES = (60, 82, 90, 100, 120)
SPINDLE = {"rpm_max": 12000, "power_kw": 11.0, "torque_nm": 80.0, "feed_max_mm_min": 12000}


def material(key: str) -> Material:
    require(key in MATERIALS, f"Material must be one of {', '.join(MATERIALS)}")
    return MATERIALS[key]


def spindle_of(row: dict | None) -> dict:
    """Limits of the machine with defaults for missing values."""
    out = {**SPINDLE, **(row or {})}
    return {k: number(out[k], k.replace("_", " "), 0.001, 1e6) for k in SPINDLE}


def round_down(value: float, digits: int = 2) -> float:
    """Shorten a value to a few digits without going above it."""
    if value <= 0:
        return 0.0
    step = 10 ** (math.floor(math.log10(value)) - digits + 1)
    return round(math.floor(value / step + 1e-9) * step, 6)


def flute_length(diameter: float, long: bool = False) -> float:
    """Cutting length of a standard end mill."""
    return round(diameter * (5 if long else 2.5) + 2, 1)


def mill_values(m: Material, diameter: float, spindle: dict, long: bool = False) -> dict:
    """Speed and feed of an end mill or ball mill; a long tool gets a smaller feed."""
    rpm = min(1000 * m.vc_mill / (math.pi * diameter), spindle["rpm_max"])
    fz = m.fz_share * diameter * (0.6 if long else 1.0)
    feed = min(fz * m.flutes * rpm, spindle["feed_max_mm_min"])
    return {
        "rpm": round_down(rpm),
        "feed_mm_min": round_down(feed),
        "plunge_mm_min": round_down(feed / 3),
        "flutes": m.flutes,
    }


def drill_values(m: Material, diameter: float, spindle: dict) -> dict:
    rpm = min(1000 * m.vc_drill / (math.pi * diameter), spindle["rpm_max"])
    feed = round_down(min(m.fn_share * diameter, 0.4) * rpm)
    return {"rpm": round_down(rpm), "feed_mm_min": feed, "plunge_mm_min": feed, "flutes": 2}


def tap_values(m: Material, diameter: float, pitch: float) -> dict:
    rpm = round_down(1000 * m.vc_drill * 0.25 / (math.pi * diameter))
    return {"rpm": rpm, "feed_mm_min": round(rpm * pitch, 3), "plunge_mm_min": round(rpm * pitch, 3), "flutes": 3}


class ToolBox:
    """Collects the tools of a plan; equal tools are used again."""

    def __init__(self, m: Material, spindle: dict):
        self.m, self.spindle, self.rows = m, spindle, []

    def _add(self, name: str, kind: str, diameter: float, flute: float, values: dict, **more) -> dict:
        for t in self.rows:
            if (
                t["kind"] == kind
                and t["diameter_mm"] == diameter
                and t["name"] == name
                and t["flute_mm"] >= flute - 1e-9
            ):
                return t
        length = round(flute + max(4, diameter * 0.5), 1)
        row = {
            "id": len(self.rows) + 1,
            "name": name,
            "kind": kind,
            "diameter_mm": diameter,
            "flute_mm": round(flute, 1),
            "length_mm": length,
            "holder_radius_mm": round(max(10.0, diameter * 0.5 + 6), 1),
            "holder_length_mm": 45,
            **values,
            **more,
        }
        self.rows.append(row)
        return row

    def mill(self, diameter: float, depth: float, kind: str = "flat_end") -> dict:
        """End mill that is long enough for a depth of wall."""
        long = depth > flute_length(diameter) - 0.5
        flute = flute_length(diameter, long)
        require(depth <= flute + 1e-6, f"No standard end mill of {diameter:g} mm is long enough for {depth:.1f} mm")
        word = "Ball mill" if kind == "ball_end" else "End mill"
        name = f"{word} {diameter:g}{' long' if long else ''}"
        return self._add(name, kind, float(diameter), flute, mill_values(self.m, diameter, self.spindle, long))

    def drill(self, diameter: float, depth: float) -> dict:
        reach = next((k for k in (5, 8, 12, 20) if k * diameter >= depth), None)
        require(reach is not None, f"A {diameter:g} mm hole of {depth:.1f} mm is too deep for a standard drill")
        name = f"Drill {diameter:g}{'' if reach == 5 else f' × {reach}D'}"
        flute = max(reach * diameter, 6) + diameter
        return self._add(
            name, "drill", diameter, flute, drill_values(self.m, diameter, self.spindle), tip_angle_deg=140.0
        )

    def cone(self, angle: float, diameter: float) -> dict:
        size = next((d for d in (6, 10, 16, 20, 25, 31.5, 40) if d >= diameter), None)
        require(size is not None, "The chamfer is too wide for a standard chamfer mill")
        values = mill_values(self.m, size, self.spindle)
        values = {
            **values,
            "feed_mm_min": round_down(values["feed_mm_min"] * 0.5),
            "plunge_mm_min": round_down(values["plunge_mm_min"] * 0.3),
        }
        return self._add(
            f"Chamfer mill {size:g} × {angle:g}°",
            "chamfer_mill",
            float(size),
            size * 1.5,
            values,
            tip_angle_deg=float(angle),
            tip_diameter_mm=0.2,
        )

    def tap(self, size: str, diameter: float, pitch: float, depth: float) -> dict:
        return self._add(
            f"Tap {size}", "tap", diameter, max(depth, 2 * diameter) + 4, tap_values(self.m, diameter, pitch)
        )


__all__ = [
    "CONE_ANGLES",
    "MATERIALS",
    "MILL_SIZES",
    "Material",
    "SOURCE",
    "ToolBox",
    "material",
    "round_down",
    "spindle_of",
]
