"""Explicit retaining-wall resultant and base contact screening."""

import typing as _sl_typing

from kernels.structures.schema import require, num, items
from kernels.structures.engine import plain


def retaining_wall(
    height: "float | int",
    base_width: "float | int",
    wall_weight: "float | int",
    weight_x: "float | int",
    soil_unit_weight: "float | int",
    earth_pressure_coefficient: "float | int",
    surcharge: "float | int" = 0.0,
    water_height: "float | int" = 0.0,
    water_unit_weight: "float | int" = 9810.0,
    base_friction: "float | int" = 0.0,
    vertical_loads: "_sl_typing.Any" = None,
    horizontal_loads: "_sl_typing.Any" = None,
    uplift_toe: "float | int" = 0.0,
    uplift_heel: "float | int" = 0.0,
) -> "_sl_typing.Any":
    H = num(height, "retained height", 0.001, 1000)
    B = num(base_width, "base width", 0.001, 1000)
    W = num(wall_weight, "wall weight N/m", 0, 1e15)
    x = num(weight_x, "weight toe distance", 0, B)
    gam = num(soil_unit_weight, "effective soil unit weight", 0, 1e6)
    Ka = num(earth_pressure_coefficient, "earth coefficient", 0, 100)
    q = num(surcharge, "surcharge", 0, 1e12)
    hw = num(water_height, "water height", 0, H)
    gw = num(water_unit_weight, "water unit weight", 0, 1e6)
    mu = num(base_friction, "friction coefficient", 0, 3)
    loads = [
        {"name": "Wall weight", "vertical": W, "horizontal": 0.0, "x": x, "z": 0.0},
        {"name": "Earth pressure", "vertical": 0.0, "horizontal": Ka * gam * H**2 / 2, "x": 0.0, "z": H / 3},
        {"name": "Surcharge pressure", "vertical": 0.0, "horizontal": Ka * q * H, "x": 0.0, "z": H / 2},
        {
            "name": "Hydrostatic pressure",
            "vertical": 0.0,
            "horizontal": gw * hw**2 / 2,
            "x": 0.0,
            "z": hw / 3,
        },
    ]
    for r in items(vertical_loads or [], "vertical loads", 1000):
        loads.append(
            {
                "name": "Additional vertical",
                "vertical": num(r["force"], "downward force"),
                "horizontal": 0.0,
                "x": num(r["x"], "toe distance", 0, B),
                "z": 0.0,
            }
        )
    for r in items(horizontal_loads or [], "horizontal loads", 1000):
        loads.append(
            {
                "name": "Additional horizontal",
                "vertical": 0.0,
                "horizontal": num(r["force"], "toe-directed force"),
                "x": 0.0,
                "z": num(r["z"], "height", 0, 1000),
            }
        )
    p0 = num(uplift_toe, "uplift toe", 0, 1e12)
    p1 = num(uplift_heel, "uplift heel", 0, 1e12)
    up = B * (p0 + p1) / 2
    muplift = B**2 * (p0 + 2 * p1) / 6
    V = sum(r["vertical"] for r in loads) - up
    F = sum(r["horizontal"] for r in loads)
    stabilizing = sum(r["vertical"] * r["x"] for r in loads)
    overturning = sum(r["horizontal"] * r["z"] for r in loads) + muplift
    M = stabilizing - overturning
    require(V > 0, "No net downward resultant")
    xr = M / V
    if 0 < xr < B:
        ecc = xr - B / 2
        if abs(ecc) <= B / 6:
            contact = B
            toe = V / B * (1 - 6 * ecc / B)
            heel = V / B * (1 + 6 * ecc / B)
        else:
            contact = 3 * min(xr, B - xr)
            peak = 2 * V / contact
            toe, heel = (peak, 0.0) if xr < B / 2 else (0.0, peak)
    else:
        contact = 0.0
        toe = heel = None
        ecc = xr - B / 2
    return plain(
        {
            "force_components": loads,
            "net_vertical_N_per_m": V,
            "horizontal_N_per_m": F,
            "uplift_N_per_m": up,
            "net_moment_about_toe_Nm_per_m": M,
            "resultant_from_toe_m": xr,
            "eccentricity_from_center_m": ecc,
            "compression_contact_width_m": contact,
            "toe_pressure_pa": toe,
            "heel_pressure_pa": heel,
            "friction_to_horizontal_ratio": None if abs(F) < 1e-12 else mu * V / abs(F),
            "gravity_to_overturning_ratio": None if overturning <= 0 else stabilizing / overturning,
            "scope": "Unit-width rigid equilibrium with explicit earth coefficient, water, uplift and friction. Supply effective soil weights separately; no passive resistance, bearing capacity, slope stability, drainage or code design.",
        }
    )
