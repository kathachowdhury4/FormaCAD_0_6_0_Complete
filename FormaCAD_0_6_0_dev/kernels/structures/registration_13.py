"""Release 13 command registration. Keep IDs and payload schemas stable;
solver implementations live in their domain modules and are invoked by the command service.
"""

from kernels.structures.registration_03 import op
from kernels.structures.shell_buckling import shell_buckling, folded_section_buckling
from kernels.structures.examples import cantilever

p = {
    "nodes": [
        {
            "id": f"N{i}_{j}",
            "xyz": [i / 6, j / 6, 0],
            "fix": [i == 0 and j == 0, j == 0 and i == 0, i in (0, 6) or j in (0, 6), False, False, False],
        }
        for i in range(7)
        for j in range(7)
    ],
    "elements": [
        {
            "id": f"Q{i}_{j}",
            "nodes": [f"N{i}_{j}", f"N{i + 1}_{j}", f"N{i + 1}_{j + 1}", f"N{i}_{j + 1}"],
            "E": 200e9,
            "nu": 0.3,
            "thickness": 0.01,
            "membrane_N_m": [-10000, 0, 0],
        }
        for i in range(6)
        for j in range(6)
    ],
}
# One additional in-plane support removes rigid in-plane rotation.
p["nodes"][6 * 7]["fix"][1] = True
OPS13 = {
    "shell_buckling": op(shell_buckling, "Shell initial-stress eigenvalue buckling", {"project": p, "mode_count": 3}),
    "folded_section_buckling": op(
        folded_section_buckling,
        "Cold-formed folded section buckling length sweep",
        {
            "points": [[0.06, 0], [0, 0], [0, 0.15], [0.06, 0.15]],
            "thickness": 0.002,
            "lengths": [0.3, 0.8, 2.0],
            "E": 200e9,
            "nu": 0.3,
            "longitudinal_elements": 12,
            "wall_subdivisions": 2,
        },
    ),
}
from kernels.structures.thermal_section import thermal_section_response
from kernels.structures.prestress_capacity import prestressed_capacity

OPS13.update(
    {
        "thermal_section_response": op(
            thermal_section_response,
            "Transient convection radiation section temperature and resistance screen",
            {
                "depth": 0.05,
                "width": 0.3,
                "cells": 24,
                "conductivity": 45,
                "density": 7850,
                "specific_heat": 500,
                "initial_temperature_C": 20,
                "times_s": [i * 30 for i in range(61)],
                "gas_temperature_left_C": [20 + 700 * min(i / 20, 1) for i in range(61)],
                "gas_temperature_right_C": [20] * 61,
                "convection": [25, 10],
                "emissivity": [0.7, 0.5],
                "material_curve": {
                    "temperature_C": [0, 20, 400, 800, 1200],
                    "E_pa": [200e9, 200e9, 160e9, 30e9, 1e9],
                    "strength_pa": [250e6, 250e6, 200e6, 30e6, 1e6],
                    "alpha_per_K": [12e-6, 12e-6, 14e-6, 16e-6, 16e-6],
                },
                "moment": 1000,
                "restrained_strain": 0,
            },
        ),
        "prestressed_capacity": op(
            prestressed_capacity,
            "Bonded prestressed section nonlinear moment curvature path",
            {
                "width": 0.3,
                "depth": 0.6,
                "concrete_strength": 40e6,
                "peak_compression_strain": 0.002,
                "ultimate_compression_strain": 0.0035,
                "bars": [{"z": 0.25, "area": 0.0006, "E": 200e9, "fy": 500e6, "ultimate_strain": 0.05}],
                "tendons": [
                    {
                        "z": -0.23,
                        "area": 0.0007,
                        "E": 195e9,
                        "fy": 1500e6,
                        "fu": 1800e6,
                        "hardening": 5e9,
                        "prestrain": 0.006,
                        "ultimate_strain": 0.04,
                    }
                ],
                "target_axial": 0,
                "curvatures": [-0.02 + i * 0.001 for i in range(41)],
            },
        ),
    }
)
from kernels.structures.floor_transfer import two_way_floor_transfer
from kernels.structures.dam_added_mass import dam_added_mass
from kernels.structures.examples import space

m = space()
m["cases"].append({"id": "PANEL"})
OPS13.update(
    {
        "two_way_floor_transfer": op(
            two_way_floor_transfer,
            "Two-way slab finite element reaction transfer to frame edges",
            {
                "model": m,
                "case": "PANEL",
                "edge_members": ["M5", "M6", "M7", "M8"],
                "pressure": -10000,
                "thickness": 0.18,
                "E": 30e9,
                "nu": 0.2,
                "nx": 8,
                "ny": 6,
            },
        ),
        "dam_added_mass": op(
            dam_added_mass,
            "Hydrodynamic added-mass cantilever modal analysis",
            {
                "height": 20,
                "thickness": 3,
                "width": 1,
                "E": 30e9,
                "solid_density": 2400,
                "water_depth": 18,
                "water_density": 1000,
                "added_mass_coefficient": 0.875,
                "ground_acceleration": 2,
                "elements": 50,
            },
        ),
    }
)
from kernels.structures.pile_group_nonlinear import pile_group_nonlinear

soil_profile = [
    {
        "depth": d,
        "lateral_k": 2e7 + 1e6 * d,
        "lateral_ultimate": 1e5 + 1e4 * d,
        "axial_k": 3e7,
        "axial_ultimate": 2e5,
        "torsion_k": 1e6,
    }
    for d in (0, 5, 10)
]
OPS13["pile_group_nonlinear"] = op(
    pile_group_nonlinear,
    "Nonlinear rigid cap and p-y t-z q-z pile group response",
    {
        "piles": [
            {
                "xy": [x, y],
                "length": 10,
                "E": 30e9,
                "G": 12e9,
                "A": 0.2,
                "Iy": 0.003,
                "Iz": 0.003,
                "J": 0.006,
                "soil_profile": soil_profile,
                "toe_k": 1e8,
                "toe_ultimate": 1e6,
            }
            for x in (-1, 1)
            for y in (-1, 1)
        ],
        "cap_force": [50000, 20000, -500000],
        "cap_moment": [30000, 50000, 10000],
        "elements": 12,
        "steps": 10,
    },
)
from kernels.structures.staad_text import staad_text_import, staad_text_export
from kernels.structures.examples import rectangle

std_model = cantilever()
std_model["sections"] = [rectangle("S1", 0.2, 0.2)]
std_fixture = staad_text_export(std_model)["std_text"]
OPS13.update(
    {
        "staad_text_import": op(
            staad_text_import, "Strict structural command text import subset", {"text": std_fixture}
        ),
        "staad_text_export": op(staad_text_export, "Structural command text export subset", {"model": std_model}),
    }
)
