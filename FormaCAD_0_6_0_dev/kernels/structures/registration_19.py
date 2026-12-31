"""Release 19 command registration. Keep IDs and payload schemas stable;
solver implementations live in their domain modules and are invoked by the command service.
"""

import typing as _sl_typing

from kernels.structures.registration_03 import op
from kernels.structures.upgrade_compliance import POLICY
from kernels.structures.country_codes import jurisdiction_catalogue


def upgrade_compliance_policy() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return {
        "policy": POLICY,
        "countries": jurisdiction_catalogue()["countries"],
        "required_country_count": 26,
        "missing_coverage_blocks": True,
        "violations_block": True,
        "automatic_adoption": False,
        "external_assessment_trust": "Server-configured Ed25519 public keys scoped to jurisdictions; signed exact candidate binding, report digest, editions, expiry and complete check evidence required. Review eligibility only; never automatic application.",
    }


OPS19 = {
    "upgrade_compliance_policy": op(upgrade_compliance_policy, "Mandatory 26-country upgrade compliance policy", {})
}
from kernels.structures.multiphysics_checks import (
    cfd_biot_consolidation,
    cfd_column_shortening,
    cfd_continuous_beam,
    cfd_creep_damage,
    cfd_enclosure_radiation,
    cfd_fracture_screen,
    cfd_large_deflection_cantilever,
    cfd_piezo_stack,
    cfd_room_acoustic_modes,
    cfd_soil_structure_interaction,
    cfd_stefan_phase_change,
    cfd_thermoelastic_bar,
    cfd_tunnel_lining,
    cfd_wind_panel_mapping,
)

OPS19.update(
    {
        "physics_biot_consolidation": op(
            cfd_biot_consolidation,
            "CFD Biot consolidation",
            {
                "H": 10,
                "E_oed": 10e6,
                "permeability": 1e-8,
                "water_unit_weight": 9810,
                "pressure": 1e5,
                "duration": 1e6,
            },
        ),
        "physics_column_shortening": op(
            cfd_column_shortening,
            "CFD staged column creep shortening",
            {
                "storeys": 10,
                "height": 3.5,
                "area": 0.64,
                "E28": 34e9,
                "floor_load": 8e5,
                "cycle_days": 7,
                "creep_coefficient": 2,
                "observation_days": 365,
            },
        ),
        "physics_wind_panel_mapping": op(
            cfd_wind_panel_mapping,
            "CFD conservative facade pressure transfer",
            {
                "cp_grid": [[1, 1], [1, 1]],
                "x_edges": [0, 1, 2],
                "z_edges": [0, 1, 2],
                "panels": [[0, 2, 0, 2]],
                "q_ref": 1000,
            },
        ),
        "physics_soil_structure_interaction": op(
            cfd_soil_structure_interaction,
            "CFD soil structure interaction",
            {"G": 80e6, "nu": 0.3, "radius": 3, "mass": 2e6, "stiffness": 4e8, "height": 15},
        ),
        "physics_tunnel_lining": op(
            cfd_tunnel_lining,
            "CFD tunnel ground-lining interaction",
            {
                "pressure": 1e6,
                "radius": 3,
                "thickness": 0.2,
                "ground_E": 1e8,
                "ground_nu": 0.3,
                "lining_E": 30e9,
                "lining_nu": 0.2,
            },
        ),
        "physics_enclosure_radiation": op(
            cfd_enclosure_radiation,
            "CFD grey enclosure radiative exchange",
            {
                "view_factors": [[0, 1], [1, 0]],
                "areas": [1, 1],
                "emissivity": [0.8, 0.8],
                "temperature_K": [500, 300],
            },
        ),
        "physics_stefan_phase_change": op(
            cfd_stefan_phase_change,
            "CFD enthalpy phase change",
            {
                "length": 0.1,
                "cells": 40,
                "duration": 100,
                "conductivity": 2,
                "density": 1000,
                "heat_capacity": 2000,
                "latent_heat": 330000,
                "melt_temperature": 273.15,
                "wall_temperature": 283.15,
            },
        ),
        "physics_room_acoustic_modes": op(
            cfd_room_acoustic_modes, "CFD acoustic cavity FEM modes", {"length": 6, "width": 4}
        ),
        "physics_thermoelastic_bar": op(
            cfd_thermoelastic_bar,
            "CFD thermoelastic bar",
            {"length": 4, "area": 0.01, "E": 2e11, "alpha": 1e-5, "delta_T": 40},
        ),
        "physics_piezo_stack": op(
            cfd_piezo_stack,
            "CFD piezoelectric stack",
            {
                "layers": 20,
                "d33": 4e-10,
                "voltage": 100,
                "area": 0.0001,
                "thickness": 0.001,
                "compliance": 1e-11,
            },
        ),
        "physics_fracture_screen": op(
            cfd_fracture_screen,
            "CFD mixed fracture screening",
            {
                "stress": 1e8,
                "crack_depth": 0.005,
                "width": 0.1,
                "toughness": 50e6,
                "reference_stress": 1e8,
                "yield_stress": 250e6,
                "ultimate_stress": 400e6,
            },
        ),
        "physics_creep_damage": op(
            cfd_creep_damage,
            "CFD scalar creep damage",
            {"stress": 1e8, "A": 1e-24, "exponent": 2, "times": [0, 1e6, 1e7]},
        ),
        "physics_continuous_beam": op(
            cfd_continuous_beam,
            "CFD continuous beam analysis",
            {"spans": [4, 4], "EI": 1e7, "loads": [[0, "udl", 1000], [1, "udl", 1000]]},
        ),
        "physics_large_deflection_cantilever": op(
            cfd_large_deflection_cantilever,
            "CFD large deflection elastica",
            {"force": 10000, "length": 4, "EI": 1e6},
        ),
    }
)
