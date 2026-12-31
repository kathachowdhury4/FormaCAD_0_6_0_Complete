"""Ten nonlinear solver operations with executable example inputs."""

from kernels.structures.finite_rotation_path import (
    nonlinear_rotation_load,
    nonlinear_rotation_displacement,
    nonlinear_rotation_arc,
    nonlinear_rotation_follower,
)
from kernels.structures.nonlinear_specialist import (
    hyperelastic_tube,
    planar_elastica,
    cohesive_bar_path,
    explicit_nonlinear_truss,
    nonlinear_consolidation,
    hertz_impact,
)
from kernels.structures.registration_03 import op

PROJECT = {
    "nodes": [
        {"id": "A", "xyz": [0, 0, 0], "fix": [True] * 6},
        {"id": "B", "xyz": [1, 0, 0], "fix": [False] * 6},
    ],
    "members": [
        {
            "id": "R1",
            "i": "A",
            "j": "B",
            "section": {"EA": 20000, "GAy": 10000, "GAz": 10000, "GJ": 1000, "EIy": 1000, "EIz": 1000},
        }
    ],
    "loads": [{"node": "B", "force": [100, 0, -50]}],
}
FOLLOWER = {
    **PROJECT,
    "loads": [{"node": "B", "force": [100, 0, 0], "follower": True}, {"node": "B", "force": [0, 0, -50]}],
}
TRUSS = {
    "nodes": [
        {"id": "A", "xyz": [0, 0, 0], "fix": [True] * 3},
        {"id": "B", "xyz": [1, 0, 0], "fix": [False, True, True]},
    ],
    "bars": [{"id": "B1", "i": "A", "j": "B", "A": 1, "E": 1000}],
    "loads": [{"node": "B", "f": [1, 0, 0]}],
}
OPS27 = {
    "nonlinear_rotation_load": op(
        nonlinear_rotation_load,
        "Nonlinear SO(3) sparse adaptive load continuation",
        {"project": PROJECT, "load_factors": [0.25, 0.5, 1]},
    ),
    "nonlinear_rotation_displacement": op(
        nonlinear_rotation_displacement,
        "Nonlinear SO(3) displacement control",
        {"project": PROJECT, "control": {"node": "B", "axis": 0}, "displacements_m": [0.001, 0.003]},
    ),
    "nonlinear_rotation_arc": op(
        nonlinear_rotation_arc,
        "Nonlinear SO(3) spherical arc-length continuation",
        {"project": PROJECT, "arc_radius": 0.05, "steps": 5},
    ),
    "nonlinear_rotation_follower": op(
        nonlinear_rotation_follower,
        "Nonconservative nonlinear follower-force equilibrium",
        {"project": FOLLOWER, "load_factors": [0.25, 0.5, 1]},
    ),
    "hyperelastic_tube": op(
        hyperelastic_tube,
        "Axisymmetric finite-strain neo-Hookean tube",
        {
            "inner_radius": 1,
            "outer_radius": 2,
            "length": 1,
            "mu": 1000,
            "lame_lambda": 2000,
            "inner_displacements": [0.01, 0.05, 0.1],
            "elements": 24,
        },
    ),
    "planar_elastica": op(
        planar_elastica,
        "Exact large-rotation planar elastica boundary-value solver",
        {"length": 1, "EI": 100, "tip_force": [0, 0], "tip_moment": 250},
    ),
    "cohesive_bar_path": op(
        cohesive_bar_path,
        "Irreversible cohesive fracture opening-controlled equilibrium",
        {
            "area": 1,
            "bulk_length": 1,
            "young_modulus": 1e6,
            "interface_stiffness": 1e6,
            "peak_traction": 1000,
            "fracture_energy": 2,
            "openings_m": [0, 0.001, 0.002, 0.001, 0.004],
        },
    ),
    "explicit_nonlinear_truss": op(
        explicit_nonlinear_truss,
        "Explicit nonlinear truss dynamics with contact and plasticity",
        {"project": TRUSS, "masses": {"A": 1, "B": 1}, "dt": 0.001, "load_factors": [1] * 100},
    ),
    "nonlinear_consolidation": op(
        nonlinear_consolidation,
        "Nonlinear conservative pore-pressure consolidation",
        {
            "depth": 1,
            "diffusivity": 0.01,
            "initial_pressure": 100,
            "pressure_sensitivity": 1,
            "dt": 1,
            "steps": 5,
            "cells": 20,
        },
    ),
    "hertz_impact": op(
        hertz_impact,
        "Nonlinear unilateral Hertz impact and restitution",
        {"mass": 1, "contact_coefficient": 1e5, "impact_velocity": 1, "damping_coefficient": 0},
    ),
}
