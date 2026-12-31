"""Original math, member design mechanics, foundation and bridge workflows."""

from kernels.structures.registration_03 import op
from kernels.structures.examples import cantilever
from kernels.structures.design_advanced import (
    steel_stability,
    plate_local_buckling,
    shear_torsion_truss,
    cracked_section,
    crack_opening,
    punching_perimeter,
    prestressed_section,
)
from kernels.structures.foundation_advanced import footing_contact, pile_cap, strut_tie
from kernels.structures.specialist_loads import (
    parametric_spectrum,
    directional_envelope,
    snow_drift,
    morison_wave,
    liquid_tank,
)
from kernels.structures.robust_design import robust_selection
from kernels.structures.bridge_geometry import bridge_grillage, bridge_lane_load
from kernels.structures.plate import plate

c = cantilever()
OPS7 = {
    "steel_stability": op(
        steel_stability,
        "Elastic lateral torsional and column stability",
        {
            "E": 2e11,
            "G": 8e10,
            "Iweak": 1e-5,
            "J": 1e-6,
            "Cw": 1e-7,
            "L": 4,
            "section_modulus": 0.001,
            "fy": 250e6,
            "moment": 30000,
            "compression": 40000,
            "area": 0.02,
        },
    ),
    "local_buckling": op(
        plate_local_buckling,
        "Elastic plate buckling and slenderness",
        {
            "width": 0.3,
            "thickness": 0.008,
            "E": 2e11,
            "nu": 0.3,
            "fy": 250e6,
            "buckling_coefficient": 4,
            "applied_stress": 100e6,
        },
    ),
    "rc_shear_torsion": op(
        shear_torsion_truss,
        "Combined shear and torsion space-truss reinforcement",
        {
            "shear": 100000,
            "torsion": 15000,
            "web_width": 0.3,
            "effective_depth": 0.5,
            "lever_arm": 0.45,
            "closed_area": 0.1,
            "closed_perimeter": 1.4,
            "steel_design_stress": 400e6,
            "concrete_strut_limit": 12e6,
        },
    ),
    "rc_cracked_section": op(
        cracked_section,
        "Cracked transformed RC section",
        {
            "width": 0.3,
            "height": 0.6,
            "depth": 0.54,
            "steel_area": 0.002,
            "concrete_E": 30e9,
            "steel_E": 200e9,
            "moment": 100000,
            "tensile_strength": 3e6,
        },
    ),
    "rc_crack_opening": op(
        crack_opening,
        "Crack opening from mean strain",
        {"crack_spacing": 0.15, "steel_strain": 0.001, "concrete_mean_strain": 0.0002, "limit": 0.0003},
    ),
    "punching_perimeter": op(
        punching_perimeter,
        "Polygonal control perimeter shear flow",
        {
            "perimeter": [[-0.3, -0.3], [0.3, -0.3], [0.3, 0.3], [-0.3, 0.3]],
            "effective_depth": 0.2,
            "vertical_force": 200000,
            "moment_x": 10000,
            "shear_resistance": 1e6,
        },
    ),
    "prestressed_section": op(
        prestressed_section,
        "Uncracked prestressed concrete stress field",
        {
            "area": 0.2,
            "inertia": 0.004,
            "top_distance": 0.3,
            "bottom_distance": 0.3,
            "prestress": 500000,
            "eccentricity": -0.08,
            "external_axial": 0,
            "external_moment": 30000,
        },
    ),
    "footing_contact": op(
        footing_contact,
        "Compression-only eccentric footing contact",
        {
            "width": 3,
            "length": 4,
            "vertical_force": 1000000,
            "moment_x": 500000,
            "moment_y": 300000,
            "subgrade": 30e6,
        },
    ),
    "pile_cap": op(
        pile_cap,
        "Rigid pile cap elastic response",
        {
            "piles": [{"xyz": [x, y, 0], "stiffness": [1e7, 1e7, 1e8]} for x in [-1, 1] for y in [-1, 1]],
            "force": [10000, 0, -200000],
            "moment": [50000, 0, 0],
        },
    ),
    "strut_tie": op(
        strut_tie,
        "Statically admissible strut-tie network optimization",
        {
            "nodes": [[0, 0, 0], [1, 0, 0]],
            "members": [{"i": 0, "j": 1, "kind": "tie"}],
            "loads": [[-1000, 0, 0], [1000, 0, 0]],
            "concrete_strut_limit": 12e6,
            "steel_tie_limit": 400e6,
        },
    ),
    "raft_plate": op(
        plate,
        "Mindlin plate on Winkler-Pasternak foundation",
        {
            "a": 5,
            "b": 5,
            "nx": 12,
            "ny": 12,
            "E": 30e9,
            "nu": 0.2,
            "thickness": 0.3,
            "pressure": 30000,
            "boundary": "free",
            "subgrade": 20e6,
            "foundation_shear": 100000,
        },
    ),
    "parametric_spectrum": op(
        parametric_spectrum,
        "Parameterized elastic seismic spectrum",
        {
            "periods": [0, 0.1, 0.2, 0.5, 1, 2, 4, 6],
            "plateau_acceleration": 4,
            "corner_periods": [0.15, 0.5, 2],
        },
    ),
    "directional_envelope": op(
        directional_envelope,
        "Orthogonal directional seismic envelopes",
        {"responses": [[3, 5, -2], [6, -2, 1], [1, 3, 1]], "fraction": 0.3},
    ),
    "snow_drift": op(
        snow_drift,
        "Triangular localized snow drift",
        {
            "length": 8,
            "base_pressure": 800,
            "peak_extra_pressure": 1200,
            "drift_length": 3,
            "tributary_width": 2,
        },
    ),
    "morison_wave": op(
        morison_wave,
        "Airy wave and Morison member loading",
        {
            "depth": 20,
            "height": 1,
            "period": 8,
            "diameter": 0.5,
            "water_density": 1025,
            "drag_coefficient": 1,
            "inertia_coefficient": 2,
        },
    ),
    "liquid_tank": op(
        liquid_tank,
        "Cylindrical tank hydrostatic membrane stresses",
        {"radius": 5, "liquid_height": 6, "wall_thickness": 0.012, "density": 1000},
    ),
    "robust_selection": op(
        robust_selection,
        "MILP scenario-constrained member group selection",
        {
            "groups": [
                {
                    "id": "G1",
                    "options": [
                        {"id": "S1", "cost": 30, "mass": 20, "capacity": {"N": 100000, "M": 10000}},
                        {"id": "S2", "cost": 50, "mass": 30, "capacity": {"N": 150000, "M": 20000}},
                    ],
                }
            ],
            "scenarios": [
                {"demands": {"G1": {"N": 30000, "M": 5000}}},
                {"demands": {"G1": {"N": 50000, "M": 11000}}},
            ],
        },
    ),
    "bridge_grillage": op(
        bridge_grillage,
        "Continuous bridge beam grillage generation",
        {
            "span_lengths": [10, 12],
            "beam_offsets": [0, 2, 4],
            "subdivisions": 4,
            "material": c["materials"][0],
            "longitudinal_section": c["sections"][0],
            "cross_section": {**c["sections"][0], "id": "S2"},
            "pressure": 5000,
        },
    ),
    "bridge_lane_load": op(
        bridge_lane_load,
        "Conservative moving lane force transfer",
        {
            "grid": {"deck_x_m": [0, 2, 4, 6], "deck_y_m": [0, 2, 4]},
            "positions": [[1, 2], [3, 2], [5, 2]],
            "axles": [
                {"offset_m": 0, "lateral_offset_m": 0.5, "force_N": 40000},
                {"offset_m": 1.2, "lateral_offset_m": -0.5, "force_N": 40000},
            ],
        },
    ),
}
from kernels.structures.plastic_hinges import hinge_frame

OPS7["hinge_frame"] = op(
    hinge_frame,
    "Cyclic frame with concentrated plastic hinges",
    {
        "model": cantilever(),
        "case": "TIP",
        "hinges": [{"member": "M1", "local_dof": 4, "stiffness": 1e7, "yield_moment": 5000, "hardening_modulus": 1e5}],
        "load_factors": [0, 0.5, 1, 2, 1, 0, -1, 0],
    },
)
