"""Explicit operation allowlist for the 0.5 coding phase."""

import typing as _sl_typing

from kernels.structures.registration_03 import op
from kernels.structures.examples import cantilever, portal
from kernels.structures.rod3d import rod_static, rod_example
from kernels.structures.continuum_coupling import transfer_interface, coupled_linear
from kernels.structures.topology import optimize_topology, topology_example
from kernels.structures.transport import reaction_diffusion, carbonation_depth, phase_change
from kernels.structures.time_materials import kelvin_creep, restrained_shrinkage, maturity_curve
from kernels.structures.thinwall import open_thinwall, torsion_prandtl
from kernels.structures.transforms import transformed_model, polar_array, extrude_frame
from kernels.structures.j2_plastic import material_history, continuum_plastic
from kernels.structures.friction import contact_history, slider_equilibrium
from kernels.structures.solver_extras import poisson_multigrid, parallel_frame_assembly, precision_solve
from kernels.structures.mesh_refinement import refine_triangles


def plastic_example() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return {
        "mode": "solid",
        "nodes": [
            {"id": f"N{i}", "xyz": x, "fix": [True] * 3}
            for i, x in enumerate([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        ],
        "elements": [{"id": "T1", "type": "T4", "nodes": ["N0", "N1", "N2", "N3"], "material": "M"}],
        "materials": [{"id": "M", "E": 2e11, "nu": 0.3, "fy": 250e6, "H": 2e9}],
        "prescribed": [{"node": "N1", "u": [0.005, 0, 0]}],
    }


OPS5 = {
    "rod3d": op(rod_static, "3D finite-rotation Cosserat rod", {"project": rod_example(), "steps": 4}),
    "interface_transfer": op(
        transfer_interface,
        "Nonmatching interface force and moment transfer",
        {
            "nodes": [
                {"id": "A", "xyz": [0, 0, 0]},
                {"id": "B", "xyz": [1, 0, 0]},
                {"id": "C", "xyz": [0, 1, 0]},
            ],
            "triangles": [{"id": "T1", "nodes": ["A", "B", "C"]}],
            "samples": [{"xyz": [0.3, 0.3, 0.000001], "force": [0, 0, -1000]}],
            "tolerance": 0.00001,
        },
    ),
    "coupled_subdomains": op(
        coupled_linear,
        "Exact stiffness subdomain compatibility",
        {
            "subdomains": [
                {"id": "A", "K": [[10.0, -10.0], [-10.0, 10.0]], "load": [0, 0], "fixed": [0]},
                {"id": "B", "K": [[20.0, -20.0], [-20.0, 20.0]], "load": [0, 100]},
            ],
            "ties": [
                {
                    "terms": [
                        {"domain": "A", "dof": 1, "coefficient": 1},
                        {"domain": "B", "dof": 0, "coefficient": -1},
                    ]
                }
            ],
        },
    ),
    "topology_optimization": op(optimize_topology, "Density-filtered SIMP compliance optimization", topology_example()),
    "reaction_diffusion": op(
        reaction_diffusion,
        "Reactive transport and swelling",
        {
            "length": 0.1,
            "cells": 50,
            "diffusivity": 1e-10,
            "initial": 0,
            "boundaries": [{"type": "dirichlet", "value": 1}, {"type": "flux", "value": 0}],
            "dt": 10000,
            "steps": 20,
            "decay": 1e-6,
            "swelling_coeff": 0.001,
            "elastic_modulus": 3e10,
            "restrained": True,
        },
    ),
    "carbonation_depth": op(
        carbonation_depth,
        "Calibrated empirical carbonation front",
        {
            "exposures": [
                {"duration_s": 31536000, "relative_factor": 1},
                {"duration_s": 31536000, "relative_factor": 0.8},
            ],
            "coefficient": 1e-6,
            "uncertainty_cv": 0.2,
        },
    ),
    "phase_change": op(
        phase_change,
        "Equilibrium phase fraction and apparent heat capacity",
        {
            "temperatures": [20, 80, 100, 120, 150],
            "latent_heat": 100000,
            "solidus": 80,
            "liquidus": 120,
            "cp_solid": 1000,
            "cp_liquid": 1200,
            "E_solid": 1e9,
            "E_liquid": 1000,
        },
    ),
    "kelvin_creep": op(
        kelvin_creep,
        "Kelvin-chain stress history and creep",
        {
            "times": [0, 100, 1000, 10000],
            "stress_increments": [1000000, 0, 200000, -500000],
            "E0": 3e10,
            "terms": [{"E": 1e10, "tau": 100}, {"E": 2e10, "tau": 1000}],
        },
    ),
    "restrained_shrinkage": op(
        restrained_shrinkage,
        "Elastic restraint and shrinkage eigenstrain",
        {"length": 4, "area": 0.04, "E": 3e10, "shrinkage": -0.0003, "restraint_stiffness": 1e7},
    ),
    "maturity_curve": op(
        maturity_curve,
        "Maturity-dependent modulus calibration",
        {
            "times": [0, 86400, 172800, 604800],
            "temperature": [20, 20, 25, 25],
            "datum_temperature": -10,
            "reference_age": 20000000,
            "reference_modulus": 3e10,
            "exponent": 0.2,
        },
    ),
    "open_thinwall": op(
        open_thinwall,
        "Open section shear-pole and warping properties",
        {"points": [[0.1, 0], [0, 0], [0, 0.2], [0.1, 0.2]], "thickness": [0.005, 0.005, 0.005]},
    ),
    "torsion_prandtl": op(
        torsion_prandtl,
        "Solid section numerical torsion",
        {"width": 0.2, "height": 0.3, "nx": 30, "ny": 40, "G": 8e10, "twist_per_length": 0.001},
    ),
    "rigid_transform": op(
        transformed_model,
        "Rigid geometry and axial/polar load transformation",
        {"model": cantilever(), "matrix": [[-1, 0, 0], [0, 1, 0], [0, 0, 1]], "translation": [0, 0, 0]},
    ),
    "polar_array": op(
        polar_array,
        "Angular structural topology replication",
        {"model": cantilever(), "origin": [-1, 0, 0], "axis": [0, 0, 1], "count": 4, "increment_degrees": 90},
    ),
    "extrude_frame": op(
        extrude_frame,
        "Extruded frame curves and connector topology",
        {
            "model": cantilever(),
            "selected_members": ["M1"],
            "direction": [0, 2, 0],
            "steps": 2,
            "connector_section": "S1",
            "connector_material": "STEEL",
        },
    ),
    "j2_material": op(
        material_history,
        "3D J2 return mapping and hardening",
        {
            "strains": [
                [0, 0, 0, 0, 0, 0],
                [0.001, 0, 0, 0, 0, 0],
                [0.005, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ],
            "E": 2e11,
            "nu": 0.3,
            "yield_stress": 250e6,
            "hardening": 2e9,
        },
    ),
    "j2_continuum": op(
        continuum_plastic, "Small-strain elastoplastic continuum", {"project": plastic_example(), "steps": 5}
    ),
    "friction_history": op(
        contact_history,
        "Contact and Coulomb friction history",
        {
            "normal_stiffness": 1e6,
            "tangent_stiffness": 1e5,
            "coefficient": 0.3,
            "gap": 0.001,
            "relative_displacements": [
                [0, 0, 0],
                [-0.002, 0, 0],
                [-0.002, 0.01, 0],
                [-0.002, -0.01, 0],
                [0, 0, 0],
            ],
        },
    ),
    "friction_slider": op(
        slider_equilibrium,
        "Stick-slip equilibrium slider",
        {
            "stiffness": 1000,
            "normal_load": 100,
            "coefficient": 0.3,
            "displacement_steps": [0, 0.01, 0.1, 0.05, -0.1],
        },
    ),
    "poisson_multigrid": op(
        poisson_multigrid,
        "Geometric multigrid preconditioned CG",
        {"level": 5, "cycles": 40, "tolerance": 1e-8},
    ),
    "parallel_assembly": op(
        parallel_frame_assembly, "Deterministic parallel frame assembly", {"model": portal(), "workers": 4}
    ),
    "precision_solve": op(
        precision_solve,
        "Selectable high-precision small-system solve",
        {"matrix": [[1, 1, 1], [1, 1.0001, 1], [1, 1, 1.0002]], "rhs": [3, 3.0001, 3.0002], "digits": 60},
    ),
    "refine_triangles": op(
        refine_triangles,
        "Conforming adaptive triangular split",
        {
            "nodes": [
                {"id": "A", "xyz": [0, 0]},
                {"id": "B", "xyz": [1, 0]},
                {"id": "C", "xyz": [1, 1]},
                {"id": "D", "xyz": [0, 1]},
            ],
            "triangles": [{"id": "T1", "nodes": ["A", "B", "C"]}, {"id": "T2", "nodes": ["A", "C", "D"]}],
            "marked": ["T1"],
            "fields": {"A": [0], "B": [1], "C": [2], "D": [1]},
        },
    ),
}
from kernels.structures.rule_engine import execute_rules, select_by_rule_pack
from kernels.structures.connection_design import net_section, block_shear, weld_group
from kernels.structures.cad_curves import dxf_curves
from kernels.structures.interop_geometry import georeference, pointcloud_line, landxml_lines
from kernels.structures.action_recovery import recover_actions

RULE = {
    "standard": "Synthetic mechanics",
    "edition": "not a standard",
    "revision": "1",
    "source": "Research fixture, unreviewed",
    "inputs": [
        {"id": "N", "unit": "N", "min": 0},
        {"id": "area", "unit": "m2", "min": 1e-9},
        {"id": "limit", "unit": "Pa", "min": 1},
    ],
    "rules": [
        {"id": "stress", "clause": "EXAMPLE", "expression": "N/area", "unit": "Pa"},
        {
            "id": "ratio",
            "clause": "EXAMPLE",
            "expression": "stress/limit",
            "unit": "1",
            "acceptance": "ratio <= 1",
        },
    ],
}
DXF = "0\nSECTION\n2\nHEADER\n9\n$INSUNITS\n70\n6\n0\nENDSEC\n0\nSECTION\n2\nENTITIES\n0\nARC\n8\n0\n10\n0\n20\n0\n30\n0\n40\n2\n50\n0\n51\n90\n0\nENDSEC\n0\nEOF\n"
OPS5.update(
    {
        "execute_rule_pack": op(
            execute_rules,
            "Restricted numerical rule-pack evaluator",
            {"pack": RULE, "inputs": {"N": 100000, "area": 0.01, "limit": 1e8}},
        ),
        "select_rule_pack": op(
            select_by_rule_pack,
            "Candidate selection using explicit rule pack",
            {
                "pack": RULE,
                "candidates": [
                    {"id": "A", "cost": 100, "inputs": {"N": 100000, "area": 0.0005, "limit": 1e8}},
                    {"id": "B", "cost": 200, "inputs": {"N": 100000, "area": 0.002, "limit": 1e8}},
                ],
                "cost_key": "cost",
            },
        ),
        "net_section": op(
            net_section,
            "Net section candidate fracture paths",
            {
                "width": 0.2,
                "thickness": 0.01,
                "paths": [
                    {"id": "A", "hole_diameters": [0.02, 0.02]},
                    {"id": "B", "hole_diameters": [0.02, 0.02], "stagger": [{"s": 0.04, "g": 0.05}]},
                ],
            },
        ),
        "block_shear": op(
            block_shear,
            "Explicit-factor block shear path screen",
            {
                "gross_shear_area": 0.004,
                "net_shear_area": 0.003,
                "net_tension_area": 0.001,
                "fy": 250e6,
                "fu": 400e6,
                "coefficient_shear_yield": 0.6,
                "coefficient_shear_rupture": 0.6,
                "coefficient_tension": 1,
                "overall_factor": 0.75,
                "source": "Synthetic coefficients; not code content",
            },
        ),
        "weld_group": op(
            weld_group,
            "Elastic eccentric weld demand",
            {
                "segments": [
                    {"a": [-0.1, -0.1], "b": [0.1, -0.1], "throat": 0.006},
                    {"a": [0.1, -0.1], "b": [0.1, 0.1], "throat": 0.006},
                    {"a": [0.1, 0.1], "b": [-0.1, 0.1], "throat": 0.006},
                ],
                "force": [10000, 0, 5000],
                "moment": [100, 500, 1000],
            },
        ),
        "dxf_curves": op(
            dxf_curves, "DXF curve extraction and controlled tessellation", {"dxf": DXF, "chord_error": 0.001}
        ),
        "georeference": op(
            georeference,
            "Local and shared coordinate mapping",
            {"points": [[0, 0, 0], [1, 2, 3]], "origin": [100000, 200000, 10], "rotation_degrees": 15},
        ),
        "pointcloud_line": op(
            pointcloud_line,
            "Point-cloud candidate line fitting",
            {"points": [[i, 0.0001 * (-1) ** i, 0] for i in range(8)], "trim_fraction": 0.1},
        ),
        "landxml_lines": op(
            landxml_lines,
            "LandXML straight-alignment subset",
            {
                "xml_text": "<LandXML><Alignments><Alignment name='A'><CoordGeom><Line><Start>100 200</Start><End>110 210</End></Line></CoordGeom></Alignment></Alignments></LandXML>",
                "scale_to_m": 1,
            },
        ),
        "recover_actions": op(
            recover_actions,
            "Exact varying-load action extrema",
            {"model": cantilever(), "member": "M1", "case": "TIP"},
        ),
    }
)
from kernels.structures.multi_element import solve_mixed, mixed_example

OPS5.update(
    {"mixed_element_system": op(solve_mixed, "Mixed frame, shell and solid assembly", {"project": mixed_example()})}
)
