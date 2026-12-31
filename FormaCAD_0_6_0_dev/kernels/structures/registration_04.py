"""Release 0.4 explicit operation candidates."""

import typing as _sl_typing

from kernels.structures.registration_03 import op
from kernels.structures.examples import cantilever
from kernels.structures.corotational import continuation, arch_example
from kernels.structures.force_beam import force_based_frame
from kernels.structures.finite_strain import solve_hyperelastic
from kernels.structures.mixed_continuum import mixed_block
from kernels.structures.shell import solve_shell, shell_example
from kernels.structures.fiber import fiber_history, interaction_surface
from kernels.structures.stages import staged_truss, stage_example
from kernels.structures.nonlinear_dynamics import nonlinear_history
from kernels.structures.load_transfer import panel_pressure, support_acceleration
from kernels.structures.design_mechanics import steel_resistance, bolt_group, footing_pressure


def beam_example() -> "_sl_typing.Any":
    p = cantilever()
    p["cases"] = p["cases"][:1]
    p["combinations"] = []
    return p


def finite_example() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return {
        "mode": "solid",
        "nodes": [
            {"id": f"N{i}", "xyz": x, "fix": [True] * 3}
            for i, x in enumerate([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        ],
        "elements": [{"id": "T1", "type": "T4", "nodes": ["N0", "N1", "N2", "N3"], "material": "M"}],
        "materials": [{"id": "M", "mu": 1e6, "lambda": 2e6}],
        "prescribed": [{"node": "N1", "u": [0.1, 0, 0]}],
    }


def fibers() -> "list[_sl_typing.Any]":
    return [
        {"area": 0.0001, "y": y, "z": z, "material": {"type": "steel", "E": 2e11, "fy": 250e6, "Hiso": 1e9}}
        for y in [-0.1, 0.1]
        for z in [-0.2, 0.2]
    ]


OPS4 = {
    "corotational_frame": op(
        continuation,
        "Planar co-rotational frame and arc length",
        {
            "project": arch_example(),
            "system": "frame",
            "method": "arc_length",
            "steps": 6,
            "arc_radius": 0.002,
        },
    ),
    "force_based_frame": op(
        force_based_frame,
        "Variable and coupled sectional stiffness",
        {
            "model": beam_example(),
            "sections": {
                "M1": [
                    {"t": 0, "EA": 7.5e9, "GAy": 2e9, "GAz": 2e9, "GJ": 1e6, "EIy": 4e7, "EIz": 2e7},
                    {"t": 1, "EA": 5e9, "GAy": 1.5e9, "GAz": 1.5e9, "GJ": 0.8e6, "EIy": 3e7, "EIz": 1e7},
                ]
            },
        },
    ),
    "finite_strain": op(
        solve_hyperelastic, "Finite-strain neo-Hookean continuum", {"project": finite_example(), "steps": 4}
    ),
    "mixed_continuum": op(
        mixed_block,
        "Q9/Q4 mixed near-incompressible continuum",
        {"a": 2, "b": 1, "nx": 3, "ny": 2, "mu": 1e6, "bulk": 1e10, "pressure": 1000},
    ),
    "flat_shell": op(solve_shell, "Q4 shell and force resultants", {"project": shell_example()}),
    "fiber_history": op(
        fiber_history,
        "Nonlinear fiber section response",
        {"fibers": fibers(), "history": [[0, 0, 0], [0.001, 0.002, 0], [0.002, 0.005, 0], [0, 0, 0]]},
    ),
    "interaction_surface": op(
        interaction_surface,
        "Strain-compatible biaxial section resultants",
        {
            "fibers": fibers(),
            "ultimate_compression": 0.003,
            "ultimate_tension": 0.01,
            "angles": 12,
            "strain_steps": 10,
        },
    ),
    "staged_truss": op(staged_truss, "Staged activation and removal equilibrium", stage_example()),
    "nonlinear_history": op(
        nonlinear_history,
        "Nonlinear oscillator time history",
        {
            "mass": 100,
            "stiffness": 10000,
            "yield_force": 500,
            "hardening": 100,
            "dt": 0.01,
            "samples": [0, 200, 500, 800, 800, 200, 0, -400, -800, 0],
        },
    ),
    "panel_pressure": op(
        panel_pressure,
        "Conservative quadrilateral pressure transfer",
        {
            "vertices": [[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]],
            "corner_pressure": [1000, 1500, 2000, 1500],
        },
    ),
    "support_acceleration": op(
        support_acceleration,
        "Equivalent static inertial frame load",
        {"model": cantilever(), "acceleration": [0, 0, 1], "case_id": "INERTIA"},
    ),
    "steel_resistance": op(
        steel_resistance,
        "Explicit-factor elastic steel resistance screen",
        {
            "section": {
                "A": 0.01,
                "An": 0.009,
                "Iy": 0.0001,
                "Iz": 0.00005,
                "Sy": 0.001,
                "Sz": 0.0005,
                "Av": 0.003,
            },
            "material": {"E": 2e11, "fy": 250e6, "fu": 400e6},
            "actions": {"effective_length": 3, "N": 100000, "My": 20000, "Mz": 10000, "V": 15000},
            "factors": {"yield": 0.9, "rupture": 0.75, "shear": 0.9, "flexure": 0.9, "compression": 0.6},
            "source": {
                "edition": "synthetic",
                "clause": "not a standard",
                "review_status": "unreviewed example",
            },
        },
    ),
    "bolt_group": op(
        bolt_group,
        "Elastic eccentric bolt-group demands",
        {
            "points": [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]],
            "force": [10000, 0, 20000],
            "moment": [1000, 2000, 3000],
        },
    ),
    "footing_pressure": op(
        footing_pressure,
        "Rigid rectangular footing contact pressure",
        {"width": 3, "length": 4, "vertical_force": 500000, "moment_x": 20000, "moment_y": 10000},
    ),
}
from kernels.structures.load_generation import (
    wind_actions,
    lateral_distribution,
    combinations,
    earth_pressure,
    one_way_panel,
)
from kernels.structures.stability_tools import imperfection, action_envelopes, compare_results
from kernels.structures.interchange_full import export_project_csv, import_project_csv, map_external_ids
from kernels.structures.research_design import rc_rectangular_capacity, rebar_schedule
from kernels.structures.examples import column

SOURCE = {
    "standard": "synthetic benchmark",
    "edition": "research",
    "clause": "user input",
    "reviewer": "unreviewed",
}


def panel_frame() -> "_sl_typing.Any":
    from kernels.structures.examples import space

    return space()


def csv_fixture() -> "_sl_typing.Any":
    # Static original-format example constructed without invoking the new engine.
    import csv
    import io
    import json

    p = cantilever()
    s = io.StringIO()
    w = csv.writer(s)
    w.writerow(["schema", "record_type", "record_id", "payload_json"])
    w.writerow(["forma-1", "project", "project", json.dumps({"name": p["name"], "units": p["units"]})])
    for key in ("nodes", "members", "sections", "materials", "cases", "combinations"):
        for r in p[key]:
            w.writerow(["forma-1", key, r["id"], json.dumps(r)])
    return s.getvalue()


OPS4.update(
    {
        "wind_actions": op(
            wind_actions,
            "Explicit wind profile and directional actions",
            {
                "model": column(),
                "profile": [
                    {"height": 0, "pressure": 500},
                    {"height": 1.5, "pressure": 800},
                    {"height": 3, "pressure": 1200},
                ],
                "exposed_members": [
                    {"member": "M1", "width": 1, "coefficient": 1},
                    {"member": "M6", "width": 1, "coefficient": 1},
                ],
                "directions": [
                    {"id": "WINDX", "vector": [1, 0, 0]},
                    {"id": "WIND_NEGX", "vector": [-1, 0, 0]},
                ],
                "source": SOURCE,
            },
        ),
        "lateral_distribution": op(
            lateral_distribution,
            "User-specified lateral force distribution",
            {
                "model": column(),
                "levels": [
                    {"height": 1, "nodes": [{"node": "N2", "weight": 1000}]},
                    {"height": 3, "nodes": [{"node": "N6", "weight": 1000}]},
                ],
                "base_shear": 5000,
                "exponent": 1,
                "direction": [1, 0, 0],
                "case_id": "LAT",
                "source": SOURCE,
            },
        ),
        "combinations": op(
            combinations,
            "Explicit combination rules and exclusions",
            {
                "model": cantilever(),
                "rules": [{"id": "C1", "factors": {"TIP": 1.2, "SELF": 1.1}}],
                "exclusion_groups": [],
                "source": SOURCE,
            },
        ),
        "earth_pressure": op(
            earth_pressure,
            "Earth and hydrostatic pressure resultants",
            {"height": 3, "width": 1, "unit_weight": 18000, "K": 0.33, "surcharge": 1000},
        ),
        "one_way_panel": op(
            one_way_panel,
            "Rectangular tributary floor load",
            {
                "model": panel_frame(),
                "case": "GRAVITY",
                "edges": ["M5", "M7"],
                "pressure": [0, 0, -1000],
                "width": 3,
                "source": SOURCE,
            },
        ),
        "imperfection": op(
            imperfection,
            "Explicit eigenmode or measured imperfection",
            {"model": cantilever(), "shape": [[0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], "amplitude": 0.001},
        ),
        "action_envelopes": op(
            action_envelopes,
            "Simultaneous governing end-action envelope",
            {"model": cantilever(), "cases": ["TIP", "SELF", "TIP_SELF"]},
        ),
        "compare_results": op(
            compare_results,
            "Persistent-ID result revision comparison",
            {"before": cantilever(), "after": cantilever(), "case": "TIP"},
        ),
        "export_project_csv": op(export_project_csv, "Lossless original project CSV", {"model": cantilever()}),
        "import_project_csv": op(import_project_csv, "Read original project CSV", {"csv_text": csv_fixture()}),
        "external_id_mapping": op(
            map_external_ids,
            "External property identifier mapping",
            {
                "model": cantilever(),
                "material_map": {"EXT_STEEL": "STEEL"},
                "section_map": {"EXT_SECTION": "S1"},
                "source": "Synthetic exchange",
            },
        ),
        "rc_rect_section": op(
            rc_rectangular_capacity,
            "RC strain-compatible rectangular section",
            {
                "b": 0.3,
                "h": 0.5,
                "bars": [{"z": -0.2, "area": 0.0002}, {"z": 0.2, "area": 0.0002}],
                "concrete_strength": 30e6,
                "concrete_peak_strain": 0.002,
                "concrete_ultimate_strain": 0.0035,
                "steel_E": 2e11,
                "steel_fy": 500e6,
                "target_axial": -100000,
                "curvature": 0.002,
                "subdivisions": 100,
            },
        ),
        "rebar_schedule": op(
            rebar_schedule,
            "Explicit reinforcement quantity schedule",
            {"members": [{"mark": "B1", "diameter": 0.016, "count": 4, "straight_length": 4, "extra_length": 0.4}]},
        ),
    }
)
from kernels.structures.cable_dynamics import cable_chain, truss_time_history
from kernels.structures.nonlinear import truss_example

OPS4.update(
    {
        "cable_chain": op(
            cable_chain,
            "Connected nonlinear tension-only cable",
            {
                "span": 10,
                "sag": 0.5,
                "area": 0.001,
                "E": 2e11,
                "weight_per_length": 100,
                "segments": 10,
                "pretension": 5000,
            },
        ),
        "truss_time_history": op(
            truss_time_history,
            "Nonlinear multi-DOF axial time integration",
            {
                "project": truss_example(),
                "masses": {"A": 100, "B": 100},
                "dt": 0.0001,
                "samples": [0, 0.2, 0.5, 1, 0.5, 0],
                "rayleigh_alpha": 0.2,
            },
        ),
    }
)
