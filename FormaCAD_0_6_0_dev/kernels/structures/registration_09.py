"""Structural analysis and engineering workflow expansions."""

from kernels.structures.registration_03 import op
from kernels.structures.examples import cantilever
from kernels.structures.member_loads import generalized_member_loads
from kernels.structures.connection_depth import panel_zone, connection_backbone, base_plate_contact
from kernels.structures.algebraic_multigrid import amg_frame
from kernels.structures.design_workflow import batch_member_rules, rule_revision_diff
from kernels.structures.material_design import (
    masonry_wall,
    timber_member,
    fastener_bearing,
    aluminium_section,
    reinforcement_strip,
)
from copy import deepcopy

m = cantilever()
pack = {
    "standard": "Synthetic mechanics",
    "edition": "not a standard",
    "revision": "1",
    "source": "Research fixture, unreviewed",
    "inputs": [
        {"id": "N", "unit": "N"},
        {"id": "A", "unit": "m2", "min": 1e-9},
        {"id": "limit", "unit": "Pa", "min": 1},
    ],
    "rules": [
        {"id": "stress", "clause": "EXAMPLE", "expression": "abs(N)/A", "unit": "Pa"},
        {
            "id": "ratio",
            "clause": "EXAMPLE",
            "expression": "stress/limit",
            "unit": "1",
            "acceptance": "ratio <= 1",
        },
    ],
}
pack2 = deepcopy(pack)
pack2["revision"] = "2"
pack2["rules"][1]["acceptance"] = "ratio <= 0.95"
OPS9 = {
    "generalized_member_loads": op(
        generalized_member_loads,
        "Distributed moments and linear thermal gradients",
        {
            "model": m,
            "case": "TIP",
            "distributed_moments": [{"member": "M1", "ma": [0, 0, 100], "mb": [0, 0, 200]}],
            "thermal_gradients": [{"member": "M1", "dT_dy_K_m": 30}],
            "solve": True,
        },
    ),
    "panel_zone": op(
        panel_zone,
        "Elastic connection shear panel",
        {
            "column_web_thickness": 0.012,
            "panel_width": 0.3,
            "panel_height": 0.4,
            "shear_modulus": 80e9,
            "yield_shear_stress": 140e6,
            "moment": 30000,
        },
    ),
    "connection_backbone": op(
        connection_backbone,
        "Tabulated connection rotation response",
        {
            "rotations": [0, 0.01, 0.02, 0.04],
            "moments": [0, 20000, 30000, 35000],
            "rotation_history": [0, 0.01, 0.02, 0.005, -0.01, 0],
            "unloading_stiffness": 3e6,
            "source": "Synthetic demonstration",
        },
    ),
    "base_plate_contact": op(
        base_plate_contact,
        "Rigid base plate contact and anchor equilibrium",
        {
            "width": 0.5,
            "length": 0.6,
            "compression": 200000,
            "moment_x": 50000,
            "moment_y": 20000,
            "subgrade": 1e10,
            "anchors": [{"xy": [x, y], "stiffness": 1e8} for x in [-0.2, 0.2] for y in [-0.25, 0.25]],
        },
    ),
    "amg_frame": op(amg_frame, "Smoothed aggregation multigrid preconditioned solver", {"model": m, "case": "TIP"}),
    "batch_member_rules": op(
        batch_member_rules,
        "Apply user rule packs to solved member ends",
        {"model": m, "pack": pack, "parameters": {"M1": {"limit": 200e6}}, "cases": ["TIP"]},
    ),
    "rule_revision_diff": op(
        rule_revision_diff, "Compare versioned design rule packs", {"before": pack, "after": pack2}
    ),
    "masonry_wall": op(
        masonry_wall,
        "Masonry compression, shear and elastic buckling screens",
        {
            "width": 1,
            "thickness": 0.2,
            "height": 3,
            "compression": 50000,
            "moment": 2000,
            "shear": 5000,
            "compressive_design_stress": 2e6,
            "shear_design_stress": 0.2e6,
            "E": 5e9,
        },
    ),
    "timber_member": op(
        timber_member,
        "Timber elastic and combined stress checks",
        {
            "area": 0.025,
            "section_modulus": 0.001,
            "weak_inertia": 0.00004,
            "E_parallel": 12e9,
            "effective_length": 3,
            "axial_force": -20000,
            "moment": 5000,
            "shear": 2000,
            "design_bending": 18e6,
            "design_compression": 12e6,
            "design_tension": 10e6,
            "design_shear": 2e6,
            "shear_area": 0.02,
        },
    ),
    "fastener_bearing": op(
        fastener_bearing,
        "Fastener projected bearing and shear screening",
        {
            "diameter": 0.012,
            "member_thickness": 0.05,
            "bearing_design_stress": 20e6,
            "fastener_shear_resistance": 15000,
            "count": 4,
            "force": 20000,
        },
    ),
    "aluminium_section": op(
        aluminium_section,
        "Aluminium section with heat affected reduction",
        {
            "area": 0.01,
            "net_area": 0.009,
            "section_modulus": 0.0003,
            "shear_area": 0.005,
            "E": 70e9,
            "proof_stress": 200e6,
            "tensile_strength": 250e6,
            "heat_affected_fraction": 0.15,
            "heat_affected_reduction": 0.6,
            "axial_force": -80000,
            "moment": 8000,
            "shear": 20000,
            "elastic_buckling_force": 200000,
        },
    ),
    "reinforcement_strip": op(
        reinforcement_strip,
        "Reinforcement strip bar spacing selection",
        {
            "moment_per_width": 50000,
            "width": 1,
            "lever_arm": 0.16,
            "steel_design_stress": 400e6,
            "min_ratio": 0.001,
            "max_ratio": 0.03,
            "concrete_depth": 0.2,
            "bar_diameters": [0.01, 0.012, 0.016, 0.02],
            "spacing_min": 0.08,
            "spacing_max": 0.25,
        },
    ),
}
from kernels.structures.interaction_plasticity import interaction_hinge

OPS9["interaction_hinge"] = op(
    interaction_hinge,
    "Axial biaxial bending coupled plastic hinge return mapping",
    {
        "stiffness": [2e8, 4e7, 3e7],
        "capacity": [200000, 100000, 80000],
        "deformation_history": [
            [0, 0, 0],
            [0.0005, 0.001, 0.001],
            [0.002, 0.003, 0.003],
            [0.004, 0.008, 0.005],
            [0.002, 0.004, 0.002],
            [0, 0, 0],
            [-0.002, -0.003, -0.003],
        ],
        "hardening_per_joule": 0.0001,
    },
)
