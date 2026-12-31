"""Named solver routes with reproducible example inputs.

The examples prove that a route runs. They are not physical validation.
"""

from __future__ import annotations

ROUTE_EXAMPLES = {
    "engineering.weld_temperature": (
        "kernels.engineering.manufacturing.welding:rosenthal_thick",
        dict(q=3000, v=0.005, k=30, alpha=8e-6, T0=20, x=-0.01, y=0.005, z=0),
    ),
    "engineering.weld_cooling": ("kernels.engineering.manufacturing.welding:t85", dict(q_per_len=1e6)),
    "engineering.weld_distortion": (
        "kernels.engineering.manufacturing.welding:distortion",
        dict(q_per_len=1e6, t=0.008, L=2, w_plate=0.3),
    ),
    "engineering.riser": (
        "kernels.engineering.manufacturing.casting_ext:riser_design",
        dict(V_cast_cm3=200, A_cast_cm2=180),
    ),
    "engineering.gating": ("kernels.engineering.manufacturing.casting_ext:gating", dict(mass_kg=10)),
    "engineering.casting_feed": ("kernels.engineering.manufacturing.casting_ext:feeding_distance", dict(T_mm=25)),
    "engineering.casting_yield": (
        "kernels.engineering.manufacturing.casting_ext:yield_",
        dict(casting_kg=10, risers_kg=3, gating_kg=2),
    ),
    "engineering.casting_microstructure": ("kernels.engineering.manufacturing.casting_ext:sdas", dict(t_local_s=120)),
    "engineering.casting_chill": ("kernels.engineering.manufacturing.casting_ext:chill_effect", dict(M_cm=1.5)),
    "engineering.casting_cost": ("kernels.engineering.manufacturing.casting_ext:casting_cost", dict(mass_kg=2)),
    "engineering.cost_machining": (
        "kernels.engineering.manufacturing.dfma_ext:cost_machining",
        dict(volume_removed_cm3=20, stock_kg=2),
    ),
    "engineering.cost_moulding": (
        "kernels.engineering.manufacturing.dfma_ext:cost_moulding",
        dict(part_mass_g=40, projected_area_cm2=30, wall_mm=2),
    ),
    "engineering.cost_sheet": (
        "kernels.engineering.manufacturing.dfma_ext:cost_sheetmetal",
        dict(blank_area_cm2=200, thickness_mm=1, perimeter_cm=70),
    ),
    "engineering.cost_additive": ("kernels.engineering.manufacturing.dfma_ext:cost_am", dict(part_volume_cm3=10)),
    "engineering.material_selection": (
        "kernels.engineering.manufacturing.dfma_ext:ashby",
        dict(index="stiff_light_beam"),
    ),
    "engineering.process_selection": (
        "kernels.engineering.manufacturing.dfma_ext:process_select",
        dict(volume=1000, material_class="metal", tolerance_mm=0.1),
    ),
    "engineering.mems_pull_in": ("kernels.engineering.manufacturing.mems_ext:pull_in", dict(k=2, A=1e-8, g0=2e-6)),
    "engineering.mems_resonator": (
        "kernels.engineering.manufacturing.mems_ext:resonator",
        dict(E=160e9, rho=2330, L=100e-6, w=10e-6, t=2e-6),
    ),
    "engineering.mems_damping": (
        "kernels.engineering.manufacturing.mems_ext:squeeze_film",
        dict(mu=1.8e-5, L=100e-6, w=10e-6, g=2e-6),
    ),
    "engineering.mems_capacitance": (
        "kernels.engineering.manufacturing.mems_ext:capacitance",
        dict(A=1e-8, g=2e-6, w=1e-4),
    ),
    "engineering.oee": (
        "kernels.engineering.operations.oee:oee",
        dict(planned_s=28800, breakdown_s=1200, setup_s=600, ideal_cycle_s=60, total_count=400, good_count=390),
    ),
    "engineering.takt": ("kernels.engineering.operations.lean:takt_time", dict(available_s=28800, demand_units=200)),
    "engineering.kanban": (
        "kernels.engineering.operations.lean:kanban_count",
        dict(demand_per_h=25, lead_time_h=2, container=10),
    ),
    "engineering.robot_reach": (
        "kernels.engineering.robotics.cell_tools:reachable_2link",
        dict(x=1, y=0.5, l1=1, l2=0.8),
    ),
    "engineering.robot_ik": ("kernels.engineering.robotics.cell_tools:ik_2link", dict(x=1, y=0.5, l1=1, l2=0.8)),
    "engineering.robot_motion": (
        "kernels.engineering.robotics.cell_tools:scurve_profile",
        dict(L=1, vmax=0.5, amax=1, jmax=4),
    ),
    "engineering.robot_base": (
        "kernels.engineering.robotics.cell_tools:base_placement",
        dict(targets=[[0, 0], [0.5, 0], [0, 0.5]], reach_min=0.1, reach_max=1.5, n=25),
    ),
    "engineering.control_chart": (
        "kernels.engineering.quality.quality_tools:western_electric",
        dict(x=[1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8], mu=1, sigma=0.1),
    ),
    "engineering.supplier_score": (
        "kernels.engineering.quality.quality_tools:supplier_scorecard",
        dict(ppm=120, otd=0.95, cost_index=1.05),
    ),
    "engineering.target_impedance": (
        "kernels.engineering.rf_electronics.electronics:target_impedance",
        dict(V=1.2, ripple=0.05, I_step=10),
    ),
    "engineering.cold_plate": (
        "kernels.engineering.rf_electronics.electronics:cold_plate",
        dict(n_ch=8, w=0.002, h=0.003, L=0.15, Q_lpm=2, q_watts=50),
    ),
    "engineering.availability": (
        "kernels.engineering.rf_electronics.electronics:availability",
        dict(mtbf=10000, mttr=4),
    ),
    "engineering.room_modes": (
        "kernels.engineering.acoustics_fem.helmholtz:room_modes",
        dict(lx=5, ly=4, nx=12, ny=10, k=5),
    ),
    "engineering.piezo_bar": (
        "kernels.engineering.coupled_fields.core:piezo_bar_k31",
        dict(length=0.05, rho=7500, s11e=16e-12, k31=0.32),
    ),
    "engineering.piezo_stack": (
        "kernels.engineering.coupled_fields.core:piezo_stack_static",
        dict(n_layers=30, d33=450e-12, voltage=100, area=1e-4, thickness=0.0001, s33e=18e-12),
    ),
    "engineering.thermoelastic_bar": (
        "kernels.engineering.coupled_fields.core:thermoelastic_bar",
        dict(length=1, area=0.001, E=200e9, alpha=12e-6, dT=50, n_el=8),
    ),
    "engineering.viscoelastic": (
        "kernels.engineering.computer_aided.materials_ext:prony_relaxation",
        dict(t=[0, 1, 10, 100], E_inf=1e6, Ei=[2e6], taui=[10]),
    ),
    "engineering.stress_concentration": (
        "kernels.engineering.civil.elasticity:kirsch",
        dict(S=1e6, a=0.01, r=0.01, theta=1.57079632679),
    ),
    "engineering.pressure_cylinder": (
        "kernels.engineering.civil.elasticity:lame",
        dict(a=0.01, b=0.02, pi=1e6, po=0, r=0.015),
    ),
    "engineering.rotating_disc": (
        "kernels.engineering.civil.elasticity:rotating_disc",
        dict(rho=7850, omega=100, nu=0.3, b=0.1, r=0.05),
    ),
    "engineering.torsion_rectangle": ("kernels.engineering.civil.elasticity:j_rect_series", dict(a=0.02, b=0.01)),
}

_PLY = {
    "E1": 130e9,
    "E2": 10e9,
    "G12": 5e9,
    "G13": 5e9,
    "G23": 3e9,
    "nu12": 0.28,
    "thickness": 0.000125,
    "angle_deg": 0,
}
_TET = {
    "nodes": [
        {"id": "n0", "xyz": [0, 0, 0], "fix": [True, True, True]},
        {"id": "n1", "xyz": [1, 0, 0], "fix": [False, True, True], "force": [1000, 0, 0]},
        {"id": "n2", "xyz": [0, 1, 0], "fix": [True, True, True]},
        {"id": "n3", "xyz": [0, 0, 1], "fix": [True, True, True]},
    ],
    "solids": [{"id": "s", "nodes": ["n0", "n1", "n2", "n3"], "mu": 80e9, "lambda": 120e9}],
}
ROUTE_EXAMPLES.update(
    {
        "structures.example_laminate": (
            "kernels.structures.laminate_shell:laminate_properties",
            {"plies": [_PLY, {**_PLY, "angle_deg": 90}, {**_PLY, "angle_deg": 90}, _PLY]},
        ),
        "structures.example_laminate_response": (
            "kernels.structures.laminate_shell:laminate_response",
            {
                "plies": [_PLY, {**_PLY, "angle_deg": 90}],
                "membrane_strain": [0.001, 0, 0],
                "curvature": [0, 0, 0],
                "transverse_shear": [0, 0],
            },
        ),
        "structures.example_continuum_mesh": (
            "kernels.structures.continuum:rectangle_mesh",
            {"width": 1, "height": 0.2, "nx": 5, "ny": 2, "thickness": 0.01, "E": 200e9, "nu": 0.3},
        ),
        "structures.example_plastic_material": (
            "kernels.structures.j2_plastic:material_history",
            {
                "strains": [[0, 0, 0, 0, 0, 0], [0.002, 0, 0, 0, 0, 0], [0.01, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
                "E": 200e9,
                "nu": 0.3,
                "yield_stress": 250e6,
                "hardening": 1e9,
            },
        ),
        "structures.example_hinge_interaction": (
            "kernels.structures.interaction_plasticity:interaction_hinge",
            {"stiffness": [1000, 1000], "capacity": [10, 10], "deformation_history": [[0, 0], [0.02, 0.01], [0, 0]]},
        ),
        "structures.example_rigid_body": (
            "kernels.structures.lie_dynamics:so3_rigid_body",
            {
                "inertia": [[1, 0, 0], [0, 2, 0], [0, 0, 3]],
                "omega_body": [0.2, 0.3, 0.4],
                "torque_spatial": [0, 0, 0],
                "dt": 0.01,
                "steps": 30,
            },
        ),
        "structures.example_adaptive_solid": (
            "kernels.structures.live_remesh:adaptive_hyperelastic_tet",
            {"project": _TET, "load_factors": [0.5, 1.0], "current_edge_limit_m": 1.5, "max_refinements": 1},
        ),
        "structures.example_surface_contact": (
            "kernels.structures.contact_fracture:triangular_contact_equilibrium",
            {
                "point": [0.2, 0.2, 0.01],
                "surface": {
                    "nodes": [
                        {"id": "a", "xyz": [0, 0, 0]},
                        {"id": "b", "xyz": [1, 0, 0]},
                        {"id": "c", "xyz": [0, 1, 0]},
                    ],
                    "triangles": [{"id": "f", "nodes": ["a", "b", "c"]}],
                },
                "anchor_stiffness": [1000, 1000, 1000],
                "forces": [[0, 0, -20], [2, 0, -20]],
                "normal_penalty": 1e6,
                "tangent_penalty": 1e5,
                "friction": 0.3,
            },
        ),
    }
)
