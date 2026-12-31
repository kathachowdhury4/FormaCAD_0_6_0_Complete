"""Operations: walls, detailing, foundations, drawings, further codes and exchange."""

from __future__ import annotations

from kernels.structures.pro_codes import (
    aluminium_member,
    international_beam,
    international_steel,
    other_design,
    timber_member,
)
from kernels.structures.pro_connections import column_side, gusset_connection, hollow_joint, seat_angle, web_cleat
from kernels.structures.pro_detailing import (
    concrete_fire,
    crack_width,
    development_length,
    ductile_frame,
    fatigue_life,
    rc_deflection,
    steel_fire,
    steel_seismic,
)
from kernels.structures.pro_drawings import bar_schedule, reinforcement_drawings
from kernels.structures.pro_exchange import bim_connectors, ifc_export, ifc_import
from kernels.structures.pro_foundations import combined_footing, pile_cap, pile_capacity, raft_design
from kernels.structures.pro_mesh import building_slabs, mesh_panels, taper_member
from kernels.structures.pro_nonlinear import cable_analysis, pushover
from kernels.structures.pro_steel import web_bearing
from kernels.structures.pro_walls import coupling_beam, shear_wall_design, wall_design
from kernels.structures.registration_03 import op
from kernels.structures.registration_32 import BASE, CB, FULL, RC, STEEL

CONC = {"id": "C25", "E": 2.5e10, "nu": 0.2, "rho": 2500}
WALLED = mesh_panels(
    {**FULL, "materials": [*FULL["materials"], CONC]},
    [
        {
            "id": f"W{k + 1}",
            "corners": [f"N{k}-0-0", f"N{k}-0-1", f"N{k + 1}-0-1", f"N{k + 1}-0-0"],
            "thickness": 0.2,
            "material": "C25",
            "kind": "wall",
        }
        for k in (0, 1)
    ],
    1.0,
)["model"]
CABLE = {
    "name": "Cable",
    "units": "SI",
    "up": "Z",
    "nodes": [
        {"id": "a", "xyz": [0, 0, 0], "fix": [True] * 6},
        {"id": "b", "xyz": [60, 0, 0], "fix": [True] * 6},
    ],
    "materials": [{"id": "S", "E": 1.6e11, "nu": 0.3, "rho": 7850}],
    "sections": [{"id": "c", "A": 2e-3, "Iy": 1e-9, "Iz": 1e-9, "J": 1e-9}],
    "members": [{"id": "cable", "i": "a", "j": "b", "material": "S", "section": "c"}],
    "cases": [{"id": "G", "gravity": [0, 0, -9.80665]}],
}
STRENGTH = CB["strength"]

OPS33 = {
    "mesh_panels": op(
        mesh_panels,
        "Automatic mesh of slabs and walls",
        {
            "model": {**BASE, "materials": [*BASE["materials"], CONC]},
            "size_m": 1.0,
            "panels": [
                {
                    "id": "SL1",
                    "corners": ["N1-0-0", "N1-1-0", "N1-1-1", "N1-0-1"],
                    "thickness": 0.15,
                    "material": "C25",
                    "openings": [[1, 1, 2, 2]],
                    "pressure": 3000,
                    "case": "SLAB",
                }
            ],
        },
    ),
    "building_slabs": op(
        building_slabs,
        "Mesh a slab on every floor panel",
        {
            "model": {**BASE, "materials": [*BASE["materials"], CONC]},
            "thickness_m": 0.15,
            "material": "C25",
            "size_m": 1.5,
            "load_Pa": 3000,
        },
    ),
    "tapered_member": op(
        taper_member,
        "Tapered plate girder member",
        {
            "model": BASE,
            "member": "BX2-0-0",
            "start": [0.6, 0.2, 0.008, 0.012],
            "end": [0.3, 0.2, 0.008, 0.012],
        },
    ),
    "web_bearing_check": op(
        web_bearing,
        "Web bearing, buckling and stiffeners",
        {"profile": "ISMB400", "force_N": 6e5, "bearing_m": 0.1, "fy_Pa": 250e6},
    ),
    "shear_wall_design": op(
        shear_wall_design,
        "Shear wall design for a whole model",
        {"model": WALLED, "wall": {"fck_Pa": 25e6, "fy_Pa": 500e6, "strength": STRENGTH}},
    ),
    "wall_pier_design": op(
        wall_design,
        "Single shear wall pier design",
        {
            "length_m": 4,
            "thickness_m": 0.25,
            "height_m": 3.5,
            "loads": [[3e6, 1.2e6, 6e6], [1.5e6, 1.2e6, 5e6]],
            "fck_Pa": 25e6,
            "fy_Pa": 500e6,
        },
    ),
    "coupling_beam": op(
        coupling_beam,
        "Diagonally reinforced coupling beam",
        {"length_m": 1.5, "depth_m": 0.8, "width_m": 0.25, "V_N": 3e5, "fck_Pa": 25e6, "fy_Pa": 500e6},
    ),
    "ductile_frame_check": op(
        ductile_frame, "Ductile concrete frame to IS 13920 or ACI 318", {"model": RC, "code": "IS13920"}
    ),
    "steel_seismic_check": op(steel_seismic, "Seismic steel rules of IS 800 or AISC 341", {"model": STEEL}),
    "crack_width": op(
        crack_width,
        "Concrete crack width",
        {
            "b_m": 0.3,
            "h_m": 0.6,
            "cover_m": 0.03,
            "bars": 4,
            "diameter_mm": 20,
            "M_service_Nm": 1.5e5,
            "fck_Pa": 25e6,
        },
    ),
    "bar_anchorage": op(
        development_length,
        "Bar anchorage and lap length",
        {"diameter_mm": 20, "fck_Pa": 25e6, "fy_Pa": 500e6},
    ),
    "concrete_deflection": op(
        rc_deflection,
        "Long-term concrete beam deflection",
        {
            "b_m": 0.3,
            "h_m": 0.6,
            "cover_m": 0.045,
            "tension_mm2": 1570,
            "compression_mm2": 400,
            "span_m": 7,
            "w_dead_N_m": 15e3,
            "w_live_N_m": 10e3,
            "fck_Pa": 25e6,
        },
    ),
    "concrete_fire_check": op(
        concrete_fire,
        "Concrete fire resistance table",
        {"element": "beam", "minutes": 120, "size_mm": 300, "cover_mm": 40},
    ),
    "steel_fire_check": op(
        steel_fire,
        "Steel temperature in fire",
        {"profile": "IPE300", "load_ratio": 0.6, "minutes": 60, "protection_mm": 25},
    ),
    "fatigue_check": op(
        fatigue_life,
        "Fatigue damage of a welded detail",
        {"detail_category_MPa": 80, "spectrum": [[80, 1e5], [40, 1e6]]},
    ),
    "combined_footing": op(
        combined_footing,
        "Combined footing for columns in a line",
        {
            "columns": [[0, 1.0e6, 0.4, 0.4], [4.5, 1.4e6, 0.4, 0.4]],
            "bearing_Pa": 2e5,
            "fck_Pa": 25e6,
            "fy_Pa": 500e6,
        },
    ),
    "raft_design": op(
        raft_design,
        "Raft foundation analysed with the structure",
        {
            "model": FULL,
            "raft": {
                "thickness_m": 0.5,
                "subgrade_N_m3": 2e7,
                "bearing_Pa": 1.5e5,
                "fck_Pa": 25e6,
                "fy_Pa": 500e6,
                "mesh_m": 1.0,
                "service": [c["id"] for c in FULL["combinations"] if "-S" in c["id"]][:1],
                "strength": ["IS-U1"],
            },
        },
    ),
    "pile_capacity": op(
        pile_capacity,
        "Pile capacity from soil layers to IS 2911",
        {
            "diameter_m": 0.5,
            "length_m": 15,
            "layers": [
                {"thickness_m": 5, "kind": "clay", "gamma_N_m3": 18000, "cu_Pa": 30000},
                {"thickness_m": 20, "kind": "sand", "gamma_N_m3": 19000, "phi_deg": 34},
            ],
        },
    ),
    "pile_group_cap": op(
        pile_cap,
        "Pile group and pile cap design",
        {
            "column_b_m": 0.5,
            "column_h_m": 0.5,
            "loads": [[3e6, 1e5, 1.5e5]],
            "pile_diameter_m": 0.5,
            "pile_safe_N": 8e5,
            "fck_Pa": 25e6,
            "fy_Pa": 500e6,
        },
    ),
    "bar_bending_schedule": op(bar_schedule, "Bar bending schedule", {"model": RC}),
    "reinforcement_drawings": op(reinforcement_drawings, "Reinforcement drawings in DXF and PDF", {"model": RC}),
    "building_pushover": op(
        pushover,
        "Pushover with plastic hinges for a whole building",
        {
            "model": {k: v for k, v in FULL.items() if k != "combinations"},
            "push": {"gravity": {"SELF": 1, "DL": 1, "LL": 0.25}, "lateral": "EQX", "direction": "X"},
        },
    ),
    "cable_analysis": op(
        cable_analysis,
        "Cable analysis with large displacements",
        {
            "model": CABLE,
            "cable": {
                "cables": [{"member": "cable", "unstressed_length_m": 60.3}],
                "combination": "G",
                "segments": 12,
            },
        },
    ),
    "column_side_check": op(
        column_side,
        "Column side of a moment connection",
        {"column": "HEB240", "beam": "ISMB400", "moment_Nm": 1.5e5, "axial_column_N": 8e5},
    ),
    "gusset_connection": op(
        gusset_connection, "Bolted brace to gusset connection", {"brace": "ISA100X100X10", "force_N": 2.4e5}
    ),
    "web_cleat_connection": op(web_cleat, "Double web cleat connection", {"beam": "ISMB400", "shear_N": 2.4e5}),
    "seat_angle_connection": op(seat_angle, "Seat angle connection", {"beam": "ISMB300", "shear_N": 8e4}),
    "hollow_section_joint": op(
        hollow_joint,
        "Welded hollow section joint to EN 1993-1-8",
        {"chord": "SHS200X8", "brace": "SHS100X5", "angle_deg": 45, "brace_force_N": 3e5, "kind": "K"},
    ),
    "international_steel_check": op(
        international_steel,
        "Steel member to AS 4100, CSA S16, BS 5950 or GB 50017",
        {
            "profile": "HEB240",
            "code": "AS4100",
            "fy_Pa": 300e6,
            "length_m": 4,
            "actions": [-5e5, 0, 4e4, 0, 6e4, 5e3],
        },
    ),
    "international_beam_design": op(
        international_beam,
        "Concrete beam to AS 3600, CSA A23.3, BS 8110 or GB 50010",
        {
            "b_m": 0.3,
            "h_m": 0.55,
            "cover_m": 0.03,
            "moment_Nm": 2e5,
            "shear_N": 1.5e5,
            "fc_Pa": 30e6,
            "fy_Pa": 500e6,
            "code": "AS3600",
        },
    ),
    "timber_member_design": op(
        timber_member,
        "Timber member to EC5, NDS or IS 883",
        {"b_m": 0.1, "h_m": 0.2, "length_m": 3, "grade": "C24", "actions": [-2e4, 5e3, 4e3, 0]},
    ),
    "aluminium_member_design": op(
        aluminium_member,
        "Aluminium member to EN 1999 or ADM",
        {"profile": "CHS100X5", "alloy": "6061-T6", "length_m": 2, "actions": [-5e4, 0, 1e4, 0, 4e3, 0]},
    ),
    "model_design_other_code": op(
        other_design,
        "Whole model to a further steel, timber or aluminium code",
        {"model": FULL, "design": {"code": "AS4100", "steel_grade": "E250", "strength": STRENGTH}},
    ),
    "ifc_building_export": op(ifc_export, "IFC4 export for Revit, Tekla and other BIM software", {"model": FULL}),
    "ifc_building_import": op(
        ifc_import, "IFC import of beams, columns and braces", {"text": ifc_export(BASE)["ifc_text"]}
    ),
    "bim_link_scripts": op(bim_connectors, "Revit and Tekla link scripts", {}),
}
