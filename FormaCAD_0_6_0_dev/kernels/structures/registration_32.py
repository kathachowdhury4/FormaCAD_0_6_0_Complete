"""Release 0.32 operations: production analysis, code design and STAAD exchange."""

from __future__ import annotations

from kernels.structures.pro_concrete import beam_section, column_section, concrete_design, isolated_footing
from kernels.structures.pro_connections import base_plate, bolted_splice, end_plate_moment, fin_plate
from kernels.structures.pro_dynamics import (
    critical_loads,
    member_diagrams,
    model_footings,
    moving_load,
    seismic_time_history,
)
from kernels.structures.pro_loads import (
    code_combinations,
    design_spectrum,
    floor_load,
    grid_building,
    is875_pressure,
    seismic_forces,
    storey_drift,
    wind_forces,
)
from kernels.structures.pro_report import design_report
from kernels.structures.pro_sections import section_library
from kernels.structures.pro_solver import professional_analysis
from kernels.structures.pro_staad import staad_export, staad_import
from kernels.structures.pro_steel import select_sections, steel_design, steel_member_check
from kernels.structures.registration_03 import op


def _building(column: str, beam: str, material: dict | None = None) -> dict:
    m = grid_building([6, 6], [5], [4, 3.5], column, beam, material)["model"]
    for z in (4, 7.5):
        m = floor_load(m, {"case": "DL", "level_m": z, "pressure_Pa": -4000})["model"]
        m = floor_load(m, {"case": "LL", "level_m": z, "pressure_Pa": -3000})["model"]
    return m


BASE = _building("HEB240", "ISMB350")
EQ = {
    "code": "IS1893",
    "id": "EQX",
    "direction": "X",
    "mass_source": [{"case": "DL", "factor": 1}, {"case": "LL", "factor": 0.25}],
    "building": "steel_frame",
    "data": {"zone": "IV", "soil": "medium", "R": 5},
}
WL = {
    "id": "WX",
    "direction": "X",
    "code": "IS875",
    "data": {"basic_speed_m_s": 50, "terrain": 2},
    "force_coefficient": 1.2,
}
QUAKE = seismic_forces(BASE, EQ)
FULL = wind_forces(QUAKE["model"], WL)["model"]
CB = code_combinations("IS", ["SELF", "DL"], ["LL"], ["WX"], QUAKE["cases"])
FULL = {**FULL, "combinations": CB["combinations"]}
COLS = [m["id"] for m in BASE["members"] if m["id"].startswith("C")]
BEAMS = [m["id"] for m in BASE["members"] if m["id"].startswith("B")]
STEEL = {**FULL, "design": {"code": "IS800", "strength": CB["strength"], "service": CB["service"]}}
AUTO = {
    **FULL,
    "design": {
        **STEEL["design"],
        "groups": [
            {"id": "columns", "members": COLS, "family": "HEB"},
            {"id": "beams", "members": BEAMS, "family": "ISMB"},
        ],
    },
}
RC = {
    **_building("RECT400X400", "RECT300X500", {"E": 2.5e10, "nu": 0.2, "rho": 2500}),
    "combinations": [{"id": "U1", "factors": {"SELF": 1.5, "DL": 1.5, "LL": 1.5}}],
    "design": {"code": "IS456", "fck_Pa": 25e6, "fy_Pa": 500e6},
}
MOTION = [0.0, 0.8, 2.1, 0.6, -1.7, -2.6, -0.4, 1.9, 1.2, -0.9, -0.3, 0.0]

OPS32 = {
    "section_library": op(section_library, "Steel section library and properties", {"family_name": "ISMB"}),
    "grid_building": op(
        grid_building,
        "Building generator from bays and storeys",
        {"bays_x": [6, 6], "bays_y": [5], "storeys_m": [4, 3.5], "column": "HEB240", "beam": "ISMB350"},
    ),
    "professional_analysis": op(
        professional_analysis, "Production frame and plate analysis with envelopes", {"model": FULL}
    ),
    "critical_loads": op(
        critical_loads, "Frame buckling factors for a combination", {"model": FULL, "combination": "IS-U1"}
    ),
    "member_diagrams": op(
        member_diagrams,
        "Force and moment diagram values",
        {"model": FULL, "case": "IS-U1", "component": "My"},
    ),
    "building_time_history": op(
        seismic_time_history,
        "Building time history for ground motion",
        {"model": BASE, "acceleration_m_s2": MOTION, "dt": 0.05, "direction": [1, 0, 0]},
    ),
    "moving_load_cases": op(
        moving_load,
        "Moving vehicle load case generator",
        {
            "model": BASE,
            "vehicle": {"members": ["BX1-0-0", "BX1-1-0"], "axles": [[60000, 0], [120000, 3]], "step_m": 1.0},
        },
    ),
    "is875_wind_pressure": op(
        is875_pressure,
        "IS 875 Part 3 design wind pressure",
        {"basic_speed_m_s": 50, "heights_m": [10, 20, 30], "terrain": 2},
    ),
    "wind_load_case": op(wind_forces, "Wind load case from IS 875, ASCE 7 or EN 1991", {"model": BASE, "wind": WL}),
    "seismic_load_case": op(
        seismic_forces, "Earthquake load case from IS 1893, ASCE 7 or EN 1998", {"model": BASE, "seismic": EQ}
    ),
    "code_design_spectrum": op(
        design_spectrum,
        "Design response spectrum from a code",
        {"code": "IS1893", "p": {"zone": "IV", "soil": "medium", "R": 5}},
    ),
    "floor_load": op(
        floor_load,
        "Floor load shared to beams",
        {"model": BASE, "floor": {"case": "FF", "level_m": 4, "pressure_Pa": -1000}},
    ),
    "code_load_combinations": op(
        code_combinations,
        "Load combinations for IS, ASCE 7 or Eurocode",
        {"code": "IS", "dead": ["DL"], "live": ["LL"], "wind": ["WX"], "seismic": ["EQX"]},
    ),
    "storey_drift": op(storey_drift, "Storey drift and torsional ratio", {"model": FULL, "cases": ["EQX"]}),
    "steel_member_check": op(
        steel_member_check,
        "Steel member check to IS 800, AISC 360 or EC3",
        {
            "profile": "ISMB400",
            "code": "IS800",
            "fy_Pa": 250e6,
            "fu_Pa": 410e6,
            "length_m": 4.0,
            "actions": [-200e3, 0, 60e3, 0, 90e3, 0],
        },
    ),
    "steel_design": op(steel_design, "Steel design of a whole model", {"model": STEEL}),
    "steel_section_selection": op(select_sections, "Automatic steel section selection", {"model": AUTO}),
    "rc_beam_design": op(
        beam_section,
        "Concrete beam design to IS 456, ACI 318 or EC2",
        {
            "b_m": 0.3,
            "h_m": 0.55,
            "cover_m": 0.03,
            "moments": {"sagging_Nm": 180e3, "hogging_Nm": 220e3},
            "V_N": 150e3,
            "T_Nm": 10e3,
            "fck_Pa": 25e6,
            "fy_Pa": 500e6,
        },
    ),
    "rc_column_check": op(
        column_section,
        "Concrete column biaxial check to IS 456, ACI 318 or EC2",
        {
            "b_m": 0.4,
            "h_m": 0.5,
            "cover_m": 0.04,
            "count": 8,
            "diameter_mm": 25,
            "fck_Pa": 25e6,
            "fy_Pa": 415e6,
            "loads": [[1500e3, 120e3, 60e3], [600e3, 200e3, 20e3]],
            "length_m": 3.2,
        },
    ),
    "concrete_design": op(concrete_design, "Concrete design of a whole model", {"model": RC}),
    "isolated_footing": op(
        isolated_footing,
        "Isolated footing design",
        {
            "column_b_m": 0.4,
            "column_h_m": 0.4,
            "loads": [[900e3, 20e3, 30e3, 10e3, 5e3]],
            "bearing_Pa": 200e3,
            "fck_Pa": 25e6,
            "fy_Pa": 500e6,
        },
    ),
    "model_footings": op(
        model_footings,
        "Footings for all supports of a model",
        {
            "model": RC,
            "footing": {"bearing_Pa": 200e3, "fck_Pa": 25e6, "fy_Pa": 500e6, "combinations": ["DL"]},
        },
    ),
    "fin_plate_connection": op(fin_plate, "Bolted fin plate shear connection", {"beam": "ISMB400", "shear_N": 200e3}),
    "end_plate_connection": op(
        end_plate_moment,
        "Extended end plate moment connection",
        {"beam": "ISMB400", "moment_Nm": 150e3, "shear_N": 120e3},
    ),
    "column_base_plate": op(
        base_plate,
        "Column base plate and anchors",
        {"column": "HEB300", "axial_N": 900e3, "moment_Nm": 120e3, "shear_N": 60e3},
    ),
    "bolted_beam_splice": op(
        bolted_splice,
        "Bolted cover plate splice",
        {"profile": "ISMB400", "moment_Nm": 110e3, "shear_N": 120e3},
    ),
    "staad_std_import": op(staad_import, "STAAD.Pro command file import", {"text": staad_export(BASE)["std_text"]}),
    "staad_std_export": op(staad_export, "STAAD.Pro command file export", {"model": FULL}),
    "design_report_pdf": op(design_report, "Printable design calculation report", {"model": STEEL, "kind": "steel"}),
}
