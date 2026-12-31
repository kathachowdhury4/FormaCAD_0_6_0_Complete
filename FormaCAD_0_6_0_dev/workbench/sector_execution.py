"""Explicit industry-to-executable capability mapping; no automatic qualification.

All routes are bounded component models, not sector-wide physics coverage.
Missing models stay listed as gaps; no unsupported substitution is implied.
"""

from .core import integer, require, digest
from .sector_upgrade import profile

# Each tuple: scientific route suffixes, CAM supplemental workflow suffixes,
# engineering capability still needing specialist implementation.
SECTORS = [
    ("laminate plate_buckling fatigue", "rotary_envelope ball_gouge", "Composite failure and delamination"),
    ("hertz oscillator", "sheet_nesting rest_raster", "Aircraft joint vibration coupling"),
    ("thermal_expansion oscillator", "rotary_envelope turning_stock", "Space thermal cycling and vacuum"),
    ("hertz fatigue", "multi_tool turning_stock", "Crash and elastohydrodynamic lubrication"),
    ("heat_wall thermal_expansion", "rest_raster exact_stock", "Battery electrochemistry and conjugate heat transfer"),
    ("fatigue oscillator", "sheet_nesting machine_envelope", "Rail weld fatigue"),
    ("plate_buckling thermal_expansion", "sheet_nesting sheet_profile", "Hull distortion and shell buckling"),
    ("fatigue pipe_flow", "turning_stock wire_taper", "Offshore wave loads and coupled fatigue"),
    ("plate_buckling fatigue", "peck_drill sheet_nesting", "Vehicle frame fatigue and welds"),
    ("hertz thermal_expansion", "turning_stock cutting_conditions", "Gear tooth contact and mesh dynamics"),
    ("oscillator thermal_expansion", "turning_stock trajectory_timing", "Shaft gyroscopic rotordynamics"),
    ("oscillator thermal_expansion", "cutting_conditions rotary_envelope", "Regenerative machining chatter"),
    ("hertz oscillator", "rotary_envelope access", "Articulated robot dynamics"),
    ("heat_wall thermal_expansion", "rest_raster wire_taper", "Polymer filling and shrinkage"),
    ("plate_buckling hertz springback", "wire_taper sheet_profile", "Plastic forming and springback"),
    ("heat_wall thermal_expansion", "rest_raster additive", "Melt solidification and phase change"),
    ("thermal_expansion hertz", "rest_raster rotary_envelope", "Thermoplastic forging and microstructure"),
    (
        "plate_buckling thermal_expansion springback",
        "sheet_nesting sheet_profile",
        "Forming-limit diagram and springback",
    ),
    ("hertz heat_wall", "rotary_envelope cutting_conditions", "Tool wear and detailed cutting mechanics"),
    ("thermal_expansion hertz", "scallop trajectory_timing", "Submicron machine error compensation"),
    ("fatigue plate_buckling", "machine_envelope peck_drill", "Large assemblies and weld fatigue"),
    ("thermal_expansion heat_wall", "additive access", "Powder-bed melt and distortion"),
    ("pipe_flow hertz", "turning_stock peck_drill", "Seal mechanics and pressure code design"),
    ("pipe_flow thermal_expansion", "peck_drill multi_tool", "Multiphase plant flow"),
    ("thermal_expansion oscillator creep", "turning_stock machine_envelope", "Creep and high-temperature fatigue"),
    ("thermal_expansion heat_wall", "sheet_nesting turning_stock", "Non-safety equipment specific load combinations"),
    ("fatigue laminate", "rotary_envelope ball_gouge", "Aeroelastic blade dynamics"),
    ("plate_buckling thermal_expansion", "sheet_nesting peck_drill", "Wind-load and tracker kinematics"),
    ("pipe_flow oscillator", "rotary_envelope ball_gouge", "Cavitation and fluid structure interaction"),
    ("heat_wall pipe_flow", "rest_raster sheet_profile", "Electrochemical species transport"),
    ("hertz fatigue", "turning_stock cutting_conditions", "Abrasive wear and bulk handling"),
    ("pipe_flow heat_wall", "multi_tool turning_stock", "Cavitation and water network hydraulics"),
    ("plate_buckling fatigue", "sheet_nesting peck_drill", "Structural connections and code checks"),
    ("heat_wall pipe_flow", "sheet_nesting sheet_profile", "Refrigeration cycle and conjugate flow"),
    ("hertz pipe_flow", "scallop rotary_envelope", "Medical cleaning validation and device safety"),
    ("hertz thermal_expansion", "rotary_envelope scallop", "Dental ceramic sintering"),
    ("hertz fatigue", "rotary_envelope additive", "Patient-specific contact and implant qualification"),
    ("pipe_flow heat_wall", "scallop turning_stock", "Powder compaction and hygienic validation"),
    ("pipe_flow heat_wall cstr", "rest_raster multi_tool", "Bioreactor mixing and species transport"),
    ("thermal_expansion heat_wall", "scallop trajectory_timing", "Vacuum molecular flow and cleanroom qualification"),
    ("heat_wall thermal_expansion", "sheet_nesting rest_raster", "Electromagnetic compatibility"),
    ("heat_wall thermal_expansion", "rest_raster sheet_profile", "Electromagnetic propagation"),
    ("thermal_expansion oscillator optical", "turning_stock scallop", "Optical ray tracing and wavefront error"),
    ("thermal_expansion oscillator", "trajectory_timing scallop", "Metrological uncertainty budget"),
    ("oscillator heat_wall", "sheet_nesting rest_raster", "Rotational assembly and vibration coupling"),
    ("thermal_expansion plate_buckling moisture", "sheet_nesting rest_raster", "Anisotropic moisture and wood joinery"),
    ("thermal_expansion hertz", "additive scallop", "Investment casting contraction"),
    ("hertz oscillator", "rest_raster additive", "Foam hyperelasticity and impact"),
    ("oscillator hertz", "turning_stock cutting_conditions", "Yarn tribology and path dynamics"),
    ("pipe_flow heat_wall", "sheet_profile turning_stock", "Sanitary validation and cleaning flow"),
    ("fatigue hertz", "sheet_nesting turning_stock", "Granular flow and abrasive wear"),
]

# Explicit applicability of added reduced-order models. These solve a component
# phenomenon only; the original specialist gap remains visible.
ADDITIONAL_PHYSICS = {
    1: "cantilever_beam",
    2: "acoustic_duct cantilever_beam",
    3: "heat_slab",
    4: "cantilever_beam heat_slab",
    5: "spherical_diffusion heat_slab",
    6: "cantilever_beam",
    7: "cantilever_beam",
    8: "cantilever_beam",
    9: "cantilever_beam",
    10: "cantilever_beam",
    11: "heat_slab cantilever_beam",
    12: "heat_slab",
    13: "cantilever_beam",
    14: "heat_slab",
    15: "heat_slab",
    16: "heat_slab",
    17: "heat_slab",
    18: "cantilever_beam",
    19: "heat_slab",
    20: "heat_slab",
    21: "cantilever_beam",
    22: "heat_slab",
    23: "darcy_series periodic_transport",
    24: "periodic_transport reaction_diffusion",
    25: "heat_slab",
    26: "heat_slab",
    27: "cantilever_beam",
    28: "heat_slab",
    29: "periodic_transport",
    30: "spherical_diffusion darcy_series",
    31: "darcy_series",
    32: "periodic_transport darcy_series",
    33: "cantilever_beam elliptic_rectangle",
    34: "acoustic_duct heat_slab",
    35: "periodic_transport",
    36: "heat_slab",
    37: "cantilever_beam",
    38: "reaction_diffusion darcy_series",
    39: "reaction_diffusion periodic_transport",
    40: "heat_slab",
    41: "heat_slab elliptic_rectangle",
    42: "heat_slab",
    43: "heat_slab",
    44: "heat_slab acoustic_duct",
    45: "acoustic_duct heat_slab",
    46: "cantilever_beam",
    47: "heat_slab",
    48: "heat_slab",
    49: "heat_slab",
    50: "periodic_transport heat_slab",
    51: "cantilever_beam darcy_series",
}


def capabilities(product, industry):
    from .operations import BY_ID

    industry = integer(industry, "industry", 1, 51)
    p = profile(industry, product)
    s, m, gap = SECTORS[industry - 1]
    routes = ["cad.topology_audit", "cad.assembly_clearance"] + [
        "science." + k for k in (s + " " + ADDITIONAL_PHYSICS[industry]).split()
    ]
    if product == "cam":
        routes += ["cam." + k for k in m.split()]
        if "rotary_envelope" in m.split():
            routes.append("cam.continuous_ac")
        if "trajectory_timing" in m.split():
            routes.append("cam.quintic_timing")
    if industry == 13:
        routes.extend(["cad.four_bar", "cam.robot_ik"])
    require(all(r in BY_ID and product in BY_ID[r].products for r in routes), "Invalid sector route mapping")
    return {
        "industry": industry,
        "product": product,
        "profile_sha256": p["profile_sha256"],
        "name": p["name"],
        "routes": [{"id": r, "title": BY_ID[r].title, "scope": "bounded component model"} for r in routes],
        "remaining_specialist_scope": gap,
        "official_standards_qualified": False,
        "release_authorized": False,
    }


def execute(product, industry, operation, params):
    from .operations import execute as run

    c = capabilities(product, industry)
    require(operation in {r["id"] for r in c["routes"]}, "Operation not mapped to sector")
    out = run(product, operation, params)
    return {
        "industry": industry,
        "product": product,
        "operation": operation,
        "profile_sha256": c["profile_sha256"],
        "input_sha256": digest(params),
        "result": out,
        "release_authorized": False,
    }
