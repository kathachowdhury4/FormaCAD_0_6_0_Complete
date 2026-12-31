"""Explicit dispatch for supported extended operations. No arbitrary code execution."""

import typing as _sl_typing

from kernels.structures.advanced_frame import solve_advanced, extended_model
from kernels.structures.continuum import solve_continuum, rectangle_mesh
from kernels.structures.advanced_dynamics import mass_participation, spectrum, newmark
from kernels.structures.sections import section_properties, polygon_properties
from kernels.structures.project_tools import (
    audit,
    quantities,
    diff,
    export_tables,
    export_dxf,
    grid_frame,
    serviceability_screen,
    import_tables,
    import_dxf_lines,
)
from kernels.structures.examples import cantilever
from kernels.structures.second_order import pdelta, harmonic
from kernels.structures.moving import moving_load
from kernels.structures.uncertainty_plus import load_uncertainty, pareto_sections
from kernels.structures.geometry_plus import renumber, merge_nodes, reaction_group


# args, mandatory args, callable, human title, example. Every operation is explicit.
def model_op(fn: "_sl_typing.Any", title: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
    return (fn, ("model",), ("model",), title, {"model": cantilever()})


OPS = {
    "advanced_frame": model_op(solve_advanced, "Extended sparse frame statics"),
    "advanced_validate": model_op(extended_model, "Validate extended frame input"),
    "continuum": (
        solve_continuum,
        ("project",),
        ("project",),
        "Continuum finite element statics",
        {"project": rectangle_mesh(2, 1, 4, 3, 0.1, 2e11, 0.25, traction_pa=1e6)},
    ),
    "rectangle_mesh": (
        rectangle_mesh,
        ("width", "height", "nx", "ny", "thickness", "E", "nu", "mode", "traction_pa"),
        ("width", "height", "nx", "ny", "thickness", "E", "nu"),
        "Generate triangular membrane mesh",
        {
            "width": 2,
            "height": 1,
            "nx": 4,
            "ny": 3,
            "thickness": 0.1,
            "E": 2e11,
            "nu": 0.25,
            "traction_pa": 1e6,
        },
    ),
    "participation": (
        mass_participation,
        ("model", "direction", "mode_count"),
        ("model", "direction"),
        "Modal mass participation",
        {"model": cantilever(), "direction": [0, 0, 1], "mode_count": 6},
    ),
    "spectrum": (
        spectrum,
        ("model", "direction", "periods", "acceleration", "mode_count", "damping", "combination"),
        ("model", "direction", "periods", "acceleration"),
        "User-defined response spectrum",
        {
            "model": cantilever(),
            "direction": [0, 0, 1],
            "periods": [0, 0.1, 1, 10],
            "acceleration": [1, 2, 1, 0.1],
            "combination": "CQC",
            "mode_count": 6,
        },
    ),
    "newmark": (
        newmark,
        ("model", "dt", "samples", "node", "dof", "direction", "case", "rayleigh_alpha", "rayleigh_beta"),
        ("model", "dt", "samples", "node"),
        "Direct time integration",
        {
            "model": cantilever(),
            "dt": 0.005,
            "samples": [0, 1, 1, 1, 0, 0, 0],
            "node": "N2",
            "dof": "uz",
            "direction": [0, 0, 1],
            "rayleigh_alpha": 0.1,
        },
    ),
    "section": (
        section_properties,
        ("shape", "id", "dimensions"),
        ("shape", "id", "dimensions"),
        "Parametric section geometry",
        {"shape": "tube", "id": "TUBE", "dimensions": {"d": 0.2, "t": 0.01}},
    ),
    "audit": (
        audit,
        ("model", "tolerance"),
        ("model",),
        "Model quality diagnostics",
        {"model": cantilever(), "tolerance": 1e-5},
    ),
    "takeoff": model_op(quantities, "Analytical quantities and mass"),
    "diff": (
        diff,
        ("before", "after"),
        ("before", "after"),
        "Compare project revisions",
        {"before": cantilever(), "after": cantilever()},
    ),
    "tables": model_op(export_tables, "Export node and member CSV"),
    "dxf": model_op(export_dxf, "Export analytical line DXF"),
    "grid": (
        grid_frame,
        ("nx", "ny", "nz", "bay_x", "bay_y", "storey", "section_b", "section_h", "E", "nu", "rho", "dead_n"),
        ("nx", "ny", "nz", "bay_x", "bay_y", "storey"),
        "Generate regular space frame",
        {"nx": 4, "ny": 4, "nz": 5, "bay_x": 4, "bay_y": 4, "storey": 3},
    ),
    "screen": (
        serviceability_screen,
        ("model", "translation_limit_m", "normal_stress_limit_pa", "theory"),
        ("model", "translation_limit_m", "normal_stress_limit_pa"),
        "Screen user-defined elastic limits",
        {"model": cantilever(), "translation_limit_m": 0.02, "normal_stress_limit_pa": 200e6},
    ),
}


def _pdelta_example() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    p = cantilever()
    p["cases"].append({"id": "AXIAL", "nodal": [{"node": "N2", "f": [-10000, 0, 0, 0, 0, 0]}]})
    return {"model": p, "reference_case": "AXIAL", "lateral_case": "TIP"}


OPS.update(
    {
        "pdelta": (
            pdelta,
            ("model", "reference_case", "lateral_case", "factor"),
            ("model", "reference_case", "lateral_case"),
            "Fixed-preload second-order response",
            _pdelta_example(),
        ),
        "harmonic": (
            harmonic,
            ("model", "case", "frequencies_hz", "node", "dof", "rayleigh_alpha", "rayleigh_beta"),
            ("model", "case", "frequencies_hz", "node"),
            "Steady-state harmonic response",
            {
                "model": cantilever(),
                "case": "TIP",
                "frequencies_hz": [0, 2, 4, 6],
                "node": "N2",
                "rayleigh_alpha": 0.2,
            },
        ),
        "moving": (
            moving_load,
            ("model", "member", "node", "dof", "axles", "positions", "include_existing"),
            ("model", "member", "node", "dof", "axles", "positions"),
            "Single-span moving action sweep",
            {
                "model": cantilever(),
                "member": "M1",
                "node": "N2",
                "dof": "uz",
                "axles": [{"offset_m": 0, "f": [0, 0, -1000, 0, 0, 0]}],
                "positions": [0, 1, 2, 3, 4],
            },
        ),
    }
)
_table = export_tables(cantilever())
OPS.update(
    {
        "import_tables": (
            import_tables,
            ("nodes_csv", "members_csv", "materials", "sections", "cases", "name", "combinations"),
            ("nodes_csv", "members_csv", "materials", "sections", "cases"),
            "Read analytical CSV tables",
            {
                "nodes_csv": _table["nodes_csv"],
                "members_csv": _table["members_csv"],
                "materials": cantilever()["materials"],
                "sections": cantilever()["sections"],
                "cases": cantilever()["cases"],
            },
        ),
        "import_dxf": (
            import_dxf_lines,
            ("dxf", "material", "section", "tolerance"),
            ("dxf", "material", "section"),
            "Read DXF line geometry",
            {
                "dxf": export_dxf(cantilever())["dxf"],
                "material": cantilever()["materials"][0],
                "section": cantilever()["sections"][0],
            },
        ),
    }
)
OPS.update(
    {
        "load_uncertainty": (
            load_uncertainty,
            (
                "model",
                "cases",
                "means",
                "std",
                "correlation",
                "node",
                "dof",
                "samples",
                "seed",
                "method",
                "limit",
            ),
            ("model", "cases", "means", "std", "correlation", "node"),
            "Multivariate load uncertainty",
            {
                "model": cantilever(),
                "cases": ["TIP", "SELF"],
                "means": [1, 1],
                "std": [0.1, 0.15],
                "correlation": [[1, 0.3], [0.3, 1]],
                "node": "N2",
                "samples": 2000,
                "limit": 0.01,
            },
        ),
        "pareto": (
            pareto_sections,
            ("model", "section_id", "alternatives", "translation_limit_m", "normal_stress_limit_pa"),
            ("model", "section_id", "alternatives", "translation_limit_m", "normal_stress_limit_pa"),
            "Finite Pareto section screening",
            {
                "model": cantilever(),
                "section_id": "S1",
                "alternatives": [
                    {"b": 0.15, "h": 0.25, "cost_per_kg": 1},
                    {"b": 0.15, "h": 0.3, "cost_per_kg": 1.2},
                    {"b": 0.2, "h": 0.35, "cost_per_kg": 0.9},
                ],
                "translation_limit_m": 0.02,
                "normal_stress_limit_pa": 200e6,
            },
        ),
    }
)
OPS.update(
    {
        "renumber": (
            renumber,
            ("model", "nodes", "members"),
            ("model",),
            "Transactional analytical ID remap",
            {"model": cantilever(), "nodes": {"N2": "NEW2"}, "members": {"M1": "NEW1"}},
        ),
        "merge": (
            merge_nodes,
            ("model", "keep", "remove", "tolerance"),
            ("model", "keep", "remove"),
            "Explicit coincident-node merge",
            {
                "model": {
                    "name": "Merge example",
                    "units": "SI",
                    "nodes": [
                        {"id": "A", "xyz": [0, 0, 0], "fix": [True] * 6},
                        {"id": "B", "xyz": [1, 0, 0]},
                        {"id": "C", "xyz": [1, 0, 0]},
                        {"id": "D", "xyz": [2, 0, 0]},
                    ],
                    "materials": cantilever()["materials"],
                    "sections": cantilever()["sections"],
                    "members": [
                        {"id": "M1", "i": "A", "j": "B", "material": "STEEL", "section": "S1"},
                        {"id": "M2", "i": "C", "j": "D", "material": "STEEL", "section": "S1"},
                    ],
                    "cases": [{"id": "DL"}],
                },
                "keep": "B",
                "remove": "C",
            },
        ),
        "reaction_group": (
            reaction_group,
            ("model", "case", "nodes", "origin"),
            ("model", "case", "nodes", "origin"),
            "Group support resultants",
            {"model": cantilever(), "case": "TIP", "nodes": ["N1"], "origin": [0, 0, 0]},
        ),
        "polygon": (
            polygon_properties,
            ("vertices",),
            ("vertices",),
            "Simple polygon section properties",
            {"vertices": [[0, 0], [0.2, 0], [0.2, 0.3], [0, 0.3]]},
        ),
    }
)
from kernels.structures.registration_03 import OPS3

OPS.update(OPS3)
from kernels.structures.registration_04 import OPS4

OPS.update(OPS4)
from kernels.structures.registration_05 import OPS5

OPS.update(OPS5)
from kernels.structures.registration_06 import OPS6

OPS.update(OPS6)
from kernels.structures.registration_07 import OPS7

OPS.update(OPS7)
from kernels.structures.registration_08 import OPS8

OPS.update(OPS8)
from kernels.structures.registration_09 import OPS9

OPS.update(OPS9)
from kernels.structures.registration_10 import OPS10

OPS.update(OPS10)
from kernels.structures.registration_11 import OPS11

OPS.update(OPS11)
from kernels.structures.registration_12 import OPS12

OPS.update(OPS12)
from kernels.structures.registration_13 import OPS13

OPS.update(OPS13)
from kernels.structures.registration_14 import OPS14

OPS.update(OPS14)
from kernels.structures.registration_15 import OPS15

OPS.update(OPS15)
from kernels.structures.registration_16 import OPS16

OPS.update(OPS16)
from kernels.structures.registration_17 import OPS17

OPS.update(OPS17)
from kernels.structures.registration_18 import OPS18

OPS.update(OPS18)
from kernels.structures.registration_19 import OPS19

OPS.update(OPS19)
from kernels.structures.registration_20 import OPS20

OPS.update(OPS20)
from kernels.structures.registration_24 import OPS24

OPS.update(OPS24)
from kernels.structures.registration_25 import OPS25

OPS.update(OPS25)
from kernels.structures.registration_26 import OPS26

OPS.update(OPS26)
from kernels.structures.registration_27 import OPS27

OPS.update(OPS27)
from kernels.structures.registration_28 import OPS28

OPS.update(OPS28)
from kernels.structures.registration_29 import OPS29

OPS.update(OPS29)
from kernels.structures.registration_30 import OPS30

OPS.update(OPS30)
from kernels.structures.registration_31 import OPS31

OPS.update(OPS31)

from kernels.structures.registration_32 import OPS32

OPS.update(OPS32)

from kernels.structures.registration_33 import OPS33

OPS.update(OPS33)


def operation_list() -> "list[_sl_typing.Any]":
    return [
        {"id": k, "title": v[3], "required": list(v[2]), "allowed": list(v[1]), "example": v[4]} for k, v in OPS.items()
    ]


def dependency_availability(
    operation: "_sl_typing.Any", payload: "_sl_typing.Any"
) -> "None | dict[_sl_typing.Any, _sl_typing.Any]":
    # Optional workflows return explicit availability, not fabricated predictions.
    from importlib.util import find_spec
    import os

    deps = {
        "deep_predict": ["torch"],
        "deep_generate": ["torch"],
        "deep_rl": ["torch"],
        "pinn_beam": ["torch"],
        "local_genai": ["torch", "transformers"],
    }
    need = deps.get(operation, [])
    missing = [d for d in need if find_spec(d) is None]
    if (
        operation == "ai_fit"
        and payload.get("algorithm") in ("xgboost", "lightgbm", "catboost")
        and find_spec(payload["algorithm"]) is None
    ):
        missing.append(payload["algorithm"])
    if missing:
        return {
            "status": "dependency_unavailable",
            "operation": operation,
            "missing_dependencies": missing,
            "executed": False,
            "advisory_only": True,
        }
    if operation == "local_genai" and not os.path.isdir(os.environ.get("STRUCTURAL_LOCAL_LLM", "")):
        return {
            "status": "local_model_not_configured",
            "operation": operation,
            "executed": False,
            "advisory_only": True,
        }
    return None


from kernels.structures.operation_service import OperationService

_operation_service = OperationService(OPS, dependency_availability)


def execute_operation(operation: "_sl_typing.Any", payload: "_sl_typing.Any") -> "_sl_typing.Any":
    return _operation_service.execute(operation, payload)
