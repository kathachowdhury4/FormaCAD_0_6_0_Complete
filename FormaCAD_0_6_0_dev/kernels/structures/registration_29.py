"""Executable nonlinear solver and benchmark examples for release 0.29."""

from __future__ import annotations
import copy
from kernels.structures.registration_03 import op
from kernels.structures.registration_27 import PROJECT
from kernels.structures.registration_28 import INERTIA, MIX, TET, TRUSS
from kernels.structures.scalable_rotation import adaptive_so3_dynamics
from kernels.structures.nonlinear_mixed import nonlinear_mixed_structure
from kernels.structures.deformable_interfaces import deformable_contact_fracture
from kernels.structures.live_remesh import adaptive_hyperelastic_tet
from kernels.structures.nonlinear_krylov import nonlinear_krylov_truss, nonlinear_lattice_qualification
from kernels.structures.phase_field_fracture import phase_field_fracture_2d, phase_field_fracture_3d
from kernels.structures.schema import require

TIED = copy.deepcopy(MIX)
TIED["nodes"][1]["fix"] = [True, True, True, False, True, True]
TIED["nodes"][2]["fix"] = [True, True, False, True, True, True]
TIED["loads"] = [{"node": "B", "moment": [10, 0, 0]}]
TIED["ties"] = [{"id": "TIE", "master": "B", "slave": "C", "stiffness": 1e6}]
CONTACT = {
    "nodes": [
        {"id": k, "xyz": x, "spring": [1000] * 3, "fix": [True, True, False]}
        for k, x in zip("ABC", [[-1, -1, 0], [1, -1, 0], [0, 2, 0]], strict=True)
    ]
    + [{"id": "S", "xyz": [0, 0, 0], "spring": [100] * 3, "fix": [False] * 3, "force": [5, 0, -10]}],
    "facets": [{"id": "F", "nodes": list("ABC")}],
    "contact_pairs": [{"slave": "S", "facets": ["F"]}],
}
REMESH = {
    "nodes": [{**n, "fix": [True] * 3, "prescribed": [0.3 * n["xyz"][0], 0, 0]} for n in TET],
    "solids": [{"id": "S", "nodes": list("ABCD"), "mu": 1000, "lambda": 2000}],
}
PHASE = {
    "E": 1000,
    "nu": 0.0,
    "thickness": 1,
    "nodes": [
        {"id": k, "xy": x, "fix": [True, True], "prescribed": [0.1 * x[0], 0]}
        for k, x in zip("ABC", [[0, 0], [1, 0], [0, 1]], strict=True)
    ],
    "triangles": [{"id": "T", "nodes": list("ABC")}],
}


def nonlinear_tied_structure(
    project: dict, load_factors: list, tolerance: float = 1e-7, max_iterations: int = 35
) -> dict:
    """Expose the mixed-element rigid-offset interface workflow explicitly."""
    require(bool(project.get("ties")), "At least one rigid offset tie required")
    return nonlinear_mixed_structure(project, load_factors, tolerance, max_iterations)


def dynamic_chain(n: int = 21) -> dict:
    """Braced-by-section cantilever rod chain for reproducible dynamics."""
    return {
        "nodes": [{"id": f"N{i}", "xyz": [i, 0, 0], "fix": [i == 0] * 6} for i in range(n)],
        "members": [
            {"id": f"R{i}", "i": f"N{i}", "j": f"N{i + 1}", "section": PROJECT["members"][0]["section"]}
            for i in range(n - 1)
        ],
        "loads": [{"node": f"N{n - 1}", "force": [10, 1, 2], "moment": [1, 2, 3]}],
    }


DYNAMIC = dynamic_chain()
OPS29 = {
    "adaptive_so3_dynamics": op(
        adaptive_so3_dynamics,
        "Matrix-free adaptive spatial rotational dynamics",
        {
            "project": DYNAMIC,
            "masses": {n["id"]: 1 for n in DYNAMIC["nodes"]},
            "inertias": {n["id"]: INERTIA for n in DYNAMIC["nodes"]},
            "dt": 0.001,
            "load_factors": [0, 1],
        },
    ),
    "nonlinear_tied_structure": op(
        nonlinear_tied_structure,
        "Mixed frame-shell-solid rigid-offset moment-transfer equilibrium",
        {"project": TIED, "load_factors": [0.5, 1]},
    ),
    "deformable_contact_fracture": op(
        deformable_contact_fracture,
        "Deformable vertex-face contact, Coulomb friction and mixed-mode cohesive fracture",
        {
            "project": CONTACT,
            "load_factors": [0.5, 1],
            "normal_penalty": 1000,
            "tangent_penalty": 1000,
            "friction": 0.3,
        },
    ),
    "adaptive_hyperelastic_tet": op(
        adaptive_hyperelastic_tet,
        "Live hyperelastic T4 refinement, transfer and reequilibration",
        {"project": REMESH, "load_factors": [0.5, 1], "current_edge_limit_m": 1.5, "max_refinements": 4},
    ),
    "nonlinear_krylov_truss": op(
        nonlinear_krylov_truss,
        "Trust-region residual-globalized sparse Newton–Krylov truss",
        {"project": TRUSS, "load_factors": [0.5, 1]},
    ),
    "nonlinear_lattice_qualification": op(
        nonlinear_lattice_qualification,
        "Manufactured 3D nonlinear lattice benchmark",
        {"nx": 16, "ny": 10, "nz": 10},
    ),
    "phase_field_fracture_2d": op(
        phase_field_fracture_2d,
        "Staggered diffuse AT2 phase-field fracture",
        {"project": PHASE, "displacement_factors": [0.5, 1, 0.5], "fracture_energy": 1, "length_scale": 0.2},
    ),
}

PHASE3 = {
    "E": 1000,
    "nu": 0.0,
    "nodes": [{**n, "fix": [True] * 3, "prescribed": [0.1 * n["xyz"][0], 0, 0]} for n in TET],
    "tetrahedra": [{"id": "T", "nodes": list("ABCD")}],
}
OPS29["phase_field_fracture_3d"] = op(
    phase_field_fracture_3d,
    "Volumetric T4 diffuse AT2 phase-field fracture",
    {"project": PHASE3, "displacement_factors": [0.5, 1, 0.5], "fracture_energy": 1, "length_scale": 0.2},
)
