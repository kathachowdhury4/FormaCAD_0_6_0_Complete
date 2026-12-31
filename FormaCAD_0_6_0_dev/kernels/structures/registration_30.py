"""Executable nonlinear extension examples for release 0.30."""

from __future__ import annotations
import copy
import numpy as np
from kernels.structures.registration_03 import op
from kernels.structures.registration_28 import INERTIA, TRUSS
from kernels.structures.registration_29 import TIED, REMESH
from kernels.structures.hencky_plastic import hencky_material_path
from kernels.structures.plastic_remesh import adaptive_plastic_tet
from kernels.structures.mixed_transient import mixed_nonlinear_transient
from kernels.structures.edge_contact import frictional_edge_contact
from kernels.structures.finite_phasefield import finite_strain_phasefield
from kernels.structures.nonlinear_krylov import nonlinear_krylov_truss, nonlinear_lattice_qualification
from kernels.structures.schema import integer, require

PLASTIC = copy.deepcopy(REMESH)
for e in PLASTIC["solids"]:
    e.pop("mu")
    e.pop("lambda")
    e.update(E=10000, nu=0.25, fy=100, H=500)
TRANSIENT = copy.deepcopy(TIED)
TRANSIENT["nodes"][1]["fix"] = [True, True, True, False, False, False]
TRANSIENT["loads"] = [{"node": "B", "moment": [10, 1, 1]}]
for e in TRANSIENT["solids"]:
    e.pop("mu")
    e.pop("lambda")
    e.update(E=10000, nu=0.25, fy=100, H=500)
EDGE = {
    "nodes": [
        {
            "id": k,
            "xyz": x,
            "fix": [True] * 3 if k in "AB" else [True, True, False],
            "spring": [100] * 3,
            "force": [0, 0, -10] if k in "CD" else [0] * 3,
        }
        for k, x in zip("ABCD", [[-1, 0, 0], [1, 0, 0], [0, -1, 0.2], [0, 1, 0.2]], strict=True)
    ],
    "edges": [
        {"id": "E1", "nodes": list("AB"), "radius": 0.08},
        {"id": "E2", "nodes": list("CD"), "radius": 0.08},
    ],
    "pairs": [["E1", "E2"]],
}


def parallel_nonlinear_truss(
    project: dict,
    load_factors: list,
    workers: int = 4,
    tolerance: float = 1e-7,
    trust_radius: float = 1.0,
    max_iterations: int = 80,
) -> dict:
    """Parallel RAS-GMRES nonlinear network (fallback explicitly reported)."""
    workers = integer(workers, "workers", 2, 8)
    return nonlinear_krylov_truss(project, load_factors, tolerance, trust_radius, max_iterations, workers)


def parallel_lattice_qualification(
    nx: int = 10, ny: int = 6, nz: int = 6, workers: int = 4, strain: float = 0.02
) -> dict:
    """Manufactured 3D lattice with actual parallel-preconditioner execution gate."""
    workers = integer(workers, "workers", 2, 8)
    r = nonlinear_lattice_qualification(nx, ny, nz, strain, workers)
    require(
        any(k.startswith("RAS-GMRES") for h in r["history"] for k in h["linear_solver_counts"]),
        "Parallel preconditioner was not executed successfully",
    )
    r["workers"] = workers
    return r


OPS30 = {
    "hencky_material_path": op(
        hencky_material_path,
        "Objective Hencky J2 finite deformation material path",
        {
            "deformations": [np.diag([x, 1, 1]).tolist() for x in [1, 1.05, 1.15, 1.05]],
            "E": 10000,
            "nu": 0.25,
            "yield_stress": 100,
            "hardening": 500,
        },
    ),
    "adaptive_plastic_tet": op(
        adaptive_plastic_tet,
        "Live inelastic T4 refinement with committed plastic-state transfer",
        {
            "project": PLASTIC,
            "load_factors": [0.5, 1, 0.5],
            "current_edge_limit_m": 1.5,
            "max_refinements": 4,
        },
    ),
    "mixed_nonlinear_transient": op(
        mixed_nonlinear_transient,
        "Coupled SO3 rod-shell-solid transient including inelastic solids",
        {
            "project": TRANSIENT,
            "masses": {n["id"]: 1 for n in TRANSIENT["nodes"]},
            "inertias": {n["id"]: INERTIA for n in TRANSIENT["nodes"]},
            "dt": 0.001,
            "load_factors": [0, 1, 1],
        },
    ),
    "frictional_edge_contact": op(
        frictional_edge_contact,
        "Finite sliding deformable capsule edge contact",
        {
            "project": EDGE,
            "load_factors": [0.2, 0.5, 1],
            "normal_penalty": 1000,
            "tangent_penalty": 1000,
            "friction": 0.3,
        },
    ),
    "finite_strain_phasefield": op(
        finite_strain_phasefield,
        "Finite deformation 3D neo-Hookean diffuse fracture",
        {"project": REMESH, "load_factors": [0.5, 1, 0.5], "fracture_energy": 2, "length_scale": 0.2},
    ),
    "parallel_nonlinear_truss": op(
        parallel_nonlinear_truss,
        "Parallel overlapping Schwarz nonlinear Krylov equilibrium",
        {"project": TRUSS, "load_factors": [0.5, 1], "workers": 2},
    ),
    "parallel_lattice_qualification": op(
        parallel_lattice_qualification,
        "Parallel preconditioned 3D manufactured lattice qualification",
        {"nx": 10, "ny": 6, "nz": 6, "workers": 4},
    ),
}
