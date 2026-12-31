"""Executable examples for the expanded nonlinear solver catalogue."""

from kernels.structures.registration_03 import op
from kernels.structures.registration_27 import PROJECT
from kernels.structures.lie_dynamics import so3_frame_dynamics, so3_rigid_body
from kernels.structures.sparse_nonlinear import sparse_nonlinear_truss, nonlinear_chain_qualification
from kernels.structures.nonlinear_mixed import nonlinear_mixed_structure
from kernels.structures.contact_fracture import triangular_contact_equilibrium, cohesive_network_fracture
from kernels.structures.adaptive_nonlinear import (
    adaptive_rotation_path,
    nonlinear_tangent_modes,
    conforming_tet_bisection,
)

INERTIA = [[2, 0, 0], [0, 3, 0], [0, 0, 4]]
TET = [{"id": k, "xyz": x} for k, x in zip("ABCD", [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], strict=True)]
MIX = {
    "nodes": [{**n, "fix": [False, True, True, True, True, True] if n["id"] == "B" else [True] * 6} for n in TET],
    "members": PROJECT["members"],
    "shells": [{"id": "S1", "nodes": ["A", "B", "C"], "E": 10000, "nu": 0.25, "thickness": 0.1}],
    "solids": [{"id": "V1", "nodes": list("ABCD"), "mu": 1000, "lambda": 2000}],
    "loads": [{"node": "B", "force": [10, 0, 0]}],
}
TRUSS = {
    "nodes": [
        {"id": "A", "xyz": [0, 0, 0], "fix": [True] * 3},
        {"id": "B", "xyz": [1, 0, 0], "fix": [False, True, True]},
    ],
    "bars": [{"id": "T1", "i": "A", "j": "B", "EA": 1000}],
    "loads": [{"node": "B", "f": [1, 0, 0]}],
}
SURFACE = {
    "nodes": [{"id": "A", "xyz": [-2, -2, 0]}, {"id": "B", "xyz": [2, -2, 0]}, {"id": "C", "xyz": [0, 2, 0]}],
    "triangles": [{"id": "F1", "nodes": list("ABC")}],
}
COHESIVE = {
    "nodes": [{"id": "A", "prescribed": 0}, {"id": "B", "prescribed": 0.01}],
    "links": [
        {"id": "C1", "i": "A", "j": "B", "k": 1000, "strength": 2, "fracture_energy": 0.01},
        {"id": "C2", "i": "A", "j": "B", "k": 1000, "strength": 3, "fracture_energy": 0.015},
    ],
}
OPS28 = {
    "so3_frame_dynamics": op(
        so3_frame_dynamics,
        "Implicit coupled spatial frame dynamics with full inertia tensors",
        {
            "project": PROJECT,
            "masses": {"A": 1, "B": 1},
            "inertias": {"A": INERTIA, "B": INERTIA},
            "dt": 0.001,
            "load_factors": [0, 1, 1],
        },
    ),
    "so3_rigid_body": op(
        so3_rigid_body,
        "Torque-driven or free Euler-top integration on SO(3)",
        {
            "inertia": INERTIA,
            "omega_body": [1, 0.5, 0.8],
            "torque_spatial": [0, 0, 0],
            "dt": 0.01,
            "steps": 50,
        },
    ),
    "sparse_nonlinear_truss": op(
        sparse_nonlinear_truss,
        "Sparse geometrically nonlinear axial network continuation",
        {"project": TRUSS, "load_factors": [0.5, 1]},
    ),
    "nonlinear_chain_qualification": op(
        nonlinear_chain_qualification, "Large-scale axial analytical regression", {"nodes": 3001}
    ),
    "nonlinear_mixed_structure": op(
        nonlinear_mixed_structure,
        "Shared-node nonlinear rod, membrane, hinge and tetrahedron equilibrium",
        {"project": MIX, "load_factors": [0.5, 1]},
    ),
    "triangular_contact_equilibrium": op(
        triangular_contact_equilibrium,
        "Point-to-rigid triangular contact with Coulomb return",
        {
            "point": [0, 0, 0],
            "surface": SURFACE,
            "anchor_stiffness": [100, 100, 100],
            "forces": [[0, 0, -10], [5, 0, -10]],
            "normal_penalty": 1000,
            "tangent_penalty": 1000,
            "friction": 0.3,
        },
    ),
    "cohesive_network_fracture": op(
        cohesive_network_fracture,
        "Irreversible scalar cohesive-lattice fracture",
        {"project": COHESIVE, "displacement_factors": [0.1, 0.5, 1, 0.5]},
    ),
    "adaptive_rotation_path": op(
        adaptive_rotation_path,
        "Rod refinement and nonlinear load-history replay",
        {"project": PROJECT, "targets": [0.5, 1], "rotation_limit_rad": 0.4, "max_refinements": 2},
    ),
    "nonlinear_tangent_modes": op(
        nonlinear_tangent_modes,
        "Conservative nonlinear equilibrium tangent stability screen",
        {"project": PROJECT, "load_factors": [0.5, 1], "count": 3},
    ),
    "conforming_tet_bisection": op(
        conforming_tet_bisection,
        "Conforming tetrahedral bisection and affine field transfer",
        {
            "nodes": TET,
            "tetrahedra": [{"id": "T1", "nodes": list("ABCD")}],
            "marked": ["T1"],
            "displacements": {n["id"]: [0.1 * v for v in n["xyz"]] for n in TET},
        },
    ),
}
