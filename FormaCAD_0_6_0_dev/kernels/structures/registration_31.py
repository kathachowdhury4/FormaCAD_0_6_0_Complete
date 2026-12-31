"""Release 0.31 catalogue: one coupled nonlinear solver and its qualification."""

from __future__ import annotations

import numpy as np

from kernels.structures.coupled_kernels import solid_response, tet_gradients
from kernels.structures.coupled_remesh import repair_tetrahedral_mesh
from kernels.structures.coupled_solver import coupled_arc_length, coupled_dynamics, coupled_static
from kernels.structures.distributed_solver import distributed_block
from kernels.structures.engine import plain
from kernels.structures.independent_benchmarks import (
    block_mesh,
    commercial_benchmark_package,
    compare_external_results,
    independent_solver_benchmark,
    shell_strip,
)
from kernels.structures.registration_03 import op
from kernels.structures.schema import items, num, require, vector


def multiplicative_plasticity_path(
    deformations: list, E: float, nu: float, yield_stress: float, hardening: float = 0.0
) -> dict:
    """Material-point history of multiplicative J2 plasticity, F = Fe Fp."""
    E, nu = num(E, "E", 1e-6, 1e15), num(nu, "nu", -0.9, 0.4999)
    sy, h = num(yield_stress, "yield stress", 1e-9, 1e15), num(hardening, "hardening", 0, 1e15)
    X = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    G, V = tet_gradients(X[None])
    mat = np.array([[E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu)), sy, h]])
    Cpi, ep = np.eye(3)[None], np.zeros(1)
    hist, diss = [], 0.0
    for row in items(deformations, "deformation history", 5000, 1):
        F = np.array([vector(r, 3, "deformation gradient row", -1e4, 1e4) for r in items(row, "F", 3, 3)])
        require(np.linalg.det(F) > 1e-6, "Deformation gradient must keep positive volume")
        _, _, W, st = solid_response(G, V, (X @ F.T)[None], Cpi, ep, mat, tangent=False)
        Cpi, ep = st["Cpi"], st["ep"]
        diss += float(st["diss"][0] / V[0])
        J = float(st["J"][0])
        hist.append(
            {
                "J": J,
                "cauchy_Pa": st["tau"][0] / J,
                "equivalent_plastic_strain": float(ep[0]),
                "elastic_left_cauchy_green": st["be"][0],
                "plastic_metric_determinant": float(np.linalg.det(Cpi[0])),
                "von_mises_Pa": float(st["vm"][0]),
                "dissipation_J_m3": diss,
            }
        )
    return plain(
        {
            "history": hist,
            "scope": "Isotropic multiplicative J2 with exponential return mapping and linear isotropic hardening; valid "
            "for arbitrary noncoaxial finite deformation. No kinematic, anisotropic or rate-dependent hardening",
        }
    )


def coupled_contact_fracture(
    project: dict,
    duration: float,
    dt: float,
    contact: dict,
    load_curve: list | None = None,
    stiffness_damping: float = 0.0,
    tolerance: float = 1e-7,
    output_every: int = 1,
) -> dict:
    """Transient with contact, friction, cracking and new crack-face contact."""
    require(
        any("tensile_strength" in m for m in project.get("materials", [])),
        "At least one material needs a tensile strength and fracture energy",
    )
    return coupled_dynamics(
        project,
        duration,
        dt,
        load_curve,
        contact,
        None,
        stiffness_damping,
        0.0,
        tolerance,
        25,
        "auto",
        output_every,
    )


def coupled_adaptive_remeshing(
    project: dict,
    load_factors: list,
    target_edge: float | None = None,
    min_quality: float = 0.25,
    max_passes: int = 4,
    tolerance: float = 1e-7,
) -> dict:
    """Extreme-deformation static path with full solid remeshing."""
    opts = {"min_quality": min_quality, "max_passes": max_passes}
    if target_edge is not None:
        opts["target_edge"] = target_edge
    return coupled_static(project, load_factors, None, opts, tolerance, 40)


def stiff_convergence_qualification(thicknesses: list, stiffness_ratios: list) -> dict:
    """Shell roll-up to a full circle and strongly mismatched frame stiffness.

    Both cases have closed-form answers: end moment 2 pi E I / L bends a strip
    into a circle, and a rigid-like bar in series only transmits force.
    """
    rows = []
    n, L, b = 20, 10.0, 1.0
    for t in vector(thicknesses, len(items(thicknesses, "thicknesses", 6, 1)), "thickness", 1e-4, 0.5):
        E = 1.2e6 * (0.1 / t) ** 3
        p = shell_strip(n, 1)
        for q in p["nodes"]:
            q.pop("force", None)
            if q["xyz"][0] == L:
                q["moment"] = [0.0, -np.pi * E * b * t**3 / 12 / L, 0.0]
                q["moment"][1] = float(q["moment"][1])
        p["materials"][0]["E"] = E
        for s in p["shells"]:
            s["thickness"] = t
        r = coupled_static(p, [i / 8 for i in range(1, 9)])
        x = np.array(r["history"][-1]["positions_m"])[-1]
        rows.append(
            {
                "case": "strip rolled into a circle",
                "slenderness": L / t,
                "membrane_to_bending_ratio": 12 * (L / t) ** 2,
                "closure_error_over_length": float(np.hypot(x[0], x[2]) / L),
                "newton_iterations": r["solver"]["iterations"],
                "cutbacks": r["solver"]["cutbacks"],
                "relative_residual": r["max_relative_residual"],
            }
        )
    for k in vector(stiffness_ratios, len(items(stiffness_ratios, "ratios", 6, 1)), "stiffness ratio", 1, 1e12):
        sec = {"A": 0.01, "Iy": 1e-5, "Iz": 1e-5, "J": 2e-5}
        nd = [{"id": f"N{i}", "xyz": [0.5 * i, 0.0, 0.0]} for i in range(5)]
        nd[0]["fix"] = [True] * 6
        F = 2e-5
        nd[-1]["force"] = [0.0, 0.0, F]
        p = {
            "nodes": nd,
            "materials": [{"id": "S", "E": 200.0, "nu": 0.3}, {"id": "R", "E": 200.0 * k, "nu": 0.3}],
            "beams": [
                {
                    "id": f"B{i}",
                    "nodes": [f"N{i}", f"N{i + 1}"],
                    "material": "R" if i % 2 else "S",
                    "section": sec,
                }
                for i in range(4)
            ],
        }
        r = coupled_static(p, [0.1])
        w = r["history"][-1]["positions_m"][-1][2]
        # Unit-load integral over the two flexible segments (0-0.5 and 1.0-1.5 m) plus stiff ones.
        seg = [((2 - a) ** 3 - (2 - a - 0.5) ** 3) / 3 for a in (0, 0.5, 1.0, 1.5)]
        exact = 0.1 * F * (seg[0] + seg[2] + (seg[1] + seg[3]) / k) / (200.0 * 1e-5)
        rows.append(
            {
                "case": "alternating stiff and flexible frame",
                "stiffness_ratio": k,
                "tip_error": abs(w / exact - 1),
                "newton_iterations": r["solver"]["iterations"],
                "cutbacks": r["solver"]["cutbacks"],
                "relative_residual": r["max_relative_residual"],
            }
        )
    return plain(
        {
            "cases": rows,
            "scope": "Closed-form checks of convergence, not a guarantee for every model. Loads below about 1e-16 "
            "of the largest axial stiffness times model size are lost in double precision and are refused",
        }
    )


def _coupled_body() -> dict:
    """Frame, shell and solid joined by shared nodes and an exact rigid link."""
    xyz = {
        "A": [0, 0, 0],
        "B": [1, 0, 0],
        "C": [2, 0, 0],
        "D": [2, 1, 0],
        "E": [2.3, 0.2, 1],
        "F": [2.2, 0.1, 0],
        "G": [3, 0.1, 0],
        "H": [2.4, 0.9, 0.1],
        "I": [2.4, 0.2, 0.9],
    }
    nd = [{"id": k, "xyz": v} for k, v in xyz.items()]
    nd[0]["omega"] = [3, 1, 2]
    nd[1]["velocity"] = [0, 2, 1]
    sec = {"A": 0.01, "Iy": 1e-5, "Iz": 1e-5, "J": 2e-5}
    return {
        "nodes": nd,
        "materials": [{"id": "M", "E": 1e5, "nu": 0.3, "rho": 100.0}],
        "beams": [
            {"id": "B1", "nodes": ["A", "B"], "material": "M", "section": sec},
            {"id": "B2", "nodes": ["B", "C"], "material": "M", "section": sec},
        ],
        "shells": [{"id": "S1", "nodes": ["C", "D", "E"], "material": "M", "thickness": 0.05}],
        "solids": [{"id": "T1", "nodes": ["F", "G", "H", "I"], "material": "M"}],
        "links": [{"id": "L1", "master": "C", "slaves": ["F", "H", "I"]}],
    }


def block_project(cells: tuple, size: tuple, material: dict, tag: str = "N", origin: tuple = (0, 0, 0)) -> tuple:
    """Node and element records of a tetrahedral block."""
    X, T = block_mesh(*cells, size)
    nd = [{"id": f"{tag}{i}", "xyz": (x + np.array(origin)).tolist()} for i, x in enumerate(X)]
    el = [
        {"id": f"{tag}E{i}", "nodes": [f"{tag}{k}" for k in e.tolist()], "material": material["id"]}
        for i, e in enumerate(T)
    ]
    return nd, el


def _stretch_project() -> dict:
    m = {"id": "M", "E": 200e3, "nu": 0.3, "yield_stress": 250.0, "hardening": 400.0}
    nd, el = block_project((6, 2, 2), (3.0, 1.0, 1.0), m)
    for q in nd:
        x, y, z = q["xyz"]
        s = 1 - 0.04 * (1 - abs(x - 1.5) / 1.5)
        end = x in (0.0, 3.0)
        q["fix"] = [end, end or y == 0, end or z == 0]
        if x == 3.0:
            q["prescribed"] = [3.0, 0, 0]
        q["xyz"] = [x, y * s, z * s]
    return {"nodes": nd, "materials": [m], "solids": el}


def _impact_project() -> dict:
    c = {"id": "C", "E": 30e3, "nu": 0.2, "rho": 2.4e-3, "tensile_strength": 60.0, "fracture_energy": 0.5}
    s = {"id": "S", "E": 2e5, "nu": 0.3, "rho": 7.8e-3}
    a, ea = block_project((3, 3, 1), (1.0, 1.0, 0.4), c, "A")
    for q in a:
        if q["xyz"][2] == 0:
            q["fix"] = [True] * 3
    w = [
        [0.45, -0.2, 0.415],
        [0.45, 1.2, 0.415],
        [0.2, -0.2, 0.8],
        [0.2, 1.2, 0.8],
        [0.7, -0.2, 0.8],
        [0.7, 1.2, 0.8],
    ]
    b = [{"id": f"W{i}", "xyz": x, "fix": [True] * 3, "prescribed": [0, 0, -0.08]} for i, x in enumerate(w)]
    P = np.array(w)
    eb = []
    for k, t in enumerate(([0, 1, 2, 4], [1, 2, 4, 5], [1, 2, 5, 3])):
        if np.linalg.det(P[t[1:]] - P[t[0]]) < 0:
            t[0], t[1] = t[1], t[0]
        eb.append({"id": f"WE{k}", "nodes": [f"W{i}" for i in t], "material": "S"})
    return {"nodes": a + b, "materials": [c, s], "solids": ea + eb}


def _lee_frame(n: int = 10) -> dict:
    L = 120.0
    plane = [False, True, False, True, False, True]
    nd = [{"id": f"N{i}", "xyz": [0.0, 0.0, L * i / n], "fix": list(plane)} for i in range(n + 1)]
    nd += [{"id": f"N{n + i}", "xyz": [L * i / n, 0.0, L], "fix": list(plane)} for i in range(1, n + 1)]
    for k in (0, -1):
        nd[k]["fix"] = [True, True, True, True, False, True]
    nd[n + 2]["force"] = [0, 0, -1]
    return {
        "nodes": nd,
        "materials": [{"id": "M", "E": 720.0, "nu": 0.3}],
        "beams": [
            {
                "id": f"B{i}",
                "nodes": [f"N{i}", f"N{i + 1}"],
                "material": "M",
                "ref": [0, 1, 0],
                "section": {"A": 6, "Iy": 2, "Iz": 2, "J": 4},
            }
            for i in range(2 * n)
        ],
    }


def tangled_mesh(n: int = 4, amplitude: float = 0.3) -> tuple:
    """Block whose interior nodes are scattered until many elements invert."""
    nd, el = block_project((n, n, n), (1.0, 1.0, 1.0), {"id": "M"})
    rng = np.random.default_rng(3)
    for q in nd:
        x = np.array(q["xyz"])
        if np.all((x > 0) & (x < 1)):
            q["xyz"] = (x + amplitude * rng.normal(size=3)).tolist()
    return nd, el


TANGLED = tangled_mesh()
SHEAR = [[[1, 0.1 * i, 0], [0, 1, 0], [0, 0, 1]] for i in range(0, 21, 4)]
OPS31 = {
    "coupled_static": op(
        coupled_static,
        "Coupled nonlinear frame, shell and solid equilibrium",
        {"project": shell_strip(16, 1), "load_factors": [0.25, 0.5, 0.75, 1]},
    ),
    "coupled_arc_length": op(
        coupled_arc_length,
        "Arc-length path through limit points (Lee frame)",
        {"project": _lee_frame(), "first_load_step": 0.3, "steps": 30, "monitor": ["N12"]},
    ),
    "coupled_dynamics": op(
        coupled_dynamics,
        "Coupled 3D rotational dynamics of frame, shell and solid",
        {"project": _coupled_body(), "duration": 0.1, "dt": 0.005, "tolerance": 1e-9},
    ),
    "coupled_contact_fracture": op(
        coupled_contact_fracture,
        "Automatic contact, friction and crack propagation",
        {
            "project": _impact_project(),
            "duration": 0.004,
            "dt": 0.0005,
            "contact": {"distance": 0.01, "friction": 0.3},
            "load_curve": [[0, 0], [0.004, 0.25]],
            "stiffness_damping": 0.0002,
        },
    ),
    "coupled_adaptive_remeshing": op(
        coupled_adaptive_remeshing,
        "Extreme plastic stretching with full remeshing",
        {"project": _stretch_project(), "load_factors": [i / 20 for i in range(1, 14)], "min_quality": 0.3},
    ),
    "repair_tetrahedral_mesh": op(
        repair_tetrahedral_mesh,
        "Repair of distorted or inverted tetrahedral meshes",
        {"nodes": TANGLED[0], "solids": TANGLED[1], "min_quality": 0.2},
    ),
    "multiplicative_plasticity_path": op(
        multiplicative_plasticity_path,
        "Multiplicative finite-strain J2 material path",
        {"deformations": SHEAR, "E": 200e3, "nu": 0.3, "yield_stress": 250.0, "hardening": 1000.0},
    ),
    "distributed_block": op(
        distributed_block,
        "Distributed-memory finite-strain solid solver",
        {"cells": [12, 12, 12], "stretch": 0.1, "ranks": 1},
    ),
    "stiff_convergence_qualification": op(
        stiff_convergence_qualification,
        "Convergence of very stiff and very thin structures",
        {"thicknesses": [0.1, 0.01, 0.001], "stiffness_ratios": [1e4, 1e6]},
    ),
    "independent_solver_benchmark": op(
        independent_solver_benchmark,
        "Comparison with published tables, CalculiX and OpenSees",
        {"run_external": False},
    ),
    "commercial_benchmark_package": op(
        commercial_benchmark_package,
        "Benchmark input files for a licensed commercial solver",
        {},
    ),
    "compare_external_results": op(
        compare_external_results,
        "Comparison with results from your own licensed solver",
        {
            "case": "elastic_block",
            "provider": "CalculiX (example values)",
            "version": "2.21",
            "deck_sha256": commercial_benchmark_package()["cases"]["elastic_block"]["sha256"],
            "results": {"RF1": -475.5456, "RF2": -170.3674},
        },
    ),
}
