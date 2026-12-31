"""Reproducible sparse-model verification, using an analytically independent
parallel cantilever family and an optional regular 3D frame balance campaign."""

import typing as _sl_typing

import time
import numpy as np
from kernels.structures.schema import require, integer, num
from kernels.structures.examples import model, node, beam, rectangle
from kernels.structures.advanced_frame import solve_advanced
from kernels.structures.engine import plain


def sparse_cantilever_benchmark(
    columns: "int" = 500, segments: "int" = 2, length: "float | int" = 4.0, tip_force: "float | int" = 10000.0
) -> "_sl_typing.Any":
    nc = integer(columns, "columns", 1, 1000)
    ns = integer(segments, "segments", 1, 20)
    require(nc * (ns + 1) <= 2000 and nc * ns <= 4000, "Model budget")
    L = num(length, "length", 0.01, 100)
    F = num(tip_force, "tip force", 1, 1e7)
    nodes = []
    members = []
    loads = []
    s = rectangle("S1", 0.2, 0.2)
    for i in range(nc):
        for j in range(ns + 1):
            nodes.append(node(f"N{i}_{j}", i * 2.0, 0, L * j / ns, [True] * 6 if j == 0 else None))
            if j:
                members.append(beam(f"M{i}_{j}", f"N{i}_{j - 1}", f"N{i}_{j}"))
        loads.append({"node": f"N{i}_{ns}", "f": [F, 0, 0, 0, 0, 0]})
    m = model(
        "Analytical independent cantilever family",
        nodes,
        members,
        [{"id": "TIP", "nodal": loads}],
        sections=[s],
    )
    t = time.perf_counter()
    r = solve_advanced(m)
    elapsed = time.perf_counter() - t
    case = r["results"]["TIP"]
    E = m["materials"][0]["E"]
    exact = F * L**3 / (3 * E * s["Iy"])
    tips = [v["displacement"][0] for v in case["nodal"] if v["id"].endswith("_" + str(ns))]
    error = max(abs(v / exact - 1) for v in tips)
    supports = [v for v in case["nodal"] if v["id"].endswith("_0")]
    reaction_error = max(abs(v["total_reaction"][0] / F + 1) for v in supports)
    checks = {
        "tip_displacement": error < 1e-7,
        "individual_support_reaction": reaction_error < 1e-7,
        "force_equilibrium": case["relative_force_error"] < 1e-7,
        "moment_equilibrium": case["relative_moment_error"] < 1e-7,
    }
    return plain(
        {
            "model_sha256": r["model_sha256"],
            "node_count": len(nodes),
            "member_count": len(members),
            "degrees_of_freedom": 6 * len(nodes),
            "free_dofs": case["solver"]["free_dofs"],
            "stiffness_nonzeros": case["solver"]["matrix_nonzeros"],
            "elapsed_seconds": elapsed,
            "analytical_tip_displacement_m": exact,
            "peak_relative_tip_error": error,
            "peak_relative_reaction_error": reaction_error,
            "checks": checks,
            "all_checks_passed": all(checks.values()),
            "scope": "Independent closed-form parallel elastic cantilevers; verifies large sparse assembly/solution and reactions, not complex connected-frame scaling or industrial qualification.",
        }
    )


def connected_grid_benchmark(
    nx: "int | float" = 8,
    ny: "int | float" = 8,
    stories: "int | float" = 10,
    tip_load: "float | int" = 10000.0,
) -> "_sl_typing.Any":
    """Connected regular frame: use linear scaling and equilibrium checks."""
    from kernels.structures.project_tools import grid_frame

    f = num(tip_load, "downward joint force", 1, 1e7)
    m = grid_frame(nx, ny, stories, 4, 4, 3, section_b=0.3, section_h=0.3, dead_n=-f)
    m["combinations"] = [{"id": "DOUBLE", "factors": {"DEAD": 2.0}}]
    t = time.perf_counter()
    r = solve_advanced(m)
    elapsed = time.perf_counter() - t
    a, b = r["results"]["DEAD"], r["results"]["DOUBLE"]
    a_u = np.array([q["displacement"] for q in a["nodal"]])
    b_u = np.array([q["displacement"] for q in b["nodal"]])
    rel = float(np.linalg.norm(b_u - 2 * a_u) / max(1e-30, np.linalg.norm(b_u)))
    reactions = np.sum([q["total_reaction"][:3] for q in a["nodal"]], axis=0)
    target = np.array([0, 0, len(m["cases"][0]["nodal"]) * f])
    reaction_rel = float(np.linalg.norm(reactions - target) / np.linalg.norm(target))
    checks = {
        "scaling": rel < 1e-9,
        "global_reaction": reaction_rel < 1e-7,
        "moment_equilibrium": a["relative_moment_error"] < 1e-7,
    }
    return plain(
        {
            "model_sha256": r["model_sha256"],
            "node_count": len(m["nodes"]),
            "member_count": len(m["members"]),
            "free_dofs": a["solver"]["free_dofs"],
            "stiffness_nonzeros": a["solver"]["matrix_nonzeros"],
            "elapsed_seconds": elapsed,
            "relative_linear_scaling_error": rel,
            "relative_reaction_error": reaction_rel,
            "checks": checks,
            "all_checks_passed": all(checks.values()),
            "scope": "Connected 3D regular elastic frame sparse solve, two RHS scaling, support resultant and global moment checks. No independent external-solver timing or capacity comparison.",
        }
    )
