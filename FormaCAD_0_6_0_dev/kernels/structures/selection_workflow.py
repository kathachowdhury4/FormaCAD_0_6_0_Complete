"""Validated selection-scoped edits and analysis outputs (original workbench)."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

from kernels.structures.advanced_frame import extended_model, solve_advanced
from kernels.structures.engine import plain
from kernels.structures.schema import index_hash, require, ident


def selection_ids(model: dict[str, Any], selection: dict[str, list[str]]) -> tuple[set[str], set[str]]:
    require(isinstance(selection, dict) and set(selection) <= {"nodes", "members"}, "Selection keys")
    result = []
    for key in ("nodes", "members"):
        ids = selection.get(key, [])
        require(isinstance(ids, list) and all(isinstance(i, str) for i in ids), "Selection IDs")
        require(
            len(ids) == len(set(ids)) and set(ids) <= {x["id"] for x in model[key]},
            "Unknown or duplicate selection ID",
        )
        result.append(set(ids))
    require(any(result), "Selection must not be empty")
    return result[0], result[1]


def batch_section_preview(model: dict[str, Any], members: list[str], section: str) -> dict[str, Any]:
    """Return a new validated candidate and exact before/after delta; do not mutate input."""
    baseline = extended_model(model)
    _, chosen = selection_ids(baseline, {"members": members})
    ident(section, "section")
    require(section in {r["id"] for r in baseline["sections"]}, "Unknown target section")
    candidate = deepcopy(baseline)
    changes = []
    for member in candidate["members"]:
        if member["id"] in chosen and member["section"] != section:
            changes.append({"member": member["id"], "before_section": member["section"], "after_section": section})
            member["section"] = section
    candidate = extended_model(candidate)
    return {
        "baseline_sha256": index_hash(baseline),
        "candidate_sha256": index_hash(candidate),
        "changes": changes,
        "candidate": candidate,
        "automatically_applied": False,
    }


def selection_results(model: dict[str, Any], selection: dict[str, list[str]], case: str) -> dict[str, Any]:
    """Solve the entire model before filtering, never truncate structural stiffness."""
    m = extended_model(model)
    nodes, members = selection_ids(m, selection)
    solved = solve_advanced(m)
    require(case in solved["results"], "Unknown load case")
    r = solved["results"][case]
    return {
        "model_sha256": solved["model_sha256"],
        "case": case,
        "nodal": [x for x in r["nodal"] if x["id"] in nodes],
        "members": [x for x in r["members"] if x["id"] in members],
        "global_relative_force_error": r["relative_force_error"],
        "global_relative_moment_error": r["relative_moment_error"],
        "scope": "Whole-model analysis followed by ID filtering.",
    }


def support_resultants(model: dict[str, Any], support_nodes: list[str] | None = None) -> dict[str, Any]:
    """Sum ground reactions and their moments about global origin for each case.

    Include elastic support reaction. A selected subset is not total building
    base shear unless it includes all relevant supports.
    """
    m = extended_model(model)
    all_supports = {n["id"] for n in m["nodes"] if any(n["fix"]) or any(n["spring"])}
    require(bool(all_supports), "No supports found")
    chosen = all_supports if support_nodes is None else selection_ids(m, {"nodes": support_nodes})[0]
    require(chosen <= all_supports, "Selection includes non-support nodes")
    xyz = {n["id"]: np.array(n["xyz"]) for n in m["nodes"]}
    r = solve_advanced(m)
    rows = []
    for case, result in r["results"].items():
        force, moment = np.zeros(3), np.zeros(3)
        for n in result["nodal"]:
            if n["id"] not in chosen:
                continue
            q = np.array(n["total_reaction"])
            force += q[:3]
            moment += q[3:] + np.cross(xyz[n["id"]], q[:3])
        rows.append({"case": case, "reaction_force_N": force, "reaction_moment_about_origin_Nm": moment})
    return plain(
        {
            "model_sha256": r["model_sha256"],
            "support_ids": sorted(chosen),
            "all_model_supports": chosen == all_supports,
            "cases": rows,
            "scope": "Signed ground reactions; not code-prescribed seismic base shear.",
        }
    )
