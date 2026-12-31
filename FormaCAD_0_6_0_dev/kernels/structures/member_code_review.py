"""Apply selected code clauses to exact demand extrema from one sparse solve."""

import typing as _sl_typing

from kernels.structures.international_clauses import (
    is800_2007_compression,
    is800_2007_plate_tension,
    ec3_2005_compression,
    is456_2000_flexure,
    ec2_2004_flexure,
)
from kernels.structures.code_clauses import aisc360_16_axial, aci318_19_rectangular_flexure
from kernels.structures.schema import require, obj, index_hash, num
import math
from kernels.structures.advanced_frame import solve_advanced
from kernels.structures.action_recovery import recovery_context, recover_solved_actions

# Function, input demand field, action type.
CLAUSES = {
    "is800_2007_compression": (is800_2007_compression, "compression_force", "compression"),
    "is800_2007_plate_tension": (is800_2007_plate_tension, "tension_force", "tension"),
    "ec3_2005_compression": (ec3_2005_compression, "compression_force", "compression"),
    "is456_2000_flexure": (is456_2000_flexure, "factored_moment", "moment"),
    "ec2_2004_flexure": (ec2_2004_flexure, "factored_moment", "moment"),
    "aci318_19_rectangular_flexure": (aci318_19_rectangular_flexure, "factored_moment", "moment"),
    "aisc360_16_axial": (aisc360_16_axial, "axial_force", "signed_axial"),
}


def member_code_review(
    model: "_sl_typing.Any", assignments: "_sl_typing.Any", cases: "_sl_typing.Any" = None
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m, els = recovery_context(model)
    members = {e["id"]: e for e in m["members"]}
    require(
        isinstance(assignments, dict) and assignments and set(assignments) <= set(members),
        "Assign valid member IDs",
    )
    require(
        all(isinstance(v, list) and 1 <= len(v) <= 12 for v in assignments.values()),
        "Each assignment must be a list of checks",
    )
    sections = {s["id"]: s for s in m["sections"]}
    materials = {s["id"]: s for s in m["materials"]}
    solved = solve_advanced(m)
    available = solved["results"]
    selected = list(available) if cases is None else cases
    require(
        isinstance(selected, list)
        and selected
        and len(set(selected)) == len(selected)
        and set(selected) <= set(available),
        "Invalid case selection",
    )
    require(len(selected) * sum(map(len, assignments.values())) <= 4000, "Case-check budget")
    rows = []
    for case in selected:
        for raw in available[case]["members"]:
            mid = raw["id"]
            if mid not in assignments:
                continue
            if mid in els:
                rec = recover_solved_actions(m, els[mid], case, raw)
                extrema = [
                    (
                        z["minimum"]["actions_N_Nm"][i],
                        z["minimum"]["x_m"],
                        z["maximum"]["actions_N_Nm"][i],
                        z["maximum"]["x_m"],
                    )
                    for i, z in enumerate(rec["components"])
                ]
            else:
                start, end = -raw["local_end_actions"][0], raw["local_end_actions"][6]
                L = raw["length_m"]
                extrema = [(min(start, end), 0 if start <= end else L, max(start, end), 0 if start >= end else L)] + [
                    (0, 0, 0, 0)
                ] * 5
            for a in assignments[mid]:
                obj(
                    a,
                    ("clause", "parameters", "axis", "moment_sign"),
                    ("clause", "parameters"),
                    "clause assignment",
                )
                require(
                    a["clause"] in CLAUSES and isinstance(a["parameters"], dict),
                    "Unknown clause or input object",
                )
                fn, field, kind = CLAUSES[a["clause"]]
                p = a["parameters"]
                require(field not in p, "Demand supplied by analysis, not user")
                section = sections[members[mid]["section"]]
                mat = materials[members[mid]["material"]]
                # Prevent a supplied resistance profile from silently using a
                # different gross area, elastic modulus or radii than the solve.
                for k, actual in (
                    ("area", section["A"]),
                    ("gross_area", section["A"]),
                    ("area_gross", section["A"]),
                    ("Ag", section["A"]),
                    ("E", mat["E"]),
                    ("r_y", math.sqrt(section["Iy"] / section["A"])),
                    ("r_z", math.sqrt(section["Iz"] / section["A"])),
                ):
                    if k in p:
                        require(
                            math.isclose(num(p[k], k), actual, rel_tol=1e-6),
                            "Resistance profile " + k + " differs from analytical member",
                        )
                if kind == "moment":
                    require(
                        mid in els
                        and a.get("axis") in ("My", "Mz")
                        and a.get("moment_sign") in ("positive", "negative"),
                        "Flexure needs frame member, axis and explicit sign",
                    )
                    require("cy" in section and "cz" in section, "Rectangular section dimensions required")
                    b, h = (
                        (2 * section["cy"], 2 * section["cz"])
                        if a["axis"] == "My"
                        else (2 * section["cz"], 2 * section["cy"])
                    )
                    require(
                        math.isclose(section["A"], b * h, rel_tol=1e-6)
                        and math.isclose(section["Iy"], 2 * section["cy"] * (2 * section["cz"]) ** 3 / 12, rel_tol=1e-6)
                        and math.isclose(
                            section["Iz"], 2 * section["cz"] * (2 * section["cy"]) ** 3 / 12, rel_tol=1e-6
                        ),
                        "Only solid rectangle supported for these flexure clauses",
                    )
                    require(
                        math.isclose(num(p["width"], "width"), b, rel_tol=1e-6)
                        and num(p["effective_depth"], "effective depth") < h,
                        "Resistance width/depth mismatch",
                    )
                    lo, xlo, hi, xhi = extrema[4 if a["axis"] == "My" else 5]
                    demands = [(max(0, hi), xhi)] if a["moment_sign"] == "positive" else [(max(0, -lo), xlo)]
                else:
                    lo, xlo, hi, xhi = extrema[0]
                    demands = (
                        [(max(0, -lo), xlo)]
                        if kind == "compression"
                        else [(max(0, hi), xhi)]
                        if kind == "tension"
                        else [(lo, xlo), (hi, xhi)]
                    )
                checked = []
                for demand, x in demands:
                    try:
                        result = fn(**p, **{field: demand})
                    except TypeError as e:
                        raise ValueError("Invalid clause input parameters") from e
                    checked.append(
                        {
                            "member": mid,
                            "case": case,
                            "clause_operation": a["clause"],
                            "action": kind,
                            "axis": a.get("axis"),
                            "moment_sign": a.get("moment_sign"),
                            "x_m": x,
                            "result": result,
                        }
                    )
                rows.extend(checked)
    return {
        "model_sha256": solved["model_sha256"],
        "assignments_sha256": index_hash(assignments),
        "rows": rows,
        "unassigned_members": sorted(set(members) - set(assignments)),
        "governing": max(rows, key=lambda r: r["result"]["utilization"]),
        "qualification": "partial_clause_checks_only",
        "scope": "One sparse solve, exact signed force extrema. Individual resistance clauses only; profiles, section data, load factors and applicability are user supplied. No full member interaction, code compliance or construction approval.",
    }
