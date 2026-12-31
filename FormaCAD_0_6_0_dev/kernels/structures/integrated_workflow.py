"""One model, one sparse solution, exact member force recovery and screening.

Screens are deliberately not code compliance checks. Limits are explicit
project inputs, and exports preserve model and screening configuration digests.
"""

import typing as _sl_typing

import numpy as np
from itertools import product
from numpy.polynomial import Polynomial as Poly
from kernels.structures.schema import require, num, index_hash, integer
from kernels.structures.advanced_frame import solve_advanced, shapes
from kernels.structures.action_recovery import recovery_context, recover_solved_actions
from kernels.structures.stress_envelope import stress_from_recovery
from kernels.structures.project_tools import audit
from kernels.structures.engine import plain

COMP = ("N", "Vy", "Vz", "T", "My", "Mz")
DEFAULT_LIMITS = {
    "normal_stress_pa": 160e6,
    "shear_force_N": 100000.0,
    "torsion_Nm": 20000.0,
    "effective_length_y_factor": 1.0,
    "effective_length_z_factor": 1.0,
    "euler_factor": 0.7,
    "nodal_displacement_m": 0.02,
}


def _limits(d: "_sl_typing.Any", base: "_sl_typing.Any" = None) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    require(isinstance(d, dict) and not set(d) - set(DEFAULT_LIMITS), "Unknown screening limit")
    x = {**(base or {}), **d}
    require(set(x) == set(DEFAULT_LIMITS), "All screening inputs required")
    return {k: num(v, k, 1e-8, 1.0 if k == "euler_factor" else 100.0 if "factor" in k else 1e14) for k, v in x.items()}


def _shear(rec: "_sl_typing.Any") -> "_sl_typing.Any":
    best = None
    for row in rec["piecewise_coefficients"]:
        a, b = row["interval_m"]
        x = Poly([a, b - a])
        vy = Poly(row["polynomial_coefficients"][1])(x)
        vz = Poly(row["polynomial_coefficients"][2])(x)
        q = vy**2 + vz**2
        roots = [0.0, 1.0] + [r.real for r in q.deriv().roots() if abs(r.imag) < 1e-8 and 0 < r.real < 1]
        for z in roots:
            v = np.sqrt(max(0, q(z)))
            if best is None or v > best["value"]:
                best = {"value": v, "x_m": a + (b - a) * z}
    return best


def engineering_workflow(
    model: "_sl_typing.Any",
    limits: "_sl_typing.Any",
    member_limits: "_sl_typing.Any" = None,
    cases: "_sl_typing.Any" = None,
    diagram_samples: "int" = 15,
    source: "str" = "User-specified research screening limits",
) -> "_sl_typing.Any":
    m, els = recovery_context(model)
    lim = _limits(limits)
    require(isinstance(source, str) and 1 <= len(source) <= 300, "Screening provenance")
    md = {b["id"]: b for b in m["members"]}
    secs = {r["id"]: r for r in m["sections"]}
    mats = {r["id"]: r for r in m["materials"]}
    nd = {r["id"]: np.array(r["xyz"]) for r in m["nodes"]}
    overrides = member_limits or {}
    require(isinstance(overrides, dict) and set(overrides) <= set(md), "Unknown member override")
    require(
        all(isinstance(v, dict) and "nodal_displacement_m" not in v for v in overrides.values()),
        "Member overrides cannot set global nodal displacement limits",
    )
    lm = {k: _limits(overrides.get(k, {}), lim) for k in md}
    samples = integer(diagram_samples, "diagram samples", 3, 51)
    validation = audit(m)
    require(
        not any(r["severity"] == "error" for r in validation["findings"]),
        "Model audit contains ungrounded component",
    )
    raw = solve_advanced(m)
    selected = list(raw["results"]) if cases is None else cases
    require(
        isinstance(selected, list)
        and 1 <= len(selected) <= 100
        and len(set(selected)) == len(selected)
        and set(selected) <= set(raw["results"]),
        "Unknown cases",
    )
    require(len(selected) * len(md) <= 4000, "Integrated design review case-member budget")
    results = {}
    members_summary = {
        k: {
            "member": k,
            "max_ratio": None,
            "governing_case": None,
            "critical_check": None,
            "coverage_complete": True,
            "missing": [],
        }
        for k in md
    }
    allchecks = []
    case_rows = []
    mass = sum(
        mats[b["material"]]["rho"] * secs[b["section"]]["A"] * np.linalg.norm(nd[b["j"]] - nd[b["i"]])
        for b in md.values()
    )
    for c in selected:
        result = raw["results"][c]
        out = []
        _peak = None
        for row in result["members"]:
            k = row["id"]
            b = md[k]
            s = secs[b["section"]]
            mat = mats[b["material"]]
            L = row["length_m"]
            end = np.array(row["local_end_actions"])
            criteria = lm[k]
            miss = []
            if b["kind"] == "frame":
                rec = recover_solved_actions(m, els[k], c, row)
                axmin = rec["components"][0]["minimum"]
                tors = max(
                    (rec["components"][3]["minimum"], rec["components"][3]["maximum"]),
                    key=lambda r: abs(r["actions_N_Nm"][3]),
                )
                shear = _shear(rec)
                torsion = abs(tors["actions_N_Nm"][3])
                stress = None
                if "cy" in s:
                    probes = [
                        {
                            "id": str(i),
                            "normal": [1 / s["A"], 0, 0, 0, z / s["Iy"], -y / s["Iz"]],
                            "shear_xy": [0] * 6,
                            "shear_xz": [0] * 6,
                        }
                        for i, (y, z) in enumerate(product([-s["cy"], s["cy"]], [-s["cz"], s["cz"]]))
                    ]
                    stress = max(
                        (r["max_equivalent"] for r in stress_from_recovery(rec, probes)),
                        key=lambda r: r["von_mises_pa"],
                    )
                else:
                    miss.append("Section extreme-fiber distances missing; normal stress not evaluated")
                stations = []
                for interval in rec["piecewise_coefficients"]:
                    a, z = interval["interval_m"]
                    pol = [Poly(p) for p in interval["polynomial_coefficients"]]
                    positions = set(np.linspace(a, z, samples))
                    positions.update(q["x_m"] for q in rec["stations"] if a <= q["x_m"] <= z)
                    for x in sorted(positions):
                        u = els[k].T[:3, :3].T @ (shapes(x / L, L) @ np.array(row["local_end_displacement"]))[:3]
                        stations.append(
                            {
                                "x_m": x,
                                **dict(zip(COMP, [q(x) for q in pol], strict=False)),
                                "displacement_global_m": u,
                            }
                        )
                env = rec["components"]
            else:
                v0 = -end[:6]
                v1 = end[6:]
                axmin = {"actions_N_Nm": min((v0, v1), key=lambda v: v[0]), "x_m": 0 if v0[0] <= v1[0] else L}
                stress = {
                    "von_mises_pa": max(abs(v0[0]), abs(v1[0])) / s["A"],
                    "x_m": 0 if abs(v0[0]) >= abs(v1[0]) else L,
                }
                torsion = 0.0
                shear = {"value": 0.0, "x_m": 0.0}
                dis = {r["id"]: r["displacement"][:3] for r in result["nodal"]}
                stations = [
                    {
                        "x_m": x,
                        **dict(zip(COMP, v0 if x == 0 else v1, strict=False)),
                        "displacement_global_m": dis[b["i"] if x == 0 else b["j"]],
                    }
                    for x in (0, L)
                ]
                env = []
            euler = criteria["euler_factor"] * min(
                np.pi**2 * mat["E"] * s["Iy"] / (criteria["effective_length_y_factor"] * L) ** 2,
                np.pi**2 * mat["E"] * s["Iz"] / (criteria["effective_length_z_factor"] * L) ** 2,
            )
            checks = [
                {
                    "check": "axial_euler_screen",
                    "demand": max(0.0, -axmin["actions_N_Nm"][0]),
                    "limit": euler,
                    "x_m": axmin["x_m"],
                }
            ]
            if stress is not None:
                checks.append(
                    {
                        "check": "normal_stress_bound",
                        "demand": stress["von_mises_pa"],
                        "limit": criteria["normal_stress_pa"],
                        "x_m": stress["x_m"],
                    }
                )
            if b["kind"] == "frame":
                checks.extend(
                    [
                        {
                            "check": "simultaneous_shear_force",
                            "demand": shear["value"],
                            "limit": criteria["shear_force_N"],
                            "x_m": shear["x_m"],
                        },
                        {
                            "check": "torsion_resultant",
                            "demand": torsion,
                            "limit": criteria["torsion_Nm"],
                            "x_m": tors["x_m"],
                        },
                    ]
                )
            for check in checks:
                check["ratio"] = check["demand"] / check["limit"]
                check["member"] = k
                check["case"] = c
            allchecks.extend(checks)
            critical = max(checks, key=lambda v: v["ratio"])
            status = "exceeded" if critical["ratio"] > 1 else "incomplete" if miss else "within_supplied_limits"
            sm = members_summary[k]
            if sm["max_ratio"] is None or critical["ratio"] > sm["max_ratio"]:
                sm.update(max_ratio=critical["ratio"], governing_case=c, critical_check=critical["check"])
            sm["coverage_complete"] &= not bool(miss)
            sm["missing"] = sorted(set(sm["missing"] + miss))
            out.append(
                {
                    "id": k,
                    "kind": b["kind"],
                    "length_m": L,
                    "local_end_actions": end,
                    "stations": stations,
                    "action_envelopes": env,
                    "normal_stress_bound_pa": None if stress is None else stress["von_mises_pa"],
                    "screening": {
                        "status": status,
                        "max_ratio": critical["ratio"],
                        "checks": checks,
                        "missing": miss,
                    },
                }
            )
        node = max(result["nodal"], key=lambda v: np.linalg.norm(v["displacement"][:3]))
        disp = float(np.linalg.norm(node["displacement"][:3]))
        case_checks = {
            "case": c,
            "max_nodal_translation_m": disp,
            "governing_node": node["id"],
            "limit_m": lim["nodal_displacement_m"],
            "ratio": disp / lim["nodal_displacement_m"],
        }
        case_rows.append(case_checks)
        stress = [r["normal_stress_bound_pa"] for r in out]
        results[c] = {
            "members": out,
            "displacements": [{"node": v["id"], "values": v["displacement"]} for v in result["nodal"]],
            "reactions": [
                {"node": v["id"], "values": v["total_reaction"]} for v in result["nodal"] if any(v["total_reaction"])
            ],
            "solver": {**result["solver"], "retained": "sparse direct", "bio_candidate": "not requested"},
            "summary": {
                "max_translation_m": disp,
                "max_nodal_translation_m": disp,
                "max_normal_stress_pa": max(stress) if all(v is not None for v in stress) else None,
                "relative_force_error": result["relative_force_error"],
                "relative_moment_error": result["relative_moment_error"],
                "force_balance_N": result["force_balance_N"],
                "moment_balance_Nm": result["moment_balance_Nm"],
            },
        }
    for row in members_summary.values():
        row["status"] = (
            "exceeded"
            if row["max_ratio"] > 1
            else "within_supplied_limits"
            if row["coverage_complete"]
            else "incomplete"
        )
    worst = max(allchecks, key=lambda r: r["ratio"])
    status = (
        "exceeded"
        if worst["ratio"] > 1 or any(r["ratio"] > 1 for r in case_rows)
        else (
            "incomplete"
            if any(not r["coverage_complete"] for r in members_summary.values())
            else "within_supplied_limits"
        )
    )
    return plain(
        {
            "product": "Forma",
            "workflow": "integrated_engineering_review",
            "model_sha256": raw["model_sha256"],
            "configuration_sha256": index_hash(
                {"limits": lim, "overrides": overrides, "cases": selected, "source": source}
            ),
            "model_name": m["name"],
            "source": source,
            "limits": lim,
            "member_limits": overrides,
            "audit": validation,
            "results": results,
            "member_mass_kg": mass,
            "member_review": list(members_summary.values()),
            "case_review": case_rows,
            "worst_member_check": worst,
            "overall_screening": status,
            "governing_displacement_case": max(case_rows, key=lambda r: r["ratio"])["case"],
            "scope": "Unified sparse linear Euler-Bernoulli frame/truss workflow, exact piecewise force and normal stress envelopes with supplied criteria. Diagram deformations are nodal shape interpolants, not exact loaded-span deflections. Nodal displacement only; Euler screening uses supplied effective lengths. No local/lateral buckling, section-specific shear/torsion strength, national code or construction certification.",
        }
    )
