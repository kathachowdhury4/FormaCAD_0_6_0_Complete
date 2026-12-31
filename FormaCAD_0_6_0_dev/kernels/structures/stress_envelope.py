"""Exact polynomial extrema of simultaneous elastic stress combinations."""

import typing as _sl_typing

import numpy as np
from numpy.polynomial import Polynomial as Poly
from kernels.structures.schema import require, num, items, vector
from kernels.structures.action_recovery import recover_actions
from kernels.structures.engine import plain
from kernels.structures.advanced_frame import extended_model, solve_advanced
from itertools import product
from copy import deepcopy


def stress_from_recovery(recovery: "_sl_typing.Any", probes: "_sl_typing.Any") -> "_sl_typing.Any":
    rows = []
    for p in items(probes, "stress probes", 100, 1):
        c = np.array([vector(p[k], 6, k) for k in ("normal", "shear_xy", "shear_xz")])
        maximum = None
        minimum = None
        for r in recovery["piecewise_coefficients"]:
            a, b = r["interval_m"]
            actions = [Poly(co) for co in r["polynomial_coefficients"]]
            # Local interval parameter eliminates large-x polynomial cancellation.
            x = Poly([a, b - a])
            act = [q(x) for q in actions]
            s = [sum((c[i, j] * act[j] for j in range(6)), Poly([0.0])) for i in range(3)]
            vm2 = s[0] ** 2 + 3 * (s[1] ** 2 + s[2] ** 2)
            roots = {0.0, 1.0}
            for q in (vm2, s[0]):
                for z in q.deriv().roots():
                    if abs(z.imag) < 1e-8 and 0 < z.real < 1:
                        roots.add(float(z.real))
            for z in roots:
                sig = np.array([q(z) for q in s])
                vm = np.sqrt(max(0, vm2(z)))
                row = {
                    "x_m": a + (b - a) * z,
                    "side": "right" if z == 0 else "left" if z == 1 else "interior",
                    "normal_pa": sig[0],
                    "shear_xy_pa": sig[1],
                    "shear_xz_pa": sig[2],
                    "von_mises_pa": vm,
                    "simultaneous_actions": [q(z) for q in act],
                }
                if maximum is None or vm > maximum["von_mises_pa"]:
                    maximum = row
                if minimum is None or sig[0] < minimum["normal_pa"]:
                    minimum = row
        rows.append({"id": p["id"], "max_equivalent": maximum, "min_normal": minimum})
    return rows


def member_stress_envelope(
    model: "_sl_typing.Any", member: "_sl_typing.Any", case: "_sl_typing.Any", probes: "_sl_typing.Any"
) -> "_sl_typing.Any":
    r = recover_actions(model, member, case)
    return plain(
        {
            "member": member,
            "case": case,
            "probes": stress_from_recovery(r, probes),
            "scope": "Exact elastic polynomial extrema of user-specified linear stress recovery maps. Probes must correspond to physical section points or explicit screening maps; no code capacity, local buckling or nonlinear behavior.",
        }
    )


def section_group_search(
    model: "_sl_typing.Any",
    groups: "_sl_typing.Any",
    cases: "_sl_typing.Any",
    stress_limit_pa: "float | int",
    translation_limit_m: "float | int",
    compression_factor: "float | int" = 1.0,
    max_combinations: "int" = 40,
) -> "_sl_typing.Any":
    from kernels.structures.schema import integer

    m = extended_model(model)
    require(isinstance(cases, list) and 1 <= len(cases) <= 10 and len(set(cases)) == len(cases), "Case set")
    sl = num(stress_limit_pa, "stress limit", 1, 1e12)
    dl = num(translation_limit_m, "translation limit", 1e-8, 100)
    cf = num(compression_factor, "Euler factor", 1e-6, 1.0)
    limit = integer(max_combinations, "combination budget", 1, 100)
    mb = {r["id"]: r for r in m["members"]}
    ss = {r["id"]: r for r in m["sections"]}
    group_data = []
    seen = set()
    for g in items(groups, "groups", 10, 1):
        members = g["members"]
        require(
            isinstance(members, list)
            and members
            and len(set(members)) == len(members)
            and set(members) <= set(mb)
            and not seen.intersection(members),
            "Distinct member groups",
        )
        require(all(mb[k]["kind"] == "frame" for k in members), "Frame groups only")
        seen.update(members)
        opts = items(g["sections"], "section alternatives", 30, 1)
        require(all(k in ss for k in opts), "Unknown candidate section")
        group_data.append((g["id"], members, opts))
    count = int(np.prod([len(g[2]) for g in group_data]))
    require(count <= limit and count * len(seen) * len(cases) <= 300, "Candidate analysis budget")
    pts = {r["id"]: np.array(r["xyz"]) for r in m["nodes"]}
    mats = {r["id"]: r for r in m["materials"]}
    out = []
    for choice in product(*(g[2] for g in group_data)):
        q = deepcopy(m)
        qmb = {b["id"]: b for b in q["members"]}
        for (_, members, _), sec_id in zip(group_data, choice, strict=False):
            for mid in members:
                qmb[mid]["section"] = sec_id
        mass = sum(
            mats[b["material"]]["rho"] * ss[b["section"]]["A"] * np.linalg.norm(pts[b["j"]] - pts[b["i"]])
            for b in qmb.values()
        )
        result = solve_advanced(q)["results"]
        require(set(cases) <= set(result), "Unknown combination")
        translation = max(result[c]["max_nodal_translation_m"] for c in cases)
        worst_stress = 0.0
        worst_euler = 0.0
        govern = None
        for c in cases:
            for mid in seen:
                b = qmb[mid]
                sec = ss[b["section"]]
                mat = mats[b["material"]]
                L = np.linalg.norm(pts[b["j"]] - pts[b["i"]])
                # Extreme rectangular bounding points; for arbitrary shapes conservative fictitious corners.
                probes = [
                    {
                        "id": str(i),
                        "normal": [1 / sec["A"], 0, 0, 0, z / sec["Iy"], -y / sec["Iz"]],
                        "shear_xy": [0] * 6,
                        "shear_xz": [0] * 6,
                    }
                    for i, (y, z) in enumerate(product([-sec["cy"], sec["cy"]], [-sec["cz"], sec["cz"]]))
                ]
                rec = recover_actions(q, mid, c)
                stress = max(r["max_equivalent"]["von_mises_pa"] for r in stress_from_recovery(rec, probes))
                nmin = rec["components"][0]["minimum"]["actions_N_Nm"][0]
                euler = max(0, -nmin) / (cf * np.pi**2 * mat["E"] * min(sec["Iy"], sec["Iz"]) / L**2)
                if stress > worst_stress:
                    worst_stress = stress
                    govern = {"member": mid, "case": c}
                worst_euler = max(worst_euler, euler)
        ratio = max(worst_stress / sl, translation / dl, worst_euler)
        out.append(
            {
                "assignment": dict(zip([g[0] for g in group_data], choice, strict=False)),
                "total_mass_kg": mass,
                "max_normal_stress_pa": worst_stress,
                "max_translation_m": translation,
                "max_euler_screen_ratio": worst_euler,
                "max_screen_ratio": ratio,
                "feasible_in_scope": bool(ratio <= 1),
                "governing_normal_stress": govern,
            }
        )
    feasible = sorted([r for r in out if r["feasible_in_scope"]], key=lambda x: x["total_mass_kg"])
    return plain(
        {
            "evaluated": len(out),
            "candidates": out,
            "least_mass_feasible": feasible[0] if feasible else None,
            "scope": "Exhaustive bounded section group re-analysis with simultaneous polynomial elastic normal-stress extrema, global translation and user-factor Euler screens (member length). Only selected groups checked; no shear/torsion strength, local/lateral buckling, national combinations or code design.",
        }
    )
