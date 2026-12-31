"""CAD frame and pipe models sent to the structural and flow solvers."""

from __future__ import annotations
import math
from .core import require, number, vector, integer, digest
from .science import invoke

P = "structures."
# equation routes that exist in the solver; a listed route is not a statutory approval
from .national_codes import STEEL, ALLOWABLE, basis


def structural_model(nodes, members, supports, cases, combinations, material):
    """Millimetre CAD frame -> SI analysis model with rolled profiles."""
    pr = {}
    E = number(material["young_MPa"], "Young's modulus", 1e3, 1e6) * 1e6
    ids = {n["id"] for n in nodes}
    fix = {}
    for s in supports:
        require(s["node"] in ids, "Support node missing")
        k = s.get("kind", "fixed")
        fix[s["node"]] = {"fixed": [True] * 6, "pinned": [True] * 3 + [False] * 3}.get(k) or (
            s["restraints"] if k == "custom" else None
        )
        require(fix[s["node"]] and len(fix[s["node"]]) == 6, "Support kind")
    for m in members:
        pr.setdefault(m["section"].upper(), f"S{len(pr) + 1}")
    out = []
    for c in cases:
        q = {"id": c["id"]}
        if c.get("gravity"):
            q["gravity"] = [0, 0, -9.80665 * number(c.get("gravity_factor", 1), "gravity factor", -10, 10)]
        if c.get("point"):
            q["nodal"] = [
                {
                    "node": str(x["node"]),
                    "f": [
                        *vector(x["force_N"], 3, "force", -1e9, 1e9),
                        *(v / 1000 for v in vector(x.get("moment_Nmm", [0, 0, 0]), 3, "moment", -1e12, 1e12)),
                    ],
                }
                for x in c["point"]
            ]
        if c.get("line"):
            q["line"] = [
                {
                    "member": x["member"],
                    "a": x.get("from", 0.0),
                    "b": x.get("to", 1.0),
                    "qa": [v * 1000 for v in vector(x["load_N_mm"], 3, "line load", -1e6, 1e6)],
                    "qb": [v * 1000 for v in vector(x.get("load_end_N_mm", x["load_N_mm"]), 3, "line load", -1e6, 1e6)],
                }
                for x in c["line"]
            ]
        out.append(q)
    return {
        "name": "CAD frame",
        "units": "SI",
        "nodes": [
            {
                "id": str(n["id"]),
                "xyz": [v / 1000 for v in vector(n["at"], 3, "node", -1e7, 1e7)],
                "fix": fix.get(n["id"], [False] * 6),
            }
            for n in nodes
        ],
        "materials": [
            {
                "id": "M",
                "E": E,
                "G": E / 2 / (1 + material.get("poisson", 0.3)),
                "rho": material.get("density_kg_m3", 7850),
                "alpha": 1.2e-5,
                **(
                    {"fy": number(material["yield_MPa"], "yield", 150, 690) * 1e6}
                    if "yield_MPa" in material
                    else {"grade": material["grade"]}
                ),
            }
        ],
        "sections": [{"id": v, "profile": k} for k, v in pr.items()],
        "members": [
            {"id": m["id"], "i": str(m["a"]), "j": str(m["b"]), "material": "M", "section": pr[m["section"].upper()]}
            for m in members
        ],
        "cases": out,
        "combinations": combinations,
    }


def check_frame(
    nodes, members, supports, cases, combinations, material, country, second_order=True, resize=False, families=None
):
    """Analysis and member design by the national equation set; optional resizing until every member passes."""
    require(country in STEEL, f"Unknown country {country}")
    code = STEEL[country]
    asd = code in ALLOWABLE
    kind = "allowable" if asd else "strength"
    use = [c for c in combinations if c.get("limit_state", "strength") == kind]
    require(
        use,
        "This country uses allowable stresses: give combinations with limit_state allowable and duration long or short"
        if asd
        else "No strength combinations",
    )
    M = [dict(m) for m in members]
    log = []
    from .frame_detailing import _lib

    for r in range(integer(12 if resize else 1, "rounds", 1, 50)):
        model = structural_model(nodes, M, supports, cases, combinations, material)
        u = [c["id"] for c in use]
        model["combinations"] = [{"id": c["id"], "factors": c["factors"]} for c in combinations]
        if code in ("AISC360", "IS800", "EC3"):
            model["design"] = {"code": code, "strength": u}
            q = invoke(
                P + "steel_design",
                {"model": model, "second_order": second_order}
                if _takes("steel_design", "second_order")
                else {"model": model},
            )["result"]
        else:
            fy = (
                {"fy_Pa": number(material["yield_MPa"], "yield", 150, 690) * 1e6}
                if "yield_MPa" in material
                else {"steel_grade": material["grade"]}
            )
            q = None
            for w in ("long", "short"):
                ids = [c["id"] for c in use if (c.get("duration", "long") == "short") == (w == "short")]
                if not ids:
                    continue
                z = invoke(
                    P + "model_design_other_code",
                    {
                        "model": model,
                        "design": {"code": code, **fy, "strength": ids, **({"duration": w} if asd else {})},
                    },
                )["result"]
                if q is None:
                    q = z
                    continue
                best = {x["member"]: x for x in q["members"]}
                for x in z["members"]:
                    if x["utilization"] > best[x["member"]]["utilization"]:
                        best[x["member"]] = x
                q["members"] = list(best.values())
                q["max_utilization"] = max(x["utilization"] for x in q["members"])
                q["failures"] = sum(x["utilization"] > 1 for x in q["members"])
        rows = {x["member"]: x for x in q["members"]}
        log.append({"round": r + 1, "max_utilisation": q["max_utilization"], "mass_kg": q["steel_mass_kg"]})
        bad = [m for m in M if rows.get(m["id"], {"utilization": 9})["utilization"] > 1]
        if not resize or not bad:
            break
        for m in bad:
            s = _lib()[m["section"].upper()]
            need = rows[m["id"]]["utilization"]
            c = sorted(
                (
                    v
                    for v in ({"name": k, **x} for k, x in _lib().items())
                    if (v["family"] == s["family"] if families is None else v["family"] in families)
                    and v["kg_m"] > s["kg_m"]
                ),
                key=lambda v: v["kg_m"],
            )
            require(c, f"No heavier section for {m['id']}")
            m["section"] = next((v["name"] for v in c if v["Wy"] >= s["Wy"] * min(need, 1.6)), c[-1]["name"])
    missing = [m["id"] for m in M if m["id"] not in rows]
    return {
        "country": country,
        "equation_set": code,
        "basis": basis(country),
        "passes": not bad and not missing and not q.get("failures"),
        "members": [
            {
                "id": m["id"],
                "section": m["section"],
                **{k: rows[m["id"]].get(k) for k in ("utilization", "clause", "combination", "status")},
            }
            for m in M
            if m["id"] in rows
        ],
        "not_checked": missing + list(q.get("not_checked", [])) + list(q.get("not_covered", [])),
        "rounds": log,
        "warnings": q.get("warnings", []),
        "model_sha256": digest(model),
        "notice": q["notice"],
        "release_authorized": False,
    }


_ARGS = {}


def _takes(route, arg):
    if route not in _ARGS:
        _ARGS[route] = next(x["allowed"] for x in invoke("structures.catalogue", {})["result"] if x["id"] == P + route)
    return arg in _ARGS[route]


def run_flow_case(case, parameters=None):
    """Native flow and flow-structure cases of the flow solvers, with their own numerical residual."""
    names = {
        "cavity": "flow_cavity",
        "channel": "flow_channel3d",
        "compressible": "flow_compressible",
        "turbulence": "flow_turbulence",
        "power_law_pipe": "flow_nonnewtonian",
        "conjugate_heat": "flow_cht",
        "flexible_flap": "flow_native_fsi",
        "dam_break": "flow_multiphase",
        "flow_on_frame": "coupled_structure_flow",
    }
    require(case in names, "Flow case")
    r = P + names[case]
    p = invoke("structures.example", {"route": r})["result"]
    if parameters:
        require(
            set(parameters)
            <= set(next(x["allowed"] for x in invoke("structures.catalogue", {})["result"] if x["id"] == r)),
            "Unknown flow parameter",
        )
        p = {**p, **parameters}
    q = invoke(r, p)
    require(
        not str(q["result"].get("status", "")).startswith("blocked"), f"Flow solver stopped: {q['result'].get('error')}"
    )
    return {
        "case": case,
        "parameters": p,
        "result": q["result"],
        "source_sha256": q["source_sha256"],
        "release_authorized": False,
    }


def compare_pipe_flow(diameter_mm, length_mm, flow_index, consistency, pressure_drop_Pa):
    """Check of the pipe pressure-loss route against the closed power-law solution."""
    R = number(diameter_mm, "diameter", 0.01, 1e4) / 2000
    L = number(length_mm, "length", 0.01, 1e8) / 1000
    n = number(flow_index, "flow index", 0.1, 3)
    k = number(consistency, "consistency", 1e-9, 1e6)
    dp = number(pressure_drop_Pa, "pressure drop", 1e-9, 1e12)
    q = math.pi * R**3 / (1 / n + 3) * (dp * R / 2 / L / k) ** (1 / n)
    import numpy as np

    r, w = np.polynomial.legendre.leggauss(400)
    x = (r + 1) / 2 * R
    u = (dp / 2 / L / k) ** (1 / n) * (R ** (1 + 1 / n) - x ** (1 + 1 / n)) / (1 + 1 / n)
    num = float((2 * math.pi * x * u * w).sum() * R / 2)
    return {"flow_m3_s": q, "integrated_profile_m3_s": num, "relative_difference": abs(num - q) / q}
