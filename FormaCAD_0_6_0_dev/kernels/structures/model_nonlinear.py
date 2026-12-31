"""Bridge the ordinary project model to nonlinear 3D bars, rejecting lost physics."""

import typing as _sl_typing

import numpy as np
from kernels.structures.advanced_frame import extended_model
from kernels.structures.schema import require, obj
from kernels.structures.nonlinear import solve_truss
from kernels.structures.engine import plain


def nonlinear_truss_model(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    targets: "_sl_typing.Any",
    member_laws: "_sl_typing.Any" = None,
    control: "str" = "load",
    monitor: "_sl_typing.Any" = None,
    axis: "int | float" = 0,
) -> "_sl_typing.Any":
    m = extended_model(model)
    law = member_laws or {}
    require(isinstance(law, dict), "Member laws object required")
    require(
        all(b["kind"] == "truss" for b in m["members"]),
        "Nonlinear bridge supports truss members only; no bending conversion",
    )
    require(set(law) <= set(b["id"] for b in m["members"]), "Unknown member law ID")
    N = {n["id"]: n for n in m["nodes"]}
    S = {s["id"]: s for s in m["sections"]}
    M = {s["id"]: s for s in m["materials"]}
    cs = {c["id"]: c for c in m["cases"]}
    comb = {c["id"]: c["factors"] for c in m["combinations"]}
    require(case in cs or case in comb, "Unknown load case")
    factors = {case: 1.0} if case in cs else comb[case]
    f = {k: np.zeros(3) for k in N}
    for name, a in factors.items():
        if not a:
            continue
        c = cs[name]
        require(
            not any(c[k] for k in ("uniform", "line", "point", "thermal", "settlement")),
            "Nonlinear bridge cannot silently drop member or prescribed-displacement loads",
        )
        g = np.array(c["gravity"]) * a
        for k, n in N.items():
            f[k] += g * n["mass_kg"]
        for b in m["members"]:
            L = np.linalg.norm(np.array(N[b["j"]]["xyz"]) - N[b["i"]]["xyz"])
            p = g * L * S[b["section"]]["A"] * M[b["material"]]["rho"] / 2
            f[b["i"]] += p
            f[b["j"]] += p
        for r in c["nodal"]:
            require(not any(r["f"][3:]), "Truss cannot resist nodal moments")
            f[r["node"]] += a * np.array(r["f"][:3])
    bars = []
    spr = []
    for b in m["members"]:
        q = law.get(b["id"], {})
        obj(q, ("kind", "yield_stress", "Hiso", "Hkin", "slack_length"), (), "member constitutive law")
        bars.append(
            {
                "id": b["id"],
                "i": b["i"],
                "j": b["j"],
                "A": S[b["section"]]["A"],
                "E": M[b["material"]]["E"],
                **q,
            }
        )
    for i, n in enumerate(m["nodes"]):
        require(not any(n["spring"][3:]), "Rotational ground springs unsupported in truss bridge")
        for j, k in enumerate(n["spring"][:3]):
            if k:
                spr.append({"id": f"S{i}_{j}", "node": n["id"], "axis": np.eye(3)[j].tolist(), "k": k})
    p = {
        "nodes": [{"id": n["id"], "xyz": n["xyz"], "fix": n["fix"][:3]} for n in m["nodes"]],
        "bars": bars,
        "springs": spr,
        "loads": [{"node": k, "f": v.tolist()} for k, v in f.items()],
    }
    r = solve_truss(p, targets, control, monitor, axis)
    return plain(
        {
            "case": case,
            "reference_loads": p["loads"],
            "result": r,
            "scope": "Standard analytical truss model to nonlinear load/displacement continuation; load factors scale reference dead and joint loads together. Geometric and optional axial material nonlinearity; no frame bending or follower loads.",
        }
    )
