"""Bounded static influence line and user-defined axle train on one straight
frame member. This is not a multi-lane bridge/code live-load generator."""

import typing as _sl_typing

import copy
import numpy as np
from kernels.structures.advanced_frame import extended_model, solve_advanced
from kernels.structures.schema import require, num, vector, items, obj, index_hash


def moving_load(
    model: "_sl_typing.Any",
    member: "_sl_typing.Any",
    node: "_sl_typing.Any",
    dof: "_sl_typing.Any",
    axles: "_sl_typing.Any",
    positions: "_sl_typing.Any",
    include_existing: "bool" = False,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    require(isinstance(member, str) and isinstance(node, str), "Member and monitor IDs required")
    require(dof in ("ux", "uy", "uz", "rx", "ry", "rz"), "Invalid monitor coordinate")
    d = ("ux", "uy", "uz", "rx", "ry", "rz").index(dof)
    es = {b["id"]: b for b in m["members"]}
    nd = {n["id"]: n for n in m["nodes"]}
    require(member in es and es[member]["kind"] == "frame" and node in nd, "Unknown member/monitor")
    require(len(nd) <= 100 and len(es) <= 400, "Moving load bounded to 100 nodes, 400 members")
    L = float(np.linalg.norm(np.array(nd[es[member]["i"]]["xyz"]) - nd[es[member]["j"]]["xyz"]))
    rows = []
    for a in items(axles, "axles", 12, 1):
        obj(a, ("offset_m", "f"), ("offset_m", "f"), "axle")
        rows.append((num(a["offset_m"], "axle offset", 0, 1e4), vector(a["f"], 6, "global axle action", -1e9, 1e9)))
    require(isinstance(positions, list) and 2 <= len(positions) <= 150, "2–150 lead positions required")
    p = vector(positions, len(positions), "lead positions", -L, 1e4)
    require(all(b > a for a, b in zip(p, p[1:], strict=False)), "Lead positions must be increasing")
    require(type(include_existing) is bool, "include_existing must be boolean")
    # Existing loads are optional. One base case only, never mix case combinations silently.
    base = (
        copy.deepcopy(m["cases"][0])
        if include_existing
        else {
            "id": "MOVING",
            "nodal": [],
            "uniform": [],
            "thermal": [],
            "gravity": [0, 0, 0],
            "line": [],
            "point": [],
            "settlement": [],
        }
    )
    base["id"] = "MOVING"
    m["combinations"] = []
    data = []
    for x in p:
        c = copy.deepcopy(base)
        active = []
        for j, (off, f) in enumerate(rows):
            loc = x - off
            if 0 <= loc <= L:
                c["point"].append({"member": member, "t": loc / L, "f": f, "system": "global"})
                active.append(j + 1)
        m["cases"] = [c]
        out = solve_advanced(m)["results"]["MOVING"]
        r = next(n["displacement"][d] for n in out["nodal"] if n["id"] == node)
        data.append({"lead_position_m": x, "active_axles": active, "response": r})
    return {
        "model_sha256": index_hash(extended_model(model)),
        "monitor": node,
        "dof": dof,
        "member": member,
        "length_m": L,
        "rows": data,
        "minimum": min(data, key=lambda v: v["response"]),
        "maximum": max(data, key=lambda v: v["response"]),
        "scope": "Single straight member, user point-action axle train, sampled positions and nodal response only; no lane factors, dynamic impact, code combinations or true continuous extrema",
    }
