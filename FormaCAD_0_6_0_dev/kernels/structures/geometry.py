"""Explicit mesh refinement and member point-load insertion, no silent mutation."""

import typing as _sl_typing

import copy
import numpy as np
from kernels.structures.schema import validate, require, integer, num, vector, MAX_NODES, MAX_MEMBERS


def _split(
    model: "_sl_typing.Any", member_id: "_sl_typing.Any", positions: "_sl_typing.Any"
) -> "tuple[_sl_typing.Any, ...]":
    original = validate(model)
    m = copy.deepcopy(original)
    require(isinstance(member_id, str), "Member ID required")
    matches = [(i, b) for i, b in enumerate(m["members"]) if b["id"] == member_id]
    require(len(matches) == 1, "Unknown member")
    idx, b = matches[0]
    require(
        b["kind"] == "frame",
        "Automatic subdivision supported for frame only; subdividing an ideal truss may create a mechanism",
    )
    require(
        len(m["nodes"]) + len(positions) <= MAX_NODES and len(m["members"]) + len(positions) <= MAX_MEMBERS,
        "Refined model exceeds structure bounds",
    )
    require(
        all(0 < x < 1 for x in positions) and sorted(set(positions)) == positions,
        "Split coordinates must be strictly increasing in (0,1)",
    )
    nd = {n["id"]: n for n in m["nodes"]}
    start = np.array(nd[b["i"]]["xyz"])
    end = np.array(nd[b["j"]]["xyz"])
    node_ids = set(nd)
    member_ids = {a["id"] for a in m["members"]}
    new = []

    def allocate(prefix: "_sl_typing.Any", used: "_sl_typing.Any") -> "_sl_typing.Any":
        i = 1
        while f"{prefix}{i}" in used:
            i += 1
        v = f"{prefix}{i}"
        used.add(v)
        return v

    for t in positions:
        nid = allocate("REF_N", node_ids)
        new.append(nid)
        m["nodes"].append(dict(id=nid, xyz=(start + t * (end - start)).tolist(), mass_kg=0, fix=[False] * 6))
    chain = [b["i"], *new, b["j"]]
    members = []
    for a, c in zip(chain, chain[1:], strict=False):
        v = copy.deepcopy(b)
        v.update(id=allocate("REF_M", member_ids), i=a, j=c)
        members.append(v)
    m["members"][idx : idx + 1] = members
    for case in m["cases"]:
        for key in ("uniform", "thermal"):
            rows = []
            for r in case[key]:
                if r["member"] == member_id:
                    for seg in members:
                        rows.append({**r, "member": seg["id"]})
                else:
                    rows.append(r)
            case[key] = rows
    return validate(m), {
        "original_member": member_id,
        "new_nodes": new,
        "new_members": [v["id"] for v in members],
        "fractions": positions,
    }


def refine_member(
    model: "_sl_typing.Any", member_id: "_sl_typing.Any", segments: "int"
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    n = integer(segments, "subdivision segments", 2, 20)
    m, lineage = _split(model, member_id, [i / n for i in range(1, n)])
    return {
        "model": m,
        "lineage": lineage,
        "scope": "Prismatic frame subdivision; original project unchanged",
    }


def point_load(
    model: "_sl_typing.Any",
    member_id: "_sl_typing.Any",
    fraction: "float | int",
    case: "_sl_typing.Any",
    force: "_sl_typing.Any",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    t = num(fraction, "point fraction", 0, 1, True)
    require(t < 1, "Fraction must lie strictly inside the member")
    force = vector(force, 6, "global point force and moment")
    m, lineage = _split(model, member_id, [t])
    require(isinstance(case, str), "Case ID required")
    matches = [c for c in m["cases"] if c["id"] == case]
    require(len(matches) == 1, "Unknown base load case")
    matches[0]["nodal"].append({"node": lineage["new_nodes"][0], "f": force})
    return {
        "model": validate(m),
        "lineage": lineage,
        "scope": "Split interior member, insert global nodal force and moment, distribute prior loads to child members",
    }
