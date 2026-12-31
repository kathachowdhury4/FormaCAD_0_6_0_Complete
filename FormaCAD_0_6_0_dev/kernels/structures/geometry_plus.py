"""Explicit transactional geometry edits: identity migration and controlled merge."""

import typing as _sl_typing

import numpy as np
from kernels.structures.advanced_frame import extended_model, solve_advanced
from kernels.structures.schema import require, ident, num, index_hash


def renumber(
    model: "_sl_typing.Any", nodes: "_sl_typing.Any" = None, members: "_sl_typing.Any" = None
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    before = index_hash(m)
    nodes = {} if nodes is None else nodes
    members = {} if members is None else members

    def mapper(rows: "_sl_typing.Any", mp: "_sl_typing.Any", label: "_sl_typing.Any") -> "None":
        require(isinstance(mp, dict), f"{label} map must be object")
        old = {r["id"] for r in rows}
        require(set(mp) <= old, f"Unknown {label} source")
        for _k, v in mp.items():
            ident(v, f"{label} destination")
        new = [mp.get(r["id"], r["id"]) for r in rows]
        require(len(new) == len(set(new)), f"Duplicate destination {label} identifier")
        for r in rows:
            r["id"] = mp.get(r["id"], r["id"])

    mapper(m["nodes"], nodes, "node")
    mapper(m["members"], members, "member")
    for b in m["members"]:
        b["i"] = nodes.get(b["i"], b["i"])
        b["j"] = nodes.get(b["j"], b["j"])
    for c in m["cases"]:
        for k in ("nodal", "settlement"):
            for r in c[k]:
                r["node"] = nodes.get(r["node"], r["node"])
        for k in ("uniform", "thermal", "line", "point"):
            for r in c[k]:
                r["member"] = members.get(r["member"], r["member"])
    m = extended_model(m)
    return {
        "model": m,
        "before_sha256": before,
        "after_sha256": index_hash(m),
        "node_map": nodes,
        "member_map": members,
    }


def merge_nodes(
    model: "_sl_typing.Any", keep: "str", remove: "str", tolerance: "float | int" = 1e-6
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    before = index_hash(m)
    ident(keep, "kept node")
    ident(remove, "removed node")
    tol = num(tolerance, "merge tolerance", 1e-9, 0.01)
    nd = {n["id"]: n for n in m["nodes"]}
    require(keep != remove and keep in nd and remove in nd, "Unknown or identical merge IDs")
    a, b = nd[keep], nd[remove]
    dist = float(np.linalg.norm(np.array(a["xyz"]) - b["xyz"]))
    require(dist <= tol, "Node separation exceeds merge tolerance")
    require(
        a["fix"] == b["fix"] and a["spring"] == b["spring"] and not any(a["spring"]),
        "Merge requires identical rigid restraints and no elastic support stiffness",
    )
    edges = set()
    for e in m["members"]:
        e["i"] = keep if e["i"] == remove else e["i"]
        e["j"] = keep if e["j"] == remove else e["j"]
        require(e["i"] != e["j"], "Merge would collapse a member")
        k = tuple(sorted((e["i"], e["j"])))
        require(k not in edges, "Merge would create or preserve duplicate connectivity")
        edges.add(k)
    for c in m["cases"]:
        vals = [r for r in c["settlement"] if r["node"] in (keep, remove)]
        require(len(vals) <= 1 or vals[0]["u"] == vals[1]["u"], "Conflicting prescribed motion")
        if vals:
            c["settlement"] = [r for r in c["settlement"] if r["node"] not in (keep, remove)] + [
                {"node": keep, "u": vals[0]["u"]}
            ]
        for r in c["nodal"]:
            if r["node"] == remove:
                r["node"] = keep
    a["mass_kg"] += b["mass_kg"]
    m["nodes"] = [n for n in m["nodes"] if n["id"] != remove]
    m = extended_model(m)
    return {
        "model": m,
        "before_sha256": before,
        "after_sha256": index_hash(m),
        "merged": {"kept": keep, "removed": remove, "snap_distance_m": dist},
        "scope": "Explicit merge; retained coordinates replace removed coordinates; preserve mass and reassign point actions, reject conflicts and duplicate connectivity",
    }


def reaction_group(
    model: "_sl_typing.Any", case: "_sl_typing.Any", nodes: "_sl_typing.Any", origin: "_sl_typing.Any"
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    from kernels.structures.schema import items, vector

    m = extended_model(model)
    ns = items(nodes, "reaction group", 2000, 1)
    require(all(isinstance(i, str) for i in ns) and len(ns) == len(set(ns)), "Distinct reaction node IDs required")
    X = {n["id"]: np.array(n["xyz"]) for n in m["nodes"]}
    require(set(ns) <= set(X), "Unknown group node")
    org = np.array(vector(origin, 3, "moment origin", -1e5, 1e5))
    r = solve_advanced(m)["results"]
    require(isinstance(case, str) and case in r, "Unknown case")
    data = {x["id"]: x for x in r[case]["nodal"]}
    F = np.zeros(3)
    M = np.zeros(3)
    for k in ns:
        a = np.array(data[k]["total_reaction"])
        F += a[:3]
        M += a[3:] + np.cross(X[k] - org, a[:3])
    return {
        "case": case,
        "nodes": ns,
        "origin_m": origin,
        "force_N": F.tolist(),
        "moment_Nm": M.tolist(),
        "scope": "Total rigid and elastic reaction about explicit moment origin",
    }
