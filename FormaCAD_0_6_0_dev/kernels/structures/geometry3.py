"""Previewable analytical topology editing; all results are new model objects."""

import typing as _sl_typing

import math
import numpy as np
from kernels.structures.schema import require, num, vector, ident, index_hash
from kernels.structures.advanced_frame import extended_model
from kernels.structures.engine import plain


def crossing_split(model: "_sl_typing.Any", tolerance: "float | int" = 1e-6, apply: "bool" = False) -> "_sl_typing.Any":
    m = extended_model(model)
    tol = num(tolerance, "tolerance", 1e-10, 0.001)
    require(type(apply) is bool, "Explicit apply flag required")
    require(len(m["members"]) <= 500, "Pair search bound")
    X = {n["id"]: np.array(n["xyz"]) for n in m["nodes"]}
    members = m["members"]
    cross = []
    splits = {}
    new = []
    for i, a in enumerate(members):
        p = X[a["i"]]
        v = X[a["j"]] - p
        for b in members[i + 1 :]:
            if {a["i"], a["j"]} & {b["i"], b["j"]}:
                continue
            q = X[b["i"]]
            w = X[b["j"]] - q
            M = np.column_stack([v, -w])
            if np.linalg.matrix_rank(M) < 2:
                continue
            t, s = np.linalg.lstsq(M, q - p, rcond=None)[0]
            if not (
                tol / np.linalg.norm(v) < t < 1 - tol / np.linalg.norm(v)
                and tol / np.linalg.norm(w) < s < 1 - tol / np.linalg.norm(w)
            ):
                continue
            P = p + t * v
            Q = q + s * w
            if np.linalg.norm(P - Q) > tol:
                continue
            xyz = (P + Q) / 2
            existing = [k for k, x in X.items() if np.linalg.norm(x - xyz) <= tol]
            if not existing:
                k = "XC" + str(len(new) + 1)
                require(k not in X, "Generated ID already exists")
                X[k] = xyz
                new.append({"id": k, "xyz": xyz.tolist(), "fix": [False] * 6})
            else:
                require(len(existing) == 1, "Ambiguous nearby nodes")
                k = existing[0]
            cross.append(
                {
                    "member_a": a["id"],
                    "member_b": b["id"],
                    "node": k,
                    "distance_m": np.linalg.norm(P - Q),
                    "fractions": [t, s],
                }
            )
            for e, f in ((a, t), (b, s)):
                splits.setdefault(e["id"], {})[k] = f
    if not apply:
        return plain({"crossings": cross, "added_nodes": new, "before_sha256": index_hash(m), "applied": False})
    # Restrict topology change to unchanged load semantics; uniform and thermal actions copied.
    out = []
    lineage = {}
    for b in members:
        if b["id"] not in splits:
            out.append(b)
            continue
        cuts = [(0, b["i"])] + sorted((t, k) for k, t in splits[b["id"]].items()) + [(1, b["j"])]
        ids = []
        require(not b["release"], "Split member with end releases requires explicit redesign")
        for j, ((a, i), (z, k)) in enumerate(zip(cuts, cuts[1:], strict=False)):
            require(z - a > 1e-8, "Coincident cut")
            name = b["id"] + ".S" + str(j + 1)
            ident(name, "child ID")
            ids.append(name)
            out.append({**b, "id": name, "i": i, "j": k})
        lineage[b["id"]] = ids
    for c in m["cases"]:
        for key in ("point", "line"):
            require(
                not any(v["member"] in lineage for v in c[key]),
                "Split varying/point loads require explicit remap",
            )
        for key in ("uniform", "thermal"):
            c[key] = [{**v, "member": k} for v in c[key] for k in lineage.get(v["member"], [v["member"]])]
    before = index_hash(extended_model(model))
    m["nodes"] += new
    m["members"] = out
    return plain(
        {
            "model": extended_model(m),
            "crossings": cross,
            "lineage": lineage,
            "before_sha256": before,
            "after_sha256": index_hash(extended_model(m)),
            "applied": True,
        }
    )


def snap_preview(model: "_sl_typing.Any", tolerance: "float | int" = 0.01) -> "_sl_typing.Any":
    m = extended_model(model)
    tol = num(tolerance, "tolerance", 1e-8, 0.1)
    require(len(m["nodes"]) * len(m["members"]) <= 1e6, "Search bound")
    X = {n["id"]: np.array(n["xyz"]) for n in m["nodes"]}
    r = []
    for b in m["members"]:
        p = X[b["i"]]
        v = X[b["j"]] - p
        for k, x in X.items():
            if k in (b["i"], b["j"]):
                continue
            t = (x - p) @ v / (v @ v)
            q = p + t * v
            d = np.linalg.norm(x - q)
            if 0 < t < 1 and d <= tol:
                r.append({"node": k, "member": b["id"], "target_xyz": q, "fraction": t, "distance_m": d})
    return plain(
        {
            "candidates": sorted(r, key=lambda x: x["distance_m"]),
            "model_sha256": index_hash(m),
            "scope": "Preview only; no connectivity changed",
        }
    )


def arc_polyline(
    center: "_sl_typing.Any",
    axis_x: "_sl_typing.Any",
    axis_y: "_sl_typing.Any",
    radius: "float | int",
    start_deg: "float | int",
    end_deg: "float | int",
    chord_error: "float | int",
) -> "_sl_typing.Any":
    C = np.array(vector(center, 3, "center"))
    u = np.array(vector(axis_x, 3, "x axis", -1, 1))
    v = np.array(vector(axis_y, 3, "y axis", -1, 1))
    require(
        abs(np.linalg.norm(u) - 1) < 1e-9 and abs(np.linalg.norm(v) - 1) < 1e-9 and abs(u @ v) < 1e-9,
        "Orthonormal workplane",
    )
    R = num(radius, "radius", 1e-8, 1e6)
    e = num(chord_error, "maximum sagitta", 1e-12, R * 0.99)
    a = num(start_deg, "start", -3600, 3600) * np.pi / 180
    b = num(end_deg, "end", -3600, 3600) * np.pi / 180
    require(0 < abs(b - a) <= 2 * np.pi + 1e-10, "Arc span")
    n = max(1, math.ceil(abs(b - a) / (2 * np.arccos(1 - e / R))))
    require(n <= 10000, "Segment bound")
    t = np.linspace(a, b, n + 1)
    P = C + R * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)
    return plain(
        {
            "points_m": P,
            "segments": n,
            "max_sagitta_m": R * (1 - np.cos(abs(b - a) / (2 * n))),
            "scope": "Circular arc only, equal angular segments, chord error bound",
        }
    )


def workplane(
    origin: "_sl_typing.Any",
    axis_x: "_sl_typing.Any",
    axis_y: "_sl_typing.Any",
    points: "_sl_typing.Any",
    inverse: "bool" = False,
) -> "_sl_typing.Any":
    O = np.array(vector(origin, 3, "origin"))
    x = np.array(vector(axis_x, 3, "x axis", -1, 1))
    y = np.array(vector(axis_y, 3, "y axis", -1, 1))
    require(
        abs(np.linalg.norm(x) - 1) < 1e-9 and abs(np.linalg.norm(y) - 1) < 1e-9 and abs(x @ y) < 1e-9,
        "Orthonormal axes",
    )
    R = np.column_stack((x, y, np.cross(x, y)))
    require(1 <= len(points) <= 10000 and type(inverse) is bool, "Point bound or inverse")
    P = np.array([vector(p, 3, "point") for p in points])
    Q = (P - O) @ R if inverse else P @ R.T + O
    return plain(
        {
            "points_m": Q,
            "rotation": R,
            "origin": O,
            "direction": "global_to_local" if inverse else "local_to_global",
        }
    )


def selection_metadata(
    model: "_sl_typing.Any",
    groups: "_sl_typing.Any",
    levels: "_sl_typing.Any" = None,
    grids: "_sl_typing.Any" = None,
    notes: "_sl_typing.Any" = None,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    node = {n["id"]: n for n in m["nodes"]}
    mem = {b["id"]: b for b in m["members"]}
    require(isinstance(groups, dict) and len(groups) <= 200, "Group count")
    for name, g in groups.items():
        ident(name, "selection ID")
        require(isinstance(g, dict) and set(g) <= {"nodes", "members"}, "Group fields")
        for key, universe in (("nodes", node), ("members", mem)):
            values = g.get(key, [])
            require(
                isinstance(values, list) and all(isinstance(v, str) for v in values),
                "Selection group IDs must be a list of strings",
            )
            require(
                len(values) == len(set(values)) and set(values) <= set(universe),
                "Unknown or duplicate group entity",
            )
    assigned = []
    if levels is not None:
        require(isinstance(levels, dict) and len(levels) <= 1000, "Level definitions")
        for name, z in levels.items():
            ident(name, "level ID")
            h = num(z, "level elevation")
            assigned.append(
                {
                    "id": name,
                    "elevation_m": h,
                    "nodes": [k for k, v in node.items() if abs(v["xyz"][2] - h) < 1e-6],
                }
            )
    if grids is not None:
        require(isinstance(grids, dict) and set(grids) <= {"x", "y", "z"}, "Grid axes")
        for _axis, values in grids.items():
            require(isinstance(values, dict) and len(values) <= 1000, "Grid values")
            for name, x in values.items():
                ident(name, "grid ID")
                num(x, "grid coordinate")
    require(notes is None or isinstance(notes, str) and len(notes) <= 20000, "Notes bound")
    return {
        "schema_version": 1,
        "model": m,
        "model_sha256": index_hash(m),
        "groups": groups,
        "levels": assigned,
        "grids": grids or {},
        "notes": notes or "",
    }
