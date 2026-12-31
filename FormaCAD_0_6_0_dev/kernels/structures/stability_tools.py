"""Geometric imperfection mapping, postprocessing and load/result envelopes."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, vector, index_hash
from kernels.structures.advanced_frame import extended_model, solve_advanced
from kernels.structures.engine import plain


def imperfection(model: "_sl_typing.Any", shape: "_sl_typing.Any", amplitude: "float | int") -> "_sl_typing.Any":
    m = extended_model(model)
    a = num(amplitude, "peak translation amplitude", 0, 10)
    require(len(shape) == len(m["nodes"]), "Shape node count")
    V = np.array([vector(x, 6, "normalized shape", -1e12, 1e12)[:3] for x in shape])
    peak = np.max(np.linalg.norm(V, axis=1))
    require(peak > 0, "Zero shape")
    old = index_hash(m)
    V *= a / peak
    for n, v in zip(m["nodes"], V, strict=False):
        require(
            all(abs(d) < 1e-10 or not f for d, f in zip(v, n["fix"][:3], strict=False)),
            "Imperfection moves restrained translation",
        )
        n["xyz"] = (np.array(n["xyz"]) + v).tolist()
    return plain(
        {
            "model": extended_model(m),
            "nominal_sha256": old,
            "imperfect_sha256": index_hash(extended_model(m)),
            "perturbations_m": V,
            "scope": "Geometry perturbation of explicit shape only; load directions and section reference retained",
        }
    )


def action_envelopes(model: "_sl_typing.Any", cases: "_sl_typing.Any") -> "_sl_typing.Any":
    m = extended_model(model)
    r = solve_advanced(m)["results"]
    require(isinstance(cases, list) and cases and len(set(cases)) == len(cases) and set(cases) <= set(r), "Cases")
    out = []
    for j, b in enumerate(m["members"]):
        V = np.array([r[c]["members"][j]["local_end_actions"] for c in cases])
        rows = []
        for k in range(12):
            lo = int(np.argmin(V[:, k]))
            hi = int(np.argmax(V[:, k]))
            rows.append(
                {
                    "component": k,
                    "minimum": {"case": cases[lo], "value": V[lo, k], "simultaneous": V[lo]},
                    "maximum": {"case": cases[hi], "value": V[hi, k], "simultaneous": V[hi]},
                }
            )
        out.append({"id": b["id"], "component_extrema": rows})
    return plain(
        {
            "members": out,
            "scope": "End action envelopes, each extremum retains all simultaneous components of the governing case; no interior extrema",
        }
    )


def compare_results(before: "_sl_typing.Any", after: "_sl_typing.Any", case: "_sl_typing.Any") -> "_sl_typing.Any":
    a, b = extended_model(before), extended_model(after)
    r = solve_advanced(a)["results"]
    s = solve_advanced(b)["results"]
    require(case in r and case in s, "Case not common")
    x = {v["id"]: v for v in r[case]["nodal"]}
    y = {v["id"]: v for v in s[case]["nodal"]}
    m = {v["id"]: v for v in r[case]["members"]}
    n = {v["id"]: v for v in s[case]["members"]}
    am = {v["id"]: v for v in a["members"]}
    bm = {v["id"]: v for v in b["members"]}
    nodes = [
        {
            "id": k,
            "delta_displacement": np.array(y[k]["displacement"]) - x[k]["displacement"],
            "delta_reaction": np.array(y[k]["total_reaction"]) - x[k]["total_reaction"],
        }
        for k in sorted(set(x) & set(y))
    ]
    members = []
    for k in sorted(set(m) & set(n)):
        # Local action signs invalid under reversed endpoint ID or changed reference.
        if any(am[k].get(f) != bm[k].get(f) for f in ("i", "j", "ref")):
            members.append({"id": k, "status": "local coordinate mapping changed"})
            continue
        members.append(
            {"id": k, "delta_local_actions": np.array(n[k]["local_end_actions"]) - m[k]["local_end_actions"]}
        )
    return plain(
        {
            "before_sha256": index_hash(a),
            "after_sha256": index_hash(b),
            "nodes": nodes,
            "members": members,
            "new_nodes": sorted(set(y) - set(x)),
            "removed_nodes": sorted(set(x) - set(y)),
            "scope": "Matched persistent IDs. Local direction change from geometry may affect physical comparability; no automatic vector transform.",
        }
    )
