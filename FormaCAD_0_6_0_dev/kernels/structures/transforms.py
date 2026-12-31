"""Original geometry transformation tools: proper and improper rigid transforms,
polar arrays, and extrusion-like frame generation. Preserve identity maps and
rotate polar vectors and axial vectors consistently."""

import typing as _sl_typing

import copy
import numpy as np
from scipy.spatial.transform import Rotation
from kernels.structures.schema import require, num, integer, vector, index_hash
from kernels.structures.advanced_frame import extended_model


def transformed_model(
    model: "_sl_typing.Any", matrix: "_sl_typing.Any", translation: "_sl_typing.Any"
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    R = np.array([vector(v, 3, "matrix", -1, 1) for v in matrix])
    require(R.shape == (3, 3) and np.allclose(R.T @ R, np.eye(3), atol=1e-9), "Orthogonal transform required")
    det = float(np.linalg.det(R))
    sgn = 1 if det > 0 else -1
    t = np.array(vector(translation, 3, "translation", -1e5, 1e5))
    X = {n["id"]: np.array(n["xyz"]) for n in m["nodes"]}

    def six(q: "_sl_typing.Any") -> "_sl_typing.Any":
        return np.r_[R @ np.array(q[:3]), sgn * R @ np.array(q[3:])].tolist()

    T = np.block([[R, np.zeros((3, 3))], [np.zeros((3, 3)), sgn * R]])
    for n in m["nodes"]:
        n["xyz"] = (R @ X[n["id"]] + t).tolist()
        for key in ("fix", "spring"):
            A = T @ np.diag(n[key]) @ T.T
            D = np.diag(A)
            require(
                np.max(abs(A - np.diag(D))) <= 1e-9 * max(1, np.max(abs(A))),
                "Transform creates non-axis-aligned support; use explicit constraint workflow",
            )
            n[key] = (D > 0.5).tolist() if key == "fix" else np.maximum(D, 0).tolist()
    for e in m["members"]:
        a, b = X[e["i"]], X[e["j"]]
        ex = b - a
        ex /= np.linalg.norm(ex)
        ref = np.array(e.get("ref", [0, 0, 1] if abs(ex[2]) < 0.99 else [1, 0, 0]))
        ey = np.cross(ref, ex)
        ey /= np.linalg.norm(ey)
        ez = np.cross(ex, ey)
        e["ref"] = (R @ ez).tolist()
    for c in m["cases"]:
        c["gravity"] = (R @ np.array(c["gravity"])).tolist()
        for r in c["nodal"]:
            r["f"] = six(r["f"])
        for r in c["settlement"]:
            r["u"] = six(r["u"])
        for key in ("uniform", "line"):
            for r in c[key]:
                for k in ("q",) if key == "uniform" else ("qa", "qb"):
                    r[k] = (
                        (R @ np.array(r[k])).tolist()
                        if r["system"] == "global"
                        else (np.array(r[k]) * [1, sgn, 1]).tolist()
                    )
        for r in c["point"]:
            r["f"] = six(r["f"]) if r["system"] == "global" else (np.array(r["f"]) * [1, sgn, 1, sgn, 1, sgn]).tolist()
    return {
        "model": extended_model(m),
        "determinant": sgn,
        "before_sha256": index_hash(extended_model(model)),
        "after_sha256": index_hash(extended_model(m)),
        "scope": "Rigid world transform with global polar/axial vector handling and local sign adjustment; diagonal support representation must remain valid",
    }


def polar_array(
    model: "_sl_typing.Any",
    origin: "_sl_typing.Any",
    axis: "_sl_typing.Any",
    count: "int",
    increment_degrees: "float | int",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    O = np.array(vector(origin, 3, "axis origin"))
    a = np.array(vector(axis, 3, "axis", -1, 1))
    require(abs(np.linalg.norm(a) - 1) < 1e-9, "Unit direction")
    n = integer(count, "array count", 2, 50)
    theta = num(increment_degrees, "angle", -360, 360)
    require(abs(theta) > 1e-8, "Zero increment")
    require(len(m["nodes"]) * n <= 2000 and len(m["members"]) * n <= 4000, "Array bound")
    base = copy.deepcopy(m)
    lineage = []
    for j in range(1, n):
        T = Rotation.from_rotvec(a * theta * j * np.pi / 180).as_matrix()
        q = transformed_model(base, T.tolist(), (O - T @ O).tolist())["model"]
        ns = {v["id"]: v["id"] + ".A" + str(j) for v in q["nodes"]}
        ms = {v["id"]: v["id"] + ".A" + str(j) for v in q["members"]}
        from kernels.structures.geometry_plus import renumber

        q = renumber(q, ns, ms)["model"]
        m["nodes"] += q["nodes"]
        m["members"] += q["members"]
        for c, r in zip(m["cases"], q["cases"], strict=False):
            require(np.allclose(r["gravity"], c["gravity"]), "Array rotates gravity; separate cases required")
            for key in ("nodal", "uniform", "thermal", "line", "point", "settlement"):
                c[key] += r[key]
        lineage.append({"instance": j, "nodes": ns, "members": ms})
    return {
        "model": extended_model(m),
        "lineage": lineage,
        "scope": "Replicated independent topology and load assignments; no automatic welding/merge at coincident points",
    }


def extrude_frame(
    model: "_sl_typing.Any",
    selected_members: "_sl_typing.Any",
    direction: "_sl_typing.Any",
    steps: "int",
    connector_section: "_sl_typing.Any",
    connector_material: "_sl_typing.Any",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    v = np.array(vector(direction, 3, "step vector", -1e5, 1e5))
    require(np.linalg.norm(v) > 1e-8, "Extrusion step must be nonzero")
    n = integer(steps, "steps", 1, 40)
    require(
        connector_section in {r["id"] for r in m["sections"]}
        and connector_material in {r["id"] for r in m["materials"]},
        "Unknown connector property",
    )
    sel = set(selected_members)
    B = [r for r in m["members"] if r["id"] in sel]
    require(len(B) == len(sel) > 0, "Unknown/duplicate selected member")
    ids = list(dict.fromkeys(x for b in B for x in (b["i"], b["j"])))
    nd = {r["id"]: r for r in m["nodes"]}
    lineage = []
    previous = {k: k for k in ids}
    for j in range(1, n + 1):
        ns = {k: k + ".X" + str(j) for k in ids}
        for k, name in ns.items():
            m["nodes"].append(
                {
                    "id": name,
                    "xyz": (np.array(nd[k]["xyz"]) + j * v).tolist(),
                    "fix": [False] * 6,
                    "spring": [0] * 6,
                    "mass_kg": 0,
                }
            )
        for b in B:
            m["members"].append({**b, "id": b["id"] + ".X" + str(j), "i": ns[b["i"]], "j": ns[b["j"]]})
        for i, k in enumerate(sorted(ids)):
            m["members"].append(
                {
                    "id": f"CONNECT.X{j}.{i}",
                    "i": previous[k],
                    "j": ns[k],
                    "section": connector_section,
                    "material": connector_material,
                    "kind": "frame",
                }
            )
        lineage.append(ns)
        previous = ns
    return {
        "model": extended_model(m),
        "node_lineage": lineage,
        "scope": "Selected frame curves extruded with straight connectors, new nodes unrestrained and no new assigned explicit loads; gravity acts on new mass",
    }
