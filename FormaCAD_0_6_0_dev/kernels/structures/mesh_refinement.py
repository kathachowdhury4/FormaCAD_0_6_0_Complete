"""Conforming adaptive triangular refinement with shared-edge node reuse.
Marked-element red refinement plus green closure on adjacent edges; no hanging
nodes. Explicit interpolation of nodal fields and persistent lineage."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, vector, items, indexed, ident
from kernels.structures.engine import plain


def refine_triangles(
    nodes: "_sl_typing.Any",
    triangles: "_sl_typing.Any",
    marked: "_sl_typing.Any",
    fields: "_sl_typing.Any" = None,
) -> "_sl_typing.Any":
    nd = indexed(items(nodes, "nodes", 10000, 3), "node")
    X = {k: np.array(vector(v["xyz"], 2, "xy", -1e5, 1e5)) for k, v in nd.items()}
    es = indexed(items(triangles, "triangles", 20000, 1), "triangle")
    require(isinstance(marked, list) and set(marked) <= set(es), "Unknown marked triangle")
    marked = set(marked)
    F = {}
    if fields is not None:
        require(isinstance(fields, dict) and set(fields) == set(nd), "Field must cover every node")
        d = len(next(iter(fields.values())))
        require(1 <= d <= 12, "Field dimensions")
        F = {k: np.array(vector(v, d, "field")) for k, v in fields.items()}

    def edge(a: "_sl_typing.Any", b: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        return tuple(sorted((a, b)))

    edges = {}
    split = set()
    for id, r in es.items():
        a = r["nodes"]
        require(len(a) == 3 and len(set(a)) == 3 and set(a) <= set(nd), "Connectivity")
        v, w = X[a[1]] - X[a[0]], X[a[2]] - X[a[0]]
        require(v[0] * w[1] - v[1] * w[0] > 1e-14, "Triangle must be CCW and nondegenerate")
        for k in range(3):
            e = edge(a[k], a[(k + 1) % 3])
            edges.setdefault(e, []).append(id)
            if id in marked:
                split.add(e)
    require(all(len(v) <= 2 for v in edges.values()), "Nonmanifold edge")
    new = []
    mid = {}
    for i, (a, b) in enumerate(sorted(split)):
        k = "REF." + str(i + 1)
        require(k not in X, "Generated ID collision")
        X[k] = (X[a] + X[b]) / 2
        mid[(a, b)] = k
        new.append({"id": k, "xyz": X[k].tolist()})
        if F:
            F[k] = (F[a] + F[b]) / 2
    result = []
    lineage = {}
    for id, r in es.items():
        a, b, c = r["nodes"]
        m = mid.get(edge(a, b))
        n = mid.get(edge(b, c))
        o = mid.get(edge(c, a))
        k = sum(x is not None for x in (m, n, o))
        if k == 0:
            result.append(r)
            lineage[id] = [id]
            continue
        if k == 1:
            if m:
                tri = [[a, m, c], [m, b, c]]
            elif n:
                tri = [[b, n, a], [n, c, a]]
            else:
                tri = [[c, o, b], [o, a, b]]
        elif k == 2:
            if not o:
                tri = [[b, n, m], [a, m, n], [a, n, c]]
            elif not m:
                tri = [[c, o, n], [b, n, o], [b, o, a]]
            else:
                tri = [[a, m, o], [c, o, m], [c, m, b]]
        else:
            tri = [[a, m, o], [b, n, m], [c, o, n], [m, n, o]]
        lineage[id] = []
        for j, T in enumerate(tri):
            k = id + ".R" + str(j + 1)
            ident(k, "child ID")
            lineage[id].append(k)
            result.append({**r, "id": k, "nodes": T})
    require(len({r["id"] for r in result}) == len(result), "Refinement ID collision")
    return plain(
        {
            "nodes": nodes + new,
            "triangles": result,
            "fields": F if fields is not None else None,
            "parent_children": lineage,
            "split_edges": [{"edge": e, "midpoint": k} for e, k in mid.items()],
            "scope": "Conforming 2D triangular red/green topology refinement. Loads, boundary conditions and error estimators need explicit caller remapping.",
        }
    )
