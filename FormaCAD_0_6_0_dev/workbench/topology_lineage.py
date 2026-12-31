"""Coincident planar face and linear edge lineage between B-rep revisions.

Geometry overlap is a conservative advisory, not a persistent feature-history
oracle. Only fully covered one-to-one entities receive a retained token.
"""

from __future__ import annotations
import numpy as np
from .core import require, number, digest, InputError
from .cad import build


def _record(entity, kind, i):
    box = entity.BoundingBox()
    measure = entity.Area() if kind == "face" else entity.Length()
    data = {
        "kind": kind,
        "geometry": entity.geomType(),
        "measure": measure,
        "center": entity.Center().toTuple(),
        "bounds": [box.xmin, box.ymin, box.zmin, box.xmax, box.ymax, box.zmax],
    }
    return {"index": i, "signature": digest(data), **data}


def coincident_lineage(before, after, relative_tolerance=1e-6, absolute_tolerance=1e-6):
    rel = number(relative_tolerance, "relative overlap tolerance", 1e-9, 0.01)
    abs_tol = number(absolute_tolerance, "absolute area/length tolerance", 1e-10, 0.1)
    a = build(before["features"], before.get("parameters"))[0]
    b = build(after["features"], after.get("parameters"))[0]
    out = {}
    for kind, X, Y in (("face", a.Faces(), b.Faces()), ("edge", a.Edges(), b.Edges())):
        require(len(X) * len(Y) <= 20000, "Topology overlap budget")
        old = [_record(x, kind, i) for i, x in enumerate(X)]
        new = [_record(y, kind, j) for j, y in enumerate(Y)]
        supported = "PLANE" if kind == "face" else "LINE"
        matches = []
        children = {i: [] for i in range(len(X))}
        parents = {j: [] for j in range(len(Y))}
        for i, x in enumerate(X):
            if old[i]["geometry"] != supported:
                continue
            for j, y in enumerate(Y):
                if new[j]["geometry"] != supported:
                    continue
                lo = np.maximum(old[i]["bounds"][:3], new[j]["bounds"][:3])
                hi = np.minimum(old[i]["bounds"][3:], new[j]["bounds"][3:])
                if np.any(lo > hi + 1e-7):
                    continue
                if kind == "face" and np.dot(x.normalAt().toTuple(), y.normalAt().toTuple()) < 1 - 1e-8:
                    continue
                try:
                    common = x.intersect(y)
                    amount = float(
                        sum(f.Area() for f in common.Faces())
                        if kind == "face"
                        else sum(e.Length() for e in common.Edges())
                    )
                except Exception as exc:
                    raise InputError("Topology overlap kernel failure") from exc
                if amount <= abs_tol:
                    continue
                children[i].append((j, amount))
                parents[j].append((i, amount))
                matches.append(
                    {
                        "before_index": i,
                        "after_index": j,
                        "overlap": amount,
                        "before_fraction": amount / old[i]["measure"],
                        "after_fraction": amount / new[j]["measure"],
                    }
                )

        def status(rows, entities, opposite):
            result = []
            for i, r in enumerate(entities):
                links = rows[i]
                measure = r["measure"]
                covered = sum(v for _, v in links)
                tol = max(abs_tol, rel * measure)
                if r["geometry"] != supported:
                    state = "unsupported_geometry"
                elif not links:
                    state = "no_coincident_overlap"
                elif covered > measure + tol:
                    state = "overlap_ambiguous"
                elif len(links) > 1:
                    state = "multiple_overlap_full" if abs(covered - measure) <= tol else "multiple_overlap_partial"
                elif len(opposite[links[0][0]]) > 1:
                    state = "part_of_multiple_overlap"
                else:
                    state = "one_to_one_full" if abs(covered - measure) <= tol else "one_to_one_partial"
                result.append(
                    {"index": i, "signature": r["signature"], "measure": measure, "covered": covered, "state": state}
                )
            return result

        before_rows = status(children, old, parents)
        after_rows = status(parents, new, children)
        retained = []
        for i, row in enumerate(before_rows):
            if row["state"] != "one_to_one_full":
                continue
            j = children[i][0][0]
            if after_rows[j]["state"] != "one_to_one_full":
                continue
            if sum(r["signature"] == row["signature"] for r in old) != 1:
                continue
            if sum(r["signature"] == new[j]["signature"] for r in new) != 1:
                continue
            retained.append({"before_index": i, "after_index": j, "retained_advisory_token": row["signature"]})
        out[kind + "s"] = {"before": before_rows, "after": after_rows, "overlaps": matches, "retained": retained}
    return {
        **out,
        "before_sha256": digest(before),
        "after_sha256": digest(after),
        "scope": "coincident oriented planar faces and straight edges only; identity is advisory, no moved/curved feature or arbitrary design intent tracking",
        "release_authorized": False,
    }
