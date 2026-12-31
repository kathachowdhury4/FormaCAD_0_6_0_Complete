"""Loss-aware topology edits and nonprismatic geometry, original code."""

import typing as _sl_typing

import copy
import csv
import io
import numpy as np
from kernels.structures.advanced_frame import extended_model
from kernels.structures.schema import require, num, ident, index_hash, vector
from kernels.structures.engine import plain


def subdivide_advanced(
    model: "_sl_typing.Any",
    member: "_sl_typing.Any",
    fractions: "_sl_typing.Any",
    section_stations: "_sl_typing.Any" = None,
) -> "_sl_typing.Any":
    m = extended_model(model)
    before = index_hash(m)
    require(isinstance(fractions, list) and 1 <= len(fractions) <= 60, "Subdivision limit")
    t = np.r_[0, vector(fractions, len(fractions), "fractions", 0, 1), 1]
    require(np.all(np.diff(t) > 1e-7), "Strictly increasing interior fractions required")
    idx = next((i for i, b in enumerate(m["members"]) if b["id"] == member), None)
    require(idx is not None, "Unknown member")
    old = m["members"][idx]
    nodes = {n["id"]: n for n in m["nodes"]}
    ids = set(nodes) | {b["id"] for b in m["members"]} | {b["id"] for b in m["sections"]}
    a = np.array(nodes[old["i"]]["xyz"])
    b = np.array(nodes[old["j"]]["xyz"])

    def allocate(prefix: "_sl_typing.Any") -> "_sl_typing.Any":
        j = 1
        while prefix + str(j) in ids:
            j += 1
        k = prefix + str(j)
        ids.add(k)
        return k

    chain = [old["i"]]
    for f in t[1:-1]:
        name = allocate("DIVN")
        m["nodes"].append({"id": name, "xyz": (a + (b - a) * f).tolist()})
        chain.append(name)
    chain.append(old["j"])
    segments = []
    if section_stations is not None:
        require(isinstance(section_stations, list) and 2 <= len(section_stations) <= 64, "Section station count")
        st = np.array([num(r["t"], "property station", 0, 1) for r in section_stations])
        require(st[0] == 0 and st[-1] == 1 and np.all(np.diff(st) > 0), "Section stations must span member")
        props = ["A", "Iy", "Iz", "J", "cy", "cz", "ky", "kz"]
        provided = [k for k in props if all(k in r for r in section_stations)]
        require(
            set(props[:4]) <= set(provided) and ("cy" in provided) == ("cz" in provided),
            "Required section properties absent",
        )
        require(len(m["sections"]) + len(t) - 1 <= 64, "Section count exceeds project limit")
    for j, (p, q) in enumerate(zip(t, t[1:], strict=False)):
        e = copy.deepcopy(old)
        e.update(id=allocate("DIVM"), i=chain[j], j=chain[j + 1])
        e["release"] = [d for d in old["release"] if (j == 0 and d < 6) or (j == len(t) - 2 and d >= 6)]
        if section_stations is not None:
            sec = {"id": allocate("DIVS")}
            for k in provided:
                sec[k] = float(np.interp((p + q) / 2, st, [num(r[k], k, 1e-15, 1e6) for r in section_stations]))
            m["sections"].append(sec)
            e["section"] = sec["id"]
        segments.append(e)
    m["members"][idx : idx + 1] = segments
    for case in m["cases"]:
        for k in ("uniform", "thermal"):
            case[k] = [
                v
                for r in case[k]
                for v in ([{**r, "member": s["id"]} for s in segments] if r["member"] == member else [r])
            ]
        line = []
        for r in case["line"]:
            if r["member"] != member:
                line.append(r)
                continue
            a0, b0 = r["a"], r["b"]
            qa = np.array(r["qa"])
            qb = np.array(r["qb"])
            for j, (p, q) in enumerate(zip(t, t[1:], strict=False)):
                x = max(a0, p)
                y = min(b0, q)
                if y - x <= 1e-8:
                    continue
                load = lambda u, *, a0=a0, b0=b0, qa=qa, qb=qb: (qa + (qb - qa) * (u - a0) / (b0 - a0)).tolist()
                line.append(
                    {
                        **r,
                        "member": segments[j]["id"],
                        "a": float((x - p) / (q - p)),
                        "b": float((y - p) / (q - p)),
                        "qa": load(x),
                        "qb": load(y),
                    }
                )
        case["line"] = line
        for r in case["point"]:
            if r["member"] == member:
                j = min(len(segments) - 1, int(np.searchsorted(t, r["t"], side="right") - 1))
                r["member"] = segments[j]["id"]
                r["t"] = float((r["t"] - t[j]) / (t[j + 1] - t[j]))
    m = extended_model(m)
    return plain(
        {
            "model": m,
            "before_sha256": before,
            "after_sha256": index_hash(m),
            "lineage": {
                "parent": member,
                "children": [e["id"] for e in segments],
                "new_nodes": chain[1:-1],
                "fractions": t,
            },
            "scope": "Collinear subdivision, original end releases retained, point and varying loads remapped. Optional midpoint section property interpolation approximates nonprismatic geometry.",
        }
    )


def section_catalog_import(
    csv_text: "_sl_typing.Any", country: "_sl_typing.Any" = None, source: "_sl_typing.Any" = None
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    require(isinstance(csv_text, str) and len(csv_text) <= 4_000_000, "CSV size limit")
    require(isinstance(source, str) and 1 <= len(source) <= 300, "Source provenance required")
    reader = csv.DictReader(io.StringIO(csv_text))
    fields = {"id", "country", "A", "Iy", "Iz", "J", "cy", "cz"}
    require(
        reader.fieldnames is not None and fields <= set(reader.fieldnames),
        "CSV requires id,country,A,Iy,Iz,J,cy,cz; SI units",
    )
    out = []
    seen = set()
    for i, r in enumerate(reader):
        require(i < 10000, "Section catalogue row limit")
        if country is not None and r["country"] != country:
            continue
        id = ident(r["id"], "section ID")
        require(id not in seen, "Duplicate section identifier")
        seen.add(id)
        props = {k: num(float(r[k]), k, 1e-15, 1e6) for k in fields - {"id", "country"}}
        out.append({"section": {"id": id, **props}, "country": r["country"], "source": source})
    return {
        "records": out,
        "count": len(out),
        "scope": "User-provided SI geometric data and provenance; no licensed shape tables or resistance verification.",
    }
