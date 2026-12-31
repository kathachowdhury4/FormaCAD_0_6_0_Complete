"""Independent conservative IFC physical axis reading.
Only straight/polyline IFC4 Axis representations and rigid placements.
No solids tessellation, structural load exchange, or schema conformance claim."""

import typing as _sl_typing

import re
import numpy as np
from kernels.structures.schema import require, num
from kernels.structures.advanced_frame import extended_model
from kernels.structures.engine import plain

TOKEN = re.compile(
    r"\s*(?:(#[0-9]+)|('(?:[^']|'')*')|([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)|([A-Za-z_][A-Za-z_0-9]*|\.[A-Za-z]+\.|[$*])|([(),]))"
)


def _fields(s: "_sl_typing.Any") -> "_sl_typing.Any":
    pos = 0
    tokens = []
    while pos < len(s):
        if not s[pos:].strip():
            break
        m = TOKEN.match(s, pos)
        require(m is not None, "Unsupported STEP token")
        tokens.append(next(x for x in m.groups() if x is not None))
        pos = m.end()
    i = 0

    def value(depth: "int | float" = 0) -> "_sl_typing.Any":
        nonlocal i
        require(depth <= 25 and i < len(tokens), "STEP nesting or missing value")
        t = tokens[i]
        i += 1
        if t == "(":
            out = []
            if i < len(tokens) and tokens[i] == ")":
                i += 1
                return out
            while True:
                out.append(value(depth + 1))
                require(i < len(tokens), "Missing STEP delimiter")
                delim = tokens[i]
                i += 1
                if delim == ")":
                    return out
                require(delim == ",", "Invalid STEP delimiter")
        if t.startswith("'"):
            return t[1:-1].replace("''", "'")
        if t.startswith("#"):
            return ("ref", int(t[1:]))
        if t in ("$", "*"):
            return None
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?", t):
            return float(t)
        if i < len(tokens) and tokens[i] == "(":
            return ("typed", t, value(depth + 1))
        return t

    # wrap full record field list
    out = value()
    require(i == len(tokens), "Trailing STEP tokens")
    return out


def _records(data: "_sl_typing.Any") -> "_sl_typing.Any":
    require(isinstance(data, str) and len(data) <= 12_000_000, "IFC text size limit")
    # Strip comments without corrupting quoted strings; split statements on unquoted semicolon.
    records = {}
    i = 0
    quoted = False
    buf = []
    statements = []
    while i < len(data):
        c = data[i]
        if not quoted and data[i : i + 2] == "/*":
            j = data.find("*/", i + 2)
            require(j >= 0, "Unclosed STEP comment")
            i = j + 2
            continue
        if c == "'":
            if quoted and data[i : i + 2] == "''":
                buf.extend("''")
                i += 2
                continue
            quoted = not quoted
        if c == ";" and not quoted:
            statements.append("".join(buf).strip())
            buf = []
        else:
            buf.append(c)
        i += 1
    require(not quoted, "Unclosed STEP string")
    require(len(statements) <= 200000, "STEP record limit")
    for s in statements:
        m = re.fullmatch(r"#(\d+)\s*=\s*(IFC[A-Z0-9_]+)\s*(\(.*\))", s, re.S | re.I)
        if m:
            k = int(m[1])
            require(k not in records, "Duplicate STEP identifier")
            records[k] = (m[2].upper(), m[3])
    return records


def ifc_physical_axes(
    ifc_text: "_sl_typing.Any",
    scale_to_m: "float | int",
    material: "_sl_typing.Any",
    section: "_sl_typing.Any",
    tolerance: "float | int" = 1e-6,
) -> "_sl_typing.Any":
    scale = num(scale_to_m, "explicit IFC coordinate scale", 1e-9, 1e6)
    tol = num(tolerance, "merge tolerance", 1e-9, 0.01)
    R = _records(ifc_text)
    require(R, "IFC entity records missing")
    cache = {}

    def get(ref: "_sl_typing.Any", kind: "_sl_typing.Any" = None) -> "tuple[_sl_typing.Any, ...]":
        require(
            isinstance(ref, tuple) and len(ref) == 2 and ref[0] == "ref" and ref[1] in R,
            "Invalid STEP reference",
        )
        k = ref[1]
        typ, s = R[k]
        require(kind is None or typ == kind, "Expected " + str(kind) + " but found " + typ)
        if k not in cache:
            cache[k] = _fields(s)
        return typ, cache[k]

    def vec(ref: "_sl_typing.Any", kind: "_sl_typing.Any") -> "_sl_typing.Any":
        v = np.array(get(ref, kind)[1][0], float)
        require(v.shape in ((2,), (3,)) and np.isfinite(v).all(), "IFC coordinate dimensionality")
        return np.r_[v, 0.0] if len(v) == 2 else v

    def unit(v: "_sl_typing.Any") -> "_sl_typing.Any":
        n = np.linalg.norm(v)
        require(n > 1e-12, "Degenerate placement axis")
        return v / n

    def axis(ref: "_sl_typing.Any") -> "_sl_typing.Any":
        typ, f = get(ref)
        require(typ == "IFCAXIS2PLACEMENT3D", "Only 3D placements supported")
        z = unit(vec(f[1], "IFCDIRECTION")) if len(f) > 1 and f[1] else np.array([0, 0, 1.0])
        x = vec(f[2], "IFCDIRECTION") if len(f) > 2 and f[2] else np.array([1.0, 0, 0])
        x = unit(x - z * (x @ z))
        y = np.cross(z, x)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([x, y, z])
        T[:3, 3] = vec(f[0], "IFCCARTESIANPOINT")
        return T

    def placement(ref: "_sl_typing.Any", seen: "_sl_typing.Any" = None) -> "_sl_typing.Any":
        if ref is None:
            return np.eye(4)
        seen = set() if seen is None else seen
        require(ref not in seen and len(seen) < 40, "Placement cycle or depth")
        seen.add(ref)
        _, f = get(ref, "IFCLOCALPLACEMENT")
        return placement(f[0], seen) @ axis(f[1])

    def points(ref: "_sl_typing.Any") -> "list[_sl_typing.Any]":
        typ, f = get(ref)
        if typ == "IFCPOLYLINE":
            return [vec(p, "IFCCARTESIANPOINT") for p in f[0]]
        if typ == "IFCINDEXEDPOLYCURVE":
            typ2, pts = get(f[0])
            require(typ2 in ("IFCCARTESIANPOINTLIST3D", "IFCCARTESIANPOINTLIST2D"), "Unsupported point list")
            P = np.array(pts[0], float)
            require(P.ndim == 2 and P.shape[1] in (2, 3), "Invalid point list")
            P = np.c_[P, np.zeros(len(P))] if P.shape[1] == 2 else P
            if len(f) > 1 and f[1] is not None:
                raise ValueError("Indexed curve segments not supported; export explicit polylines")
            return list(P)
        raise ValueError("Unsupported Axis geometric item " + typ)

    nodes = []
    members = []
    lineage = []
    omitted = []
    buckets = {}

    def node(x: "_sl_typing.Any") -> "_sl_typing.Any":
        index = tuple(np.floor(x / tol).astype(np.int64))
        from itertools import product

        for d in product((-1, 0, 1), repeat=3):
            for k in buckets.get(tuple(index[i] + d[i] for i in range(3)), []):
                if np.linalg.norm(x - np.array(nodes[k]["xyz"])) <= tol:
                    return nodes[k]["id"]
        name = "IFCN" + str(len(nodes) + 1)
        buckets.setdefault(index, []).append(len(nodes))
        nodes.append({"id": name, "xyz": x.tolist()})
        return name

    allowed = ("IFCBEAM", "IFCCOLUMN", "IFCMEMBER", "IFCPILE")
    for id, (typ, _) in R.items():
        if typ not in allowed:
            continue
        require(len(lineage) + len(omitted) < 5000, "Physical member limit")
        try:
            f = get(("ref", id))[1]
            require(len(f) > 6 and f[6] is not None, "No product representation")
            T = placement(f[5])
            _, pd = get(f[6], "IFCPRODUCTDEFINITIONSHAPE")
            curves = []
            for rep in pd[2]:
                _, sr = get(rep, "IFCSHAPEREPRESENTATION")
                if str(sr[1]).lower() == "axis":
                    for item in sr[3]:
                        curves.append(points(item))
            require(curves, "No explicit Axis representation")
            pending = []
            for p in curves:
                require(2 <= len(p) <= 1000, "Axis point count")
                X = np.array([(T @ np.r_[x, 1])[:3] * scale for x in p])
                require(np.isfinite(X).all() and np.max(abs(X)) <= 1e5, "Coordinates outside model bounds")
                for a, b in zip(X, X[1:], strict=False):
                    require(np.linalg.norm(a - b) > max(1e-6, 2 * tol), "Degenerate axis segment")
                    pending.append((a, b))
            require(len(members) + len(pending) <= 4000, "Analytical member limit")
        except (ValueError, IndexError, TypeError, KeyError) as ex:
            omitted.append({"step_id": id, "type": typ, "reason": str(ex)[:200]})
            continue
        mids = []
        for a, b in pending:
            i = node(a)
            j = node(b)
            name = "IFCM" + str(len(members) + 1)
            members.append({"id": name, "i": i, "j": j, "material": material["id"], "section": section["id"]})
            mids.append(name)
        lineage.append({"step_id": id, "guid": f[0], "name": f[2], "members": mids})
    require(members, "No supported explicit member axes")
    model = extended_model(
        {
            "name": "IFC physical axes",
            "units": "SI",
            "nodes": nodes,
            "members": members,
            "materials": [material],
            "sections": [section],
            "cases": [{"id": "EMPTY"}],
        }
    )
    return plain(
        {
            "model": model,
            "source_mapping": lineage,
            "omitted_elements": omitted,
            "semantic_loss": [
                "No supports, load cases, releases, material/profile mapping, offsets or solid geometry imported.",
                "Connectivity based on point merge tolerance; engineer must review.",
            ],
            "scope": "Limited IFC physical axis reader, explicit coordinate conversion and default material/section. Imported model is unrestrained until supports assigned.",
        }
    )
