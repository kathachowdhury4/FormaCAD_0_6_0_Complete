"""Strict bounded JSON model schema; SI units are mandatory."""

import typing as _sl_typing

import re
import math
import copy
import hashlib
import json
import numpy as np

MAX_NODES = 100
MAX_MEMBERS = 400
MAX_CASES = 20
DOFS = ("ux", "uy", "uz", "rx", "ry", "rz")


class ModelError(ValueError):
    pass


class RevisionConflict(ModelError):
    """An optimistic concurrency check failed; reload before retrying."""


def require(ok: object, msg: str) -> None:
    if not ok:
        raise ModelError(msg)


def obj(
    value: "_sl_typing.Any",
    keys: "_sl_typing.Any",
    required: "tuple[_sl_typing.Any, ...]" = (),
    name: "str" = "object",
) -> "_sl_typing.Any":
    require(isinstance(value, dict), f"{name} must be an object")
    require(not set(value) - set(keys), f"{name}: unknown fields {sorted(set(value) - set(keys))}")
    require(set(required) <= set(value), f"{name}: missing fields {sorted(set(required) - set(value))}")
    return value


def num(
    x: "_sl_typing.Any",
    label: "_sl_typing.Any",
    lo: "int | float" = -1e15,
    hi: "int | float" = 1e15,
    strict: "bool" = False,
) -> "float":
    require(type(x) in (int, float), f"{label} must be finite numeric")
    try:
        finite = math.isfinite(x)
    except OverflowError:
        finite = False
    require(finite, f"{label} must be finite numeric")
    require(lo < x <= hi if strict else lo <= x <= hi, f"{label} outside allowed range")
    return float(x)


def integer(
    x: "_sl_typing.Any", label: "_sl_typing.Any", lo: "_sl_typing.Any", hi: "_sl_typing.Any"
) -> "_sl_typing.Any":
    require(type(x) is int and lo <= x <= hi, f"{label} must be integer {lo} to {hi}")
    return x


def vector(
    x: "_sl_typing.Any",
    n: "_sl_typing.Any",
    label: "_sl_typing.Any",
    lo: "int | float" = -1e15,
    hi: "int | float" = 1e15,
) -> "list[_sl_typing.Any]":
    require(isinstance(x, list) and len(x) == n, f"{label} needs {n} values")
    return [num(y, label, lo, hi) for y in x]


def ident(x: object, label: str) -> str:
    require(
        isinstance(x, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,39}", x) is not None,
        f"{label}: invalid identifier",
    )
    return x


def string(x: object, label: str, maxlen: int = 100) -> str:
    require(
        isinstance(x, str) and 0 < len(x) <= maxlen and not any(ord(ch) < 32 for ch in x),
        f"{label}: invalid text",
    )
    return x


def items(
    x: "_sl_typing.Any", label: "_sl_typing.Any", n: "_sl_typing.Any", minlen: "int | float" = 0
) -> "_sl_typing.Any":
    require(isinstance(x, list) and minlen <= len(x) <= n, f"{label}: expected {minlen} to {n} records")
    return x


def indexed(rows: "_sl_typing.Any", label: "_sl_typing.Any") -> "_sl_typing.Any":
    result = {}
    for row in rows:
        require(isinstance(row, dict), f"{label}: expected record object")
        i = ident(row.get("id"), label)
        require(i not in result, f"{label}: duplicate ID {i}")
        result[i] = row
    return result


def index_hash(m: "_sl_typing.Any") -> "_sl_typing.Any":
    return hashlib.sha256(json.dumps(m, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate(
    model: "_sl_typing.Any",
    *,
    max_nodes: "_sl_typing.Any" = MAX_NODES,
    max_members: "_sl_typing.Any" = MAX_MEMBERS,
) -> "_sl_typing.Any":
    m = copy.deepcopy(model)
    obj(
        m,
        ("name", "units", "nodes", "materials", "sections", "members", "cases", "combinations"),
        ("name", "units", "nodes", "materials", "sections", "members", "cases"),
        "model",
    )
    string(m["name"], "model name")
    require(m["units"] == "SI", "units must be SI: m, N, Pa, kg, rad, K")
    nodes = items(m["nodes"], "nodes", max_nodes, 2)
    for n in nodes:
        obj(n, ("id", "xyz", "fix", "mass_kg"), ("id", "xyz"), "node")
        n["xyz"] = vector(n["xyz"], 3, "node xyz", -1e5, 1e5)
        fix = n.get("fix", [False] * 6)
        require(
            isinstance(fix, list) and len(fix) == 6 and all(type(b) is bool for b in fix),
            "node fix must contain six booleans",
        )
        n["fix"] = fix
        n["mass_kg"] = num(n.get("mass_kg", 0), "node mass", 0, 1e10)
    nd = indexed(nodes, "node")
    mats = items(m["materials"], "materials", 64, 1)
    for a in mats:
        obj(a, ("id", "E", "G", "rho", "alpha", "label"), ("id", "E", "G", "rho"), "material")
        a["E"] = num(a["E"], "E (Pa)", 1e4, 1e13)
        a["G"] = num(a["G"], "G (Pa)", 1e3, 1e13)
        require(-0.999 < a["E"] / (2 * a["G"]) - 1 < 0.5, "isotropic E/G ratio implies nonphysical Poisson ratio")
        a["rho"] = num(a["rho"], "density", 0, 1e5)
        a["alpha"] = num(a.get("alpha", 0), "thermal expansion", -1e-2, 1e-2)
        if "label" in a:
            string(a["label"], "material label")
    mt = indexed(mats, "material")
    secs = items(m["sections"], "sections", 64, 1)
    for s in secs:
        obj(
            s,
            ("id", "A", "Iy", "Iz", "J", "cy", "cz", "ky", "kz", "label"),
            ("id", "A", "Iy", "Iz", "J"),
            "section",
        )
        for key in ("A", "Iy", "Iz", "J"):
            s[key] = num(s[key], f"section {key}", 1e-15, 1e6, True)
        for key in ("cy", "cz"):
            if key in s:
                s[key] = num(s[key], key, 0, 100, True)
        require(("cy" in s) == ("cz" in s), "section extreme fibers require both cy and cz")
        if "label" in s:
            string(s["label"], "section label")
        for key in ("ky", "kz"):
            s[key] = num(s.get(key, 5 / 6), key, 0, 1, True)
    se = indexed(secs, "section")
    members = items(m["members"], "members", max_members, 1)
    linked = set()
    for b in members:
        obj(
            b,
            ("id", "i", "j", "material", "section", "kind", "ref"),
            ("id", "i", "j", "material", "section"),
            "member",
        )
        for k, lookup in (("i", nd), ("j", nd), ("material", mt), ("section", se)):
            ident(b[k], k)
            require(b[k] in lookup, f"member {b['id']}: unknown {k} {b[k]}")
        d = np.array(nd[b["j"]]["xyz"]) - nd[b["i"]]["xyz"]
        require(np.linalg.norm(d) > 1e-6, f"member {b['id']}: zero or near-zero length")
        b["kind"] = b.get("kind", "frame")
        require(b["kind"] in ("frame", "truss"), "member kind must be frame or truss")
        if "ref" in b:
            b["ref"] = vector(b["ref"], 3, "orientation reference", -1e6, 1e6)
            r = np.array(b["ref"])
            require(
                np.linalg.norm(r) > 1e-12
                and np.linalg.norm(np.cross(d, r)) / (np.linalg.norm(d) * np.linalg.norm(r)) > 1e-6,
                "member orientation reference parallel to axis",
            )
        linked.update([b["i"], b["j"]])
    mb = indexed(members, "member")
    require(set(nd) == linked, "isolated nodes are not permitted")
    cases = items(m["cases"], "cases", MAX_CASES, 1)
    for case in cases:
        obj(case, ("id", "nodal", "uniform", "thermal", "gravity"), ("id",), "case")
        for key, maxi in (
            ("nodal", max_nodes * 3),
            ("uniform", max_members * 2),
            ("thermal", max_members * 2),
        ):
            case[key] = items(case.get(key, []), key, maxi)
        case["gravity"] = vector(case.get("gravity", [0, 0, 0]), 3, "gravity m/s²", -100, 100)
        for l in case["nodal"]:
            obj(l, ("node", "f"), ("node", "f"), "nodal load")
            ident(l["node"], "load node")
            require(l["node"] in nd, "nodal load references unknown node")
            l["f"] = vector(l["f"], 6, "nodal loads", -1e12, 1e12)
        for l in case["uniform"]:
            obj(l, ("member", "q", "system"), ("member", "q"), "uniform load")
            ident(l["member"], "load member")
            require(l["member"] in mb, "uniform load references unknown member")
            require(
                mb[l["member"]]["kind"] == "frame",
                "distributed loads require frame members; apply truss loads at joints",
            )
            l["q"] = vector(l["q"], 3, "uniform N/m", -1e12, 1e12)
            l["system"] = l.get("system", "global")
            require(l["system"] in ("local", "global"), "load system invalid")
        for l in case["thermal"]:
            obj(l, ("member", "delta_k"), ("member", "delta_k"), "thermal load")
            ident(l["member"], "thermal member")
            require(l["member"] in mb, "thermal load references unknown member")
            l["delta_k"] = num(l["delta_k"], "temperature difference", -1000, 1000)
    cs = indexed(cases, "case")
    m["combinations"] = items(m.get("combinations", []), "combinations", 40)
    for co in m["combinations"]:
        obj(co, ("id", "factors"), ("id", "factors"), "combination")
        ident(co["id"], "combination")
        require(co["id"] not in cs, "combination ID overlaps case")
        require(
            isinstance(co["factors"], dict) and 1 <= len(co["factors"]) <= MAX_CASES,
            "combination factors required",
        )
        for k, v in co["factors"].items():
            require(k in cs, "combination references unknown base case")
            co["factors"][k] = num(v, "combination factor", -20, 20)
        require(any(co["factors"].values()), "combination must have nonzero factor")
    indexed(m["combinations"], "combination")
    return m


def rectangle(id: "_sl_typing.Any", b: "float | int", h: "float | int") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    """Solid rectangle, local y-width b, local z-depth h; approximate Saint-Venant torsion."""
    b = num(b, "width", 0, 100, True)
    h = num(h, "depth", 0, 100, True)
    a, c = max(b, h), min(b, h)
    return dict(
        id=id,
        A=b * h,
        Iy=b * h**3 / 12,
        Iz=h * b**3 / 12,
        J=a * c**3 * (1 / 3 - 0.21 * c / a * (1 - c**4 / (12 * a**4))),
        cy=b / 2,
        cz=h / 2,
    )
