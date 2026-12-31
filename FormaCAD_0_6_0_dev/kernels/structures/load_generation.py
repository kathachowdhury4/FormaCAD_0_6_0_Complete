"""Explicit structural action generators. All environmental values, combinations
and jurisdiction metadata are supplied by the caller. No embedded design code."""

import typing as _sl_typing

import copy
import numpy as np
from kernels.structures.schema import require, num, vector, items, ident
from kernels.structures.advanced_frame import extended_model
from kernels.structures.engine import plain


def source_info(source: "_sl_typing.Any") -> "_sl_typing.Any":
    require(
        isinstance(source, dict)
        and all(
            isinstance(source.get(k), str) and 0 < len(source[k]) <= 300
            for k in ("standard", "edition", "clause", "reviewer")
        ),
        "Documented source fields required (use synthetic/unreviewed for research)",
    )
    return copy.deepcopy(source)


def wind_actions(
    model: "_sl_typing.Any",
    profile: "_sl_typing.Any",
    exposed_members: "_sl_typing.Any",
    directions: "_sl_typing.Any",
    source: "_sl_typing.Any",
    internal_pressure: "float | int" = 0.0,
) -> "_sl_typing.Any":
    m = extended_model(model)
    source = source_info(source)
    X = {n["id"]: np.array(n["xyz"]) for n in m["nodes"]}
    mem = {b["id"]: b for b in m["members"]}
    h = np.array([num(r["height"], "height", -1e5, 1e5) for r in items(profile, "profile", 200, 2)])
    p = np.array([num(r["pressure"], "external pressure", 0, 1e9) for r in profile])
    require(np.all(np.diff(h) > 0), "Increasing height profile")
    qint = num(internal_pressure, "signed pressure", -1e9, 1e9)
    records = []
    ids = {c["id"] for c in m["cases"]} | {c["id"] for c in m["combinations"]}
    for d in items(directions, "directions", 20, 1):
        cid = ident(d["id"], "case")
        require(cid not in ids, "Duplicate case")
        ids.add(cid)
        n = np.array(vector(d["vector"], 3, "direction", -1, 1))
        require(abs(np.linalg.norm(n) - 1) < 1e-9, "Unit direction")
        lines = []
        for e in items(exposed_members, "members", 4000, 1):
            name = e["member"]
            require(name in mem, "Unknown member")
            b = mem[name]
            width = num(e["width"], "exposed width", 0, 1e4)
            coef = num(e["coefficient"], "signed external coefficient", -10, 10)
            ic = num(e.get("internal_coefficient", 0), "signed interior coefficient", -10, 10)
            z0, z1 = X[b["i"]][2], X[b["j"]][2]
            require(min(z0, z1) >= h[0] and max(z0, z1) <= h[-1], "Profile does not cover member")
            stations = (
                [0, 1]
                if z0 == z1
                else sorted([0, 1] + [(z - z0) / (z1 - z0) for z in h if min(z0, z1) < z < max(z0, z1)])
            )

            def q(
                t: "_sl_typing.Any",
                *,
                coef: "_sl_typing.Any" = coef,
                ic: "_sl_typing.Any" = ic,
                n: "_sl_typing.Any" = n,
                width: "_sl_typing.Any" = width,
                z0: "_sl_typing.Any" = z0,
                z1: "_sl_typing.Any" = z1,
            ) -> "_sl_typing.Any":
                return (width * (coef * np.interp(z0 + t * (z1 - z0), h, p) + ic * qint) * n).tolist()

            for a, z in zip(stations, stations[1:], strict=False):
                lines.append({"member": name, "a": float(a), "b": float(z), "qa": q(a), "qb": q(z), "system": "global"})
        m["cases"].append({"id": cid, "line": lines})
        records.append({"case": cid, "intervals": len(lines), "direction": n})
    return plain(
        {
            "model": extended_model(m),
            "cases": records,
            "source": source,
            "scope": "Given pressures, exposed widths, signed coefficients and direction; not code wind, snow or aerodynamic coefficients",
        }
    )


def lateral_distribution(
    model: "_sl_typing.Any",
    levels: "_sl_typing.Any",
    base_shear: "float | int",
    exponent: "float | int",
    direction: "_sl_typing.Any",
    case_id: "_sl_typing.Any",
    source: "_sl_typing.Any",
) -> "_sl_typing.Any":
    m = extended_model(model)
    source = source_info(source)
    require(case_id not in {c["id"] for c in m["cases"]}, "Duplicate case")
    D = np.array(vector(direction, 3, "direction", -1, 1))
    require(abs(np.linalg.norm(D) - 1) < 1e-9 and abs(D[2]) < 1e-9, "Horizontal unit vector")
    P = num(base_shear, "user total shear", 0, 1e14)
    k = num(exponent, "distribution exponent", 0, 5)
    ND = {n["id"]: n for n in m["nodes"]}
    weights = []
    used = set()
    rec = []
    for r in items(levels, "levels", 200, 1):
        height = num(r["height"], "height above base", 1e-8, 1e5)
        rows = items(r["nodes"], "level allocation", 2000, 1)
        local = []
        for n in rows:
            require(n["node"] in ND and n["node"] not in used, "Unknown/repeated level node")
            used.add(n["node"])
            local.append((n["node"], num(n["weight"], "weight", 0, 1e14)))
        total = sum(w for _, w in local)
        require(total > 0, "Zero storey weight")
        weights.append(total * height**k)
        rec.append((height, local, total))
    weights = np.array(weights)
    alloc = P * weights / weights.sum()
    nodal = []
    out = []
    for (height, rows, total), V in zip(rec, alloc, strict=False):
        for key, w in rows:
            nodal.append({"node": key, "f": np.r_[D * V * w / total, [0, 0, 0]].tolist()})
        out.append({"height": height, "shear_N": V})
    m["cases"].append({"id": case_id, "nodal": nodal})
    return plain(
        {
            "model": extended_model(m),
            "levels": out,
            "total_force_N": P * D,
            "source": source,
            "scope": "Explicit user-provided base shear and power distribution; no automatic site hazard or code factors",
        }
    )


def combinations(
    model: "_sl_typing.Any",
    rules: "_sl_typing.Any",
    exclusion_groups: "_sl_typing.Any",
    source: "_sl_typing.Any",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    source = source_info(source)
    cases = {c["id"] for c in m["cases"]}
    old = cases | {c["id"] for c in m["combinations"]}
    added = []
    for group in items(exclusion_groups, "mutually exclusive groups", 100):
        require(isinstance(group, list) and set(group) <= cases, "Unknown case in exclusion")
    for rule in items(rules, "rules", 200, 1):
        name = ident(rule["id"], "combination")
        require(name not in old, "Duplicate combination")
        old.add(name)
        f = rule["factors"]
        require(isinstance(f, dict) and set(f) <= cases and f, "Unknown case factor")
        f = {k: num(v, "factor", -100, 100) for k, v in f.items()}
        on = {k for k, v in f.items() if v != 0}
        require(all(len(on & set(g)) <= 1 for g in exclusion_groups), "Mutually exclusive load cases")
        m["combinations"].append({"id": name, "factors": f})
        added.append(name)
    return {
        "model": extended_model(m),
        "added": added,
        "source": source,
        "scope": "Explicit supplied load combination rules and exclusion groups; review of factor applicability remains external",
    }


def earth_pressure(
    height: "float | int",
    width: "float | int",
    unit_weight: "float | int",
    K: "float | int",
    surcharge: "float | int" = 0.0,
    water_height: "float | int" = 0.0,
    water_unit_weight: "float | int" = 9810.0,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    H = num(height, "height", 1e-8, 1e4)
    b = num(width, "width", 1e-8, 1e5)
    g = num(unit_weight, "effective soil unit weight", 0, 1e7)
    c = num(K, "earth coefficient", 0, 20)
    q = num(surcharge, "surcharge", 0, 1e12)
    hw = num(water_height, "water height", 0, H)
    gw = num(water_unit_weight, "water unit weight", 0, 1e7)
    soil = b * c * g * H**2 / 2
    sur = b * c * q * H
    water = b * gw * hw**2 / 2
    M = soil * H / 3 + sur * H / 2 + water * hw / 3
    return {
        "soil_force_N": soil,
        "surcharge_force_N": sur,
        "water_force_N": water,
        "resultant_N": soil + sur + water,
        "base_moment_Nm": M,
        "resultant_height_m": M / (soil + sur + water) if soil + sur + water else None,
        "scope": "Constant user-entered K and effective soil weight, surcharge, separate hydrostatic water; no seismic, cohesion, slope or geotechnical design approval",
    }


def one_way_panel(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    edges: "_sl_typing.Any",
    pressure: "_sl_typing.Any",
    width: "float | int",
    source: "_sl_typing.Any",
) -> "_sl_typing.Any":
    """Two parallel equal-length supporting frame members: tributary strip loads."""
    m = extended_model(model)
    source = source_info(source)
    require(len(edges) == 2 and edges[0] != edges[1], "Two distinct supporting members")
    mem = {e["id"]: e for e in m["members"]}
    X = {n["id"]: np.array(n["xyz"]) for n in m["nodes"]}
    require(set(edges) <= set(mem), "Unknown support member")
    a, b = [mem[k] for k in edges]
    u = X[a["j"]] - X[a["i"]]
    v = X[b["j"]] - X[b["i"]]
    L = np.linalg.norm(u)
    require(
        abs(np.linalg.norm(v) - L) < 1e-8 * L and np.linalg.norm(np.cross(u, v)) < 1e-8 * L**2,
        "Supports must be equal and parallel",
    )
    if u @ v < 0:
        b = {**b, "i": b["j"], "j": b["i"]}
    sep = X[b["i"]] - X[a["i"]]
    w = num(width, "tributary clear panel width", 1e-8, 1e5)
    require(
        abs(sep @ u / L) < 1e-8 * max(L, w) and abs(np.linalg.norm(sep) - w) < 1e-8 * max(L, w),
        "Requires rectangular panel",
    )
    p = np.array(vector(pressure, 3, "global pressure force per area", -1e12, 1e12))
    target = next((c for c in m["cases"] if c["id"] == case), None)
    require(target is not None, "Unknown case")
    for k in edges:
        target["uniform"].append({"member": k, "q": (p * w / 2).tolist(), "system": "global"})
    return plain(
        {
            "model": extended_model(m),
            "total_force_N": p * w * L,
            "source": source,
            "scope": "Rectangular one-way tributary panel with two parallel frame supports; no two-way or irregular panel allocation",
        }
    )
