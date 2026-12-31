"""Building edge drift, story force and stiffness diagnostics."""

import typing as _sl_typing

import numpy as np
from kernels.structures.advanced_frame import extended_model, solve_advanced
from kernels.structures.schema import require, num, vector, items
from kernels.structures.engine import plain


def building_irregularity(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    storeys: "_sl_typing.Any",
    direction: "_sl_typing.Any",
    torsion_ratio_limit: "float | int" = None,
    soft_storey_ratio_limit: "float | int" = None,
) -> "_sl_typing.Any":
    m = extended_model(model)
    nd = {r["id"]: r for r in m["nodes"]}
    d = np.array(vector(direction, 3, "horizontal direction", -1, 1))
    require(abs(np.linalg.norm(d) - 1) < 1e-9 and abs(d[2]) < 1e-9, "Horizontal unit vector required")
    cases = {r["id"]: r for r in m["cases"]}
    factors = {case: 1.0} if case in cases else next((r["factors"] for r in m["combinations"] if r["id"] == case), None)
    require(factors is not None, "Unknown case")
    f = {k: np.zeros(3) for k in nd}
    for k, a in factors.items():
        c = cases[k]
        require(
            not any(c["gravity"]) and not any(c[x] for x in ("uniform", "line", "point", "thermal", "settlement")),
            "Story shear requires nodal-only case",
        )
        for r in c["nodal"]:
            f[r["node"]] += a * np.array(r["f"][:3])
    result = solve_advanced(m)["results"][case]
    u = {r["id"]: np.array(r["displacement"][:3]) for r in result["nodal"]}
    out = []
    last = -np.inf
    _used = set()
    for r in items(storeys, "storeys", 200, 1):
        pairs = items(r["edge_pairs"], "edge pairs", 1000, 2)
        dr = []
        lower = []
        upper = []
        top = []
        for pair in pairs:
            require(isinstance(pair, list) and len(pair) == 2 and all(v in nd for v in pair), "Invalid edge pair")
            a, b = pair
            za, zb = nd[a]["xyz"][2], nd[b]["xyz"][2]
            require(zb > za, "Increasing pair elevation")
            lower.append(za)
            upper.append(zb)
            top.append(b)
            dr.append(float((u[b] - u[a]) @ d))
        require(len(set(top)) == len(top), "Repeated upper node")
        z0, z1 = lower[0], upper[0]
        require(
            max(abs(np.array(lower) - z0)) < 1e-6 and max(abs(np.array(upper) - z1)) < 1e-6 and z0 >= last - 1e-6,
            "Level pair alignment/order",
        )
        last = z1
        v = sum(float(f[k] @ d) for k in nd if nd[k]["xyz"][2] >= z1 - 1e-6)
        mean = float(np.mean(abs(np.array(dr))))
        mx = max(abs(np.array(dr)))
        mean_signed = float(np.mean(dr))
        k = None if abs(mean_signed) < 1e-12 else abs(v / mean_signed)
        ratio = None if mean < 1e-12 else mx / mean
        row = {
            "lower_elevation_m": z0,
            "upper_elevation_m": z1,
            "edge_displacements_m": dr,
            "mean_abs_drift_ratio": mean / (z1 - z0),
            "max_abs_drift_ratio": mx / (z1 - z0),
            "torsion_edge_drift_ratio": ratio,
            "storey_shear_N": v,
            "apparent_lateral_stiffness_N_m": k,
        }
        if torsion_ratio_limit is not None:
            row["exceeds_user_torsion_limit"] = (
                None if ratio is None else ratio > num(torsion_ratio_limit, "torsion limit", 1, 100)
            )
        out.append(row)
    for a, b in zip(out, out[1:], strict=False):
        x, y = a["apparent_lateral_stiffness_N_m"], b["apparent_lateral_stiffness_N_m"]
        ratio = None if x is None or y is None or y <= 0 else x / y
        a["stiffness_ratio_to_above"] = ratio
        if soft_storey_ratio_limit is not None:
            a["below_user_soft_storey_ratio"] = (
                None if ratio is None else ratio < num(soft_storey_ratio_limit, "user ratio", 0, 1)
            )
    return plain(
        {
            "case": case,
            "storeys": out,
            "scope": "User-paired nodal edge drifts and nodal force story shear; apparent secant stiffness under this load pattern, not code irregularity certification or diaphragm stiffness matrix.",
        }
    )
