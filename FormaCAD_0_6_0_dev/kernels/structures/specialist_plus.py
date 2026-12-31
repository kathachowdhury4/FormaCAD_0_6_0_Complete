"""Bounded structural-system postprocessing and mechanics studies."""

import typing as _sl_typing

import copy
import numpy as np
from kernels.structures.schema import require, num, vector, index_hash
from kernels.structures.advanced_frame import extended_model, solve_advanced
from kernels.structures.engine import plain


def storey_report(
    model: "_sl_typing.Any",
    levels: "_sl_typing.Any",
    case: "_sl_typing.Any",
    drift_limit: "float | int" = None,
) -> "_sl_typing.Any":
    m = extended_model(model)
    z = np.array(vector(levels, len(levels), "levels", -1e5, 1e5))
    require(2 <= len(z) <= 1000 and np.all(np.diff(z) > 0), "Increasing levels required")
    r = solve_advanced(m)["results"]
    require(case in r, "Unknown case")
    u = {n["id"]: n for n in r[case]["nodal"]}
    rows = []
    for h in z:
        ns = [n for n in m["nodes"] if abs(n["xyz"][2] - h) < 1e-6]
        require(ns, "No nodes at level")
        U = np.array([u[n["id"]]["displacement"][:3] for n in ns])
        mass = np.array([n["mass_kg"] for n in ns])
        xyz = np.array([n["xyz"] for n in ns])
        center = mass @ xyz / mass.sum() if mass.sum() > 0 else None
        rows.append(
            {
                "elevation_m": h,
                "mean_translation_m": np.mean(U, axis=0),
                "mass_kg_nodal_only": mass.sum(),
                "mass_center_m": center,
                "nodes": [n["id"] for n in ns],
            }
        )
    for i in range(1, len(rows)):
        a, b = rows[i - 1 : i + 1]
        delta = (b["mean_translation_m"] - a["mean_translation_m"]) / (z[i] - z[i - 1])
        b["mean_drift_xy"] = delta[:2]
        b["mean_drift_norm"] = np.linalg.norm(delta[:2])
        if drift_limit is not None:
            b["exceeds_user_limit"] = b["mean_drift_norm"] > num(drift_limit, "limit", 1e-9, 1)
    return plain(
        {
            "case": case,
            "levels": rows,
            "scope": "Unweighted nodal mean drift, not maximum edge drift or irregularity code check; centre uses explicit nodal mass only",
        }
    )


def removal_study(model: "_sl_typing.Any", removed: "_sl_typing.Any", case: "_sl_typing.Any") -> "_sl_typing.Any":
    m = extended_model(model)
    require(isinstance(removed, list) and len(removed) == len(set(removed)) > 0, "Distinct removal IDs")
    require(set(removed) <= {b["id"] for b in m["members"]}, "Unknown member")
    original = solve_advanced(m)["results"]
    require(case in original, "Unknown case")
    q = copy.deepcopy(m)
    q["members"] = [b for b in q["members"] if b["id"] not in removed]
    require(q["members"], "All members removed")
    for c in q["cases"]:
        for k in ("uniform", "thermal", "line", "point"):
            require(
                not any(v["member"] in removed for v in c[k]),
                "Removed member carries assigned action; provide explicit revised load model",
            )
    require(
        {v for b in q["members"] for v in (b["i"], b["j"])} == {n["id"] for n in q["nodes"]},
        "Removal leaves isolated nodes; explicit revised model needed",
    )
    ans = solve_advanced(q)["results"][case]
    old = {b["id"]: np.array(b["local_end_actions"]) for b in original[case]["members"]}
    return plain(
        {
            "before_sha256": index_hash(m),
            "after_sha256": index_hash(q),
            "removed": removed,
            "member_action_change": [
                {"id": b["id"], "delta": np.array(b["local_end_actions"]) - old[b["id"]]} for b in ans["members"]
            ],
            "before_nodal": original[case]["nodal"],
            "after_nodal": ans["nodal"],
            "scope": "Static elastic removal reanalysis, unchanged nodal loads; not dynamic progressive collapse",
        }
    )


def hydrostatic_float(
    displacement_volume: "float | int",
    water_density: "float | int",
    weight: "float | int",
    waterplane_area: "float | int",
    waterplane_I: "float | int",
    KG: "float | int",
    KB: "float | int",
    gravity: "float | int" = 9.80665,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    V = num(displacement_volume, "volume", 1e-9, 1e12)
    rho = num(water_density, "density", 1e-9, 1e6)
    W = num(weight, "weight", 0, 1e15)
    A = num(waterplane_area, "area", 1e-9, 1e10)
    I = num(waterplane_I, "second moment", 0, 1e15)
    kg = num(KG, "KG")
    kb = num(KB, "KB")
    g = num(gravity, "gravity", 0.001, 100)
    buoy = rho * g * V
    GM = kb + I / V - kg
    return {
        "buoyancy_N": buoy,
        "vertical_residual_N": buoy - W,
        "initial_metacentric_height_m": GM,
        "heave_stiffness_N_m": rho * g * A,
        "roll_stiffness_Nm_rad": buoy * GM,
        "scope": "Small perturbations about caller-defined waterplane and upright geometry; no seakeeping or stability approval",
    }


def paris_growth(
    a0: "float | int",
    af: "float | int",
    stress_range: "float | int",
    Y: "float | int",
    C: "float | int",
    m: "float | int",
    steps: "int" = 1000,
) -> "_sl_typing.Any":
    """Integrate da/dN = C (Y sigma sqrt(pi a))^m with constant Y, range."""
    a = num(a0, "initial crack", 1e-9, 100)
    b = num(af, "final crack", a, 100, True)
    s = num(stress_range, "stress range", 1e-6, 1e12)
    y = num(Y, "geometry factor", 1e-9, 100)
    c = num(C, "coefficient", 1e-50, 1e10)
    p = num(m, "exponent", 0.1, 20)
    from kernels.structures.schema import integer

    n = integer(steps, "steps", 10, 100000)
    x = np.linspace(a, b, n + 1)
    rate = c * (y * s * np.sqrt(np.pi * x)) ** p
    integrand = 1 / rate
    cum = np.r_[0, np.cumsum((integrand[1:] + integrand[:-1]) * np.diff(x) / 2)]
    h = 1 - p / 2
    exact = (np.log(b / a) if abs(h) < 1e-12 else (b**h - a**h) / h) / (c * (y * s * np.sqrt(np.pi)) ** p)
    require(np.isfinite(cum).all() and np.isfinite(exact), "Growth overflow")
    return plain(
        {
            "crack_m": x,
            "cycles": cum,
            "analytic_cycles": exact,
            "relative_integration_error": abs(cum[-1] - exact) / exact,
            "scope": "Constant-amplitude Paris regime with constant geometry factor and supplied law. No initiation, threshold or fracture toughness check",
        }
    )


def projected_line_load(
    model: "_sl_typing.Any",
    member: "_sl_typing.Any",
    case: "_sl_typing.Any",
    direction: "_sl_typing.Any",
    q: "_sl_typing.Any",
) -> "_sl_typing.Any":
    m = extended_model(model)
    D = np.array(vector(direction, 3, "projection axis", -1, 1))
    require(abs(np.linalg.norm(D) - 1) < 1e-9, "Unit direction required")
    b = next((x for x in m["members"] if x["id"] == member), None)
    c = next((x for x in m["cases"] if x["id"] == case), None)
    require(b is not None and c is not None, "Unknown member/case")
    X = {n["id"]: np.array(n["xyz"]) for n in m["nodes"]}
    v = X[b["j"]] - X[b["i"]]
    ratio = np.sqrt(max(0, 1 - (v @ D / np.linalg.norm(v)) ** 2))
    q = np.array(vector(q, 3, "force per projected length"))
    c["uniform"].append({"member": member, "q": (ratio * q).tolist(), "system": "global"})
    return plain(
        {
            "model": extended_model(m),
            "actual_to_projected_ratio": ratio,
            "total_force_N": q * ratio * np.linalg.norm(v),
            "scope": "Orthogonal projection onto plane normal to provided axis; force vector global",
        }
    )
