"""Specialist structural load generation: area polygon, crane rails, diaphragm."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, integer, vector, ident
from kernels.structures.advanced_frame import extended_model
from kernels.structures.engine import plain
from kernels.structures.sections import polygon_properties


def polygon_tributary_load(vertices: "_sl_typing.Any", pressure: "float | int") -> "_sl_typing.Any":
    # Ear clipping integration for nonconvex planar polygon, vertex-lumped consistent
    # piecewise linear pressure (constant or explicit per vertex).
    info = polygon_properties(vertices)
    P = np.array(vertices, float)
    n = len(P)
    q = (
        np.full(n, num(pressure, "pressure", -1e12, 1e12))
        if not isinstance(pressure, list)
        else np.array(vector(pressure, n, "vertex pressures", -1e12, 1e12))
    )

    def cross(a: "_sl_typing.Any", b: "_sl_typing.Any") -> "_sl_typing.Any":
        return a[0] * b[1] - a[1] * b[0]

    orient = np.sign(sum(cross(a, b) for a, b in zip(P, np.roll(P, -1, axis=0), strict=False)))
    order = list(range(n)) if orient > 0 else list(reversed(range(n)))
    tri = []
    while len(order) > 3:
        for j, b in enumerate(order):
            a = order[j - 1]
            c = order[(j + 1) % len(order)]
            X = P[[a, b, c]]
            if cross(X[1] - X[0], X[2] - X[0]) <= 1e-12:
                continue
            contained = False
            for k in order:
                if k in (a, b, c):
                    continue
                v = P[k]
                if min(cross(X[(i + 1) % 3] - X[i], v - X[i]) for i in range(3)) >= -1e-12:
                    contained = True
                    break
            if not contained:
                tri.append([a, b, c])
                order.pop(j)
                break
        else:
            raise ValueError("Polygon triangulation failed; remove redundant collinear vertices")
    tri.append(order)
    F = np.zeros(n)
    area = 0.0
    for ix in tri:
        X = P[ix]
        A = cross(X[1] - X[0], X[2] - X[0]) / 2
        require(A > 0, "Invalid triangle")
        area += A
        F[ix] += A / 12 * (np.ones((3, 3)) + np.eye(3)) @ q[ix]
    require(abs(area - info["area_m2"]) < 1e-8 * max(1, area), "Triangulation area mismatch")
    return plain(
        {
            "triangles": tri,
            "vertex_forces_N": F,
            "total_force_N": F.sum(),
            "first_moments_Nm": F @ P,
            "area_m2": area,
            "scope": "Consistent nodal equivalent force for piecewise linear normal pressure on simple polygon, no automatic beam tributary mapping.",
        }
    )


def crane_runway_load(
    trolley_positions: "_sl_typing.Any",
    bridge_span: "float | int",
    bridge_weight: "float | int",
    trolley_weight: "float | int",
    lifted_weight: "float | int",
    wheels_per_rail: "int",
    impact_factor: "float | int",
    braking_fraction: "float | int" = 0.0,
    side_fraction: "float | int" = 0.0,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    L = num(bridge_span, "rail spacing", 1e-5, 1e4)
    W = num(bridge_weight, "bridge weight", 0, 1e12)
    T = num(trolley_weight, "trolley", 0, 1e12)
    P = num(lifted_weight, "payload", 0, 1e12)
    n = integer(wheels_per_rail, "wheels", 1, 50)
    factor = num(impact_factor, "impact factor", 1, 5)
    bf = num(braking_fraction, "braking fraction", 0, 1)
    sf = num(side_fraction, "side fraction", 0, 1)
    require(isinstance(trolley_positions, list) and 1 <= len(trolley_positions) <= 2000, "Position limit")
    x = vector(trolley_positions, len(trolley_positions), "trolley positions", 0, L)
    r = []
    for a in x:
        left = W / 2 + (T + factor * P) * (1 - a / L)
        right = W / 2 + (T + factor * P) * a / L
        r.append(
            {
                "trolley_position_m": a,
                "left_wheel_vertical_N": left / n,
                "right_wheel_vertical_N": right / n,
                "left_wheel_longitudinal_N": left * bf / n,
                "right_wheel_longitudinal_N": right * bf / n,
                "side_thrust_total_N": sf * (T + P),
            }
        )
    return {
        "positions": r,
        "maximum_left_wheel_N": max(x["left_wheel_vertical_N"] for x in r),
        "maximum_right_wheel_N": max(x["right_wheel_vertical_N"] for x in r),
        "scope": "Simple bridge load distribution, equally shared wheels, supplied impact/braking factors; no crane class or fatigue code.",
    }


def diaphragm_eccentricity(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    levels: "_sl_typing.Any",
    accidental_eccentricity: "float | int",
    direction: "_sl_typing.Any",
    case_prefix: "str" = "ECC",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    require(direction in ("x", "y"), "Horizontal direction required")
    e = num(accidental_eccentricity, "signed fraction", -0.5, 0.5)
    ident(case_prefix, "case prefix")
    c = next((c for c in m["cases"] if c["id"] == case), None)
    require(c is not None, "Unknown case")
    nd = {n["id"]: np.array(n["xyz"]) for n in m["nodes"]}
    axis = 0 if direction == "x" else 1
    perp = 1 - axis
    new = []
    seen = set()
    for _i, level in enumerate(levels):
        ns = level["nodes"]
        require(
            isinstance(ns, list)
            and len(ns) >= 2
            and set(ns) <= set(nd)
            and len(set(ns)) == len(ns)
            and not (set(ns) & seen),
            "Distinct known floor nodes required",
        )
        seen.update(ns)
        X = np.array([nd[k] for k in ns])
        require(np.ptp(X[:, 2]) < 1e-6, "Floor nodes must share elevation")
        master = level["master"]
        require(master in ns, "Master must be on floor")
        shear = sum(r["f"][axis] for r in c["nodal"] if r["node"] in ns)
        width = np.ptp(X[:, perp])
        torque = shear * width * e * (-1 if axis == 0 else 1)
        new.append({"node": master, "f": [0, 0, 0, 0, 0, float(torque)]})
    require(case_prefix not in {r["id"] for r in m["cases"] + m["combinations"]}, "Case ID collision")
    m["cases"].append({"id": case_prefix, "nodal": new})
    return {
        "model": extended_model(m),
        "torsional_case": case_prefix,
        "scope": "Additional signed accidental diaphragm torsion from nodal floor forces and supplied eccentricity ratio. Combine with original case; diaphragm constraint required separately.",
    }
