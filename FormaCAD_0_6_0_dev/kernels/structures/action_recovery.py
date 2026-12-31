"""Exact polynomial member-force recovery for advanced linear frame statics.
Piecewise linearly varying loads and concentrated forces/moments, including
simultaneous vector at all component extrema and left/right discontinuities."""

import typing as _sl_typing

import numpy as np
from numpy.polynomial import Polynomial as Poly
from kernels.structures.schema import require
from kernels.structures.advanced_frame import extended_model, solve_advanced, make_element
from kernels.structures.reference_frame3d import Frame3D
from kernels.structures.engine import plain


def recovery_context(model: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
    m = extended_model(model)
    nd = {r["id"]: i for i, r in enumerate(m["nodes"])}
    X = np.array([r["xyz"] for r in m["nodes"]])
    mats = {r["id"]: r for r in m["materials"]}
    secs = {r["id"]: r for r in m["sections"]}
    kernel = Frame3D()
    for x in X:
        kernel.node(*x)
    elements = {b["id"]: make_element(b, nd, X, mats, secs, kernel) for b in m["members"] if b["kind"] == "frame"}
    return m, elements


def recover_actions(model: "_sl_typing.Any", member: "_sl_typing.Any", case: "_sl_typing.Any") -> "_sl_typing.Any":
    m, elements = recovery_context(model)
    require(member in elements, "Frame member required")
    result = solve_advanced(m)["results"]
    require(case in result, "Unknown case")
    row = next(r for r in result[case]["members"] if r["id"] == member)
    return recover_solved_actions(m, elements[member], case, row)


def recover_solved_actions(
    m: "_sl_typing.Any", e: "_sl_typing.Any", case: "_sl_typing.Any", row: "_sl_typing.Any"
) -> "_sl_typing.Any":
    member = e.data["id"]
    L = e.L
    R = e.T[:3, :3]
    end = np.array(row["local_end_actions"])
    cases = {x["id"]: x for x in m["cases"]}
    factors = {case: 1.0} if case in cases else next(x["factors"] for x in m["combinations"] if x["id"] == case)
    line = []
    points = []
    breaks = {0.0, L}
    for key, factor in factors.items():
        c = cases[key]
        g = R @ (np.array(c["gravity"]) * e.mat["rho"] * e.sec["A"]) * factor
        if np.any(g):
            line.append((0.0, L, g, g))
        for r in c["uniform"] + c["line"]:
            if r["member"] != member:
                continue
            a, z = r.get("a", 0) * L, r.get("b", 1) * L
            qa = np.array(r.get("qa", r.get("q")))
            qb = np.array(r.get("qb", r.get("q")))
            if r["system"] == "global":
                qa = R @ qa
                qb = R @ qb
            line.append((a, z, factor * qa, factor * qb))
            breaks.update([a, z])
        for r in c["point"]:
            if r["member"] != member:
                continue
            x = r["t"] * L
            f = np.array(r["f"])
            if r["system"] == "global":
                f = np.r_[R @ f[:3], R @ f[3:]]
            points.append((x, factor * f))
            breaks.add(x)

    def poly_interval(a: "_sl_typing.Any", z: "_sl_typing.Any") -> "_sl_typing.Any":
        x = Poly([0, 1])
        forces = [Poly([-v]) for v in end[:3]]
        moments = [Poly([-v]) for v in end[3:]]
        moments[1] += x * (-end[2])
        moments[2] += x * end[1]
        mid = (a + z) / 2
        for start, stop, qa, qb in line:
            if start >= mid:
                continue
            upper = x if mid < stop else Poly([stop])
            d = (qb - qa) / (stop - start)
            for i in range(3):
                Q = Poly([qa[i] - d[i] * start, d[i]])
                A = Q.integ()
                B = (Q * x).integ()
                integral = A(upper) - A(start)
                lever = x * integral - (B(upper) - B(start))
                forces[i] -= integral
                if i == 1:
                    moments[2] += lever
                if i == 2:
                    moments[1] -= lever
        for p, f in points:
            if p > mid:
                continue
            for i in range(3):
                forces[i] -= f[i]
                moments[i] -= f[3 + i]
            moments[1] -= (x - p) * f[2]
            moments[2] += (x - p) * f[1]
        return forces + moments

    stations = []
    coefficients = []
    for a, z in zip(sorted(breaks), sorted(breaks)[1:], strict=False):
        if z - a < 1e-12 * L:
            continue
        pol = poly_interval(a, z)
        roots = {a, z}
        for q in pol:
            for v in q.deriv().roots():
                if abs(v.imag) < 1e-9 and a < v.real < z:
                    roots.add(float(v.real))
        for x in sorted(roots):
            stations.append(
                {
                    "x_m": x,
                    "side": "right" if x == a else "left" if x == z else "interior",
                    "actions_N_Nm": [float(q(x)) for q in pol],
                }
            )
        coefficients.append({"interval_m": [a, z], "polynomial_coefficients": [q.coef.tolist() for q in pol]})
    val = np.array([s["actions_N_Nm"] for s in stations])
    out = []
    for j, k in enumerate(("N", "Vy", "Vz", "T", "My", "Mz")):
        out.append(
            {
                "component": k,
                "minimum": stations[int(np.argmin(val[:, j]))],
                "maximum": stations[int(np.argmax(val[:, j]))],
            }
        )
    return plain(
        {
            "member": member,
            "case": case,
            "stations": stations,
            "components": out,
            "piecewise_coefficients": coefficients,
            "scope": "Local cut action equilibrium, member gravity, line and point loads; polynomial component extrema, not deflection or stress optimization",
        }
    )
