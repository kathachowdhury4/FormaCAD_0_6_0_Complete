"""Rigid polygon contact under biaxial eccentric load with exact integration.
The pressure law is unilateral linear Winkler, not a site bearing model."""

import typing as _sl_typing

import numpy as np
from scipy.linalg import solve
from kernels.structures.schema import require, num, integer
from kernels.structures.engine import plain


def _clip(poly: "_sl_typing.Any", q: "_sl_typing.Any") -> "_sl_typing.Any":
    out = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=False):
        fa = q @ [1, a[1], a[0]]
        fb = q @ [1, b[1], b[0]]
        if fa >= 0:
            out.append(a)
        if (fa < 0 < fb) or (fb < 0 < fa):
            out.append(a + (b - a) * fa / (fa - fb))
    return np.array(out)


def _integrate(poly: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
    H = np.zeros((3, 3))
    area = 0.0
    if len(poly) < 3:
        return area, H
    for a, b in zip(poly[1:-1], poly[2:], strict=False):
        o = poly[0]
        d = a - o
        e = b - o
        A = abs(d[0] * e[1] - d[1] * e[0]) / 2
        area += A
        for w in [(2 / 3, 1 / 6, 1 / 6), (1 / 6, 2 / 3, 1 / 6), (1 / 6, 1 / 6, 2 / 3)]:
            x, y = w[0] * o + w[1] * a + w[2] * b
            v = np.array([1.0, y, x])
            H += A / 3 * np.outer(v, v)
    return area, H


def exact_footing_contact(
    width: "float | int",
    length: "float | int",
    vertical_force: "float | int",
    moment_x: "float | int",
    moment_y: "float | int",
    subgrade: "float | int",
    pressure_limit: "float | int" = None,
    max_iterations: "int" = 100,
) -> "_sl_typing.Any":
    b = num(width, "width", 1e-4, 1e4)
    l = num(length, "length", 1e-4, 1e4)
    N = num(vertical_force, "compression", 1e-5, 1e15)
    Mx = num(moment_x, "Mx")
    My = num(moment_y, "My")
    k = num(subgrade, "Winkler modulus", 1e-4, 1e15)
    itmax = integer(max_iterations, "iterations", 10, 200)
    target = np.array([1.0, Mx / (N * l), My / (N * b)])
    require(max(abs(target[1:])) < 0.499, "Resultant at/outside numerical contact boundary")
    square = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    q = np.r_[1.0, 12 * target[1:]]

    def state(v: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        poly = _clip(square, v)
        area, H = _integrate(poly)
        res = H @ v - target
        return poly, area, H, res

    hist = []
    for _i in range(itmax):
        poly, area, H, res = state(q)
        error = np.linalg.norm(res)
        hist.append(float(error))
        if error < 1e-10:
            break
        require(area > 1e-10 and np.linalg.cond(H) < 1e13, "Contact patch ill-conditioned")
        delta = solve(H, -res, assume_a="pos")
        for j in range(24):
            trial = q + delta / 2**j
            if np.linalg.norm(state(trial)[3]) < error:
                q = trial
                break
        else:
            raise ValueError("Contact Newton step failed")
    else:
        raise ValueError("Contact equilibrium failed")
    scale = N / (b * l)
    p = np.maximum(0, np.c_[np.ones(len(poly)), poly[:, 1], poly[:, 0]] @ q) * scale
    peak = float(max(p))
    v = H @ q
    return plain(
        {
            "contact_area_m2": area * b * l,
            "contact_fraction": area,
            "contact_polygon_xy_m": poly * [b, l],
            "vertex_pressures_pa": p,
            "maximum_pressure_pa": peak,
            "pressure_ratio": (
                None if pressure_limit is None else peak / num(pressure_limit, "supplied pressure limit", 1e-8, 1e15)
            ),
            "center_settlement_m": q[0] * scale / k,
            "slope_x": q[2] * scale / k / b,
            "slope_y": q[1] * scale / k / l,
            "resultant_N_Nm": [N * v[0], N * l * v[1], N * b * v[2]],
            "relative_equilibrium": error,
            "residual_history": hist,
            "scope": "Exact clipped rectangular contact polygon and degree-two triangle integration; linear compression-only Winkler springs, rigid footing; no bearing capacity, settlement certification or soil investigation.",
        }
    )
