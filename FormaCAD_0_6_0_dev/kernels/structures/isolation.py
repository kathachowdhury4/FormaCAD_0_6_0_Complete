"""Nonlinear base-isolated shear building, return mapped bilinear links."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.schema import require, num, integer, vector
from kernels.structures.engine import plain


def isolated_building(
    masses: "_sl_typing.Any",
    story_heights: "_sl_typing.Any",
    links: "_sl_typing.Any",
    ground_acceleration: "_sl_typing.Any",
    dt: "float | int",
    alpha: "float | int" = 0.0,
    beta: "float | int" = 0.0,
    max_iterations: "int" = 35,
    tolerance: "float | int" = 1e-8,
) -> "_sl_typing.Any":
    # DOF0: base slab, subsequent DOFs: floors. Story heights exclude base link.
    require(isinstance(masses, list) and 2 <= len(masses) <= 60, "Masses include base slab and floors")
    n = len(masses)
    m = np.array(vector(masses, n, "mass kg", 1e-4, 1e12))
    h = np.array(vector(story_heights, n - 1, "story heights", 1e-4, 1e4))
    require(len(links) == n, "One base and n-1 story links")
    k = np.array([num(r["stiffness"], "initial link N/m", 1e-4, 1e15) for r in links])
    fy = np.array([num(r["yield_force"], "yield force N", 1e-4, 1e15) for r in links])
    H = np.array([num(r["hardening"], "hardening N/m", 1e-6, ki) for r, ki in zip(links, k, strict=False)])
    require(
        isinstance(ground_acceleration, list) and 2 <= len(ground_acceleration) <= 15000,
        "Ground acceleration count",
    )
    acc = np.array(vector(ground_acceleration, len(ground_acceleration), "ground acceleration", -1000, 1000))
    dt = num(dt, "dt", 1e-5, 10)
    alpha = num(alpha, "alpha", 0, 1e4)
    beta = num(beta, "beta", 0, 1e4)
    its = integer(max_iterations, "iterations", 2, 100)
    tol = num(tolerance, "tolerance", 1e-10, 1e-4)
    B = np.eye(n)
    for i in range(1, n):
        B[i, i - 1] = -1
    M = np.diag(m)
    K0 = B.T @ np.diag(k) @ B
    C = alpha * M + beta * K0
    u = np.zeros(n)
    v = np.zeros(n)
    a = -acc[0] * np.ones(n)
    p = np.zeros(n)
    hard = np.zeros(n)
    work = 0.0
    out = []

    def calc(u: "_sl_typing.Any", p: "_sl_typing.Any", hard: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        d = B @ u
        s = k * (d - p)
        f = np.maximum(0, abs(s) - fy - H * hard)
        g = f / (k + H)
        sign = np.sign(s)
        pn = p + g * sign
        hn = hard + g
        s = s - k * g * sign
        kt = np.where(f > 0, k * H / (k + H), k)
        return B.T @ s, B.T @ np.diag(kt) @ B, pn, hn, s, float(fy @ g)

    def row(
        i: "_sl_typing.Any",
        u: "_sl_typing.Any",
        v: "_sl_typing.Any",
        a: "_sl_typing.Any",
        s: "_sl_typing.Any",
        err: "_sl_typing.Any",
    ) -> "dict[_sl_typing.Any, _sl_typing.Any]":
        return {
            "time_s": i * dt,
            "relative_displacement_m": u.copy(),
            "absolute_acceleration_m_s2": a + acc[i],
            "story_drift_ratio": np.diff(u) / h,
            "link_force_N": s,
            "base_shear_N": s[0],
            "plastic_dissipation_J": work,
            "relative_residual": err,
        }

    out.append(row(0, u, v, a, np.zeros(n), 0.0))
    for i in range(1, len(acc)):
        up = u + dt * v + 0.25 * dt * dt * a
        vp = v + 0.5 * dt * a
        trial = u.copy()
        exc = -m * acc[i]
        sc = max(1.0, np.linalg.norm(exc), np.linalg.norm(M @ a))
        for _j in range(its):
            r, K, pn, hn, s, d = calc(trial, p, hard)
            an = 4 / dt**2 * (trial - up)
            vn = vp + 0.5 * dt * an
            res = exc - r - C @ vn - M @ an
            error = np.linalg.norm(res) / sc
            if error < tol:
                break
            J = K + 2 / dt * C + 4 / dt**2 * M
            trial += linalg.solve(J, res, assume_a="pos")
        else:
            raise ValueError("Isolated building time step failed to converge")
        u = trial
        v = vn
        a = an
        p = pn
        hard = hn
        work += d
        out.append(row(i, u, v, a, s, error))
    return plain(
        {
            "history": out,
            "peak_base_displacement_m": max(abs(r["relative_displacement_m"][0]) for r in out),
            "peak_story_drift_ratio": np.max(abs(np.array([r["story_drift_ratio"] for r in out])), axis=0),
            "scope": "Lumped-mass one-direction nonlinear bilinear base isolation and shear building; no torsional bearing coupling, uplift or code qualification.",
        }
    )
