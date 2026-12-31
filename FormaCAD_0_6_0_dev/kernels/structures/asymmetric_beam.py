"""Elastic unsymmetric beam flexural stiffness and stress recovery."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.schema import require, num, integer, vector, items
from kernels.structures.engine import plain


def asymmetric_beam(
    length: "float | int",
    E: "float | int",
    Iy: "float | int",
    Iz: "float | int",
    Iyz: "float | int",
    loads: "_sl_typing.Any",
    stations: "int" = 40,
    boundary: "str" = "cantilever",
) -> "_sl_typing.Any":
    L = num(length, "length", 1e-4, 1e4)
    E = num(E, "E", 1e3, 1e13)
    Iy = num(Iy, "Iy", 1e-15, 1e6)
    Iz = num(Iz, "Iz", 1e-15, 1e6)
    Iyz = num(Iyz, "product inertia")
    Q = np.array([[Iy, -Iyz], [-Iyz, Iz]])
    require(np.linalg.det(Q) > 1e-12 * Iy * Iz, "Positive coupled inertia")
    n = integer(stations, "elements", 2, 200)
    le = L / n
    require(boundary in ("cantilever", "simply_supported", "fixed_fixed"), "Unknown support")
    K = np.zeros((4 * (n + 1),) * 2)
    F = np.zeros(len(K))
    gx, gw = np.polynomial.legendre.leggauss(3)

    # Node order v, theta_z, w, theta_y; theta_y=-w' and theta_z=v'.
    def mat(t: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        h = np.array(
            [
                1 - 3 * t * t + 2 * t**3,
                le * (t - 2 * t * t + t**3),
                3 * t * t - 2 * t**3,
                le * (-t * t + t**3),
            ]
        )
        d2 = np.array([(-6 + 12 * t) / le**2, (-4 + 6 * t) / le, (6 - 12 * t) / le**2, (-2 + 6 * t) / le])
        B = np.zeros((2, 8))
        B[0, [2, 3, 6, 7]] = -d2 * np.array([1, -1, 1, -1])
        B[1, [0, 1, 4, 5]] = d2
        N = np.zeros((2, 8))
        N[0, [0, 1, 4, 5]] = h
        N[1, [2, 3, 6, 7]] = h * np.array([1, -1, 1, -1])
        return B, N

    k = np.zeros((8, 8))
    for x, w in zip(gx, gw, strict=False):
        B, N = mat((1 + x) / 2)
        k += B.T @ (E * Q) @ B * w * le / 2
    for i in range(n):
        ix = np.arange(4 * i, 4 * i + 8)
        K[np.ix_(ix, ix)] += k
    for r in items(loads, "point loads", 1000, 1):
        x = num(r["x"], "load x", 0, L)
        f = np.array(vector(r["force_yz"], 2, "transverse force"))
        i = min(n - 1, int(x / le))
        B, N = mat((x - i * le) / le)
        F[4 * i : 4 * i + 8] += N.T @ f
    fix = [0, 1, 2, 3] if boundary != "simply_supported" else [0, 2]
    if boundary == "simply_supported":
        fix += [4 * n, 4 * n + 2]
    if boundary == "fixed_fixed":
        fix += list(range(4 * n, 4 * n + 4))
    free = np.setdiff1d(np.arange(len(K)), fix)
    u = np.zeros(len(K))
    D = 1 / np.sqrt(K.diagonal()[free])
    u[free] = D * linalg.solve(D[:, None] * K[np.ix_(free, free)] * D, D * F[free], assume_a="pos")
    res = K @ u - F
    out = []
    for i in range(n):
        for t in [0, 0.5, 1]:
            B, N = mat(t)
            cur = B @ u[4 * i : 4 * i + 8]
            out.append({"x_m": (i + t) * le, "curvature_yz": cur, "moments_yz_Nm": E * Q @ cur})
    return plain(
        {
            "x_m": np.linspace(0, L, n + 1),
            "nodal_dofs": u.reshape(-1, 4),
            "reactions": res.reshape(-1, 4),
            "section_actions": out,
            "principal_inertias_m4": np.linalg.eigvalsh(Q),
            "relative_equilibrium": np.linalg.norm(res[free]) / max(1, np.linalg.norm(F[free])),
            "scope": "Prismatic Euler-Bernoulli beam with nonzero product inertia coupling biaxial bending, small displacement. No torsion/shear-center coupling, warping, material nonlinearity or code check.",
        }
    )
