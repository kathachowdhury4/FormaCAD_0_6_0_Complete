"""Mixed Q9 displacement / Q4 continuous pressure element for plane strain.
Finite bulk modulus, explicit saddle point, quadrature and pressure recovery."""

import typing as _sl_typing

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from kernels.structures.schema import require, num, integer
from kernels.structures.isoparametric import shape
from kernels.structures.sparse_core import Assembler
from kernels.structures.engine import plain


def q9(xi: "_sl_typing.Any") -> "_sl_typing.Any":
    r, s = xi
    v = lambda t: np.array([0.5 * t * (t - 1), 1 - t * t, 0.5 * t * (t + 1)])
    return np.outer(v(r), v(s)).ravel()


def grad(xi: "_sl_typing.Any") -> "_sl_typing.Any":
    g = []
    for j in range(2):
        z = np.array(xi, complex)
        z[j] += 1e-25j
        g.append(q9(z).imag / 1e-25)
    return np.array(g).T


def mixed_block(
    a: "float | int",
    b: "float | int",
    nx: "int",
    ny: "int",
    mu: "float | int",
    bulk: "float | int",
    pressure: "float | int",
    thickness: "float | int" = 1.0,
) -> "_sl_typing.Any":
    a = num(a, "width", 1e-6, 1e4)
    b = num(b, "height", 1e-6, 1e4)
    nx = integer(nx, "nx", 1, 30)
    ny = integer(ny, "ny", 1, 30)
    mu = num(mu, "shear modulus", 1, 1e13)
    bulk = num(bulk, "bulk modulus", mu, 1e16)
    p = num(pressure, "traction", 0, 1e12)
    t = num(thickness, "thickness", 1e-8, 1e4)
    X = np.array([[i * a / (2 * nx), j * b / (2 * ny)] for i in range(2 * nx + 1) for j in range(2 * ny + 1)])
    n = len(X)
    npres = (nx + 1) * (ny + 1)
    iu = lambda i, j: i * (2 * ny + 1) + j
    ip = lambda i, j: i * (ny + 1) + j
    asm = Assembler(2 * n + npres)
    F = np.zeros(2 * n + npres)
    z, w = np.polynomial.legendre.leggauss(3)
    # Deviatoric 3D stiffness in engineering strain plane-strain subspace.
    D = 2 * mu * np.array([[2 / 3, -1 / 3, 0], [-1 / 3, 2 / 3, 0], [0, 0, 0.5]])
    for i in range(nx):
        for j in range(ny):
            ids = [iu(2 * i + k, 2 * j + l) for k in range(3) for l in range(3)]
            pr = [ip(i, j), ip(i + 1, j), ip(i + 1, j + 1), ip(i, j + 1)]
            idx = [2 * k + v for k in ids for v in (0, 1)] + [2 * n + k for k in pr]
            A = np.zeros((22, 22))
            for r, wr in zip(z, w, strict=False):
                for s, ws in zip(z, w, strict=False):
                    N = q9([r, s])
                    G = grad([r, s]) @ np.diag([2 * nx / a, 2 * ny / b])
                    P = shape("Q4", [r, s])
                    B = np.zeros((3, 18))
                    for k, (x, y) in enumerate(G):
                        B[:, 2 * k : 2 * k + 2] = [[x, 0], [0, y], [y, x]]
                    vol = a * b / (4 * nx * ny) * wr * ws * t
                    Gv = B[0] + B[1]
                    C = np.outer(Gv, P)
                    A[:18, :18] += B.T @ D @ B * vol
                    A[:18, 18:] += C * vol
                    A[18:, :18] += C.T * vol
                    A[18:, 18:] -= np.outer(P, P) * vol / bulk
            asm.add(idx, A)
            if i == nx - 1:
                for s, wt in zip(z, w, strict=False):
                    N = q9([1, s])
                    F[np.array(idx[:18])[::2]] -= p * N * b / (2 * ny) * t * wt
    # left x fixed, bottom y fixed: homogeneous uniaxial compression with free y top.
    fixed = [2 * iu(0, j) for j in range(2 * ny + 1)] + [2 * iu(i, 0) + 1 for i in range(2 * nx + 1)]
    K = asm.matrix()
    free = np.setdiff1d(np.arange(len(F)), fixed)
    A = K[free, :][:, free]
    # Scale pressure coordinates by modulus/length so residual treatment remains numerical.
    scale = np.ones(len(F))
    scale[2 * n :] = mu / max(a, b)
    d = sparse.diags(scale[free])
    u = np.zeros(len(F))
    u[free] = scale[free] * spsolve(d @ A @ d, scale[free] * F[free])
    require(np.isfinite(u).all(), "Mixed solve failed")
    R = K @ u - F
    res = np.linalg.norm((R * scale)[free]) / max(1, np.linalg.norm(F * scale))
    require(res < 1e-7, "Mixed residual failure")
    lam = bulk - 2 * mu / 3
    ex = -p * (lam + 2 * mu) / (4 * mu * (lam + mu))
    return plain(
        {
            "nodes_xyz_m": X,
            "displacements_m": u[: 2 * n].reshape(-1, 2),
            "pressure_nodes_pa": u[2 * n :],
            "relative_residual": res,
            "right_mean_ux_m": np.mean(u[: 2 * n].reshape(-1, 2)[X[:, 0] == a, 0]),
            "analytic_ux_m": ex * a,
            "scope": "Structured Q9/Q4 plane strain mixed method; finite bulk modulus, rectangular compression benchmark, not general mixed shell or nonlinear contact",
        }
    )
