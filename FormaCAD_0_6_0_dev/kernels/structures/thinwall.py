"""Open thin-walled section properties along one unbranched midline.
Sectorial coordinate integration with principal warping normalization; t/L
small required. Saint-Venant wall approximation, no closed-cell torsion."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, vector, items
from kernels.structures.engine import plain


def open_thinwall(points: "_sl_typing.Any", thickness: "_sl_typing.Any") -> "_sl_typing.Any":
    P = np.array([vector(v, 2, "midline yz", -100, 100) for v in items(points, "midline points", 200, 2)])
    n = len(P) - 1
    t = np.array(vector(thickness, n, "thickness", 1e-8, 10))
    D = np.diff(P, axis=0)
    L = np.linalg.norm(D, axis=1)
    require(np.all(L > 1e-8) and np.all(t / L < 0.2), "Thin wall segment aspect limit")
    require(np.linalg.norm(P[-1] - P[0]) > 1e-8, "Closed midline not supported")

    # Reject crossing nonadjacent segments in the same plane.
    def orient(a: "_sl_typing.Any", b: "_sl_typing.Any", c: "_sl_typing.Any") -> "_sl_typing.Any":
        u = b - a
        v = c - a
        return u[0] * v[1] - u[1] * v[0]

    for i in range(n):
        for j in range(i + 2, n):
            a, b = P[i : i + 2]
            c, d = P[j : j + 2]
            require(
                not (orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0),
                "Self-crossing midline",
            )
    A = np.sum(t * L)
    cent = np.sum((t * L)[:, None] * (P[:-1] + P[1:]) / 2, axis=0) / A
    R = P - cent
    omega = [0.0]
    for a, b in zip(R, R[1:], strict=False):
        omega.append(omega[-1] + a[0] * b[1] - a[1] * b[0])
    x, w = np.polynomial.legendre.leggauss(4)
    XX = []
    om = []
    W = []
    for i in range(n):
        for z, k in zip((x + 1) / 2, w / 2, strict=False):
            XX.append(R[i] + z * D[i])
            om.append(omega[i] + z * (omega[i + 1] - omega[i]))
            W.append(k * t[i] * L[i])
    X = np.array(XX)
    om = np.array(om)
    W = np.array(W)
    B = np.column_stack((np.ones(len(X)), X))
    K = B.T @ (W[:, None] * B)
    require(np.linalg.matrix_rank(K) == 3, "Section midline needs 2D spread")
    coef = np.linalg.solve(K, B.T @ (W * om))
    warping = om - B @ coef
    Cw = W @ (warping**2)
    Iy = W @ (X[:, 1] ** 2)
    Iz = W @ (X[:, 0] ** 2)
    Iyz = W @ (X[:, 0] * X[:, 1])
    J = np.sum(t**3 * L / 3)
    # omega_shift = omega - sy*z + sz*y; subtract fitted linear coefficient.
    shear_center = cent + np.array([coef[2], -coef[1]])
    return plain(
        {
            "area_m2": A,
            "centroid_yz_m": cent,
            "Iy_midline_m4": Iy,
            "Iz_midline_m4": Iz,
            "Iyz_midline_m4": Iyz,
            "J_open_approx_m4": J,
            "warping_constant_m6": Cw,
            "sectorial_pole_yz_m": shear_center,
            "orthogonality_residual": B.T @ (W * warping),
            "scope": "Unbranched open thin-wall midline integration, sectorial orthogonalization, neglects through-thickness local inertia and corner overlap; shear-center interpretation assumes classical thin-wall beam theory",
        }
    )


def torsion_prandtl(
    width: "float | int",
    height: "float | int",
    nx: "int",
    ny: "int",
    G: "float | int",
    twist_per_length: "float | int",
) -> "_sl_typing.Any":
    """Finite difference stress function for solid rectangle; zero boundary."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    from kernels.structures.schema import integer

    b = num(width, "width", 1e-8, 100)
    h = num(height, "height", 1e-8, 100)
    nx = integer(nx, "nx", 4, 300)
    ny = integer(ny, "ny", 4, 300)
    G = num(G, "G", 1e3, 1e13)
    theta = num(twist_per_length, "twist gradient", -100, 100)
    dx = b / nx
    dy = h / ny
    a = nx - 1
    c = ny - 1
    Kx = sparse.diags([-np.ones(a - 1), 2 * np.ones(a), -np.ones(a - 1)], [-1, 0, 1]) / dx**2
    Ky = sparse.diags([-np.ones(c - 1), 2 * np.ones(c), -np.ones(c - 1)], [-1, 0, 1]) / dy**2
    K = sparse.kron(Kx, sparse.eye(c)) + sparse.kron(sparse.eye(a), Ky)
    p = spsolve(K.tocsc(), np.full(a * c, 2.0))
    P = np.zeros((nx + 1, ny + 1))
    P[1:-1, 1:-1] = p.reshape(a, c)
    J = 2 * np.sum(P) * dx * dy
    sy, sz = np.gradient(P, dx, dy)
    tau = G * theta * np.sqrt(sy**2 + sz**2)
    return plain(
        {
            "torsion_constant_m4": J,
            "torque_Nm": G * theta * J,
            "prandtl_normalized": P,
            "maximum_sampled_shear_pa": np.max(abs(tau)),
            "scope": "Rectangular solid Saint-Venant torsion by finite differences, sampled stress derivative, mesh convergence required",
        }
    )
