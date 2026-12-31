"""Rectangular mesh Mindlin plate, assumed-natural shear MITC4-type interpolation.
Flat orthogonal plates; not general shell, not reinforced concrete design."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import num, integer, require
from kernels.structures.isoparametric import quadrature, point_data
from kernels.structures.sparse_core import Assembler, SparseSystem
from kernels.structures.engine import plain


def navier_center(
    a: "_sl_typing.Any",
    b: "_sl_typing.Any",
    E: "_sl_typing.Any",
    nu: "_sl_typing.Any",
    t: "_sl_typing.Any",
    q: "_sl_typing.Any",
    terms: "int | float" = 81,
) -> "_sl_typing.Any":
    D = E * t**3 / (12 * (1 - nu * nu))
    s = 0.0
    for m in range(1, terms + 1, 2):
        for n in range(1, terms + 1, 2):
            s += (
                16
                * q
                / (np.pi**2 * m * n)
                * np.sin(m * np.pi / 2)
                * np.sin(n * np.pi / 2)
                / (D * ((m * np.pi / a) ** 2 + (n * np.pi / b) ** 2) ** 2)
            )
    return s


def plate(
    a: "float | int",
    b: "float | int",
    nx: "int",
    ny: "int",
    E: "float | int",
    nu: "float | int",
    thickness: "float | int",
    pressure: "float | int",
    boundary: "str" = "simply_supported",
    shear_factor: "float | int" = 5 / 6,
    subgrade: "float | int" = 0.0,
    foundation_shear: "float | int" = 0.0,
) -> "_sl_typing.Any":
    a = num(a, "a", 1e-5, 1e3)
    b = num(b, "b", 1e-5, 1e3)
    nx = integer(nx, "nx", 2, 70)
    ny = integer(ny, "ny", 2, 70)
    require((nx + 1) * (ny + 1) <= 5000, "Mesh too large")
    E = num(E, "E", 1e4, 1e13)
    nu = num(nu, "nu", -0.95, 0.49)
    t = num(thickness, "t", 1e-8, min(a, b))
    q = num(pressure, "pressure", -1e12, 1e12)
    sc = num(shear_factor, "kappa", 0.01, 1)
    kw = num(subgrade, "Winkler modulus", 0, 1e15)
    kp = num(foundation_shear, "Pasternak modulus", 0, 1e15)
    require(boundary in ("simply_supported", "clamped", "free"), "Unknown boundary")
    require(boundary != "free" or kw > 0, "Free plate requires positive foundation stiffness")
    X = np.array([[a * i / nx, b * j / ny] for i in range(nx + 1) for j in range(ny + 1)])
    index = lambda i, j: i * (ny + 1) + j
    N = len(X)
    A = Assembler(3 * N)
    soil = Assembler(3 * N)
    F = np.zeros(3 * N)
    rec = []
    Db = E * t**3 / (12 * (1 - nu * nu)) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    Ds = sc * E / (2 * (1 + nu)) * t * np.eye(2)

    def bm(G: "_sl_typing.Any") -> "_sl_typing.Any":
        B = np.zeros((3, 12))
        for i, (x, y) in enumerate(G):
            B[:, 3 * i + 1 : 3 * i + 3] = [[x, 0], [0, y], [y, x]]
        return B

    def bs(P: "_sl_typing.Any", xi: "_sl_typing.Any") -> "_sl_typing.Any":
        N, G, _, _ = point_data("Q4", P, xi)
        B = np.zeros((2, 12))
        for i, (x, y) in enumerate(G):
            B[:, 3 * i : 3 * i + 3] = [[x, N[i], 0], [y, 0, N[i]]]
        return B

    for i in range(nx):
        for j in range(ny):
            ids = [index(i, j), index(i + 1, j), index(i + 1, j + 1), index(i, j + 1)]
            P = X[ids]
            D = np.array([3 * k + s for k in ids for s in range(3)])
            K = np.zeros((12, 12))
            Kg = np.zeros((12, 12))
            f = np.zeros(12)
            qs = []
            sx0 = bs(P, [0, -1])[0]
            sx1 = bs(P, [0, 1])[0]
            sy0 = bs(P, [-1, 0])[1]
            sy1 = bs(P, [1, 0])[1]
            for xi, w in quadrature("Q4"):
                Ns, G, J, pos = point_data("Q4", P, xi)
                r, s = xi
                B = bm(G)
                S = np.array([(1 - s) * sx0 / 2 + (1 + s) * sx1 / 2, (1 - r) * sy0 / 2 + (1 + r) * sy1 / 2])
                K += (B.T @ Db @ B + S.T @ Ds @ S) * J * w
                f[::3] += Ns * q * J * w
                Kg[::3, ::3] += (kw * np.outer(Ns, Ns) + kp * G @ G.T) * J * w
                qs.append((B, S, pos))
            A.add(D, K + Kg)
            soil.add(D, Kg)
            F[D] += f
            rec.append((ids, D, qs))
    fixed = []
    for i in range(nx + 1):
        for j in range(ny + 1):
            if boundary != "free" and (i in (0, nx) or j in (0, ny)):
                k = index(i, j)
                fixed.append(3 * k)
                if boundary == "clamped":
                    fixed.extend([3 * k + 1, 3 * k + 2])
                else:
                    # Hard simply-supported edges: tangential rotation/slope zero.
                    if i in (0, nx):
                        fixed.append(3 * k + 2)
                    if j in (0, ny):
                        fixed.append(3 * k + 1)
    K = A.matrix()
    sys = SparseSystem(K, fixed)
    u, r, diag = sys.solve(F)
    U = u.reshape(-1, 3)
    res = []
    soil_force = -(soil.matrix() @ u)
    for ids, D, qs in rec:
        res.append(
            {
                "nodes": ids,
                "gauss": [
                    {"xy": pos, "moment_resultants_N": Db @ B @ u[D], "shear_resultants_N_m": Ds @ S @ u[D]}
                    for B, S, pos in qs
                ],
            }
        )
    center = index(nx // 2, ny // 2) if nx % 2 == 0 and ny % 2 == 0 else None
    return plain(
        {
            "nodes": [
                {
                    "xy_m": xy,
                    "w_m": v[0],
                    "rotations_rad": v[1:],
                    "reaction_N": r[3 * i],
                    "soil_reaction_N": soil_force[3 * i],
                }
                for i, (xy, v) in enumerate(zip(X, U, strict=False))
            ],
            "elements": res,
            "center_w_m": None if center is None else U[center, 0],
            "thin_navier_reference_m": (
                navier_center(a, b, E, nu, t, q) if boundary == "simply_supported" and kw == 0 and kp == 0 else None
            ),
            "vertical_equilibrium_N": sum(r[::3]) + sum(F[::3]) + sum(soil_force[::3]),
            "solver": diag,
            "scope": "Orthogonal flat rectangular Mindlin plate assumed-natural shear interpolation; optional bilateral Winkler/Pasternak foundation; no general shell, laminate or code design",
        }
    )
