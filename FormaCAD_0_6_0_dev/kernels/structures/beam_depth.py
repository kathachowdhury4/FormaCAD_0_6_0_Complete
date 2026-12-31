"""Vlasov torsion and shear-flexible transverse dynamics, SI units."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.engine import plain
from kernels.structures.schema import num, integer, require


def warping_torsion(
    length: "float | int",
    GJ: "float | int",
    ECw: "float | int",
    torque: "float | int",
    distributed_torque: "float | int" = 0.0,
    elements: "int" = 24,
    left_twist: "bool" = True,
    left_warp: "bool" = True,
    right_twist: "bool" = False,
    right_warp: "bool" = False,
) -> "_sl_typing.Any":
    L = num(length, "length", 1e-4, 1e5)
    gj = num(GJ, "GJ", 1e-8, 1e20)
    ec = num(ECw, "ECw", 1e-10, 1e24)
    T = num(torque, "end torque", -1e15, 1e15)
    q = num(distributed_torque, "distributed torque", -1e15, 1e15)
    n = integer(elements, "elements", 2, 200)
    require(
        all(type(x) is bool for x in (left_twist, left_warp, right_twist, right_warp)) and (left_twist or right_twist),
        "At least one twist restraint required",
    )
    h = L / n
    K = np.zeros((2 * n + 2, 2 * n + 2))
    F = np.zeros(2 * n + 2)

    def shapes(t: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        N = np.array([1 - 3 * t * t + 2 * t**3, h * (t - 2 * t * t + t**3), 3 * t * t - 2 * t**3, h * (-t * t + t**3)])
        B = np.array([(-6 * t + 6 * t * t) / h, 1 - 4 * t + 3 * t * t, (6 * t - 6 * t * t) / h, -2 * t + 3 * t * t])
        C = np.array([(-6 + 12 * t) / h**2, (-4 + 6 * t) / h, (6 - 12 * t) / h**2, (-2 + 6 * t) / h])
        D = np.array([12 / h**3, 6 / h**2, -12 / h**3, 6 / h**2])
        return N, B, C, D

    ke = np.zeros((4, 4))
    fe = np.zeros(4)
    for x, w in zip(*np.polynomial.legendre.leggauss(4), strict=False):
        N, B, C, _ = shapes((x + 1) / 2)
        ke += w * h / 2 * (gj * np.outer(B, B) + ec * np.outer(C, C))
        fe += w * h / 2 * q * N
    for i in range(n):
        idx = np.arange(2 * i, 2 * i + 4)
        K[np.ix_(idx, idx)] += ke
        F[idx] += fe
    F[-2] += T
    fixed = [
        i for i, b in zip([0, 1, 2 * n, 2 * n + 1], [left_twist, left_warp, right_twist, right_warp], strict=False) if b
    ]
    free = np.setdiff1d(np.arange(len(F)), fixed)
    u = np.zeros_like(F)
    u[free] = linalg.solve(K[np.ix_(free, free)], F[free], assume_a="pos")
    rows = []
    for i in range(n):
        for t in (0.0, 0.5, 1.0):
            N, B, C, D = shapes(t)
            a = u[2 * i : 2 * i + 4]
            rows.append(
                {
                    "x_m": h * (i + t),
                    "theta_rad": N @ a,
                    "warping_rate_rad_m": B @ a,
                    "bimoment_Nm2": -ec * C @ a,
                    "total_torque_Nm": gj * B @ a - ec * D @ a,
                }
            )
    return plain(
        {
            "stations": rows,
            "nodal": u.reshape(-1, 2),
            "reaction": K @ u - F,
            "strain_energy_J": 0.5 * u @ K @ u,
            "free_residual": np.linalg.norm((K @ u - F)[free]) / max(1.0, np.linalg.norm(F)),
            "scope": "Linear restrained nonuniform open-section torsion; prescribed GJ and ECw; no cross-section distortion.",
        }
    )


def shear_beam(
    length: "float | int",
    E: "float | int",
    G: "float | int",
    A: "float | int",
    I: "float | int",
    rho: "float | int",
    shear_factor: "float | int" = 0.833333333333,
    elements: "int" = 30,
    tip_force: "float | int" = 1000.0,
    boundary: "str" = "cantilever",
    modes: "int" = 5,
) -> "_sl_typing.Any":
    L = num(length, "length", 1e-4, 1e5)
    E = num(E, "E", 1.0, 1e14)
    G = num(G, "G", 1.0, 1e14)
    A = num(A, "A", 1e-10, 1e5)
    I = num(I, "I", 1e-15, 1e8)
    rho = num(rho, "rho", 1e-6, 1e6)
    kap = num(shear_factor, "shear factor", 0.01, 1.0)
    n = integer(elements, "elements", 2, 250)
    count = integer(modes, "modes", 1, 30)
    p = num(tip_force, "force", -1e15, 1e15)
    require(boundary in ("cantilever", "simply_supported", "fixed_fixed"), "Unknown boundary")
    h = L / n
    K = np.zeros((2 * n + 2, 2 * n + 2))
    M = np.zeros_like(K)
    F = np.zeros(len(K))
    # Mixed/selective quadrature: constant bending and projected constant shear.
    B = np.array([0, -1 / h, 0, 1 / h])
    S = np.array([-1 / h, -0.5, 1 / h, -0.5])
    ke = h * (E * I * np.outer(B, B) + kap * G * A * np.outer(S, S))
    me = np.zeros((4, 4))
    for x, w in zip(*np.polynomial.legendre.leggauss(2), strict=False):
        t = (x + 1) / 2
        N = np.array([1 - t, 0, t, 0])
        R = np.array([0, 1 - t, 0, t])
        me += w * h / 2 * rho * (A * np.outer(N, N) + I * np.outer(R, R))
    for i in range(n):
        ix = np.arange(2 * i, 2 * i + 4)
        K[np.ix_(ix, ix)] += ke
        M[np.ix_(ix, ix)] += me
    fixed = {"cantilever": [0, 1], "simply_supported": [0, 2 * n], "fixed_fixed": [0, 1, 2 * n, 2 * n + 1]}[boundary]
    F[2 * n if boundary == "cantilever" else 2 * (n // 2)] = p
    f = np.setdiff1d(np.arange(len(F)), fixed)
    kf = K[np.ix_(f, f)]
    mf = M[np.ix_(f, f)]
    u = np.zeros_like(F)
    u[f] = linalg.solve(kf, F[f], assume_a="pos")
    eig, V = linalg.eigh(kf, mf, subset_by_index=(0, min(count, len(f)) - 1))
    require(np.all(eig > 0), "Unstable beam")
    modes_full = np.zeros((len(F), len(eig)))
    modes_full[f, :] = V
    return plain(
        {
            "x_m": np.linspace(0, L, n + 1),
            "deflection_m": u[::2],
            "rotation_rad": u[1::2],
            "frequencies_Hz": np.sqrt(eig) / (2 * np.pi),
            "mass_normalized_modes": modes_full.T,
            "forces": K @ u - F,
            "exact_cantilever_tip_m": (
                p * (L**3 / (3 * E * I) + L / (kap * G * A)) if boundary == "cantilever" else None
            ),
            "scope": "Two-node Timoshenko mixed shear integration; consistent translational and rotary mass.",
        }
    )
