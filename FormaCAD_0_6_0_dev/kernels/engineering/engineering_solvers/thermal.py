"""Thermal: 2D steady conduction with convective boundaries (finite volume), thermal stress and distortion
(restrained bar, linear through-thickness gradient, bimetal / CTE-mismatch strip)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spl

from kernels.engineering.engineering_solvers._common import chk, require


def conduction_2d(
    Lx: float, Ly: float, k: float, q_vol: float, h: float, T_inf: float, nx: int, ny: int, flux_bottom: float = 0.0
) -> np.ndarray:
    """Steady 2D conduction: div(k grad T) + q = 0, convective top (h, T_inf), heat flux in at the bottom,
    adiabatic sides. Returns T (nx, ny)."""
    require(min(Lx, Ly, k, h) > 0, "positive geometry, conductivity and h required")
    dx, dy = Lx / nx, Ly / ny
    N = nx * ny
    idx = lambda i, j: i * ny + j  # noqa: E731
    A = sps.lil_matrix((N, N))
    b = np.full(N, q_vol * dx * dy)
    for i in range(nx):
        for j in range(ny):
            p = idx(i, j)
            for di, dj, g in ((1, 0, k * dy / dx), (-1, 0, k * dy / dx), (0, 1, k * dx / dy), (0, -1, k * dx / dy)):
                ii, jj = i + di, j + dj
                if 0 <= ii < nx and 0 <= jj < ny:
                    A[p, p] += g
                    A[p, idx(ii, jj)] -= g
            if j == ny - 1:
                gt = 1 / (1 / (h * dx) + dy / (2 * k * dx))
                A[p, p] += gt
                b[p] += gt * T_inf
            if j == 0:
                b[p] += flux_bottom * dx
    return spl.spsolve(A.tocsr(), b).reshape(nx, ny)


def restrained_thermal_stress(E: float, alpha: float, dT: float, nu: float = 0.0) -> float:
    return E * alpha * dT / (1 - nu)


def gradient_bow(alpha: float, dT_through: float, t: float, L: float) -> float:
    """Free plate/beam with a linear through-thickness gradient: curvature alpha dT / t, mid-span bow L^2 kappa / 8."""
    return alpha * dT_through / t * L * L / 8


def bimetal_curvature(a1: float, a2: float, E1: float, E2: float, t1: float, t2: float, dT: float) -> float:
    """Timoshenko (1925) bimetal strip curvature."""
    m, n = t1 / t2, E1 / E2
    h = t1 + t2
    return 6 * (a2 - a1) * dT * (1 + m) ** 2 / (h * (3 * (1 + m) ** 2 + (1 + m * n) * (m * m + 1 / (m * n))))


def verify() -> dict:
    Lx, Ly, k, h, Tinf, qf = 0.2, 0.01, 50.0, 500.0, 20.0, 2e4
    exact_top = Tinf + qf / h
    exact_bottom = exact_top + qf * Ly / k
    errs = []
    for ny in (4, 8, 16):
        T = conduction_2d(Lx, Ly, k, 0.0, h, Tinf, 4, ny, flux_bottom=qf)
        dy = Ly / ny
        errs.append(abs(T[0, 0] - (exact_bottom - qf * dy / (2 * k))))
    T = conduction_2d(Lx, Ly, k, 0.0, h, Tinf, 6, 12, flux_bottom=qf)
    q_out = sum(1 / (1 / (h * Lx / 6) + (Ly / 12) / (2 * k * Lx / 6)) * (T[i, -1] - Tinf) for i in range(6))
    kap_same = bimetal_curvature(1e-5, 1e-5, 2e11, 7e10, 1e-3, 1e-3, 100.0)
    return {
        "analytic_1d_conduction_limit": chk(errs[-1], 1e-9),
        "energy_balance_flux_in_equals_out": chk(abs(q_out - qf * Lx) / (qf * Lx), 1e-10),
        "analytic_restrained_bar_stress": chk(abs(restrained_thermal_stress(2e11, 1.2e-5, 100) - 2.4e8) / 2.4e8, 1e-12),
        "bimetal_equal_cte_no_curvature": chk(abs(kap_same), 1e-15),
        "analytic_gradient_bow": chk(abs(gradient_bow(1e-5, 10, 0.01, 1.0) - 1e-5 * 10 / 0.01 / 8), 1e-15),
        "fv_profile_exact_for_linear_solution": chk(max(errs), 1e-9),
    }
