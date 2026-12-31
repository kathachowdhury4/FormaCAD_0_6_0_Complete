"""Selected source functions from user library eng_cae/heat.py.
No industry qualification implied.
"""

from __future__ import annotations
import math
import numpy as np
from scipy.special import erf

SIGMA = 5.670374419e-8


def radiosity(
    F: np.ndarray, A: np.ndarray, eps: np.ndarray, T: np.ndarray | None = None, q: np.ndarray | None = None
) -> dict:
    """Grey-diffuse enclosure. For each surface give T (K) or net outgoing heat flux q (W/m2; nan where T is given)."""
    n = len(A)
    T = np.full(n, np.nan) if T is None else np.asarray(T, float)
    q = np.full(n, np.nan) if q is None else np.asarray(q, float)
    M = np.zeros((n, n))
    rhs = np.zeros(n)
    for i in range(n):
        if np.isfinite(T[i]):
            # J_i - (1 - eps_i) sum F_ij J_j = eps_i sigma T_i^4
            M[i] = -(1 - eps[i]) * F[i]
            M[i, i] += 1
            rhs[i] = eps[i] * SIGMA * T[i] ** 4
        else:
            # q_i = J_i - sum F_ij J_j
            M[i] = -F[i]
            M[i, i] += 1
            rhs[i] = q[i]
    J = np.linalg.solve(M, rhs)
    G = F @ J
    qn = J - G
    Tout = T.copy()
    for i in range(n):
        if not np.isfinite(T[i]):
            Tout[i] = ((J[i] - (1 - eps[i]) * G[i]) / (eps[i] * SIGMA)) ** 0.25 if eps[i] > 0 else np.nan
    return {"J": J, "q": qn, "Q": qn * A, "T": Tout, "energy_balance": float((qn * A).sum())}


def stefan_1d(
    L: float = 1.0,
    n: int = 400,
    t_end: float = 1000.0,
    k: float = 2.0,
    rho: float = 1000.0,
    c: float = 2000.0,
    Lf: float = 3.3e5,
    Tm: float = 0.0,
    T_wall: float = 10.0,
    T0: float = 0.0,
    dT_mush: float = 0.05,
) -> dict:
    """Melting of a semi-infinite solid initially at Tm (one-phase Stefan): enthalpy / apparent-capacity method,
    implicit in time. Front position vs the Neumann solution s(t) = 2 lambda sqrt(alpha t)."""
    import scipy.sparse as sps
    import scipy.sparse.linalg as spl
    from scipy.optimize import brentq

    dx = L / n
    H = rho * c * (np.full(n, T0) - Tm)  # enthalpy relative to solid at Tm
    alpha = k / (rho * c)
    dt = 0.2 * dx * dx / alpha
    t = 0.0

    def T_of_H(Hh: np.ndarray) -> np.ndarray:
        return np.where(Hh < 0, Tm + Hh / (rho * c), np.where(Hh > rho * Lf, Tm + (Hh - rho * Lf) / (rho * c), Tm))

    main = np.full(n, 2.0)
    main[0] = 3.0
    main[-1] = 1.0
    A = sps.diags([-np.ones(n - 1), main, -np.ones(n - 1)], [-1, 0, 1]).tocsc() * k / dx**2
    while t < t_end:
        T = T_of_H(H)
        b = np.zeros(n)
        b[0] = 2 * k / dx**2 * T_wall
        # explicit enthalpy update (stable for dt <= 0.5 dx^2 / alpha)
        H = H + dt * (b - A @ T)
        t += dt
    T = T_of_H(H)
    melt = np.clip(H / (rho * Lf), 0, 1)
    s_num = float(melt.sum() * dx)
    Ste = c * (T_wall - Tm) / Lf
    lam = brentq(lambda l: l * math.exp(l * l) * erf(l) - Ste / math.sqrt(math.pi), 1e-6, 5)
    s_exact = 2 * lam * math.sqrt(alpha * t)
    _ = spl
    return {"front_numeric": s_num, "front_neumann": s_exact, "rel_error": abs(s_num - s_exact) / s_exact}


def vf_coaxial_discs(r1: float, r2: float, h: float) -> float:
    R1, R2 = r1 / h, r2 / h
    S = 1 + (1 + R2**2) / R1**2
    return 0.5 * (S - math.sqrt(S * S - 4 * (R2 / R1) ** 2))


def vf_parallel_rectangles(a: float, b: float, c: float) -> float:
    """Directly opposed identical rectangles a x b at distance c."""
    X, Y = a / c, b / c
    return (
        2
        / (math.pi * X * Y)
        * (
            math.log(math.sqrt((1 + X * X) * (1 + Y * Y) / (1 + X * X + Y * Y)))
            + X * math.sqrt(1 + Y * Y) * math.atan(X / math.sqrt(1 + Y * Y))
            + Y * math.sqrt(1 + X * X) * math.atan(Y / math.sqrt(1 + X * X))
            - X * math.atan(X)
            - Y * math.atan(Y)
        )
    )
