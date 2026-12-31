"""Reliability and degradation: Weibull MLE with right censoring and conditional RUL, Markov availability (CTMC),
Archard wear, power-law / linear corrosion with remaining capacity, Arrhenius insulation ageing (10-degree rule)."""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import brentq

from kernels.engineering.engineering_solvers._common import chk, require


def weibull_mle(times: np.ndarray, failed: np.ndarray) -> tuple[float, float]:
    """Two-parameter Weibull MLE with right-censored data. Returns (beta, eta)."""
    t = np.asarray(times, float)
    d = np.asarray(failed, bool)
    require(d.sum() >= 2 and (t > 0).all(), "need at least two failures and positive times")
    lt = np.log(t)

    def g(beta: float) -> float:
        tb = t**beta
        return (tb * lt).sum() / tb.sum() - 1 / beta - lt[d].mean()

    beta = brentq(g, 0.05, 50)
    eta = ((t**beta).sum() / d.sum()) ** (1 / beta)
    return beta, eta


def weibull_conditional_rul(beta: float, eta: float, age: float, p: float = 0.5) -> float:
    """Remaining life x such that P(T > age + x | T > age) = p."""
    return eta * ((age / eta) ** beta - math.log(p)) ** (1 / beta) - age


def markov_availability(Q: np.ndarray, up_states: list[int]) -> float:
    """Steady-state availability of a CTMC with generator Q (rows sum to zero)."""
    Q = np.asarray(Q, float)
    require(np.allclose(Q.sum(axis=1), 0), "generator rows must sum to zero")
    pi = null_space(Q.T)[:, 0]
    pi = pi / pi.sum()
    return float(pi[up_states].sum())


def k_out_of_n_repairable(n: int, k: int, lam: float, mu: float, crews: int = 1) -> float:
    """Birth-death CTMC: state = number failed; system up while failed <= n - k."""
    Q = np.zeros((n + 1, n + 1))
    for i in range(n + 1):
        if i < n:
            Q[i, i + 1] = (n - i) * lam
        if i > 0:
            Q[i, i - 1] = min(i, crews) * mu
        Q[i, i] = -Q[i].sum()
    return markov_availability(Q, list(range(n - k + 1)))


def archard_wear_depth(K: float, H: float, F: float, sliding_m: float, area: float) -> float:
    """Archard: V = K F s / H; depth = V / A."""
    return K * F * sliding_m / H / area


def corrosion_loss(t_years: float, A: float, n: float) -> float:
    """Power-law atmospheric corrosion (ISO 9224 form): d = A t^n (mm)."""
    return A * t_years**n


def remaining_capacity(t0_mm: float, loss_mm: float, demand_frac: float) -> float:
    """Capacity ratio of a thinned member (capacity proportional to thickness) relative to demand."""
    return max(t0_mm - loss_mm, 0) / t0_mm / demand_frac


def time_to_min_thickness(t0: float, tmin: float, A: float, n: float) -> float:
    return ((t0 - tmin) / A) ** (1 / n)


def arrhenius_life(
    L_ref_h: float, T_ref_C: float, T_C: float, Ea_eV: float | None = None, halving_K: float = 10.0
) -> float:
    """Insulation life at T: Arrhenius with activation energy, or the 10-K halving rule (Montsinger)."""
    if Ea_eV is not None:
        kB = 8.617e-5
        return L_ref_h * math.exp(Ea_eV / kB * (1 / (T_C + 273.15) - 1 / (T_ref_C + 273.15)))
    return L_ref_h * 2 ** ((T_ref_C - T_C) / halving_K)


def consumed_life(
    profile: list[tuple[float, float]], L_ref_h: float, T_ref_C: float, Ea_eV: float | None = None
) -> float:
    """Fraction of insulation life consumed by (hours, T_C) blocks, %."""
    return 100 * sum(h / arrhenius_life(L_ref_h, T_ref_C, T, Ea_eV) for h, T in profile)


def verify() -> dict:
    rng = np.random.default_rng(7)
    beta0, eta0 = 2.2, 1000.0
    t = eta0 * rng.weibull(beta0, 4000)
    c = np.minimum(t, 1500.0)
    b, e = weibull_mle(c, t < 1500.0)
    A2 = k_out_of_n_repairable(1, 1, 0.01, 0.5)
    return {
        "mle_recovers_parameters_censored": chk(max(abs(b - beta0) / beta0, abs(e - eta0) / eta0), 0.04),
        "conditional_rul_new_is_median": chk(abs(weibull_conditional_rul(2, 100, 0) - 100 * math.log(2) ** 0.5), 1e-9),
        "analytic_single_unit_availability": chk(abs(A2 - 0.5 / 0.51), 1e-12),
        "analytic_parallel_independent_crews": chk(
            abs(k_out_of_n_repairable(2, 1, 0.01, 0.5, 2) - (1 - (0.01 / 0.51) ** 2)), 1e-12
        ),
        "archard_linear_in_distance": chk(
            abs(archard_wear_depth(1e-6, 1e9, 100, 2000, 1e-4) - 2 * archard_wear_depth(1e-6, 1e9, 100, 1000, 1e-4)),
            1e-18,
        ),
        "corrosion_inverse_time": chk(
            abs(corrosion_loss(time_to_min_thickness(10, 7, 0.08, 0.6), 0.08, 0.6) - 3), 1e-9
        ),
        "ten_degree_rule": chk(abs(arrhenius_life(20000, 110, 120) - 10000), 1e-9),
        "arrhenius_reference_identity": chk(abs(arrhenius_life(20000, 110, 110, 1.1) - 20000), 1e-9),
    }
