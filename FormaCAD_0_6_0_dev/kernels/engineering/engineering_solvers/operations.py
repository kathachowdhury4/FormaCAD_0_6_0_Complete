"""Operations and production: Erlang-C queue with discrete-event simulation cross-check, tolerance stack-up
(worst case, RSS, Monte Carlo), process capability (Cp/Cpk, drift), PV energy yield (POA, cell temperature, losses),
constrained sizing optimisation (SLSQP) for lightweighting."""

from __future__ import annotations

import heapq
import math

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from kernels.engineering.engineering_solvers._common import chk, require


def erlang_c(lam: float, mu: float, c: int) -> dict:
    a = lam / mu
    require(a < c, "utilisation must be below 1 (lambda < c mu)")
    s = sum(a**k / math.factorial(k) for k in range(c))
    top = a**c / math.factorial(c) * c / (c - a)
    pw = top / (s + top)
    wq = pw / (c * mu - lam)
    return {"P_wait": pw, "Wq": wq, "W": wq + 1 / mu, "rho": a / c}


def servers_for_target(lam: float, mu: float, wq_target: float) -> int:
    c = max(1, math.ceil(lam / mu + 1e-9))
    while erlang_c(lam, mu, c)["Wq"] > wq_target:
        c += 1
    return c


def des_queue(lam: float, mu: float, c: int, n_customers: int = 50000, seed: int = 1) -> float:
    """M/M/c discrete-event simulation; mean wait in queue."""
    rng = np.random.default_rng(seed)
    arr = np.cumsum(rng.exponential(1 / lam, n_customers))
    svc = rng.exponential(1 / mu, n_customers)
    free = [0.0] * c
    heapq.heapify(free)
    w = 0.0
    for a, s in zip(arr, svc):
        f = heapq.heappop(free)
        start = max(a, f)
        w += start - a
        heapq.heappush(free, start + s)
    return w / n_customers


def tolerance_stack(
    nominals: np.ndarray, tols: np.ndarray, signs: np.ndarray, n_mc: int = 200000, seed: int = 0
) -> dict:
    """Linear stack; tol = +/- 3 sigma symmetric. Returns gap nominal, WC, RSS (3 sigma) and MC 3 sigma."""
    nom = float(np.dot(signs, nominals))
    wc = float(np.dot(np.abs(signs), tols))
    rss = float(math.sqrt(np.dot(signs**2, tols**2)))
    rng = np.random.default_rng(seed)
    samp = rng.normal(nominals, tols / 3, (n_mc, len(nominals))) @ signs
    return {"nominal": nom, "worst_case": wc, "rss": rss, "mc_3sigma": float(3 * samp.std())}


def capability(x: np.ndarray, lsl: float, usl: float) -> dict:
    x = np.asarray(x, float)
    mu, s = x.mean(), x.std(ddof=1)
    cpk = min(usl - mu, mu - lsl) / (3 * s)
    ppm = (norm.sf((usl - mu) / s) + norm.cdf((lsl - mu) / s)) * 1e6
    return {"Cp": (usl - lsl) / (6 * s), "Cpk": cpk, "ppm": ppm, "mean": mu, "sigma": s}


def drift_rate(t: np.ndarray, x: np.ndarray) -> float:
    return float(np.polyfit(np.asarray(t, float), np.asarray(x, float), 1)[0])


def pv_yield(
    ghi: np.ndarray,
    t_amb: np.ndarray,
    kwp: float,
    gamma: float = -0.0035,
    noct: float = 45.0,
    transposition: float = 1.1,
    losses: float = 0.14,
    dt_h: float = 1.0,
) -> dict:
    """PVWatts-style yield: POA = k_t GHI; T_cell = T_a + (NOCT - 20)/800 * POA; P = kWp POA/1000 (1+gamma dT)(1-L)."""
    poa = transposition * np.asarray(ghi, float)
    tc = np.asarray(t_amb, float) + (noct - 20) / 800 * poa
    p = kwp * poa / 1000 * (1 + gamma * (tc - 25)) * (1 - losses)
    e = float(np.clip(p, 0, None).sum() * dt_h)
    ref = float((kwp * poa / 1000).sum() * dt_h)
    return {"energy_kWh": e, "performance_ratio": e / ref if ref > 0 else float("nan"), "specific_yield": e / kwp}


def pv_yield_daily(
    ghi_kwh_m2: np.ndarray, t_module: np.ndarray, kwp: float, gamma: float, losses: float = 0.14
) -> np.ndarray:
    """Daily energy (kWh) from daily plane irradiation (kWh/m2) and mean module temperature."""
    return kwp * np.asarray(ghi_kwh_m2, float) * (1 + gamma * (np.asarray(t_module, float) - 25)) * (1 - losses)


def fit_losses(actual_kwh: np.ndarray, ghi_kwh_m2: np.ndarray, t_module: np.ndarray, kwp: float, gamma: float) -> float:
    ideal = pv_yield_daily(ghi_kwh_m2, t_module, kwp, gamma, 0.0)
    ok = ideal > 0
    return float(1 - np.median(np.asarray(actual_kwh, float)[ok] / ideal[ok]))


def surrogate_optimise(
    X: np.ndarray, mass: np.ndarray, resp: np.ndarray, bounds: list[tuple[float, float]], limit: float
) -> dict:
    """Fit log-linear response surfaces mass(x), resp(x) to prototype data and minimise mass s.t. resp <= limit."""
    X = np.asarray(X, float)
    A = np.c_[np.ones(len(X)), np.log(X)]
    cm = np.linalg.lstsq(A, np.log(mass), rcond=None)[0]
    cr = np.linalg.lstsq(A, np.log(resp), rcond=None)[0]
    f = lambda c, x: float(np.exp(c[0] + np.log(x) @ c[1:]))  # noqa: E731
    x0 = (
        X[np.argmin(np.where(np.asarray(resp) <= limit, mass, np.inf))]
        if (np.asarray(resp) <= limit).any()
        else X.mean(0)
    )
    r = minimize(
        lambda x: f(cm, x),
        x0,
        bounds=bounds,
        method="SLSQP",
        constraints=[{"type": "ineq", "fun": lambda x: 1 - f(cr, x) / limit}],
    )
    return {
        "x": r.x.tolist(),
        "mass": f(cm, r.x),
        "resp": f(cr, r.x),
        "success": bool(r.success),
        "fit_r2_mass": float(1 - np.var(np.log(mass) - A @ cm) / np.var(np.log(mass))),
    }


def size_beam_min_mass(
    L: float,
    M: float,
    E: float,
    rho: float,
    fy: float,
    defl_lim: float,
    q: float,
    b_bounds: tuple[float, float] = (0.01, 0.5),
    h_bounds: tuple[float, float] = (0.01, 1.0),
) -> dict:
    """Minimise mass of a rectangular simply-supported beam subject to bending stress and deflection limits."""

    def mass(x: np.ndarray) -> float:
        return rho * x[0] * x[1] * L

    cons = [
        {"type": "ineq", "fun": lambda x: 1 - M / (x[0] * x[1] ** 2 / 6) / fy},
        {"type": "ineq", "fun": lambda x: 1 - 5 * q * L**4 / (384 * E * x[0] * x[1] ** 3 / 12) / defl_lim},
        {"type": "ineq", "fun": lambda x: 10 * x[0] - x[1]},
    ]
    r = minimize(mass, [0.1, 0.3], bounds=[b_bounds, h_bounds], constraints=cons, method="SLSQP")
    return {"b": float(r.x[0]), "h": float(r.x[1]), "mass": float(r.fun), "success": bool(r.success)}


def verify() -> dict:
    ec = erlang_c(8.0, 1.0, 10)
    sim = des_queue(8.0, 1.0, 10, 200000)
    st = tolerance_stack(np.array([50.0, 20.0, 29.5]), np.array([0.1, 0.05, 0.08]), np.array([1, -1, -1.0]))
    rng = np.random.default_rng(5)
    x = rng.normal(10.0, 0.1, 100000)
    cap = capability(x, 9.7, 10.3)
    pv = pv_yield(np.full(10, 800.0), np.full(10, 20.0), 10.0, noct=45.0, losses=0.0, transposition=1.0)
    opt = size_beam_min_mass(6.0, 50e3, 210e9, 7850, 275e6, 6.0 / 250, 11e3)
    b, h = opt["b"], opt["h"]
    util = max(50e3 / (b * h * h / 6) / 275e6, 5 * 11e3 * 6**4 / (384 * 210e9 * b * h**3 / 12) / (6 / 250))
    return {
        "analytic_mm1_limit": chk(abs(erlang_c(0.5, 1.0, 1)["Wq"] - 0.5 / (1 * 0.5)), 1e-12),
        "des_matches_erlang_c": chk(abs(sim - ec["Wq"]) / ec["Wq"], 0.08),
        "mc_matches_rss": chk(abs(st["mc_3sigma"] - st["rss"]) / st["rss"], 0.01),
        "rss_not_above_worst_case": chk(st["rss"], st["worst_case"]),
        "capability_unit_cp": chk(abs(cap["Cp"] - 1.0), 0.01),
        "analytic_pv_at_noct_temperature": chk(
            abs(pv["energy_kWh"] - 10 * 0.8 * 10 * (1 - 0.0035 * (20 + 25 - 25))), 1e-9
        ),
        "pv_daily_reference_identity": chk(
            abs(pv_yield_daily(np.array([5.0]), np.array([25.0]), 10, -0.004, 0.1)[0] - 45), 1e-12
        ),
        "surrogate_recovers_power_law_optimum": chk(_surr_check(), 1e-3),
        "optimum_constraint_active": chk(abs(util - 1.0), 1e-4),
    }


def _surr_check() -> float:
    rng = np.random.default_rng(2)
    X = rng.uniform(2, 10, (30, 2))
    m = X[:, 0] * X[:, 1]
    st = 1000 / (X[:, 0] * X[:, 1] ** 2)
    r = surrogate_optimise(X, m, st, [(2, 10), (2, 10)], 5.0)
    return abs(r["resp"] - 5.0) / 5.0
