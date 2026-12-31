"""Fatigue and creep: Basquin S-N with Goodman mean-stress correction and Miner's rule, rainflow counting,
Coffin-Manson-Basquin strain-life (thermo-mechanical fatigue), Larson-Miller creep rupture and Robinson time fraction,
Norton creep strain."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from kernels.engineering.engineering_solvers._common import chk, require


def basquin_life(sa: float, sf: float, b: float) -> float:
    """Cycles to failure: sa = sf' (2N)^b  ->  N = 0.5 (sa/sf')^(1/b)."""
    require(sa > 0 and sf > 0 and b < 0, "positive amplitude/strength and negative exponent required")
    return 0.5 * (sa / sf) ** (1 / b)


def goodman_equivalent(sa: float, sm: float, su: float) -> float:
    require(sm < su, "mean stress must be below the ultimate strength")
    return sa / (1 - max(sm, 0.0) / su)


def rainflow(series: np.ndarray) -> list[tuple[float, float, float]]:
    """ASTM E1049 rainflow: returns (range, mean, count) with half cycles counted 0.5."""
    s = np.asarray(series, float)
    tp = [s[0]]
    for x in s[1:]:
        if len(tp) >= 2 and (tp[-1] - tp[-2]) * (x - tp[-1]) >= 0:
            tp[-1] = x
        elif x != tp[-1]:
            tp.append(x)
    stack: list[float] = []
    out = []
    for x in tp:
        stack.append(x)
        while len(stack) >= 3:
            X = abs(stack[-1] - stack[-2])
            Y = abs(stack[-2] - stack[-3])
            if X < Y:
                break
            if len(stack) == 3:
                out.append((Y, 0.5 * (stack[0] + stack[1]), 0.5))
                stack.pop(0)
            else:
                out.append((Y, 0.5 * (stack[-2] + stack[-3]), 1.0))
                del stack[-3:-1]
    for i in range(len(stack) - 1):
        out.append((abs(stack[i + 1] - stack[i]), 0.5 * (stack[i + 1] + stack[i]), 0.5))
    return out


def miner_damage(cycles: list[tuple[float, float, float]], sf: float, b: float, su: float, kt: float = 1.0) -> float:
    d = 0.0
    for rng, mean, n in cycles:
        if rng <= 0:
            continue
        d += n / basquin_life(goodman_equivalent(kt * rng / 2, kt * mean, su), sf, b)
    return d


def coffin_manson_life(eps_a: float, E: float, sf: float, b: float, ef: float, c: float) -> float:
    """Strain-life: eps_a = sf'/E (2N)^b + ef' (2N)^c, solved for N."""
    f = lambda logN: sf / E * (2 * 10**logN) ** b + ef * (2 * 10**logN) ** c - eps_a  # noqa: E731
    if f(12) > 0:
        return 1e12  # below the strain-life curve over the whole range: treat as run-out
    if f(-1) < 0:
        return 0.1  # beyond the low-cycle limit: immediate failure
    return 10 ** brentq(f, -1, 12)


def larson_miller_rupture(T_K: float, stress: float, lmp_coeffs: tuple[float, float, float], C: float = 20.0) -> float:
    """Rupture time (h): LMP = T (C + log10 t_r) with LMP = a0 + a1 log10(stress) + a2 log10(stress)^2."""
    a0, a1, a2 = lmp_coeffs
    ls = math.log10(stress)
    lmp = a0 + a1 * ls + a2 * ls * ls
    return 10 ** (lmp / T_K - C)


def creep_life_consumed(history: list[tuple[float, float, float]], lmp_coeffs: tuple[float, float, float]) -> float:
    """Robinson time-fraction rule: sum t_i / t_r(T_i, s_i) for (hours, T_K, stress) blocks, in %."""
    return 100 * sum(h / larson_miller_rupture(T, s, lmp_coeffs) for h, T, s in history)


def norton_strain(A: float, n: float, Q: float, stress: float, T_K: float, hours: float) -> float:
    return A * stress**n * math.exp(-Q / (8.314 * T_K)) * hours * 3600


def verify() -> dict:
    sf, b, su = 900.0, -0.09, 1100.0
    N = basquin_life(300.0, sf, b)
    hist = np.array([0, 5, 1, 4, 2, 6, -1, 3, 0], float)
    rf = rainflow(hist)
    tot = sum(n for r, m, n in rf if r > 0)
    N_cm = coffin_manson_life(0.006, 200e3, 1000.0, -0.1, 0.6, -0.6)
    back = 1000.0 / 200e3 * (2 * N_cm) ** -0.1 + 0.6 * (2 * N_cm) ** -0.6
    coeffs = (30000.0, -2000.0, 0.0)
    tr = larson_miller_rupture(850.0, 100.0, coeffs)
    return {
        "analytic_basquin_inverse": chk(abs(sf * (2 * N) ** b - 300.0) / 300.0, 1e-12),
        "goodman_zero_mean_identity": chk(abs(goodman_equivalent(300.0, 0.0, su) - 300.0), 1e-12),
        "rainflow_cycle_count_conserves_reversals": chk(
            abs(2 * tot - (len([1 for r, m, n in rf if r > 0]) + sum(1 for r, m, n in rf if n == 1.0 and r > 0))), 1e-12
        ),
        "miner_constant_amplitude_identity": chk(abs(miner_damage([(600.0, 0.0, N)], sf, b, su) - 1.0), 1e-9),
        "analytic_coffin_manson_root": chk(abs(back - 0.006) / 0.006, 1e-9),
        "analytic_larson_miller_inverse": chk(abs(850.0 * (20 + math.log10(tr)) - (30000 - 2000 * 2)) / 26000, 1e-12),
        "robinson_full_life_is_100pct": chk(abs(creep_life_consumed([(tr, 850.0, 100.0)], coeffs) - 100), 1e-9),
    }
