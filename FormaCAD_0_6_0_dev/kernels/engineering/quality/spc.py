"""Statistical process control: control charts with run rules, ANOVA, process capability, DPMO and sigma level
(gap items 35, 36 and 38).

Charts
    X-bar/R and X-bar/S (subgroups), I-MR (individuals), p and u charts, EWMA and tabular CUSUM.
    Constants A2, D3, D4, A3, B3, B4, d2, c4 from the standard tables (ASTM E2587 / Montgomery Appendix VI).
    Rules: Western Electric 1-4 and Nelson 5-8 on standardised values.
    Traditional:  Shewhart X-bar chart with the 3-sigma rule only.
    Upgraded:     EWMA or CUSUM with run rules, which detect small sustained shifts (average run length is far shorter
                  for a 1-sigma shift).

ANOVA
    One-way (F test, Tukey HSD with the studentised-range distribution) and two-way with replication and interaction.

Capability and Six Sigma
    Cp, Cpk, Pp, Ppk, Cpm; DPMO, yield and sigma level (with the conventional 1.5-sigma shift); rolled throughput yield.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

# n: (A2, D3, D4, d2, A3, B3, B4, c4)
_C = {
    2: (1.880, 0, 3.267, 1.128, 2.659, 0, 3.267, 0.7979),
    3: (1.023, 0, 2.574, 1.693, 1.954, 0, 2.568, 0.8862),
    4: (0.729, 0, 2.282, 2.059, 1.628, 0, 2.266, 0.9213),
    5: (0.577, 0, 2.114, 2.326, 1.427, 0, 2.089, 0.9400),
    6: (0.483, 0, 2.004, 2.534, 1.287, 0.030, 1.970, 0.9515),
    7: (0.419, 0.076, 1.924, 2.704, 1.182, 0.118, 1.882, 0.9594),
    8: (0.373, 0.136, 1.864, 2.847, 1.099, 0.185, 1.815, 0.9650),
    9: (0.337, 0.184, 1.816, 2.970, 1.032, 0.239, 1.761, 0.9693),
    10: (0.308, 0.223, 1.777, 3.078, 0.975, 0.284, 1.716, 0.9727),
}


class SPCError(ValueError):
    pass


def xbar_r(subgroups) -> dict:
    X = np.asarray(subgroups, float)
    m, n = X.shape
    if n not in _C:
        raise SPCError("subgroup size must be 2 to 10 for X-bar/R")
    A2, D3, D4, d2 = _C[n][:4]
    xb, R = X.mean(1), X.max(1) - X.min(1)
    xbb, Rb = xb.mean(), R.mean()
    lim = {"xbar": (xbb - A2 * Rb, xbb, xbb + A2 * Rb), "range": (D3 * Rb, Rb, D4 * Rb)}
    sigma = Rb / d2
    return {
        "limits": lim,
        "points": xb,
        "ranges": R,
        "sigma_within": sigma,
        "out_of_control": [
            int(i) for i in np.where((xb > lim["xbar"][2]) | (xb < lim["xbar"][0]) | (R > lim["range"][2]))[0]
        ],
        "rules": run_rules((xb - xbb) / (sigma / math.sqrt(n))),
    }


def xbar_s(subgroups) -> dict:
    X = np.asarray(subgroups, float)
    m, n = X.shape
    A3, B3, B4, c4 = _C[n][4:]
    xb, S = X.mean(1), X.std(1, ddof=1)
    xbb, Sb = xb.mean(), S.mean()
    return {
        "limits": {"xbar": (xbb - A3 * Sb, xbb, xbb + A3 * Sb), "s": (B3 * Sb, Sb, B4 * Sb)},
        "points": xb,
        "s": S,
        "sigma_within": Sb / c4,
    }


def imr(x) -> dict:
    x = np.asarray(x, float)
    mr = np.abs(np.diff(x))
    mrb = mr.mean()
    sigma = mrb / 1.128
    c = x.mean()
    return {
        "limits": {"x": (c - 3 * sigma, c, c + 3 * sigma), "mr": (0, mrb, 3.267 * mrb)},
        "sigma": sigma,
        "rules": run_rules((x - c) / sigma),
    }


def p_chart(defectives, sizes) -> dict:
    d, n = np.asarray(defectives, float), np.asarray(sizes, float)
    pb = d.sum() / n.sum()
    s = np.sqrt(pb * (1 - pb) / n)
    p = d / n
    return {
        "p": p,
        "center": pb,
        "ucl": pb + 3 * s,
        "lcl": np.maximum(0, pb - 3 * s),
        "out_of_control": [int(i) for i in np.where((p > pb + 3 * s) | (p < np.maximum(0, pb - 3 * s)))[0]],
    }


def u_chart(defects, units) -> dict:
    c, n = np.asarray(defects, float), np.asarray(units, float)
    ub = c.sum() / n.sum()
    s = np.sqrt(ub / n)
    u = c / n
    return {"u": u, "center": ub, "ucl": ub + 3 * s, "lcl": np.maximum(0, ub - 3 * s)}


def ewma(x, mu0: float, sigma: float, lam: float = 0.2, L: float = 2.86) -> dict:
    x = np.asarray(x, float)
    z = np.empty_like(x)
    prev = mu0
    for i, v in enumerate(x):
        prev = lam * v + (1 - lam) * prev
        z[i] = prev
    k = np.arange(1, len(x) + 1)
    w = sigma * L * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * k)))
    sig = [int(i) for i in np.where(np.abs(z - mu0) > w)[0]]
    return {"z": z, "ucl": mu0 + w, "lcl": mu0 - w, "signals": sig, "first_signal": sig[0] if sig else None}


def cusum(x, mu0: float, sigma: float, k: float = 0.5, h: float = 5.0) -> dict:
    x = (np.asarray(x, float) - mu0) / sigma
    cp = cm = 0.0
    CP, CM, sig = [], [], []
    for i, v in enumerate(x):
        cp = max(0.0, v - k + cp)
        cm = max(0.0, -v - k + cm)
        CP.append(cp)
        CM.append(cm)
        if cp > h or cm > h:
            sig.append(i)
    return {"c_plus": np.array(CP), "c_minus": np.array(CM), "signals": sig, "first_signal": sig[0] if sig else None}


def run_rules(z) -> dict:
    """Western Electric rules 1-4 and Nelson rules 5-8 on standardised points z (in sigma units)."""
    z = np.asarray(z, float)
    n = len(z)
    hits = {f"rule{i}": [] for i in range(1, 9)}
    for i in range(n):
        if abs(z[i]) > 3:
            hits["rule1"].append(i)
        if i >= 2:
            w = z[i - 2 : i + 1]
            if (w > 2).sum() >= 2 or (w < -2).sum() >= 2:
                hits["rule2"].append(i)
        if i >= 4:
            w = z[i - 4 : i + 1]
            if (w > 1).sum() >= 4 or (w < -1).sum() >= 4:
                hits["rule3"].append(i)
        if i >= 7:
            w = z[i - 7 : i + 1]
            if (w > 0).all() or (w < 0).all():
                hits["rule4"].append(i)
        if i >= 5:
            d = np.diff(z[i - 5 : i + 1])
            if (d > 0).all() or (d < 0).all():
                hits["rule5"].append(i)
        if i >= 13:
            d = np.sign(np.diff(z[i - 13 : i + 1]))
            if np.all(d[1:] * d[:-1] < 0):
                hits["rule6"].append(i)
        if i >= 14 and (np.abs(z[i - 14 : i + 1]) < 1).all():
            hits["rule7"].append(i)
        if (
            i >= 7
            and (np.abs(z[i - 7 : i + 1]) > 1).all()
            and ((z[i - 7 : i + 1] > 0).any() and (z[i - 7 : i + 1] < 0).any())
        ):
            hits["rule8"].append(i)
    return {k: v for k, v in hits.items() if v}


def arl(chart: str, shift_sigma: float, reps: int = 2000, seed: int = 1, n: int = 1, **kw) -> float:
    """Average run length by simulation for a mean shift of `shift_sigma` (process sigma units)."""
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(reps):
        i = 0
        if chart == "shewhart":
            while True:
                i += 1
                if abs(rng.normal(shift_sigma * math.sqrt(n), 1.0)) > 3:
                    break
                if i > 20000:
                    break
        else:
            z = cp = cm = 0.0
            lam, L = kw.get("lam", 0.2), kw.get("L", 2.86)
            k, h = kw.get("k", 0.5), kw.get("h", 5.0)
            while True:
                i += 1
                v = rng.normal(shift_sigma, 1.0)
                if chart == "ewma":
                    z = lam * v + (1 - lam) * z
                    if abs(z) > L * math.sqrt(lam / (2 - lam)):
                        break
                else:
                    cp = max(0, v - k + cp)
                    cm = max(0, -v - k + cm)
                    if cp > h or cm > h:
                        break
                if i > 20000:
                    break
        runs.append(i)
    return float(np.mean(runs))


# ---------------------------------------------------------------------- ANOVA
def anova_oneway(*groups) -> dict:
    g = [np.asarray(x, float) for x in groups]
    k = len(g)
    N = sum(len(x) for x in g)
    grand = np.concatenate(g).mean()
    ssb = sum(len(x) * (x.mean() - grand) ** 2 for x in g)
    ssw = sum(((x - x.mean()) ** 2).sum() for x in g)
    dfb, dfw = k - 1, N - k
    msb, msw = ssb / dfb, ssw / dfw
    F = msb / msw
    p = float(stats.f.sf(F, dfb, dfw))
    # Tukey HSD (Tukey-Kramer for unequal n)
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            se = math.sqrt(msw / 2 * (1 / len(g[i]) + 1 / len(g[j])))
            q = abs(g[i].mean() - g[j].mean()) / se
            pq = float(stats.studentized_range.sf(q, k, dfw))
            pairs.append({"groups": (i, j), "diff": float(g[i].mean() - g[j].mean()), "q": q, "p": pq})
    return {
        "F": F,
        "p": p,
        "df": (dfb, dfw),
        "ss_between": ssb,
        "ss_within": ssw,
        "eta_squared": ssb / (ssb + ssw),
        "tukey": pairs,
    }


def anova_twoway(data) -> dict:
    """data[a][b] = list of replicates (balanced design)."""
    Y = np.asarray(data, float)  # shape (a, b, r)
    a, b, r = Y.shape
    gm = Y.mean()
    A = Y.mean((1, 2))
    B = Y.mean((0, 2))
    AB = Y.mean(2)
    ssa = b * r * ((A - gm) ** 2).sum()
    ssb = a * r * ((B - gm) ** 2).sum()
    ssab = r * ((AB - A[:, None] - B[None, :] + gm) ** 2).sum()
    sse = ((Y - AB[:, :, None]) ** 2).sum()
    dfa, dfb, dfab, dfe = a - 1, b - 1, (a - 1) * (b - 1), a * b * (r - 1)
    mse = sse / dfe
    out = {}
    for name, ss, df in (("A", ssa, dfa), ("B", ssb, dfb), ("AB", ssab, dfab)):
        F = (ss / df) / mse
        out[name] = {"SS": ss, "df": df, "F": F, "p": float(stats.f.sf(F, df, dfe))}
    out["error"] = {"SS": sse, "df": dfe}
    return out


# ---------------------------------------------------------------------- capability and six sigma
def capability(
    x, lsl: float | None, usl: float | None, target: float | None = None, sigma_within: float | None = None
) -> dict:
    x = np.asarray(x, float)
    mu, s_all = x.mean(), x.std(ddof=1)
    s_w = sigma_within if sigma_within else s_all
    out = {"mean": mu, "sigma_overall": s_all, "sigma_within": s_w}
    if lsl is not None and usl is not None:
        out["Cp"] = (usl - lsl) / (6 * s_w)
        out["Pp"] = (usl - lsl) / (6 * s_all)
    c = []
    p = []
    if usl is not None:
        c.append((usl - mu) / (3 * s_w))
        p.append((usl - mu) / (3 * s_all))
    if lsl is not None:
        c.append((mu - lsl) / (3 * s_w))
        p.append((mu - lsl) / (3 * s_all))
    out["Cpk"], out["Ppk"] = min(c), min(p)
    if target is not None and lsl is not None and usl is not None:
        out["Cpm"] = (usl - lsl) / (6 * math.sqrt(s_all**2 + (mu - target) ** 2))
    frac = (stats.norm.sf((usl - mu) / s_all) if usl is not None else 0) + (
        stats.norm.cdf((lsl - mu) / s_all) if lsl is not None else 0
    )
    out["expected_ppm"] = float(frac * 1e6)
    return out


def dpmo(defects: int, units: int, opportunities: int) -> float:
    return defects / (units * opportunities) * 1e6


def sigma_level(dpmo_value: float, shift: float = 1.5) -> float:
    """Short-term sigma level with the conventional 1.5-sigma long-term shift (3.4 DPMO -> 6.0)."""
    return float(stats.norm.isf(dpmo_value / 1e6) + shift)


def dpmo_from_sigma(sigma: float, shift: float = 1.5) -> float:
    return float(stats.norm.sf(sigma - shift) * 1e6)


def rolled_throughput_yield(yields) -> float:
    return float(np.prod(yields))


def verify() -> dict:
    out = {}
    # Montgomery Example 6.1 piston-ring style data: synthetic but checks constants and limits
    rng = np.random.default_rng(7)
    X = rng.normal(74.0, 0.01, (25, 5))
    xr = xbar_r(X)
    Rb = (X.max(1) - X.min(1)).mean()
    out["xbar_ucl_check"] = abs(xr["limits"]["xbar"][2] - (X.mean() + 0.577 * Rb)) < 1e-12
    # sigma level: 3.4 DPMO -> 6.0 sigma, 66,807 DPMO -> 3.0 sigma
    out["sigma_6"] = sigma_level(3.4)
    out["sigma_3"] = sigma_level(66807)
    # ANOVA against scipy.stats.f_oneway
    g = [rng.normal(m, 1, 12) for m in (10, 10.5, 12)]
    a1 = anova_oneway(*g)
    ref = stats.f_oneway(*g)
    out["anova_F_err"] = abs(a1["F"] - ref.statistic)
    # ARL: 1-sigma shift, n=1: Shewhart ARL ~ 43.9, EWMA(0.2, 2.86) ~ 10.3 (Montgomery Table 9.11)
    out["arl_shewhart_1sigma"] = arl("shewhart", 1.0, reps=1500)
    out["arl_ewma_1sigma"] = arl("ewma", 1.0, reps=1500)
    out["arl_cusum_1sigma"] = arl("cusum", 1.0, reps=1500)  # Montgomery: 10.4 for k=0.5, h=5
    cap = capability(rng.normal(10, 0.1, 500), 9.7, 10.3)
    out["Cp"] = cap["Cp"]
    out["pass"] = (
        out["xbar_ucl_check"]
        and abs(out["sigma_6"] - 6.0) < 0.01
        and abs(out["sigma_3"] - 3.0) < 0.01
        and out["anova_F_err"] < 1e-9
        and 38 < out["arl_shewhart_1sigma"] < 50
        and 8.5 < out["arl_ewma_1sigma"] < 12.5
        and 9 < out["arl_cusum_1sigma"] < 12.5
        and 0.9 < cap["Cp"] < 1.1
    )
    return out
