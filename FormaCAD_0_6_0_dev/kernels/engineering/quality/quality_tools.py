"""Quality engineering tools (closes G371, G372, G379, G380, G381, G383, G384, G385).

western_electric(x, mu, sigma)     rules 1-4 on a stream; returns violations by rule
gauge_rr_anova(data)               crossed parts x operators x trials ANOVA: repeatability, reproducibility, %GRR, ndc
fractional_factorial(k, gens)      2^(k-p) design from generators, defining relation, resolution, aliases
estimate_effects(X, y)             main effects / interactions by contrasts
ccd(k, alpha)                      central composite design + quadratic response-surface fit
tolerance_stack_mc(funcs, tol)     Monte Carlo of a nonlinear 3-D assembly gap vs linearised RSS / worst case
warranty_forecast(sales, beta, eta, months)  expected returns per month from a Weibull life model
Workflow                           FRACAS and 8D/CAPA lifecycles with mandatory fields and audit trail
supplier_scorecard(...)            weighted quality/delivery/cost scoring with grade bands
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.stats import norm, weibull_min


def western_electric(x, mu, sigma):
    z = (np.asarray(x) - mu) / sigma
    n = len(z)
    v = {1: [], 2: [], 3: [], 4: []}
    for i in range(n):
        if abs(z[i]) > 3:
            v[1].append(i)
        if i >= 2:
            w = z[i - 2 : i + 1]
            if (w > 2).sum() >= 2 or (w < -2).sum() >= 2:
                v[2].append(i)
        if i >= 4:
            w = z[i - 4 : i + 1]
            if (w > 1).sum() >= 4 or (w < -1).sum() >= 4:
                v[3].append(i)
        if i >= 7:
            w = z[i - 7 : i + 1]
            if (w > 0).all() or (w < 0).all():
                v[4].append(i)
    return v


def gauge_rr_anova(Y):
    """Y[part, operator, trial]."""
    p, o, r = Y.shape
    gm = Y.mean()
    mp = Y.mean((1, 2))
    mo = Y.mean((0, 2))
    mpo = Y.mean(2)
    SSp = o * r * np.sum((mp - gm) ** 2)
    SSo = p * r * np.sum((mo - gm) ** 2)
    SSpo = r * np.sum((mpo - mp[:, None] - mo[None, :] + gm) ** 2)
    SSe = np.sum((Y - mpo[:, :, None]) ** 2)
    MSp, MSo, MSpo, MSe = SSp / (p - 1), SSo / (o - 1), SSpo / ((p - 1) * (o - 1)), SSe / (p * o * (r - 1))
    rep = MSe
    inter = max((MSpo - MSe) / r, 0)
    oper = max((MSo - MSpo) / (p * r), 0)
    part = max((MSp - MSpo) / (o * r), 0)
    grr = rep + inter + oper
    tot = grr + part
    return {
        "repeatability": rep,
        "operator": oper,
        "interaction": inter,
        "part": part,
        "pct_grr": 100 * math.sqrt(grr / tot),
        "ndc": int(1.41 * math.sqrt(part / grr)),
    }


def fractional_factorial(k, gens):
    """gens: {'E': 'ABCD'} etc. Base factors are the first k - p letters."""
    letters = [chr(65 + i) for i in range(k)]
    base = letters[: k - len(gens)]
    runs = np.array(list(itertools.product([-1, 1], repeat=len(base))))[:, ::-1]
    cols = {b: runs[:, i] for i, b in enumerate(base)}
    for g, word in gens.items():
        cols[g] = np.prod([cols[c] for c in word], axis=0)
    X = np.c_[tuple(cols[l] for l in letters)]
    words = [frozenset(w + g) for g, w in gens.items()]
    rel = set()
    for rr in range(1, len(words) + 1):
        for combo in itertools.combinations(words, rr):
            s = frozenset()
            for w in combo:
                s = s ^ w
            rel.add(s)
    res = min(len(w) for w in rel)
    return X, letters, sorted("".join(sorted(w)) for w in rel), res


def estimate_effects(X, y, labels):
    out = {l: float(2 * np.mean(X[:, i] * y)) for i, l in enumerate(labels)}
    for i, j in itertools.combinations(range(len(labels)), 2):
        out[labels[i] + labels[j]] = float(2 * np.mean(X[:, i] * X[:, j] * y))
    return out


def ccd(k, alpha=None, center=4):
    alpha = alpha or (2**k) ** 0.25
    F = np.array(list(itertools.product([-1, 1], repeat=k)), float)
    A = np.vstack([v for i in range(k) for v in (alpha * np.eye(k)[i], -alpha * np.eye(k)[i])])
    return np.vstack([F, A, np.zeros((center, k))])


def quad_fit(X, y):
    k = X.shape[1]
    cols = [np.ones(len(X))] + [X[:, i] for i in range(k)] + [X[:, i] * X[:, j] for i in range(k) for j in range(i, k)]
    return np.linalg.lstsq(np.c_[tuple(cols)], y, rcond=None)[0]


def tolerance_stack_mc(gap_fn, nominal, tol_sd, n=400000, seed=0):
    rng = np.random.default_rng(seed)
    x = nominal + rng.standard_normal((n, len(nominal))) * tol_sd
    g = gap_fn(x.T)
    h = 1e-6
    grad = np.array(
        [
            (gap_fn((nominal + h * e)[:, None]) - gap_fn((nominal - h * e)[:, None]))[0] / (2 * h)
            for e in np.eye(len(nominal))
        ]
    )
    return {
        "mc_mean": float(g.mean()),
        "mc_sd": float(g.std()),
        "rss_sd": float(np.sqrt(np.sum((grad * tol_sd) ** 2))),
        "worst_case": float(np.sum(np.abs(grad) * 3 * tol_sd)),
        "p_interference": float(np.mean(g < 0)),
    }


def warranty_forecast(sales, beta, eta, months):
    """Expected returns in each calendar month from monthly sales cohorts (age in months), Weibull life."""
    F = lambda t: 1 - np.exp(-((np.maximum(t, 0) / eta) ** beta))
    ret = np.zeros(months)
    for m in range(months):
        for c, s in enumerate(sales[: m + 1]):
            age0, age1 = m - c, m - c + 1
            ret[m] += s * (F(age1) - F(age0))
    return ret


class Workflow:
    FRACAS = {
        "states": ["reported", "analysed", "corrective_action", "verified", "closed"],
        "required": {"analysed": ["root_cause"], "corrective_action": ["action", "owner"], "verified": ["evidence"]},
    }
    EIGHT_D = {
        "states": [
            "D1_team",
            "D2_problem",
            "D3_containment",
            "D4_root_cause",
            "D5_actions",
            "D6_implement",
            "D7_prevent",
            "D8_close",
        ],
        "required": {
            "D2_problem": ["description"],
            "D3_containment": ["containment"],
            "D4_root_cause": ["root_cause"],
            "D5_actions": ["action"],
            "D6_implement": ["evidence"],
            "D7_prevent": ["systemic_fix"],
        },
    }

    def __init__(self, kind):
        self.spec = kind
        self.state = kind["states"][0]
        self.fields = {}
        self.log = [("created", self.state)]

    def advance(self, **fields):
        self.fields.update(fields)
        i = self.spec["states"].index(self.state)
        if i + 1 >= len(self.spec["states"]):
            raise ValueError("already closed")
        nxt = self.spec["states"][i + 1]
        missing = [f for f in self.spec["required"].get(nxt, []) if not self.fields.get(f)]
        if missing:
            raise ValueError(f"cannot enter {nxt}: missing {missing}")
        self.state = nxt
        self.log.append(("advance", nxt))
        return self.state


def supplier_scorecard(ppm, otd, cost_index, weights=(0.5, 0.3, 0.2)):
    q = max(0.0, 100 - ppm / 50)
    d = 100 * otd
    c = max(0.0, min(100.0, 200 - 100 * cost_index))
    s = weights[0] * q + weights[1] * d + weights[2] * c
    return {"score": s, "grade": "A" if s >= 90 else "B" if s >= 75 else "C" if s >= 60 else "D"}


def verify() -> dict:
    rng = np.random.default_rng(0)
    out = {}
    x = rng.standard_normal(2_000_000)
    v = western_electric(x[:200000], 0, 1)
    r1 = len(v[1]) / 200000
    out["rule1_rate"] = (r1, 2 * norm.sf(3))
    flag = lambda v_, n: len(set().union(*map(set, v_.values()))) / n
    a0 = flag(western_electric(rng.standard_normal(20000), 0, 1), 20000)
    a1 = flag(western_electric(rng.standard_normal(20000) + 1.5, 0, 1), 20000)
    out["flag_rate_in_control_vs_shift"] = (a0, a1)
    out["shift_detected"] = a1 > 10 * a0
    p, o, rr = 30, 4, 4
    parts = rng.normal(0, 3.0, p)
    ops = rng.normal(0, 0.5, o)
    Y = parts[:, None, None] + ops[None, :, None] + rng.normal(0, 0.4, (p, o, rr))
    g = gauge_rr_anova(Y)
    out["grr"] = g
    X, labels, rel, res = fractional_factorial(5, {"E": "ABCD"})
    beta = {"A": 3.0, "B": -2.0, "C": 1.0, "D": 0.5, "E": 1.5}
    y = 10 + sum(beta[l] / 2 * X[:, i] for i, l in enumerate(labels)) + 0.8 / 2 * X[:, 0] * X[:, 1]
    eff = estimate_effects(X, y, labels)
    out["doe"] = {"resolution": res, "relation": rel, "effects": {k: eff[k] for k in labels + ["AB"]}}
    D = ccd(2)
    yq = 5 + 2 * D[:, 0] - D[:, 1] + 0.5 * D[:, 0] ** 2 + 0.3 * D[:, 0] * D[:, 1] - 0.7 * D[:, 1] ** 2
    cq = quad_fit(D, yq)
    out["ccd_coef"] = cq.round(10).tolist()
    gap = lambda q: q[0] - q[1] * np.cos(q[3]) - q[2]
    ts = tolerance_stack_mc(gap, np.array([50.0, 30.0, 19.5, 0.0]), np.array([0.05, 0.04, 0.03, 0.002]))
    out["tolerance"] = ts
    ret = warranty_forecast([1000] * 24, 1.3, 120.0, 24)
    sims = []
    for s in range(20):
        r2 = np.random.default_rng(100 + s)
        cnt = np.zeros(24)
        for c in range(24):
            life = weibull_min.rvs(1.3, scale=120.0, size=1000, random_state=r2)
            m = (c + np.floor(life)).astype(int)
            m = m[m < 24]
            np.add.at(cnt, m, 1)
        sims.append(cnt)
    out["warranty"] = (float(ret.sum()), float(np.mean(sims, 0).sum()))
    wf = Workflow(Workflow.FRACAS)
    blocked = False
    try:
        wf.advance()
    except ValueError:
        blocked = True
    wf.advance(root_cause="cracked solder joint")
    wf.advance(action="reflow profile change", owner="QE")
    wf.advance(evidence="200 h HALT pass")
    wf.advance()
    e8 = Workflow(Workflow.EIGHT_D)
    for f in (
        {"description": "leak"},
        {"containment": "100% test"},
        {"root_cause": "seal"},
        {"action": "new seal"},
        {"evidence": "PPAP"},
        {"systemic_fix": "FMEA update"},
        {},
    ):
        e8.advance(**f)
    out["workflows"] = (blocked, wf.state, e8.state)
    sc = supplier_scorecard(250, 0.97, 1.02)
    out["scorecard"] = sc
    out["pass"] = bool(
        abs(r1 / out["rule1_rate"][1] - 1) < 0.1
        and out["shift_detected"]
        and abs(g["repeatability"] / 0.16 - 1) < 0.1
        and abs(g["part"] / 9.0 - 1) < 0.5
        and res == 5
        and all(abs(eff[l] - beta[l]) < 1e-12 for l in labels)
        and abs(eff["AB"] - 0.8) < 1e-12
        and np.allclose(cq, [5, 2, -1, 0.5, 0.3, -0.7], atol=1e-10)
        and abs(ts["mc_sd"] / ts["rss_sd"] - 1) < 0.01
        and abs(out["warranty"][0] / out["warranty"][1] - 1) < 0.02
        and blocked
        and wf.state == "closed"
        and e8.state == "D8_close"
    )
    return out
