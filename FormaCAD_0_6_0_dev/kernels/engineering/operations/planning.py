"""Operations planning and management science (gap items 29, 41, 42, 43, 47, 48, 50, 51).

29  Maintenance policy: age replacement (Barlow-Proschan) and block replacement cost rates for Weibull lives; the
    optimal interval. Traditional: replace at mean life (or run to failure). Upgraded: cost-optimal interval.
41  Linear programming front end (scipy HiGHS) from a readable spec; demand forecasting by simple exponential
    smoothing, Holt (trend) and Holt-Winters (additive season), with parameters fitted by least squares and MAPE.
42  Decision analysis: weighted-sum, TOPSIS and AHP (eigenvector weights with consistency ratio); decision trees by
    expected-value roll-back.
43  Critical path (CPM) with early and late times and float; PERT (beta estimates) and Monte Carlo completion risk.
47  MRP explosion over a bill of materials (gross to net, lot-for-lot or fixed lot, lead-time offset) and job-shop
    scheduling. Traditional: dispatching rules (SPT, EDD). Upgraded: shifting-bottleneck heuristic with
    one-machine branch and bound, which shortens makespan.
48  Inventory: EOQ, EPQ, quantity discounts, newsvendor, (s, Q) reorder point with safety stock, (R, S) periodic
    review.
50  Flexible manufacturing system: closed queueing network by exact mean-value analysis (pallets circulating among
    stations and a transporter), giving throughput, utilisation and the pallet count that saturates the bottleneck.
51  FMEA worksheet with RPN and the AIAG-VDA action priority (AP); occurrence rating derived from a reliability model
    (failure probability over the mission time) so that the FMEA stays linked to the platform's life models.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate, optimize, special


class PlanningError(ValueError):
    pass


# ---------------------------------------------------------------------- 29 maintenance policy
def weibull_R(t, beta, eta):
    return math.exp(-((t / eta) ** beta))


def age_replacement_cost_rate(T, beta, eta, cp, cf) -> float:
    """C(T) = [cp R(T) + cf F(T)] / integral_0^T R(t) dt."""
    R = weibull_R(T, beta, eta)
    mtt = integrate.quad(lambda t: weibull_R(t, beta, eta), 0, T)[0]
    return (cp * R + cf * (1 - R)) / mtt


def block_replacement_cost_rate(T, beta, eta, cp, cf, n=400) -> float:
    """C(T) = [cp + cf M(T)] / T, renewal function M(T) by discretised renewal equation."""
    dt = T / n
    F = [1 - weibull_R(i * dt, beta, eta) for i in range(n + 1)]
    M = [0.0] * (n + 1)
    for i in range(1, n + 1):
        s = F[i]
        for j in range(1, i + 1):
            s += M[i - j] * (F[j] - F[j - 1])
        M[i] = s
    return (cp + cf * M[n]) / T


def optimal_maintenance(beta, eta, cp, cf) -> dict:
    mean_life = eta * special.gamma(1 + 1 / beta)
    rtf = cf / mean_life
    res = optimize.minimize_scalar(
        lambda T: age_replacement_cost_rate(T, beta, eta, cp, cf), bounds=(0.01 * eta, 3 * eta), method="bounded"
    )
    resb = optimize.minimize_scalar(
        lambda T: block_replacement_cost_rate(T, beta, eta, cp, cf), bounds=(0.05 * eta, 3 * eta), method="bounded"
    )
    at_mean = age_replacement_cost_rate(mean_life, beta, eta, cp, cf)
    return {
        "run_to_failure_rate": rtf,
        "replace_at_mean_life_rate": at_mean,
        "age_optimal_T": res.x,
        "age_optimal_rate": res.fun,
        "block_optimal_T": resb.x,
        "block_optimal_rate": resb.fun,
        "saving_vs_mean_life_pct": (at_mean - res.fun) / at_mean * 100,
        "worth_preventive": beta > 1 and cp < cf,
    }


# ---------------------------------------------------------------------- 41 LP and forecasting
def lp(spec: dict) -> dict:
    """spec = {"variables": ["x","y"], "maximize" or "minimize": {"x": 3, "y": 5},
    "constraints": [{"coef": {"x": 1}, "<=": 4}, {"coef": {"y": 2}, "<=": 12}, ...], "bounds": {"x": (0, None)}}"""
    v = spec["variables"]
    sense = 1
    if "maximize" in spec:
        obj, sense = spec["maximize"], -1
    else:
        obj = spec["minimize"]
    c = [sense * obj.get(k, 0) for k in v]
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for con in spec["constraints"]:
        row = [con["coef"].get(k, 0) for k in v]
        if "<=" in con:
            A_ub.append(row)
            b_ub.append(con["<="])
        elif ">=" in con:
            A_ub.append([-x for x in row])
            b_ub.append(-con[">="])
        else:
            A_eq.append(row)
            b_eq.append(con["=="])
    bounds = [spec.get("bounds", {}).get(k, (0, None)) for k in v]
    integrality = [1 if k in spec.get("integer", []) else 0 for k in v]
    r = optimize.linprog(
        c,
        A_ub=A_ub or None,
        b_ub=b_ub or None,
        A_eq=A_eq or None,
        b_eq=b_eq or None,
        bounds=bounds,
        method="highs",
        integrality=integrality if any(integrality) else None,
    )
    if not r.success:
        raise PlanningError(f"LP not solved: {r.message}")
    duals = None
    if getattr(r, "ineqlin", None) is not None and not any(integrality):
        duals = list(-sense * np.asarray(r.ineqlin.marginals)) if "maximize" in spec else list(r.ineqlin.marginals)
    return {"x": dict(zip(v, r.x)), "objective": sense * r.fun, "shadow_prices": duals}


def _ses(y, a):
    f = [y[0]]
    for t in range(1, len(y)):
        f.append(a * y[t - 1] + (1 - a) * f[-1])
    return np.array(f), a * y[-1] + (1 - a) * f[-1]


def _holt(y, a, b):
    l, tr = y[0], y[1] - y[0]
    fit = [y[0]]
    for t in range(1, len(y)):
        fit.append(l + tr)
        ln = a * y[t] + (1 - a) * (l + tr)
        tr = b * (ln - l) + (1 - b) * tr
        l = ln
    return np.array(fit), (l, tr)


def _hw(y, a, b, g, m):
    l = np.mean(y[:m])
    tr = (np.mean(y[m : 2 * m]) - np.mean(y[:m])) / m
    s = list(np.array(y[:m]) - l)
    fit = []
    for t in range(len(y)):
        fit.append(l + tr + s[t % m] if t >= m else y[t])
        if t >= m:
            ln = a * (y[t] - s[t % m]) + (1 - a) * (l + tr)
            tr = b * (ln - l) + (1 - b) * tr
            s[t % m] = g * (y[t] - ln) + (1 - g) * s[t % m]
            l = ln
    return np.array(fit), (l, tr, s)


def forecast(y, horizon: int, method: str = "auto", season: int | None = None) -> dict:
    y = np.asarray(y, float)
    out = {}

    def mape(fit, start):
        e = np.abs((y[start:] - fit[start:]) / np.where(y[start:] == 0, 1, y[start:]))
        return float(e.mean() * 100)

    cands = ["ses", "holt"] + (["holt_winters"] if season and len(y) >= 2 * season + 2 else [])
    if method != "auto":
        cands = [method]
    for m in cands:
        if m == "ses":
            r = optimize.minimize_scalar(
                lambda a: ((y[1:] - _ses(y, a)[0][1:]) ** 2).sum(), bounds=(0.01, 0.99), method="bounded"
            )
            fit, nxt = _ses(y, r.x)
            out[m] = {"params": (r.x,), "mape": mape(fit, 1), "forecast": [nxt] * horizon}
        elif m == "holt":
            r = optimize.minimize(
                lambda p: ((y[2:] - _holt(y, *p)[0][2:]) ** 2).sum(), [0.5, 0.2], bounds=[(0.01, 0.99)] * 2
            )
            fit, (l, tr) = _holt(y, *r.x)
            out[m] = {
                "params": tuple(r.x),
                "mape": mape(fit, 2),
                "forecast": [l + (h + 1) * tr for h in range(horizon)],
            }
        else:
            r = optimize.minimize(
                lambda p: ((y[season:] - _hw(y, *p, season)[0][season:]) ** 2).sum(),
                [0.3, 0.1, 0.1],
                bounds=[(0.01, 0.99)] * 3,
            )
            fit, (l, tr, s) = _hw(y, *r.x, season)
            n = len(y)
            out[m] = {
                "params": tuple(r.x),
                "mape": mape(fit, season),
                "forecast": [l + (h + 1) * tr + s[(n + h) % season] for h in range(horizon)],
            }
    best = min(out, key=lambda k: out[k]["mape"])
    return {"best": best, "models": out, "forecast": out[best]["forecast"]}


# ---------------------------------------------------------------------- 42 decision analysis
def weighted_sum(matrix, weights, benefit) -> np.ndarray:
    X = np.asarray(matrix, float)
    N = np.where(benefit, X / X.max(0), X.min(0) / X)
    return N @ (np.asarray(weights) / np.sum(weights))


def topsis(matrix, weights, benefit) -> dict:
    X = np.asarray(matrix, float)
    w = np.asarray(weights, float) / np.sum(weights)
    V = X / np.sqrt((X**2).sum(0)) * w
    best = np.where(benefit, V.max(0), V.min(0))
    worst = np.where(benefit, V.min(0), V.max(0))
    dp = np.sqrt(((V - best) ** 2).sum(1))
    dm = np.sqrt(((V - worst) ** 2).sum(1))
    c = dm / (dp + dm)
    return {"closeness": c, "ranking": list(np.argsort(-c))}


_RI = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def ahp(pairwise) -> dict:
    A = np.asarray(pairwise, float)
    vals, vecs = np.linalg.eig(A)
    i = int(np.argmax(vals.real))
    w = np.abs(vecs[:, i].real)
    w /= w.sum()
    n = len(A)
    ci = (vals[i].real - n) / (n - 1) if n > 1 else 0
    cr = ci / _RI[n] if _RI.get(n) else 0.0
    return {"weights": w, "lambda_max": vals[i].real, "CR": cr, "consistent": cr < 0.1}


def decision_tree(node) -> dict:
    """node = {"decision": {name: child}} | {"chance": [(p, child), ...]} | {"value": v}. Returns EV and best choices."""
    if "value" in node:
        return {"ev": node["value"]}
    if "chance" in node:
        ps = [p for p, _ in node["chance"]]
        if abs(sum(ps) - 1) > 1e-9:
            raise PlanningError("chance probabilities must sum to 1")
        return {"ev": sum(p * decision_tree(c)["ev"] for p, c in node["chance"])}
    sub = {k: decision_tree(c) for k, c in node["decision"].items()}
    best = max(sub, key=lambda k: sub[k]["ev"])
    return {"ev": sub[best]["ev"], "choice": best, "options": {k: v["ev"] for k, v in sub.items()}}


# ---------------------------------------------------------------------- 43 CPM / PERT
def cpm(activities: dict) -> dict:
    """activities = {name: {"d": duration, "pred": [...]}}."""
    order, seen = [], set()

    def visit(a, stack=()):
        if a in stack:
            raise PlanningError("precedence cycle")
        if a in seen:
            return
        for p in activities[a].get("pred", []):
            if p not in activities:
                raise PlanningError(f"unknown predecessor {p!r}")
            visit(p, stack + (a,))
        seen.add(a)
        order.append(a)

    for a in activities:
        visit(a)
    ES, EF = {}, {}
    for a in order:
        ES[a] = max((EF[p] for p in activities[a].get("pred", [])), default=0.0)
        EF[a] = ES[a] + activities[a]["d"]
    T = max(EF.values())
    succ = {a: [b for b in activities if a in activities[b].get("pred", [])] for a in activities}
    LF, LS = {}, {}
    for a in reversed(order):
        LF[a] = min((LS[s] for s in succ[a]), default=T)
        LS[a] = LF[a] - activities[a]["d"]
    fl = {a: LS[a] - ES[a] for a in activities}
    crit = [a for a in order if abs(fl[a]) < 1e-9]
    return {"duration": T, "critical_path": crit, "ES": ES, "EF": EF, "LS": LS, "LF": LF, "float": fl}


def pert(activities: dict, deadline: float | None = None, sims: int = 20000, seed: int = 1) -> dict:
    """activities with "o", "m", "p" (optimistic, most likely, pessimistic). Classic PERT vs Monte Carlo (beta-PERT)."""
    te = {a: (v["o"] + 4 * v["m"] + v["p"]) / 6 for a, v in activities.items()}
    var = {a: ((v["p"] - v["o"]) / 6) ** 2 for a, v in activities.items()}
    base = cpm({a: {"d": te[a], "pred": v.get("pred", [])} for a, v in activities.items()})
    mu = base["duration"]
    sd = math.sqrt(sum(var[a] for a in base["critical_path"]))
    rng = np.random.default_rng(seed)
    durs = []
    acts = list(activities)
    samples = {}
    for a in acts:
        o, m, p = activities[a]["o"], activities[a]["m"], activities[a]["p"]
        if p == o:
            samples[a] = np.full(sims, o)
            continue
        al = 1 + 4 * (m - o) / (p - o)
        be = 1 + 4 * (p - m) / (p - o)
        samples[a] = o + (p - o) * rng.beta(al, be, sims)
    for k in range(sims):
        durs.append(
            cpm({a: {"d": samples[a][k], "pred": activities[a].get("pred", [])} for a in acts})["duration"]
        ) if sims <= 3000 else None
    if sims > 3000:  # vectorised forward pass
        order = list(base["ES"].keys())
        EF = {}
        for a in sorted(order, key=lambda x: base["ES"][x]):
            es = np.zeros(sims)
            for p in activities[a].get("pred", []):
                es = np.maximum(es, EF[p])
            EF[a] = es + samples[a]
        durs = np.max(np.vstack(list(EF.values())), axis=0)
    durs = np.asarray(durs)
    out = {
        "pert_mean": mu,
        "pert_sd": sd,
        "mc_mean": float(durs.mean()),
        "mc_p80": float(np.percentile(durs, 80)),
        "critical_path": base["critical_path"],
    }
    if deadline is not None:
        from scipy.stats import norm

        out["pert_p_on_time"] = float(norm.cdf((deadline - mu) / sd)) if sd > 0 else float(mu <= deadline)
        out["mc_p_on_time"] = float((durs <= deadline).mean())
    return out


# ---------------------------------------------------------------------- 47 MRP and job shop
def mrp(bom: dict, items: dict, demand: dict, periods: int) -> dict:
    """bom = {parent: {child: qty}}; items = {item: {"lead": L, "on_hand": x, "lot": "L4L"|int, "receipts": {t: q}}};
    demand = {end_item: {t: q}}. Returns planned order releases per item and period (low-level coding)."""
    level = {}

    def lvl(i, d=0):
        level[i] = max(level.get(i, 0), d)
        for c in bom.get(i, {}):
            lvl(c, d + 1)

    for i in items:
        if not any(i in ch for ch in bom.values()):
            lvl(i)
    gross = {i: [0.0] * periods for i in items}
    for i, dmd in demand.items():
        for t, q in dmd.items():
            gross[i][t] += q
    plan = {}
    for i in sorted(items, key=lambda x: level.get(x, 0)):
        it = items[i]
        oh = it.get("on_hand", 0.0)
        rec = it.get("receipts", {})
        por = [0.0] * periods
        net = [0.0] * periods
        for t in range(periods):
            avail = oh + rec.get(t, 0.0) - gross[i][t]
            if avail < 0:
                need = -avail
                lot = it.get("lot", "L4L")
                q = need if lot == "L4L" else math.ceil(need / lot) * lot
                net[t] = need
                rel = t - it.get("lead", 0)
                if rel < 0:
                    raise PlanningError(
                        f"{i}: requirement in period {t} cannot be met with lead time {it.get('lead', 0)} (past due)"
                    )
                por[rel] += q
                avail += q
            oh = avail
        plan[i] = {"gross": gross[i], "net": net, "planned_releases": por, "level": level.get(i, 0)}
        for c, qty in bom.get(i, {}).items():
            for t in range(periods):
                gross[c][t] += por[t] * qty
    return plan


def _sched_semiactive(jobs, order_per_machine):
    """jobs[j] = [(machine, p), ...]; order_per_machine[m] = list of jobs. Returns makespan (inf if infeasible)."""
    pos = {}
    for m, seq in order_per_machine.items():
        for k, j in enumerate(seq):
            pos[(j, m)] = k
    start = {}
    done = set()
    ops = [(j, k) for j in range(len(jobs)) for k in range(len(jobs[j]))]
    t_end = {}
    progress = True
    while progress and len(done) < len(ops):
        progress = False
        for j, k in ops:
            if (j, k) in done:
                continue
            m, p = jobs[j][k]
            if k > 0 and (j, k - 1) not in done:
                continue
            seq = order_per_machine[m]
            i = pos[(j, m)]
            if i > 0:
                pj = seq[i - 1]
                pk = next(kk for kk, (mm, _) in enumerate(jobs[pj]) if mm == m)
                if (pj, pk) not in done:
                    continue
                prev_end = t_end[(pj, pk)]
            else:
                prev_end = 0.0
            s = max(prev_end, t_end[(j, k - 1)] if k > 0 else 0.0)
            start[(j, k)] = s
            t_end[(j, k)] = s + p
            done.add((j, k))
            progress = True
    if len(done) < len(ops):
        return math.inf, start
    return max(t_end.values()), start


def jobshop_dispatch(jobs, rule: str = "SPT", due=None) -> dict:
    """Non-delay schedule generation with a priority rule (Giffler-Thompson style)."""
    n = len(jobs)
    nxt = [0] * n
    jr = [0.0] * n
    mr = {}
    seq = {}
    remaining = sum(len(j) for j in jobs)
    while remaining:
        cand = []
        for j in range(n):
            if nxt[j] < len(jobs[j]):
                m, p = jobs[j][nxt[j]]
                s = max(jr[j], mr.get(m, 0.0))
                cand.append((s, s + p, j, m, p))
        tmin = min(c[1] for c in cand)
        mstar = min(cand, key=lambda c: c[1])[3]
        conf = [c for c in cand if c[3] == mstar and c[0] < tmin]
        key = {
            "SPT": lambda c: c[4],
            "LPT": lambda c: -c[4],
            "EDD": lambda c: (due or [0] * n)[c[2]],
            "MWKR": lambda c: -sum(p for _, p in jobs[c[2]][nxt[c[2]] :]),
        }[rule]
        s, e, j, m, p = min(conf, key=key)
        seq.setdefault(m, []).append(j)
        jr[j] = mr[m] = e
        nxt[j] += 1
        remaining -= 1
    return {"makespan": max(jr), "sequence": seq}


def jobshop_shifting_bottleneck(jobs, start_rule: str = "MWKR") -> dict:
    """Improve a dispatched schedule by machine re-sequencing (shifting-bottleneck style local search with
    adjacent swaps on critical machines, repeated until no improvement)."""
    best = jobshop_dispatch(jobs, start_rule)
    seq = {m: list(s) for m, s in best["sequence"].items()}
    cur, _ = _sched_semiactive(jobs, seq)
    improved = True
    while improved:
        improved = False
        for m in sorted(seq, key=lambda mm: -sum(p for j in jobs for (x, p) in j if x == mm)):
            s = seq[m]
            for i in range(len(s) - 1):
                s2 = s[:i] + [s[i + 1], s[i]] + s[i + 2 :]
                trial = dict(seq)
                trial[m] = s2
                ms, _ = _sched_semiactive(jobs, trial)
                if ms < cur - 1e-9:
                    seq, cur, improved = trial, ms, True
                    break
            if improved:
                break
    return {"makespan": cur, "sequence": seq}


# ---------------------------------------------------------------------- 48 inventory
def eoq(D, S, H) -> dict:
    Q = math.sqrt(2 * D * S / H)
    return {"Q": Q, "orders_per_year": D / Q, "total_cost": D / Q * S + Q / 2 * H}


def epq(D, P, S, H) -> dict:
    if P <= D:
        raise PlanningError("production rate must exceed demand rate")
    Q = math.sqrt(2 * D * S / (H * (1 - D / P)))
    return {"Q": Q, "max_inventory": Q * (1 - D / P), "total_cost": D / Q * S + Q / 2 * (1 - D / P) * H}


def quantity_discount(D, S, h_rate, breaks: list[tuple]) -> dict:
    """breaks = [(min_qty, unit_price), ...]; holding cost = h_rate x price."""
    best = None
    for qmin, c in sorted(breaks):
        H = h_rate * c
        Q = max(math.sqrt(2 * D * S / H), qmin)
        tc = D * c + D / Q * S + Q / 2 * H
        if best is None or tc < best["total_cost"]:
            best = {"Q": Q, "unit_price": c, "total_cost": tc}
    return best


def newsvendor(price, cost, salvage, mu, sigma) -> dict:
    from scipy.stats import norm

    cu, co = price - cost, cost - salvage
    cr = cu / (cu + co)
    z = norm.ppf(cr)
    Q = mu + z * sigma
    L = sigma * (norm.pdf(z) - z * (1 - norm.cdf(z)))
    exp_sales = mu - L
    profit = price * exp_sales + salvage * (Q - exp_sales) - cost * Q
    return {"critical_ratio": cr, "Q": Q, "expected_profit": profit, "fill_rate": exp_sales / mu}


def reorder_point(d_mean, d_sd, L, service: float = 0.95, L_sd: float = 0.0) -> dict:
    from scipy.stats import norm

    z = norm.ppf(service)
    sd = math.sqrt(L * d_sd**2 + (d_mean * L_sd) ** 2)
    ss = z * sd
    return {"safety_stock": ss, "reorder_point": d_mean * L + ss, "z": z}


def periodic_review(d_mean, d_sd, R, L, service: float = 0.95) -> dict:
    from scipy.stats import norm

    z = norm.ppf(service)
    sd = d_sd * math.sqrt(R + L)
    return {"order_up_to": d_mean * (R + L) + z * sd, "safety_stock": z * sd}


# ---------------------------------------------------------------------- 50 FMS (closed network MVA)
def fms_mva(stations: list[dict], pallets: int) -> dict:
    """stations = [{"name", "servers": 1, "visits": v, "time": s}] (single-server queueing or delay if servers == 0).
    Exact MVA for single-server stations; multi-server approximated by Seidmann's method."""
    st = []
    for s in stations:
        c = s.get("servers", 1)
        D = s["visits"] * s["time"]
        if c and c > 1:
            st.append({"name": s["name"], "D": D / c, "delay": D * (c - 1) / c, "q": True})
        else:
            st.append({"name": s["name"], "D": D, "delay": 0.0, "q": bool(c)})
    Q = [0.0] * len(st)
    X = 0.0
    for n in range(1, pallets + 1):
        R = [(s["D"] * (1 + Q[i]) if s["q"] else s["D"]) + s["delay"] for i, s in enumerate(st)]
        X = n / sum(R)
        Q = [X * (st[i]["D"] * (1 + Q[i]) if st[i]["q"] else X * st[i]["D"]) for i in range(len(st))]
        Q = [X * R[i] - X * st[i]["delay"] for i in range(len(st))]
    util = {s["name"]: X * s["D"] for s in st}
    Dmax = max(s["D"] for s in st)
    Dtot = sum(s["D"] + s["delay"] for s in st)
    return {
        "throughput": X,
        "utilisation": util,
        "bottleneck": max(util, key=util.get),
        "cycle_time": pallets / X,
        "saturation_pallets": Dtot / Dmax,
        "bound_throughput": min(pallets / Dtot, 1 / Dmax),
    }


# ---------------------------------------------------------------------- 51 FMEA linked to reliability
def occurrence_from_probability(p: float) -> int:
    """AIAG 4th-edition style occurrence scale from failure probability over the mission (per item)."""
    table = [(1e-6, 1), (1e-5, 2), (1e-4, 3), (5e-4, 4), (2e-3, 5), (1e-2, 6), (2e-2, 7), (5e-2, 8), (1e-1, 9)]
    for lim, r in table:
        if p <= lim:
            return r
    return 10


def action_priority(S: int, O: int, D: int) -> str:
    """AIAG-VDA (2019) action priority, condensed rule set."""
    if S >= 9:
        if O >= 4 or (O >= 2 and D >= 5) or (O == 1 and D >= 7):
            return "H"
        return "M" if O >= 2 or D >= 5 else "L"
    if S >= 7:
        if O >= 6 or (O >= 4 and D >= 5) or (O >= 2 and D >= 7):
            return "H"
        return "M" if O >= 2 or D >= 5 else "L"
    if S >= 4:
        if O >= 8 and D >= 5:
            return "H"
        if O >= 6 or (O >= 4 and D >= 5) or (O >= 2 and D >= 7):
            return "M"
        return "L"
    if S >= 2 and O >= 8 and D >= 5:
        return "M"
    return "L"


def fmea(rows: list[dict], mission_time: float | None = None) -> dict:
    """rows: {"item", "mode", "effect", "S", "D", and either "O" or a reliability model {"weibull": (beta, eta)} or
    {"exponential": rate} or {"model": callable(t) -> failure probability}}."""
    out = []
    for r in rows:
        O = r.get("O")
        p = None
        if O is None:
            if mission_time is None:
                raise PlanningError("mission_time is needed to derive occurrence from a reliability model")
            if "weibull" in r:
                b, e = r["weibull"]
                p = 1 - weibull_R(mission_time, b, e)
            elif "exponential" in r:
                p = 1 - math.exp(-r["exponential"] * mission_time)
            elif "model" in r:
                p = float(r["model"](mission_time))
            O = occurrence_from_probability(p)
        rpn = r["S"] * O * r["D"]
        out.append(
            {
                **{k: v for k, v in r.items() if k not in ("model",)},
                "O": O,
                "p_fail": p,
                "RPN": rpn,
                "AP": action_priority(r["S"], O, r["D"]),
            }
        )
    out.sort(key=lambda x: ({"H": 0, "M": 1, "L": 2}[x["AP"]], -x["RPN"]))
    return {"rows": out, "high_priority": [x for x in out if x["AP"] == "H"]}


# ---------------------------------------------------------------------- verification
def verify() -> dict:
    out = {}
    # 29: Weibull beta=2.5, eta=1000 h, cp=100, cf=1000 -> optimal age replacement exists and beats replacing at mean life
    m = optimal_maintenance(2.5, 1000, 100, 1000)
    out["maint_T_opt"] = m["age_optimal_T"]
    out["maint_saving_pct"] = m["saving_vs_mean_life_pct"]
    # 41: textbook LP (Hillier-Lieberman Wyndor): max 3x+5y, x<=4, 2y<=12, 3x+2y<=18 -> (2,6), Z=36
    r = lp(
        {
            "variables": ["x", "y"],
            "maximize": {"x": 3, "y": 5},
            "constraints": [
                {"coef": {"x": 1}, "<=": 4},
                {"coef": {"y": 2}, "<=": 12},
                {"coef": {"x": 3, "y": 2}, "<=": 18},
            ],
        }
    )
    out["lp_Z"] = r["objective"]
    out["lp_shadow"] = r["shadow_prices"]
    t = np.arange(48)
    y = 100 + 2 * t + 10 * np.sin(2 * np.pi * t / 12)
    fc = forecast(y, 12, season=12)
    out["forecast_best"] = fc["best"]
    out["forecast_mape"] = fc["models"][fc["best"]]["mape"]
    # 42: AHP with a consistent matrix gives CR ~ 0; TOPSIS ranking
    a = ahp([[1, 3, 5], [1 / 3, 1, 5 / 3], [1 / 5, 3 / 5, 1]])
    out["ahp_CR"] = a["CR"]
    dt = decision_tree(
        {"decision": {"build": {"chance": [(0.6, {"value": 100}), (0.4, {"value": -40})]}, "wait": {"value": 30}}}
    )
    out["dtree_choice"] = dt["choice"]
    out["dtree_ev"] = dt["ev"]
    # 43: CPM textbook network
    acts = {
        "A": {"d": 3},
        "B": {"d": 4, "pred": ["A"]},
        "C": {"d": 2, "pred": ["A"]},
        "D": {"d": 5, "pred": ["B", "C"]},
        "E": {"d": 1, "pred": ["C"]},
        "F": {"d": 2, "pred": ["D", "E"]},
    }
    c = cpm(acts)
    out["cpm_T"] = c["duration"]
    out["cpm_path"] = c["critical_path"]
    pr = pert(
        {k: {"o": v["d"] * 0.8, "m": v["d"], "p": v["d"] * 1.6, "pred": v.get("pred", [])} for k, v in acts.items()},
        deadline=16,
        sims=20000,
    )
    out["pert_mean"] = pr["pert_mean"]
    out["mc_mean"] = pr["mc_mean"]
    # 47: MRP and the ft06 job shop (optimum 55)
    plan = mrp(
        {"bike": {"frame": 1, "wheel": 2}, "wheel": {"spoke": 36}},
        {
            "bike": {"lead": 1, "on_hand": 10},
            "frame": {"lead": 2},
            "wheel": {"lead": 1, "on_hand": 20},
            "spoke": {"lead": 1, "lot": 1000},
        },
        {"bike": {4: 50, 6: 40}},
        8,
    )
    out["mrp_bike_release"] = plan["bike"]["planned_releases"]
    out["mrp_spoke_release"] = plan["spoke"]["planned_releases"]
    ft06 = [
        [(2, 1), (0, 3), (1, 6), (3, 7), (5, 3), (4, 6)],
        [(1, 8), (2, 5), (4, 10), (5, 10), (0, 10), (3, 4)],
        [(2, 5), (3, 4), (5, 8), (0, 9), (1, 1), (4, 7)],
        [(1, 5), (0, 5), (2, 5), (3, 3), (4, 8), (5, 9)],
        [(2, 9), (1, 3), (4, 5), (5, 4), (0, 3), (3, 1)],
        [(1, 3), (3, 3), (5, 9), (0, 10), (4, 4), (2, 1)],
    ]
    out["ft06_spt"] = jobshop_dispatch(ft06, "SPT")["makespan"]
    out["ft06_improved"] = jobshop_shifting_bottleneck(ft06)["makespan"]
    # 48: EOQ textbook D=1000, S=10, H=0.5 -> Q=200
    out["eoq_Q"] = eoq(1000, 10, 0.5)["Q"]
    nv = newsvendor(10, 6, 2, 100, 20)
    out["newsvendor_Q"] = nv["Q"]
    # 50: one-station closed network with N pallets -> X = 1/D at saturation
    f = fms_mva(
        [
            {"name": "load", "servers": 1, "visits": 1, "time": 2.0},
            {"name": "mill", "servers": 1, "visits": 1, "time": 6.0},
            {"name": "agv", "servers": 0, "visits": 2, "time": 1.0},
        ],
        pallets=8,
    )
    out["fms_X"] = f["throughput"]
    out["fms_bottleneck"] = f["bottleneck"]
    # 51: FMEA with a Weibull-derived occurrence
    fm = fmea(
        [
            {"item": "pump seal", "mode": "leak", "effect": "coolant loss", "S": 8, "D": 6, "weibull": (1.8, 20000)},
            {"item": "fan", "mode": "bearing seizure", "effect": "airflow loss", "S": 6, "D": 3, "O": 3},
        ],
        mission_time=8760,
    )
    out["fmea_top"] = (fm["rows"][0]["item"], fm["rows"][0]["O"], fm["rows"][0]["AP"])
    out["pass"] = (
        m["age_optimal_rate"] < m["replace_at_mean_life_rate"]
        and abs(out["lp_Z"] - 36) < 1e-6
        and out["forecast_mape"] < 3.0
        and "holt_winters" in fc["models"]
        and out["ahp_CR"] < 1e-6
        and dt["choice"] == "build"
        and abs(dt["ev"] - 44) < 1e-9
        and c["duration"] == 14
        and c["critical_path"] == ["A", "B", "D", "F"]
        and out["mrp_bike_release"][3] == 40
        and out["ft06_improved"] <= out["ft06_spt"]
        and out["ft06_improved"] >= 55
        and abs(out["eoq_Q"] - 200) < 1e-9
        and abs(out["fms_X"] - 1 / 6) < 0.01
        and fm["rows"][0]["item"] == "pump seal"
    )
    return out
