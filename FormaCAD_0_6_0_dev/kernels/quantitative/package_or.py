"""OR formulation adapters for SciPy HiGHS, nonlinear optimization and NumPy.
Explicit objective/constraint contracts. Small discrete instances also checked
by independent enumeration or dynamic programming.
"""

import math, itertools
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint, linprog, minimize
from scipy import linalg, stats
from kernels.quantitative.core import add, arr, integer, positive, verify


def reg(i, title, c, e, fixture, solver):
    add(
        "operations_research",
        f"OR-{i:03d}",
        title,
        c,
        "PG",
        e,
        [(f"problem {j}", fixture(j)) for j in range(1, 11)],
        solver,
    )


def solve(c, A, low, high):
    c = np.array(c, float)
    A = np.array(A, float)
    if len(c) > 250 or A.shape[0] > 500:
        raise ValueError("MILP budget")
    r = milp(
        c,
        integrality=np.ones(len(c)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(A, np.asarray(low), np.asarray(high)),
        options={"time_limit": 8},
    )
    if not r.success:
        raise ValueError("MILP not solved")
    x = np.rint(r.x)
    if np.any(A @ x < np.asarray(low) - 1e-7) or np.any(A @ x > np.asarray(high) + 1e-7):
        raise ValueError("Infeasible rounded solution")
    return x


def facility(p, mode):
    cost = arr(p["cost"], 2, 100)
    m, n = cost.shape
    k = integer(p["facilities"], 1, n)
    if max(m, n) > 10 or np.any(cost < 0):
        raise ValueError("Small nonnegative location instance required")
    # Exhaustive subset provides independent global optimality certificate.
    sets = list(itertools.combinations(range(n), k))
    if mode == "median":
        score = lambda s: cost[:, s].min(1).sum()
    else:
        score = lambda s: cost[:, s].min(1).max()
    best = min(sets, key=score)
    if mode == "median":
        A = []
        lo = []
        hi = []
        for i in range(m):
            row = np.zeros(n + m * n)
            row[n + i * n : n + (i + 1) * n] = 1
            A.append(row)
            lo.append(1)
            hi.append(1)
            for j in range(n):
                row = np.zeros(n + m * n)
                row[n + i * n + j] = 1
                row[j] = -1
                A.append(row)
                lo.append(-np.inf)
                hi.append(0)
        A.append(np.r_[np.ones(n), np.zeros(m * n)])
        lo.append(k)
        hi.append(k)
        x = solve(np.r_[np.zeros(n), cost.ravel()], A, lo, hi)
        opened = np.flatnonzero(x[:n])
        assign = x[n:].reshape(m, n)
        v = float((assign * cost).sum())
    else:
        # Radius feasibility search; each threshold is a set covering problem
        # with a fixed number of centers. This is not p-median objective.
        A = np.r_[np.ones((1, n)), (cost <= score(best) + 1e-9).astype(float)]
        x = solve(np.zeros(n), A, np.r_[k, np.ones(m)], np.r_[k, [np.inf] * m])
        opened = np.flatnonzero(x)
        v = score(opened)
    return verify(
        {"open_facilities": opened, "objective": v, "nearest": opened[np.argmin(cost[:, opened], axis=1)]},
        independent_enumeration=(abs(v - score(best)), 1e-7),
        facility_count=len(opened) == k,
    )


fix = lambda j: {"cost": [[3, 5, j + 1, 7], [5, 2, 4, 6], [j + 2, 4, 3, 1], [3, 2, 9, 5]], "facilities": 2}
reg(
    26,
    "Discrete p-median facility location",
    "Facility planning",
    "minimize sum of demand distances, exactly p facilities",
    fix,
    lambda p: facility(p, "median"),
)
reg(
    27,
    "Discrete p-center facility location",
    "Facility planning",
    "minimize worst demand distance, exactly p facilities",
    fix,
    lambda p: facility(p, "center"),
)


def coverage(p):
    a = arr(p["coverage"], 2, 100)
    w = arr(p["weights"])
    m, n = a.shape
    k = integer(p["facilities"], 1, n)
    if len(w) != m or np.any(w < 0) or not np.isin(a, [0, 1]).all() or n > 12:
        raise ValueError("Invalid coverage")
    A = np.r_[np.c_[np.ones((1, n)), np.zeros((1, m))], np.c_[-a, np.eye(m)]]
    x = solve(np.r_[np.zeros(n), -w], A, np.r_[k, [-np.inf] * m], np.r_[k, np.zeros(m)])
    chosen = np.flatnonzero(x[:n])
    v = w @ x[n:]
    ref = max(w @ np.any(a[:, s] > 0, axis=1) for s in itertools.combinations(range(n), k))
    return verify({"facilities": chosen, "covered": x[n:], "objective": v}, enumeration=(abs(v - ref), 1e-7))


reg(
    28,
    "Maximum weighted coverage location",
    "Facility planning",
    "maximize covered demand with p selected facilities",
    lambda j: {
        "coverage": [[1, 0, 1, 0], [0, 1, 1, 0], [1, 0, 0, 1], [0, 0, 1, 1], [1, 1, 0, 0]],
        "weights": [j + 1, 3, 2, 4, 6],
        "facilities": 2,
    },
    coverage,
)


def capacitated(p):
    c = arr(p["cost"], 2, 100)
    f = arr(p["fixed"])
    cap = arr(p["capacity"])
    d = arr(p["demand"])
    m, n = c.shape
    if n > 8 or m > 8 or len(f) != n or len(cap) != n or len(d) != m or np.any(np.r_[c.ravel(), f, cap, d] < 0):
        raise ValueError("Invalid facility input")
    A = []
    lo = []
    hi = []
    for i in range(m):
        row = np.zeros(n + m * n)
        row[n + i * n : n + (i + 1) * n] = 1
        A.append(row)
        lo.append(1)
        hi.append(1)
    for j in range(n):
        row = np.zeros(n + m * n)
        row[j] = -cap[j]
        row[n + j :: n] = d
        A.append(row)
        lo.append(-np.inf)
        hi.append(0)
    x = solve(np.r_[f, (c * d[:, None]).ravel()], A, lo, hi)
    assignment = x[n:].reshape(m, n)
    v = f @ x[:n] + np.sum(c * d[:, None] * assignment)
    ref = np.inf
    # m,n capped at 8 and 8; tighten enumerative budget.
    if n**m > 200000:
        raise ValueError("Independent facility work budget")
    for choices in itertools.product(range(n), repeat=m):
        loads = np.bincount(choices, weights=d, minlength=n)
        if np.all(loads <= cap):
            ref = min(ref, sum(f[j] for j in set(choices)) + sum(c[i, j] * d[i] for i, j in enumerate(choices)))
    return verify(
        {"open": x[:n], "assignments": assignment, "objective": v},
        enumeration=(abs(v - ref), 1e-7),
        capacity=np.all(d @ assignment <= cap * x[:n] + 1e-7),
    )


reg(
    29,
    "Capacitated facility location",
    "Facility planning",
    "minimize opening and allocation cost subject to capacities",
    lambda j: {
        "cost": [[2, 4, 6], [5, 1, 4], [3, 5, 2], [4, 3, 1]],
        "fixed": [6, j + 2, 5],
        "capacity": [7, 8, 6],
        "demand": [3, 2, 2, 3],
    },
    capacitated,
)


def binpack(p):
    w = arr(p["weights"])
    cap = positive(p["capacity"])
    n = len(w)
    if n > 12 or np.any(w <= 0) or np.any(w > cap):
        raise ValueError("Small positive packing input required")
    A = []
    lo = []
    hi = []
    # n candidate bins
    for i in range(n):
        a = np.zeros(n + n * n)
        a[n + i * n : n + (i + 1) * n] = 1
        A.append(a)
        lo.append(1)
        hi.append(1)
    for j in range(n):
        a = np.zeros(n + n * n)
        a[j] = -cap
        a[n + j :: n] = w
        A.append(a)
        lo.append(-np.inf)
        hi.append(0)
    # Break label symmetry.
    for j in range(n - 1):
        a = np.zeros(n + n * n)
        a[j + 1] = 1
        a[j] = -1
        A.append(a)
        lo.append(-np.inf)
        hi.append(0)
    x = solve(np.r_[np.ones(n), np.zeros(n * n)], A, lo, hi)
    b = x[n:].reshape(n, n)
    loads = w @ b
    return verify(
        {"bins_used": int(x[:n].sum()), "assignments": b, "loads": loads},
        capacity=np.all(loads <= cap * x[:n] + 1e-7),
        assignment=np.all(b.sum(1) == 1),
        lower_bound=x[:n].sum() >= np.ceil(w.sum() / cap),
    )


reg(
    30,
    "One-dimensional minimum bin packing",
    "Packing",
    "minimize number of bins, each item assigned once",
    lambda j: {"weights": [2, 3, 4, 5, 1, 2 + j / 10], "capacity": 7},
    binpack,
)


def cutting(p):
    widths = arr(p["widths"])
    demand = arr(p["demand"])
    stock = integer(p["stock"], 1, 100)
    if (
        len(widths) != len(demand)
        or len(widths) > 5
        or np.any(widths < 1)
        or np.any(widths % 1)
        or np.any(demand < 0)
        or np.any(demand % 1)
    ):
        raise ValueError("Small integer widths/demand required")
    sizes = [range(1 + int(stock // w)) for w in widths]
    if math.prod(len(s) for s in sizes) > 10000:
        raise ValueError("Pattern enumeration budget")
    patterns = np.array([x for x in itertools.product(*sizes) if 0 < np.dot(x, widths) <= stock]).T
    if not patterns.size:
        raise ValueError("No feasible cut pattern")
    c = np.ones(patterns.shape[1])
    r = milp(
        c,
        integrality=c,
        bounds=Bounds(0, np.inf),
        constraints=LinearConstraint(patterns, demand, np.inf),
        options={"time_limit": 8},
    )
    if not r.success:
        raise ValueError("Cutting stock unsolved")
    x = np.rint(r.x)
    made = patterns @ x
    return verify(
        {"stock_used": int(x.sum()), "patterns": patterns.T[x > 0], "counts": x[x > 0], "produced": made},
        demand=np.all(made >= demand),
        width=np.all(widths @ patterns <= stock),
        bound=x.sum() >= math.ceil(widths @ demand / stock),
    )


reg(
    31,
    "Integer cutting-stock problem",
    "Packing",
    "min Σ pattern counts subject to demand and stock lengths",
    lambda j: {"widths": [2, 3, 5], "demand": [j + 1, 4, 3], "stock": 11},
    cutting,
)


def weighted_schedule(p):
    t = arr(p["processing"])
    w = arr(p["weights"])
    n = len(t)
    if len(w) != n or n > 9 or np.any(t <= 0) or np.any(w <= 0):
        raise ValueError("Small positive job instance")
    seq = np.argsort(t / w)
    value = lambda seq: np.dot(w[list(seq)], np.cumsum(t[list(seq)]))
    ref = min(value(s) for s in itertools.permutations(range(n)))
    return verify({"sequence": seq, "weighted_completion": value(seq)}, enumeration=(abs(value(seq) - ref), 1e-7))


reg(
    32,
    "Smith weighted shortest processing time",
    "Scheduling",
    "min Σ wᵢCᵢ on a single machine; order pᵢ/wᵢ",
    lambda j: {"processing": [3, 4, j + 1, 2, 5], "weights": [4, 2, 3, 5, 2]},
    weighted_schedule,
)


def edd(p):
    t = arr(p["processing"])
    d = arr(p["deadlines"])
    n = len(t)
    if n > 9 or len(d) != n or np.any(t <= 0):
        raise ValueError("Small jobs required")
    seq = np.argsort(d)
    val = lambda s: float(np.max(np.cumsum(t[list(s)]) - d[list(s)]))
    ref = min(val(s) for s in itertools.permutations(range(n)))
    return verify({"sequence": seq, "maximum_lateness": val(seq)}, enumeration=(abs(val(seq) - ref), 1e-7))


reg(
    33,
    "Earliest due date maximum lateness",
    "Scheduling",
    "min maxᵢ(Cᵢ−dᵢ)",
    lambda j: {"processing": [3, 5, 2, 4, 1], "deadlines": [6, j + 1, 4, 9, 2]},
    edd,
)


def interval(p):
    s, e, w = map(lambda k: arr(p[k]), ("start", "end", "weight"))
    n = len(s)
    if not len(e) == len(w) == n or n > 16 or np.any(s >= e) or np.any(w < 0):
        raise ValueError("Invalid intervals")
    idx = np.argsort(e)
    dp = np.zeros(n + 1)
    choices = [[] for _ in range(n + 1)]
    for k, i in enumerate(idx, 1):
        prev = sum(e[idx[: k - 1]] <= s[i])
        v = dp[prev] + w[i]
        if v > dp[k - 1]:
            dp[k] = v
            choices[k] = choices[prev] + [int(i)]
        else:
            dp[k] = dp[k - 1]
            choices[k] = choices[k - 1]
    ref = 0
    for r in range(n + 1):
        for z in itertools.combinations(idx, r):
            if all(e[a] <= s[b] for a, b in zip(z, z[1:])):
                ref = max(ref, sum(w[list(z)]))
    return verify({"selected": choices[-1], "weight": dp[-1]}, enumeration=(abs(dp[-1] - ref), 1e-8))


reg(
    34,
    "Weighted interval scheduling",
    "Scheduling",
    "max Σ weights of nonoverlapping intervals",
    lambda j: {"start": [0, 1, 2, 4, 6], "end": [2, 4, 5, 6, 8], "weight": [3, j + 1, 4, 2, 5]},
    interval,
)


def job_tardy(p):
    t, d, w = map(lambda k: arr(p[k]), ("time", "due", "weight"))
    n = len(t)
    if n > 9 or not len(d) == len(w) == n or np.any(t <= 0) or np.any(w < 0):
        raise ValueError("Small jobs required")
    dp = [0.0] + [np.inf] * (2**n - 1)
    paths = [[] for _ in dp]
    for mask in range(1, len(dp)):
        tt = sum(t[i] for i in range(n) if mask & (1 << i))
        for j in range(n):
            if mask & (1 << j):
                q = mask ^ (1 << j)
                v = dp[q] + w[j] * max(0, tt - d[j])
                if v < dp[mask]:
                    dp[mask] = v
                    paths[mask] = paths[q] + [j]
    best = paths[-1]
    ref = min(
        np.dot(w[list(z)], np.maximum(0, np.cumsum(t[list(z)]) - d[list(z)])) for z in itertools.permutations(range(n))
    )
    return verify({"sequence": best, "weighted_tardiness": dp[-1]}, enumeration=(abs(dp[-1] - ref), 1e-7))


reg(
    35,
    "Total weighted tardiness scheduling",
    "Scheduling",
    "min Σwᵢ max(Cᵢ−dᵢ,0)",
    lambda j: {"time": [3, 2, 5, 1, 4], "due": [4, 6, j + 3, 3, 7], "weight": [2, 1, 4, 2, 3]},
    job_tardy,
)


def erlang_b(p):
    a = positive(p["offered_load"])
    c = integer(p["servers"], 1, 100)
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    logterms = np.arange(c + 1) * math.log(a) - np.array([math.lgamma(i + 1) for i in range(c + 1)])
    terms = np.exp(logterms - logterms.max())
    ref = terms[-1] / terms.sum()
    return verify(
        {"blocking_probability": b, "carried_load": a * (1 - b)},
        normalization=(abs(b - ref), 1e-10),
        probability=0 <= b <= 1,
    )


reg(
    36,
    "Erlang B loss system",
    "Queueing",
    "B(c,a)=aᶜ/c! / Σ aᵏ/k!",
    lambda j: {"offered_load": j + 2, "servers": 5},
    erlang_b,
)


def finite_mm1(p):
    lam = positive(p["arrival"])
    mu = positive(p["service"])
    k = integer(p["capacity"], 1, 100)
    rho = lam / mu
    logp = np.arange(k + 1) * math.log(rho)
    ps = np.exp(logp - logp.max())
    ps /= ps.sum()
    throughput = lam * (1 - ps[-1])
    L = np.arange(k + 1) @ ps
    return verify(
        {
            "probabilities": ps,
            "blocking": ps[-1],
            "throughput": throughput,
            "mean_jobs": L,
            "mean_time": L / throughput,
        },
        balance=(np.max(abs(lam * ps[:-1] - mu * ps[1:])), 1e-8),
        normalization=(abs(ps.sum() - 1), 1e-10),
    )


reg(
    37,
    "Finite-capacity M/M/1/K queue",
    "Queueing",
    "πₙ ∝ (λ/μ)ⁿ, 0≤n≤K",
    lambda j: {"arrival": j / 3 + 1, "service": 3, "capacity": 5},
    finite_mm1,
)


def inf_servers(p):
    lam = positive(p["arrival"])
    service = positive(p["mean_service"])
    load = lam * service
    v = stats.poisson.pmf(np.arange(30), load)
    return verify(
        {
            "mean_jobs": load,
            "variance_jobs": load,
            "probabilities_0_to_29": v,
            "tail_probability": stats.poisson.sf(29, load),
        },
        normalization=(abs(v.sum() + stats.poisson.sf(29, load) - 1), 1e-8),
        first_moment=(abs(np.arange(30) @ v + load * stats.poisson.sf(28, load) - load), 1e-8 * max(1, load)),
    )


reg(
    38,
    "M/G/infinite-server offered load",
    "Queueing",
    "N∼Poisson(λ E[S])",
    lambda j: {"arrival": j + 2, "mean_service": 0.3},
    inf_servers,
)


def machine(p):
    n = integer(p["machines"], 2, 100)
    c = integer(p["repairers"], 1, n)
    lam = positive(p["failure_rate"])
    mu = positive(p["repair_rate"])
    pi = [1.0]
    for k in range(1, n + 1):
        pi.append(pi[-1] * (n - k + 1) * lam / (min(k, c) * mu))
    v = np.array(pi)
    v /= v.sum()
    x = np.arange(n + 1)
    return verify(
        {"state_probability": v, "mean_broken": x @ v, "availability": 1 - x @ v / n},
        balance=(np.max(abs((n - x[:-1]) * lam * v[:-1] - np.minimum(x[1:], c) * mu * v[1:])), 1e-8),
        normalization=(abs(v.sum() - 1), 1e-10),
    )


reg(
    39,
    "Finite-source machine repair queue",
    "Queueing",
    "birth (N−k)λ, death min(k,c)μ",
    lambda j: {"machines": 8, "repairers": 2, "failure_rate": 0.1 + j / 50, "repair_rate": 0.7},
    machine,
)


def jackson(p):
    P = arr(p["routing"], 2, 400)
    a = arr(p["external_arrival"])
    mu = arr(p["service"])
    if (
        P.shape != (len(a), len(a))
        or len(mu) != len(a)
        or np.any(P < 0)
        or np.any(P.sum(1) > 1)
        or np.any(a < 0)
        or np.any(mu <= 0)
    ):
        raise ValueError("Invalid route network")
    flow = linalg.solve(np.eye(len(a)) - P.T, a)
    if np.any(flow < 0) or np.any(flow >= mu):
        raise ValueError("Unstable queue network")
    rho = flow / mu
    return verify(
        {"throughput": flow, "utilization": rho, "mean_jobs": rho / (1 - rho)},
        traffic_balance=(np.linalg.norm(a + P.T @ flow - flow), 1e-9),
        stability=np.all(rho < 1),
    )


reg(
    40,
    "Open Jackson queue network",
    "Queueing",
    "λ=α+Pᵀλ, Lᵢ=ρᵢ/(1−ρᵢ)",
    lambda j: {"routing": [[0, 0.3], [0.2, 0]], "external_arrival": [1 + j / 5, 1], "service": [5, 4]},
    jackson,
)


def simplex_qp(p):
    a = arr(p["quadratic"], 2, 400)
    b = arr(p["linear"])
    n = len(b)
    if a.shape != (n, n) or not np.allclose(a, a.T) or np.min(linalg.eigvalsh(a)) <= 0:
        raise ValueError("SPD quadratic required")
    res = minimize(
        lambda x: 0.5 * x @ a @ x + b @ x,
        np.ones(n) / n,
        jac=lambda x: a @ x + b,
        bounds=[(0, 1)] * n,
        constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1, "jac": lambda x: np.ones(n)}],
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not res.success:
        raise ValueError("Convex solver failed")
    x = res.x
    g = a @ x + b
    active = x > 1e-5
    lag = np.mean(g[active])
    return verify(
        {"solution": x, "cost": res.fun},
        equality=(abs(x.sum() - 1), 1e-8),
        stationarity=(max(abs(g[active] - lag)), 1e-5),
        dual_feasibility=np.all(g[~active] >= lag - 1e-5),
    )


reg(
    41,
    "Convex quadratic resource allocation on simplex",
    "Nonlinear optimization",
    "min ½xᵀQx+cᵀx, x≥0, Σx=1",
    lambda j: {"quadratic": [[3, 0.2, 0], [0.2, 4, 0], [0, 0, 5]], "linear": [j / 10, 1, 0]},
    simplex_qp,
)


def fractional(p):
    c, d = arr(p["numerator"]), arr(p["denominator"])
    A = arr(p["A"], 2)
    b = arr(p["b"])
    n = len(c)
    constant = positive(p["constant"])
    if len(d) != n or A.shape != (len(b), n) or np.any(d < 0) or np.any(b < 0):
        raise ValueError("Positive denominator and feasible origin required")
    # Charnes Cooper transformation, variables y=x*t, t=1/(d'x+d0)
    res = linprog(
        -np.r_[c, 0.0],
        A_ub=np.c_[A, -b],
        b_ub=np.zeros(len(b)),
        A_eq=[np.r_[d, constant]],
        b_eq=[1],
        bounds=(0, None),
        method="highs",
    )
    if not res.success or res.x[-1] <= 0:
        raise ValueError("Fractional model unsolved")
    x = res.x[:-1] / res.x[-1]
    v = (c @ x) / (d @ x + constant)
    return verify(
        {"solution": x, "ratio": v},
        feasibility=np.all(A @ x <= b + 1e-7),
        transformed_objective=(abs(v + res.fun), 1e-7),
    )


reg(
    42,
    "Linear fractional programming",
    "Fractional optimization",
    "max cᵀx/(dᵀx+d₀) subject to Ax≤b",
    lambda j: {"numerator": [3, j + 2], "denominator": [1, 2], "A": [[1, 1], [2, 1]], "b": [10, 12], "constant": 2},
    fractional,
)


def regret(p):
    a = arr(p["payoff"], 2, 10000)
    regret = a.max(0) - a
    worst = regret.max(1)
    choice = int(np.argmin(worst))
    return verify(
        {"choice": choice, "maximum_regret": worst[choice], "regret_matrix": regret},
        minimax=worst[choice] == min(worst),
        nonnegative=np.all(regret >= 0),
    )


reg(
    43,
    "Savage minimax regret",
    "Decision science",
    "choose action minimizing maximum opportunity loss",
    lambda j: {"payoff": [[3, 6, j], [5, 2, 8], [1, j + 2, 4]]},
    regret,
)


def evpi(p):
    a = arr(p["payoff"], 2)
    q = arr(p["probabilities"])
    if a.shape[1] != len(q) or np.any(q < 0) or abs(q.sum() - 1) > 1e-8:
        raise ValueError("Probability vector required")
    e = a @ q
    v = a.max(0) @ q
    return verify(
        {"action": int(e.argmax()), "without_information": e.max(), "perfect_information": v, "EVPI": v - e.max()},
        nonnegative=v >= e.max() - 1e-9,
    )


reg(
    44,
    "Expected value of perfect information",
    "Decision science",
    "EVPI=E[max payoff]−max E[payoff]",
    lambda j: {"payoff": [[3, 6, j], [5, 2, 8], [1, j + 2, 4]], "probabilities": [0.3, 0.4, 0.3]},
    evpi,
)


def markov(p):
    P = arr(p["transition"], 2, 400)
    n = len(P)
    if P.shape != (n, n) or np.any(P <= 0) or np.any(abs(P.sum(1) - 1) > 1e-8):
        raise ValueError("Positive row-stochastic matrix required")
    A = np.r_[P.T - np.eye(n), np.ones((1, n))]
    b = np.r_[np.zeros(n), 1]
    v = linalg.lstsq(A, b)[0]
    return verify(
        {"stationary": v},
        balance=(np.linalg.norm(v @ P - v), 1e-9),
        normalization=(abs(v.sum() - 1), 1e-9),
        positive=np.all(v >= 0),
    )


reg(
    45,
    "Ergodic Markov-chain steady-state flow",
    "Stochastic processes",
    "πP=π, Σπ=1",
    lambda j: {"transition": [[0.75, 0.25], [j / 15, 1 - j / 15]]},
    markov,
)


def absorbing(p):
    Q = arr(p["transient"], 2, 400)
    R = arr(p["absorption"], 2, 400)
    n = len(Q)
    if (
        Q.shape != (n, n)
        or R.shape[0] != n
        or np.any(Q < 0)
        or np.any(R < 0)
        or np.any(abs(Q.sum(1) + R.sum(1) - 1) > 1e-8)
        or max(abs(linalg.eigvals(Q))) >= 1
    ):
        raise ValueError("Invalid absorbing chain")
    N = linalg.solve(np.eye(n) - Q, np.eye(n))
    B = N @ R
    return verify(
        {"fundamental": N, "absorption_probabilities": B, "expected_steps": N.sum(1)},
        balance=(np.linalg.norm(B - Q @ B - R), 1e-9),
        probability=(np.max(abs(B.sum(1) - 1)), 1e-9),
    )


reg(
    46,
    "Absorbing Markov chain first-passage",
    "Stochastic processes",
    "N=(I−Q)⁻¹, B=NR",
    lambda j: {"transient": [[0.2, 0.3], [j / 30, 0.4]], "absorption": [[0.2, 0.3], [0.2, 0.4 - j / 30]]},
    absorbing,
)


def pest(p):
    # Markov-chain degradation/replacement age policy, analytic renewal reward
    h = arr(p["hazard"])
    p_cost = positive(p["planned"])
    f_cost = positive(p["failure"])
    if np.any(h <= 0) or np.any(h >= 1) or len(h) > 100:
        raise ValueError("Hazard probabilities must be interior")
    survival = np.r_[1, np.cumprod(1 - h)]
    ages = np.arange(1, len(h) + 1)
    cost = (p_cost * survival[1:] + f_cost * (1 - survival[1:])) / np.cumsum(survival[:-1])
    i = int(np.argmin(cost))
    return verify(
        {"optimal_age": int(ages[i]), "cost_rates": cost, "minimum_cost": cost[i]},
        minimum=cost[i] == cost.min(),
        survival_monotone=np.all(np.diff(survival) <= 0),
    )


reg(
    47,
    "Preventive age-replacement renewal policy",
    "Maintenance",
    "min [Cp S(t)+Cf(1−S(t))]/E[min(T,t)]",
    lambda j: {"hazard": [0.03, 0.08, 0.13, 0.2, 0.31, 0.4], "planned": j + 4, "failure": 30},
    pest,
)


def gambler(p):
    N = integer(p["target"], 2, 100)
    start = integer(p["start"], 1, N - 1)
    prob = float(p["win"])
    if not 0 < prob < 1:
        raise ValueError("Interior win probability")
    # Bellman system and analytic ruin probability
    a = np.eye(N - 1)
    b = np.zeros(N - 1)
    b[-1] = prob
    for i in range(N - 1):
        if i > 0:
            a[i, i - 1] = -(1 - prob)
        if i < N - 2:
            a[i, i + 1] = -prob
    x = linalg.solve(a, b)
    r = (1 - prob) / prob
    ref = start / N if abs(r - 1) < 1e-9 else (1 - r**start) / (1 - r**N)
    return verify(
        {"reaching_target_probability": x[start - 1], "state_values": x},
        formula=(abs(x[start - 1] - ref), 1e-8),
        bellman=(np.linalg.norm(a @ x - b), 1e-9),
    )


# OR-48 is a special case of OR-46; retain as acceptance fixture/related demonstration,
# not a new family. Remove it from separate counting by not registering.
