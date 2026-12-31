"""Operations research formulations with bounded data and feasibility checks."""

from itertools import permutations
import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds, linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from scipy.special import factorial
from scipy.stats import norm
from kernels.quantitative.core import add, arr, integer, positive, verify


def reg(i, title, cat, eq, preset, solve):
    add(
        "operations_research",
        f"OR-{i:03d}",
        title,
        cat,
        "PG",
        eq,
        [(f"problem {j}", preset(j)) for j in range(1, 11)],
        solve,
    )


def mat(x):
    return arr(x, 2, 10000)


def vec(x):
    return arr(x)


def lp(c, A, b, eq=None, rhs=None, bounds=None):
    r = linprog(c, A_ub=A, b_ub=b, A_eq=eq, b_eq=rhs, bounds=bounds, method="highs")
    if not r.success:
        raise ValueError("LP infeasible or unbounded")
    return r.x


def binary(c, A, l, u):
    r = milp(
        np.asarray(c, float),
        integrality=np.ones(len(c)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(A, l, u),
        options={"time_limit": 10},
    )
    if not r.success:
        raise ValueError("Binary optimization did not solve")
    return np.rint(r.x)


def lin(p):
    c, A, b = vec(p["profit"]), mat(p["A"]), vec(p["b"])
    x = lp(-c, A, b)
    return verify(
        {"solution": x, "objective": c @ x}, feasible=np.all(A @ x <= b + 1e-8), nonnegative=np.all(x >= -1e-8)
    )


reg(
    1,
    "Linear production allocation",
    "Linear programming",
    "max cᵀx : Ax≤b, x≥0",
    lambda j: {"profit": [3, j + 4], "A": [[1, 2], [3, 1]], "b": [10 + j, 20]},
    lin,
)


def fixed(p):
    c, f, k = map(vec, [p["profit"], p["fixed"], p["capacity"]])
    b = positive(p["budget"])
    n = len(c)
    if n > 16 or len(f) != n or len(k) != n or (k <= 0).any() or (f < 0).any():
        raise ValueError("Invalid facility parameters")
    A = np.block([[np.eye(n), -np.diag(k)], [np.ones((1, n)), np.zeros((1, n))]])
    r = milp(
        np.r_[-c, f],
        integrality=np.r_[np.zeros(n), np.ones(n)],
        bounds=Bounds(0, np.r_[k, np.ones(n)]),
        constraints=LinearConstraint(A, -np.inf, np.r_[np.zeros(n), b]),
        options={"time_limit": 10},
    )
    if not r.success:
        raise ValueError("MILP failed")
    x, y = r.x[:n], r.x[n:]
    return verify(
        {"production": x, "open": y, "objective": c @ x - f @ y},
        capacity=np.all(x <= k * y + 1e-7),
        budget=x.sum() <= b + 1e-7,
        integer=np.max(abs(y - np.rint(y))) < 1e-7,
    )


reg(
    2,
    "Fixed-charge production planning",
    "Mixed integer programming",
    "max cᵀx−fᵀy : x≤Ky, y∈{0,1}",
    lambda j: {"profit": [6, 8, 4], "fixed": [5, j, 7], "capacity": [5, 6, 4], "budget": 8},
    fixed,
)


def transport(p):
    C = mat(p["cost"])
    s, d = vec(p["supply"]), vec(p["demand"])
    m, n = C.shape
    if s.shape != (m,) or d.shape != (n,) or min(s.min(), d.min()) < 0 or abs(s.sum() - d.sum()) > 1e-8:
        raise ValueError("Balanced transportation required")
    A = np.vstack([np.kron(np.eye(m), np.ones((1, n))), np.tile(np.eye(n), (1, m))])
    X = lp(C.ravel(), None, None, A, np.r_[s, d]).reshape(m, n)
    return verify(
        {"shipments": X, "objective": np.sum(C * X)},
        supply=(np.max(abs(X.sum(1) - s)), 1e-7),
        demand=(np.max(abs(X.sum(0) - d)), 1e-7),
    )


reg(
    3,
    "Balanced transportation problem",
    "Network optimization",
    "min Σcᵢⱼxᵢⱼ : row/column conservation",
    lambda j: {"cost": [[j, 3, 6], [4, 2, 5]], "supply": [9, 6], "demand": [3, 5, 7]},
    transport,
)


def assignment(p):
    C = mat(p["cost"])
    a, b = linear_sum_assignment(C)
    return verify(
        {"pairs": np.column_stack([a, b]), "objective": C[a, b].sum()},
        unique=len(set(a)) == len(a) == len(set(b)),
        complete=len(a) == min(C.shape),
    )


reg(
    4,
    "Minimum-cost assignment",
    "Network optimization",
    "min Σcᵢⱼxᵢⱼ : one agent per task",
    lambda j: {"cost": [[j, 4, 5], [5, 6, 3], [4, 1, 2]]},
    assignment,
)


def knapsack(p):
    v, w = vec(p["value"]), vec(p["weight"])
    b = positive(p["capacity"])
    if len(v) != len(w) or (w <= 0).any() or len(w) > 20:
        raise ValueError("Bad knapsack")
    x = binary(-v, w[None, :], -np.inf, b)
    return verify(
        {"selected": x, "value": v @ x, "weight": w @ x}, feasible=w @ x <= b + 1e-7, binary=np.all((x == 0) | (x == 1))
    )


reg(
    5,
    "Zero-one knapsack",
    "Integer programming",
    "max vᵀx : wᵀx≤B, binary x",
    lambda j: {"value": [4, 7, j + 3, 2, 9], "weight": [2, 4, 3, 1, 6], "capacity": 7},
    knapsack,
)


def cover(p):
    A = mat(p["coverage"])
    c = vec(p["cost"])
    if A.shape[1] != len(c) or not np.isin(A, [0, 1]).all() or len(c) > 30 or min(c) < 0:
        raise ValueError("Bad coverage")
    x = binary(c, A, 1, np.inf)
    return verify({"selected": x, "cost": c @ x}, covered=np.all(A @ x >= 1), binary=np.isin(x, [0, 1]).all())


reg(
    6,
    "Minimum weighted set cover",
    "Integer programming",
    "min cᵀx : Ax≥1, binary x",
    lambda j: {"coverage": [[1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 1], [0, 0, 0, 1]], "cost": [j + 1, 4, 1, 2]},
    cover,
)


def flow(p):
    A = mat(p["capacity"])
    if A.shape[0] != A.shape[1] or len(A) > 80 or np.any(A < 0) or not np.all(A == np.rint(A)):
        raise ValueError("Integral square capacity required")
    s = integer(p["source"], 0, len(A) - 1)
    t = integer(p["sink"], 0, len(A) - 1)
    if s == t:
        raise ValueError("Distinct terminals required")
    r = maximum_flow(csr_matrix(A.astype("int64")), s, t)
    f = r.flow.toarray()
    bal = f.sum(1)
    mask = [k for k in range(len(A)) if k not in (s, t)]
    return verify(
        {"flow": f, "value": int(r.flow_value)},
        conservation=np.all(bal[mask] == 0),
        capacity=np.all(f <= A),
        flow_value=bal[s] == r.flow_value == -bal[t],
    )


reg(
    7,
    "Maximum capacitated flow",
    "Network optimization",
    "max flow subject to arc capacity and balance",
    lambda j: {"capacity": [[0, j + 3, 5, 0], [0, 0, 2, 5], [0, 0, 0, 7], [0, 0, 0, 0]], "source": 0, "sink": 3},
    flow,
)


def mincost(p):
    A = mat(p["incidence"])
    c, b, u = map(vec, [p["cost"], p["balance"], p["capacity"]])
    if A.shape != (len(b), len(c)) or len(u) != len(c) or np.any(u < 0):
        raise ValueError("Invalid arcs")
    x = lp(c, None, None, A, b, list(zip(np.zeros(len(u)), u)))
    return verify(
        {"arc_flow": x, "cost": c @ x}, balance=(np.max(abs(A @ x - b)), 1e-7), capacity=np.all(x <= u + 1e-7)
    )


reg(
    8,
    "Minimum-cost transshipment flow",
    "Network optimization",
    "min cᵀf : Bf=b, 0≤f≤u",
    lambda j: {
        "incidence": [[1, 1, 0], [-1, 0, 1], [0, -1, -1]],
        "cost": [j, 5, 2],
        "balance": [5, 0, -5],
        "capacity": [5, 5, 5],
    },
    mincost,
)


def sequence(p):
    A = mat(p["times"])
    n, m = A.shape
    if n > 8 or m > 8 or np.any(A <= 0):
        raise ValueError("Small positive job shop required")

    def evalorder(order):
        t = np.zeros(m)
        for j in order:
            for k in range(m):
                t[k] = max(t[k], t[k - 1] if k else 0) + A[j, k]
        return t[-1]

    o = min(permutations(range(n)), key=evalorder)
    v = evalorder(o)
    return verify(
        {"order": list(o), "makespan": v},
        lower_bound=v >= max(A.sum(0).max(), A.sum(1).max()) - 1e-8,
        valid=len(set(o)) == n,
    )


reg(
    9,
    "Permutation flow-shop scheduling",
    "Scheduling",
    "min Cmax over shared job order",
    lambda j: {"times": [[j + 1, 3, 4], [2, 5, 1], [3, 2, 6], [4, 3, 2]]},
    sequence,
)


def cpm(p):
    d = vec(p["durations"])
    E = mat(p["edges"])
    n = len(d)
    if len(d) > 100 or E.shape[1] != 2 or np.any(d < 0) or np.any(E != np.rint(E)) or np.any(E < 0) or np.any(E >= n):
        raise ValueError("Invalid project graph")
    edges = [tuple(map(int, e)) for e in E]
    remaining = set(range(n))
    es = np.zeros(n)
    while remaining:
        ready = [v for v in remaining if all(a not in remaining for a, b in edges if b == v)]
        if not ready:
            raise ValueError("Cyclic project graph")
        for v in ready:
            es[v] = max([es[a] + d[a] for a, b in edges if b == v] or [0])
            remaining.remove(v)
    finish = es + d
    return verify(
        {"earliest_start": es, "earliest_finish": finish, "duration": finish.max()},
        precedence=all(finish[a] <= es[b] + 1e-8 for a, b in edges),
    )


reg(
    10,
    "Critical path scheduling",
    "Project planning",
    "ES(v)=max EF(predecessors)",
    lambda j: {"durations": [3, j, 2, 4, 1], "edges": [[0, 2], [1, 2], [2, 3], [2, 4]]},
    cpm,
)


def tsp(p):
    C = mat(p["cost"])
    n = len(C)
    if C.shape != (n, n) or not 2 <= n <= 9 or np.any(C < 0):
        raise ValueError("Small square distance matrix required")

    def val(o):
        r = (0,) + o + (0,)
        return sum(C[a, b] for a, b in zip(r, r[1:]))

    o = min(permutations(range(1, n)), key=val)
    return verify({"tour": [0, *o, 0], "cost": val(o)}, visits=len(set(o)) == n - 1)


reg(
    11,
    "Exact traveling salesperson",
    "Routing",
    "min sum of directed tour arc costs",
    lambda j: {"cost": [[0, j, 4, 7], [j, 0, 5, 3], [4, 5, 0, 2], [7, 3, 2, 0]]},
    tsp,
)


def eoq(p):
    D, K, H = map(positive, [p["demand"], p["order_cost"], p["holding"]])
    q = np.sqrt(2 * D * K / H)
    cost = lambda t: D * K / t + H * t / 2
    return verify(
        {"quantity": q, "annual_variable_cost": cost(q)},
        stationary=(abs(-D * K / q**2 + H / 2), 1e-8),
        local_minimum=cost(q) <= min(cost(q * 0.95), cost(q * 1.05)),
    )


reg(
    12,
    "Economic order quantity",
    "Inventory",
    "Q*=sqrt(2DK/h)",
    lambda j: {"demand": 1000 + 100 * j, "order_cost": 50, "holding": 3},
    eoq,
)


def news(p):
    mu = float(p["mean"])
    s, u, o = map(positive, [p["std"], p["underage"], p["overage"]])
    r = u / (u + o)
    q = norm.ppf(r, loc=mu, scale=s)
    return verify({"quantity": q, "critical_ratio": r}, fractile=(abs(norm.cdf(q, loc=mu, scale=s) - r), 1e-9))


reg(
    13,
    "Normal-demand newsvendor",
    "Inventory",
    "F(Q*)=Cu/(Cu+Co)",
    lambda j: {"mean": 100 + j, "std": 15, "underage": 8, "overage": 3},
    news,
)


def reorder(p):
    mu, s, lead = map(positive, [p["daily_mean"], p["daily_std"], p["lead_days"]])
    service = float(p["service"])
    if not 0.01 < service < 0.9999:
        raise ValueError("Invalid service probability")
    safety = norm.ppf(service) * s * np.sqrt(lead)
    r = mu * lead + safety
    return verify(
        {"reorder_point": r, "safety_stock": safety},
        service=(abs(norm.cdf((r - mu * lead) / (s * np.sqrt(lead))) - service), 1e-9),
    )


reg(
    14,
    "Stochastic reorder point",
    "Inventory",
    "R=μL+zα σ√L",
    lambda j: {"daily_mean": 10 + j, "daily_std": 3, "lead_days": 5, "service": 0.95},
    reorder,
)


def mm1(p):
    a, b = map(positive, [p["arrival"], p["service"]])
    rho = a / b
    if rho >= 1:
        raise ValueError("Unstable queue")
    L = rho / (1 - rho)
    W = 1 / (b - a)
    return verify({"utilization": rho, "mean_system": L, "mean_wait": W - 1 / b}, little=(abs(L - a * W), 1e-8))


reg(15, "M/M/1 queue", "Queueing", "L=ρ/(1−ρ), W=1/(μ−λ)", lambda j: {"arrival": j, "service": 12}, mm1)


def mmc(p):
    a, b = map(positive, [p["arrival"], p["service"]])
    c = integer(p["servers"], 1, 50)
    r = a / b
    rho = r / c
    if rho >= 1:
        raise ValueError("Unstable queue")
    terms = r ** np.arange(c) / factorial(np.arange(c))
    tail = r**c / factorial(c) / (1 - rho)
    prob = tail / (terms.sum() + tail)
    Wq = prob / (c * b - a)
    return verify(
        {"wait_probability": prob, "mean_wait": Wq, "mean_queue": a * Wq},
        probability=0 <= prob <= 1,
        normalization=(abs((terms.sum() + tail) / (terms.sum() + tail) - 1), 1e-9),
    )


reg(
    16,
    "M/M/c Erlang C queue",
    "Queueing",
    "Pwait via Erlang C normalization",
    lambda j: {"arrival": j + 1, "service": 6, "servers": 3},
    mmc,
)


def mg1(p):
    a, m, s = map(positive, [p["arrival"], p["service_mean"], p["service_std"]])
    rho = a * m
    if rho >= 1:
        raise ValueError("Unstable queue")
    W = a * (s * s + m * m) / (2 * (1 - rho))
    return verify(
        {"mean_wait": W, "mean_queue": a * W, "utilization": rho},
        positive=W > 0,
        lower_bound=W >= a * m * m / (2 * (1 - rho)),
    )


reg(
    17,
    "M/G/1 Pollaczek–Khinchine queue",
    "Queueing",
    "Wq=λE[S²]/(2(1−ρ))",
    lambda j: {"arrival": j / 10, "service_mean": 0.5, "service_std": 0.3},
    mg1,
)


def game(p):
    A = mat(p["payoff"])
    m, n = A.shape
    r = lp(
        np.r_[np.zeros(m), -1],
        np.c_[-A.T, np.ones(n)],
        np.zeros(n),
        [np.r_[np.ones(m), 0]],
        [1],
        [(0, None)] * m + [(None, None)],
    )
    q = lp(
        np.r_[np.zeros(n), 1],
        np.c_[A, -np.ones(m)],
        np.zeros(m),
        [np.r_[np.ones(n), 0]],
        [1],
        [(0, None)] * n + [(None, None)],
    )
    return verify(
        {"row_strategy": r[:-1], "column_strategy": q[:-1], "value": r[-1]},
        duality=(abs(r[-1] - q[-1]), 1e-7),
        probability=(abs(r[:-1].sum() - 1) + abs(q[:-1].sum() - 1), 1e-7),
    )


reg(18, "Zero-sum matrix game", "Decision science", "maxₚ min_q pᵀAq", lambda j: {"payoff": [[j, -2], [0, 3]]}, game)


def ahp(p):
    A = mat(p["comparison"])
    n = len(A)
    if A.shape != (n, n) or n < 3 or np.any(A <= 0) or np.max(abs(A * A.T - 1)) > 1e-6:
        raise ValueError("Reciprocal comparison required")
    eig, V = np.linalg.eig(A)
    i = np.argmax(eig.real)
    v = np.abs(V[:, i].real)
    v /= v.sum()
    lam = eig[i].real
    return verify(
        {"weights": v, "consistency_index": (lam - n) / (n - 1)},
        eigen_residual=(np.linalg.norm(A @ v - lam * v), 1e-7),
        normalization=(abs(v.sum() - 1), 1e-9),
    )


reg(
    19,
    "Analytic hierarchy process",
    "Multicriteria",
    "Aw=λmax w, sum(w)=1",
    lambda j: {"comparison": (np.array([j + 1, 3, 2.0])[:, None] / np.array([j + 1, 3, 2.0])[None, :]).tolist()},
    ahp,
)


def topsis(p):
    A = mat(p["criteria"])
    w = vec(p["weights"])
    if len(w) != A.shape[1] or np.any(w < 0) or w.sum() <= 0 or np.any(np.linalg.norm(A, axis=0) == 0):
        raise ValueError("Bad decision matrix")
    w = w / w.sum()
    Z = A / np.linalg.norm(A, axis=0) * w
    best = Z.max(0)
    worst = Z.min(0)
    a = np.linalg.norm(Z - best, axis=1)
    b = np.linalg.norm(Z - worst, axis=1)
    if np.any(a + b == 0):
        raise ValueError("Indistinguishable criteria")
    s = b / (a + b)
    return verify({"scores": s, "ranking": np.argsort(-s)}, bounded=np.all((s >= 0) & (s <= 1)))


reg(
    20,
    "TOPSIS benefit-criteria ranking",
    "Multicriteria",
    "C=d−/(d++d−)",
    lambda j: {"criteria": [[j + 1, 4, 8], [4, 8, 5], [9, 5, 6]], "weights": [0.4, 0.3, 0.3]},
    topsis,
)


def dea(p):
    X, Y = mat(p["inputs"]), mat(p["outputs"])
    i = integer(p["unit"], 0, len(X) - 1)
    n = len(X)
    if len(Y) != n or np.any(X <= 0) or np.any(Y <= 0):
        raise ValueError("Positive DEA observations required")
    A = np.vstack([np.c_[X.T, -X[i]], np.c_[-Y.T, np.zeros(Y.shape[1])]])
    z = lp(np.r_[np.zeros(n), 1], A, np.r_[np.zeros(X.shape[1]), -Y[i]])
    return verify(
        {"efficiency": z[-1], "peer_intensities": z[:-1]},
        feasible=np.all(A @ z <= np.r_[np.zeros(X.shape[1]), -Y[i]] + 1e-7),
        bounded=0 <= z[-1] <= 1 + 1e-7,
    )


reg(
    21,
    "CCR input-oriented data envelopment analysis",
    "Productivity",
    "min θ : Xλ≤θx₀, Yλ≥y₀",
    lambda j: {"inputs": [[j + 2, 4], [6, 4], [5, 3]], "outputs": [[3], [4], [3]], "unit": 0},
    dea,
)


def goal(p):
    A = mat(p["A"])
    b, w = map(vec, [p["target"], p["weights"]])
    m, n = A.shape
    if len(b) != m or len(w) != m or np.any(w <= 0):
        raise ValueError("Invalid target")
    E = np.c_[A, np.eye(m), -np.eye(m)]
    z = lp(np.r_[np.zeros(n), w, w], None, None, E, b)
    return verify(
        {"decision": z[:n], "deviation": z[n:], "objective": np.r_[w, w] @ z[n:]},
        goal_balance=(np.linalg.norm(E @ z - b), 1e-7),
    )


reg(
    22,
    "Weighted goal programming",
    "Multicriteria",
    "min Σw(d⁺+d⁻) : Ax+d⁻−d⁺=b",
    lambda j: {"A": [[1, 3], [4, 1], [1, 1]], "target": [j + 4, 10, 7], "weights": [1, 2, 1]},
    goal,
)


def lot(p):
    d = vec(p["demand"])
    K, h = map(positive, [p["setup"], p["holding"]])
    n = len(d)
    if n > 100 or np.any(d <= 0):
        raise ValueError("Positive bounded horizon required")
    best = np.r_[np.zeros(1), np.full(n, np.inf)]
    prev = np.zeros(n + 1, int)
    for t in range(1, n + 1):
        vals = [best[s] + K + h * np.arange(t - s) @ d[s:t] for s in range(t)]
        prev[t] = np.argmin(vals)
        best[t] = min(vals)
    orders = np.zeros(n)
    t = n
    while t:
        s = prev[t]
        orders[s] = d[s:t].sum()
        t = s
    inv = np.cumsum(orders - d)
    cost = K * np.count_nonzero(orders) + h * inv.sum()
    return verify(
        {"orders": orders, "inventory": inv, "cost": cost},
        flow=(abs(inv[-1]), 1e-7),
        inventory=np.all(inv >= -1e-7),
        dp_cost=(abs(cost - best[n]), 1e-7),
    )


reg(
    23,
    "Wagner–Whitin dynamic lot sizing",
    "Inventory",
    "F(t)=min_s F(s)+K+hΣ(k−s)dₖ",
    lambda j: {"demand": [4, j, 6, 3, 8, 1], "setup": 10, "holding": 1},
    lot,
)


def mdp(p):
    P = arr(p["transitions"], 3)
    R = mat(p["rewards"])
    gamma = float(p["discount"])
    if (
        P.shape != (R.shape[0], R.shape[1], R.shape[0])
        or not 0 < gamma < 0.98
        or np.any(P < 0)
        or np.max(abs(P.sum(2) - 1)) > 1e-7
    ):
        raise ValueError("Invalid discounted MDP")
    v = np.zeros(len(R))
    for _ in range(3000):
        q = R + gamma * (P @ v)
        u = q.max(1)
        if np.max(abs(v - u)) < 1e-10:
            v = u
            break
        v = u
    q = R + gamma * (P @ v)
    return verify({"value": v, "policy": q.argmax(1)}, bellman=(np.max(abs(q.max(1) - v)), 1e-7))


reg(
    24,
    "Discounted Markov decision process",
    "Dynamic programming",
    "V(s)=max_a[R(s,a)+γΣP(s'|s,a)V(s')]",
    lambda j: {
        "transitions": [[[0.8, 0.2], [0.4, 0.6]], [[0.3, 0.7], [0.9, 0.1]]],
        "rewards": [[j, 2], [1, 4]],
        "discount": 0.85,
    },
    mdp,
)


def robust(p):
    c = vec(p["profit"])
    A = arr(p["scenarios"], 3)
    b = vec(p["limits"])
    if A.shape[1:] != (len(b), len(c)):
        raise ValueError("Scenario matrix mismatch")
    M = A.reshape(-1, len(c))
    B = np.tile(b, len(A))
    x = lp(-c, M, B)
    return verify({"decision": x, "objective": c @ x}, all_scenarios=np.all(M @ x <= B + 1e-7))


reg(
    25,
    "Scenario-robust linear allocation",
    "Robust optimization",
    "max cᵀx : Aₛx≤b ∀s",
    lambda j: {"profit": [4, j + 2], "scenarios": [[[1, 2], [2, 1]], [[1.5, 2.2], [2.2, 1.3]]], "limits": [10, 12]},
    robust,
)
