"""Multivariate probability and inferential operators backed by SciPy and
scikit-learn. All stochastic samples are seeded; expected identities and
fitted-model residuals are evaluated with bounded inputs."""

import numpy as np
from scipy import stats, linalg, special
from sklearn.linear_model import HuberRegressor, ElasticNet, GammaRegressor
from sklearn.covariance import LedoitWolf, MinCovDet
from kernels.quantitative.core import add, arr, integer, positive, verify


def reg(i, t, c, e, f, solver):
    add("statistics", f"STAT-{i:03d}", t, c, "PG", e, [(f"case {j}", f(j)) for j in range(1, 11)], solver)


def draws(p):
    return integer(p["samples"], 20, 10000), np.random.default_rng(integer(p["seed"], 0, 2**31 - 1))


def params(p, keys):
    q = p["parameters"]
    if not isinstance(q, dict) or set(q) != set(keys):
        raise ValueError("Multivariate parameter contract mismatch")
    return q


def budget(n, k):
    if n * k > 100000:
        raise ValueError("Sample cell budget exceeded")


def spd(v):
    a = arr(v, 2, 100)
    if len(a) != a.shape[1] or not np.allclose(a, a.T) or np.min(linalg.eigvalsh(a)) <= 0:
        raise ValueError("Symmetric positive definite matrix required")
    return a


def multivariate_normal(p):
    q = params(p, ("mean", "covariance"))
    mu = arr(q["mean"])
    A = spd(q["covariance"])
    n, rng = draws(p)
    budget(n, len(mu))
    if A.shape != (len(mu), len(mu)):
        raise ValueError("Shape mismatch")
    d = stats.multivariate_normal(mu, A)
    x = d.rvs(size=n, random_state=rng).reshape(n, len(mu))
    expected = -0.5 * (len(mu) * np.log(2 * np.pi) + np.linalg.slogdet(A)[1])
    return verify(
        {
            "sample": x,
            "sample_mean": x.mean(0),
            "sample_covariance": np.atleast_2d(np.cov(x, rowvar=False)),
            "log_density_at_mean": d.logpdf(mu),
        },
        normalizer=(abs(d.logpdf(mu) - expected), 1e-8),
        finite=np.isfinite(x).all(),
    )


def multivariate_t(p):
    q = params(p, ("location", "shape", "df"))
    mu = arr(q["location"])
    A = spd(q["shape"])
    df = positive(q["df"], 2, 1000)
    n, rng = draws(p)
    budget(n, len(mu))
    if A.shape != (len(mu), len(mu)):
        raise ValueError("Shape mismatch")
    d = stats.multivariate_t(mu, A, df)
    x = d.rvs(size=n, random_state=rng).reshape(n, len(mu))
    k = len(mu)
    expected = (
        special.gammaln((df + k) / 2)
        - special.gammaln(df / 2)
        - 0.5 * (k * np.log(df * np.pi) + np.linalg.slogdet(A)[1])
    )
    return verify(
        {"sample": x, "sample_mean": x.mean(0), "log_density_at_location": d.logpdf(mu)},
        normalizer=(abs(d.logpdf(mu) - expected), 1e-8),
        finite=np.isfinite(x).all(),
    )


def dirichlet(p):
    a = arr(params(p, ("alpha",))["alpha"], 1, 50)
    n, rng = draws(p)
    budget(n, len(a))
    if np.any(a <= 0) or len(a) < 2:
        raise ValueError("Positive concentration vector")
    d = stats.dirichlet(a)
    x = d.rvs(size=n, random_state=rng)
    mu = a / a.sum()
    expected = special.gammaln(a.sum()) - special.gammaln(a).sum() + np.dot(a - 1, np.log(mu))
    return verify(
        {"sample": x, "mean": mu, "log_density_at_mean": d.logpdf(mu)},
        simplex=(np.max(abs(x.sum(1) - 1)), 1e-8),
        density=(abs(d.logpdf(mu) - expected), 1e-8),
        nonnegative=np.all(x >= 0),
    )


def multinomial(p):
    q = params(p, ("probabilities", "trials"))
    a = arr(q["probabilities"], 1, 50)
    N = integer(q["trials"], 1, 100000)
    n, rng = draws(p)
    budget(n, len(a))
    if np.any(a <= 0) or abs(a.sum() - 1) > 1e-8:
        raise ValueError("Interior probabilities summing to one")
    d = stats.multinomial(N, a)
    x = d.rvs(size=n, random_state=rng)
    v = x[0]
    lp = special.gammaln(N + 1) - special.gammaln(v + 1).sum() + v @ np.log(a)
    return verify(
        {"sample": x, "mean": N * a}, fixed_total=np.all(x.sum(1) == N), log_probability=(abs(d.logpmf(v) - lp), 1e-8)
    )


def wishart(p, inverse=False):
    q = params(p, ("scale", "df"))
    S = spd(q["scale"])
    df = integer(q["df"], len(S) + 2, 1000)
    n, rng = draws(p)
    if n * len(S) ** 2 > 50000:
        raise ValueError("Sample cell budget")
    d = stats.invwishart(df, S) if inverse else stats.wishart(df, S)
    x = np.asarray(d.rvs(size=n, random_state=rng)).reshape(n, len(S), len(S))
    mu = S / (df - len(S) - 1) if inverse else df * S
    # Check theoretical normalizer at a fixed SPD matrix independently by
    # evaluating the published log-density expression.
    A = x[0]
    k = len(S)
    logS = np.linalg.slogdet(S)[1]
    logA = np.linalg.slogdet(A)[1]
    c = df * k / 2 * np.log(2) + special.multigammaln(df / 2, k)
    expected = (
        (df / 2 * logS - (df + k + 1) / 2 * logA - 0.5 * np.trace(linalg.solve(A, S)) - c)
        if inverse
        else ((df - k - 1) / 2 * logA - 0.5 * np.trace(linalg.solve(S, A)) - df / 2 * logS - c)
    )
    return verify(
        {"sample": x.reshape(n, -1), "matrix_shape": [k, k], "mean": mu},
        density=(abs(d.logpdf(A) - expected), 1e-7),
        spd=np.all(np.linalg.eigvalsh(x) > 0),
    )


def multi_fix(j, params):
    return {"parameters": params(j), "samples": 100, "seed": 110 + j}


M = [
    (
        122,
        "Multivariate Gaussian",
        "exp[−½(x−μ)ᵀΣ⁻¹(x−μ)] / √((2π)^k det Σ)",
        lambda j: {"mean": [j / 10, 2], "covariance": [[1, 0.3], [0.3, 2]]},
        multivariate_normal,
    ),
    (
        123,
        "Multivariate Student t",
        "Γ((ν+d)/2)/(Γ(ν/2)(νπ)^{d/2}|Σ|^{1/2}) (1+δ/ν)^{−(ν+d)/2}",
        lambda j: {"location": [0, 1], "shape": [[1, 0.3], [0.3, 2]], "df": j + 4},
        multivariate_t,
    ),
    (124, "Dirichlet simplex distribution", "f(x)∝∏xᵢ^{αᵢ−1}", lambda j: {"alpha": [j / 4 + 1, 2, 3]}, dirichlet),
    (
        125,
        "Multinomial count distribution",
        "P(X=x)=n!∏pᵢ^{xᵢ}/xᵢ!",
        lambda j: {"probabilities": [0.2, 0.3, 0.5], "trials": j + 10},
        multinomial,
    ),
    (126, "Wishart random covariance", "W=Σ zᵢ zᵢᵀ", lambda j: {"scale": [[1, 0.25], [0.25, 2]], "df": j + 5}, wishart),
    (
        127,
        "Inverse Wishart random covariance",
        "f(X)∝|X|^{−(ν+p+1)/2}exp(−tr(ΨX⁻¹)/2)",
        lambda j: {"scale": [[1, 0.25], [0.25, 2]], "df": j + 5},
        lambda p: wishart(p, True),
    ),
]
for i, t, e, f, solver in M:
    reg(i, t, "Multivariate probability distribution", e, lambda j, f=f: multi_fix(j, f), solver)


def regression_fixture(j):
    rng = np.random.default_rng(500 + j)
    X = rng.normal(size=(60, 2))
    y = 1 + 2 * X[:, 0] - 0.5 * X[:, 1] + rng.normal(0, 0.2, size=60)
    y[0] += j
    return {"X": X.tolist(), "y": y.tolist()}


def data(p):
    X = arr(p["X"], 2)
    y = arr(p["y"])
    if len(X) != len(y) or len(X) < 5 or X.shape[1] > 30:
        raise ValueError("Invalid regression data")
    return X, y


def huber(p):
    X, y = data(p)
    eps = positive(p["epsilon"], 1, 3)
    m = HuberRegressor(epsilon=eps, alpha=0, max_iter=300).fit(X, y)
    r = y - m.predict(X)
    g = np.clip(r / m.scale_, -eps, eps)
    return verify(
        {
            "coefficients": m.coef_,
            "intercept": m.intercept_,
            "scale": m.scale_,
            "outliers": m.outliers_,
            "rmse": np.sqrt(np.mean(r * r)),
        },
        score_equations=(np.linalg.norm(np.c_[np.ones(len(X)), X].T @ g), 0.02),
        positive_scale=m.scale_ > 0,
    )


def theilsen(p):
    X, y = data(p)
    if X.shape[1] != 1 or len(x := y) > 500:
        raise ValueError("One predictor and bounded sample required")
    v = stats.theilslopes(y, X[:, 0])
    slopes = [(y[i] - y[j]) / (X[i, 0] - X[j, 0]) for i in range(len(y)) for j in range(i) if X[i, 0] != X[j, 0]]
    return verify(
        {"slope": v.slope, "intercept": v.intercept, "confidence_interval": [v.low_slope, v.high_slope]},
        median_pairwise=(abs(v.slope - np.median(slopes)), 1e-8),
    )


def elastic(p):
    X, y = data(p)
    a = positive(p["alpha"])
    r = float(p["l1_ratio"])
    if not 0 < r < 1:
        raise ValueError("Interior mixing ratio")
    m = ElasticNet(alpha=a, l1_ratio=r, fit_intercept=True, max_iter=10000, tol=1e-10).fit(X, y)
    res = m.predict(X) - y
    g = X.T @ res / len(X) + a * (1 - r) * m.coef_
    active = abs(m.coef_) > 1e-8
    violation = max(
        np.max(abs(g[active] + a * r * np.sign(m.coef_[active]))) if np.any(active) else 0,
        np.max(np.maximum(0, abs(g[~active]) - a * r)) if np.any(~active) else 0,
    )
    return verify(
        {
            "coefficients": m.coef_,
            "intercept": m.intercept_,
            "objective": 0.5 * np.mean(res**2)
            + a * r * abs(m.coef_).sum()
            + 0.5 * a * (1 - r) * np.dot(m.coef_, m.coef_),
        },
        KKT=(violation, 1e-6),
        intercept_gradient=(abs(res.mean()), 1e-7),
    )


def gamma_glm(p):
    X, y = data(p)
    if np.any(y <= 0):
        raise ValueError("Positive responses required")
    a = positive(p["alpha"], 0, 10)
    m = GammaRegressor(alpha=a, max_iter=1000, tol=1e-10).fit(X, y)
    mu = m.predict(X)
    g = 1 - y / mu
    return verify(
        {"coefficients": m.coef_, "intercept": m.intercept_, "mean_prediction": mu},
        positive_mean=np.all(mu > 0),
        score=(np.linalg.norm(X.T @ g / len(X) + a * m.coef_), 1e-6),
        intercept=(abs(g.mean()), 1e-6),
    )


def shrinkage_cov(p):
    X = arr(p["X"], 2)
    if len(X) < 5 or X.shape[1] > 30:
        raise ValueError("Invalid sample matrix")
    m = LedoitWolf().fit(X)
    E = (X - X.mean(0)).T @ (X - X.mean(0)) / len(X)
    target = np.eye(X.shape[1]) * np.trace(E) / X.shape[1]
    ref = (1 - m.shrinkage_) * E + m.shrinkage_ * target
    return verify(
        {"covariance": m.covariance_, "shrinkage": m.shrinkage_},
        identity=(np.linalg.norm(m.covariance_ - ref), 1e-8),
        psd=min(linalg.eigvalsh(m.covariance_)) >= -1e-8,
    )


def robust_cov(p):
    X = arr(p["X"], 2)
    if len(X) < 15 or X.shape[1] > 8:
        raise ValueError("Bounded sample matrix")
    m = MinCovDet(random_state=42).fit(X)
    selected = X[m.support_]
    alpha = 0.975
    factor = alpha / stats.chi2.cdf(stats.chi2.ppf(alpha, X.shape[1]), X.shape[1] + 2)
    ref = np.cov(selected, rowvar=False, bias=True) * factor
    return verify(
        {"covariance": m.covariance_, "location": m.location_, "support": m.support_},
        support_mean=(np.linalg.norm(selected.mean(0) - m.location_), 1e-8),
        support_cov=(np.linalg.norm(m.covariance_ - ref), 1e-7),
        psd=min(linalg.eigvalsh(m.covariance_)) >= -1e-8,
    )


def partial(p):
    X = arr(p["X"], 2)
    if X.shape[1] < 3 or X.shape[1] > 20:
        raise ValueError("At least three variables")
    R = np.corrcoef(X, rowvar=False)
    precision = linalg.inv(R)
    v = -precision / np.sqrt(np.outer(np.diag(precision), np.diag(precision)))
    np.fill_diagonal(v, 1)
    # Check first-pair partial correlation via residualization against all others.
    Z = np.c_[np.ones(len(X)), X[:, 2:]]
    r = X[:, 0] - Z @ linalg.lstsq(Z, X[:, 0])[0]
    s = X[:, 1] - Z @ linalg.lstsq(Z, X[:, 1])[0]
    ref = np.corrcoef(r, s)[0, 1]
    return verify({"partial_correlation": v}, residualization=(abs(v[0, 1] - ref), 1e-8))


def concordance(p):
    x, y = arr(p["x"]), arr(p["y"])
    if len(x) != len(y):
        raise ValueError("Paired sample required")
    denom = x.var() + y.var() + (x.mean() - y.mean()) ** 2
    if denom <= 0:
        raise ValueError("Undefined coefficient")
    c = 2 * np.mean((x - x.mean()) * (y - y.mean())) / denom
    ref = 1 - np.mean((x - y) ** 2) / denom
    return verify({"concordance": c}, mse_identity=(abs(c - ref), 1e-8))


def icc(p):
    x = arr(p["ratings"], 2)
    n, k = x.shape
    if n < 3 or k < 2:
        raise ValueError("Balanced ratings matrix")
    grand = x.mean()
    between = k * np.sum((x.mean(1) - grand) ** 2)
    within = np.sum((x - x.mean(1)[:, None]) ** 2)
    bm = between / (n - 1)
    wm = within / (n * (k - 1))
    r = (bm - wm) / (bm + (k - 1) * wm)
    return verify(
        {"ICC_1_1": r, "between_ms": bm, "within_ms": wm},
        variance_decomposition=(abs(np.sum((x - grand) ** 2) - between - within), 1e-8),
    )


def p_adjust(p):
    a = arr(p["p_values"])
    n = len(a)
    method = p["method"]
    if np.any(a < 0) or np.any(a > 1) or method not in ("bonferroni", "holm", "BH", "BY"):
        raise ValueError("Invalid p-values or method")
    idx = np.argsort(a)
    z = a[idx]
    rank = np.arange(1, n + 1)
    if method == "bonferroni":
        adj = z * n
    elif method == "holm":
        adj = np.maximum.accumulate(z * (n - rank + 1))
    else:
        adj = np.minimum.accumulate((z * n / rank * (sum(1 / rank) if method == "BY" else 1))[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    r = np.empty(n)
    r[idx] = adj
    alpha = positive(p["alpha"], 0, 1)
    return verify(
        {"adjusted": r, "reject": r <= alpha},
        ordered=np.all(np.diff(adj) >= -1e-10),
        bounds=np.all(r >= a - 1e-10) and np.all(r <= 1),
    )


def wilson(p):
    n = integer(p["n"], 1, 100000)
    k = integer(p["successes"], 0, n)
    a = positive(p["alpha"], 0, 0.5)
    z = stats.norm.ppf(1 - a / 2)
    q = k / n
    d = 1 + z * z / n
    mid = (q + z * z / (2 * n)) / d
    h = z * np.sqrt(q * (1 - q) / n + z * z / (4 * n * n)) / d
    lo = max(0, mid - h)
    hi = min(1, mid + h)
    # score confidence set endpoints satisfy score equation (except boundaries)
    error = max([abs(n * (q - b) ** 2 - z * z * b * (1 - b)) for b in [lo, hi] if 1e-10 < b < 1 - 1e-10] or [0])
    return verify({"interval": [lo, hi], "proportion": q}, score_inversion=(error, 1e-7), contains=lo <= q <= hi)


def exact_ci(p):
    n = integer(p["n"], 1, 100000)
    k = integer(p["successes"], 0, n)
    a = positive(p["alpha"], 0, 0.5)
    lo = 0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    e = max(
        abs(stats.binom.sf(k - 1, n, lo) - a / 2) if k else 0, abs(stats.binom.cdf(k, n, hi) - a / 2) if k < n else 0
    )
    return verify({"interval": [lo, hi]}, binomial_tail=(e, 1e-7), contains=lo <= k / n <= hi)


def ljung(p):
    x = arr(p["series"])
    n = len(x)
    k = integer(p["lags"], 1, min(n - 2, 50))
    z = x - x.mean()
    v = np.dot(z, z)
    if v <= 0:
        raise ValueError("Constant series")
    r = np.array([z[i:] @ z[:-i] / v for i in range(1, k + 1)])
    Q = n * (n + 2) * np.sum(r * r / (n - np.arange(1, k + 1)))
    ref = stats.chi2.sf(Q, k)
    return verify(
        {"statistic": Q, "p_value": ref, "acf": r},
        autocovariance=(np.max(abs(r - np.correlate(z, z, "full")[n : n + k] / v)), 1e-8),
        nonnegative=Q >= 0,
    )


def cramer_v(p):
    a = arr(p["table"], 2)
    if np.any(a < 0) or np.any(a.sum(0) <= 0) or np.any(a.sum(1) <= 0) or min(a.shape) < 2:
        raise ValueError("Nondegenerate contingency table required")
    stat, _, _, e = stats.chi2_contingency(a, correction=False)
    v = np.sqrt(stat / (a.sum() * (min(a.shape) - 1)))
    r = np.sqrt(np.sum((a - e) ** 2 / e) / (a.sum() * (min(a.shape) - 1)))
    return verify({"cramers_V": v}, formula=(abs(v - r), 1e-8), range=0 <= v <= 1 + 1e-9)


def sample_matrix(j):
    return {"X": np.random.default_rng(j + 300).normal(size=(65, 3)).tolist()}


def pair(j):
    x = np.arange(20) + np.random.default_rng(j).normal(size=20)
    y = x + np.random.default_rng(j + 99).normal(j / 5, 2, size=20)
    return {"x": x.tolist(), "y": y.tolist()}


entries = [
    (
        128,
        "Huber robust M-estimator regression",
        "Regression",
        "min Huber residual loss with scale",
        lambda j: {**regression_fixture(j), "epsilon": 1.35},
        huber,
    ),
    (
        129,
        "Theil–Sen median-slope regression",
        "Regression",
        "median of all distinct pairwise slopes",
        lambda j: {
            "X": np.arange(25).reshape(-1, 1).tolist(),
            "y": (2 * np.arange(25) + np.sin(np.arange(25) * j) + 1).tolist(),
        },
        theilsen,
    ),
    (
        130,
        "Elastic net combined regularization",
        "Regression",
        "min squared loss + α[r||β||₁+(1−r)||β||²/2]",
        lambda j: {**regression_fixture(j), "alpha": 0.1, "l1_ratio": 0.5},
        elastic,
    ),
    (
        131,
        "Gamma generalized linear model",
        "Regression",
        "positive Gamma response with log link",
        lambda j: {
            "X": np.random.default_rng(j).normal(size=(50, 2)).tolist(),
            "y": np.exp(np.linspace(0, 1, 50) + np.random.default_rng(j + 40).normal(0, 0.1, size=50)).tolist(),
            "alpha": 0.1,
        },
        gamma_glm,
    ),
    (132, "Ledoit–Wolf shrinkage covariance", "Multivariate estimation", "Σ̂=(1−λ)S+λμI", sample_matrix, shrinkage_cov),
    (
        133,
        "Minimum covariance determinant robust location",
        "Multivariate estimation",
        "minimum-determinant subset covariance",
        sample_matrix,
        robust_cov,
    ),
    (
        134,
        "Partial correlation conditioned on other variables",
        "Multivariate inference",
        "ρᵢⱼ·others=−Ωᵢⱼ/√(ΩᵢᵢΩⱼⱼ)",
        sample_matrix,
        partial,
    ),
    (135, "Lin concordance correlation", "Agreement", "ρc=2cov/(σₓ²+σᵧ²+(μₓ−μᵧ)²)", pair, concordance),
    (
        136,
        "One-way random-effects intraclass correlation",
        "Agreement",
        "ICC(1,1)=(MSB−MSW)/(MSB+(k−1)MSW)",
        lambda j: {"ratings": (np.arange(18)[:, None] + np.random.default_rng(j).normal(size=(18, 3))).tolist()},
        icc,
    ),
    (
        137,
        "Multiple hypothesis adjustment procedures",
        "Multiple testing",
        "Bonferroni, Holm, BH or BY in one family",
        lambda j: {
            "p_values": [0.001, 0.02, j / 100, 0.3, 0.8],
            "method": ["bonferroni", "holm", "BH", "BY"][j % 4],
            "alpha": 0.05,
        },
        p_adjust,
    ),
    (
        138,
        "Wilson score proportion confidence interval",
        "Confidence intervals",
        "inversion of binomial score test",
        lambda j: {"n": 30, "successes": j + 5, "alpha": 0.05},
        wilson,
    ),
    (
        139,
        "Clopper–Pearson exact proportion interval",
        "Confidence intervals",
        "beta quantile inversion of binomial tails",
        lambda j: {"n": 30, "successes": j + 5, "alpha": 0.05},
        exact_ci,
    ),
    (
        140,
        "Ljung–Box serial-correlation test",
        "Time series diagnostic",
        "Q=n(n+2)Σ rₖ²/(n−k)",
        lambda j: {"series": np.random.default_rng(j).normal(size=100).tolist(), "lags": 5},
        ljung,
    ),
    (
        141,
        "Cramér V nominal association",
        "Effect size",
        "V=√(χ²/[n(min(rows,cols)−1)])",
        lambda j: {"table": [[10 + j, 4, 5], [3, 7, 8]]},
        cramer_v,
    ),
]
for i, t, c, e, f, solver in entries:
    reg(i, t, c, e, f, solver)
