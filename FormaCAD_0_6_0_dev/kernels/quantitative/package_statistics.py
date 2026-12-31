"""Curated package-backed statistical model families. Probability models have
typed distribution contracts and actual samples; inference has statistic checks."""

from __future__ import annotations
import math, warnings
import numpy as np
from scipy import stats
from kernels.quantitative.core import add, arr, integer, positive, verify


def reg(i, title, category, eq, fixture, solve):
    add(
        "statistics",
        f"STAT-{i:03d}",
        title,
        category,
        "PG",
        eq,
        [(f"reference case {j}", fixture(j)) for j in range(1, 11)],
        solve,
    )


# Stable names, explicitly distinct distributions rather than aliases, merely
# shifted families, or location/scale variants. Some generalized laws contain
# previously implemented simpler laws as special cases.
DIST = [
    ("Beta prime", "betaprime", {"a": 2.2, "b": 5.0}, "a", "f(x)=x^{a−1}(1+x)^{−a−b}/B(a,b)"),
    ("Burr XII", "burr12", {"c": 2.1, "d": 3.5}, "d", "F(x)=1−(1+x^c)^−d"),
    ("Dagum (Burr III)", "burr", {"c": 3.1, "d": 2.5}, "d", "F(x)=(1+x^−c)^−d"),
    ("Generalized extreme value", "genextreme", {"c": 0.1}, "c", "F(x)=exp(−(1−cx)^{1/c})"),
    ("Generalized Pareto excess law", "genpareto", {"c": 0.15}, "c", "F(x)=1−(1+cx)^−1/c"),
    ("Gompertz lifetime", "gompertz", {"c": 1.3}, "c", "F(x)=1−exp[−c(eˣ−1)]"),
    ("Rice amplitude", "rice", {"b": 1.2}, "b", "f(x)=x exp[−(x²+b²)/2] I₀(bx)"),
    (
        "Noncentral chi-square",
        "ncx2",
        {"df": 4.0, "nc": 1.0},
        "nc",
        "sum of squares of shifted standard normal variables",
    ),
    ("Noncentral t", "nct", {"df": 8.0, "nc": 0.5}, "nc", "T=(Z+δ)/√(V/ν)"),
    ("Noncentral F", "ncf", {"dfn": 6.0, "dfd": 12.0, "nc": 0.5}, "nc", "F=(X_nc/ν₁)/(Y/ν₂)"),
    ("Johnson bounded SB", "johnsonsb", {"a": 0.5, "b": 2.0}, "a", "Z=a+b log[X/(1−X)]"),
    ("Johnson unbounded SU", "johnsonsu", {"a": 0.5, "b": 2.0}, "a", "Z=a+b asinh(X)"),
    (
        "Generalized hyperbolic",
        "genhyperbolic",
        {"p": 0.7, "a": 2.2, "b": 0.3},
        "b",
        "density proportional to exp(bx)(1+x²)^{(p−1/2)/2}K_{p−1/2}(a√(1+x²))",
    ),
    ("Skew-normal", "skewnorm", {"a": 1.2}, "a", "f(x)=2φ(x)Φ(ax)"),
    ("Skew-Cauchy", "skewcauchy", {"a": 0.2}, "a", "piecewise Cauchy scale for positive and negative x"),
    ("Generalized normal exponential power", "gennorm", {"beta": 1.5}, "beta", "f(x)=β exp(−|x|^β)/(2Γ(1/β))"),
    ("Generalized logistic type I", "genlogistic", {"c": 1.4}, "c", "F(x)=(1+e^−x)^−c"),
    ("Generalized gamma Stacy", "gengamma", {"a": 2.5, "c": 1.6}, "c", "f(x)=c x^{ac−1}exp(−x^c)/Γ(a), c>0"),
    ("Log-uniform", "loguniform", {"a": 1.0, "b": 4.0}, "b", "f(x)=1/[x log(b/a)]"),
    ("Mielke beta-kappa", "mielke", {"k": 2.6, "s": 3.1}, "k", "F(x)=x^k/(1+x^s)^{k/s}"),
    ("Crystal Ball tail", "crystalball", {"beta": 1.7, "m": 5.0}, "beta", "Gaussian core with continuous power tail"),
    ("ARGUS endpoint", "argus", {"chi": 1.2}, "chi", "f(x) ∝ x√(1−x²) exp[−χ²(1−x²)/2], 0<x<1"),
    ("Bradford bounded", "bradford", {"c": 1.3}, "c", "F(x)=log(1+cx)/log(1+c)"),
    ("Double gamma symmetric", "dgamma", {"a": 2.3}, "a", "f(x)=|x|^{a−1}exp(−|x|)/(2Γ(a))"),
    ("Exponentially modified Gaussian", "exponnorm", {"K": 0.9}, "K", "X=Z+Exp(mean K)"),
    ("Exponential power survival", "exponpow", {"b": 1.4}, "b", "F(x)=1−exp(1−exp(x^b))"),
    ("Birnbaum–Saunders fatigue life", "fatiguelife", {"c": 0.5}, "c", "X=[(cZ+√(c²Z²+4))/2]²"),
    ("Inverse gamma", "invgamma", {"a": 5.0}, "a", "f(x)=x^{−a−1}exp(−1/x)/Γ(a)"),
    ("Von Mises circular angle", "vonmises_line", {"kappa": 1.5}, "kappa", "f(θ)=exp(κ cos θ)/(2π I₀(κ))"),
    ("Wrapped Cauchy angle", "wrapcauchy", {"c": 0.2}, "c", "f(θ)=(1−c²)/(2π(1+c²−2c cos θ))"),
    ("Wigner semicircle", "semicircular", {"scale": 1.0}, "scale", "f(x)=2√(1−x²)/π for |x|<1"),
    ("Raised cosine bounded", "cosine", {"scale": 1.0}, "scale", "f(x)=(1+cos x)/(2π), |x|≤π"),
    ("Yule–Simon count", "yulesimon", {"alpha": 3.4}, "alpha", "P(X=k)=α B(k,α+1)"),
    ("Zipf discrete power law", "zipf", {"a": 4.3}, "a", "P(X=k)=k^−a/ζ(a)"),
    ("Skellam count difference", "skellam", {"mu1": 3.5, "mu2": 2.1}, "mu1", "X=P₁−P₂ for independent Poisson counts"),
    (
        "Beta binomial predictive count",
        "betabinom",
        {"n": 20, "a": 2.0, "b": 3.0},
        "a",
        "P(X=k)=binom(n,k)B(k+a,n−k+b)/B(a,b)",
    ),
    (
        "Fisher noncentral hypergeometric",
        "nchypergeom_fisher",
        {"M": 40, "n": 15, "N": 10, "odds": 1.7},
        "odds",
        "weighted conditional sampling without replacement",
    ),
    (
        "Wallenius noncentral hypergeometric",
        "nchypergeom_wallenius",
        {"M": 40, "n": 15, "N": 10, "odds": 1.7},
        "odds",
        "sequential biased sampling without replacement",
    ),
    ("Logarithmic series count", "logser", {"p": 0.3}, "p", "P(X=k)=−pᵏ/[k log(1−p)]"),
    ("Planck discrete Gibbs law", "planck", {"lambda_": 1.1}, "lambda_", "P(X=k)=(1−e^−λ)e^−λk"),
]
# Planck law is a shifted geometric law, not a new family. Explicitly exclude it.
DIST = [r for r in DIST if r[1] != "planck"]
DISCRETE = {"yulesimon", "zipf", "skellam", "betabinom", "nchypergeom_fisher", "nchypergeom_wallenius", "logser"}


def dist_fixture(j, initial, param):
    d = dict(initial)
    # Distinct fixtures, bounded shape changes. All are scientifically one family.
    d[param] = d[param] + j * 0.015
    return {"parameters": d, "quantiles": [0.1, 0.25, 0.5, 0.75, 0.9], "samples": 100, "seed": 100 + j}


def law(p, name, initial):
    kw = p["parameters"]
    q = arr(p["quantiles"])
    n = integer(p["samples"], 20, 10000)
    seed = integer(p["seed"], 0, 2**31 - 1)
    if (
        set(kw) != set(initial)
        or not all(type(v) in (float, int) and abs(v) <= 1e4 for v in kw.values())
        or np.any(q <= 0)
        or np.any(q >= 1)
    ):
        raise ValueError("Invalid probability model parameters")
    dist = getattr(stats, name)(**kw)
    x = dist.ppf(q)
    cdf = dist.cdf(x)
    if not np.isfinite(x).all():
        raise ValueError("Quantile undefined")
    if name in DISCRETE:
        identity = np.all(cdf + 1e-7 >= q) and np.all(dist.cdf(x - 1) <= q + 1e-7)
        pm = dist.pmf(x)
        prob = np.allclose(pm, cdf - dist.cdf(x - 1), atol=2e-6)
    else:
        identity = np.max(abs(cdf - q)) < 2e-6
        pdf = dist.pdf(x)
        prob = np.isfinite(pdf).all() and np.all(pdf >= 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu, var = dist.stats(moments="mv")
        sample = dist.rvs(size=n, random_state=np.random.default_rng(seed))
    a, b = dist.support()
    return verify(
        {
            "quantiles": x,
            "cdf": cdf,
            "mean": float(mu) if np.isfinite(mu) else None,
            "variance": float(var) if np.isfinite(var) else None,
            "sample": sample,
            "sample_mean": float(np.mean(sample)),
        },
        quantile_inverse=identity,
        density_or_mass_identity=prob,
        support=np.isfinite(sample).all() and np.all(sample >= a) and np.all(sample <= b),
    )


for i, (title, name, initial, param, eq) in enumerate(DIST, 51):
    reg(
        i,
        title + " probability distribution",
        "Probability distribution",
        eq,
        lambda j, b=initial, k=param: dist_fixture(j, b, k),
        lambda p, n=name, b=initial: law(p, n, b),
    )


# Inference/statistics models; package outputs are checked against explicit formula
# or independently specified distributions, not simply asserted valid.
def pair(j):
    rng = np.random.default_rng(1500 + j)
    x = rng.normal(0, 1, 36)
    y = rng.normal(j / 10, 1.4, 40)
    return {"x": x.tolist(), "y": y.tolist()}


def single(j):
    return {"x": np.random.default_rng(1500 + j).normal(j / 10, 1, 40).tolist()}


def result(r, expected, tol=1e-6):
    return verify(
        {"statistic": float(r.statistic), "p_value": float(r.pvalue)},
        statistic=(abs(r.statistic - expected), tol),
        p_value_in_unit_interval=0 <= r.pvalue <= 1,
    )


def levene(p, center):
    groups = [arr(p[k]) for k in ("x", "y")]
    z = [abs(a - (np.mean(a) if center == "mean" else np.median(a))) for a in groups]
    allz = np.concatenate(z)
    n = len(allz)
    g = np.mean(allz)
    f = sum(len(v) * (v.mean() - g) ** 2 for v in z) / (sum(np.sum((v - v.mean()) ** 2) for v in z) / (n - 2))
    return result(stats.levene(*groups, center=center), f)


def bartlett(p):
    groups = [arr(p[k]) for k in ("x", "y")]
    N = sum(len(x) for x in groups)
    k = len(groups)
    v = [x.var(ddof=1) for x in groups]
    df = np.array([len(x) - 1 for x in groups])
    pool = np.dot(df, v) / (N - k)
    expected = ((N - k) * np.log(pool) - np.dot(df, np.log(v))) / (1 + (sum(1 / df) - 1 / (N - k)) / (3 * (k - 1)))
    return result(stats.bartlett(*groups), expected)


def kruskal(p):
    groups = [arr(p[k]) for k in ("x", "y", "z")]
    ranks = stats.rankdata(np.concatenate(groups))
    n = len(ranks)
    s = 0
    start = 0
    for x in groups:
        s += ranks[start : start + len(x)].sum() ** 2 / len(x)
        start += len(x)
    h = (12 * s / (n * (n + 1)) - 3 * (n + 1)) / stats.tiecorrect(ranks)
    return result(stats.kruskal(*groups), h)


def friedman(p):
    a = arr(p["blocks"], 2)
    n, k = a.shape
    if k < 3 or n < 3:
        raise ValueError("At least three treatments and blocks")
    r = stats.rankdata(a, axis=1)
    v = 12 / (n * k * (k + 1)) * np.sum(r.sum(0) ** 2) - 3 * n * (k + 1)
    ties = 0
    for row in a:
        counts = np.unique(row, return_counts=True)[1]
        ties += np.sum(counts**3 - counts)
    v /= 1 - ties / (n * k * (k * k - 1))
    return result(stats.friedmanchisquare(*a.T), v)


def jarque(p):
    x = arr(p["x"])
    s = stats.skew(x)
    k = stats.kurtosis(x)
    return result(stats.jarque_bera(x), len(x) / 6 * (s * s + k * k / 4))


def ks_one(p):
    x = arr(p["x"])
    mu = p["mean"]
    sd = positive(p["std"])
    z = np.sort(x)
    n = len(z)
    F = stats.norm.cdf(z, loc=mu, scale=sd)
    d = max(np.max(np.arange(1, n + 1) / n - F), np.max(F - np.arange(n) / n))
    return result(stats.kstest(z, "norm", args=(mu, sd)), d)


def sign(p):
    d = arr(p["x"]) - p["center"]
    n = np.count_nonzero(d)
    k = np.count_nonzero(d > 0)
    if n == 0:
        raise ValueError("Nonzero differences required")
    r = stats.binomtest(k, n, 0.5)
    tail = min(1, 2 * stats.binom.cdf(min(k, n - k), n, 0.5))
    return verify({"positive": k, "total": n, "p_value": r.pvalue}, two_sided_tail=(abs(r.pvalue - tail), 1e-8))


def fligner(p):
    g = [arr(p[k]) for k in ("x", "y")]
    z = [abs(a - np.median(a)) for a in g]
    ranks = stats.rankdata(np.concatenate(z))
    scores = stats.norm.ppf(ranks / (2 * (len(ranks) + 1)) + 0.5)
    n = len(z[0])
    m = scores.mean()
    v = scores.var(ddof=1)
    H = (n * (scores[:n].mean() - m) ** 2 + len(z[1]) * (scores[n:].mean() - m) ** 2) / v
    return result(stats.fligner(*g), H)


def ansari(p):
    x, y = arr(p["x"]), arr(p["y"])
    n = len(x) + len(y)
    ranks = stats.rankdata(np.r_[x, y])
    a = np.minimum(ranks, n - ranks + 1)
    return result(stats.ansari(x, y), a[: len(x)].sum())


def mood(p):
    x, y = arr(p["x"]), arr(p["y"])
    n = len(x) + len(y)
    m = len(x)
    rank = stats.rankdata(np.r_[x, y])
    mood = np.sum((rank[:m] - (n + 1) / 2) ** 2)
    mu = m * (n * n - 1) / 12
    var = m * (n - m) * (n + 1) * (n * n - 4) / 180
    return result(stats.mood(x, y), (mood - mu) / math.sqrt(var))


def pearson_gof(p):
    o = arr(p["observed"])
    e = arr(p["expected"])
    if np.any(e <= 0) or np.any(o < 0) or abs(o.sum() - e.sum()) > 1e-8:
        raise ValueError("Counts and equal totals required")
    return result(stats.chisquare(o, e), np.sum((o - e) ** 2 / e))


def gtest(p):
    o = arr(p["observed"])
    e = arr(p["expected"])
    if np.any(e <= 0) or np.any(o <= 0) or abs(o.sum() - e.sum()) > 1e-8:
        raise ValueError("Positive counts and equal totals required")
    return result(stats.power_divergence(o, e, lambda_="log-likelihood"), 2 * np.sum(o * np.log(o / e)))


def cvm(p):
    x = arr(p["x"])
    z = np.sort(x)
    n = len(z)
    u = stats.norm.cdf(z)
    w = 1 / (12 * n) + np.sum((u - (2 * np.arange(1, n + 1) - 1) / (2 * n)) ** 2)
    return result(stats.cramervonmises(z, "norm"), w)


def energy(p):
    x, y = arr(p["x"]), arr(p["y"])
    if len(x) * len(y) > 1e6 or max(len(x), len(y)) > 1000:
        raise ValueError("Pairwise work budget")
    v = stats.energy_distance(x, y)
    ref = 2 * np.abs(x[:, None] - y).mean() - np.abs(x[:, None] - x).mean() - np.abs(y[:, None] - y).mean()
    return verify({"energy_distance": v}, definition=(abs(v * v - ref), 1e-7))


def wasserstein(p):
    x, y = arr(p["x"]), arr(p["y"])
    r = stats.wasserstein_distance(x, y)
    z = np.sort(np.unique(np.r_[x, y]))
    diff = np.abs(
        np.searchsorted(np.sort(x), z[:-1], side="right") / len(x)
        - np.searchsorted(np.sort(y), z[:-1], side="right") / len(y)
    )
    expected = np.dot(diff, np.diff(z))
    return verify({"distance": r}, cdf_integral=(abs(r - expected), 1e-7))


def entropy(p):
    x = arr(p["counts"])
    y = arr(p["expected"])
    if np.any(x <= 0) or np.any(y <= 0):
        raise ValueError("Positive vectors required")
    a = x / x.sum()
    b = y / y.sum()
    h = stats.entropy(a)
    kl = stats.entropy(a, b)
    return verify(
        {"entropy": h, "KL": kl},
        shannon=(abs(h + np.sum(a * np.log(a))), 1e-8),
        relative=(abs(kl - np.sum(a * np.log(a / b))), 1e-8),
        nonnegative=kl >= -1e-10,
    )


def binom_exact(p):
    n = integer(p["n"], 1, 500)
    k = integer(p["successes"], 0, n)
    prob = float(p["probability"])
    if not 0 < prob < 1:
        raise ValueError("Interior probability required")
    r = stats.binomtest(k, n, prob)
    di = stats.binom.pmf(np.arange(n + 1), n, prob)
    target = di[k]
    expected = di[di <= target * (1 + 1e-7)].sum()
    return verify({"proportion": k / n, "p_value": r.pvalue}, enumerated_tail=(abs(r.pvalue - expected), 1e-7))


def permutation_mean(p):
    x, y = arr(p["x"]), arr(p["y"])
    if len(x) + len(y) > 16:
        raise ValueError("Exact permutation budget")
    from itertools import combinations

    z = np.r_[x, y]
    n = len(x)
    stat = x.mean() - y.mean()
    count = N = 0
    for ii in combinations(range(len(z)), n):
        s = z[list(ii)].sum()
        v = s / n - (z.sum() - s) / len(y)
        N += 1
        count += abs(v) >= abs(stat) - 1e-10
    r = stats.permutation_test(
        (x, y), lambda a, b: np.mean(a) - np.mean(b), n_resamples=np.inf, alternative="two-sided"
    )
    # scipy uses twice smaller one-sided tail, which need not equal absolute-tail
    # for unequal sample sizes; require equal sample sizes for this definition.
    if len(x) != len(y):
        raise ValueError("Equal group sizes required")
    return verify({"statistic": stat, "p_value": r.pvalue}, enumeration=(abs(r.pvalue - count / N), 1e-8))


def rank_biserial(p):
    x, y = arr(p["x"]), arr(p["y"])
    u = stats.mannwhitneyu(x, y).statistic
    r = 2 * u / (len(x) * len(y)) - 1
    ref = np.sign(x[:, None] - y).mean()
    return verify({"rank_biserial": r}, pairwise=(abs(r - ref), 1e-8))


def cohens(p):
    x, y = arr(p["x"]), arr(p["y"])
    v = ((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2)
    if v <= 0:
        raise ValueError("Positive pooled variance")
    r = (x.mean() - y.mean()) / math.sqrt(v)
    t = stats.ttest_ind(x, y, equal_var=True).statistic
    return verify({"cohens_d": r}, pooled_t=(abs(r - t * math.sqrt(1 / len(x) + 1 / len(y))), 1e-8))


counts = lambda j: {"observed": [10 + j, 20, 30 - j], "expected": [20, 20, 20]}
entries = [
    (
        101,
        "Levene and Brown–Forsythe variance test",
        "Hypothesis testing",
        "ANOVA on absolute deviations from group means or medians",
        lambda j: {**pair(j), "center": "mean" if j % 2 else "median"},
        lambda p: (
            levene(p, p["center"])
            if p["center"] in ("mean", "median")
            else (_ for _ in ()).throw(ValueError("center must be mean or median"))
        ),
    ),
    (103, "Bartlett equal-variance test", "Hypothesis testing", "corrected log pooled variation ratio", pair, bartlett),
    (
        104,
        "Kruskal–Wallis multisample rank test",
        "Nonparametric inference",
        "H=12ΣRᵢ²/nᵢ/[N(N+1)]−3(N+1)",
        lambda j: {**pair(j), "z": np.random.default_rng(1800 + j).normal(0.5, 1, 38).tolist()},
        kruskal,
    ),
    (
        105,
        "Friedman randomized block rank test",
        "Nonparametric inference",
        "χ² rank statistic across paired blocks",
        lambda j: {"blocks": np.random.default_rng(j).normal(size=(12, 4)).tolist()},
        friedman,
    ),
    (106, "Jarque–Bera normality", "Goodness of fit", "JB=n(S²+K²/4)/6", single, jarque),
    (
        107,
        "One-sample Kolmogorov–Smirnov",
        "Goodness of fit",
        "D=sup|Fₙ−F₀|",
        lambda j: {**single(j), "mean": 0.0, "std": 1.0},
        ks_one,
    ),
    (
        108,
        "Exact median sign test",
        "Nonparametric inference",
        "number of positives ~ Bin(n,1/2)",
        lambda j: {**single(j), "center": 0.0},
        sign,
    ),
    (
        109,
        "Fligner–Killeen scale test",
        "Nonparametric inference",
        "rank-normal scores of absolute median deviations",
        pair,
        fligner,
    ),
    (110, "Ansari–Bradley dispersion test", "Nonparametric inference", "sum of symmetric ranks", pair, ansari),
    (111, "Mood scale-rank test", "Nonparametric inference", "standardized squared centered rank sum", pair, mood),
    (
        112,
        "Pearson goodness-of-fit chi-square",
        "Goodness of fit",
        "χ²=Σ(O−E)²/E over fixed categories",
        counts,
        pearson_gof,
    ),
    (113, "Likelihood-ratio G-test", "Goodness of fit", "G=2ΣO log(O/E)", counts, gtest),
    (114, "Cramér–von Mises one-sample", "Goodness of fit", "W²=1/(12n)+Σ(F(xᵢ)−(2i−1)/(2n))²", single, cvm),
    (115, "Energy distance of distributions", "Distribution comparison", "D²=2E|X−Y|−E|X−X′|−E|Y−Y′|", pair, energy),
    (116, "Wasserstein one-dimensional metric", "Distribution comparison", "W₁=∫|F−G|dx", pair, wasserstein),
    (
        117,
        "Shannon entropy and relative entropy",
        "Information theory",
        "H=−Σp log p; KL=Σp log(p/q)",
        lambda j: {"counts": [j + 1, 5, 4], "expected": [4, 3, 2]},
        entropy,
    ),
    (
        118,
        "Exact binomial proportion test",
        "Hypothesis testing",
        "sum of null masses at least as extreme as observed",
        lambda j: {"n": 30, "successes": j + 5, "probability": 0.4},
        binom_exact,
    ),
    (
        119,
        "Exact permutation mean test",
        "Randomization inference",
        "two-sided enumeration of exchangeable group assignments",
        lambda j: {"x": [1, j / 10, 3, 4], "y": [2, 5, 6, 7]},
        permutation_mean,
    ),
    (120, "Rank-biserial effect size", "Effect size", "r=2U/(nm)−1", pair, rank_biserial),
    (121, "Cohen standardized mean difference", "Effect size", "d=(x̄−ȳ)/s_pooled", pair, cohens),
]
for i, t, c, e, f, s in entries:
    reg(i, t, c, e, f, s)
