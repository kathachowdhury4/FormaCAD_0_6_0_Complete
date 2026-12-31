"""Independent statistical families: probability models, inference, regression,
time series and stochastic estimation. Every family has ten deterministic fixtures.
"""

from __future__ import annotations
import numpy as np
from scipy import stats, linalg
from sklearn.linear_model import Ridge, Lasso, LogisticRegression, PoissonRegressor, QuantileRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, log_loss
from kernels.quantitative.core import add, arr, integer, positive, verify


def reg(key, title, cat, eq, fixture, solve, upgrade=None):
    add("statistics", "STAT-" + key, title, cat, "PG", eq, [fixture(i) for i in range(1, 11)], solve, upgrade)


def dist_model(p, name, discrete=False):
    spec = DIST[name]
    parameters = p["parameters"]
    if set(parameters) != set(spec[1]):
        raise ValueError("Distribution parameter contract mismatch")
    dist = spec[0](**parameters)
    q = arr(p["quantiles"])
    if np.any((q <= 0) | (q >= 1)):
        raise ValueError("Quantile probabilities strictly between zero and one")
    x = dist.ppf(q)
    cdf = dist.cdf(x)
    mu, var = dist.stats(moments="mv")
    n = integer(p["samples"], 20, 10000)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite quantiles")
    if discrete:
        identity = np.all(cdf + 1e-12 >= q) and np.all(dist.cdf(x - 1) <= q + 1e-12)
    else:
        identity = np.max(abs(cdf - q)) < 1e-6
    sample = dist.rvs(size=n, random_state=np.random.default_rng(integer(p["seed"], 0, 2**31 - 1)))
    return verify(
        {
            "quantiles": x,
            "cdf": cdf,
            "mean": float(mu) if np.isfinite(mu) else None,
            "variance": float(var) if np.isfinite(var) else None,
            "sample": sample.tolist(),
            "sample_mean": float(np.mean(sample)),
        },
        quantile_identity=identity,
        finite_sample=np.isfinite(sample).all(),
        nonnegative_variance=not np.isfinite(var) or var >= 0,
    )


# Explicit distinct distribution laws; varying shape or location creates fixtures, not new families.
DIST = {
    "Normal": (stats.norm, {"loc": 0.0, "scale": 1.0}, lambda i: {"loc": i / 4, "scale": 1.0}, False, "N(μ,σ²)"),
    "Lognormal": (
        stats.lognorm,
        {"s": 0.5, "scale": 1.0},
        lambda i: {"s": i / 10 + 0.1, "scale": 2.0},
        False,
        "log X ~ N(μ,σ²)",
    ),
    "Exponential": (stats.expon, {"scale": 1.0}, lambda i: {"scale": i / 2}, False, "f(x)=λe⁻λˣ"),
    "Gamma": (
        stats.gamma,
        {"a": 2.0, "scale": 1.0},
        lambda i: {"a": i / 2 + 0.5, "scale": 2.0},
        False,
        "f(x)∝xᵅ⁻¹ exp(−x/θ)",
    ),
    "Weibull": (
        stats.weibull_min,
        {"c": 2.0, "scale": 1.0},
        lambda i: {"c": i / 4 + 0.5, "scale": 2.0},
        False,
        "F(x)=1−exp(−(x/λ)ᵏ)",
    ),
    "Beta": (stats.beta, {"a": 2.0, "b": 3.0}, lambda i: {"a": i / 2 + 0.5, "b": 3.0}, False, "f(x)∝xᵅ⁻¹(1−x)ᵝ⁻¹"),
    "Uniform": (stats.uniform, {"loc": 0.0, "scale": 1.0}, lambda i: {"loc": 0.0, "scale": i}, False, "f(x)=1/(b−a)"),
    "Student t": (stats.t, {"df": 5.0}, lambda i: {"df": i + 2}, False, "f(t)∝(1+t²/ν)⁻⁽ν⁺¹⁾ᐟ²"),
    "Chi square": (stats.chi2, {"df": 5.0}, lambda i: {"df": i + 1}, False, "χ²ν=Σ Zᵢ²"),
    "Fisher F": (
        stats.f,
        {"dfn": 5.0, "dfd": 10.0},
        lambda i: {"dfn": i + 1, "dfd": 12.0},
        False,
        "F=(χ²₁/ν₁)/(χ²₂/ν₂)",
    ),
    "Laplace": (
        stats.laplace,
        {"loc": 0.0, "scale": 1.0},
        lambda i: {"loc": 0.0, "scale": i / 4},
        False,
        "f(x)=exp(−|x−μ|/b)/(2b)",
    ),
    "Logistic": (
        stats.logistic,
        {"loc": 0.0, "scale": 1.0},
        lambda i: {"loc": i / 3, "scale": 1.0},
        False,
        "F(x)=1/(1+e⁻⁽ˣ⁻μ⁾/ˢ)",
    ),
    "Cauchy": (
        stats.cauchy,
        {"loc": 0.0, "scale": 1.0},
        lambda i: {"loc": i / 4, "scale": 2.0},
        False,
        "f(x)=1/[πγ(1+((x−x₀)/γ)²)]",
    ),
    "Gumbel maximum": (
        stats.gumbel_r,
        {"loc": 0.0, "scale": 1.0},
        lambda i: {"loc": i / 5, "scale": 1.0},
        False,
        "F(x)=exp(−exp(−z))",
    ),
    "Rayleigh": (stats.rayleigh, {"scale": 1.0}, lambda i: {"scale": i / 3}, False, "f(x)=x exp(−x²/(2σ²))/σ²"),
    "Inverse Gaussian": (
        stats.invgauss,
        {"mu": 1.0, "scale": 1.0},
        lambda i: {"mu": i / 5, "scale": 2.0},
        False,
        "First-passage distribution with positive mean and shape",
    ),
    "Pareto": (
        stats.pareto,
        {"b": 3.0, "scale": 1.0},
        lambda i: {"b": i / 2 + 2.5, "scale": 1.0},
        False,
        "P(X>x)=(xₘ/x)ᵅ",
    ),
    "Triangular": (
        stats.triang,
        {"c": 0.5, "loc": 0.0, "scale": 1.0},
        lambda i: {"c": i / 11, "loc": 0.0, "scale": 2.0},
        False,
        "Piecewise linear density with mode c",
    ),
    "Bernoulli": (stats.bernoulli, {"p": 0.5}, lambda i: {"p": i / 11}, True, "P(X=1)=p"),
    "Binomial": (stats.binom, {"n": 20, "p": 0.5}, lambda i: {"n": i + 10, "p": 0.4}, True, "P(X=k)=C(n,k)pᵏ(1−p)ⁿ⁻ᵏ"),
    "Poisson": (stats.poisson, {"mu": 2.0}, lambda i: {"mu": i / 2}, True, "P(X=k)=e⁻λ λᵏ/k!"),
    "Negative binomial": (
        stats.nbinom,
        {"n": 4, "p": 0.5},
        lambda i: {"n": i + 2, "p": 0.5},
        True,
        "Failures before r Bernoulli successes",
    ),
    "Geometric": (stats.geom, {"p": 0.5}, lambda i: {"p": i / 11}, True, "P(X=k)=(1−p)ᵏ⁻¹p"),
    "Hypergeometric": (
        stats.hypergeom,
        {"M": 40, "n": 10, "N": 8},
        lambda i: {"M": 40, "n": i + 5, "N": 8},
        True,
        "P(X=k)=C(K,k)C(N−K,n−k)/C(N,n)",
    ),
    "Discrete uniform": (
        stats.randint,
        {"low": 0, "high": 10},
        lambda i: {"low": 0, "high": i + 2},
        True,
        "P(X=k)=1/(b−a)",
    ),
}
for i, (name, spec) in enumerate(DIST.items(), 1):
    reg(
        f"{i:03d}",
        name + " probability distribution",
        "Probability distribution",
        spec[4],
        lambda j, s=spec: (
            f"parameter fixture {j}",
            {"parameters": s[2](j), "quantiles": [0.1, 0.25, 0.5, 0.75, 0.9], "samples": 100, "seed": 17},
        ),
        lambda p, n=name, d=spec[3]: dist_model(p, n, d),
    )


def samples(i, paired=False):
    rng = np.random.default_rng(50 + i)
    x = rng.normal(i / 5, 1, 50)
    y = (x + rng.normal(0.25, 0.5, 50)) if paired else rng.normal(0, 1.2, 45)
    return {"x": x.tolist(), "y": y.tolist()}


def t_one(p):
    x = arr(p["x"])
    mu = p["mu"]
    r = stats.ttest_1samp(x, mu)
    t = (x.mean() - mu) / (x.std(ddof=1) / np.sqrt(len(x)))
    return verify(
        {"statistic": r.statistic, "p_value": r.pvalue, "df": len(x) - 1},
        independent_statistic=(abs(t - r.statistic), 1e-9),
    )


reg(
    "026",
    "One-sample Student t test",
    "Hypothesis testing",
    "t=(x̄−μ₀)/(s/√n)",
    lambda i: (f"sample {i}", {"x": samples(i)["x"], "mu": 0.0}),
    t_one,
)


def t_two(p, paired=False):
    x = arr(p["x"])
    y = arr(p["y"])
    if paired:
        if x.shape != y.shape:
            raise ValueError("Paired equal-length samples required")
        r = stats.ttest_rel(x, y)
        d = x - y
        truth = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    else:
        r = stats.ttest_ind(x, y, equal_var=False)
        truth = (x.mean() - y.mean()) / np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
    return verify(
        {"statistic": r.statistic, "p_value": r.pvalue}, independent_statistic=(abs(truth - r.statistic), 1e-8)
    )


reg(
    "027",
    "Welch unequal-variance two-sample t test",
    "Hypothesis testing",
    "t=(x̄−ȳ)/√(sₓ²/n+sᵧ²/m)",
    lambda i: (f"sample pair {i}", samples(i)),
    t_two,
)
reg(
    "028",
    "Paired t test",
    "Hypothesis testing",
    "t=d̄/(s_d/√n)",
    lambda i: (f"paired sample {i}", samples(i, True)),
    lambda p: t_two(p, True),
)


def chi(p):
    a = arr(p["table"], 2)
    if np.any(a < 0) or np.any(a % 1) or np.any(a.sum(0) == 0) or np.any(a.sum(1) == 0):
        raise ValueError("Positive marginal count table required")
    r, pv, df, e = stats.chi2_contingency(a, correction=False)
    manual = np.sum((a - e) ** 2 / e)
    return verify(
        {"chi_square": r, "p_value": pv, "df": df, "expected": e},
        statistic=(abs(r - manual), 1e-9),
        expected_marginal=(np.max(abs(e.sum(0) - a.sum(0))), 1e-9),
    )


reg(
    "029",
    "Pearson chi-square independence test",
    "Hypothesis testing",
    "χ²=Σ(O−E)²/E",
    lambda i: (f"contingency {i}", {"table": [[10 + i, 20], [15, 25 + i]]}),
    chi,
)


def fisher(p):
    a = arr(p["table"], 2)
    if a.shape != (2, 2) or np.any(a < 1) or np.any(a % 1):
        raise ValueError("Positive integer 2×2 table")
    r = stats.fisher_exact(a.astype(int))
    odds = a[0, 0] * a[1, 1] / (a[0, 1] * a[1, 0])
    return verify(
        {"odds_ratio": r.statistic, "p_value": r.pvalue},
        odds_identity=(abs(r.statistic - odds), 1e-9),
        p_value_range=0 <= r.pvalue <= 1,
    )


reg(
    "030",
    "Fisher exact test",
    "Hypothesis testing",
    "Exact conditional hypergeometric test",
    lambda i: (f"2×2 table {i}", {"table": [[i + 1, 8], [5, 12]]}),
    fisher,
)


def anova(p):
    groups = [arr(v) for v in p["groups"]]
    if not 2 <= len(groups) <= 20:
        raise ValueError("2–20 samples")
    r = stats.f_oneway(*groups)
    a = np.concatenate(groups)
    grand = a.mean()
    ssb = sum(len(x) * (x.mean() - grand) ** 2 for x in groups)
    ssw = sum(np.sum((x - x.mean()) ** 2) for x in groups)
    f = (ssb / (len(groups) - 1)) / (ssw / (len(a) - len(groups)))
    return verify(
        {"F": r.statistic, "p_value": r.pvalue, "between_ss": ssb, "within_ss": ssw},
        decomposition=(abs(np.sum((a - grand) ** 2) - ssb - ssw), 1e-7),
        statistic=(abs(f - r.statistic), 1e-7),
    )


reg(
    "031",
    "One-way analysis of variance",
    "Hypothesis testing",
    "F=MS_between/MS_within",
    lambda i: (f"three groups {i}", {"groups": [samples(i)["x"], samples(i)["y"], samples(i + 20)["x"]]}),
    anova,
)


def ranktest(p, mode):
    x = arr(p["x"])
    y = arr(p["y"])
    if mode == "mann":
        r = stats.mannwhitneyu(x, y, alternative="two-sided")
        ranks = stats.rankdata(np.r_[x, y])
        truth = ranks[: len(x)].sum() - len(x) * (len(x) + 1) / 2
    elif mode == "wilcoxon":
        r = stats.wilcoxon(x, y)
        d = x - y
        ranks = stats.rankdata(abs(d))
        truth = min(sum(ranks[d > 0]), sum(ranks[d < 0]))
    else:
        r = stats.ks_2samp(x, y)
        z = np.sort(np.r_[x, y])
        truth = max(
            abs(
                np.searchsorted(np.sort(x), z, side="right") / len(x)
                - np.searchsorted(np.sort(y), z, side="right") / len(y)
            )
        )
    return verify(
        {"statistic": r.statistic, "p_value": r.pvalue},
        rank_or_cdf_identity=(abs(r.statistic - truth), 1e-7),
        p_value_range=0 <= r.pvalue <= 1,
    )


for k, t, m, paired, eq in [
    ("032", "Mann–Whitney U", "mann", False, "U=R₁−n₁(n₁+1)/2"),
    ("033", "Wilcoxon signed-rank", "wilcoxon", True, "W=min sum signed absolute ranks"),
    ("034", "Two-sample Kolmogorov–Smirnov", "ks", False, "D=sup|Fₙ−Gₘ|"),
]:
    reg(
        k,
        t,
        "Nonparametric inference",
        eq,
        lambda i, paired=paired: (f"sample pair {i}", samples(i, paired)),
        lambda p, m=m: ranktest(p, m),
    )


def corr(p, mode):
    x = arr(p["x"])
    y = arr(p["y"])
    if x.shape != y.shape:
        raise ValueError("Paired arrays required")
    if mode == "pearson":
        r = stats.pearsonr(x, y)
        expected = np.corrcoef(x, y)[0, 1]
    elif mode == "spearman":
        r = stats.spearmanr(x, y)
        expected = np.corrcoef(stats.rankdata(x), stats.rankdata(y))[0, 1]
    else:
        r = stats.kendalltau(x, y)
        signs = [np.sign((x[i] - x[j]) * (y[i] - y[j])) for i in range(len(x)) for j in range(i)]
        expected = sum(signs) / len(signs)
    return verify(
        {"coefficient": r.statistic, "p_value": r.pvalue}, correlation_identity=(abs(r.statistic - expected), 1e-8)
    )


for k, t, m, eq in [
    ("035", "Pearson product-moment correlation", "pearson", "r=cov(X,Y)/(σₓσᵧ)"),
    ("036", "Spearman rank correlation", "spearman", "Pearson correlation on ranks"),
    ("037", "Kendall concordance correlation", "kendall", "τ=(C−D)/number of pairs (no ties)"),
]:
    reg(
        k,
        t,
        "Correlation",
        eq,
        lambda i: (f"paired continuous sample {i}", samples(i, True)),
        lambda p, m=m: corr(p, m),
    )


def bootstrap(p):
    x = arr(p["x"])
    n = integer(p["resamples"], 100, 5000)
    rng = np.random.default_rng(integer(p["seed"], 0, 2**31 - 1))
    if n * len(x) > 2000000:
        raise ValueError("Bootstrap work budget")
    means = np.mean(rng.choice(x, (n, len(x)), replace=True), 1)
    a = np.quantile(means, [0.025, 0.975])
    se = means.std(ddof=1)
    expected = x.std(ddof=0) / np.sqrt(len(x))
    return verify(
        {"estimate": x.mean(), "percentile_interval": a, "standard_error": se, "theoretical_bootstrap_se": expected},
        bootstrap_se_consistency=(abs(se - expected), max(0.1 * expected, 0.01)),
    )


reg(
    "038",
    "Nonparametric bootstrap mean interval",
    "Resampling",
    "θ̂* from empirical draws",
    lambda i: (f"bootstrap sample {i}", {"x": samples(i)["x"], "resamples": 3000, "seed": i}),
    bootstrap,
    lambda p: {**p, "resamples": min(5000, p["resamples"] + 1000)},
)


def jackknife(p):
    x = arr(p["x"])
    n = len(x)
    if n < 3:
        raise ValueError("At least three observations")
    leaves = (x.sum() - x) / (n - 1)
    est = leaves.mean()
    se = np.sqrt((n - 1) / n * np.sum((leaves - est) ** 2))
    return verify(
        {"estimate": est, "standard_error": se},
        mean_identity=(abs(est - x.mean()), 1e-10),
        classical_se=(abs(se - x.std(ddof=1) / np.sqrt(n)), 1e-10),
    )


reg(
    "039",
    "Jackknife mean standard error",
    "Resampling",
    "var_J=(n−1)/n Σ(θ₍ᵢ₎−θ̄)²",
    lambda i: (f"delete-one sample {i}", {"x": samples(i)["x"]}),
    jackknife,
)


def bayes_beta(p):
    a = positive(p["alpha"])
    b = positive(p["beta"])
    n = integer(p["trials"], 1, 100000)
    k = integer(p["successes"], 0, n)
    A, B = a + k, b + n - k
    lo, hi = stats.beta.ppf([0.025, 0.975], A, B)
    return verify(
        {"posterior_alpha": A, "posterior_beta": B, "posterior_mean": A / (A + B), "credible_interval": [lo, hi]},
        posterior_mean=(abs(stats.beta.mean(A, B) - A / (A + B)), 1e-12),
    )


reg(
    "040",
    "Beta–binomial conjugate Bayesian inference",
    "Bayesian statistics",
    "Beta(α+k,β+n−k)",
    lambda i: (f"success count {i}", {"alpha": 2.0, "beta": 2.0, "trials": 20, "successes": i}),
    bayes_beta,
)


def bayes_gamma(p):
    a = positive(p["shape"])
    b = positive(p["rate"])
    x = arr(p["counts"])
    if np.any(x < 0) or np.any(x % 1):
        raise ValueError("Nonnegative integer counts required")
    A = a + x.sum()
    B = b + len(x)
    return verify(
        {
            "posterior_shape": A,
            "posterior_rate": B,
            "posterior_mean": A / B,
            "credible_interval": stats.gamma.ppf([0.025, 0.975], A, scale=1 / B),
        },
        mean_identity=(abs(stats.gamma.mean(A, scale=1 / B) - A / B), 1e-10),
    )


reg(
    "041",
    "Gamma–Poisson conjugate Bayesian inference",
    "Bayesian statistics",
    "Gamma(α+Σx, β+n)",
    lambda i: (f"count sample {i}", {"shape": 2.0, "rate": 1.0, "counts": [i, 2, 3, 4]}),
    bayes_gamma,
)


def regression_fixture(i, mode):
    rng = np.random.default_rng(100 + i)
    x = rng.normal(size=(120, 2))
    z = x @ np.array([1.5, -0.7])
    y = (
        rng.binomial(1, 1 / (1 + np.exp(-z)))
        if mode == "logistic"
        else rng.poisson(np.exp(np.clip(z * 0.3, -2, 2)))
        if mode == "poisson"
        else z + rng.normal(0, 0.3, len(x))
    )
    return (f"independent sample {i}", {"X": x.tolist(), "y": y.tolist(), "holdout": 30, "alpha": 0.1, "quantile": 0.5})


def regression(p, mode):
    X = arr(p["X"], 2, 20000)
    y = arr(p["y"])
    n = integer(p["holdout"], 5, len(y) - 10)
    if len(X) != len(y):
        raise ValueError("X and y mismatch")
    a, b = X[:-n], X[-n:]
    t, e = y[:-n], y[-n:]
    alpha = positive(p["alpha"], hi=100)
    if mode == "ols":
        coef = linalg.lstsq(np.column_stack([np.ones(len(a)), a]), t)[0]
        prediction = coef[0] + b @ coef[1:]
        fit = coef
        return verify(
            {
                "coefficients": fit,
                "predictions": prediction,
                "actual": e,
                "mae": mean_absolute_error(e, prediction),
                "rmse": np.sqrt(mean_squared_error(e, prediction)),
            },
            normal_equation=(
                np.linalg.norm(np.column_stack([np.ones(len(a)), a]).T @ (t - coef[0] - a @ coef[1:])),
                1e-7,
            ),
        )
    if mode == "ridge":
        model = Ridge(alpha=alpha)
    elif mode == "lasso":
        model = Lasso(alpha=alpha, max_iter=5000)
    elif mode == "logistic":
        if set(np.unique(t)) != {0, 1}:
            raise ValueError("Binary labels required")
        model = LogisticRegression(C=1 / alpha, max_iter=500)
    elif mode == "poisson":
        if np.any(y < 0) or np.any(y % 1):
            raise ValueError("Integer count target required")
        model = PoissonRegressor(alpha=alpha, max_iter=500)
    else:
        model = QuantileRegressor(quantile=p["quantile"], alpha=alpha, solver="highs")
    model.fit(a, t)
    pred = model.predict(b)
    result = {"coefficients": model.coef_, "intercept": model.intercept_, "predictions": pred, "actual": e}
    if mode == "logistic":
        prob = model.predict_proba(b)[:, 1]
        v = float(log_loss(e, prob, labels=[0, 1]))
        result.update(probabilities=prob, log_loss=v, accuracy=float(np.mean(pred == e)))
        return verify(
            result,
            probability_range=np.all((prob >= 0) & (prob <= 1)),
            logloss_nonnegative=v >= 0,
            holdout_disjoint=True,
        )
    result.update(mae=mean_absolute_error(e, pred), rmse=np.sqrt(mean_squared_error(e, pred)))
    return verify(
        result,
        finite_prediction=np.isfinite(pred).all(),
        rmse_ge_mae=result["rmse"] >= result["mae"] - 1e-10,
        holdout_disjoint=True,
    )


for k, t, m, eq in [
    ("042", "Ordinary least-squares regression", "ols", "min Σ(y−Xβ)²"),
    ("043", "Ridge regression", "ridge", "min RSS+λ||β||₂²"),
    ("044", "LASSO regression", "lasso", "min RSS+λ||β||₁"),
    ("045", "Binary logistic regression", "logistic", "logit(p)=Xβ"),
    ("046", "Poisson generalized linear model", "poisson", "log E[Y|X]=Xβ"),
    ("047", "Quantile regression", "quantile", "min Σρτ(y−Xβ)"),
]:
    reg(k, t, "Regression", eq, lambda i, m=m: regression_fixture(i, m), lambda p, m=m: regression(p, m))


def moving(p):
    x = arr(p["series"])
    w = integer(p["window"], 2, len(x) // 2)
    v = np.convolve(x, np.ones(w) / w, mode="valid")
    manual = np.array([x[i : i + w].mean() for i in range(len(x) - w + 1)])
    return verify({"smoothed": v, "forecast": v[-1]}, rolling_window_identity=(np.max(abs(v - manual)), 1e-10))


reg(
    "048",
    "Simple moving-average forecast",
    "Time series",
    "Fₜ₊₁=1/w Σ yₜ₋ᵢ",
    lambda i: (f"window {i + 1}", {"series": samples(i)["x"], "window": i + 1}),
    moving,
)


def es(p):
    x = arr(p["series"])
    a = positive(p["alpha"], hi=1)
    levels = [x[0]]
    for y in x[1:]:
        levels.append(a * y + (1 - a) * levels[-1])
    weights = np.array([a * (1 - a) ** (len(x) - 1 - i) if i else (1 - a) ** (len(x) - 1) for i in range(len(x))])
    return verify(
        {"levels": levels, "forecast": levels[-1]},
        weight_identity=(abs(weights.sum() - 1), 1e-8),
        weighted_sum=(abs(weights @ x - levels[-1]), 1e-8),
    )


reg(
    "049",
    "Simple exponential smoothing",
    "Time series",
    "ℓₜ=αyₜ+(1−α)ℓₜ₋₁",
    lambda i: (f"smoothing {i}/11", {"series": samples(i)["x"], "alpha": i / 11}),
    es,
)


def autoreg(p):
    x = arr(p["series"])
    lag = integer(p["lag"], 1, 10)
    if len(x) < lag + 20:
        raise ValueError("Series too short")
    X = np.array([x[i - lag : i][::-1] for i in range(lag, len(x))])
    y = x[lag:]
    a = np.column_stack([np.ones(len(X)), X])
    coef = linalg.lstsq(a, y)[0]
    forecast = coef[0] + coef[1:] @ x[-lag:][::-1]
    return verify(
        {"coefficients": coef, "one_step_forecast": forecast, "in_sample_rmse": np.sqrt(np.mean((a @ coef - y) ** 2))},
        normal_equations=(np.linalg.norm(a.T @ (a @ coef - y)), 1e-7),
    )


reg(
    "050",
    "Autoregressive AR(p) model",
    "Time series",
    "yₜ=c+Σφⱼyₜ₋ⱼ+εₜ",
    lambda i: (f"lag order {i}", {"series": np.sin(np.arange(60) / 4).tolist(), "lag": i}),
    autoreg,
)
