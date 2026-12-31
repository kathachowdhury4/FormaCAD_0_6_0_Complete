"""Explicit scientific research tools. Data, units and validity supplied by the caller.
No implied approval of material values or code factors."""

import typing as _sl_typing

import numpy as np
from scipy import linalg, stats, optimize
from kernels.structures.schema import require, num, integer, vector, items, obj
from kernels.structures.engine import plain


def gaussian_calibration(
    prior_mean: "float | int",
    prior_std: "float | int",
    observations: "_sl_typing.Any",
    noise_std: "float | int",
) -> "_sl_typing.Any":
    m = num(prior_mean, "prior mean")
    s = num(prior_std, "prior sd", 1e-12, 1e12)
    e = num(noise_std, "observation sd", 1e-12, 1e12)
    y = np.array(vector(observations, len(observations), "observations"))
    require(1 <= len(y) <= 100000, "Observation count")
    v = 1 / (1 / s**2 + len(y) / e**2)
    mu = v * (m / s**2 + y.sum() / e**2)
    return plain(
        {
            "posterior_mean": mu,
            "posterior_std": np.sqrt(v),
            "credible_95": [mu - 1.95996398454 * np.sqrt(v), mu + 1.95996398454 * np.sqrt(v)],
            "scope": "Normal prior and independent Gaussian measurements, known observational variance",
        }
    )


def polynomial_sensitivity(
    terms: "_sl_typing.Any",
    bounds: "_sl_typing.Any",
    point: "_sl_typing.Any" = None,
    samples: "int" = 8192,
    seed: "int" = 41,
) -> "_sl_typing.Any":
    """Independent uniform inputs, polynomial basis, analytic and numerical derivatives + Jansen indices."""
    n = len(bounds)
    require(1 <= n <= 20, "Variable count")
    B = np.array([vector(v, 2, "bounds", -1e6, 1e6) for v in bounds])
    require(np.all(B[:, 1] > B[:, 0]), "Ordered bounds")
    rows = []
    for r in items(terms, "polynomial terms", 100, 1):
        obj(r, ("coefficient", "powers"), ("coefficient", "powers"), "term")
        require(isinstance(r["powers"], list) and len(r["powers"]) == n, "Power count")
        rows.append((num(r["coefficient"], "coefficient"), np.array([integer(p, "power", 0, 6) for p in r["powers"]])))

    def f(x: "_sl_typing.Any") -> "_sl_typing.Any":
        return sum(c * np.prod(x**p, axis=-1) for c, p in rows)

    N = integer(samples, "samples", 256, 65536)
    rng = np.random.default_rng(integer(seed, "seed", 0, 2**32 - 1))
    a = rng.uniform(B[:, 0], B[:, 1], (N, n))
    b = rng.uniform(B[:, 0], B[:, 1], (N, n))
    ya = f(a)
    yb = f(b)
    v = np.var(np.r_[ya, yb])
    require(v > 1e-25 and np.isfinite(v), "Degenerate polynomial output")
    p = np.mean(B, axis=1) if point is None else np.array(vector(point, n, "point"))
    require(np.all((p > B[:, 0]) & (p < B[:, 1])), "Point must lie inside bounds")
    results = []
    for j in range(n):
        c = a.copy()
        c[:, j] = b[:, j]
        yc = f(c)
        h = min((B[j, 1] - B[j, 0]) * 1e-5, (p[j] - B[j, 0]) / 2, (B[j, 1] - p[j]) / 2)
        d = np.zeros(n)
        d[j] = h
        exact = 0.0
        for coef, powers in rows:
            if powers[j]:
                pp = powers.copy()
                pp[j] -= 1
                exact += coef * powers[j] * np.prod(p**pp)
        results.append(
            {
                "variable": j,
                "first_order": 1 - np.mean((yb - yc) ** 2) / (2 * v),
                "total_order": np.mean((ya - yc) ** 2) / (2 * v),
                "central_difference": (f(p + d) - f(p - d)) / (2 * h),
                "analytic_derivative": exact,
                "step": h,
            }
        )
    return plain(
        {
            "variance": v,
            "samples": N,
            "indices": results,
            "seed": seed,
            "scope": "Jansen Monte Carlo Sobol estimates for independent uniform variables; finite sample error; polynomial response only",
        }
    )


def normal_reliability(
    intercept: "float | int",
    coefficients: "_sl_typing.Any",
    means: "_sl_typing.Any",
    std: "_sl_typing.Any",
    correlation: "_sl_typing.Any",
    samples: "int" = 20000,
    seed: "int" = 73,
) -> "_sl_typing.Any":
    """Exact FORM for a linear Gaussian limit state; importance sampling about design point."""
    n = len(coefficients)
    require(1 <= n <= 30, "Variable count")
    a = np.array(vector(coefficients, n, "coefficients"))
    mu = np.array(vector(means, n, "means"))
    sd = np.array(vector(std, n, "std", 1e-12, 1e12))
    C = np.array([vector(r, n, "correlation", -1, 1) for r in correlation])
    require(C.shape == (n, n) and np.allclose(C, C.T) and np.allclose(np.diag(C), 1), "Invalid correlation")
    L = linalg.cholesky(sd[:, None] * C * sd[None, :], lower=True)
    b = L.T @ a
    m = num(intercept, "intercept") + a @ mu
    s = np.linalg.norm(b)
    require(s > 0, "Zero variance")
    beta = m / s
    require(abs(beta) <= 9, "Tail exceeds supported numeric range")
    center = -max(beta, 0) * b / s
    N = integer(samples, "importance samples", 1000, 1000000)
    rng = np.random.default_rng(integer(seed, "seed", 0, 2**32 - 1))
    u = rng.normal(size=(N, n)) + center
    w = np.exp(-u @ center + center @ center / 2) * (m + u @ b <= 0)
    est = w.mean()
    se = w.std(ddof=1) / np.sqrt(N)
    return plain(
        {
            "beta": beta,
            "exact_failure_probability": stats.norm.cdf(-beta),
            "design_point_standard": -beta * b / s,
            "importance_probability": est,
            "standard_error": se,
            "normal_approx_95": [max(0, est - 1.96 * se), min(1, est + 1.96 * se)],
            "samples": N,
            "scope": "Linear Gaussian limit state only; failure g<=0, no structural code interpretation",
        }
    )


def measurement_discrepancy(
    replicates: "_sl_typing.Any",
    predictions: "_sl_typing.Any",
    validation_replicates: "_sl_typing.Any",
    validation_predictions: "_sl_typing.Any",
) -> "_sl_typing.Any":
    def read(r: "_sl_typing.Any", p: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        n = len(r)
        require(3 <= n <= 5000, "Site count")
        p = np.array(vector(p, n, "predictions"))
        data = [np.array(vector(v, len(v), "replicates")) for v in r]
        require(all(2 <= len(v) <= 1000 for v in data), "Replicate count")
        means = np.array([a.mean() for a in data])
        df = sum(len(v) - 1 for v in data)
        var = sum(((v - v.mean()) ** 2).sum() for v in data) / df
        return means - p, var, np.array([len(v) for v in data])

    d, v, n = read(replicates, predictions)
    h, w, k = read(validation_replicates, validation_predictions)
    bias = d.mean()
    disc = max(0, d.var(ddof=1) - v * np.mean(1 / n))
    return plain(
        {
            "instrument_variance": v,
            "bias": bias,
            "estimated_discrepancy_variance": disc,
            "holdout_instrument_variance": w,
            "holdout_raw_rmse": np.sqrt(np.mean(h * h)),
            "holdout_bias_corrected_rmse": np.sqrt(np.mean((h - bias) ** 2)),
            "scope": "Replicate-based pooled noise estimate, constant mean bias and method-of-moments discrepancy; assumes independent sites and homoscedastic sensor noise",
        }
    )


def compare_predictive(observed: "_sl_typing.Any", candidates: "_sl_typing.Any") -> "_sl_typing.Any":
    y = np.array(vector(observed, len(observed), "holdout observed"))
    require(3 <= len(y) <= 100000, "Holdout count")
    out = []
    for c in items(candidates, "candidates", 100, 2):
        obj(c, ("id", "mean", "std"), ("id", "mean", "std"), "candidate")
        m = np.array(vector(c["mean"], len(y), "predictive mean"))
        s = np.array(vector(c["std"], len(y), "predictive sd", 1e-12, 1e12))
        z = (y - m) / s
        out.append(
            {
                "id": c["id"],
                "rmse": np.sqrt(np.mean((y - m) ** 2)),
                "mean_negative_log_density": np.mean(z * z / 2 + np.log(s) + 0.5 * np.log(2 * np.pi)),
                "coverage_95": np.mean(abs(z) <= 1.95996398454),
            }
        )
    return plain(
        {
            "ranking": sorted(out, key=lambda r: r["mean_negative_log_density"]),
            "scope": "Gaussian predictive scoring on supplied held-out observations; not proof of model validity",
        }
    )


def discrete_selection(groups: "_sl_typing.Any", constraints: "_sl_typing.Any") -> "_sl_typing.Any":
    """Exactly one option per group; supplied cost and resource/demand vector per option."""
    opts = []
    owners = []
    for i, g in enumerate(items(groups, "groups", 100, 1)):
        for o in items(g, "alternatives", 100, 1):
            opts.append(o)
            owners.append(i)
    n = len(opts)
    rows = []
    lower = []
    upper = []
    for i, g in enumerate(groups):
        rows.append((np.array(owners) == i).astype(float))
        lower.append(1)
        upper.append(1)
    nc = len(constraints)
    require(1 <= nc <= 100, "Constraint count")
    metrics = np.array([vector(o["metrics"], nc, "metrics") for o in opts])
    cost = np.array([num(o["cost"], "cost", -1e12, 1e12) for o in opts])
    for j, c in enumerate(constraints):
        rows.append(metrics[:, j])
        lower.append(num(c["min"], "lower") if "min" in c else -np.inf)
        upper.append(num(c["max"], "upper") if "max" in c else np.inf)
        require(lower[-1] <= upper[-1], "Invalid bounds")
    A = np.array(rows)
    lo = np.array(lower)
    hi = np.array(upper)
    r = optimize.milp(
        cost,
        integrality=np.ones(n),
        bounds=optimize.Bounds(0, 1),
        constraints=optimize.LinearConstraint(A, lo, hi),
        options={"time_limit": 20},
    )
    if not r.success:
        return {
            "status": "not_proven_optimal",
            "solver_message": str(r.message),
            "scope": "Discrete selection for caller-supplied finite constraints",
        }
    x = np.rint(r.x)
    v = A @ x
    require(np.all(v >= lo - 1e-7) and np.all(v <= hi + 1e-7), "MILP feasibility check")
    return plain(
        {
            "status": "optimal_within_solver_tolerances",
            "cost": cost @ x,
            "selected": [{"group": owners[j], "option": o} for j, o in enumerate(opts) if x[j] > 0.5],
            "constraint_totals": v[len(groups) :],
            "mip_gap": getattr(r, "mip_gap", None),
            "scope": "User-supplied candidate metrics; no automated structural capacity certification",
        }
    )


def beam_shape(
    length: "float | int",
    E: "float | int",
    force: "float | int",
    stress_limit: "float | int",
    deflection_limit: "float | int",
    bounds: "_sl_typing.Any",
) -> "_sl_typing.Any":
    L = num(length, "length", 1e-5, 1e4)
    E = num(E, "E", 1e3, 1e13)
    P = num(force, "force", 1e-5, 1e12)
    S = num(stress_limit, "stress limit", 1, 1e12)
    D = num(deflection_limit, "deflection limit", 1e-9, 1e4)
    require(len(bounds) == 2, "Width and height bounds")
    B = [vector(r, 2, "bounds", 1e-5, 100) for r in bounds]
    require(all(a < b for a, b in B), "Bounds increasing")
    # Log transformation makes both inequalities affine and objective equivalent to log area.
    A = np.array([[1, 2], [1, 3]])
    rhs = np.log([6 * P * L / S, 4 * P * L**3 / (E * D)])
    r = optimize.linprog([1, 1], A_ub=-A, b_ub=-rhs, bounds=[tuple(np.log(x)) for x in B], method="highs")
    require(r.success, "No proven feasible rectangular section")
    b, h = np.exp(r.x)
    stress = 6 * P * L / (b * h * h)
    disp = 4 * P * L**3 / (E * b * h**3)
    require(stress <= S * (1 + 1e-8) and disp <= D * (1 + 1e-8), "Constraint violation")
    return plain(
        {
            "width_m": b,
            "height_m": h,
            "area_m2": b * h,
            "stress_pa": stress,
            "deflection_m": disp,
            "objective_gradient": [h, b],
            "scope": "Global minimum rectangular area: elastic cantilever tip force, two explicit supplied limits, no strength code or stability checks",
        }
    )


def guarded_beam_surrogate(training: "_sl_typing.Any", query: "_sl_typing.Any") -> "_sl_typing.Any":
    """Physics-basis fit for cantilever deflection: x = P L^3/(3 E I)."""

    def row(r: "_sl_typing.Any") -> "_sl_typing.Any":
        vals = [num(r[k], k, 1e-12, 1e13) for k in ("P", "L", "E", "I")]
        return np.array(vals)

    X = np.array([row(r) for r in items(training, "training samples", 10000, 4)])
    Y = np.array([num(r["deflection"], "deflection", 0, 1e5) for r in training])
    x = row(query)
    require(np.all(x >= X.min(axis=0)) and np.all(x <= X.max(axis=0)), "Outside training coordinate bounds")

    def basis(a: "_sl_typing.Any") -> "_sl_typing.Any":
        return a[..., 0] * a[..., 1] ** 3 / (3 * a[..., 2] * a[..., 3])

    z = basis(X)
    require(z @ z > 1e-30, "Degenerate training basis")
    coef = z @ Y / (z @ z)
    pred = coef * basis(x)
    return plain(
        {
            "prediction_m": pred,
            "physics_reference_m": basis(x),
            "equilibrium_consistency_relative": abs(coef - 1),
            "fitted_coefficient": coef,
            "training_rmse_m": np.sqrt(np.mean((coef * z - Y) ** 2)),
            "domain_bounds": np.array([X.min(0), X.max(0)]).T,
            "scope": "One-dimensional known physics basis; coordinate box guard is not a convex-hull or independent validation guarantee",
        }
    )
