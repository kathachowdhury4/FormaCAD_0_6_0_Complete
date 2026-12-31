"""Advisory numerical uncertainty and multifidelity scientific regression.

No training output replaces the deterministic core. Independent validation
and the existing opt-in/country gate remain required for any adoption.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import qmc
from scipy.linalg import lstsq
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from .core import require, number, integer, vector
from .models import expression


def sobol_sensitivity(formula, variables, bounds, power=10, seed=0, consent=False):
    """Jansen total and Saltelli first-order estimators for independent uniforms."""
    require(consent is True, "Explicit scientific experiment consent required")
    require(
        isinstance(variables, list)
        and 1 <= len(variables) <= 12
        and all(isinstance(v, str) and v.isidentifier() for v in variables)
        and len(set(variables)) == len(variables),
        "Invalid variables",
    )
    n = len(variables)
    require(isinstance(bounds, list) and len(bounds) == n, "Bounds count")
    intervals = np.array([vector(b, 2, "bounds", -1e8, 1e8) for b in bounds])
    require(np.all(intervals[:, 0] < intervals[:, 1]), "Increasing bounds")
    power = integer(power, "Sobol sample power", 5, 13)
    seed = integer(seed, "seed", 0, 2**32 - 1)
    f = expression(formula, set(variables))
    base = qmc.Sobol(2 * n, scramble=True, seed=seed).random_base2(power)
    A = qmc.scale(base[:, :n], intervals[:, 0], intervals[:, 1])
    B = qmc.scale(base[:, n:], intervals[:, 0], intervals[:, 1])

    def solve(X):
        return np.array([f(dict(zip(variables, map(float, row)))) for row in X])

    yA, yB = solve(A), solve(B)
    variance = float(np.var(np.r_[yA, yB], ddof=1))
    require(variance > 1e-24, "Response variance too small for sensitivity estimation")
    rows = []
    for i, name in enumerate(variables):
        mixed = A.copy()
        mixed[:, i] = B[:, i]
        yAB = solve(mixed)
        # Centering reduces cancellation without clipping sampling uncertainty.
        first = float(np.mean((yB - yB.mean()) * (yAB - yA)) / variance)
        total = float(np.mean((yA - yAB) ** 2) / (2 * variance))
        rows.append({"variable": name, "first_order": first, "total_order": total})
    return {
        "samples_per_matrix": len(A),
        "model_evaluations": len(A) * (n + 2),
        "response_mean": float(np.mean(np.r_[yA, yB])),
        "response_variance": variance,
        "indices": rows,
        "qualified": False,
        "promoted": False,
        "scope": "Scrambled quasi-Monte Carlo estimators for independent uniform inputs; finite-sample uncertainty and interactions remain.",
    }


def constrained_surrogate(inputs, outputs, queries, degree=3, left_value=0, right_value=0, consent=False):
    """Polynomial response fit satisfying exact boundary constraints via null space.

    The design domain is [0,1]. Training observations and queries are scalar;
    constraints apply only to this declared model, not arbitrary physics.
    """
    require(consent is True, "Explicit model fitting consent required")
    require(isinstance(inputs, list) and 8 <= len(inputs) <= 10000, "Observation count")
    n = len(inputs)
    d = integer(degree, "polynomial degree", 2, min(12, n - 3))
    x = np.array(vector(inputs, n, "sample coordinate", 0, 1))
    y = np.array(vector(outputs, n, "observed value", -1e9, 1e9))
    require(isinstance(queries, list) and 1 <= len(queries) <= 1000, "Query count")
    q = np.array(vector(queries, len(queries), "query coordinate", 0, 1))
    a = number(left_value, "left constraint", -1e9, 1e9)
    b = number(right_value, "right constraint", -1e9, 1e9)
    # M(x)=a+(b-a)x+x(1-x)*P(x), satisfying both constraints identically.
    baseline = a + (b - a) * x
    B = x[:, None] * (1 - x[:, None]) * np.polynomial.legendre.legvander(2 * x - 1, d - 2)
    beta, _, rank, _ = lstsq(B, y - baseline)
    require(rank == B.shape[1], "Insufficient independent observations")

    def predict(values):
        return a + (b - a) * values + values * (1 - values) * np.polynomial.legendre.legval(2 * values - 1, beta)

    fitted = predict(x)
    return {
        "predictions": predict(q),
        "coefficients": beta,
        "training_rmse": float(np.sqrt(np.mean((fitted - y) ** 2))),
        "constraint_residuals": predict(np.array([0.0, 1.0])) - [a, b],
        "qualified": False,
        "promoted": False,
        "scope": "Boundary-constrained polynomial regression, no held-out validation unless separately supplied.",
    }


def multifidelity_gp(coarse_x, coarse_y, fine_x, fine_y, queries, validation_x, validation_y, consent=False):
    """Autoregressive two-level GP with an independently supplied holdout set."""
    require(consent is True, "Explicit model fitting consent required")

    def dataset(x, y, label, minn=4):
        require(isinstance(x, list) and minn <= len(x) <= 300, label + " count")
        xs = np.array(vector(x, len(x), label + " coordinate", -1e6, 1e6))
        ys = np.array(vector(y, len(x), label + " result", -1e12, 1e12))
        require(len(set(xs)) == len(xs), "Duplicate " + label + " coordinates")
        return xs, ys

    cx, cy = dataset(coarse_x, coarse_y, "coarse")
    fx, fy = dataset(fine_x, fine_y, "fine")
    vx, vy = dataset(validation_x, validation_y, "validation", 2)
    require(not set(fx) & set(vx), "Fine training and validation coordinates overlap")
    require(isinstance(queries, list) and 1 <= len(queries) <= 1000, "Query count")
    q = np.array(vector(queries, len(queries), "query", -1e6, 1e6))
    lo, hi = float(cx.min()), float(cx.max())
    require(hi > lo, "Coarse domain")
    require(
        np.all((fx >= lo) & (fx <= hi)) and np.all((q >= lo) & (q <= hi)) and np.all((vx >= lo) & (vx <= hi)),
        "Query, fine or validation outside coarse domain",
    )

    def transform(x):
        return ((x - lo) / (hi - lo))[:, None]

    def gp(x, y):
        model = GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(0.2) + WhiteKernel(1e-6), optimizer=None, normalize_y=True, alpha=1e-10
        )
        return model.fit(transform(x), y)

    base = gp(cx, cy)
    pred_f = base.predict(transform(fx))
    denom = float(pred_f @ pred_f)
    require(denom > 1e-16, "Coarse prediction not informative")
    rho = float(pred_f @ fy / denom)
    residual = gp(fx, fy - rho * pred_f)

    def predict(x):
        c, cs = base.predict(transform(x), return_std=True)
        d, ds = residual.predict(transform(x), return_std=True)
        return rho * c + d, np.sqrt(rho * rho * cs * cs + ds * ds)

    candidate, std = predict(q)
    val, _ = predict(vx)
    baseval = base.predict(transform(vx))
    base_err = float(np.sqrt(np.mean((baseval - vy) ** 2)))
    cand_err = float(np.sqrt(np.mean((val - vy) ** 2)))
    return {
        "candidate": candidate,
        "indicative_std": std,
        "rho": rho,
        "baseline_holdout_rmse": base_err,
        "candidate_holdout_rmse": cand_err,
        "candidate_improved": cand_err < base_err,
        "qualified": False,
        "promoted": False,
        "scope": "Fixed-hyperparameter two-level autoregressive GP. Standard deviations omit cross-model covariance and calibration uncertainty.",
    }
