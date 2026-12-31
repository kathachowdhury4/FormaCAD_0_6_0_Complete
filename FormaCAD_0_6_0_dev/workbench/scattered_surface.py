"""Robust tensor B-spline reconstruction from scattered known-UV samples."""

from __future__ import annotations
import numpy as np
from scipy.interpolate import BSpline
from .core import require, number, integer, vector


def reconstruct_uv_surface(
    samples,
    u_controls=5,
    v_controls=5,
    degree=3,
    smoothing=0.0,
    huber_mm=0.05,
    validation_samples=None,
    max_iterations=25,
):
    """Fit an open clamped nonrational tensor spline with Huber IRLS.

    UV coordinates must already be supplied (no automatic parameterization).
    Second-difference regularization is optional. Held-out points are never
    used in training; residuals are corresponding-UV point distances.
    """
    d = integer(degree, "spline degree", 1, 3)
    nu = integer(u_controls, "U control count", d + 1, 12)
    nv = integer(v_controls, "V control count", d + 1, 12)
    lam = number(smoothing, "second difference weight", 0, 1e6)
    huber = number(huber_mm, "Huber threshold mm", 1e-7, 1e5)
    iters = integer(max_iterations, "IRLS iterations", 1, 50)
    n = nu * nv
    require(isinstance(samples, list) and n <= len(samples) <= 5000, "Training sample count")
    require(len(samples) * n * n * iters <= 600_000_000, "Spline fit budget")

    def knots(k):
        return np.r_[np.zeros(d + 1), np.linspace(0, 1, k - d + 1)[1:-1], np.ones(d + 1)]

    U, V = knots(nu), knots(nv)

    def design(rows):
        uv = np.array([vector(r["uv"], 2, "UV", 0, 1) for r in rows])
        p = np.array([vector(r["point_mm"], 3, "point mm") for r in rows])
        a = BSpline.design_matrix(uv[:, 0], U, d).toarray()
        b = BSpline.design_matrix(uv[:, 1], V, d).toarray()
        return np.einsum("ia,ib->iab", a, b).reshape(len(rows), n), p

    A, P = design(samples)
    require(np.linalg.matrix_rank(A) == n, "Insufficient UV coverage for control net")
    R = np.vstack(
        (np.kron(np.diff(np.eye(nu), n=2, axis=0), np.eye(nv)), np.kron(np.eye(nu), np.diff(np.eye(nv), n=2, axis=0)))
    )
    weight = np.ones(len(P))
    last = None
    converged = False
    center = P.mean(axis=0)
    for iteration in range(1, iters + 1):
        w = np.sqrt(weight)
        M = np.vstack((w[:, None] * A, np.sqrt(lam) * R))
        rhs = np.vstack((w[:, None] * (P - center), np.zeros((len(R), 3))))
        coef = np.linalg.lstsq(M, rhs, rcond=1e-12)[0]
        coef += center
        err = np.linalg.norm(A @ coef - P, axis=1)
        new = np.minimum(1.0, huber / np.maximum(err, 1e-30))
        if last is not None and np.linalg.norm(coef - last) <= 1e-9 * max(1.0, np.linalg.norm(coef - center)):
            converged = True
            break
        weight = new
        last = coef.copy()

    def metrics(errors):
        return {
            "count": len(errors),
            "rms_mm": float(np.sqrt(np.mean(errors**2))),
            "median_mm": float(np.median(errors)),
            "max_mm": float(np.max(errors)),
        }

    val = None
    if validation_samples is not None:
        require(
            isinstance(validation_samples, list) and 1 <= len(validation_samples) <= 5000, "Validation sample count"
        )
        X, Y = design(validation_samples)
        val = metrics(np.linalg.norm(X @ coef - Y, axis=1))
    return {
        "surface": {
            "control_points": coef.reshape(nu, nv, 3),
            "weights": np.ones((nu, nv)),
            "u_knots": U,
            "v_knots": V,
            "u_degree": d,
            "v_degree": d,
        },
        "training": metrics(err),
        "validation": val,
        "downweighted_count": int(np.count_nonzero(err > huber)),
        "iterations": iteration,
        "converged": converged,
        "scope": "known-UV robust tensor B-spline approximation; no free scan parameterization, watertight reconstruction or global nearest-distance certification",
    }
