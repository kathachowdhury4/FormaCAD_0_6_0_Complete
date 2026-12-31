"""Measurement geometry and quantitative uncertainty screens in millimetres.

Least-squares fitting and engineering guard bands are distinct from certified
ISO/ASME GD&T minimum-zone acceptance or accredited measurement procedures.
"""

from __future__ import annotations
import math
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm
from .core import require, number, integer, vector, clean


def _points(points, n=3):
    require(isinstance(points, list) and n <= len(points) <= 200000, "Measurement point count")
    return np.asarray([vector(p, 3, "point", -1e9, 1e9) for p in points])


def _guard(measurement, limit, uncertainty):
    tolerance = number(limit, "tolerance", 0, 1e7)
    u = number(uncertainty, "expanded uncertainty", 0, 1e7)
    return "pass" if measurement + u <= tolerance else "fail" if measurement - u > tolerance else "indeterminate"


def plane_fit(points, tolerance_mm, expanded_uncertainty_mm=0):
    p = _points(points, 4)
    center = p.mean(axis=0)
    _, s, vt = np.linalg.svd(p - center, full_matrices=False)
    require(s[1] > max(1e-12, s[0] * 1e-10), "Plane data collinear")
    normal = vt[-1]
    deviation = (p - center) @ normal
    zone = float(np.ptp(deviation))
    return clean(
        {
            "normal": normal,
            "centroid_mm": center,
            "peak_to_valley_mm": zone,
            "rms_mm": float(np.sqrt(np.mean(deviation**2))),
            "deviations_mm": deviation,
            "screen": _guard(zone, tolerance_mm, expanded_uncertainty_mm),
            "qualified": False,
            "scope": "least-squares plane screening, not minimum-zone flatness",
        }
    )


def cylinder_fit(points, nominal_diameter_mm, tolerance_mm, expanded_uncertainty_mm=0):
    p = _points(points, 8)
    center = p.mean(axis=0)
    q = p - center
    _, s, vt = np.linalg.svd(q, full_matrices=False)
    require(s[-1] > max(1e-12, s[0] * 1e-9), "Cylinder measurements must span three dimensions")
    # Search from all principal directions. Position parameter is restricted
    # to a plane normal to the initial axis; the axis sign is arbitrary.
    best = None
    for index in range(3):
        a = vt[index]
        basis = np.delete(vt, index, axis=0)
        radius0 = float(np.mean(np.linalg.norm(q - np.outer(q @ a, a), axis=1)))
        if radius0 <= 1e-9:
            continue

        def unpack(z):
            direction = a + basis.T @ z[:2]
            direction /= np.linalg.norm(direction)
            axispoint = basis.T @ z[2:4]
            return direction, axispoint, z[4]

        def residual(z):
            v, c, r = unpack(z)
            u = q - c
            return np.linalg.norm(u - np.outer(u @ v, v), axis=1) - r

        range_bound = max(1.0, float(np.max(np.linalg.norm(q, axis=1))) * 5)
        res = least_squares(
            residual,
            [0, 0, 0, 0, radius0],
            bounds=([-5, -5, -range_bound, -range_bound, 1e-9], [5, 5, range_bound, range_bound, range_bound]),
            max_nfev=200,
        )
        if res.success and (best is None or res.cost < best[0]):
            best = (res.cost, unpack(res.x), res.fun)
    require(best is not None, "Cylinder fit failed")
    _, (a, c, r), dev = best
    nominal = number(nominal_diameter_mm, "nominal diameter", 0.001, 1e9)
    error = abs(2 * r - nominal)
    return clean(
        {
            "axis": a,
            "axis_point_mm": c + center,
            "diameter_mm": 2 * r,
            "diameter_error_mm": error,
            "radial_peak_to_valley_mm": float(np.ptp(dev)),
            "rms_mm": float(np.sqrt(np.mean(dev**2))),
            "diameter_screen": _guard(error, tolerance_mm, expanded_uncertainty_mm),
            "qualified": False,
            "scope": "least-squares cylinder and bilateral diameter screen; sampling policy and minimum-zone cylindricity separate",
        }
    )


def capability(values, lower, upper):
    require(isinstance(values, list) and 20 <= len(values) <= 100000, "At least 20 measurements required")
    x = np.array([number(v, "measurement", -1e12, 1e12) for v in values])
    lo = number(lower, "lower specification", -1e12, 1e12)
    hi = number(upper, "upper specification", lo, 1e12)
    require(hi > lo, "Distinct limits required")
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    require(sd > 1e-15, "Zero variance cannot establish capability")
    outside = int(((x < lo) | (x > hi)).sum())
    return {
        "count": len(x),
        "mean": mean,
        "sample_sigma": sd,
        "pp": (hi - lo) / (6 * sd),
        "ppk": min(hi - mean, mean - lo) / (3 * sd),
        "observed_outside": outside,
        "normal_model_outside_probability": float(norm.cdf(lo, mean, sd) + norm.sf(hi, mean, sd)),
        "qualified": False,
        "scope": "overall Pp/Ppk; no within-subgroup Cp/Cpk or process stability assertion",
    }


def tolerance_stack(terms, nominal_min, nominal_max, samples=20000, correlation=None, seed=17):
    require(isinstance(terms, list) and 1 <= len(terms) <= 100, "Tolerance stack size")
    means = []
    sigmas = []
    limits = []
    weights = []
    for t in terms:
        mu = number(t["nominal"], "nominal", -1e6, 1e6)
        sigma = number(t["sigma"], "sigma", 0, 1e6)
        tol = number(t["bilateral_tolerance"], "bilateral tolerance", 0, 1e6)
        w = number(t.get("coefficient", 1), "coefficient", -1e6, 1e6)
        means.append(mu)
        sigmas.append(sigma)
        limits.append(tol)
        weights.append(w)
    samples = integer(samples, "sample count", 1000, 200000)
    require(samples * len(terms) <= 5_000_000, "Sampling memory budget")
    weights = np.asarray(weights)
    sigma = np.asarray(sigmas)
    mu = float(weights @ means)
    worst = float(np.abs(weights) @ limits)
    lo = number(nominal_min, "stack lower", -1e12, 1e12)
    hi = number(nominal_max, "stack upper", lo, 1e12)
    n = len(terms)
    corr = (
        np.eye(n) if correlation is None else np.asarray([vector(r, n, "correlation row", -1, 1) for r in correlation])
    )
    require(
        corr.shape == (n, n) and np.allclose(corr, corr.T) and np.allclose(np.diag(corr), 1),
        "Correlation matrix shape, symmetry, or diagonal",
    )
    require(np.linalg.eigvalsh(corr).min() >= -1e-10, "Correlation must be positive semidefinite")
    cov = np.outer(sigma, sigma) * corr
    spread = math.sqrt(max(0, float(weights @ cov @ weights)))
    rng = np.random.default_rng(integer(seed, "seed", 0, 2**31 - 1))
    draws = rng.multivariate_normal(means, cov, size=samples) @ weights
    outside = int(((draws < lo) | (draws > hi)).sum())
    p = outside / samples
    z = 1.96
    den = 1 + z * z / samples
    center = (p + z * z / (2 * samples)) / den
    half = z * math.sqrt(p * (1 - p) / samples + z * z / (4 * samples * samples)) / den
    return {
        "nominal": mu,
        "worst_case_interval": [mu - worst, mu + worst],
        "worst_case_pass": lo <= mu - worst and mu + worst <= hi,
        "rss_correlated_sigma": spread,
        "simulated_outside_probability": p,
        "monte_carlo_wilson_95": [max(0, center - half), min(1, center + half)],
        "sample_count": samples,
        "qualified": False,
        "scope": "linear dimension chain with caller-specified Gaussian process variation; no GD&T kinematic stack",
    }
