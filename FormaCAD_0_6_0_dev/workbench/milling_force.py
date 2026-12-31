"""Mechanistic helical milling force history and empirical Taylor tool life fitting."""

import numpy as np
from .core import require, number, integer


def helical_milling_forces(
    diameter_mm,
    teeth,
    helix_deg,
    axial_depth_mm,
    feed_per_tooth_mm,
    rpm,
    engagement_deg,
    coefficients,
    angular_samples=360,
    axial_slices=20,
):
    D = number(diameter_mm, "diameter", 0.001, 1e4)
    Z = integer(teeth, "teeth", 1, 100)
    beta = np.deg2rad(number(helix_deg, "helix angle", 0, 80))
    ap = number(axial_depth_mm, "axial depth", 0, 1e4)
    f = number(feed_per_tooth_mm, "feed/tooth", 0, 100)
    speed = number(rpm, "spindle RPM", 1, 1e6)
    require(len(engagement_deg) == 2, "Entry/exit angles")
    start, end = [number(x, "engagement angle", 0, 360) for x in engagement_deg]
    require(start < end and end <= 180, "Positive-chip engagement must lie in 0..180 degrees")
    start, end = np.deg2rad([start, end])
    N = integer(angular_samples, "angular samples", 36, 3600)
    M = integer(axial_slices, "axial slices", 1, 200)
    require(N * M * Z <= 5_000_000, "Milling force work budget")
    K = np.array([number(coefficients[k], k, 0, 1e7) for k in ("Kt", "Kr", "Ka")])
    edge = np.array([number(coefficients.get(k, 0), k, 0, 1e7) for k in ("Kte", "Kre", "Kae")])
    phase = np.arange(N) * 2 * np.pi / N
    dz = ap / M
    z = (np.arange(M) + 0.5) * dz
    force = np.zeros((N, 3))
    torque = np.zeros(N)
    for tooth in range(Z):
        phi = (phase[:, None] + 2 * np.pi * tooth / Z - 2 * z[None, :] * np.tan(beta) / D) % (2 * np.pi)
        engaged = (phi >= start) & (phi < end)
        chip = f * np.maximum(0, np.sin(phi))
        elemental = (chip[:, :, None] * K + edge) * engaged[:, :, None] * dz
        tang, rad, ax = elemental.transpose(2, 0, 1)
        force[:, 0] += np.sum(-tang * np.cos(phi) - rad * np.sin(phi), axis=1)
        force[:, 1] += np.sum(tang * np.sin(phi) - rad * np.cos(phi), axis=1)
        force[:, 2] += ax.sum(1)
        torque += tang.sum(1) * D / 2000
    power = torque * speed * 2 * np.pi / 60
    return {
        "angle_deg": np.rad2deg(phase),
        "force_N": force,
        "torque_Nm": torque,
        "power_W": power,
        "peak_resultant_N": float(np.linalg.norm(force, axis=1).max()),
        "mean_power_W": float(power.mean()),
        "scope": "supplied constant engagement and force coefficients, ideal helical teeth; no runout, dynamic deflection, engagement geometry or calibrated tool qualification",
        "release_authorized": False,
    }


def taylor_tool_life(training, validation, query_speed_m_min, max_log_error=0.2):
    """Fit log(V)=log(C)-n log(T) and gate predictions on independent held-out pairs."""

    def rows(data):
        require(2 <= len(data) <= 10000, "Tool life pair count")
        return np.array(
            [[number(r["speed_m_min"], "speed", 1e-5, 1e6), number(r["life_min"], "life", 1e-8, 1e8)] for r in data]
        )

    a = rows(training)
    b = rows(validation)
    require(len(a) >= 3, "Three training pairs required")
    require(
        not any(np.any(np.isclose(p[0], a[:, 0], rtol=1e-10, atol=0)) for p in b), "Validation speeds must be distinct"
    )
    x = np.log(a[:, 1])
    y = np.log(a[:, 0])
    A = np.column_stack((np.ones(len(x)), x))
    require(np.linalg.cond(A) < 1e6, "Ill-conditioned Taylor fit")
    intercept, slope = np.linalg.lstsq(A, y, rcond=None)[0]
    n = -slope
    require(0.01 <= n <= 1, "Nonphysical Taylor exponent")
    predicted = (intercept - np.log(b[:, 0])) / n
    err = predicted - np.log(b[:, 1])
    limit = number(max_log_error, "log error threshold", 1e-6, 10)
    passed = bool(max(abs(err)) <= limit)
    require(1 <= len(query_speed_m_min) <= 10000, "Query count")
    speeds = [number(v, "query speed", 1e-5, 1e6) for v in query_speed_m_min]
    lower, upper = min(a[:, 0]), max(a[:, 0])
    life = [float(np.exp((intercept - np.log(v)) / n)) if passed and lower <= v <= upper else None for v in speeds]
    return {
        "taylor_n": float(n),
        "taylor_C": float(np.exp(intercept)),
        "validation_max_log_error": float(max(abs(err))),
        "validation_passed": passed,
        "predicted_life_min": life,
        "training_speed_range_m_min": [float(lower), float(upper)],
        "scope": "single-condition empirical Taylor fit on supplied tool-life trials; no extrapolation, wear sensing or release authority",
        "release_authorized": False,
    }
