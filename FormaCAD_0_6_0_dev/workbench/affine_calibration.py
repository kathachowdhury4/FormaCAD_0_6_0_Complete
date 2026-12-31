"""Offline robust affine positioning calibration with independent held-out checks."""

import numpy as np
from .core import require, number, vector


def affine_machine_calibration(
    commanded_mm,
    measured_mm,
    validation_commanded_mm,
    validation_measured_mm,
    correction_targets_mm,
    huber_mm=0.01,
    acceptance_mm=0.05,
):
    def points(raw):
        require(1 <= len(raw) <= 10000, "Calibration point count")
        return np.array([vector(r, 3, "position mm", -1e6, 1e6) for r in raw])

    x = points(commanded_mm)
    y = points(measured_mm)
    a = points(validation_commanded_mm)
    b = points(validation_measured_mm)
    t = points(correction_targets_mm)
    require(
        len(x) == len(y) and len(x) >= 4 and len(a) == len(b) and len(a) >= 1,
        "Paired calibration and validation points",
    )
    require(
        not any(np.any(np.linalg.norm(x - p, axis=1) < 1e-9) for p in a),
        "Validation points must be distinct from training positions",
    )
    h = number(huber_mm, "Huber threshold", 1e-9, 1e5)
    tol = number(acceptance_mm, "acceptance", 1e-9, 1e5)
    center = x.mean(0)
    scale = np.std(x, axis=0)
    require(min(scale) > 1e-9, "Calibration requires 3D excitation")
    A = np.column_stack(((x - center) / scale, np.ones(len(x))))
    require(np.linalg.cond(A) < 1e6, "Ill-conditioned calibration design")
    w = np.ones(len(x))
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    converged = False
    for _ in range(100):
        new = np.linalg.lstsq(A * np.sqrt(w[:, None]), y * np.sqrt(w[:, None]), rcond=None)[0]
        residual = np.linalg.norm(A @ new - y, axis=1)
        w = np.minimum(1, h / np.maximum(residual, 1e-30))
        if (
            np.max(abs(new - coef)) <= 1e-10
            and np.max(abs(np.linalg.lstsq(A * np.sqrt(w[:, None]), y * np.sqrt(w[:, None]), rcond=None)[0] - new))
            <= 1e-10
        ):
            coef = new
            converged = True
            break
        coef = new
    M = (coef[:3] / scale[:, None]).T
    offset = coef[3] - M @ center
    require(np.linalg.cond(M) < 1e4, "Ill-conditioned compensation transform")
    pred = a @ M.T + offset
    err = np.linalg.norm(pred - b, axis=1)
    inside = np.all((t >= x.min(0)) & (t <= x.max(0)), axis=1)
    # Bounding-box screen is necessary but not sufficient for calibration coverage.
    valid = bool(converged and max(err) <= tol)
    proposed = np.linalg.solve(M, (t - offset).T).T
    return {
        "matrix": M,
        "offset_mm": offset,
        "validation_rmse_mm": float(np.sqrt(np.mean(err**2))),
        "validation_max_mm": float(max(err)),
        "validation_passed": valid,
        "proposed_command_mm": [p.tolist() if valid and flag else None for p, flag in zip(proposed, inside)],
        "scope": "offline affine error fit with separate supplied position checks and bounding-box screen; no physical machine authorization",
        "release_authorized": False,
    }
