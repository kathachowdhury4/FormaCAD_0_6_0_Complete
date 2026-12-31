"""PCA-based chart parameterization and robust tensor fit for height-field scans."""

from __future__ import annotations
import numpy as np
from .core import require, vector
from .scattered_surface import reconstruct_uv_surface


def reconstruct_scan_chart(
    points, u_controls=4, v_controls=4, degree=3, smoothing=0.0001, huber_mm=0.05, validation_points=None
):
    """Fit one projected chart from unordered local scan points.

    PCA defines a deterministic right-handed plane. The projected UV chart is
    only suitable for a single-valued region; overlapping/folded points can
    cause fit residuals and must be reviewed rather than treated as watertight.
    """
    require(isinstance(points, list) and 16 <= len(points) <= 5000, "Scan point count")
    P = np.array([vector(p, 3, "scan point mm") for p in points])
    center = P.mean(axis=0)
    _, s, V = np.linalg.svd(P - center, full_matrices=False)
    require(s[1] > max(1e-8, s[0] * 1e-6), "Scan has insufficient planar extent")
    a, b = V[:2].copy()
    for q in (a, b):
        k = np.argmax(abs(q))
        if q[k] < 0:
            q *= -1
    axes = np.vstack((a, b, np.cross(a, b)))
    local = (P - center) @ axes.T
    lo = local[:, :2].min(axis=0)
    hi = local[:, :2].max(axis=0)
    span = hi - lo
    require(np.min(span) > 1e-8, "Degenerate chart dimensions")

    def make_rows(A):
        uv = ((A - center) @ axes.T)[:, :2]
        uv = (uv - lo) / span
        inside = np.all((uv >= -1e-10) & (uv <= 1 + 1e-10), axis=1)
        return [{"uv": np.clip(q, 0, 1).tolist(), "point_mm": p.tolist()} for q, p in zip(uv[inside], A[inside])], int(
            np.sum(~inside)
        )

    rows, _ = make_rows(P)
    val = None
    outside = 0
    if validation_points is not None:
        require(isinstance(validation_points, list) and 1 <= len(validation_points) <= 5000, "Validation point count")
        val, outside = make_rows(np.array([vector(p, 3, "validation point") for p in validation_points]))
    result = reconstruct_uv_surface(rows, u_controls, v_controls, degree, smoothing, huber_mm, val or None)
    return {
        **result,
        "chart_origin_mm": center,
        "chart_basis": axes,
        "projected_min_mm": lo,
        "projected_span_mm": span,
        "validation_outside_chart_count": outside,
        "normal_height_range_mm": float(np.ptp(local[:, 2])),
        "scope": "single PCA-projected chart and robust known-UV fitting; not automated multi-chart or watertight scan reconstruction",
        "release_authorized": False,
    }
