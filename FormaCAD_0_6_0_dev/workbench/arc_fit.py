"""Replace runs of short chords by circular arcs, for shorter programs and smoother motion."""

from __future__ import annotations

import math

import numpy as np

Point2 = tuple[float, float]


def _circle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Circle through three points; None when they lie on a line."""
    p, q = b - a, c - a
    cross = 2 * (p[0] * q[1] - p[1] * q[0])
    if abs(cross) < 1e-12:
        return None
    pp, qq = p @ p, q @ q
    centre = a + np.array([q[1] * pp - p[1] * qq, p[0] * qq - q[0] * pp]) / cross
    return centre, float(np.linalg.norm(a - centre))


def _fits(points: np.ndarray, tolerance: float, longest: float) -> tuple[np.ndarray, float, bool] | None:
    """Arc through the first, middle and last point that stays within the tolerance of all chords."""
    found = _circle(points[0], points[len(points) // 2], points[-1])
    if found is None:
        return None
    centre, radius = found
    if not 1e-2 < radius < longest:
        return None
    away = points - centre
    if np.abs(np.linalg.norm(away, axis=1) - radius).max() > tolerance:
        return None
    middles = (points[1:] + points[:-1]) / 2 - centre
    if np.abs(np.linalg.norm(middles, axis=1) - radius).max() > 2 * tolerance:
        return None
    turn = away[:-1, 0] * away[1:, 1] - away[:-1, 1] * away[1:, 0]
    if not (np.all(turn > 0) or np.all(turn < 0)):
        return None
    angle = np.abs(np.arctan2(turn, (away[:-1] * away[1:]).sum(1))).sum()
    if angle > math.pi * 0.999:
        return None  # half circles and more are ambiguous on some controllers
    return centre, radius, bool(turn[0] < 0)


def fit_arcs(points: list[Point2], tolerance: float = 0.002, longest: float = 5000.0) -> list[dict]:
    """Lines and arcs that follow a polyline: {to} or {to, center, clockwise}."""
    p = np.array(points, float)
    out: list[dict] = []
    i = 0
    while i < len(p) - 1:
        best, end = None, i + 3
        while end < len(p):
            found = _fits(p[i : end + 1], tolerance, longest)
            if found is None:
                break
            best = (found, end)
            end += 1
        if best is None:
            i += 1
            out.append({"to": tuple(p[i])})
            continue
        (centre, _, clockwise), end = best
        out.append({"to": tuple(p[end]), "center": tuple(float(v) for v in centre), "clockwise": clockwise})
        i = end
    return out
