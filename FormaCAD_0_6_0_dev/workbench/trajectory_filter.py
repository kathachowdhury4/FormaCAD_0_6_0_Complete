"""Speed planning with exact acceleration, jerk and corner deviation limits.

The programmed path with block feeds is convolved with two box filters, as many
CNC interpolators do. Position is then piecewise cubic, so acceleration and jerk
extremes are found exactly at breakpoints. Feeds of offending blocks are lowered
until all limits hold; a limited look-ahead caps the feed to what can be stopped.
"""

from __future__ import annotations
import numpy as np
from .core import require, number, integer, vector


class _Smooth:
    def __init__(self, P, T, a, b):
        """P waypoints, T times, a>=b half widths of the box filters"""
        self.a, self.b = a, b
        self.T = np.concatenate([[T[0] - 1e6], T, [T[-1] + 1e6]])
        self.P = np.vstack([P[:1], P, P[-1:]])
        self.V = np.diff(self.P, axis=0) / np.diff(self.T)[:, None]
        self.t0, self.t1 = T[0] - a - b, T[-1] + a + b
        h = np.diff(self.T)[:, None]
        self.T1 = np.vstack([np.zeros(P.shape[1]), np.cumsum(self.P[:-1] * h + self.V * h * h / 2, axis=0)])
        self.ref = int(np.searchsorted(self.T, T[0]))
        self.T1 -= self.T1[self.ref]
        # second integral relative to the first real waypoint; the long lead-in is handled analytically
        I2 = np.zeros_like(self.P)
        for i in range(self.ref, len(self.T) - 1):
            x = self.T[i + 1] - self.T[i]
            I2[i + 1] = I2[i] + self.T1[i] * x + self.P[i] * x * x / 2 + self.V[i] * x**3 / 6
        self.I2 = I2

    def _at(self, t, order):
        t = np.atleast_1d(t)
        i = np.clip(np.searchsorted(self.T, t, side="right") - 1, 0, len(self.T) - 2)
        first = i < self.ref
        i = np.where(first, self.ref, i)
        x = (t - self.T[i])[:, None]
        P = self.P[i]
        V = np.where(first[:, None], 0, self.V[i])
        J = self.T1[i]
        if order == 0:
            return P + V * x
        if order == -1:
            return V
        if order == 1:
            return J + P * x + V * x * x / 2
        return self.I2[i] + J * x + P * x * x / 2 + V * x**3 / 6

    def _d2(self, t, order):
        a, b = self.a, self.b
        return (
            self._at(t + a + b, order)
            - self._at(t + a - b, order)
            - self._at(t - a + b, order)
            + self._at(t - a - b, order)
        ) / (4 * a * b)

    def position(self, t):
        return self._d2(t, 2)

    def velocity(self, t):
        return self._d2(t, 1)

    def acceleration(self, t):
        return self._d2(t, 0)

    def jerk(self, t):
        return self._d2(t, -1)


def _breaks(T, a, b):
    t = np.unique(np.concatenate([T + s for s in (-a - b, -a + b, a - b, a + b)]))
    return t


def _deviation(points, P, window):
    """distance of each point to nearby path segments"""
    out = np.empty(len(points))
    for k, (p, (l, r)) in enumerate(zip(points, window)):
        A = P[l:r]
        D = P[l + 1 : r + 1] - A
        n = np.einsum("ij,ij->i", D, D)
        u = np.clip(np.einsum("ij,ij->i", p - A, D) / np.where(n > 0, n, 1), 0, 1)
        out[k] = np.min(np.linalg.norm(p - A - u[:, None] * D, axis=1))
    return out


GRADE = np.array([0.5, 0.25, 0.1, 0.04, 0.016, 0.006, 0.0025, 0.001])


def _attempt(W, F, A, J, tol, top, lookahead_blocks):
    # filter times: reach the feed within the acceleration limit, acceleration within the jerk limit
    a = max(top / A.min(), 1e-3) / 2
    b = min(max(A.min() / J.min(), 5e-4) / 2, a * 0.999)
    if a * b * 4 < top / J.min():
        a = max(a, top / J.min() / (4 * b))
    span = 2 * (a + b)
    P = [W[0]]
    own = []
    for i, (p, q) in enumerate(zip(W, W[1:])):
        L = np.linalg.norm(q - p)
        n = int(np.clip(np.ceil(L / max(min(F[i], top) * span, 1e-6)), 1, 60))
        # finer pieces near corners so that only the corner region slows down
        g = (
            np.linspace(0, 1, n + 1)
            if L < 1e-3
            else np.unique(
                np.concatenate(
                    [
                        np.linspace(0, 1, n + 1),
                        GRADE * min(1, min(F[i], top) * span / L),
                        1 - GRADE * min(1, min(F[i], top) * span / L),
                    ]
                )
            )
        )
        for u in g[1:]:
            P.append(p + u * (q - p))
            own.append(i)
    P = np.array(P)
    own = np.array(own)
    f = np.minimum(F[own], top)
    L = np.linalg.norm(np.diff(P, axis=0), axis=1)
    require(len(P) <= 60000, "Path is too long for one plan")
    capped = 0
    if lookahead_blocks is not None:
        N = integer(lookahead_blocks, "look-ahead blocks", 1, 5000)
        S = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(W, axis=0), axis=1))])
        s = np.concatenate([[0], np.cumsum(L)])
        for k, o in enumerate(own):
            visible = S[min(o + N, len(W) - 1)] - s[k]
            if o + N < len(W) - 1:
                c = 2 * max(visible - L[k], L[k]) / span
                if c < f[k]:
                    f[k] = c
                    capped += 1
    for it in range(400):
        T = np.concatenate([[0], np.cumsum(L / f)])
        S = _Smooth(P, T, a, b)
        t = _breaks(T, a, b)
        mid = (t[1:] + t[:-1]) / 2
        acc = np.abs(S.acceleration(t)) / A
        jr = np.abs(S.jerk(mid)) / J
        ts = np.unique(np.concatenate([t, mid]))
        pos = S.position(ts)
        lo = np.clip(np.searchsorted(T, ts - a - b) - 1, 0, len(L) - 1)
        hi = np.clip(np.searchsorted(T, ts + a + b), lo + 1, len(L))
        dev = _deviation(pos, P, zip(lo, hi))
        scale = np.ones(len(L))
        for tt, r in ((t, acc.max(1)), (mid, jr.max(1)), (ts, dev / (tol * 0.98))):
            bad = np.where(r > 1 + 1e-9)[0]
            for k in bad:
                l = max(int(np.searchsorted(T, tt[k] - a - b)) - 1, 0)
                h = min(int(np.searchsorted(T, tt[k] + a + b)), len(L))
                scale[l:h] = np.minimum(scale[l:h], max(0.5, 0.995 / r[k]))
        if np.all(scale == 1):
            break
        f *= scale
    else:
        return None
    return S, P, T, t, mid, ts, dev, a, b, f, own, it, capped


def plan_trajectory(
    waypoints,
    feed_mm_min,
    acceleration_mm_s2,
    jerk_mm_s3,
    corner_tolerance_mm,
    block_feeds=None,
    lookahead_blocks=None,
    sample_ms=None,
):
    """Time law with verified limits per axis for 2 to 6 linear axes."""
    require(isinstance(waypoints, list) and 2 <= len(waypoints) <= 3000, "Waypoint count")
    dim = len(waypoints[0])
    require(2 <= dim <= 6, "Axis count")
    W = np.array([vector(p, dim, "waypoint") for p in waypoints])
    keep = np.concatenate([[True], np.linalg.norm(np.diff(W, axis=0), axis=1) > 1e-9])
    W = W[keep]
    require(len(W) >= 2, "Path has no length")
    feed = number(feed_mm_min, "feed", 0.01, 1e6) / 60
    lim = lambda v, l: np.array(vector(v if isinstance(v, (list, tuple)) else [v] * dim, dim, l, 1e-3, 1e9))
    A = lim(acceleration_mm_s2, "acceleration limits")
    J = lim(jerk_mm_s3, "jerk limits")
    tol = number(corner_tolerance_mm, "corner tolerance", 1e-6, 100)
    F = np.full(len(W) - 1, feed)
    if block_feeds is not None:
        q = np.array(vector(block_feeds, len(waypoints) - 1, "block feeds", 0.01, 1e6)) / 60
        F = np.minimum(F, q[keep[1:]])
    # a lower top feed allows shorter filters and faster corners: the quickest valid plan wins
    best = None
    tries = 0
    for part in (1, 0.5, 0.25, 0.125, 0.06, 0.03):
        q = _attempt(W, F, A, J, tol, feed * part, lookahead_blocks)
        tries += 1
        if q is not None and (best is None or q[0].t1 - q[0].t0 < best[0].t1 - best[0].t0):
            best = q
        elif best is not None and q is not None and q[0].t1 - q[0].t0 > 1.3 * (best[0].t1 - best[0].t0):
            break
    if best is None:
        return {"status": "limits_not_met", "qualified_for_machine": False}
    S, P, T, t, mid, ts, dev, a, b, f, own, it, capped = best
    L = np.linalg.norm(np.diff(P, axis=0), axis=1)
    v = S.velocity(ts)
    speed = np.linalg.norm(v, axis=1)
    samples = None
    if sample_ms is not None:
        h = number(sample_ms, "sample period", 0.1, 1000) / 1000
        g = np.arange(S.t0, S.t1 + h, h)
        require(len(g) <= 200000, "Too many samples")
        samples = {"time_s": g - S.t0, "position": S.position(g), "velocity_mm_s": S.velocity(g)}
    return {
        "status": "planned",
        "duration_s": S.t1 - S.t0,
        "unsmoothed_time_s": float(np.sum(L / F[own])),
        "filter_times_s": [2 * a, 2 * b],
        "iterations": it + 1,
        "filter_choices_tried": tries,
        "max_axis_acceleration_mm_s2": np.max(np.abs(S.acceleration(t)), axis=0),
        "max_axis_jerk_mm_s3": np.max(np.abs(S.jerk(mid)), axis=0),
        "max_corner_deviation_mm": float(dev.max()),
        "peak_feed_mm_min": float(speed.max() * 60),
        "minimum_block_feed_mm_min": float(f.min() * 60),
        "lookahead_limited_pieces": capped,
        "start_position": S.position([S.t0])[0],
        "end_position": S.position([S.t1])[0],
        "samples": samples,
        "qualified_for_machine": False,
        "scope": "ideal interpolator with two box filters; servo lag and controller firmware are not included",
    }
