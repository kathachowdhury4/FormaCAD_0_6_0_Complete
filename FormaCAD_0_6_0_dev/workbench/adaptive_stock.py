"""Conservative octree stock volume enclosures for a swept sphere tool."""

from __future__ import annotations
import heapq
import itertools
import numpy as np
from .core import require, number, integer, vector


def swept_ball_stock(bounds, centers, radius_mm, volume_uncertainty_mm3=1.0, max_depth=9, cell_budget=60000):
    """Bound box stock removed by union of capsules along a polyline.

    The center-to-polyline distance is 1-Lipschitz. A cell circumscribed
    radius gives conservative all-inside/all-outside decisions. Mixed cells
    are refined largest-first and retain their entire volume as uncertainty.
    """
    require(isinstance(bounds, list) and len(bounds) == 2, "Stock bounds")
    lo, hi = np.array([vector(v, 3, "stock bounds") for v in bounds])
    require(np.all(hi > lo), "Positive stock dimensions")
    require(isinstance(centers, list) and 1 <= len(centers) <= 500, "Tool center count")
    P = np.array([vector(p, 3, "sphere center") for p in centers])
    A = P[:-1] if len(P) > 1 else P
    D = np.diff(P, axis=0) if len(P) > 1 else np.zeros_like(P)
    ds = np.einsum("ij,ij->i", D, D)
    R = number(radius_mm, "sphere radius", 1e-5, 1e5)
    unc = number(volume_uncertainty_mm3, "volume uncertainty", 1e-8, 1e12)
    depth = integer(max_depth, "maximum depth", 0, 16)
    budget = integer(cell_budget, "cell budget", 1, 200000)
    require(budget * len(A) <= 30_000_000, "Stock query budget")
    total = float(np.prod(hi - lo))
    removed = 0.0
    ambiguous = 0.0
    outside = 0.0
    visited = 0
    queue = []
    seq = itertools.count()
    axes = np.array(list(itertools.product((0, 1), repeat=3)))

    def visit(l, h, level):
        nonlocal removed, ambiguous, outside, visited
        visited += 1
        size = h - l
        volume = float(np.prod(size))
        center = (h + l) / 2
        rho = float(np.linalg.norm(size) / 2)
        rel = center - A
        t = np.clip(np.divide(np.einsum("ij,ij->i", rel, D), ds, out=np.zeros_like(ds), where=ds > 0), 0, 1)
        dist = float(np.min(np.linalg.norm(rel - t[:, None] * D, axis=1)))
        # Small scale-dependent roundoff padding widens the enclosure.
        eps = 32 * np.finfo(float).eps * max(1.0, float(np.max(abs(P))), float(np.max(abs(center))), R, rho)
        if dist + rho + eps <= R:
            removed += volume
        elif dist - rho - eps > R:
            outside += volume
        else:
            ambiguous += volume
            if level < depth:
                heapq.heappush(queue, (-volume, next(seq), l, h, level))

    visit(lo, hi, 0)
    while queue and ambiguous > unc and visited + 8 <= budget:
        negative, _, l, h, level = heapq.heappop(queue)
        ambiguous += negative
        mid = (l + h) / 2
        for bit in axes:
            visit(np.where(bit, mid, l), np.where(bit, h, mid), level + 1)
    error = abs(total - removed - outside - ambiguous)
    return {
        "stock_volume_mm3": total,
        "removed_volume_lower_mm3": max(0.0, removed - error),
        "removed_volume_upper_mm3": min(total, total - outside + error),
        "remaining_volume_lower_mm3": max(0.0, outside - error),
        "remaining_volume_upper_mm3": min(total, total - removed + error),
        "uncertain_volume_mm3": max(0.0, ambiguous) + 2 * error,
        "cells_visited": visited,
        "tolerance_met": max(0.0, ambiguous) + 2 * error <= unc,
        "scope": "rectangular stock and translating spherical cutter swept continuously; no flute, holder, arbitrary stock or controller effects",
        "release_authorized": False,
    }
