"""Contact between placed parts: a quick test on triangles while moving, an exact one on the solids at rest.

The quick test first moves every triangle a little into the material. Faces that only touch, or a shaft in a
hole of the same size, therefore do not count as a collision.
"""

from __future__ import annotations

import time

import cadquery as cq
import numpy as np
from OCP.gp import gp_Trsf

from .core import InputError

PAIR_BLOCK = 2_000_000


class ContactMesh:
    """Triangles of a part, moved inwards by ``skin`` mm."""

    def __init__(self, shape: cq.Shape, chord: float) -> None:
        raw, triangles = shape.copy().tessellate(chord, 0.25)
        points = np.array([v.toTuple() for v in raw])
        _, first, inverse = np.unique(np.round(points, 6), axis=0, return_index=True, return_inverse=True)
        t = inverse.ravel()[np.array(triangles, int)]
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
        self.skin = 0.55 * chord + 1e-4
        way = _inward(points[first], t)
        self.points = points[first] + self.skin * way
        self.triangles = t
        self.inner = points[first][t[0, 0]] + 3 * self.skin * way[t[0, 0]]
        self.low, self.high = self.points.min(axis=0), self.points.max(axis=0)
        corners = self.points[t]
        self.tri_low, self.tri_high = corners.min(axis=1), corners.max(axis=1)


def _inward(points: np.ndarray, t: np.ndarray) -> np.ndarray:
    """For each corner the shift that moves all of its faces inwards by one unit."""
    normal = np.cross(points[t[:, 1]] - points[t[:, 0]], points[t[:, 2]] - points[t[:, 0]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
    square, total = np.zeros((len(points), 3, 3)), np.zeros((len(points), 3))
    for k in range(3):
        np.add.at(square, t[:, k], normal[:, :, None] * normal[:, None, :])
        np.add.at(total, t[:, k], normal)
    shift = -np.einsum("nij,nj->ni", np.linalg.pinv(square, rcond=0.02, hermitian=True), total)
    length = np.linalg.norm(shift, axis=1)
    return shift * (np.minimum(length, 4) / np.maximum(length, 1e-12))[:, None]


def box_of(low: np.ndarray, high: np.ndarray, turn: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Box around a turned box."""
    middle, half = turn @ ((low + high) / 2) + at, np.abs(turn) @ ((high - low) / 2)
    return middle - half, middle + half


def close_pairs(low: np.ndarray, high: np.ndarray, gap: float = 0.0) -> list[tuple[int, int]]:
    """Pairs of boxes that overlap, found by sweeping along X."""
    order = np.argsort(low[:, 0])
    starts = low[order, 0]
    pairs = []
    for i, k in enumerate(order):
        end = np.searchsorted(starts, high[k, 0] + gap, side="right")
        rest = order[i + 1 : end]
        if len(rest):
            hit = np.all((low[rest] <= high[k] + gap) & (high[rest] >= low[k] - gap), axis=1)
            pairs += [(min(k, m), max(k, m)) for m in rest[hit]]
    return sorted((int(a), int(b)) for a, b in pairs)


def meshes_meet(a: ContactMesh, place_a, b: ContactMesh, place_b) -> bool:
    """True when two placed parts share material deeper than the skin. A place is (rotation matrix, position)."""
    turn = place_a[0].T @ place_b[0]
    at = place_a[0].T @ (place_b[1] - place_a[1])
    low, high = box_of(b.low, b.high, turn, at)
    low, high = np.maximum(low, a.low), np.minimum(high, a.high)
    if np.any(low > high):
        return False
    points = b.points @ turn.T + at
    corners = points[b.triangles]
    first, last = corners.min(axis=1), corners.max(axis=1)
    near_a = np.flatnonzero(np.all((a.tri_low <= high) & (a.tri_high >= low), axis=1))
    near_b = np.flatnonzero(np.all((first <= high) & (last >= low), axis=1))
    if len(near_a) and len(near_b):
        ta, tb = a.points[a.triangles[near_a]], corners[near_b]
        block = max(1, PAIR_BLOCK // len(near_b))
        for s in range(0, len(near_a), block):
            part = slice(s, s + block)
            touch = np.all(
                (a.tri_low[near_a][part][:, None] <= last[near_b][None])
                & (a.tri_high[near_a][part][:, None] >= first[near_b][None]),
                axis=2,
            )
            i, j = np.nonzero(touch)
            if len(i) and _triangles_cross(ta[part][i], tb[j]):
                return True
    return _inside(a.points[a.triangles], turn @ b.inner + at) or _inside(corners, a.inner)


def _triangles_cross(p: np.ndarray, q: np.ndarray) -> bool:
    for one, two in ((p, q), (q, p)):
        for k in range(3):
            if _segments_hit(one[:, k], one[:, (k + 1) % 3], two):
                return True
    return False


def _segments_hit(start: np.ndarray, end: np.ndarray, t: np.ndarray) -> bool:
    """Any segment that goes through its triangle (Möller and Trumbore)."""
    way, e1, e2 = end - start, t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    h = np.cross(way, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > 1e-12
    inverse = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s = start - t[:, 0]
    u = inverse * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = inverse * np.einsum("ij,ij->i", way, q)
    w = inverse * np.einsum("ij,ij->i", e2, q)
    return bool(np.any(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (w >= 0) & (w <= 1)))


def _inside(t: np.ndarray, point: np.ndarray) -> bool:
    """Angle sum around a point: a closed surface gives a full turn when the point lies inside."""
    r = t - point
    n = np.linalg.norm(r, axis=2)
    volume = np.einsum("ij,ij->i", r[:, 0], np.cross(r[:, 1], r[:, 2]))
    base = n.prod(axis=1) + sum(
        np.einsum("ij,ij->i", r[:, i], r[:, j]) * n[:, k] for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    )
    return bool(abs(np.arctan2(volume, base).sum()) > np.pi)


def placed(shape: cq.Shape, turn: np.ndarray, at: np.ndarray) -> cq.Shape:
    """The solid at its place; the geometry itself is shared, not copied."""
    move = gp_Trsf()
    move.SetValues(*[float(v) for row in np.column_stack([turn, at]) for v in row])
    return cq.Shape.cast(shape.wrapped.Moved(cq.Location(move).wrapped))


def shared_volume(a: cq.Shape, b: cq.Shape) -> float:
    try:
        return float(a.intersect(b).Volume())
    except Exception as exc:
        raise InputError("The solids could not be compared") from exc


def exact_collisions(solids: list[cq.Shape], pairs: list[tuple[int, int]], seconds: float) -> dict:
    """Common volume of each pair. Pairs that do not fit into the time are named, never left out."""
    end = time.monotonic() + seconds
    hits, open_pairs = [], []
    for a, b in pairs:
        if time.monotonic() > end:
            open_pairs.append((a, b))
            continue
        try:
            volume = shared_volume(solids[a], solids[b])
        except InputError:
            open_pairs.append((a, b))
            continue
        if volume > 1e-3:
            hits.append((a, b, volume))
    return {"hits": hits, "not_checked": open_pairs, "checked": len(pairs) - len(open_pairs)}
