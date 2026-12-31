"""Whole-machine collision check: kinematic chains with convex bodies, continuous in time."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, integer, vector
from .motion_depth import _unit


def _rot(u, a):
    x, y, z = u
    c, s = math.cos(a), math.sin(a)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def convex_distance(P, Q, tolerance=1e-9, iterations=200):
    """Distance of two convex hulls: certified lower bound, upper bound, witness points."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    v = P.mean(0) - Q.mean(0)
    S = []
    lam = np.zeros(0)
    low = 0.0
    if v @ v < 1e-20:
        v = P[0] - Q[0]
    size = max(np.ptp(P, axis=0).max(), np.ptp(Q, axis=0).max(), 1.0)
    for _ in range(iterations):
        n = np.linalg.norm(v)
        if n <= 1e-12 * size:
            return 0.0, 0.0, None, None
        i, j = int(np.argmin(P @ v)), int(np.argmax(Q @ v))
        w = P[i] - Q[j]
        low = max(low, float(v @ w) / n)
        if S and (n - low <= tolerance * size or (i, j) in S):
            break
        S.append((i, j))
        lam = np.append(lam, 0.0 if len(S) > 1 else 1.0)
        # minimum norm point of the simplex: active set on the affine hull
        for _ in range(8):
            W = np.array([P[a] - Q[b] for a, b in S])
            k = len(S)
            M = np.zeros((k + 1, k + 1))
            M[:k, :k] = W @ W.T
            M[:k, k] = M[k, :k] = 1
            r = np.zeros(k + 1)
            r[k] = 1
            x = np.linalg.lstsq(M, r, rcond=1e-14)[0][:k]
            if np.all(x > 1e-12):
                lam = x
                break
            neg = x <= 1e-12
            t = np.min(lam[neg] / np.maximum(lam[neg] - x[neg], 1e-300))
            lam = lam + min(t, 1) * (x - lam)
            keep = lam > 1e-12
            if keep.all():
                keep[int(np.argmin(np.where(neg, lam, np.inf)))] = False
            S = [q for q, z in zip(S, keep) if z]
            lam = lam[keep]
            lam /= lam.sum()
        v = lam @ np.array([P[a] - Q[b] for a, b in S])
    return (
        max(low, 0.0),
        float(np.linalg.norm(v)),
        lam @ np.array([P[a] for a, _ in S]),
        lam @ np.array([Q[b] for _, b in S]),
    )


class Machine:
    """Axes: id, parent (id or null), kind linear|rotary, axis, origin, limits. Bodies: id, on (axis id or null), vertices, radius_mm."""

    def __init__(self, axes, bodies, ignore=()):
        require(isinstance(axes, list) and 1 <= len(axes) <= 12, "Axis count")
        require(isinstance(bodies, list) and 2 <= len(bodies) <= 200, "Body count")
        self.axes = {}
        for a in axes:
            k = a["id"]
            require(
                k not in self.axes and (a.get("parent") is None or a["parent"] in self.axes),
                "Axes must be listed after their parent",
            )
            require(a["kind"] in ("linear", "rotary"), "Axis kind")
            lim = vector(a["limits"], 2, "axis limits", -1e6, 1e6)
            require(lim[0] < lim[1], "Axis limits")
            self.axes[k] = {
                "parent": a.get("parent"),
                "kind": a["kind"],
                "u": _unit(a["axis"]),
                "o": np.array(vector(a.get("origin", [0, 0, 0]), 3, "origin")),
                "lim": lim,
                "cal": np.array(vector(a.get("offset_mm", [0, 0, 0]), 3, "calibration offset")),
            }
        self.bodies = {}
        for b in bodies:
            k = b["id"]
            require(k not in self.bodies and (b.get("on") is None or b["on"] in self.axes), "Body attachment")
            V = np.array([vector(p, 3, "vertex", -1e5, 1e5) for p in b["vertices"]])
            require(1 <= len(V) <= 400, "Body vertex count")
            self.bodies[k] = (b.get("on"), V, number(b.get("radius_mm", 0), "body radius", 0, 1e4))
        self.ignore = {frozenset(p) for p in ignore}
        self.pairs = [
            (a, b)
            for i, a in enumerate(self.bodies)
            for b in list(self.bodies)[i + 1 :]
            if self.bodies[a][0] != self.bodies[b][0] and frozenset((a, b)) not in self.ignore
        ]

    def chain(self, k):
        out = []
        while k is not None:
            out.append(k)
            k = self.axes[k]["parent"]
        return out[::-1]

    def frames(self, q):
        F = {None: (np.eye(3), np.zeros(3))}
        for k, a in self.axes.items():
            R, t = F[a["parent"]]
            t = t + R @ a["cal"]
            if a["kind"] == "linear":
                F[k] = (R, t + R @ (q[k] * a["u"]))
            else:
                D = _rot(a["u"], math.radians(q[k]))
                F[k] = (R @ D, t + R @ (a["o"] - D @ a["o"]))
        return F

    def lipschitz(self, a, b, q0, q1):
        """Upper bound of the relative surface speed of two bodies over one linear joint move."""
        ca, cb = self.chain(self.bodies[a][0]), self.chain(self.bodies[b][0])
        common = [x for x, y in zip(ca, cb) if x == y]
        total = 0.0
        for body, ch in ((a, ca[len(common) :]), (b, cb[len(common) :])):
            for i, k in enumerate(ch):
                dq = abs(q1[k] - q0[k])
                if dq == 0:
                    continue
                ax = self.axes[k]
                if ax["kind"] == "linear":
                    total += dq
                else:
                    reach = 0.0
                    p = self.bodies[body][1]
                    r = np.max(np.linalg.norm(p - (self.axes[ch[-1]]["o"] if ch[-1] != k else ax["o"]), axis=1))
                    if ch[-1] != k:
                        # walk outwards adding the largest offsets of later axes
                        prev = ax["o"]
                        for m in ch[i + 1 :]:
                            n = self.axes[m]
                            reach += np.linalg.norm(n["cal"])
                            if n["kind"] == "linear":
                                reach += max(abs(q0[m]), abs(q1[m]))
                            else:
                                reach += np.linalg.norm(n["o"] - prev)
                                prev = n["o"]
                        last = self.axes[ch[-1]]
                        r = np.max(np.linalg.norm(p - prev, axis=1)) if last["kind"] == "linear" else r
                    total += math.radians(dq) * (reach + r)
        return total

    def distance(self, a, b, q, F=None):
        F = F or self.frames(q)
        (fa, Va, ra), (fb, Vb, rb) = self.bodies[a], self.bodies[b]
        R, t = F[fa]
        S, u = F[fb]
        lo, hi, x, y = convex_distance(Va @ R.T + t, Vb @ S.T + u)
        return lo - ra - rb, hi - ra - rb, x, y


def check_motion(
    axes,
    bodies,
    positions,
    required_clearance_mm=0,
    uncertainty_mm=0,
    ignore_pairs=(),
    expected_bodies=(),
    tolerance_mm=0.01,
    query_budget=60000,
):
    """Continuous check of all body pairs along linear joint moves; reports a pair and time interval."""
    M = Machine(axes, bodies, ignore_pairs)
    gap = number(required_clearance_mm, "clearance", 0, 1000) + number(uncertainty_mm, "uncertainty", 0, 100)
    tol = number(tolerance_mm, "tolerance", 1e-6, 10)
    left = integer(query_budget, "query budget", 10, 2_000_000)
    require(isinstance(positions, list) and 2 <= len(positions) <= 3000, "Position count")
    missing = [b for b in expected_bodies if b not in M.bodies]
    Q = []
    for p in positions:
        require(set(p) == set(M.axes), "Every axis needs a position")
        Q.append({k: number(p[k], k, -1e6, 1e6) for k in M.axes})
    limit = [
        {"position": i, "axis": k, "value": q[k]}
        for i, q in enumerate(Q)
        for k, a in M.axes.items()
        if not a["lim"][0] <= q[k] <= a["lim"][1]
    ]
    hits = []
    near = []
    closest = (math.inf, None)
    used = 0
    stop = False
    for i, (q0, q1) in enumerate(zip(Q, Q[1:])):
        at = lambda s: {k: q0[k] + s * (q1[k] - q0[k]) for k in q0}
        for a, b in M.pairs:
            L = M.lipschitz(a, b, q0, q1)
            stack = [(0.0, 1.0, 0)]
            found = False
            if L == 0 and i > 0:
                # relative position unchanged; it was already judged at the end of the last move
                continue
            while stack and not found:
                if used >= left:
                    stop = True
                    break
                l, r, d = stack.pop()
                m = (l + r) / 2
                lo, hi, x, y = M.distance(a, b, at(m))
                used += 1
                if hi < closest[0]:
                    closest = (hi, {"pair": [a, b], "move": i, "fraction": m, "witness": [x, y]})
                if hi < gap - tol:
                    hits.append(
                        {
                            "pair": [a, b],
                            "move": i,
                            "interval": [l, r],
                            "fraction": m,
                            "distance_mm": hi,
                            "witness": [x, y],
                        }
                    )
                    found = True
                elif lo - L * (r - l) / 2 >= gap - tol:
                    continue
                elif d >= 22:
                    near.append({"pair": [a, b], "move": i, "interval": [l, r]})
                    break
                else:
                    stack += [(m, r, d + 1), (l, m, d + 1)]
            if stop:
                break
        if stop:
            break
    status = (
        "incomplete_geometry"
        if missing
        else "axis_limit"
        if limit
        else "collision"
        if hits
        else "unresolved"
        if near or stop
        else "clear"
    )
    return {
        "status": status,
        "clear": status == "clear",
        "collisions": hits,
        "unresolved": near,
        "axis_limit_violations": limit,
        "missing_bodies": missing,
        "closest_sampled_mm": None if closest[1] is None else closest[0],
        "margin_to_required_mm": None if closest[1] is None else closest[0] - gap,
        "closest": closest[1],
        "pairs_checked": len(M.pairs),
        "distance_queries": used,
        "qualified_for_machine": False,
        "scope": "continuous for the supplied convex bodies and linear joint moves; result is only as complete as the supplied machine geometry and calibration",
    }


def convex_bodies_from_mesh(vertices, faces, cell_mm, on=None, prefix="mesh"):
    """Split a triangle mesh into convex surface pieces that enclose all its triangles."""
    from scipy.spatial import ConvexHull, QhullError

    V = np.array([vector(p, 3, "vertex", -1e5, 1e5) for p in vertices])
    c = number(cell_mm, "cell size", 1e-3, 1e5)
    cells = {}
    require(1 <= len(faces) <= 200000, "Face count")
    for f in faces:
        T = V[[integer(i, "index", 0, len(V) - 1) for i in f]]
        cells.setdefault(tuple(np.floor(T.mean(0) / c).astype(int)), []).extend(T)
    require(len(cells) <= 199, "Too many pieces; use a larger cell")
    out = []
    for n, (k, p) in enumerate(sorted(cells.items())):
        p = np.unique(np.array(p), axis=0)
        try:
            p = p[ConvexHull(p).vertices] if len(p) > 4 else p
        except QhullError:
            pass
        require(len(p) <= 400, "Piece has too many vertices; use a smaller cell")
        out.append({"id": f"{prefix}{n}", "on": on, "vertices": p})
    return {"bodies": out, "scope": "surface pieces; a body that starts completely inside the mesh is not detected"}
