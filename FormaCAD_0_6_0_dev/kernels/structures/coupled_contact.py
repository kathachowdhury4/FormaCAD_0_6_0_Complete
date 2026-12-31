"""Automatic surface contact with friction for deforming triangulated bodies.

All exposed solid faces and both sides of every shell are detected without
user-defined pairs. Vertex-face and edge-edge distances enter a logarithmic
barrier, so accepted states cannot interpenetrate; additive continuous
collision detection limits every Newton step. Friction is lagged Coulomb with a
smoothed stick zone, iterated to a fixed point within each increment.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from kernels.structures.schema import require


def boundary_faces(tets: np.ndarray) -> tuple:
    """Outward faces that belong to one tetrahedron, with owner and local index."""
    if not len(tets):
        return np.zeros((0, 3), int), np.zeros(0, int)
    loc = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
    f = tets[:, loc].reshape(-1, 3)
    owner = np.repeat(np.arange(len(tets)), 4)
    key = np.sort(f, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    s = cnt[inv.ravel()] == 1
    return f[s], owner[s]


def point_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Barycentric coordinates of the closest triangle point."""
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = np.maximum(np.sum(n * n, 1), 1e-300)
    w = p - a
    l1 = np.sum(np.cross(w, ac) * n, 1) / nn
    l2 = np.sum(np.cross(ab, w) * n, 1) / nn
    best = np.c_[1 - l1 - l2, l1, l2]
    out = np.min(best, axis=1) < 0
    if np.any(out):
        pts = np.stack([a[out], b[out], c[out]], 1)
        q = p[out]
        dist = np.full(len(q), np.inf)
        bary = np.zeros((len(q), 3))
        for i, j in ((0, 1), (1, 2), (2, 0)):
            e = pts[:, j] - pts[:, i]
            s = np.clip(np.sum((q - pts[:, i]) * e, 1) / np.maximum(np.sum(e * e, 1), 1e-300), 0, 1)
            d = np.sum((q - pts[:, i] - s[:, None] * e) ** 2, 1)
            k = d < dist
            dist[k] = d[k]
            bary[k] = 0
            bary[k, i] = 1 - s[k]
            bary[k, j] = s[k]
        best[out] = bary
    return best


def edge_edge(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> tuple:
    """Closest parameters on segments ab and cd."""
    u, v, w = b - a, d - c, a - c
    uu, vv, uv = np.sum(u * u, 1), np.sum(v * v, 1), np.sum(u * v, 1)
    uw, vw = np.sum(u * w, 1), np.sum(v * w, 1)
    den = uu * vv - uv * uv
    s = np.where(den > 1e-12 * uu * vv, np.clip((uv * vw - vv * uw) / np.where(den > 0, den, 1), 0, 1), 0.5)
    t = np.clip((uv * s + vw) / vv, 0, 1)
    s = np.clip((uv * t - uw) / uu, 0, 1)
    t = np.clip((uv * s + vw) / vv, 0, 1)
    return s, t


class SurfaceContact:
    """Broad phase, barrier contact and Coulomb friction for one mesh topology."""

    def __init__(
        self,
        faces: np.ndarray,
        beams: np.ndarray,
        radius: np.ndarray,
        body: np.ndarray,
        X: np.ndarray,
        distance: float,
        stiffness: float,
        friction: float,
    ) -> None:
        self.faces = faces
        e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]], beams]).astype(int)
        self.edges = np.unique(np.sort(e, axis=1), axis=0) if len(e) else np.zeros((0, 2), int)
        self.verts = np.unique(self.edges)
        self.r = radius
        self.body = body
        self.X = X
        self.dh = distance
        self.k = stiffness
        self.mu = friction
        self.armed: set = set()
        self.lag: tuple | None = None
        self.pairs = (np.zeros((0, 4), int), np.zeros(0, bool))
        self.off = np.zeros(0)

    def _geometry(self, x: np.ndarray, pairs: np.ndarray, vf: np.ndarray) -> tuple:
        w = np.empty((len(pairs), 4))
        p = x[pairs]
        if np.any(vf):
            q = p[vf]
            w[vf] = np.c_[np.ones(len(q)), -point_triangle(q[:, 0], q[:, 1], q[:, 2], q[:, 3])]
        ee = ~vf
        if np.any(ee):
            q = p[ee]
            s, t = edge_edge(q[:, 0], q[:, 1], q[:, 2], q[:, 3])
            w[ee] = np.c_[1 - s, s, t - 1, -t]
        rel = np.einsum("mi,mij->mj", w, p)
        return w, rel, np.linalg.norm(rel, axis=1)

    def search(self, x: np.ndarray, margin: float, start: bool = False) -> None:
        """Rebuild candidate pairs within the activation distance plus margin."""
        out = []
        reach = self.dh + margin
        rv = self.r[self.verts]
        rmax = float(rv.max()) if len(rv) else 0.0
        if len(self.faces):
            c = x[self.faces].mean(1)
            rad = np.linalg.norm(x[self.faces] - c[:, None], axis=2).max(1) + reach + 2 * rmax
            hit = cKDTree(x[self.verts]).query_ball_point(c, rad)
            n = np.fromiter(map(len, hit), int, len(hit))
            f = np.repeat(np.arange(len(hit)), n)
            v = self.verts[np.concatenate(hit).astype(int)] if n.sum() else np.zeros(0, int)
            keep = ~np.any(self.faces[f] == v[:, None], axis=1)
            out.append((np.c_[v[keep], self.faces[f[keep]]], True))
        if len(self.edges):
            q = x[self.edges]
            mid = q.mean(1)
            half = np.linalg.norm(q[:, 1] - q[:, 0], axis=1) / 2
            tree = cKDTree(mid)
            hit = tree.query_ball_point(mid, half + half.max() + reach + 2 * rmax)
            n = np.fromiter(map(len, hit), int, len(hit))
            i = np.repeat(np.arange(len(hit)), n)
            j = np.concatenate(hit).astype(int)
            s = i < j
            i, j = self.edges[i[s]], self.edges[j[s]]
            keep = ~np.any(i[:, :, None] == j[:, None, :], axis=(1, 2))
            out.append((np.c_[i[keep], j[keep]], False))
        if not out:
            return
        pairs = np.concatenate([p for p, _ in out])
        vf = np.concatenate([np.full(len(p), k) for p, k in out])
        w, _, d = self._geometry(x, pairs, vf)
        off = self.r[pairs[:, 0]] + self.r[pairs[:, 3]]
        s = d - off < reach
        pairs, vf, d, off = pairs[s], vf[s], d[s], off[s]
        # Neighbours on the same body in the reference shape only become contact
        # partners after they have first separated (crack faces, folded shells).
        same = self.body[pairs[:, 0]] == self.body[pairs[:, 3]]
        ok = np.ones(len(pairs), bool)
        if np.any(same):
            idx = np.flatnonzero(same)
            _, _, dref = self._geometry(self.X, pairs[idx], vf[idx])
            near = idx[dref < 1.5 * (off[idx] + self.dh)]
            for m in near:
                key = (bool(vf[m]), *pairs[m].tolist())
                if key not in self.armed:
                    if start and d[m] - off[m] > self.dh:
                        self.armed.add(key)
                    else:
                        ok[m] = False
        self.pairs = (pairs[ok], vf[ok])
        self.off = off[ok]
        self.anchor = x.copy()
        self.margin = margin
        require(np.all(d[ok] > off[ok]), "Contact surfaces already touch or penetrate; separate them slightly")

    def max_step(self, x: np.ndarray, dx: np.ndarray, slack: float = 0.2) -> float:
        """Additive CCD: largest step fraction that keeps every pair separated."""
        pairs, vf = self.pairs
        if not len(pairs):
            return 1.0
        p = dx[pairs]
        p = p - p.mean(1, keepdims=True)
        sp = np.linalg.norm(p, axis=2)
        lp = np.where(vf, sp[:, 0] + sp[:, 1:].max(1), sp[:, :2].max(1) + sp[:, 2:].max(1))
        _, _, d = self._geometry(x, pairs, vf)
        gap = d - self.off
        t = np.zeros(len(pairs))
        live = np.flatnonzero(lp > (1 - slack) * gap)
        best = 1.0
        g0 = slack * gap
        for _ in range(400):
            if not len(live):
                break
            _, _, d = (
                self._geometry(x + 0.0, pairs[live], vf[live])
                if not np.any(t[live])
                else self._moving(x, dx, pairs[live], vf[live], t[live])
            )
            g = d - self.off[live]
            stop = (g < g0[live]) & (t[live] > 0)
            if np.any(stop):
                best = min(best, float(t[live[stop]].min()))
            step = (1 - slack) * g / lp[live]
            t[live] += step
            live = live[(~stop) & (t[live] < best) & (step > 1e-9)]
        else:
            best = min(best, float(t[live].min()) if len(live) else best)
        return float(np.clip(best, 1e-12, 1.0))

    def _moving(self, x: np.ndarray, dx: np.ndarray, pairs: np.ndarray, vf: np.ndarray, t: np.ndarray) -> tuple:
        q = x[pairs] + t[:, None, None] * dx[pairs]
        flat = np.arange(4 * len(q)).reshape(-1, 4)
        return self._geometry(q.reshape(-1, 3), flat, vf)

    def ensure(self, x: np.ndarray) -> None:
        """Refresh candidates once motion could reveal pairs outside the margin."""
        if np.max(np.linalg.norm(x - self.anchor, axis=1)) > 0.45 * self.margin:
            self.search(x, self.margin)

    def _barrier(self, d: np.ndarray) -> tuple:
        """Barrier energy and its first two derivatives (zero beyond range)."""
        q = np.minimum(d, self.dh)
        ln = np.log(q / self.dh)
        e = q - self.dh
        return (
            -self.k * e * e * ln,
            -self.k * (2 * e * ln + e * e / q),
            -self.k * (2 * ln + 4 * e / q - e * e / q**2),
        )

    def evaluate(self, x: np.ndarray, x0: np.ndarray | None = None) -> dict:
        """Barrier force, projected Hessian blocks and pair diagnostics.

        With a start-of-step shape ``x0`` the normal force is the discrete
        gradient (barrier energy change over gap change): impacts then neither
        create nor destroy energy to leading order, yet the force still grows
        without bound as the gap closes.
        """
        pairs, vf = self.pairs
        w, rel, dist = self._geometry(x, pairs, vf)
        d = dist - self.off
        require(not len(d) or np.min(d) > 0, "Contact interpenetration")
        d0 = None
        a = d < self.dh
        if x0 is not None and len(d):
            d0 = self._geometry(x0, pairs, vf)[2] - self.off
            a |= d0 < self.dh
            d0 = d0[a]
        pairs, vf, w, rel, dist, d = pairs[a], vf[a], w[a], rel[a], dist[a], d[a]
        n = rel / dist[:, None] if len(d) else rel
        B, B1, B2 = self._barrier(d)
        if d0 is not None and len(d):
            step = d - d0
            far = np.abs(step) > 1e-5 * self.dh
            s = np.where(far, step, 1.0)
            sec = (B - self._barrier(np.maximum(d0, 1e-12 * self.dh))[0]) / s
            B2 = np.where(far, (B1 - sec) / s, 0.5 * B2)
            B1 = np.where(far, np.minimum(sec, 0.0), B1)
        mol = np.ones(len(d))
        ee = np.flatnonzero(~vf)
        extra = np.zeros((len(d), 4, 3))
        if len(ee):
            q = x[pairs[ee]]
            u, v = q[:, 1] - q[:, 0], q[:, 3] - q[:, 2]
            uu, vv, uv = np.sum(u * u, 1), np.sum(v * v, 1), np.sum(u * v, 1)
            Q = self.X[pairs[ee]]
            eps = 1e-3 * np.sum((Q[:, 1] - Q[:, 0]) ** 2, 1) * np.sum((Q[:, 3] - Q[:, 2]) ** 2, 1)
            c = uu * vv - uv * uv
            s = c < eps
            mol[ee] = np.where(s, (2 - c / eps) * c / eps, 1.0)
            dm = np.where(s, 2 * (1 - c / eps) / eps, 0.0) * B[ee]
            gu = 2 * (vv[:, None] * u - uv[:, None] * v) * dm[:, None]
            gv = 2 * (uu[:, None] * v - uv[:, None] * u) * dm[:, None]
            extra[ee] = np.stack([-gu, gu, -gv, gv], 1)
        f = (mol * B1)[:, None, None] * w[:, :, None] * n[:, None, :] + extra
        H = (mol * np.maximum(B2, 0))[:, None, None] * n[:, :, None] * n[:, None, :]
        return {
            "pairs": pairs,
            "w": w,
            "n": n,
            "f": f,
            "H": H,
            "normal": -mol * B1,
            "energy": float(np.sum(mol * B)),
            "gap": d,
            "kn": mol * np.maximum(B2, 0),
        }

    def friction(self, x: np.ndarray, x0: np.ndarray, slip: float, damp: float = 0.0) -> tuple | None:
        """Lagged Coulomb force plus approach-only normal damping.

        ``damp`` is the damping time divided by the step; separating pairs get
        no damping force, so the surfaces can never attract each other.
        """
        if self.lag is None or not len(self.lag[0]):
            return None
        pairs, w, n, lam, kn = self.lag
        u = np.einsum("mi,mij->mj", w, x[pairs] - x0[pairs])
        un = np.sum(u * n, 1)
        u -= un[:, None] * n
        y = np.linalg.norm(u, axis=1)
        s = y < slip
        over = np.where(s, 2 / slip - y / slip**2, 1 / np.maximum(y, slip))  # f1(y)/y
        F = self.mu * lam
        f = (F * over)[:, None, None] * w[:, :, None] * u[:, None, :]
        t = u / np.maximum(y, 1e-300)[:, None]
        slope = np.where(s, np.maximum(2 / slip - 2 * y / slip**2, 0), 0.0)
        tt = t[:, :, None] * t[:, None, :]
        P = np.eye(3) - n[:, :, None] * n[:, None, :]
        H = (F * over)[:, None, None] * (P - tt) + (F * slope)[:, None, None] * tt
        close = damp * kn * (un < 0)
        f = f + (close * un)[:, None, None] * w[:, :, None] * n[:, None, :]
        H = H + close[:, None, None] * n[:, :, None] * n[:, None, :]
        traction = F * over * y
        return pairs, w, f, H, float(np.sum(traction * y)), float(np.sum(close * un * un)), traction

    def update_lag(self, ev: dict) -> None:
        """Freeze the current normal forces and tangent planes for friction."""
        self.lag = (ev["pairs"], ev["w"], ev["n"], ev["normal"], ev["kn"])


def blocks(pairs: np.ndarray, w: np.ndarray, H: np.ndarray) -> tuple:
    """Expand 3x3 relative blocks to scalar COO over nodal translations."""
    K = np.einsum("ma,mb,mij->maibj", w, w, H, optimize=True).reshape(-1)
    d = (3 * pairs[:, :, None] + np.arange(3)).reshape(len(pairs), 12)
    return np.repeat(d, 12, axis=1).ravel(), np.tile(d, (1, 12)).ravel(), K
