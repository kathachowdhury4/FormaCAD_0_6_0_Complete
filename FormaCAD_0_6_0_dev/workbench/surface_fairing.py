"""Fair multi-patch surfaces with exact curvature continuity, curvature combs and highlight checks."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, integer, vector
from .sketch_solver import _bern


def _d(P, axis, k):
    n = P.shape[axis] - 1
    for i in range(k):
        P = np.diff(P, axis=axis) * (n - i)
    return P


def _eval(P, u, v, a=0, b=0):
    Q = _d(_d(P, 0, a), 1, b)
    return np.einsum("i,ijk,j->k", _bern(Q.shape[0] - 1, u), Q, _bern(Q.shape[1] - 1, v))


def _shape(P, u, v):
    x, y, xx, xy, yy = (_eval(P, u, v, *q) for q in ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2)))
    n = np.cross(x, y)
    n /= np.linalg.norm(n)
    I = np.array([[x @ x, x @ y], [x @ y, y @ y]])
    II = np.array([[xx @ n, xy @ n], [xy @ n, yy @ n]])
    return n, I, II, x, y


def fair_patches(
    points, patches_u, patches_v, degree=5, fairness=1e-4, continuity=2, fix_boundary=False, normals_u=None
):
    """Fit a grid of Bezier patches to a point grid; neighbouring patches meet with C0..C3 continuity.

    points[i][j] covers the whole surface on a uniform parameter grid. The bending energy is minimised under the
    continuity equations, so the joins are exact and not a penalty.
    """
    X = np.array([[vector(p, 3, "point") for p in r] for r in points])
    require(X.ndim == 3, "Point grid")
    m, n = integer(patches_u, "patches", 1, 12), integer(patches_v, "patches", 1, 12)
    p = integer(degree, "degree", 3, 9)
    c = integer(continuity, "continuity", 0, 3)
    lam = number(fairness, "fairness", 0, 1e6)
    require(p >= 2 * c + 1 or max(m, n) == 1, "Degree must be at least twice the continuity plus one")

    def axis(k, count):
        """1D: basis at samples, third-derivative energy, continuity rows"""
        N = k * (p + 1)
        t = np.linspace(0, k, count)
        B = np.zeros((count, N))
        for r, x in enumerate(t):
            i = min(int(x), k - 1)
            B[r, i * (p + 1) : (i + 1) * (p + 1)] = _bern(p, x - i)
        g, w = np.polynomial.legendre.leggauss(p + 1)
        E = np.zeros((N, N))
        I = np.eye(p + 1)
        D = _d(I, 0, min(3, p))
        for x, q in zip((g + 1) / 2, w / 2):
            z = _bern(D.shape[0] - 1, x) @ D
            for i in range(k):
                E[i * (p + 1) : (i + 1) * (p + 1), i * (p + 1) : (i + 1) * (p + 1)] += q * np.outer(z, z)
        C = []
        for i in range(k - 1):
            for o in range(c + 1):
                D = _d(I, 0, o)
                r = np.zeros(N)
                r[i * (p + 1) : (i + 1) * (p + 1)] = D[-1]
                r[(i + 1) * (p + 1) : (i + 2) * (p + 1)] = -D[0]
                C.append(r)
        # null space basis: every coefficient vector in it satisfies the joins exactly
        Z = np.linalg.svd(np.array(C))[2][len(C) :].T if C else np.eye(N)
        M = np.array(
            [
                [1 / (2 * p + 1) * math.comb(p, i) * math.comb(p, j) / math.comb(2 * p, i + j) for j in range(p + 1)]
                for i in range(p + 1)
            ]
        )
        G = np.kron(np.eye(k), M)
        return B @ Z, Z.T @ E @ Z, Z.T @ G @ Z, Z

    Bu, Eu, Gu, Zu = axis(m, X.shape[0])
    Bv, Ev, Gv, Zv = axis(n, X.shape[1])
    require(X.shape[0] * X.shape[1] >= 4 and Bu.shape[1] * Bv.shape[1] <= 3000, "Surface size")
    A = np.kron(Bu.T @ Bu, Bv.T @ Bv)
    S = np.kron(Eu, Gv) + np.kron(Gu, Ev)
    s = lam * np.trace(A) / np.trace(S)
    K = A + s * S + 1e-12 * np.trace(A) / len(A) * np.eye(len(A))
    rhs = np.einsum("ia,jb,ijk->abk", Bu, Bv, X).reshape(-1, 3)
    if fix_boundary:
        e = np.zeros((X.shape[0], X.shape[1]), bool)
        e[[0, -1]] = True
        e[:, [0, -1]] = True
        C = np.einsum("ia,jb->ijab", Bu, Bv)[e].reshape(e.sum(), -1)
        U, sv, Vt = np.linalg.svd(C, full_matrices=False)
        r = sv > 1e-10 * sv[0]
        C = Vt[r]
        d = (U[:, r].T @ X[e]) / sv[r][:, None]
        k = len(C)
        Q = np.block([[K, C.T], [C, np.zeros((k, k))]])
        y = np.linalg.solve(Q, np.vstack([rhs, d]))[: len(K)]
    else:
        y = np.linalg.solve(K, rhs)
    W = np.einsum("ia,abk,jb->ijk", Zu, y.reshape(Bu.shape[1], Bv.shape[1], 3), Zv)
    P = W.reshape(m, p + 1, n, p + 1, 3).transpose(0, 2, 1, 3, 4)
    fit = np.einsum("ia,abk,jb->ijk", Bu, y.reshape(Bu.shape[1], Bv.shape[1], 3), Bv)
    err = np.linalg.norm(fit - X, axis=2)
    return {
        "patches": P,
        "max_deviation_mm": float(err.max()),
        "rms_deviation_mm": float(np.sqrt((err**2).mean())),
        "bending_energy": float(np.einsum("ak,ab,bk->", y, S, y)),
        **inspect_joins(P),
    }


def inspect_joins(patches, samples=9):
    """Gap, normal angle and curvature jump across all joins, measured on the patches themselves."""
    P = np.asarray(patches, float)
    m, n = P.shape[:2]
    g = a = k = 0.0
    scale = 0.0

    def cross_curv(Q, u, v, side):
        N, I, II, x, y = _shape(Q, u, v)
        along = y if side == "u" else x
        t = np.cross(N, along)
        t /= np.linalg.norm(t)
        c = np.linalg.solve(I, np.array([t @ x, t @ y]))
        e = np.linalg.eigvals(np.linalg.solve(I, II)).real
        return N, float(c @ II @ c), float(e.sum() / 2)

    for i in range(m):
        for j in range(n):
            for s in np.linspace(0, 1, samples):
                for ok, (q, w), A, B, d in (
                    (i + 1 < m, (i + 1, j), (1.0, s), (0.0, s), "u"),
                    (j + 1 < n, (i, j + 1), (s, 1.0), (s, 0.0), "v"),
                ):
                    if ok:
                        x, y = P[i, j], P[q, w]
                        g = max(g, float(np.linalg.norm(_eval(x, *A) - _eval(y, *B))))
                        N, c, h = cross_curv(x, *A, d)
                        M, e, f = cross_curv(y, *B, d)
                        a = max(a, math.degrees(2 * math.asin(min(1, float(np.linalg.norm(N - M)) / 2))))
                        k = max(k, abs(c - e), abs(h - f))
                        scale = max(scale, abs(c), abs(e))
    return {
        "join_gap_mm": g,
        "join_angle_deg": a,
        "join_curvature_jump_per_mm": k,
        "largest_join_curvature_per_mm": scale,
        "curvature_continuous": g < 1e-6 and a < 1e-4 and k <= 1e-6 + 1e-6 * scale,
    }


def surface_quality(patches, light_direction=(0, 1, 0), view_direction=(0, 0, 1), lines=8, samples=13):
    """Curvature combs along iso lines, highlight-line kinks, and curvature sign changes for fairness review."""
    P = np.asarray(patches, float)
    m, n = P.shape[:2]
    S = integer(samples, "samples", 5, 60)
    L = np.array(vector(light_direction, 3, "light", -1, 1))
    L /= np.linalg.norm(L)
    combs = []
    kink = 0.0
    turns = 0
    for j in range(n):
        for v in (0.0, 0.5):
            row = []
            for i in range(m):
                for u in np.linspace(0, 1, S):
                    N, I, II, x, y = _shape(P[i, j], u, v)
                    A = np.linalg.solve(I, II)
                    row.append(
                        (_eval(P[i, j], u, v), N, float(II[0, 0] / I[0, 0]), float(-(A[0, 0] * x + A[1, 0] * y) @ L))
                    )
            c = np.array([r[2] for r in row])
            big = np.abs(c).max() + 1e-15
            sg = np.sign(np.where(np.abs(c) < 1e-4 * big, 0, c))
            sg = sg[sg != 0]
            turns = max(turns, int((np.diff(sg) != 0).sum()))
            w = np.array([r[3] for r in row]).reshape(m, S)
            if m > 1:
                kink = max(
                    kink,
                    float(np.abs(w[1:, 0] - w[:-1, -1]).max() / (np.abs(w).max() + 1e-12))
                    if np.abs(w).max() > 1e-9
                    else 0,
                )
            combs.append(
                {
                    "v": j + v,
                    "points": np.array([r[0] for r in row]),
                    "normal_curvature": c,
                    "comb_ends": np.array(
                        [r[0] + r[1] * r[2] / big * 0.2 * np.linalg.norm(np.ptp(P.reshape(-1, 3), axis=0)) for r in row]
                    ),
                }
            )
    max(
        abs(_shape(P[i, j], u, v)[2]).max()
        for i in range(m)
        for j in range(n)
        for u in (0, 0.5, 1)
        for v in (0, 0.5, 1)
    )
    return {
        "combs": combs,
        "curvature_sign_changes": turns,
        "highlight_kink_ratio": kink,
        "smooth_highlights": kink < 1e-3,
        "scope": "visual class-A approval stays with the surface designer",
    }
