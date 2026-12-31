"""Linear algebra for large coupled tangents.

Sparse LU with symmetric ordering and iterative refinement for frame/shell
systems; smoothed-aggregation multigrid with rigid-body modes for large solids.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, gmres, splu

from kernels.structures.schema import ModelError, require


def solve_direct(A: sparse.spmatrix, b: np.ndarray, info: dict | None = None) -> np.ndarray:
    """Scaled LU; retries with full pivoting before reporting singularity."""
    A = A.tocsc()
    d = np.sqrt(np.maximum(np.asarray(abs(A).max(axis=0).toarray()).ravel(), 1e-300))
    S = sparse.diags(1 / d)
    B = (S @ A @ S).tocsc()
    y = b / d
    bn = np.linalg.norm(y)
    if bn == 0:
        return np.zeros_like(b)
    best, err = None, np.inf
    for opts in (
        {"permc_spec": "MMD_AT_PLUS_A", "diag_pivot_thresh": 1e-3, "options": {"SymmetricMode": True}},
        {"permc_spec": "COLAMD", "diag_pivot_thresh": 1.0},
    ):
        try:
            lu = splu(B, **opts)
        except RuntimeError:
            continue
        x = lu.solve(y)
        for _ in range(4):
            r = y - B @ x
            e = np.linalg.norm(r) / bn
            if not np.isfinite(e):
                break
            if e < err:
                best, err = x.copy(), e
            if e < 1e-12:
                break
            x = x + lu.solve(r)
        if info is not None and err < 1e-6:
            info["negative_pivots"] = int(np.sum(lu.U.diagonal() < 0)) if np.array_equal(lu.perm_r, lu.perm_c) else None
        if err < 1e-8:
            break
    if best is None or err > 1e-4:
        raise ModelError("Singular tangent: mechanism, limit point or missing restraint")
    return best / d


def _aggregate(G: sparse.csr_matrix, skip: np.ndarray) -> np.ndarray:
    """Greedy node aggregation over the strength graph."""
    n = G.shape[0]
    agg = np.full(n, -1)
    agg[skip] = -2
    ptr, idx = G.indptr.tolist(), G.indices.tolist()
    a = agg.tolist()
    c = 0
    for i in range(n):
        if a[i] != -1:
            continue
        nb = idx[ptr[i] : ptr[i + 1]]
        if any(a[j] >= 0 for j in nb):
            continue
        a[i] = c
        for j in nb:
            if a[j] == -1:
                a[j] = c
        c += 1
    first = list(a)
    for i in range(n):
        if a[i] == -1:
            for j in idx[ptr[i] : ptr[i + 1]]:
                if first[j] >= 0:
                    a[i] = first[j]
                    break
            else:
                a[i] = c
                c += 1
    return np.array(a)


class Multigrid:
    """Smoothed aggregation with near-kernel ``B`` and Chebyshev smoothing."""

    def __init__(self, A: sparse.spmatrix, B: np.ndarray, block: int, coarse: int = 1500) -> None:
        self.levels = []
        A = A.tocsr()
        while A.shape[0] > coarse and len(self.levels) < 8:
            n = A.shape[0] // block
            bsr = A.tobsr((block, block))
            nrm = np.sqrt(np.sum(bsr.data**2, axis=(1, 2)))
            row = np.repeat(np.arange(n), np.diff(bsr.indptr))
            diag = np.zeros(n)
            on = row == bsr.indices
            diag[row[on]] = nrm[on]
            strong = nrm > 0.02 * np.sqrt(diag[row] * diag[bsr.indices])
            G = sparse.csr_matrix((np.ones(strong.sum()), (row[strong], bsr.indices[strong])), shape=(n, n))
            nodeB = B.reshape(n, -1)
            agg = _aggregate(G, ~np.any(nodeB != 0, axis=1))
            nc = int(agg.max()) + 1
            k = B.shape[1]
            keep = agg >= 0
            nodes = np.flatnonzero(keep)
            order = nodes[np.argsort(agg[nodes], kind="stable")]
            cnt = np.bincount(agg[order], minlength=nc)
            pos = np.arange(len(order)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            pad = np.zeros((nc, max(int(cnt.max()), -(-k // block)), block, k))
            pad[agg[order], pos] = B.reshape(n, block, k)[order]
            Q, R = np.linalg.qr(pad.reshape(nc, -1, k))
            rd = np.abs(np.einsum("nii->ni", R))
            good = rd > 1e-9 * rd.max(axis=1, keepdims=True)
            Q = Q * good[:, None, :]
            R = R * good[:, :, None]
            data = Q.reshape(nc, -1, block, k)[agg[order], pos]
            r = (block * order[:, None, None] + np.arange(block)[None, :, None]) * np.ones((1, 1, k), int)
            c = (k * agg[order][:, None, None] + np.arange(k)[None, None, :]) * np.ones((1, block, 1), int)
            T = sparse.csr_matrix((data.ravel(), (r.ravel(), c.ravel())), shape=(A.shape[0], k * nc))
            T.eliminate_zeros()
            Di = 1 / np.maximum(np.abs(A.diagonal()), 1e-300)
            rho = self._radius(A, Di)
            P = (T - sparse.diags(4 / (3 * rho) * Di) @ (A @ T)).tocsr()
            Ac = (P.T @ A @ P).tocsr()
            z = np.abs(Ac.diagonal())
            Ac = (Ac + sparse.diags(np.where(z <= 1e-12 * z.max(), z.max(), 0.0))).tocsr()
            self.levels.append((A, P, P.T.tocsr(), Di, 1.1 * rho))
            if Ac.shape[0] > 0.7 * A.shape[0]:
                A = Ac
                break
            A, B, block = Ac, R.reshape(-1, k), k
        self.n = [lv[0].shape[0] for lv in self.levels] + [A.shape[0]]
        self.coarse = splu(A.tocsc())

    @staticmethod
    def _radius(A: sparse.csr_matrix, Di: np.ndarray) -> float:
        v = np.random.default_rng(0).normal(size=A.shape[0])
        lam = 1.0
        for _ in range(15):
            v /= np.linalg.norm(v)
            w = Di * (A @ v)
            lam = np.linalg.norm(w)
            v = w
        return float(lam)

    def _smooth(self, lv: tuple, b: np.ndarray, x: np.ndarray | None) -> np.ndarray:
        A, _, _, Di, hi = lv
        lo = hi / 8
        th, de = (hi + lo) / 2, (hi - lo) / 2
        r = b if x is None else b - A @ x
        p = Di * r / th
        x = p.copy() if x is None else x + p
        rho = de / th
        for _ in range(2):
            r = b - A @ x
            new = 1 / (2 * th / de - rho)
            p = new * rho * p + 2 * new / de * Di * r
            x = x + p
            rho = new
        return x

    def cycle(self, b: np.ndarray, i: int = 0) -> np.ndarray:
        """One symmetric V-cycle."""
        if i == len(self.levels):
            return self.coarse.solve(b)
        lv = self.levels[i]
        x = self._smooth(lv, b, None)
        x = x + lv[1] @ self.cycle(lv[2] @ (b - lv[0] @ x), i + 1)
        return self._smooth(lv, b, x)


def solve_multigrid(
    A: sparse.csr_matrix,
    b: np.ndarray,
    B: np.ndarray,
    block: int,
    tol: float,
    info: dict,
    old: Multigrid | None = None,
) -> tuple:
    """Multigrid-CG, switching to GMRES if the tangent is not positive definite."""
    bn = np.linalg.norm(b)
    if bn == 0:
        return np.zeros_like(b), old
    for fresh in (False, True):
        if fresh or old is None:
            old = Multigrid(A, B, block)
            info["multigrid_levels"] = old.n
            info["multigrid_setups"] = info.get("multigrid_setups", 0) + 1
            fresh = True
        x = np.zeros_like(b)
        r = b.copy()
        z = old.cycle(r)
        p = z.copy()
        rz = r @ z
        for it in range(1, 151 if fresh else 60):
            Ap = A @ p
            curv = p @ Ap
            if curv <= 0 or rz <= 0:
                break
            al = rz / curv
            x += al * p
            r -= al * Ap
            if np.linalg.norm(r) < tol * bn:
                info["krylov_iterations"] = info.get("krylov_iterations", 0) + it
                return x, old
            z = old.cycle(r)
            new = r @ z
            p = z + new / rz * p
            rz = new
        if fresh:
            break
    M = LinearOperator(A.shape, matvec=old.cycle)
    x, code = gmres(A, b, M=M, rtol=tol, atol=0.0, restart=60, maxiter=8)
    info["gmres_fallbacks"] = info.get("gmres_fallbacks", 0) + 1
    require(code == 0 or np.linalg.norm(A @ x - b) < 1e-2 * bn, "Iterative linear solver did not converge")
    return x, old
