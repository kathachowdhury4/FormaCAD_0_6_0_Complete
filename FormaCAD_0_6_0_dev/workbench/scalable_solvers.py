"""Large linear systems: algebraic multigrid, checkpoint/restart, worker threads and optional GPU."""

from __future__ import annotations
import hashlib, os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from .core import require, InputError


class Threads:
    """CSR product over row blocks; SciPy releases the interpreter lock inside the product."""

    def __init__(self, A, workers):
        self.w = max(1, workers)
        n = A.shape[0]
        cut = np.searchsorted(A.indptr, np.linspace(0, A.nnz, self.w + 1)).clip(0, n)
        cut[0], cut[-1] = 0, n
        self.B = [A[a:b] for a, b in zip(cut, cut[1:]) if b > a]
        self.A = A
        self.ex = ThreadPoolExecutor(self.w) if self.w > 1 and A.nnz > 2_000_000 else None

    def __call__(self, x):
        return self.A @ x if self.ex is None else np.concatenate(list(self.ex.map(lambda b: b @ x, self.B)))


class AMG:
    """Smoothed aggregation; B holds the near null space (constants or rigid body modes)."""

    def __init__(self, A, B=None, block=1, coarse=600, theta=0.02, max_levels=12):
        A = A.tocsr()
        B = np.ones((A.shape[0], 1)) if B is None else np.asarray(B, float)
        self.L = []
        b = block
        while A.shape[0] > coarse and len(self.L) < max_levels:
            n = A.shape[0] // b
            S = A.tocoo()
            G = sp.csr_matrix((S.data**2, (S.row // b, S.col // b)), (n, n))
            d = np.sqrt(G.diagonal())
            C = G.tocoo()
            k = (C.row != C.col) & (C.data > theta**2 * d[C.row] * d[C.col])
            G = sp.csr_matrix((np.ones(k.sum()), (C.row[k], C.col[k])), (n, n))
            agg = self._aggregate(G)
            m = agg.max() + 1
            if m >= n * 0.8:
                break
            q = B.shape[1]
            order = np.argsort(agg, kind="stable")
            st = np.searchsorted(agg[order], np.arange(m + 1))
            I = []
            J = []
            V = []
            Bc = np.zeros((m * q, q))
            for a in range(m):
                r = (order[st[a] : st[a + 1]][:, None] * b + np.arange(b)).ravel()
                Q, R = np.linalg.qr(B[r], mode="complete") if len(r) < q else np.linalg.qr(B[r])
                Q = Q[:, :q]
                z = np.zeros((q, q))
                z[: min(len(R), q)] = R[:q]
                Bc[a * q : a * q + q] = z
                I.append(np.repeat(r, Q.shape[1]))
                J.append(np.tile(a * q + np.arange(Q.shape[1]), len(r)))
                V.append(Q.ravel())
            T = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (A.shape[0], m * q))
            D = 1 / A.diagonal()
            x = np.random.default_rng(0).random(A.shape[0])
            lam = 1.0
            for _ in range(12):
                x = D * (A @ x)
                lam = np.linalg.norm(x)
                x /= lam
            lam *= 1.1
            P = (T - sp.diags(4 / 3 / lam * D) @ (A @ T)).tocsr()
            Ac = (P.T @ A @ P).tocsr()
            dg = Ac.diagonal()
            z = dg <= 1e-12 * dg.max()
            if z.any():
                Ac = Ac + sp.diags(z * dg.max())
            self.L.append((A, P, P.T.tocsr(), D, lam))
            A, B, b = Ac, Bc, q
        self.lu = splu(A.tocsc())
        self.sizes = [l[0].shape[0] for l in self.L] + [A.shape[0]]
        self.complexity = (sum(l[0].nnz for l in self.L) + A.nnz) / (self.L[0][0].nnz if self.L else A.nnz)

    @staticmethod
    def _aggregate(G):
        n = G.shape[0]
        agg = -np.ones(n, int)
        p, i = G.indptr, G.indices
        m = 0
        for k in range(n):
            q = i[p[k] : p[k + 1]]
            if agg[k] < 0 and (agg[q] < 0).all():
                agg[k] = m
                agg[q] = m
                m += 1
        old = agg.copy()
        for k in np.where(agg < 0)[0]:
            q = i[p[k] : p[k + 1]]
            q = q[old[q] >= 0]
            if len(q):
                agg[k] = old[q[0]]
        for k in np.where(agg < 0)[0]:
            if agg[k] < 0:
                q = i[p[k] : p[k + 1]]
                q = q[agg[q] < 0]
                agg[k] = m
                agg[q] = m
                m += 1
        return agg

    def _smooth(self, A, D, lam, x, r):
        """Chebyshev polynomial of degree two on [lam/8, lam]"""
        a, c = lam * (1 + 1 / 8) / 2, lam * (1 - 1 / 8) / 2
        z = D * r
        p = z / a
        x = x + p
        r = r - A @ p
        al = 1 / a
        be = 0.5 * (c * al) ** 2
        al = 1 / (a - be / al)
        p = D * r + be * p
        x = x + al * p
        return x, r - A @ (al * p)

    def __call__(self, b):
        st = []
        r = b
        for A, P, R, D, l in self.L:
            x, q = self._smooth(A, D, l, np.zeros_like(r), r)
            st.append((x, r))
            r = R @ q
        x = self.lu.solve(r)
        for (A, P, R, D, l), (y, b_) in zip(self.L[::-1], st[::-1]):
            x = y + P @ x
            x, _ = self._smooth(A, D, l, x, b_ - A @ x)
        return x


def solve_pcg(
    A,
    b,
    tolerance=1e-9,
    max_iterations=5000,
    preconditioner="amg",
    nullspace=None,
    block=1,
    workers=None,
    checkpoint=None,
    checkpoint_every=50,
    stop_after=None,
    device="cpu",
):
    """Conjugate gradients for symmetric positive definite systems. A checkpoint file continues an interrupted run."""
    A = sp.csr_matrix(A)
    b = np.asarray(b, float)
    require(A.shape[0] == A.shape[1] == len(b), "System shape")
    d = A.diagonal()
    require(np.all(d > 0), "Matrix is not positive definite")
    k = sp.csr_matrix(abs(A - A.T))
    require(k.max() <= 1e-8 * d.max() if k.nnz else True, "Matrix is not symmetric")
    t0 = time.perf_counter()
    if device != "cpu":
        return _torch(A, b, tolerance, max_iterations, device)
    if callable(preconditioner):
        M = preconditioner
    else:
        M = AMG(A, nullspace, block) if preconditioner == "amg" else (lambda r: r / d)
    setup = time.perf_counter() - t0
    mul = Threads(A, workers or os.cpu_count() or 1)
    key = hashlib.sha256(A.data.tobytes() + A.indices.tobytes() + b.tobytes()).hexdigest()
    x = np.zeros_like(b)
    r = b.copy()
    p = None
    rz = 0.0
    i = 0
    nb = np.linalg.norm(b)
    if nb == 0:
        return {"x": x, "iterations": 0, "relative_residual": 0.0, "status": "converged"}
    f = Path(checkpoint) if checkpoint else None
    resumed = False
    if f and f.exists():
        q = np.load(f, allow_pickle=False)
        require(str(q["key"]) == key, "Checkpoint belongs to another system")
        x, p, rz, i = q["x"], q["p"], float(q["rz"]), int(q["i"])
        r = b - mul(x)
        resumed = True
    while np.linalg.norm(r) > tolerance * nb and i < max_iterations:
        z = M(r)
        n = r @ z
        p = z + (n / rz) * p if p is not None else z
        rz = n
        q = mul(p)
        pq = p @ q
        require(pq > 0, "Matrix is not positive definite")
        a = n / pq
        x = x + a * p
        r = r - a * q
        i += 1
        if i % 50 == 0:
            r = b - mul(x)
        if f and i % checkpoint_every == 0:
            t = f.with_suffix(".tmp.npz")
            np.savez(t, key=key, x=x, p=p, rz=rz, i=i)
            os.replace(t, f)
        if stop_after and i >= stop_after:
            break
    e = float(np.linalg.norm(b - A @ x) / nb)
    return {
        "x": x,
        "status": "converged" if e <= tolerance * 1.01 else "stopped",
        "iterations": i,
        "relative_residual": e,
        "setup_s": setup,
        "solve_s": time.perf_counter() - t0 - setup,
        "resumed": resumed,
        "workers": mul.w,
        "levels": getattr(M, "sizes", None),
        "operator_complexity": getattr(M, "complexity", None),
        "device": "cpu",
    }


def _torch(A, b, tol, it, device):
    """same iteration on a torch device; refused when the device does not exist"""
    try:
        import torch
    except ImportError as exc:
        raise InputError("PyTorch is needed for GPU runs") from exc
    if device.startswith("cuda"):
        require(torch.cuda.is_available(), "No CUDA device on this computer")
    import warnings

    warnings.filterwarnings("ignore", message="Sparse")
    dev = torch.device("cpu" if device == "torch-cpu" else device)
    T = torch.sparse_csr_tensor(
        torch.from_numpy(A.indptr.astype(np.int64)),
        torch.from_numpy(A.indices.astype(np.int64)),
        torch.from_numpy(A.data),
        A.shape,
        device=dev,
        dtype=torch.float64,
    )
    y = torch.from_numpy(b).to(dev)
    D = torch.from_numpy(1 / A.diagonal()).to(dev)
    x = torch.zeros_like(y)
    r = y.clone()
    p = D * r
    rz = r @ p
    n = torch.linalg.norm(y)
    k = 0
    t = time.perf_counter()
    while torch.linalg.norm(r) > tol * n and k < it:
        q = T @ p
        a = rz / (p @ q)
        x += a * p
        r -= a * q
        z = D * r
        m = r @ z
        p = z + m / rz * p
        rz = m
        k += 1
    x = x.cpu().numpy()
    e = float(np.linalg.norm(b - A @ x) / np.linalg.norm(b))
    return {
        "x": x,
        "status": "converged" if e <= tol * 2 else "stopped",
        "iterations": k,
        "relative_residual": e,
        "solve_s": time.perf_counter() - t,
        "device": str(dev),
    }
