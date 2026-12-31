"""Shared-memory restricted additive Schwarz GMRES preconditioner."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, gmres, LinearOperator
from kernels.structures.schema import require


def domain_step(A: sparse.spmatrix, r: np.ndarray, radius: float, workers: int) -> tuple:
    """Equilibrate globally; parallel overlapping local LU and coarse correction.

    Restricted additive Schwarz with contiguous chunks and one graph layer of
    overlap. Small piecewise-constant coarse solve controls low frequency error.
    """
    A = A.tocsc()
    n = A.shape[0]
    row = np.maximum(np.asarray(abs(A).max(axis=1).toarray()).ravel(), 1e-30)
    Ar = sparse.diags(1 / row) @ A
    col = np.maximum(np.asarray(abs(Ar).max(axis=0).toarray()).ravel(), 1e-30)
    B = (Ar @ sparse.diags(1 / col)).tocsc()
    b = -r / row
    graph = B.tocsr()
    blocks = [x for x in np.array_split(np.arange(n), min(workers, n)) if len(x)]

    def subdomain(core: np.ndarray) -> tuple:
        full = np.unique(np.r_[core, graph[core, :].indices])
        local = B[full, :][:, full].tocsc()
        lu = splu(local)
        return core, full, np.searchsorted(full, core), lu

    # Piecewise coordinate coarse space.
    coarse_cols = []
    coarse_rows = []
    for j, core in enumerate(blocks):
        coarse_rows.extend(core)
        coarse_cols.extend([j] * len(core))
    Z = sparse.coo_matrix((np.ones(len(coarse_rows)), (coarse_rows, coarse_cols)), shape=(n, len(blocks))).tocsc()
    coarse = splu((Z.T @ B @ Z).tocsc())
    iterations = 0

    def count(_: float) -> None:
        nonlocal iterations
        iterations += 1

    with ThreadPoolExecutor(max_workers=workers) as pool:
        domains = list(pool.map(subdomain, blocks))

        def precondition(v: np.ndarray) -> np.ndarray:
            w = Z @ coarse.solve(Z.T @ v)
            residual = v - B @ w

            def local_solve(dom: tuple) -> tuple:
                core, full, idx, lu = dom
                return core, lu.solve(residual[full])[idx]

            for core, q in pool.map(local_solve, domains):
                w[core] += q
            return w

        x, info = gmres(
            B,
            b,
            M=LinearOperator(B.shape, matvec=precondition),
            rtol=1e-9,
            atol=0.0,
            restart=100,
            maxiter=20,
            callback=count,
            callback_type="pr_norm",
        )
    require(
        info == 0 and np.linalg.norm(B @ x - b) <= 1e-7 * max(1e-20, np.linalg.norm(b)),
        "Domain decomposition GMRES did not converge",
    )
    dx = x / col
    norm = np.linalg.norm(dx)
    require(np.isfinite(dx).all(), "Nonfinite domain Krylov direction")
    return dx * min(1.0, radius / max(norm, 1e-30)), f"RAS-GMRES-{workers}-workers", iterations
