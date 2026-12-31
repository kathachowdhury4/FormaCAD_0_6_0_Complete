"""Algebraic smoothed-aggregation V-cycle preconditioning for SPD sparse frames.
No geometric mesh assumptions. Galerkin coarse operators and symmetric Jacobi."""

import typing as _sl_typing

import numpy as np
from scipy import sparse, linalg
from scipy.sparse import linalg as sl
from kernels.structures.sparse_plus import frame_matrices
from kernels.structures.sparse_core import SparseSystem
from kernels.structures.schema import require, integer, num
from kernels.structures.engine import plain


class AMG:
    def __init__(self, A: "_sl_typing.Any", coarse_size: "int | float" = 40, max_levels: "int | float" = 12) -> "None":
        self.levels = []
        A = A.tocsr()
        for _ in range(max_levels):
            n = A.shape[0]
            d = A.diagonal()
            require(np.all(d > 0), "AMG nonpositive diagonal")
            if n <= coarse_size:
                break
            # Greedy aggregation over strongest normalized off-diagonal coupling.
            agg = np.full(n, -1, int)
            count = 0
            for i in range(n):
                if agg[i] >= 0:
                    continue
                js = A.indices[A.indptr[i] : A.indptr[i + 1]]
                vs = A.data[A.indptr[i] : A.indptr[i + 1]]
                ok = (js != i) & (agg[js] < 0)
                agg[i] = count
                if np.any(ok):
                    jj = js[ok]
                    j = jj[np.argmax(abs(vs[ok]) / np.sqrt(d[jj] * d[i]))]
                    agg[j] = count
                count += 1
            if count >= 0.9 * n:
                break
            T = sparse.csr_matrix((np.ones(n), (np.arange(n), agg)), shape=(n, count))
            inv = sparse.diags(1 / d)
            # Gershgorin bound for scaled Jacobi is safe even with mixed stiffness units.
            upper = float(np.max(np.asarray(abs(inv @ A).sum(axis=1)).ravel()))
            omega = 0.75 / upper
            P = T - omega * (inv @ A @ T)
            C = (P.T @ A @ P).tocsr()
            C = (C + C.T) * 0.5
            C.eliminate_zeros()
            self.levels.append((A, P, omega / d))
            A = C
        require(A.shape[0] <= 500, "AMG coarsening stalled before coarse solve budget")
        self.coarse = linalg.cho_factor(A.toarray(), check_finite=True)

    def cycle(self, b: "_sl_typing.Any", i: "int | float" = 0) -> "_sl_typing.Any":
        if i == len(self.levels):
            return linalg.cho_solve(self.coarse, b)
        A, P, d = self.levels[i]
        x = d * b
        x += P @ self.cycle(P.T @ (b - A @ x), i + 1)
        x += d * (b - A @ x)
        return x

    def shape(self) -> "_sl_typing.Any":
        return [a.shape[0] for a, _, _ in self.levels] + [self.coarse[0].shape[0]]


def amg_frame(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    tolerance: "float | int" = 1e-8,
    coarse_size: "int" = 30,
    max_iterations: "int" = 1500,
) -> "_sl_typing.Any":
    m, K, M, free, _ = frame_matrices(model)
    nd = {n["id"]: i for i, n in enumerate(m["nodes"])}
    c = next((r for r in m["cases"] if r["id"] == case), None)
    require(c is not None, "Unknown case")
    require(
        not any(c["gravity"]) and not any(c[k] for k in ("uniform", "line", "point", "thermal", "settlement")),
        "AMG integration currently uses nodal-only case",
    )
    tol = num(tolerance, "relative tolerance", 1e-11, 1e-4)
    coarse = integer(coarse_size, "coarse size", 8, 100)
    maxit = integer(max_iterations, "iterations", 10, 10000)
    F = np.zeros(K.shape[0])
    for r in c["nodal"]:
        F[6 * nd[r["node"]] : 6 * nd[r["node"]] + 6] += r["f"]
    A = K[free, :][:, free].tocsr()
    require(np.all(A.diagonal() > 0), "Nonpositive free stiffness")
    D = 1 / np.sqrt(A.diagonal())
    S = sparse.diags(D)
    As = (S @ A @ S).tocsr()
    # Independent sparse direct solver establishes stable reference and compares solution.
    fixed = np.setdiff1d(np.arange(K.shape[0]), free)
    reference = SparseSystem(K, fixed)
    u0, _, _ = reference.solve(F)
    pre = AMG(As, coarse)
    P = sl.LinearOperator(As.shape, matvec=pre.cycle, dtype=float)
    hist = []
    rhs = D * F[free]
    x, info = sl.cg(
        As,
        rhs,
        M=P,
        rtol=tol,
        atol=0,
        maxiter=maxit,
        callback=lambda x: hist.append(np.linalg.norm(As @ x - rhs) / max(1e-30, np.linalg.norm(rhs))),
    )
    u = np.zeros_like(F)
    u[free] = D * x
    res = np.linalg.norm((K @ u - F)[free]) / max(1, np.linalg.norm(F[free]))
    return plain(
        {
            "node_ids": list(nd),
            "displacements": u.reshape(-1, 6),
            "coarse_levels": pre.shape(),
            "iterations": len(hist),
            "scaled_residual_history": hist,
            "relative_equilibrium": res,
            "relative_direct_difference": np.linalg.norm(u - u0) / max(1e-20, np.linalg.norm(u0)),
            "converged": bool(info == 0 and res < max(1e-7, 10 * tol)),
            "scope": "Smoothed-aggregation AMG-preconditioned CG on elastic frame, nodal case; independent direct reference, not a general certified solver.",
        }
    )
