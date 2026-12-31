"""Numerical research solvers: geometric multigrid preconditioner, deterministic
parallel sparse assembly and selectable high precision small-system solve."""

import typing as _sl_typing

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, splu, LinearOperator
from concurrent.futures import ThreadPoolExecutor
from kernels.structures.schema import require, num, integer, vector
from kernels.structures.engine import plain


def poisson_multigrid(level: "int" = 6, cycles: "int" = 20, tolerance: "float | int" = 1e-8) -> "_sl_typing.Any":
    """Nested 2^level-1 square grid with full weighting and bilinear prolongation.
    Symmetric V-cycle as preconditioner to CG; homogeneous Dirichlet."""
    lev = integer(level, "grid level", 2, 9)
    it = integer(cycles, "cycles", 1, 1000)
    tol = num(tolerance, "tolerance", 1e-12, 1e-4)
    n = 2**lev - 1

    def grid(k: "_sl_typing.Any") -> "_sl_typing.Any":
        h = 1 / (k + 1)
        T = sparse.diags([-np.ones(k - 1), 2 * np.ones(k), -np.ones(k - 1)], [-1, 0, 1], format="csr") / h**2
        return sparse.kron(T, sparse.eye(k)) + sparse.kron(sparse.eye(k), T)

    A = grid(n).tocsr()
    levels = []

    def prolong(k: "_sl_typing.Any") -> "_sl_typing.Any":
        # coarse grid interior j corresponds to fine index 2j; boundary omitted.
        rows = []
        cols = []
        vals = []
        m = (k - 1) // 2
        for i in range(1, k + 1):
            if i % 2 == 0:
                rows.append(i - 1)
                cols.append(i // 2 - 1)
                vals.append(1.0)
            else:
                for j in ((i - 1) // 2, (i + 1) // 2):
                    if 1 <= j <= m:
                        rows.append(i - 1)
                        cols.append(j - 1)
                        vals.append(0.5)
        P = sparse.csr_matrix((vals, (rows, cols)), shape=(k, m))
        return sparse.kron(P, P, format="csr")

    cur = A
    k = n
    while k > 3:
        P = prolong(k)
        levels.append((cur, P, 1 / cur.diagonal()))
        cur = (P.T @ cur @ P).tocsr()
        k = (k - 1) // 2
    coarse = splu(cur.tocsc())

    def V(i: "_sl_typing.Any", r: "_sl_typing.Any") -> "_sl_typing.Any":
        if i == len(levels):
            return coarse.solve(r)
        K, P, d = levels[i]
        u = np.zeros(len(r))
        for _ in range(2):
            u += 0.65 * d * (r - K @ u)
        u += P @ V(i + 1, P.T @ (r - K @ u))
        for _ in range(2):
            u += 0.65 * d * (r - K @ u)
        return u

    X = np.arange(1, n + 1) / (n + 1)
    u0 = np.sin(np.pi * X[:, None]) * np.sin(np.pi * X[None, :])
    b = (2 * np.pi**2 * u0).ravel()
    res = []
    pre = LinearOperator(A.shape, matvec=lambda r: V(0, r))
    u, info = cg(
        A,
        b,
        M=pre,
        rtol=tol,
        atol=0,
        maxiter=it,
        callback=lambda x: res.append(np.linalg.norm(A @ x - b) / np.linalg.norm(b)),
    )
    require(info == 0, "Multigrid-preconditioned CG did not converge")
    return plain(
        {
            "grid_interior": n,
            "iterations": len(res),
            "residuals": res,
            "relative_discrete_solution_error": np.linalg.norm(u - u0.ravel()) / np.linalg.norm(u0),
            "solution": u.reshape(n, n),
            "scope": "Geometric Galerkin multigrid for uniform square Poisson grid; not general AMG or structural stiffness preconditioner",
        }
    )


def parallel_frame_assembly(model: "_sl_typing.Any", workers: "int" = 4) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    from kernels.structures.advanced_frame import extended_model, make_element
    from kernels.structures.reference_frame3d import Frame3D
    from kernels.structures.sparse_core import Assembler
    import time

    m = extended_model(model)
    nw = integer(workers, "workers", 1, 16)
    nd = {n["id"]: i for i, n in enumerate(m["nodes"])}
    X = np.array([n["xyz"] for n in m["nodes"]])
    mats = {r["id"]: r for r in m["materials"]}
    secs = {r["id"]: r for r in m["sections"]}

    def compute(b: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        kernel = Frame3D()
        # Local kernel uses only two endpoints, mapped back to global DOFs.
        for p in (X[nd[b["i"]]], X[nd[b["j"]]]):
            kernel.node(*p)
        e = make_element(b, {b["i"]: 0, b["j"]: 1}, X, mats, secs, kernel)
        a, c = nd[b["i"]], nd[b["j"]]
        D = np.r_[np.arange(6 * a, 6 * a + 6), np.arange(6 * c, 6 * c + 6)]
        return D, e.T.T @ e.condensed @ e.T

    def assemble(rows: "_sl_typing.Any") -> "_sl_typing.Any":
        A = Assembler(6 * len(nd))
        for D, K in rows:
            A.add(D, K)
        return A.matrix()

    start = time.perf_counter()
    serial = assemble(map(compute, m["members"]))
    st = time.perf_counter() - start
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=nw) as pool:
        parallel = assemble(pool.map(compute, m["members"]))
    pt = time.perf_counter() - start
    diff = parallel - serial
    err = np.max(abs(diff.data)) if diff.nnz else 0.0
    require(err == 0, "Deterministic assembly mismatch")
    return {
        "nodes": len(nd),
        "members": len(m["members"]),
        "workers": nw,
        "serial_seconds": st,
        "parallel_seconds": pt,
        "matrix_nonzeros": serial.nnz,
        "maximum_absolute_difference": float(err),
        "scope": "Deterministic thread-pool element computation, ordered sparse reduction; timing not hardware-independent",
    }


def precision_solve(
    matrix: "_sl_typing.Any", rhs: "_sl_typing.Any", digits: "int" = 60
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    import mpmath as mp

    n = len(matrix)
    require(1 <= n <= 60, "Precision matrix bound")
    A = np.array([vector(r, n, "matrix", -1e15, 1e15) for r in matrix])
    b = np.array(vector(rhs, n, "rhs", -1e15, 1e15))
    d = integer(digits, "precision digits", 20, 150)
    x = np.linalg.solve(A, b)
    with mp.workdps(d):
        M = mp.matrix([[mp.mpf(str(v)) for v in row] for row in matrix])
        B = mp.matrix([mp.mpf(str(v)) for v in rhs])
        y = mp.lu_solve(M, B)
        res = M * y - B
        return {
            "double_solution": x.tolist(),
            "high_precision_solution_decimal": [mp.nstr(v, d) for v in y],
            "double_residual": float(np.linalg.norm(A @ x - b)),
            "high_precision_residual": mp.nstr(mp.norm(res), d),
            "condition_estimate_double": float(np.linalg.cond(A)),
            "scope": "Small dense system with caller-supplied decimal inputs, mpmath arbitrary precision versus NumPy double; no sparse arbitrary precision",
        }
