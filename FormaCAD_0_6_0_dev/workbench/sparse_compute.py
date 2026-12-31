"""Sparse CPU/GPU conjugate-gradient solve with independent host residual.

GPU execution is optional and explicit; unavailable hardware never masquerades
as GPU execution. Strict symmetric diagonal dominance is a sufficient SPD
screen for this bounded interface.
"""

from __future__ import annotations
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
from .core import require, number, integer, vector, InputError


def sparse_spd(matrix_size, entries, rhs, backend="cpu", rtol=1e-9, max_iterations=2000):
    n = integer(matrix_size, "matrix size", 1, 20000)
    require(isinstance(entries, list) and 1 <= len(entries) <= 500000, "Sparse entry budget")
    require(backend in ("cpu", "gpu"), "Unknown compute backend")
    tol = number(rtol, "relative residual tolerance", 1e-12, 1e-3)
    limit = integer(max_iterations, "iteration limit", 1, 10000)
    require(len(entries) * limit <= 300_000_000, "Sparse iteration budget")
    i = []
    j = []
    v = []
    for t in entries:
        require(isinstance(t, list) and len(t) == 3, "COO triplet")
        i.append(integer(t[0], "row", 0, n - 1))
        j.append(integer(t[1], "column", 0, n - 1))
        v.append(number(t[2], "coefficient", -1e15, 1e15))
    A = coo_matrix((v, (i, j)), shape=(n, n)).tocsr()
    A.sum_duplicates()
    A.eliminate_zeros()
    asymmetry = A - A.T
    require(
        not asymmetry.nnz or np.max(abs(asymmetry.data)) <= 1e-13 * max(1.0, float(np.max(abs(A.data)))),
        "Symmetric matrix required",
    )
    original = A
    A = (A + A.T) * 0.5
    diag = A.diagonal()
    off = np.asarray(abs(A).sum(axis=1)).ravel() - abs(diag)
    require(
        np.all(diag > 0) and np.all(diag - off > 1e-12 * diag), "Positive strictly diagonally dominant matrix required"
    )
    b = np.array(vector(rhs, n, "right hand side", -1e15, 1e15))
    called = [0]

    def callback(_):
        called[0] += 1

    if backend == "cpu":
        x, info = cg(A, b, M=diags(1 / diag), rtol=tol, atol=0, maxiter=limit, callback=callback)
    else:
        try:
            import cupy as cp
            from cupyx.scipy.sparse import csr_matrix as gpu_csr, diags as gpu_diags
            from cupyx.scipy.sparse.linalg import cg as gpu_cg

            require(cp.cuda.runtime.getDeviceCount() > 0, "No CUDA device available")
            gpu_A = gpu_csr(A)
            gpu_b = cp.asarray(b)
            gpu_x, info = gpu_cg(
                gpu_A, gpu_b, M=gpu_diags(cp.asarray(1 / diag)), rtol=tol, atol=0, maxiter=limit, callback=callback
            )
            x = cp.asnumpy(gpu_x)
        except InputError:
            raise
        except Exception as exc:
            raise InputError("Requested GPU backend unavailable or execution failed; no implicit CPU fallback") from exc
    require(np.isfinite(x).all(), "Nonfinite sparse solution")
    residual = float(np.linalg.norm(original @ x - b))
    norm = float(np.linalg.norm(b))
    relative = residual / norm if norm else residual
    return {
        "solution": x,
        "backend_executed": backend,
        "iterations": called[0],
        "solver_info": int(info),
        "nnz": int(A.nnz),
        "relative_residual": relative,
        "converged": int(info) == 0 and relative <= tol * 1.1,
        "scope": "Jacobi-preconditioned CG on strictly diagonally dominant symmetric sparse matrices; GPU requires compatible CuPy/CUDA",
        "release_authorized": False,
    }
