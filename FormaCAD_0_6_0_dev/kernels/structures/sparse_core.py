"""Scaled sparse symmetric stiffness solution with explicit inactive coordinates.
This is a linear research solver, not a certified structural design engine."""

import typing as _sl_typing

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sl
from kernels.structures.schema import require, ModelError


class Assembler:
    def __init__(self, n: "_sl_typing.Any") -> "None":
        self.n = n
        self.rows = []
        self.cols = []
        self.data = []

    def add(self, ids: "_sl_typing.Any", k: "_sl_typing.Any") -> "None":
        ids = np.asarray(ids, dtype=int)
        k = np.asarray(k, float)
        require(k.shape == (len(ids), len(ids)) and np.isfinite(k).all(), "Invalid element matrix")
        self.rows.extend(np.repeat(ids, len(ids)))
        self.cols.extend(np.tile(ids, len(ids)))
        self.data.extend(k.ravel())

    def matrix(self) -> "_sl_typing.Any":
        k = sparse.coo_matrix((self.data, (self.rows, self.cols)), shape=(self.n, self.n)).tocsc()
        k.sum_duplicates()
        k.eliminate_zeros()
        return k


class SparseSystem:
    def __init__(
        self, K: "_sl_typing.Any", fixed: "_sl_typing.Any", allow_inactive: "tuple[_sl_typing.Any, ...]" = ()
    ) -> "None":
        self.K = K.tocsc()
        n = K.shape[0]
        self.fixed = np.array(sorted(set(fixed)), int)
        require(K.shape == (n, n) and np.isfinite(K.data).all(), "Invalid stiffness matrix")
        d = K.diagonal()
        free = np.setdiff1d(np.arange(n), self.fixed)
        self.inactive = free[d[free] == 0]
        require(
            set(self.inactive) <= set(allow_inactive),
            "Unrestrained zero stiffness translational or continuum DOF",
        )
        self.free = np.setdiff1d(free, self.inactive)
        self.Kf = K[self.free, :][:, self.free].tocsc()
        self.d = np.array([])
        self.lu = None
        self.pivot_ratio = 1.0
        if len(self.free):
            diag = self.Kf.diagonal()
            require(np.all(diag > 0), "Negative or zero stiffness diagonal")
            self.d = 1 / np.sqrt(diag)
            D = sparse.diags(self.d)
            A = (D @ self.Kf @ D).tocsc()
            diff = A - A.T
            require(not diff.nnz or np.max(abs(diff.data)) < 1e-10, "Non-symmetric stiffness")
            try:
                self.lu = sl.splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0)
            except RuntimeError as exc:
                raise ModelError("Singular structural stiffness") from exc
            piv = self.lu.U.diagonal()
            require(np.all(piv > 1e-11), "Mechanism or unstable/ill-conditioned sparse stiffness")
            self.pivot_ratio = float(piv.min() / piv.max())

    def solve(self, F: "_sl_typing.Any", prescribed: "_sl_typing.Any" = None) -> "tuple[_sl_typing.Any, ...]":
        F = np.asarray(F, float)
        n = self.K.shape[0]
        require(F.shape == (n,) and np.isfinite(F).all(), "Invalid RHS")
        require(not len(self.inactive) or np.max(abs(F[self.inactive])) < 1e-10, "Load on inactive DOF")
        u = np.zeros(n)
        if prescribed is not None:
            a = np.asarray(prescribed, float)
            require(a.shape == (n,) and np.isfinite(a).all(), "Invalid prescribed displacement")
            require(
                np.all(a[self.free] == 0) and np.all(a[self.inactive] == 0),
                "Prescribed motion must use restrained DOFs",
            )
            u[self.fixed] = a[self.fixed]
        rhs = (F - self.K @ u)[self.free]
        if self.lu is not None:
            u[self.free] = self.d * self.lu.solve(self.d * rhs)
        r = self.K @ u - F
        err = np.linalg.norm(r[self.free]) / max(1.0, np.linalg.norm(rhs))
        require(np.isfinite(u).all() and err < 1e-7, "Sparse free-equilibrium residual exceeds tolerance")
        return (
            u,
            r,
            {
                "method": "scaled sparse symmetric LU",
                "pivot_ratio": self.pivot_ratio,
                "relative_residual": float(err),
                "matrix_nonzeros": int(self.K.nnz),
                "free_dofs": int(len(self.free)),
                "inactive_dofs": int(len(self.inactive)),
            },
        )
