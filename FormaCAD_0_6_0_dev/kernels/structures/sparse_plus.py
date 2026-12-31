"""Sparse modal/buckling and numerical diagnostics. Independent of dense solver
for element assembly and iterative eigensolves. SI frame elements only."""

import typing as _sl_typing

import numpy as np
import time
from scipy import sparse
from scipy.sparse import linalg as sl
from kernels.structures.advanced_frame import extended_model, make_element
from kernels.structures.engine import consistent_mass, Element, plain
from kernels.structures.reference_frame3d import Frame3D
from kernels.structures.sparse_core import Assembler
from kernels.structures.schema import require, integer, index_hash
from kernels.structures.advanced_frame import solve_advanced


def frame_matrices(model: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
    m = extended_model(model)
    require(
        all(b["kind"] == "frame" and not b["release"] for b in m["members"]),
        "Sparse dynamics frame only, no releases",
    )
    N = len(m["nodes"]) * 6
    nd = {a["id"]: i for i, a in enumerate(m["nodes"])}
    X = np.array([n["xyz"] for n in m["nodes"]])
    mt = {a["id"]: a for a in m["materials"]}
    se = {a["id"]: a for a in m["sections"]}
    kernel = Frame3D()
    for n in X:
        kernel.node(*n)
    A = Assembler(N)
    B = Assembler(N)
    es = []
    for b in m["members"]:
        e = make_element(b, nd, X, mt, se, kernel)
        A.add(e.dof, e.T.T @ e.k @ e.T)
        i, j = nd[b["i"]], nd[b["j"]]
        ee = Element(b["id"], i, j, "frame", e.dof, e.L, e.T, e.k, e.mat, e.sec)
        B.add(e.dof, e.T.T @ consistent_mass(ee) @ e.T)
        es.append(e)
    springs = np.array([n["spring"] for n in m["nodes"]]).ravel()
    mass = np.array([[n["mass_kg"]] * 3 + [0] * 3 for n in m["nodes"]]).ravel()
    K = A.matrix() + sparse.diags(springs)
    M = B.matrix() + sparse.diags(mass)
    fix = np.array([6 * i + j for i, n in enumerate(m["nodes"]) for j, f in enumerate(n["fix"]) if f], int)
    f = np.setdiff1d(np.arange(N), fix)
    require(len(f) > 0, "No free DOFs")
    return m, K.tocsc(), M.tocsc(), f, es


def modes(model: "_sl_typing.Any", count: "int" = 6) -> "_sl_typing.Any":
    m, K, M, f, es = frame_matrices(model)
    n = integer(count, "mode count", 1, 50)
    require(len(f) > n, "Mode count must be smaller than free coordinates")
    k = K[f, :][:, f]
    mass = M[f, :][:, f]
    require(np.all(mass.diagonal() > 0), "Positive mass coordinates required")
    d = 1 / np.sqrt(k.diagonal())
    D = sparse.diags(d)
    A = D @ k @ D
    B = D @ mass @ D
    w, V = sl.eigsh(A, k=n, M=B, sigma=0.0, which="LM", v0=np.ones(len(f)), tol=1e-9)
    order = np.argsort(w)
    w = w[order]
    V = V[:, order]
    require(np.all(w > 0), "Nonpositive eigenvalue")
    rows = []
    for j in range(n):
        v = d * V[:, j]
        r = np.linalg.norm(k @ v - w[j] * mass @ v) / max(1e-15, np.linalg.norm(k @ v))
        require(r < 1e-5, "Sparse eigen residual")
        full = np.zeros(K.shape[0])
        full[f] = v
        rows.append(
            {
                "frequency_hz": np.sqrt(w[j]) / (2 * np.pi),
                "relative_residual": r,
                "mass_norm": v @ mass @ v,
                "shape": full.reshape(-1, 6),
            }
        )
    return plain(
        {
            "modes": rows,
            "free_dofs": len(f),
            "stiffness_nonzeros": K.nnz,
            "mass_nonzeros": M.nnz,
            "model_sha256": index_hash(m),
            "scope": "Sparse shift-invert EB frame modes; positive definite mass required",
        }
    )


def buckling(model: "_sl_typing.Any", case: "_sl_typing.Any", count: "int" = 3) -> "_sl_typing.Any":
    m, K, M, f, es = frame_matrices(model)
    r = solve_advanced(m)
    require(case in r["results"], "Unknown reference case")
    n = integer(count, "factors", 1, 20)
    require(len(f) > n, "Too many eigenvalues")
    A = Assembler(K.shape[0])
    recs = r["results"][case]["members"]
    for e, v in zip(es, recs, strict=False):
        ends = v["local_end_actions"]
        t = 0.5 * (ends[6] - ends[0])
        require(abs(ends[6] + ends[0]) <= 1e-7 * max(1, abs(t)), "Nonconstant axial force")
        A.add(e.dof, -e.T.T @ Frame3D._kg(t, e.L) @ e.T)
    Kg = A.matrix()[f, :][:, f]
    k = K[f, :][:, f]
    d = 1 / np.sqrt(k.diagonal())
    D = sparse.diags(d)
    S = D @ k @ D
    G = D @ Kg @ D
    # Largest positive generalized eigenvalues G v = mu K v.
    mu, V = sl.eigsh(G, k=n, M=S, which="LA", tol=1e-9, v0=np.ones(len(f)))
    rows = []
    for j in np.argsort(mu)[::-1]:
        if mu[j] <= 1e-14:
            continue
        v = d * V[:, j]
        factor = 1 / mu[j]
        res = np.linalg.norm(k @ v - factor * Kg @ v) / max(1e-12, np.linalg.norm(k @ v))
        require(res < 1e-5, "Sparse buckling residual")
        full = np.zeros(K.shape[0])
        full[f] = v
        full /= max(np.max(abs(full)), 1e-30)
        rows.append({"factor": factor, "relative_residual": res, "shape": full.reshape(-1, 6)})
    require(rows, "No positive buckling eigenvalues")
    return plain(
        {
            "factors": rows,
            "free_dofs": len(f),
            "geometric_nonzeros": Kg.nnz,
            "scope": "Linearized bifurcation factors, constant reference axial force; not strength",
        }
    )


def diagnostic(model: "_sl_typing.Any", rhs_cases: "_sl_typing.Any" = None) -> "_sl_typing.Any":
    """Sparse FRAME assembly, ordering and direct/CG comparison on scaled free block."""
    m, K, M, f, _ = frame_matrices(model)
    k = K[f, :][:, f]
    diag = k.diagonal()
    require(np.all(diag > 0), "Unrestrained coordinate")
    D = sparse.diags(1 / np.sqrt(diag))
    A = (D @ k @ D).tocsc()
    n = len(f)
    require(n >= 2, "At least 2 free coordinates")
    lo, u = sl.eigsh(A, k=1, which="SA", tol=1e-9, v0=np.ones(n))
    hi = sl.eigsh(A, k=1, which="LA", tol=1e-9, v0=np.ones(n), return_eigenvectors=False)
    v = u[:, 0]
    out = {
        "smallest_eigenvalue": lo[0],
        "largest_eigenvalue": hi[0],
        "scaled_condition": None if lo[0] <= 0 else hi[0] / lo[0],
        "near_null_shape": [
            {"node": m["nodes"][f[j] // 6]["id"], "dof": int(f[j] % 6), "scaled_component": v[j]}
            for j in np.argsort(abs(v))[-min(12, n) :][::-1]
        ],
    }
    if lo[0] < 1e-11 * hi[0]:
        return plain({**out, "status": "mechanism_or_ill_conditioned"})
    ncase = integer(rhs_cases if rhs_cases is not None else 5, "number RHS", 1, 50)
    rng = np.random.default_rng(741)
    B = rng.normal(size=(n, ncase))
    rows = []
    X = None
    for order in ("NATURAL", "COLAMD", "MMD_AT_PLUS_A"):
        t = time.perf_counter()
        lu = sl.splu(A, permc_spec=order, diag_pivot_thresh=0)
        fact = time.perf_counter() - t
        t = time.perf_counter()
        x = lu.solve(B)
        solve = time.perf_counter() - t
        res = np.linalg.norm(A @ x - B) / np.linalg.norm(B)
        require(res < 1e-7, "Sparse solve residual")
        rows.append(
            {
                "ordering": order,
                "factor_seconds": fact,
                "batch_solve_seconds": solve,
                "fill_nnz": lu.L.nnz + lu.U.nnz,
                "residual": res,
            }
        )
        X = x
    # Jacobi on unscaled free stiffness; compare to direct solution in original coordinates
    rhs = np.sqrt(diag) * B[:, 0]
    P = sl.LinearOperator(k.shape, matvec=lambda x: x / diag)
    it = [0]
    u, info = sl.cg(
        k,
        rhs,
        M=P,
        rtol=1e-9,
        atol=0,
        maxiter=max(100, 10 * n),
        callback=lambda x: it.__setitem__(0, it[0] + 1),
    )
    res = np.linalg.norm(k @ u - rhs) / np.linalg.norm(rhs)
    direct = X[:, 0] / np.sqrt(diag)
    require(
        info == 0 and res < 1e-7 and np.linalg.norm(u - direct) < 1e-5 * max(1e-15, np.linalg.norm(direct)),
        "CG convergence mismatch",
    )
    return plain(
        {
            **out,
            "status": "stable",
            "rhs_cases": ncase,
            "orderings": rows,
            "cg": {
                "iterations": it[0],
                "relative_residual": res,
                "relative_direct_difference": np.linalg.norm(u - direct) / np.linalg.norm(direct),
            },
            "scope": "Scaled eigencondition, sparse ordering timings, factor reuse and preconditioned CG on same stiffness; synthetic RHS",
        }
    )


def condense(model: "_sl_typing.Any", retain: "_sl_typing.Any") -> "_sl_typing.Any":
    m, K, M, f, _ = frame_matrices(model)
    require(isinstance(retain, list) and len(retain) > 0, "Retained DOFs needed")
    nd = {a["id"]: i for i, a in enumerate(m["nodes"])}
    R = []
    for q in retain:
        require(q["node"] in nd, "Unknown node")
        R.append(6 * nd[q["node"]] + integer(q["dof"], "dof", 0, 5))
    require(len(R) == len(set(R)) and set(R) <= set(f), "Retain free unique coordinates")
    I = np.setdiff1d(f, R)
    A = K[R, :][:, R].toarray()
    if len(I):
        B = K[I, :][:, R].toarray()
        C = K[I, :][:, I].tocsc()
        W = sl.splu(C).solve(B)
        A -= B.T @ W
    return plain(
        {
            "retained": retain,
            "condensed_K": A,
            "internal_dofs": len(I),
            "scope": "Static Guyan/Schur condensation; no dynamic reduction claim",
        }
    )
