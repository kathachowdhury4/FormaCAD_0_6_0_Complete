"""Residual-globalized sparse Newton–Krylov for stiff geometrical networks."""

from __future__ import annotations
import logging
import time
import itertools
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import gmres, spilu, LinearOperator, lsmr
from kernels.structures.sparse_nonlinear import SparseTruss
from kernels.structures.domain_krylov import domain_step
from kernels.structures.schema import items, integer, num, vector, require, ModelError
from kernels.structures.engine import plain

LOG = logging.getLogger(__name__)


def equilibrated_krylov_step(A: sparse.spmatrix, r: np.ndarray, radius: float) -> tuple:
    """Row/column equilibrated Newton direction with ILU-GMRES and LSMR fallback."""
    A = A.tocsc()
    row = np.maximum(np.asarray(abs(A).max(axis=1).toarray()).ravel(), 1e-30)
    Ar = sparse.diags(1 / row) @ A
    col = np.maximum(np.asarray(abs(Ar).max(axis=0).toarray()).ravel(), 1e-30)
    B = (Ar @ sparse.diags(1 / col)).tocsc()
    b = -r / row
    calls = 0

    def count(_: float) -> None:
        nonlocal calls
        calls += 1

    try:
        ilu = spilu(B, drop_tol=1e-3, fill_factor=12)
        x, info = gmres(
            B,
            b,
            M=LinearOperator(B.shape, matvec=ilu.solve),
            rtol=1e-9,
            atol=0.0,
            restart=50,
            maxiter=20,
            callback=count,
            callback_type="pr_norm",
        )
    except RuntimeError:
        info = 1
        x = np.zeros_like(b)
    method = "ILU-GMRES"
    if info or np.linalg.norm(B @ x - b) > 1e-7 * max(1e-20, np.linalg.norm(b)):
        x = lsmr(B, b, damp=1e-8, atol=1e-10, btol=1e-10, maxiter=min(1000, 5 * len(b)))[0]
        method = "damped-LSMR"
    dx = x / col
    require(np.isfinite(dx).all(), "Nonfinite Krylov correction")
    norm = np.linalg.norm(dx)
    if norm > radius:
        dx *= radius / norm
    return dx, method, calls


def nonlinear_krylov_truss(
    project: dict,
    load_factors: list,
    tolerance: float = 1e-7,
    trust_radius: float = 1.0,
    max_iterations: int = 80,
    domain_workers: int = 0,
) -> dict:
    """Trust-region residual reduction with adaptive load continuation."""
    sy = SparseTruss(project)
    free = sy.free
    factors = vector(load_factors, len(items(load_factors, "load factors", 500, 1)), "factor", -1e6, 1e6)
    tol = num(tolerance, "tolerance", 1e-10, 1e-4)
    initial_radius = num(trust_radius, "trust radius", 1e-8, 1e6)
    mi = integer(max_iterations, "iterations", 5, 200)
    workers = integer(domain_workers, "domain workers", 0, 8)
    require(len(sy.EA) * len(factors) <= 2_000_000, "Element step budget")
    u = np.zeros(sy.N)
    last = 0.0
    pending = list(factors)
    history = []
    cuts = 0
    while pending:
        t = pending[0]
        q = u.copy()
        radius = initial_radius
        methods = {}
        linear_calls = 0
        rejected = 0
        scale = max(1.0, np.linalg.norm(t * sy.F[free]))
        ok = False
        for it in range(mi):
            try:
                F, K, _, E = sy.evaluate(q)
                r = (F - t * sy.F)[free]
                norm = np.linalg.norm(r)
                err = norm / scale
                if err <= tol:
                    ok = True
                    break
                A = K[free, :][:, free]
                if workers:
                    try:
                        dx, method, calls = domain_step(A, r, radius, workers)
                    except (RuntimeError, ModelError):
                        dx, method, calls = equilibrated_krylov_step(A, r, radius)
                        method = "domain-fallback-" + method
                else:
                    dx, method, calls = equilibrated_krylov_step(A, r, radius)
                methods[method] = methods.get(method, 0) + 1
                linear_calls += calls
                # Model of residual norm in actual, unscaled equations.
                predicted = norm**2 - np.linalg.norm(r + A @ dx) ** 2
                if predicted <= 0:
                    g = A.T @ r
                    Ag = A @ g
                    dx = -g * min(radius / max(np.linalg.norm(g), 1e-30), float(g @ g) / max(float(Ag @ Ag), 1e-30))
                    predicted = norm**2 - np.linalg.norm(r + A @ dx) ** 2
                trial = q.copy()
                trial[free] += dx
                ff, *_ = sy.evaluate(trial, False)
                actual = norm**2 - np.linalg.norm((ff - t * sy.F)[free]) ** 2
                rho = actual / max(predicted, 1e-30)
                if actual > 0 and rho > 1e-4:
                    q = trial
                    if rho > 0.75 and np.linalg.norm(dx) > 0.8 * radius:
                        radius *= 2
                    elif rho < 0.25:
                        radius *= 0.5
                else:
                    radius *= 0.25
                    rejected += 1
                if radius < 1e-14:
                    break
            except ModelError:
                radius *= 0.25
                rejected += 1
                if radius < 1e-14:
                    break
        if not ok:
            cuts += 1
            require(cuts <= 24 and abs(t - last) > 1e-10, "Krylov continuation exhausted")
            pending.insert(0, (last + t) / 2)
            continue
        u = q
        last = t
        pending.pop(0)
        history.append(
            {
                "factor": t,
                "iterations": it + 1,
                "relative_residual": err,
                "strain_energy_J": E,
                "linear_solver_counts": methods,
                "krylov_iterations": linear_calls,
                "rejected_steps": rejected,
            }
        )
    F, K, N, E = sy.evaluate(u)
    LOG.info("Krylov nonlinear truss %s DOFs, %s increments", len(free), len(history))
    return plain(
        {
            "nodes": sy.ids,
            "displacements_m": u.reshape(-1, 3),
            "axial_forces_N": N,
            "free_dofs": len(free),
            "tangent_nonzeros": K.nnz,
            "history": history,
            "cutbacks": cuts,
            "scope": "Elastic axial network trust-region Krylov with optional shared-memory RAS-GMRES, ILU and LSMR fallback",
        }
    )


def nonlinear_lattice_qualification(
    nx: int = 12, ny: int = 8, nz: int = 8, strain: float = 0.02, domain_workers: int = 0
) -> dict:
    """Manufactured affine equilibrium on genuinely 3D braced lattice."""
    nx = integer(nx, "nx", 2, 30)
    ny = integer(ny, "ny", 2, 20)
    nz = integer(nz, "nz", 2, 20)
    require(nx * ny * nz <= 3000, "Lattice size")
    strain = num(strain, "strain", 1e-4, 0.1)
    points = list(itertools.product(range(nx), range(ny), range(nz)))
    ix = {p: i for i, p in enumerate(points)}
    X = np.array(points, float)
    u = np.zeros_like(X)
    u[:, 0] = strain * X[:, 0]
    u[:, 1] = 0.15 * strain * X[:, 0]
    u[:, 2] = 0.08 * strain * X[:, 0]
    x = X + u
    F = np.zeros_like(X)
    bars = []
    # All 26 neighbor directions, each unique undirected link; diagonal bracing.
    offsets = [d for d in itertools.product((-1, 0, 1), repeat=3) if d > (0, 0, 0)]
    for i, p in enumerate(points):
        for d in offsets:
            j = ix.get(tuple(a + b for a, b in zip(p, d, strict=True)))
            if j is None:
                continue
            EA = 10000.0
            a = X[j] - X[i]
            b = x[j] - x[i]
            L = np.linalg.norm(a)
            l = np.linalg.norm(b)
            force = EA * (l / L - 1) * b / l
            F[i] -= force
            F[j] += force
            bars.append({"id": f"E{len(bars)}", "i": f"N{i}", "j": f"N{j}", "EA": EA})
    nodes = [{"id": f"N{i}", "xyz": p.tolist(), "fix": [bool(p[0] == 0)] * 3} for i, p in enumerate(X)]
    loads = [{"node": f"N{i}", "f": f.tolist()} for i, f in enumerate(F) if np.linalg.norm(f) > 1e-10]
    start = time.perf_counter()
    r = nonlinear_krylov_truss(
        {"nodes": nodes, "bars": bars, "loads": loads},
        [0.5, 1.0],
        tolerance=1e-8,
        trust_radius=5.0,
        domain_workers=domain_workers,
    )
    err = np.linalg.norm(np.asarray(r["displacements_m"]) - u) / np.linalg.norm(u)
    require(err < 2e-5, "Manufactured lattice displacement benchmark mismatch")
    return plain(
        {
            "nodes": len(nodes),
            "bars": len(bars),
            "free_dofs": r["free_dofs"],
            "relative_displacement_error": err,
            "max_relative_residual": max(h["relative_residual"] for h in r["history"]),
            "seconds": time.perf_counter() - start,
            "history": r["history"],
            "passed": True,
            "scope": "Internal manufactured 3D elastic lattice benchmark, not external commercial qualification",
        }
    )
