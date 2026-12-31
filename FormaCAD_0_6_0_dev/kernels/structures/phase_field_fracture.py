"""Staggered AT2 diffuse fracture in plane-stress triangular finite elements."""

from __future__ import annotations
import logging
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from kernels.structures.finite_rotation_path import _solve
from kernels.structures.schema import obj, items, indexed, vector, integer, num, require
from kernels.structures.engine import plain

LOG = logging.getLogger(__name__)


def _phase_field(
    project: dict,
    displacement_factors: list,
    fracture_energy: float,
    length_scale: float,
    residual_stiffness: float = 1e-7,
    tolerance: float = 1e-6,
    max_iterations: int = 100,
    dimension: int = 2,
) -> dict:
    """Small-strain isotropic AT2 damage on a T3 or T4 mesh.

    The history driving force uses total elastic energy, without a
    tension/compression split. Intended for opening-dominated tests;
    compressive fracture/contact coupling unsupported.
    """
    dim = dimension
    count = dim + 1
    key = "xy" if dim == 2 else "xyz"
    meshkey = "triangles" if dim == 2 else "tetrahedra"
    fields = ("nodes", meshkey, "E", "nu", "thickness") if dim == 2 else ("nodes", meshkey, "E", "nu")
    obj(project, fields, fields, "phase field")
    nodes = indexed(items(project["nodes"], "nodes", 3000, count), "node")
    ids = list(nodes)
    ix = {k: i for i, k in enumerate(ids)}
    N = len(ids)
    X = []
    fix = []
    pre = []
    init = []
    for n in nodes.values():
        obj(n, ("id", key, "fix", "prescribed", "initial_damage"), ("id", key, "fix"), "phase field node")
        X.append(vector(n[key], dim, key, -1e5, 1e5))
        f = n["fix"]
        require(isinstance(f, list) and len(f) == dim and all(type(v) is bool for v in f), "Boolean fixity")
        fix.append(f)
        v = vector(n.get("prescribed", [0] * dim), dim, "boundary displacement", -1e5, 1e5)
        require(all(x == 0 or b for x, b in zip(v, f, strict=True)), "Prescribed coordinate must be fixed")
        pre.append(v)
        init.append(num(n.get("initial_damage", 0), "initial damage", 0, 1))
    X = np.array(X)
    fix = np.asarray(fix).ravel()
    pre = np.asarray(pre).ravel()
    d = np.array(init)
    free = np.flatnonzero(~fix)
    require(np.any(pre), "Nonzero prescribed displacement required")
    E = num(project["E"], "Young modulus", 1, 1e15)
    nu = num(project["nu"], "Poisson ratio", -0.9, 0.49)
    t = num(project["thickness"], "thickness", 1e-9, 1e5) if dim == 2 else 1.0
    Gc = num(fracture_energy, "fracture energy", 1e-12, 1e15)
    ell = num(length_scale, "length scale", 1e-8, 1e5)
    k = num(residual_stiffness, "residual stiffness", 1e-12, 1e-3)
    tol = num(tolerance, "tolerance", 1e-9, 1e-3)
    mi = integer(max_iterations, "staggered iterations", 2, 300)
    if dim == 2:
        C = E / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    else:
        mu = E / (2 * (1 + nu))
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        C = np.zeros((6, 6))
        C[:3, :3] = lam
        C[:3, :3] += 2 * mu * np.eye(3)
        C[3:, 3:] = mu * np.eye(3)
    rec = []
    used = set()
    for e in indexed(items(project[meshkey], meshkey, 6000, 1), "element").values():
        a = e["nodes"]
        require(len(a) == count and len(set(a)) == count and set(a) <= set(ix), "Simplex connectivity")
        a = np.asarray([ix[j] for j in a])
        used.update(a)
        P = np.c_[np.ones(count), X[a]]
        area = abs(np.linalg.det(P)) / (2 if dim == 2 else 6) * t
        require(area > 1e-14, "Degenerate simplex")
        grad = np.linalg.inv(P)[1:, :].T
        B = np.zeros((3 if dim == 2 else 6, dim * count))
        for j in range(dim):
            B[j, j::dim] = grad[:, j]
        shear_pairs = [(0, 1)] if dim == 2 else [(0, 1), (1, 2), (0, 2)]
        for q, (i, j) in enumerate(shear_pairs, dim):
            B[q, i::dim] = grad[:, j]
            B[q, j::dim] = grad[:, i]
        dof = (dim * a[:, None] + np.arange(dim)).ravel()
        M = area * (np.ones((count, count)) + np.eye(count)) / (count * (count + 1))
        rec.append((str(e["id"]), a, dof, B, M, area * grad @ grad.T, area, B.T @ C @ B * area))
    require(used == set(range(N)), "Isolated phase field node")
    factors = vector(
        displacement_factors,
        len(items(displacement_factors, "displacement factors", 300, 1)),
        "factor",
        -100,
        100,
    )
    require(len(rec) * len(factors) <= 100000, "Phase field work budget")
    H = np.zeros(len(rec))
    history = []
    u = np.zeros(dim * N)
    for factor in factors:
        lower = d.copy()
        previous_H = H.copy()
        for it in range(mi):
            rows = []
            cols = []
            vals = []
            for _, a, D, B, M, Kg, A, Ke in rec:
                # Exact mean of quadratic degradation over a linear triangle.
                z = 1 - d[a]
                g = float(z @ M @ z / A) + k
                rows.extend(np.repeat(D, dim * count))
                cols.extend(np.tile(D, dim * count))
                vals.extend((g * Ke).ravel())
            K = sparse.coo_matrix((vals, (rows, cols)), shape=(dim * N, dim * N)).tocsc()
            u[fix] = factor * pre[fix]
            if len(free):
                u[free] = _solve(K[free, :][:, free], -(K @ u - K[:, free] @ u[free])[free])
            # Re-evaluate total undamaged energy at each element.
            energies = np.array([0.5 * (B @ u[D]) @ C @ (B @ u[D]) for _, a, D, B, M, Kg, A, Ke in rec])
            h = np.maximum(previous_H, energies)
            rows = []
            cols = []
            vals = []
            rhs = np.zeros(N)
            for h_e, (_, a, D, B, M, Kg, A, Ke) in zip(h, rec, strict=True):
                local = (Gc / ell + 2 * h_e) * M + Gc * ell * Kg
                rows.extend(np.repeat(a, count))
                cols.extend(np.tile(a, count))
                vals.extend(local.ravel())
                rhs[a] += 2 * h_e * A / count
            L = sparse.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsc()
            scale = max(1.0, float(np.max(abs(L.diagonal()))), float(np.max(abs(rhs))))
            sol = minimize(
                lambda v: ((0.5 * v @ (L @ v) - rhs @ v) / scale, (L @ v - rhs) / scale),
                d,
                jac=True,
                method="L-BFGS-B",
                bounds=list(zip(lower, np.ones(N), strict=True)),
                options={"ftol": 1e-14, "gtol": tol * 0.1, "maxiter": 500},
            )
            new = sol.x
            grad = L @ new - rhs
            projected = np.where(
                (new <= lower + 1e-8) & (grad > 0), 0.0, np.where((new >= 1 - 1e-8) & (grad < 0), 0.0, grad)
            )
            require(
                np.max(abs(projected)) / scale <= max(tol, 1e-7),
                "Phase field constrained damage solve failed",
            )
            change = np.max(abs(new - d))
            d = new
            if change < tol:
                break
        else:
            require(False, "Staggered phase field did not converge")
        H = h
        # Return residual against displacement stiffness corresponding to final damage.
        residual = np.zeros(dim * N)
        elastic = 0.0
        fracture = 0.0
        for _, a, D, B, M, Kg, A, Ke in rec:
            z = 1 - d[a]
            g = float(z @ M @ z / A) + k
            residual[D] += g * Ke @ u[D]
            elastic += 0.5 * g * u[D] @ Ke @ u[D]
            fracture += Gc / (2 * ell) * d[a] @ M @ d[a] + Gc * ell / 2 * d[a] @ Kg @ d[a]
        eq = np.linalg.norm(residual[free]) / max(1.0, np.linalg.norm(residual[fix]))
        require(eq < max(5e-5, 20 * tol), "Phase field mechanical equilibrium residual")
        history.append(
            {
                "factor": factor,
                "damage": d.copy(),
                "displacements_m": u.reshape(-1, dim).copy(),
                "elastic_energy_J": elastic,
                "fracture_energy_J": fracture,
                "maximum_damage": float(np.max(d)),
                "relative_equilibrium_residual": eq,
                "iterations": it + 1,
            }
        )
    LOG.info("AT2 phase field completed %s increments", len(history))
    return plain(
        {
            "nodes": ids,
            "history": history,
            "scope": f"{dim}D small-strain isotropic AT2 history-field fracture with irreversibility; diffuse path within simplex mesh; opening-dominated only, no compression split or contact coupling",
        }
    )


def phase_field_fracture_2d(
    project: dict,
    displacement_factors: list,
    fracture_energy: float,
    length_scale: float,
    residual_stiffness: float = 1e-7,
    tolerance: float = 1e-6,
    max_iterations: int = 100,
) -> dict:
    """Plane-stress T3 AT2 diffuse damage under opening-dominated loading."""
    return _phase_field(
        project,
        displacement_factors,
        fracture_energy,
        length_scale,
        residual_stiffness,
        tolerance,
        max_iterations,
        2,
    )


def phase_field_fracture_3d(
    project: dict,
    displacement_factors: list,
    fracture_energy: float,
    length_scale: float,
    residual_stiffness: float = 1e-7,
    tolerance: float = 1e-6,
    max_iterations: int = 100,
) -> dict:
    """T4 volumetric AT2 diffuse fracture, no prescribed crack path required."""
    return _phase_field(
        project,
        displacement_factors,
        fracture_energy,
        length_scale,
        residual_stiffness,
        tolerance,
        max_iterations,
        3,
    )
