"""Finite-deformation 3D diffuse AT2 fracture on T4 solids."""

from __future__ import annotations
import logging
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from kernels.structures.nonlinear_mixed import solid_tangent, _gradient
from kernels.structures.finite_rotation_path import _solve
from kernels.structures.schema import obj, items, indexed, vector, num, integer, require, ModelError
from kernels.structures.engine import plain

LOG = logging.getLogger(__name__)


def finite_strain_phasefield(
    project: dict,
    load_factors: list,
    fracture_energy: float,
    length_scale: float,
    tolerance: float = 1e-6,
    residual_stiffness: float = 1e-7,
    max_iterations: int = 100,
) -> dict:
    """Total-Lagrangian neo-Hookean AT2 staggered diffuse fracture.

    Full energy degradation and irreversibility in the reference mesh.
    Opening-dominated use only; no tension-compression split or contact
    between fully damaged surfaces. No crack path is prescribed.
    """
    obj(project, ("nodes", "solids"), ("nodes", "solids"), "finite phasefield")
    nd = indexed(items(project["nodes"], "nodes", 1500, 4), "node")
    ids = list(nd)
    ix = {k: i for i, k in enumerate(ids)}
    X = []
    fixed = []
    pre = []
    damage = []
    for n in nd.values():
        obj(n, ("id", "xyz", "fix", "prescribed", "initial_damage"), ("id", "xyz", "fix"), "node")
        X.append(vector(n["xyz"], 3, "xyz", -1e5, 1e5))
        f = n["fix"]
        require(isinstance(f, list) and len(f) == 3 and all(type(v) is bool for v in f), "Boolean fixity")
        fixed.append(f)
        v = vector(n.get("prescribed", [0] * 3), 3, "prescribed", -1e5, 1e5)
        require(all(a == 0 or b for a, b in zip(v, f, strict=True)), "Prescribed free coordinate")
        pre.append(v)
        damage.append(num(n.get("initial_damage", 0), "initial damage", 0, 1))
    X, fixed, pre, d = map(np.asarray, (X, fixed, pre, damage))
    N = len(X)
    free = np.flatnonzero(~fixed.ravel())
    require(np.any(pre), "Nonzero prescribed displacement")
    rec = []
    used = set()
    for e in indexed(items(project["solids"], "T4", 3000, 1), "solid").values():
        a = e["nodes"]
        require(len(a) == 4 and len(set(a)) == 4 and set(a) <= set(ix), "T4 connectivity")
        a = np.asarray([ix[k] for k in a])
        used.update(a)
        det = np.linalg.det(X[a][1:] - X[a][0])
        require(det > 1e-12, "Positive reference tetra volume")
        V = det / 6
        G = _gradient(X[a])
        M = V * (np.ones((4, 4)) + np.eye(4)) / 20
        rec.append(
            (
                a,
                (3 * a[:, None] + np.arange(3)).ravel(),
                V,
                M,
                V * G @ G.T,
                num(e["mu"], "mu", 1, 1e15),
                num(e["lambda"], "lambda", 0, 1e15),
            )
        )
    require(used == set(range(N)), "Isolated phase field node")
    gc = num(fracture_energy, "Gc", 1e-12, 1e15)
    ell = num(length_scale, "ell", 1e-8, 1e5)
    k = num(residual_stiffness, "residual stiffness", 1e-12, 1e-3)
    tol = num(tolerance, "tolerance", 1e-9, 1e-3)
    mi = integer(max_iterations, "iterations", 2, 300)
    factors = vector(load_factors, len(items(load_factors, "factors", 200, 1)), "factor", -1e3, 1e3)
    require(len(factors) * len(rec) <= 20000, "Finite fracture work budget")
    history = []
    u = np.zeros_like(X)
    H = np.zeros(len(rec))

    def assemble(q: np.ndarray, dd: np.ndarray) -> tuple:
        force = np.zeros(3 * N)
        rows = []
        cols = []
        vals = []
        energy = []
        jac = []
        for a, D, V, M, KG, mu, lam in rec:
            f, K, W, J = solid_tangent(X[a], X[a] + q[a], mu, lam)
            z = 1 - dd[a]
            g = float(z @ M @ z / V) + k
            force[D] += g * f
            rows.extend(np.repeat(D, 12))
            cols.extend(np.tile(D, 12))
            vals.extend((g * K).ravel())
            energy.append(W / V)
            jac.append(J)
        return (
            force,
            sparse.coo_matrix((vals, (rows, cols)), shape=(3 * N, 3 * N)).tocsc(),
            np.array(energy),
            min(jac),
        )

    for factor in factors:
        lower = d.copy()
        prior = H.copy()
        u[fixed] = factor * pre[fixed]
        for it in range(mi):
            for newton in range(50):
                F, K, W, J = assemble(u, d)
                err = np.linalg.norm(F[free]) / max(1.0, np.linalg.norm(F))
                if err < tol:
                    break
                dx = _solve(K[free, :][:, free], -F[free])
                for ls in range(18):
                    q = u.copy()
                    q.ravel()[free] += dx * 2.0 ** (-ls)
                    try:
                        ff, *_ = assemble(q, d)
                    except ModelError:
                        continue
                    if np.linalg.norm(ff[free]) < np.linalg.norm(F[free]):
                        u = q
                        break
                else:
                    raise ModelError("Finite fracture mechanical line search failed")
            else:
                raise ModelError("Finite fracture mechanical solve failed")
            trialH = np.maximum(prior, W)
            rows = []
            cols = []
            vals = []
            rhs = np.zeros(N)
            for a_data, hh in zip(rec, trialH, strict=True):
                a, D, V, M, KG, mu, lam = a_data
                L = (gc / ell + 2 * hh) * M + gc * ell * KG
                rows.extend(np.repeat(a, 4))
                cols.extend(np.tile(a, 4))
                vals.extend(L.ravel())
                rhs[a] += 2 * hh * V / 4
            L = sparse.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsc()
            scale = max(1.0, np.max(abs(L.diagonal())), np.max(abs(rhs)))
            sol = minimize(
                lambda q: ((0.5 * q @ (L @ q) - rhs @ q) / scale, (L @ q - rhs) / scale),
                d,
                jac=True,
                method="L-BFGS-B",
                bounds=list(zip(lower, np.ones(N), strict=True)),
                options={"gtol": tol * 0.1, "ftol": 1e-14, "maxiter": 500},
            )
            g = L @ sol.x - rhs
            pg = np.where((sol.x <= lower + 1e-8) & (g > 0), 0, np.where((sol.x >= 1 - 1e-8) & (g < 0), 0, g))
            require(np.max(abs(pg)) / scale < max(tol, 1e-7), "Finite fracture damage KKT residual")
            change = np.max(abs(sol.x - d))
            d = sol.x
            if change < tol:
                break
        else:
            raise ModelError("Finite fracture staggered iterations exhausted")
        H = trialH
        F, _, W, J = assemble(u, d)
        err = np.linalg.norm(F[free]) / max(1.0, np.linalg.norm(F))
        require(err < max(5e-5, 20 * tol), "Finite fracture final force balance")
        elastic = 0.0
        fracture = 0.0
        for (a, D, V, M, KG, mu, lam), w in zip(rec, W, strict=True):
            z = 1 - d[a]
            elastic += (z @ M @ z / V + k) * w * V
            fracture += gc / (2 * ell) * d[a] @ M @ d[a] + gc * ell / 2 * d[a] @ KG @ d[a]
        history.append(
            {
                "factor": factor,
                "damage": d.copy(),
                "displacements_m": u.copy(),
                "max_damage": float(np.max(d)),
                "minimum_J": J,
                "elastic_energy_J": elastic,
                "fracture_energy_J": fracture,
                "relative_equilibrium_residual": err,
                "staggered_iterations": it + 1,
            }
        )
    LOG.info("Finite deformation fracture: %s steps", len(history))
    return plain(
        {
            "nodes": ids,
            "history": history,
            "scope": "Finite deformation neo-Hookean T4 AT2 diffuse damage; full energy degradation, opening-dominated use, no split/contact or material plasticity",
        }
    )
