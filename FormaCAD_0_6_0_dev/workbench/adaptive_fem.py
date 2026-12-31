"""Adaptive conforming linear finite elements for one-dimensional diffusion.

Piecewise-constant conductivity/source and fixed material interfaces.
Local element residual and interelement flux jumps drive bisection.
"""

from __future__ import annotations
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from .core import require, number, integer, vector


def adaptive_diffusion(
    regions, boundary_values, estimator_tolerance=0.01, marking_fraction=0.5, max_elements=2048, max_rounds=15
):
    require(isinstance(regions, list) and 1 <= len(regions) <= 100, "Material region count")
    lengths = []
    k = []
    q = []
    for r in regions:
        lengths.append(number(r["length_m"], "material length", 1e-8, 1e4))
        k.append(number(r["conductivity"], "conductivity", 1e-8, 1e10))
        q.append(number(r["source"], "source", -1e12, 1e12))
    bc = vector(boundary_values, 2, "Dirichlet values", -1e12, 1e12)
    tol = number(estimator_tolerance, "absolute energy estimator tolerance", 1e-12, 1e12)
    theta = number(marking_fraction, "Doerfler fraction", 0.05, 1.0)
    cap = integer(max_elements, "mesh budget", len(regions), 4000)
    rounds = integer(max_rounds, "refinement rounds", 0, 30)
    x = np.r_[0, np.cumsum(lengths)]
    mat = np.arange(len(k))
    k = np.array(k)
    q = np.array(q)
    history = []
    for level in range(rounds + 1):
        h = np.diff(x)
        ke = k[mat]
        qe = q[mat]
        n = len(h)
        require(np.min(h) > 0, "Mesh resolution exhausted")
        gradient_stiffness = ke / h
        diag = gradient_stiffness[:-1] + gradient_stiffness[1:]
        rhs = (qe[:-1] * h[:-1] + qe[1:] * h[1:]) * 0.5
        u = np.empty(n + 1)
        u[0], u[-1] = bc
        if n > 1:
            rhs[0] += gradient_stiffness[0] * bc[0]
            rhs[-1] += gradient_stiffness[-1] * bc[1]
            A = (
                diags([-gradient_stiffness[1:-1], diag, -gradient_stiffness[1:-1]], [-1, 0, 1], format="csc")
                if n > 2
                else diags(diag, 0, format="csc")
            )
            u[1:-1] = spsolve(A, rhs)
            residual = float(np.max(abs(A @ u[1:-1] - rhs)))
        else:
            residual = 0.0
        flux = -ke * np.diff(u) / h
        indicators = qe**2 * h**3 / ke
        jumps = np.diff(flux)
        if n > 1:
            weights = 0.5 * np.minimum(h[:-1] / ke[:-1], h[1:] / ke[1:]) * jumps**2
            indicators[:-1] += weights
            indicators[1:] += weights
        estimator = float(np.sqrt(np.sum(indicators)))
        history.append({"level": level, "elements": n, "residual_estimator": estimator, "algebraic_residual": residual})
        if estimator <= tol or level == rounds or n == cap:
            break
        order = np.argsort(-indicators, kind="stable")
        count = int(np.searchsorted(np.cumsum(indicators[order]), theta * np.sum(indicators), side="left")) + 1
        marked = set(order[: min(count, cap - n)].tolist())
        nx = [x[0]]
        nm = []
        for i in range(n):
            if i in marked:
                nx.append((x[i] + x[i + 1]) * 0.5)
                nm.append(mat[i])
            nx.append(x[i + 1])
            nm.append(mat[i])
        x = np.array(nx)
        mat = np.array(nm)
    # Exact equilibrated flux reconstruction for piecewise constant source:
    # q(x)=q0+integral source, with q0 from total prescribed potential drop.
    accumulated = np.r_[0, np.cumsum(qe * h)]
    q0 = -(bc[1] - bc[0] + np.sum((accumulated[:-1] * h + 0.5 * qe * h * h) / ke)) / np.sum(h / ke)
    exact_flux = q0 + accumulated
    # For each cell, integrate (q_exact-q_FE)^2/k analytically.
    f0 = exact_flux[:-1] - flux
    error_sq = np.sum(h / ke * ((f0 + 0.5 * qe * h) ** 2 + (qe * h) ** 2 / 12))
    return {
        "nodes_m": x,
        "solution": u,
        "element_material": mat,
        "element_flux": flux,
        "equilibrated_node_flux": exact_flux,
        "history": history,
        "converged_estimator": estimator <= tol,
        "exact_energy_error_piecewise_constant": float(np.sqrt(max(0, error_sq))),
        "flux_balance_error": float(abs(exact_flux[-1] - exact_flux[0] - np.sum(qe * h))),
        "scope": "one-dimensional linear diffusion with fixed material interfaces; not adaptive deformation remeshing",
    }
