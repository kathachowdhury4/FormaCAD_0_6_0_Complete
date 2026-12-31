"""Incremental reduced elastic equilibrium with regularized Coulomb contact."""

from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares
from .core import require, number, integer, vector


def friction_contact_equilibrium(stiffness, contacts, load_history, residual_tolerance=1e-8, max_evaluations=300):
    """Fixed local contact operators and penalty normal/tangential laws.

    Contact slips are committed only after converged equilibrium. Opening
    erases elastic tangential state at that step. Contact geometry is fixed;
    there is no geometric surface search or exact impenetrability.
    """
    require(isinstance(stiffness, list) and 1 <= len(stiffness) <= 80, "Reduced DOF count")
    n = len(stiffness)
    K = np.array([vector(r, n, "stiffness N/m", -1e15, 1e15) for r in stiffness])
    require(np.max(abs(K - K.T)) <= 1e-12 * max(1.0, np.max(abs(K))), "Symmetric stiffness required")
    K = (K + K.T) / 2
    ev = np.linalg.eigvalsh(K)
    require(ev[0] > 0 and ev[-1] / ev[0] < 1e12, "Positive definite conditioned stiffness required")
    require(isinstance(contacts, list) and 1 <= len(contacts) <= 40, "Contact count")
    operators = []
    gap = []
    normal = []
    tangent = []
    mu = []
    for c in contacts:
        require(
            isinstance(c["operator"], list) and len(c["operator"]) == 3,
            "Contact operator rows (normal,tangent1,tangent2)",
        )
        G = np.array([vector(r, n, "contact operator", -1e3, 1e3) for r in c["operator"]])
        require(np.linalg.norm(G[0]) > 1e-12, "Zero normal operator")
        operators.append(G)
        gap.append(number(c["gap_m"], "initial gap", 0, 1e3))
        normal.append(number(c["normal_stiffness_n_m"], "normal penalty", 1, 1e15))
        tangent.append(number(c["tangential_stiffness_n_m"], "tangential penalty", 1, 1e15))
        mu.append(number(c["friction"], "Coulomb coefficient", 0, 5))
    G = np.array(operators)
    g0 = np.array(gap)
    kn = np.array(normal)
    kt = np.array(tangent)
    mu = np.array(mu)
    require(isinstance(load_history, list) and 1 <= len(load_history) <= 200, "Load step count")
    max_eval = integer(max_evaluations, "solver evaluations", 10, 1000)
    tol = number(residual_tolerance, "relative residual tolerance", 1e-12, 1e-4)
    require(len(load_history) * max_eval * n * n * len(G) <= 250_000_000, "Contact solve budget")
    u = np.zeros(n)
    slip = np.zeros((len(G), 2))
    diss = np.zeros(len(G))
    history = []
    for step, raw in enumerate(load_history, 1):
        f = np.array(vector(raw, n, "load N", -1e15, 1e15))
        scale = max(1.0, float(np.linalg.norm(f, ord=np.inf)))

        def state(v):
            local = G @ v
            g = g0 + local[:, 0]
            pn = kn * np.maximum(-g, 0)
            tr = kt[:, None] * (local[:, 1:] - slip)
            norm = np.linalg.norm(tr, axis=1)
            cap = mu * pn
            ratio = np.minimum(1.0, np.divide(cap, norm, out=np.ones_like(norm), where=norm > 0))
            traction = -ratio[:, None] * tr
            traction[g >= 0] = 0.0
            new_slip = local[:, 1:] + traction / kt[:, None]
            force = np.column_stack((pn, traction))
            res = K @ v - f - np.einsum("cij,ci->j", G, force)
            return res, g, force, new_slip

        fit = least_squares(
            lambda v: state(v)[0] / scale, u, max_nfev=max_eval, xtol=1e-12, ftol=1e-12, gtol=1e-12, x_scale="jac"
        )
        res, g, force, new = state(fit.x)
        error = float(np.linalg.norm(res, ord=np.inf))
        if error > tol * scale:
            return {
                "converged": False,
                "failed_step": step,
                "history": history,
                "failed_residual_N": error,
                "release_authorized": False,
            }
        increment = np.linalg.norm(new - slip, axis=1)
        diss += np.where(g < 0, mu * force[:, 0] * increment, 0.0)
        slip = new
        u = fit.x
        excess = np.maximum(np.linalg.norm(force[:, 1:], axis=1) - mu * force[:, 0], 0)
        history.append(
            {
                "displacement_m": u.copy(),
                "gap_m": g,
                "contact_force_local_N": force,
                "slip_m": slip.copy(),
                "friction_dissipation_J": diss.copy(),
                "force_residual_N": error,
                "max_coulomb_excess_N": float(max(excess)),
                "penetration_m": float(max(0, -np.min(g))),
                "evaluations": int(fit.nfev),
            }
        )
    return {
        "converged": True,
        "history": history,
        "scope": "prescribed fixed normal/tangent operators, compliant Coulomb contact and reduced linear elasticity; no surface tracking or exact hard contact",
        "release_authorized": False,
    }
