"""Scoped continuum material and unilateral contact algorithms (SI units)."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from .core import number, vector, require


def elastic_plane_contact(stiffness, loads, contacts, residual_tolerance=1e-7):
    """Solve an SPD elastic system with frictionless fixed-normal unilateral gaps.

    K u = f + G.T lambda, g = g0 + G u >= 0, lambda >= 0,
    lambda*g = 0. Input is an already constrained reduced stiffness system.
    """
    require(isinstance(loads, list) and 1 <= len(loads) <= 250, "Reduced system size")
    n = len(loads)
    f = np.array(vector(loads, n, "load N", -1e12, 1e12))
    require(isinstance(stiffness, list) and len(stiffness) == n, "Stiffness dimensions")
    K = np.array([vector(row, n, "stiffness N/m", -1e15, 1e15) for row in stiffness])
    scale = max(1.0, float(np.linalg.norm(K, ord=np.inf)))
    require(np.max(abs(K - K.T)) <= 1e-12 * scale, "Symmetric stiffness required")
    K = (K + K.T) * 0.5
    eig = np.linalg.eigvalsh(K)
    require(eig[0] > 0 and eig[-1] / eig[0] <= 1e12, "Positive definite, conditioned stiffness required")
    require(isinstance(contacts, list) and 1 <= len(contacts) <= 150, "Contact count")
    G = np.array([vector(c["normal_dof"], n, "normal operator", -1, 1) for c in contacts])
    require(np.all(np.linalg.norm(G, axis=1) > 1e-10), "Zero contact normal operator")
    g0 = np.array([number(c["gap_m"], "initial gap", 0, 1e4) for c in contacts])
    tol = number(residual_tolerance, "relative residual tolerance", 1e-10, 1e-4)
    factor = cho_factor(K)
    u0 = cho_solve(factor, f)
    X = cho_solve(factor, G.T)
    W = G @ X
    W = (W + W.T) / 2
    b = g0 + G @ u0
    # Scaling the dual keeps units of force out of the numerical tolerances.
    fscale = max(1.0, float(np.linalg.norm(f, ord=np.inf)), float(np.max(np.maximum(-b, 0) / np.diag(W))))

    def objective(z):
        # Objective divided by fscale**2, gradient evaluated consistently.
        return float(0.5 * z @ W @ z + (b / fscale) @ z), W @ z + b / fscale

    wscale = max(float(np.max(np.diag(W))), 1e-30)

    def scaled(z):
        value, grad = objective(z)
        return value / wscale, grad / wscale

    result = minimize(
        scaled,
        np.maximum(-b / np.diag(W) / fscale, 0),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, None)] * len(contacts),
        options={"gtol": tol * 0.01, "ftol": 1e-15, "maxiter": 2000},
    )
    lam = np.maximum(result.x, 0) * fscale
    u = u0 + X @ lam
    g = g0 + G @ u
    force_res = float(np.linalg.norm(K @ u - f - G.T @ lam, ord=np.inf))
    gap_scale = np.maximum.reduce([np.full(len(g), 1e-12), g0, abs(G @ u0), abs(G @ u)])
    violation = float(max(0, -np.min(g)))
    comp = float(np.max(abs(lam * g)))
    projected = float(np.max(abs(np.minimum(lam / fscale, g / gap_scale))))
    ok = bool(
        force_res <= tol * fscale
        and np.max(np.maximum(-g, 0) / gap_scale) <= tol
        and np.max(abs(lam * g) / (fscale * gap_scale)) <= tol
        and projected <= tol
    )
    return {
        "converged": ok,
        "displacement_m": u,
        "contact_force_N": lam,
        "gap_m": g,
        "force_residual_N": force_res,
        "penetration_m": violation,
        "complementarity_Nm": comp,
        "normalized_projected_residual": projected,
        "iterations": int(result.nit),
        "scope": "reduced linear elastic frictionless fixed-normal contact; no sliding geometry or friction",
        "release_authorized": False,
    }


def _tensor(values):
    xx, yy, zz, xy, yz, zx = values
    return np.array([[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]], dtype=float)


def _six(t):
    return [t[0, 0], t[1, 1], t[2, 2], t[0, 1], t[1, 2], t[2, 0]]


def j2_material_history(E_pa, nu, yield_pa, hardening_pa, strain_history):
    """Small-strain 3D associative von Mises radial return.

    Six tensor strains ordered xx, yy, zz, xy, yz, zx (NOT engineering shear).
    Isotropic linear hardening; stress-free virgin starting state.
    """
    E = number(E_pa, "Young modulus", 1, 1e13)
    v = number(nu, "Poisson ratio", -0.99, 0.499)
    y0 = number(yield_pa, "initial yield stress", 1, 1e12)
    H = number(hardening_pa, "hardening modulus", 0, 1e13)
    require(isinstance(strain_history, list) and 1 <= len(strain_history) <= 10000, "Strain history count")
    mu = E / (2 * (1 + v))
    bulk = E / (3 * (1 - 2 * v))
    I = np.eye(3)
    plastic = np.zeros((3, 3))
    ep = 0.0
    rows = []
    dissipated = 0.0
    for raw in strain_history:
        eps = _tensor(vector(raw, 6, "tensor strain", -0.1, 0.1))
        elastic = eps - plastic
        pressure = bulk * np.trace(elastic)
        trial = 2 * mu * (elastic - I * np.trace(elastic) / 3)
        q = float(np.sqrt(1.5 * np.sum(trial * trial)))
        old = ep
        increment = max(0.0, (q - y0 - H * ep) / (3 * mu + H))
        if increment > 0:
            plastic += 1.5 * increment * trial / q
            ep += increment
            deviator = trial * (1 - 3 * mu * increment / q)
        else:
            deviator = trial
        stress = deviator + pressure * I
        vm = float(np.sqrt(1.5 * np.sum(deviator * deviator)))
        dissipated += y0 * (ep - old)
        rows.append(
            {
                "stress_pa": _six(stress),
                "plastic_strain": _six(plastic),
                "equivalent_plastic_strain": ep,
                "von_mises_pa": vm,
                "yield_surface_pa": y0 + H * ep,
                "yield_excess_pa": max(0.0, vm - y0 - H * ep),
                "plastic_increment": increment,
                "dissipation_J_m3": dissipated,
            }
        )
    return {
        "history": rows,
        "max_yield_excess_pa": max(r["yield_excess_pa"] for r in rows),
        "scope": "material-point small-strain J2 isotropic hardening; no finite strain, kinematic hardening or element coupling",
    }
