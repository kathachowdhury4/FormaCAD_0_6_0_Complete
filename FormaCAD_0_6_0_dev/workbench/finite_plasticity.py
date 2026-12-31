"""Finite-deformation isotropic Hencky J2 plasticity at a material point.

Multiplicative isochoric plasticity represented by elastic left Cauchy-Green.
Associative logarithmic radial return; Kirchhoff stress, then Cauchy stress.
No consistent global tangent or coupled element integration is provided.
"""

from __future__ import annotations
import numpy as np
from .core import require, number, vector


def hencky_j2_history(E_pa, nu, yield_pa, hardening_pa, deformation_history):
    E = number(E_pa, "Young modulus", 1, 1e13)
    v = number(nu, "Poisson ratio", -0.49, 0.499)
    y0 = number(yield_pa, "yield stress", 1, 1e12)
    H = number(hardening_pa, "hardening modulus", 0, 1e13)
    require(isinstance(deformation_history, list) and 1 <= len(deformation_history) <= 5000, "Deformation history size")
    mu = E / (2 * (1 + v))
    bulk = E / (3 * (1 - 2 * v))
    prev = np.eye(3)
    be = np.eye(3)
    ep = 0.0
    diss = 0.0
    rows = []
    for raw in deformation_history:
        require(isinstance(raw, list) and len(raw) == 3, "Deformation gradient dimensions")
        F = np.array([vector(r, 3, "deformation gradient", -100, 100) for r in raw])
        J = float(np.linalg.det(F))
        require(J > 1e-8 and np.linalg.cond(F) < 1e6, "Inverted or ill-conditioned deformation")
        f = np.linalg.solve(prev.T, F.T).T
        trial = f @ be @ f.T
        trial = (trial + trial.T) * 0.5
        eigen, Q = np.linalg.eigh(trial)
        require(np.min(eigen) > 1e-14, "Elastic stretch outside admissible range")
        loge = 0.5 * np.log(eigen)
        mean = float(np.mean(loge))
        dev = loge - mean
        q = float(np.sqrt(1.5 * np.sum((2 * mu * dev) ** 2)))
        dg = max(0.0, (q - y0 - H * ep) / (3 * mu + H))
        old = ep
        ep += dg
        if dg > 0:
            dev *= max(0.0, 1 - 3 * mu * dg / q)
        elast = mean + dev
        be = (Q * np.exp(2 * elast)) @ Q.T
        tau_principal = bulk * 3 * mean + 2 * mu * dev
        tau = (Q * tau_principal) @ Q.T
        sig = tau / J
        qnew = float(np.sqrt(1.5 * np.sum((2 * mu * dev) ** 2)))
        diss += y0 * (ep - old) + 0.5 * H * (ep**2 - old**2)
        # Plastic incompressibility: det(be)=J^2 for a virgin material.
        volume_error = abs(float(np.sum(elast)) - np.log(J))
        rows.append(
            {
                "J": J,
                "kirchhoff_stress_pa": tau,
                "cauchy_stress_pa": sig,
                "elastic_left_cauchy_green": be.copy(),
                "equivalent_plastic_strain": ep,
                "plastic_increment": dg,
                "kirchhoff_von_mises_pa": qnew,
                "yield_surface_pa": y0 + H * ep,
                "yield_excess_pa": max(0.0, qnew - y0 - H * ep),
                "plastic_volume_log_error": volume_error,
                "plastic_work_per_reference_volume_J_m3": diss,
            }
        )
        prev = F
    return {
        "history": rows,
        "max_yield_excess_pa": max(r["yield_excess_pa"] for r in rows),
        "max_plastic_volume_log_error": max(r["plastic_volume_log_error"] for r in rows),
        "scope": "multiplicative isotropic Hencky/Kirchhoff J2 material-point update; no global finite-element tangent, anisotropy or hardening calibration",
        "release_authorized": False,
    }
