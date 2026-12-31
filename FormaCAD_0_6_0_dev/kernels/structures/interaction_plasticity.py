"""Associative generalized-force plasticity with an ellipsoidal yield surface."""

import typing as _sl_typing

import numpy as np
from scipy.optimize import brentq
from kernels.structures.schema import require, num, vector
from kernels.structures.engine import plain


def interaction_hinge(
    stiffness: "_sl_typing.Any",
    capacity: "_sl_typing.Any",
    deformation_history: "_sl_typing.Any",
    hardening_per_joule: "float | int" = 0.0,
) -> "_sl_typing.Any":
    """Return-map an uncoupled elastic generalized hinge onto its coupled yield surface.

    Coordinates are axial displacement and rotations; force capacities normalize
    the yield surface. The energy-conjugate displacement coordinates Q*d give
    plastic multiplier units of joules. H is isotropic hardening per joule.
    """
    require(isinstance(stiffness, list) and 2 <= len(stiffness) <= 6, "Two to six generalized coordinates")
    n = len(stiffness)
    K = np.array(vector(stiffness, n, "stiffness", 1e-9, 1e20))
    Q = np.array(vector(capacity, n, "capacity", 1e-9, 1e18))
    H = num(hardening_per_joule, "hardening", 0, 1e6)
    k = K / Q**2
    require(
        isinstance(deformation_history, list) and 1 <= len(deformation_history) <= 5000,
        "Deformation history required",
    )
    p = np.zeros(n)
    alpha = 0.0
    out = []
    previous = np.zeros(n)
    previous_force = np.zeros(n)
    work = 0.0
    for row in deformation_history:
        d = np.array(vector(row, n, "generalized deformation"))
        z = Q * d
        trial = k * (z - p)
        r0 = 1 + H * alpha
        tr = np.linalg.norm(trial)
        lam = 0.0
        if tr > r0 * (1 + 1e-12):

            def y_at(
                x: "_sl_typing.Any", *, r0: "_sl_typing.Any" = r0, trial: "_sl_typing.Any" = trial
            ) -> "_sl_typing.Any":
                radius = r0 + H * x
                return trial / (1 + x * k / radius)

            def residual(x: "_sl_typing.Any", *, r0: "_sl_typing.Any" = r0) -> "_sl_typing.Any":
                return np.linalg.norm(y_at(x)) - (r0 + H * x)

            hi = max(1e-15, (tr - r0) / max(np.min(k), H))
            for _ in range(160):
                if residual(hi) <= 0:
                    break
                hi *= 2
            else:
                raise ValueError("Unable to bracket hinge return")
            lam = brentq(residual, 0, hi, xtol=max(1e-20, hi * 1e-13), rtol=1e-13)
            y = y_at(lam)
            normal = y / np.linalg.norm(y)
            p += lam * normal
            alpha += lam
        else:
            y = trial
        f = Q * y
        yield_residual = np.linalg.norm(y) - (1 + H * alpha)
        require(yield_residual <= 1e-8 * max(1, 1 + H * alpha), "Plastic consistency lost")
        require(
            np.linalg.norm(y - k * (z - p)) <= 1e-8 * max(1, np.linalg.norm(y)),
            "Return-map equilibrium failed",
        )
        work += float(0.5 * (previous_force + f) @ (d - previous))
        out.append(
            {
                "deformations": d,
                "generalized_forces": f,
                "normalized_yield_radius": 1 + H * alpha,
                "yield_residual": yield_residual,
                "plastic_increment_J": lam,
                "accumulated_plastic_multiplier_J": alpha,
                "plastic_deformations": p / Q,
                "elastic_energy_J": 0.5 * np.sum(y * y / k),
                "isotropic_hardening_energy_J": 0.5 * H * alpha**2,
                "plastic_dissipation_J": alpha,
                "trapezoidal_external_work_J": work,
            }
        )
        previous = d
        previous_force = f
    return plain(
        {
            "history": out,
            "yielded_steps": sum(r["plastic_increment_J"] > 0 for r in out),
            "scope": "Local associative generalized plastic hinge with diagonal elasticity, smooth ellipsoidal interaction and isotropic hardening. No global nonlinear frame coupling, cyclic strength degradation or code calibration.",
        }
    )
