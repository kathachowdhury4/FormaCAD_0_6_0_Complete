"""Unilateral normal contact plus elastoplastic tangential friction.
Penalty compliance and return mapping with Coulomb limit, path dependent."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, vector, items
from kernels.structures.engine import plain


def contact_history(
    normal_stiffness: "float | int",
    tangent_stiffness: "float | int",
    coefficient: "float | int",
    gap: "float | int",
    relative_displacements: "_sl_typing.Any",
) -> "_sl_typing.Any":
    kn = num(normal_stiffness, "normal stiffness", 1e-6, 1e16)
    kt = num(tangent_stiffness, "tangent stiffness", 1e-6, 1e16)
    mu = num(coefficient, "friction coefficient", 0, 5)
    g = num(gap, "initial normal separation", 0, 1e5)
    slip = np.zeros(2)
    out = []
    work = 0.0
    for q in items(relative_displacements, "path", 10000, 1):
        un, y, z = vector(q, 3, "normal and tangential motion", -1e5, 1e5)
        t = np.array([y, z])
        compression = max(0.0, -un - g)
        N = kn * compression
        trial = kt * (t - slip)
        norm = np.linalg.norm(trial)
        if N == 0:
            force = np.zeros(2)
            slip = t.copy()
            mode = "open"
        elif norm <= mu * N:
            force = trial
            mode = "stick"
        else:
            force = trial / norm * mu * N if norm > 0 else trial
            new = t - force / kt
            work += float(force @ (new - slip))
            slip = new
            mode = "slide"
        out.append(
            {
                "normal_force_N": N,
                "tangential_resisting_internal_N": force,
                "plastic_slip_m": slip.copy(),
                "state": mode,
                "friction_dissipation_J": work,
            }
        )
    return plain(
        {
            "history": out,
            "scope": "Prescribed relative contact path, penalty normal force, ideal Coulomb tangential return. Opening resets spring reference; not a general global contact solver.",
        }
    )


def slider_equilibrium(
    stiffness: "float | int",
    normal_load: "float | int",
    coefficient: "float | int",
    displacement_steps: "_sl_typing.Any",
    tangential_penalty: "float | int" = 1e9,
) -> "_sl_typing.Any":
    """One loaded slider connected to linear driving spring; solve equilibrium
    of stick/slip under imposed support deformation, commit friction state."""
    k = num(stiffness, "driving spring", 1e-6, 1e15)
    N = num(normal_load, "normal load", 0, 1e15)
    mu = num(coefficient, "coefficient", 0, 5)
    kt = num(tangential_penalty, "tangential stiffness", 1e-6, 1e16)
    limit = mu * N
    p = 0.0
    out = []
    W = 0.0
    for x in vector(displacement_steps, len(displacement_steps), "driving displacement", -1e5, 1e5):
        u = (k * x + kt * p) / (k + kt)
        f = kt * (u - p)
        if abs(f) > limit:
            f = np.sign(f) * limit
            u = x - f / k
            new = u - f / kt
            W += f * (new - p)
            p = new
            state = "slide"
        else:
            state = "stick"
        require(abs(k * (x - u) - f) < 1e-7 * max(1, abs(f)), "Slider residual")
        out.append(
            {
                "drive_m": x,
                "slider_m": u,
                "friction_N": f,
                "plastic_slip_m": p,
                "status": state,
                "dissipation_J": W,
            }
        )
    return plain(
        {
            "history": out,
            "scope": "Single slider, constant normal load, elastic driving spring and penalty friction regularization",
        }
    )
