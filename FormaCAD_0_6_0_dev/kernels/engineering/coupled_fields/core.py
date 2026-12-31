"""Coupled-field models.

* piezo_bar_k31: length-extensional bar resonance f_r = 1/(2 L sqrt(rho s11E)) and antiresonance from IEEE Std 176
  relation k31^2/(1-k31^2) = (pi/2)(f_a/f_r) tan((pi/2)(f_a-f_r)/f_r).
* piezo_stack_static: multilayer stack free stroke n d33 V and blocked force from the stack stiffness.
* thermoelastic_bar: 1-D FEM bar with thermal strain alpha*dT(x), clamped or free ends; clamped uniform heating gives
  sigma = -E alpha dT exactly.
* thermoelastic_plate: Timoshenko bimetal curvature and a fully restrained plate stress E alpha dT/(1-nu).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from kernels.engineering.flow_core.errors import InputDataError


class CoupledFieldError(InputDataError):
    """Invalid coupled-field input."""


def piezo_bar_k31(length: float, rho: float, s11e: float, k31: float) -> dict:
    if length <= 0 or rho <= 0 or s11e <= 0 or not 0 < k31 < 1:
        raise CoupledFieldError("positive L, rho, s11E and 0 < k31 < 1 required")
    fr = 1 / (2 * length * math.sqrt(rho * s11e))
    lhs = k31**2 / (1 - k31**2)

    def g(fa: float) -> float:
        return (math.pi / 2) * (fa / fr) * math.tan((math.pi / 2) * (fa - fr) / fr) - lhs

    fa = brentq(g, fr * (1 + 1e-12), fr * 1.999)
    return {"f_r": fr, "f_a": fa, "k31_check": math.sqrt(lhs / (1 + lhs))}


def piezo_stack_static(n_layers: int, d33: float, voltage: float, area: float, thickness: float, s33e: float) -> dict:
    if n_layers < 1 or area <= 0 or thickness <= 0 or s33e <= 0:
        raise CoupledFieldError("invalid stack geometry")
    stroke = n_layers * d33 * voltage
    k = area / (s33e * n_layers * thickness)
    return {"free_stroke_m": stroke, "stiffness_N_per_m": k, "blocked_force_N": k * stroke}


def thermoelastic_bar(
    length: float,
    area: float,
    E: float,
    alpha: float,
    dT: np.ndarray | float,
    n_el: int = 50,
    clamped: tuple[bool, bool] = (True, True),
) -> dict:
    if length <= 0 or area <= 0 or E <= 0 or n_el < 1:
        raise CoupledFieldError("invalid bar")
    h = length / n_el
    dTe = np.broadcast_to(np.asarray(dT, float), (n_el,)).astype(float)
    K = np.zeros((n_el + 1, n_el + 1))
    f = np.zeros(n_el + 1)
    k = E * area / h
    for e in range(n_el):
        K[e : e + 2, e : e + 2] += k * np.array([[1, -1], [-1, 1]])
        ft = E * area * alpha * dTe[e]
        f[e] -= ft
        f[e + 1] += ft
    fixed = [i for i, c in zip((0, n_el), clamped, strict=True) if c] or [0]
    free = [i for i in range(n_el + 1) if i not in fixed]
    u = np.zeros(n_el + 1)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
    strain = np.diff(u) / h
    stress = E * (strain - alpha * dTe)
    return {"u": u, "stress": stress, "end_displacement": float(u[-1] - u[0])}


def thermoelastic_plate(E: float, nu: float, alpha: float, dT: float, layers: tuple | None = None) -> dict:
    """Restrained plate stress; with layers=((E1,a1,t1),(E2,a2,t2)) also the Timoshenko (1925) bimetal curvature."""
    if E <= 0 or not -1 < nu < 0.5:
        raise CoupledFieldError("invalid elastic constants")
    out = {"restrained_stress": -E * alpha * dT / (1 - nu)}
    if layers:
        (E1, a1, t1), (E2, a2, t2) = layers
        m, n, t = t1 / t2, E1 / E2, t1 + t2
        out["curvature_1_per_m"] = (6 * (a2 - a1) * dT * (1 + m) ** 2) / (
            t * (3 * (1 + m) ** 2 + (1 + m * n) * (m**2 + 1 / (m * n)))
        )
    return out
