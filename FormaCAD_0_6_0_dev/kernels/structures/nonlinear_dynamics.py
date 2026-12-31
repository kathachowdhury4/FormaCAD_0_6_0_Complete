"""Implicit Newmark nonlinear oscillator with committed bilinear plasticity and
optional unilateral contact. Explicit force or base acceleration input."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, vector, integer
from kernels.structures.nonlinear import law
from kernels.structures.engine import plain


def nonlinear_history(
    mass: "float | int",
    stiffness: "float | int",
    yield_force: "float | int",
    hardening: "float | int",
    dt: "float | int",
    samples: "_sl_typing.Any",
    damping_ratio: "float | int" = 0.05,
    excitation: "str" = "force",
    gap: "float | int" = None,
    contact_stiffness: "float | int" = 0.0,
    max_iterations: "int" = 35,
) -> "_sl_typing.Any":
    m = num(mass, "mass", 1e-9, 1e12)
    k = num(stiffness, "stiffness", 1e-6, 1e15)
    fy = num(yield_force, "yield force", 1e-6, 1e15)
    h = num(hardening, "isotropic hardening stiffness", 0, 1e15)
    dt = num(dt, "dt", 1e-8, 100)
    require(2 <= len(samples) <= 50000, "Sample bound")
    a = np.array(vector(samples, len(samples), "samples", -1e15, 1e15))
    require(excitation in ("force", "base_acceleration"), "Excitation type")
    F = a if excitation == "force" else -m * a
    c = 2 * num(damping_ratio, "damping ratio", 0, 2) * np.sqrt(k * m)
    kc = num(contact_stiffness, "contact stiffness", 0, 1e15)
    g = num(gap, "positive contact gap", 0, 1e8) if gap is not None else None
    require(kc == 0 or g is not None, "Gap required")
    mi = integer(max_iterations, "iterations", 3, 100)

    def restoring(u: "_sl_typing.Any", st: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        r, t, new = law(u, k, fy, h, 0, st)
        active = g is not None and u > g
        return r + (kc * (u - g) if active else 0), t + (kc if active else 0), new, active

    u = v = 0.0
    acc = F[0] / m
    st = (0.0, 0.0)
    _fprev = 0.0
    out = [[u, v, acc, 0, 0, False]]
    work = diss = 0.0
    maxerr = 0.0
    for p0, p in zip(F, F[1:], strict=False):
        pred = u + dt * v + dt * dt * acc / 4
        vpred = v + dt * acc / 2
        x = pred
        for _it in range(mi):
            r, t, new, contact = restoring(x, st)
            an = 4 * (x - pred) / dt**2
            vn = vpred + dt * an / 2
            R = m * an + c * vn + r - p
            scale = max(1, abs(p), abs(r), abs(m * an))
            if abs(R) <= 1e-9 * scale:
                break
            x -= R / (4 * m / dt**2 + 2 * c / dt + t)
        else:
            raise ValueError("Nonlinear time step did not converge")
        maxerr = max(maxerr, abs(R) / scale)
        work += (p + p0) * (x - u) / 2
        diss += c * dt * (v * v + vn * vn) / 2
        u, v, acc, st = x, vn, an, new
        out.append([u, v, acc, r, st[0], contact])
    return plain(
        {
            "time_s": np.arange(len(F)) * dt,
            "columns": ["u_m", "v_m_s", "a_m_s2", "restoring_N", "plastic_displacement_m", "contact_active"],
            "history": out,
            "input_work_J_trapezoidal": work,
            "viscous_dissipation_J_trapezoidal": diss,
            "max_equilibrium_residual": maxerr,
            "scope": "SDOF nonlinear implicit Newmark, bilinear isotropic hardening and optional unilateral stop; no general nonlinear multi-DOF dynamics",
        }
    )
