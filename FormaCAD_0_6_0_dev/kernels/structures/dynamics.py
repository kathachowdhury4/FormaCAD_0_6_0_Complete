"""Bounded linear modal load-history response using CFDE Duhamel recurrence."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.schema import require, num, integer, vector, index_hash
from kernels.structures.engine import System, plain
from kernels.structures.reference_duhamel import duhamel


def time_history(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    dt: "float | int",
    multipliers: "_sl_typing.Any",
    node: "_sl_typing.Any",
    dof: "str" = "uz",
    damping: "float | int" = 0.02,
    modes: "int" = 6,
) -> "_sl_typing.Any":
    require(isinstance(case, str) and isinstance(node, str), "Case and node identifiers required")
    require(dof in ("ux", "uy", "uz"), "Monitored DOF must be translational")
    dt = num(dt, "time step seconds", 1e-6, 10)
    require(isinstance(multipliers, list) and 2 <= len(multipliers) <= 2001, "2–2001 time samples required")
    a = np.array(vector(multipliers, len(multipliers), "load multipliers", -1000, 1000))
    z = num(damping, "modal damping ratio", 0, 0.8)
    modes = integer(modes, "requested modes", 1, 20)
    sy = System(model)
    require(node in sy.nd, "Unknown monitored node")
    monitor = 6 * sy.nd[node] + ("ux", "uy", "uz").index(dof)
    require(monitor in sy.free, "Monitor DOF is restrained or inactive")
    cases = {c["id"]: c for c in sy.model["cases"]}
    comb = {c["id"]: c["factors"] for c in sy.model["combinations"]}
    require(case in cases or case in comb, "Unknown reference case")
    if case in cases:
        F = sy.load_case(cases[case])[0]
    else:
        F = sum((factor * sy.load_case(cases[k])[0] for k, factor in comb[case].items()), np.zeros(len(sy.K)))
    K = sy.Kf
    M = sy.M[np.ix_(sy.free, sy.free)]
    eig_m = linalg.eigvalsh(M)
    require(
        eig_m[0] > max(1e-14, eig_m[-1] * 1e-14),
        "Time history requires positive-definite free-DOF mass; excluded massless coordinates are not silently approximated",
    )
    w2, phi = linalg.eigh(K, M)
    require(np.all(w2 > 0), "Nonpositive dynamic eigenvalue")
    nm = min(modes, len(w2))
    w = np.sqrt(w2[:nm])
    require(np.min(w) * dt >= 1e-6, "Time step too small relative to lowest retained mode for recurrence")
    modal_force = phi[:, :nm].T @ F[sy.free]
    idx = int(np.where(sy.free == monitor)[0][0])
    u = np.zeros(len(a))
    for j in range(nm):
        u += phi[idx, j] * duhamel(a * modal_force[j], dt, 1.0, w2[j], z)
    require(np.isfinite(u).all(), "Dynamic recurrence produced nonfinite output")
    static = linalg.cho_solve(sy.factor, sy.D * F[sy.free]) * sy.D
    modal_static = float(phi[idx, :nm] @ (modal_force / w2[:nm]))
    base = float(static[idx])
    return plain(
        {
            "model_sha256": index_hash(sy.model),
            "reference_case": case,
            "node": node,
            "dof": dof,
            "dt_s": dt,
            "time_s": np.arange(len(a)) * dt,
            "multipliers": a,
            "displacement_m": u,
            "peak_abs_displacement_m": max(abs(u)),
            "modes_used": nm,
            "free_dofs": len(w2),
            "damping_ratio": z,
            "lowest_frequency_hz": w[0] / (2 * np.pi),
            "highest_retained_frequency_hz": w[-1] / (2 * np.pi),
            "reference_static_displacement_m": base,
            "retained_modal_static_displacement_m": modal_static,
            "static_monitor_relative_difference": abs(modal_static - base) / max(abs(base), 1e-12),
            "samples_per_highest_mode_period": 2 * np.pi / (w[-1] * dt),
            "scope": "Zero initial conditions, linear modal superposition, uniformly sampled piecewise-linear force multiplier, no base excitation; modal truncation and time-resolution diagnostics are advisory, not seismic qualification",
        }
    )
