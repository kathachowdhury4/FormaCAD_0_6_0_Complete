"""Connected cable chain and nonlinear multi-degree-of-freedom dynamics.
Elastic/plastic corotational bars, lumped nodal mass and committed material states."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.schema import require, num, integer, vector
from kernels.structures.nonlinear import Truss, solve_truss
from kernels.structures.engine import plain


def cable_chain(
    span: "float | int",
    sag: "float | int",
    area: "float | int",
    E: "float | int",
    weight_per_length: "float | int",
    segments: "int" = 20,
    pretension: "float | int" = 1000.0,
    load_steps: "int" = 15,
    additional_midspan_force: "float | int" = 0.0,
) -> "_sl_typing.Any":
    L = num(span, "span", 1e-6, 1e5)
    sag = num(sag, "initial sag", 1e-8, L)
    A = num(area, "area", 1e-9, 1e3)
    E = num(E, "E", 1e3, 1e13)
    w = num(weight_per_length, "weight N/m reference chord", 1e-8, 1e9)
    n = integer(segments, "segments", 4, 100)
    P = num(pretension, "initial tension", 1e-8, 1e12)
    nstep = integer(load_steps, "steps", 1, 200)
    extra = num(additional_midspan_force, "additional vertical downward force", 0, 1e12)
    require(P / (E * A) < 0.1, "Excess reference prestrain")
    x = np.linspace(0, L, n + 1)
    z = -4 * sag * (x / L) * (1 - x / L)
    X = np.column_stack((x, np.zeros(n + 1), z))
    nodes = [
        {"id": f"N{i}", "xyz": a.tolist(), "fix": [True, True, True] if i in (0, n) else [False, True, False]}
        for i, a in enumerate(X)
    ]
    loads = np.zeros(n + 1)
    bars = []
    for i in range(n):
        chord = np.linalg.norm(X[i + 1] - X[i])
        L0 = chord / (1 + P / (E * A))
        bars.append(
            {
                "id": f"B{i}",
                "i": f"N{i}",
                "j": f"N{i + 1}",
                "A": A,
                "E": E,
                "kind": "tension_only",
                "slack_length": float(L0),
            }
        )
        loads[i] += w * L0 / 2
        loads[i + 1] += w * L0 / 2
    loads[n // 2] += extra
    project = {
        "nodes": nodes,
        "bars": bars,
        "loads": [{"node": f"N{i}", "f": [0, 0, -float(q)]} for i, q in enumerate(loads)],
    }
    r = solve_truss(project, np.linspace(1 / nstep, 1, nstep).tolist(), max_iterations=80, max_cutbacks=8)
    final = r["history"][-1]
    xyz = X + np.array(final["u_m"])
    return plain(
        {
            "initial_xyz_m": X,
            "final_xyz_m": xyz,
            "total_weight_N": loads.sum(),
            "final_sag_m": -np.min(xyz[:, 2]),
            "history": r["history"],
            "scope": "Connected pin-jointed tension-only discretized cable, dead nodal weight, equal supports, initial parabolic sag and explicit pretension. Mesh and equilibrium qualification pending.",
        }
    )


def truss_time_history(
    project: "_sl_typing.Any",
    masses: "_sl_typing.Any",
    dt: "float | int",
    samples: "_sl_typing.Any",
    rayleigh_alpha: "float | int" = 0.0,
    rayleigh_beta: "float | int" = 0.0,
    max_iterations: "int" = 35,
) -> "_sl_typing.Any":
    sy = Truss(project)
    dt = num(dt, "time step", 1e-7, 10)
    require(2 <= len(samples) <= 3000, "Sample count")
    a = np.array(vector(samples, len(samples), "load factors", -1e5, 1e5))
    mi = integer(max_iterations, "iterations", 3, 100)
    f = sy.free
    require(isinstance(masses, dict) and set(masses) == set(sy.ids), "Explicit mass for every node")
    mass = np.repeat([num(masses[k], "nodal mass", 1e-8, 1e12) for k in sy.ids], 3)
    M = np.diag(mass[f])
    u = np.zeros(sy.N)
    v = np.zeros(len(f))
    state = [(0.0, 0.0) for _ in sy.bars]
    I, K, *_ = sy.evaluate(u, state)
    C = num(rayleigh_alpha, "alpha", 0, 1e4) * M + num(rayleigh_beta, "beta", 0, 1e4) * K[np.ix_(f, f)]
    require(np.min(linalg.eigvalsh(C)) >= -1e-8, "Damping not positive semidefinite")
    acc = linalg.solve(M, sy.F[f] * a[0] - I[f])
    out = [
        {
            "time_s": 0.0,
            "u": u.reshape(-1, 3).copy(),
            "velocity": v.copy(),
            "acceleration": acc.copy(),
            "residual": 0.0,
        }
    ]
    for i, mult in enumerate(a[1:], 1):
        pred = u[f] + dt * v + dt**2 * acc / 4
        vp = v + dt * acc / 2
        x = u.copy()
        x[f] = pred
        F = mult * sy.F[f]
        for j in range(mi):
            I, K, st, bars, springs, W = sy.evaluate(x, state)
            an = 4 * (x[f] - pred) / dt**2
            vn = vp + dt * an / 2
            R = M @ an + C @ vn + I[f] - F
            err = np.linalg.norm(R) / max(1, np.linalg.norm(F), np.linalg.norm(I[f]), np.linalg.norm(M @ an))
            if err < 1e-8:
                break
            Kf = K[np.ix_(f, f)] + 4 * M / dt**2 + 2 * C / dt
            step = linalg.solve(Kf, -R)
            x[f] += step
        else:
            raise ValueError("Nonlinear dynamic iteration failed")
        u, v, acc, state = x, vn, an, st
        out.append(
            {
                "time_s": i * dt,
                "u": u.reshape(-1, 3).copy(),
                "velocity": v.copy(),
                "acceleration": acc.copy(),
                "bars": bars,
                "springs": springs,
                "stored_energy_J": W,
                "residual": err,
                "iterations": j + 1,
            }
        )
    return plain(
        {
            "node_ids": sy.ids,
            "free_coordinates": f,
            "history": out,
            "scope": "Implicit Newmark multi-DOF corotational axial structure with lumped positive masses, dead nodal time loads, committed plastic state and fixed initial Rayleigh damping",
        }
    )
