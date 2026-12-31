"""Fixed-base shear building with elastic frame and parallel bilinear yielding fuses.
A research screening model, not a detailed fuse/component design standard."""

import typing as _sl_typing

import numpy as np
from scipy.linalg import solve
from kernels.structures.schema import require, num, vector
from kernels.structures.engine import plain


def fuse_response(
    masses: "_sl_typing.Any",
    story_heights: "_sl_typing.Any",
    frame_stiffness: "_sl_typing.Any",
    ground_acceleration: "_sl_typing.Any",
    dt: "float | int",
    fuses: "_sl_typing.Any" = None,
    alpha: "float | int" = 0.0,
    beta: "float | int" = 0.0,
) -> "_sl_typing.Any":
    n = len(masses)
    require(1 <= n <= 30, "Floor budget")
    m = np.array(vector(masses, n, "mass", 1e-3, 1e10))
    h = np.array(vector(story_heights, n, "height", 0.01, 100))
    k = np.array(vector(frame_stiffness, n, "story stiffness", 1.0, 1e14))
    require(2 <= len(ground_acceleration) <= 5000, "Record limit")
    ag = np.array(vector(ground_acceleration, len(ground_acceleration), "acceleration", -1000, 1000))
    dt = num(dt, "dt", 1e-5, 2)
    alpha = num(alpha, "alpha", 0, 1000)
    beta = num(beta, "beta", 0, 1000)
    fs = [None] * n if fuses is None else fuses
    require(len(fs) == n, "One fuse specification per story")
    kf = np.array([0 if f is None else num(f["stiffness"], "fuse stiffness", 1, 1e14) for f in fs])
    fy = np.array([0 if f is None else num(f["yield_force"], "fuse yield", 1, 1e14) for f in fs])
    H = np.array([0 if f is None else num(f["hardening"], "fuse hardening", 0, float(kf[i])) for i, f in enumerate(fs)])
    B = np.eye(n)
    for i in range(1, n):
        B[i, i - 1] = -1
    M = np.diag(m)
    K = B.T @ np.diag(k) @ B
    C = alpha * M + beta * K
    u = np.zeros(n)
    v = u.copy()
    a = -ag[0] * np.ones(n)
    p = u.copy()
    q = u.copy()
    work = damp = diss = 0.0
    peak = np.zeros(n)
    peakacc = np.zeros(n)
    base = 0.0
    history = []
    for i in range(1, len(ag)):
        up = u + dt * v + 0.25 * dt**2 * a
        vp = v + 0.5 * dt * a
        x = u.copy()
        F = -m * ag[i]
        for _ in range(50):
            d = B @ x
            trial = kf * (d - p)
            g = np.maximum(abs(trial) - fy - H * q, 0) / np.where(kf + H > 0, kf + H, 1)
            pn = p + g * np.sign(trial)
            qn = q + g
            s = kf * (d - pn)
            kt = np.where(g > 0, kf * H / np.where(kf + H > 0, kf + H, 1), kf)
            an = 4 / dt**2 * (x - up)
            vn = vp + 0.5 * dt * an
            res = F - K @ x - B.T @ s - C @ vn - M @ an
            scale = max(1, np.linalg.norm(F), np.linalg.norm(K @ x), np.linalg.norm(M @ an))
            err = np.linalg.norm(res) / scale
            if err < 1e-8:
                break
            x += solve(K + B.T @ np.diag(kt) @ B + 2 / dt * C + 4 / dt**2 * M, res, assume_a="pos")
        else:
            raise ValueError("Fuse time step failed to converge")
        du = x - u
        vv = 0.5 * (v + vn)
        work += 0.5 * (-m * ag[i - 1] + F) @ du
        damp += dt * (vv @ C @ vv)
        diss += fy @ g
        u, v, a, p, q = x, vn, an, pn, qn
        stored = 0.5 * (u @ K @ u + v @ M @ v + np.dot(kf, (B @ u - p) ** 2) + np.dot(H, q * q))
        peak = np.maximum(peak, abs(B @ u / h))
        peakacc = np.maximum(peakacc, abs(a + ag[i]))
        base = max(base, abs(k[0] * (B @ u)[0] + s[0]))
        history.append(
            {
                "time_s": i * dt,
                "story_drift_ratio": B @ u / h,
                "input_work_J": work,
                "stored_energy_J": stored,
                "plastic_dissipation_J": diss,
                "damping_dissipation_J": damp,
                "energy_balance_error_J": work - stored - diss - damp,
                "relative_equilibrium_error": err,
            }
        )
    return plain(
        {
            "peak_story_drift_ratio": peak,
            "peak_absolute_acceleration_m_s2": peakacc,
            "peak_base_shear_N": base,
            "plastic_dissipation_J": diss,
            "history": history,
            "scope": "One-direction lumped mass; small-displacement elastic frame plus bilinear yielding fuses with isotropic hardening. Energy defect is a time discretisation diagnostic, not qualification.",
        }
    )


def fuse_comparison(
    masses: "_sl_typing.Any",
    story_heights: "_sl_typing.Any",
    frame_stiffness: "_sl_typing.Any",
    ground_acceleration: "_sl_typing.Any",
    dt: "_sl_typing.Any",
    fuses: "_sl_typing.Any",
    alpha: "int | float" = 0.0,
    beta: "int | float" = 0.0,
) -> "_sl_typing.Any":
    args = dict(
        masses=masses,
        story_heights=story_heights,
        frame_stiffness=frame_stiffness,
        ground_acceleration=ground_acceleration,
        dt=dt,
        alpha=alpha,
        beta=beta,
    )
    base = fuse_response(**args)
    cand = fuse_response(**args, fuses=fuses)
    return plain(
        {
            "baseline": base,
            "candidate": cand,
            "comparison": {
                "baseline_peak_drift": base["peak_story_drift_ratio"],
                "candidate_peak_drift": cand["peak_story_drift_ratio"],
                "delta_peak_drift": np.array(cand["peak_story_drift_ratio"]) - base["peak_story_drift_ratio"],
                "delta_base_shear_N": cand["peak_base_shear_N"] - base["peak_base_shear_N"],
            },
            "retained": "baseline",
            "candidate_adopted": False,
        }
    )
