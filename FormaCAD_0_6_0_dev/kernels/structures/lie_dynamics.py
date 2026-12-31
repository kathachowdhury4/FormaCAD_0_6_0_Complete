"""Implicit spatial-momentum midpoint integration on SO(3).

Full symmetric positive-definite body inertias are rotated into the spatial
frame at the midpoint; the angular momentum update includes gyroscopic
coupling without the singular absolute rotation chart. Elastic rod frames only.
"""

from __future__ import annotations

import logging
from typing import Callable
import numpy as np
from scipy.optimize import root
from scipy.spatial.transform import Rotation
from kernels.structures.engine import plain
from kernels.structures.finite_rotation_path import RotationPathSystem
from kernels.structures.schema import items, num, require, vector

LOG = logging.getLogger(__name__)


def _inertia(values: list) -> np.ndarray:
    """Validate physically realizable symmetric positive definite inertia."""
    A = np.array([vector(v, 3, "body inertia kg m²", -1e15, 1e15) for v in items(values, "inertia rows", 3, 3)])
    require(np.allclose(A, A.T, rtol=1e-10, atol=1e-12), "Inertia must be symmetric")
    eig = np.linalg.eigvalsh(A)
    require(eig[0] > 0 and eig[-1] <= eig[0] + eig[1] + 1e-10 * eig[-1], "Invalid principal mass moments")
    return A


def _orientation(rot: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Apply the spatial exponential increment."""
    return Rotation.from_rotvec(delta).as_matrix() @ rot


def _kinetic(rot: np.ndarray, p: np.ndarray, L: np.ndarray, m: np.ndarray, I: np.ndarray) -> float:
    """Translational plus full rotational kinetic energy."""
    J = rot @ I @ np.swapaxes(rot, -1, -2)
    omega = np.linalg.solve(J, L[..., None])[..., 0]
    return float(0.5 * np.sum(p * p / m[:, None]) + 0.5 * np.sum(L * omega))


def _step(
    rot: np.ndarray,
    pos: np.ndarray,
    p: np.ndarray,
    L: np.ndarray,
    m: np.ndarray,
    I: np.ndarray,
    fixed: np.ndarray,
    dt: float,
    force_eval: Callable,
    tol: float,
    krylov: bool = False,
) -> tuple:
    """Solve one fully coupled midpoint momentum increment on a local chart."""
    n = len(pos)
    free = np.flatnonzero(~fixed.ravel())
    J = rot @ I @ np.swapaxes(rot, -1, -2)
    omega = np.linalg.solve(J, L[..., None])[..., 0]
    guess = np.c_[p / m[:, None], omega] * dt
    guess[fixed] = 0.0
    require(len(free) > 0, "All dynamic coordinates restrained")
    # Scale unknown translations and rotations by their initial increment scales.
    qscale = np.maximum(np.abs(guess), 1e-4)
    # Each momentum residual is nondimensionalized by inertia and the step.
    mscale = np.c_[np.repeat(m[:, None], 3, axis=1), np.repeat(np.linalg.norm(I, axis=(1, 2))[:, None], 3, axis=1)] / dt
    mscale = np.maximum(mscale * qscale, 1e-10)

    def state(x: np.ndarray) -> tuple:
        q = np.zeros((n, 6))
        q.ravel()[free] = x * qscale.ravel()[free]
        require(np.max(np.linalg.norm(q[:, 3:], axis=1)) < 1.2, "Rotation increment too large: reduce dt")
        midrot = _orientation(rot, q[:, 3:] / 2)
        midpos = pos + q[:, :3] / 2
        Jmid = midrot @ I @ np.swapaxes(midrot, -1, -2)
        p1 = 2 * m[:, None] * q[:, :3] / dt - p
        L1 = 2 * (Jmid @ (q[:, 3:, None] / dt))[..., 0] - L
        # Fixed rotations are all constrained or all free per node.
        p1[fixed[:, :3]] = 0.0
        L1[fixed[:, 3:]] = 0.0
        F, T, energy = force_eval(midpos, midrot)
        residual = np.c_[p1 - p - dt * F, L1 - L - dt * T]
        return q, p1, L1, residual, energy

    def residual(x: np.ndarray) -> np.ndarray:
        return (state(x)[3] / mscale).ravel()[free]

    if krylov:
        solution = root(
            residual,
            (guess / qscale).ravel()[free],
            method="krylov",
            options={"fatol": tol, "maxiter": 100, "line_search": "armijo"},
        )
    else:
        solution = root(
            residual,
            (guess / qscale).ravel()[free],
            method="hybr",
            options={"xtol": tol, "maxfev": max(100, 6 * len(free))},
        )
    q, p1, L1, res, energy = state(solution.x)
    err = float(np.max(abs((res / mscale).ravel()[free])))
    require(err < max(1e-7, 20 * tol), "Coupled midpoint solve failed; reduce dt")
    return pos + q[:, :3], _orientation(rot, q[:, 3:]), p1, L1, err, res, energy


def so3_frame_dynamics(
    project: dict,
    masses: dict,
    inertias: dict,
    dt: float,
    load_factors: list[float],
    initial_velocity: dict | None = None,
    initial_omega: dict | None = None,
    tolerance: float = 1e-9,
) -> dict:
    """Elastic spatial frame time integration with full tensor inertia.

    The project is the same explicit SO(3) rod format as the static solver.
    Nodal translational masses and inertia tensors are explicit (not consistent
    distributed inertia); force and torque patterns are midpoint interpolated.
    """
    sy = RotationPathSystem(project, True)
    require(
        all(not np.any(np.isfinite(e.rod.yield_limit)) for e in sy.elements),
        "Dynamic SO(3) solver currently elastic",
    )
    ids = sy.ids
    n = len(ids)
    require(
        isinstance(masses, dict)
        and set(masses) == set(ids)
        and isinstance(inertias, dict)
        and set(inertias) == set(ids),
        "Explicit mass and full inertia for each node required",
    )
    m = np.array([num(masses[k], "mass kg", 1e-10, 1e15) for k in ids])
    I = np.array([_inertia(inertias[k]) for k in ids])
    fixed = np.zeros((n, 6), bool)
    fixed.ravel()[sy.fixed] = True
    require(
        all(v in (0, 3) for v in fixed[:, 3:].sum(axis=1)),
        "Full rotational restraint or free rotation required",
    )
    require(len(sy.free) <= 96, "Implicit midpoint free DOF budget 96")
    h = num(dt, "time step", 1e-7, 10)
    tol = num(tolerance, "tolerance", 1e-12, 1e-6)
    f = vector(load_factors, len(items(load_factors, "time load factors", 1001, 2)), "factor", -1e6, 1e6)
    require(len(f) * len(sy.elements) * len(sy.free) <= 150000, "Dynamic work budget")
    pos = sy.X.copy()
    rot = sy.rot.copy()

    def velocities(data: dict | None) -> np.ndarray:
        if data is None:
            return np.zeros((n, 3))
        require(isinstance(data, dict) and set(data) <= set(ids), "Unknown initial velocity node")
        return np.array([vector(data.get(k, [0, 0, 0]), 3, "velocity", -1e6, 1e6) for k in ids])

    v = velocities(initial_velocity)
    w = velocities(initial_omega)
    require(
        not np.any(v[fixed[:, :3]]) and not np.any(w[fixed[:, 3:]]),
        "Initial velocity on restrained coordinate",
    )
    p = m[:, None] * v
    L = (I @ w[..., None])[..., 0]
    history = []
    q0 = np.zeros(sy.N)

    def force_at(x: np.ndarray, R: np.ndarray, lam: float) -> tuple:
        sy.pos = x
        sy.rot = R
        e = sy.evaluate(q0, lam, 2e-5)
        force = -(e[0] / sy.scale).reshape(n, 6)
        return force[:, :3], force[:, 3:], e[4]

    def record(i: int, error: float, reaction: np.ndarray) -> None:
        _, _, energy = force_at(pos, rot, f[i])
        history.append(
            {
                "time_s": i * h,
                "positions_m": pos.copy(),
                "orientation_quaternions_xyzw": Rotation.from_matrix(rot).as_quat(),
                "velocity_m_s": p / m[:, None],
                "angular_momentum_Nms": L.copy(),
                "angular_velocity_rad_s": np.linalg.solve(rot @ I @ np.swapaxes(rot, -1, -2), L[..., None])[..., 0],
                "kinetic_energy_J": _kinetic(rot, p, L, m, I),
                "strain_energy_J": energy,
                "scaled_momentum_residual": error,
                "constraint_impulse_Ns_Nms": reaction,
            }
        )

    record(0, 0.0, np.zeros((n, 6)))
    for i in range(1, len(f)):
        lam = (f[i - 1] + f[i]) / 2

        def midpoint(x: np.ndarray, R: np.ndarray) -> tuple:
            return force_at(x, R, lam)

        pos, rot, p, L, err, reaction, _ = _step(rot, pos, p, L, m, I, fixed, h, midpoint, tol)
        reaction[~fixed] = 0.0
        record(i, err, reaction)
    LOG.info("SO3 frame midpoint integrated %s samples", len(history))
    return plain(
        {
            "nodes": ids,
            "history": history,
            "max_scaled_momentum_residual": max(r["scaled_momentum_residual"] for r in history),
            "scope": "Coupled elastic finite-rotation rod dynamics, spatial momentum midpoint, lumped masses and full body inertias; finite work budget, no coupled shells/solids or plasticity",
        }
    )


def so3_rigid_body(inertia: list, omega_body: list[float], torque_spatial: list[float], dt: float, steps: int) -> dict:
    """Free rigid body Euler-top integration in spatial momentum coordinates."""
    I = _inertia(inertia)[None, :, :]
    w = np.array(vector(omega_body, 3, "initial omega", -1e6, 1e6))[None, :]
    T = np.array(vector(torque_spatial, 3, "spatial torque", -1e15, 1e15))[None, :]
    h = num(dt, "dt", 1e-8, 10)
    count = int(num(steps, "steps", 1, 2000))
    require(type(steps) is int, "Integer steps required")
    m = np.ones(1)
    pos = np.zeros((1, 3))
    rot = np.eye(3)[None, :, :]
    p = np.zeros((1, 3))
    L = (I @ w[..., None])[..., 0]
    fixed = np.array([[True, True, True, False, False, False]])
    history = []

    def force(x: np.ndarray, R: np.ndarray) -> tuple:
        return np.zeros_like(x), T, 0.0

    for i in range(count + 1):
        body = np.swapaxes(rot, -1, -2) @ L[..., None]
        history.append(
            {
                "time_s": h * i,
                "orientation_quaternion_xyzw": Rotation.from_matrix(rot).as_quat()[0],
                "spatial_momentum": L[0].copy(),
                "body_omega_rad_s": np.linalg.solve(I, body)[0, :, 0],
                "kinetic_energy_J": _kinetic(rot, p, L, m, I),
            }
        )
        if i < count:
            pos, rot, p, L, _, _, _ = _step(rot, pos, p, L, m, I, fixed, h, force, 1e-10)
    return plain(
        {
            "history": history,
            "scope": "SO(3) midpoint full-inertia rigid body torque integration; energy error is numerical, not exactly energy conserving",
        }
    )
