"""Matrix-free coupled SO(3) dynamic integration with adaptive step rollback."""

from __future__ import annotations
import logging
import numpy as np
from scipy.spatial.transform import Rotation
from kernels.structures.finite_rotation_path import RotationPathSystem, _strains
from kernels.structures.spatial_dynamics import section_response
from kernels.structures.lie_dynamics import _step, _inertia, _kinetic
from kernels.structures.schema import require, num, integer, items, vector, ModelError
from kernels.structures.engine import plain

LOG = logging.getLogger(__name__)


def adaptive_so3_dynamics(
    project: dict,
    masses: dict,
    inertias: dict,
    dt: float,
    load_factors: list,
    tolerance: float = 1e-8,
    max_subdivisions: int = 8,
) -> dict:
    """Matrix-free Newton–Krylov spatial momentum integrator, elastic rods.

    Step bisection rolls back both orientation and momentum. An explicit
    computational budget prevents unbounded work in the interactive service.
    """
    sy = RotationPathSystem(project, True)
    require(all(not np.any(np.isfinite(e.rod.yield_limit)) for e in sy.elements), "Elastic rod dynamics only")
    require(set(masses) == set(inertias) == set(sy.ids), "Mass/inertia coverage")
    n = len(sy.ids)
    m = np.asarray([num(masses[k], "mass", 1e-9, 1e15) for k in sy.ids])
    I = np.asarray([_inertia(inertias[k]) for k in sy.ids])
    fixed = np.zeros((n, 6), bool)
    fixed.ravel()[sy.fixed] = True
    require(all(v in (0, 3) for v in fixed[:, 3:].sum(axis=1)), "Rotations all free or all fixed")
    require(len(sy.free) <= 1500, "Dynamic coordinate budget 1500")
    h = num(dt, "time step", 1e-8, 10)
    tol = num(tolerance, "tolerance", 1e-12, 1e-6)
    maxcut = integer(max_subdivisions, "subdivision depth", 0, 12)
    f = vector(load_factors, len(items(load_factors, "load samples", 1001, 2)), "load factor", -1e6, 1e6)
    require(len(f) * len(sy.elements) <= 12000, "Element-step budget")
    cuts = 0
    evaluations = 0
    accepted = 0
    state = (sy.X.copy(), sy.rot.copy(), np.zeros((n, 3)), np.zeros((n, 3)))

    # state order follows _step: positions, orientation, linear and angular momentum
    def force_at(x: np.ndarray, R: np.ndarray, lam: float) -> tuple:
        nonlocal evaluations
        evaluations += 1
        require(evaluations * len(sy.elements) <= 2_000_000, "Dynamic force evaluation budget")
        internal = sy.spring * np.c_[x - sy.X, np.zeros((n, 3))].ravel()
        energy = 0.5 * np.dot(sy.spring, np.c_[x - sy.X, np.zeros((n, 3))].ravel() ** 2)
        for elem in sy.elements:
            rod = elem.rod
            dh = 1e-6 * np.tile([rod.L] * 3 + [1.0] * 3, 2)
            shifts = np.diag(dh)
            g = _strains(elem, x, R, np.vstack([np.zeros(12), shifts, -shifts]))
            J = ((g[1:13] - g[13:25]) / (2 * dh[:, None])).T
            stress, _, _, w, _ = section_response(rod, g[0], np.zeros(6))
            internal[rod.dofs] += rod.L * J.T @ stress
            energy += w
        external = sy.dead.reshape(n, 6).copy()
        external[:, :3] += (R @ sy.follower[..., None])[..., 0]
        external[:, 3:] += sy.moment + (R @ sy.follower_moment[..., None])[..., 0]
        net = lam * external - internal.reshape(n, 6)
        return net[:, :3], net[:, 3:], float(energy)

    def advance(old: tuple, a: float, b: float, timestep: float, depth: int) -> tuple:
        nonlocal cuts, accepted
        x, R, p, L = old
        try:
            nxt = _step(R, x, p, L, m, I, fixed, timestep, lambda xx, rr: force_at(xx, rr, (a + b) / 2), tol, True)
        except (ModelError, ValueError, np.linalg.LinAlgError, ZeroDivisionError) as exc:
            if depth >= maxcut:
                raise ModelError("Adaptive matrix-free dynamic increment failed") from exc
            cuts += 1
            mid = (a + b) / 2
            first, e1 = advance(old, a, mid, timestep / 2, depth + 1)
            last, e2 = advance(first, mid, b, timestep / 2, depth + 1)
            return last, max(e1, e2)
        accepted += 1
        return nxt[:4], nxt[4]

    history = []
    for i, lam in enumerate(f):
        error = 0.0
        if i:
            state, error = advance(state, f[i - 1], lam, h, 0)
        x, R, p, L = state
        _, _, W = force_at(x, R, lam)
        history.append(
            {
                "time_s": i * h,
                "positions_m": x.copy(),
                "orientation_quaternions_xyzw": Rotation.from_matrix(R).as_quat(),
                "linear_momentum_Ns": p.copy(),
                "angular_momentum_Nms": L.copy(),
                "kinetic_energy_J": _kinetic(R, p, L, m, I),
                "strain_energy_J": W,
                "scaled_momentum_residual": error,
            }
        )
    LOG.info("Adaptive SO3 dynamics: %s free DOFs, %s accepted substeps", len(sy.free), accepted)
    return plain(
        {
            "nodes": sy.ids,
            "free_dofs": len(sy.free),
            "history": history,
            "cutbacks": cuts,
            "accepted_substeps": accepted,
            "force_evaluations": evaluations,
            "max_scaled_momentum_residual": max(x["scaled_momentum_residual"] for x in history),
            "scope": "Elastic SO3 rod system, lumped full tensor inertia, matrix-free Newton Krylov, adaptive failed-step bisection; not general inelastic coupled continuum dynamics",
        }
    )
