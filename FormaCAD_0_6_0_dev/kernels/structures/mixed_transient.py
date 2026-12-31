"""Implicit coupled transient rods, membranes, hinges and solid T4s."""

from __future__ import annotations
import logging
import numpy as np
from scipy.spatial.transform import Rotation
from kernels.structures.finite_rotation_path import RotationPathSystem, _strains
from kernels.structures.spatial_dynamics import section_response
from kernels.structures.nonlinear_mixed import membrane_tangent, hinge_tangent, solid_tangent
from kernels.structures.hencky_plastic import plastic_tet
from kernels.structures.lie_dynamics import _step, _inertia, _kinetic
from kernels.structures.schema import obj, indexed, items, num, vector, integer, require, ModelError
from kernels.structures.engine import plain

LOG = logging.getLogger(__name__)


def mixed_nonlinear_transient(
    project: dict,
    masses: dict,
    inertias: dict,
    dt: float,
    load_factors: list,
    tolerance: float = 1e-8,
    max_subdivisions: int = 8,
) -> dict:
    """Coupled midpoint momentum via shared translations and offset tie moments.

    Rod resultant and optional logarithmic T4 plasticity use committed state
    as the start of a substep. Midpoint forces are trial updates; the end-point
    return is committed only after convergence. This is not an energy-exact
    integration of dissipative materials; shell membrane/hinge are elastic.
    """
    obj(
        project,
        ("nodes", "members", "shells", "hinges", "solids", "ties", "loads"),
        ("nodes", "members", "loads"),
        "mixed transient",
    )
    sy = RotationPathSystem({k: project[k] for k in ("nodes", "members", "loads")}, True)
    n = len(sy.ids)
    require(set(masses) == set(inertias) == set(sy.ids), "Nodal inertia coverage")
    mass = np.array([num(masses[k], "mass", 1e-10, 1e15) for k in sy.ids])
    inertia = np.array([_inertia(inertias[k]) for k in sy.ids])
    fixed = np.zeros((n, 6), bool)
    fixed.ravel()[sy.fixed] = True
    require(all(v in (0, 3) for v in fixed[:, 3:].sum(axis=1)), "Rotations all free or all fixed")
    require(len(sy.free) <= 1200, "Mixed dynamic free DOF budget")
    used = {i for e in sy.elements for i in (e.i, e.j)}
    rodnodes = used.copy()
    records = []
    names = {e.rod.name for e in sy.elements}
    plastic = {}
    for key, count in [("shells", 3), ("hinges", 4), ("solids", 4)]:
        for e in indexed(items(project.get(key, []), key, 500), "element").values():
            require(e["id"] not in names, "Duplicate element ID")
            names.add(e["id"])
            require(
                len(e["nodes"]) == count and len(set(e["nodes"])) == count and set(e["nodes"]) <= set(sy.ids),
                "Connectivity",
            )
            a = np.asarray([sy.ix[k] for k in e["nodes"]])
            used.update(a)
            if key == "shells":
                mat = (
                    num(e["E"], "E", 1, 1e15),
                    num(e["nu"], "nu", -0.9, 0.49),
                    num(e["thickness"], "thickness", 1e-9, 1e5),
                )
                kind = "membrane"
                fn = membrane_tangent
            elif key == "hinges":
                mat = (num(e["k"], "hinge k", 1e-8, 1e15),)
                kind = "hinge"
                fn = hinge_tangent
            elif "fy" in e:
                mat = (
                    num(e["E"], "E", 1, 1e15),
                    num(e["nu"], "nu", -0.9, 0.499),
                    num(e["fy"], "fy", 1e-8, 1e15),
                    num(e["H"], "H", 0, 1e15),
                )
                kind = "plastic"
                fn = plastic_tet
                plastic[e["id"]] = (np.zeros(6), 0.0)
            else:
                mat = (num(e["mu"], "mu", 1, 1e15), num(e["lambda"], "lambda", 0, 1e15))
                kind = "hyperelastic"
                fn = solid_tangent
            records.append((e["id"], a, kind, fn, mat))
    require(records and used == set(range(n)), "At least one coupled continuum element and no isolated nodes")
    require(all(np.all(fixed[i, 3:]) for i in used - rodnodes), "Continuum-only nodal rotation must be fixed")
    ties = []
    for e in indexed(items(project.get("ties", []), "ties", 500), "tie").values():
        require(e["id"] not in names and e["master"] in sy.ix and e["slave"] in sy.ix, "Tie IDs")
        names.add(e["id"])
        i, j = sy.ix[e["master"]], sy.ix[e["slave"]]
        require(i in rodnodes and j not in rodnodes, "Tie master rod and slave continuum")
        ties.append((i, j, num(e["stiffness"], "tie penalty", 1, 1e15)))
    h = num(dt, "time step", 1e-8, 10)
    tol = num(tolerance, "tolerance", 1e-12, 1e-6)
    depthlim = integer(max_subdivisions, "subdivisions", 0, 12)
    factors = vector(load_factors, len(items(load_factors, "factors", 1001, 2)), "factor", -1e6, 1e6)
    work = len(records) + len(sy.elements) + len(ties)
    require(len(factors) * work <= 12000, "Mixed transient step budget")
    rodstate = [np.zeros(6) for _ in sy.elements]
    evaluations = 0
    cuts = 0
    accepted = 0
    dissipated = 0.0

    def evaluate(x: np.ndarray, R: np.ndarray, lam: float) -> tuple:
        nonlocal evaluations
        evaluations += 1
        require(evaluations * work <= 1_000_000, "Mixed transient force work limit")
        u = np.c_[x - sy.X, np.zeros((n, 3))].ravel()
        I = sy.spring * u
        W = 0.5 * np.dot(sy.spring, u * u)
        trial = []
        newplastic = {}
        diss = 0.0
        for e, p in zip(sy.elements, rodstate, strict=True):
            h0 = 1e-6 * np.tile([e.rod.L] * 3 + [1.0] * 3, 2)
            dd = np.diag(h0)
            g = _strains(e, x, R, np.vstack([np.zeros(12), dd, -dd]))
            B = ((g[1:13] - g[13:25]) / (2 * h0[:, None])).T
            stress, _, pr, w, loss = section_response(e.rod, g[0], p)
            I[e.rod.dofs] += e.rod.L * B.T @ stress
            W += w
            diss += loss
            trial.append(pr)
        for name, a, kind, fn, mat in records:
            if kind == "plastic":
                f, _, ss, w, _, vol = fn(sy.X[a], x[a], plastic[name], mat, False)
                newplastic[name] = ss
                diss += mat[2] * (ss[1] - plastic[name][1]) * vol
            else:
                f, _, w, _ = fn(sy.X[a], x[a], *mat)
            D = (6 * a[:, None] + np.arange(3)).ravel()
            I[D] += f
            W += w
        for i, j, k in ties:
            arm = R[i] @ (sy.X[j] - sy.X[i])
            gap = x[j] - x[i] - arm
            f = k * gap
            I[6 * i : 6 * i + 3] -= f
            I[6 * i + 3 : 6 * i + 6] -= np.cross(arm, f)
            I[6 * j : 6 * j + 3] += f
            W += 0.5 * k * (gap @ gap)
        F = sy.dead.reshape(n, 6).copy()
        F[:, :3] += (R @ sy.follower[..., None])[..., 0]
        F[:, 3:] += sy.moment + (R @ sy.follower_moment[..., None])[..., 0]
        net = lam * F - I.reshape(n, 6)
        return net[:, :3], net[:, 3:], W, trial, newplastic, diss

    def advance(old: tuple, a: float, b: float, step: float, depth: int) -> tuple:
        nonlocal cuts, accepted, rodstate, plastic, dissipated
        x, R, p, L = old
        try:
            nxt = _step(
                R,
                x,
                p,
                L,
                mass,
                inertia,
                fixed,
                step,
                lambda xx, rr: evaluate(xx, rr, (a + b) / 2)[:3],
                tol,
                True,
            )
            _, _, _, trial, pp, dd = evaluate(nxt[0], nxt[1], b)
        except (ModelError, ValueError, np.linalg.LinAlgError, ZeroDivisionError) as exc:
            if depth == depthlim:
                raise ModelError("Mixed dynamic step failed") from exc
            cuts += 1
            mid = (a + b) / 2
            first, e1 = advance(old, a, mid, step / 2, depth + 1)
            last, e2 = advance(first, mid, b, step / 2, depth + 1)
            return last, max(e1, e2)
        rodstate = trial
        plastic = pp
        dissipated += dd
        accepted += 1
        return nxt[:4], nxt[4]

    state = (sy.X.copy(), sy.rot.copy(), np.zeros((n, 3)), np.zeros((n, 3)))
    history = []
    for i, f in enumerate(factors):
        err = 0.0
        if i:
            state, err = advance(state, factors[i - 1], f, h, 0)
        x, R, p, L = state
        _, _, W, *_ = evaluate(x, R, f)
        history.append(
            {
                "time_s": i * h,
                "positions_m": x.copy(),
                "orientation_quaternions_xyzw": Rotation.from_matrix(R).as_quat(),
                "linear_momentum_Ns": p.copy(),
                "angular_momentum_Nms": L.copy(),
                "kinetic_energy_J": _kinetic(R, p, L, mass, inertia),
                "stored_energy_J": W,
                "plastic_dissipation_J": dissipated,
                "max_solid_plastic_strain": max((a for _, a in plastic.values()), default=0.0),
                "scaled_momentum_residual": err,
            }
        )
    LOG.info("Mixed transient %s accepted steps, %s continuum elements", accepted, len(records))
    return plain(
        {
            "nodes": sy.ids,
            "history": history,
            "accepted_substeps": accepted,
            "cutbacks": cuts,
            "free_dofs": len(sy.free),
            "max_scaled_momentum_residual": max(h["scaled_momentum_residual"] for h in history),
            "scope": "Implicit coupled SO3 rod, elastic T3 membrane/hinge, hyperelastic or logarithmic J2 T4, finite-penalty ties, lumped inertia, endpoint history commit; not general shell/solid plasticity or energy-exact dissipative time integration",
        }
    )
