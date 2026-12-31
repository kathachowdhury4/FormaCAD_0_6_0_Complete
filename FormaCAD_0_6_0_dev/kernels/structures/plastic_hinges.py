"""Frame finite element augmented by nonlinear local end rotational springs.
Elastic members, bilinear isotropic hardening hinges, displacement history and
load reversal, consistent return mapping. Small displacement / elastic geometry."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.engine import System, plain
from kernels.structures.schema import require, num, integer, items
from kernels.structures.second_order import get_case


def hinge_frame(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    hinges: "_sl_typing.Any",
    load_factors: "_sl_typing.Any",
    iterations: "int" = 40,
    tolerance: "float | int" = 1e-8,
) -> "_sl_typing.Any":
    sy = System(model)
    require(all(e.kind == "frame" for e in sy.elements), "Frame-only model required")
    hs = items(hinges, "plastic hinges", 100, 1)
    n0 = len(sy.K)
    n = n0 + len(hs)
    require(n <= 800, "Augmented DOF limit")
    seen = set()
    links = []
    for j, r in enumerate(hs):
        key = (r["member"], r["local_dof"])
        require(
            key not in seen and key[0] in sy.el and type(key[1]) is int and key[1] in (3, 4, 5, 9, 10, 11),
            "Invalid or repeated local rotational end",
        )
        seen.add(key)
        k = num(r["stiffness"], "rotational stiffness", 1e-4, 1e16)
        y = num(r["yield_moment"], "yield moment", 1e-4, 1e15)
        h = num(r["hardening_modulus"], "hardening", 1e-4, k)
        e = sy.el[key[0]]
        B = np.zeros(n)
        B[e.dofs] = e.T[key[1]]
        B[n0 + j] = -1
        links.append((key, k, y, h, B))
    K = np.zeros((n, n))
    F0, fe, _ = get_case(sy, case)
    F = np.r_[F0, np.zeros(len(hs))]
    for e, f in zip(sy.elements, fe, strict=False):
        A = np.zeros((12, n))
        A[:, e.dofs] = e.T
        for j, (key, _, _, _, _) in enumerate(links):
            if key[0] == e.id:
                A[key[1], :] = 0
                A[key[1], n0 + j] = 1
        K += A.T @ e.k @ A
        F[e.dofs] -= e.T.T @ f
        F += A.T @ f
    free = np.r_[sy.free, np.arange(n0, n)]
    require(len(free) > 0, "No active DOFs")
    iterations = integer(iterations, "iterations", 2, 80)
    tol = num(tolerance, "tolerance", 1e-10, 1e-4)
    require(isinstance(load_factors, list) and 1 <= len(load_factors) <= 500, "Load history length limit")
    targets = [num(v, "load factor", -100, 100) for v in load_factors]
    u = np.zeros(n)
    state = np.zeros((len(hs), 2))
    initial = K.copy()
    for _, k, _, _, B in links:
        initial += k * np.outer(B, B)
    d = initial.diagonal()[free]
    require(np.all(d > 0), "Inactive augmented coordinate")
    D = 1 / np.sqrt(d)
    scale = max(1.0, np.linalg.norm(D * F[free]))
    history = []

    def trial(v: "_sl_typing.Any", old: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        res = K @ v
        Kt = K.copy()
        nextstate = old.copy()
        mom = []
        energy = 0.0
        for j, (key, k, y, h, B) in enumerate(links):
            theta = B @ v
            p, a = old[j]
            m = k * (theta - p)
            phi = abs(m) - (y + h * a)
            if phi > 0:
                dg = phi / (k + h)
                sgn = np.sign(m)
                p += dg * sgn
                a += dg
                m -= k * dg * sgn
                kt = k * h / (k + h)
                nextstate[j] = p, a
                energy += y * dg
            else:
                kt = k
            res += m * B
            Kt += kt * np.outer(B, B)
            mom.append(
                {
                    "member": key[0],
                    "local_dof": key[1],
                    "rotation_rad": theta,
                    "moment_Nm": m,
                    "plastic_rotation_rad": p,
                    "accumulated_plastic_rotation_rad": a,
                }
            )
        return res, Kt, nextstate, mom, energy

    plastic_work = 0.0
    for target in targets:
        for it in range(iterations):
            r, J, st, mom, w = trial(u, state)
            res = target * F - r
            err = np.linalg.norm(D * res[free]) / scale
            if err <= tol:
                break
            A = D[:, None] * J[np.ix_(free, free)] * D[None, :]
            try:
                step = D * linalg.solve(A, D * res[free], assume_a="pos")
            except linalg.LinAlgError as ex:
                raise ValueError("Hinge mechanism or unresolved tangent") from ex
            for j in range(15):
                v = u.copy()
                v[free] += step / 2**j
                if np.linalg.norm(D * (target * F - trial(v, state)[0])[free]) < np.linalg.norm(D * res[free]):
                    u = v
                    break
            else:
                raise ValueError("Plastic hinge line search failed")
        else:
            raise ValueError("Plastic hinge step did not converge")
        state = st
        plastic_work += w
        history.append(
            {
                "load_factor": target,
                "displacements": u[:n0].reshape(-1, 6),
                "hinges": mom,
                "plastic_dissipation_J": plastic_work,
                "scaled_residual": err,
                "iterations": it + 1,
            }
        )
    return plain(
        {
            "node_ids": sy.ids,
            "history": history,
            "scope": "Concentrated uncoupled moment-rotation bilinear hinges with isotropic hardening and elastic frame; no P-M interaction, geometric instability, brittle failure or code acceptance.",
        }
    )
