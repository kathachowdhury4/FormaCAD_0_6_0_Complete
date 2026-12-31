"""Constrained reduced substructure equilibrium with hardening spring links.

Substructure stiffness matrices are supplied in a common consistent unit
system. General linear interface constraints are enforced exactly via a
nullspace; nonlinear conservative cubic links are assembled into the tangent.
"""

from __future__ import annotations
import numpy as np
from scipy.linalg import block_diag, null_space
from .core import number, integer, vector, require


def coupled_substructures(blocks, constraints, links, steps=10, residual_tolerance=1e-8, max_newton=40):
    require(isinstance(blocks, list) and 1 <= len(blocks) <= 20, "Substructure count")
    matrices = []
    forces = []
    sizes = []
    for b in blocks:
        require(isinstance(b["loads"], list) and 1 <= len(b["loads"]) <= 120, "Block size")
        n = len(b["loads"])
        f = np.array(vector(b["loads"], n, "block load", -1e15, 1e15))
        require(len(b["stiffness"]) == n, "Block stiffness dimensions")
        K = np.array([vector(r, n, "block stiffness", -1e18, 1e18) for r in b["stiffness"]])
        scale = max(1.0, float(np.linalg.norm(K, ord=np.inf)))
        require(np.max(abs(K - K.T)) <= 1e-12 * scale, "Symmetric block matrix required")
        K = (K + K.T) / 2
        require(np.linalg.eigvalsh(K)[0] >= -1e-10 * scale, "Block stiffness must be positive semidefinite")
        matrices.append(K)
        forces.append(f)
        sizes.append(n)
    nd = sum(sizes)
    require(nd <= 200, "Coupled DOF budget")
    offset = np.r_[0, np.cumsum(sizes)]
    K = block_diag(*matrices)
    f = np.concatenate(forces)

    def operator(terms):
        require(isinstance(terms, list) and 1 <= len(terms) <= nd, "Constraint/link term count")
        row = np.zeros(nd)
        for t in terms:
            b = integer(t["block"], "block index", 0, len(blocks) - 1)
            i = integer(t["dof"], "local DOF", 0, sizes[b] - 1)
            row[offset[b] + i] += number(t["coefficient"], "operator coefficient", -1e6, 1e6)
        require(np.linalg.norm(row) > 1e-12, "Zero constraint/link operator")
        return row

    require(isinstance(constraints, list) and len(constraints) < nd, "Constraint count")
    if constraints:
        A = np.array([operator(r["terms"]) for r in constraints])
        rhs = np.array([number(r.get("value", 0), "prescribed value", -1e6, 1e6) for r in constraints])
        row_norm = np.linalg.norm(A, axis=1)
        A = A / row_norm[:, None]
        rhs = rhs / row_norm
        require(np.linalg.matrix_rank(A) == len(A), "Redundant constraint rows")
        u0 = np.linalg.lstsq(A, rhs, rcond=None)[0]
        Z = null_space(A)
    else:
        A = np.zeros((0, nd))
        rhs = np.zeros(0)
        u0 = np.zeros(nd)
        Z = np.eye(nd)
    require(isinstance(links, list) and len(links) <= 300, "Nonlinear link count")
    B = np.array([operator(r["terms"]) for r in links]).reshape((-1, nd))
    k1 = np.array([number(r.get("linear_stiffness", 0), "link linear stiffness", 0, 1e18) for r in links])
    k3 = np.array([number(r.get("cubic_stiffness", 0), "link cubic stiffness", 0, 1e24) for r in links])
    initial = Z.T @ (K + B.T @ (k1[:, None] * B)) @ Z
    eig = np.linalg.eigvalsh(initial)
    require(eig[0] > 0 and eig[-1] / eig[0] < 1e12, "Constrained system singular or ill-conditioned at zero")
    count = integer(steps, "load steps", 1, 100)
    iterations = integer(max_newton, "Newton limit", 2, 60)
    tol = number(residual_tolerance, "relative residual tolerance", 1e-12, 1e-4)
    require(count * iterations * nd**2 <= 80_000_000, "Substructure work budget")
    z = np.zeros(Z.shape[1])
    history = []

    def eval_state(v, load):
        u = u0 * load + Z @ v
        d = B @ u
        spring = k1 * d + k3 * d**3
        net = K @ u + B.T @ spring - load * f
        J = Z.T @ (K + B.T @ ((k1 + 3 * k3 * d * d)[:, None] * B)) @ Z
        return u, d, spring, net, Z.T @ net, J

    for step in range(1, count + 1):
        load = step / count
        converged = False
        for iteration in range(1, iterations + 1):
            u, d, spring, net, r, J = eval_state(z, load)
            scale = max(1.0, float(np.max(abs(f * load))), float(np.max(abs(K @ u))), float(np.max(abs(B.T @ spring))))
            error = float(np.max(abs(r)))
            if error <= tol * scale:
                converged = True
                break
            delta = np.linalg.solve(J, -r)
            for ls in range(14):
                trial = z + delta * 0.5**ls
                if np.max(abs(eval_state(trial, load)[4])) < error:
                    z = trial
                    break
            else:
                break
        if not converged:
            return {"converged": False, "failed_step": step, "history": history, "release_authorized": False}
        # Physical constraint forces balance the net residual; original row
        # scaling restored before reporting the Lagrange multipliers.
        lm = np.linalg.lstsq(A.T, -net, rcond=None)[0] if len(A) else np.zeros(0)
        force_res = float(np.max(abs(net + A.T @ lm)))
        tie_res = float(np.max(abs(A @ u - load * rhs))) if len(A) else 0.0
        physical_lm = lm / row_norm if len(A) else lm
        history.append(
            {
                "load_factor": load,
                "block_displacements": [u[offset[i] : offset[i + 1]] for i in range(len(blocks))],
                "link_deformation": d,
                "link_force": spring,
                "constraint_multipliers": physical_lm,
                "equilibrium_residual": force_res,
                "constraint_residual": tie_res,
                "stored_energy": float(0.5 * u @ K @ u + np.sum(0.5 * k1 * d * d + 0.25 * k3 * d**4)),
                "iterations": iteration,
            }
        )
    return {
        "converged": True,
        "history": history,
        "scope": "supplied symmetric reduced substructure matrices, linear ties and conservative hardening links; no automatic frame/shell/solid mesh coupling or large rotations",
        "release_authorized": False,
    }
