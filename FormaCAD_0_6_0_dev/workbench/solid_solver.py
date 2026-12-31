"""Heterogeneous 3-D isoparametric solid analysis with full Gauss integration.

Hex8 small-strain displacement elements. Full integration, anisotropy not
implied. No extrapolation of Gauss stresses to unsupported failure criteria.
"""

from __future__ import annotations
import itertools
import math
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, ArpackNoConvergence
from .core import require, integer, number, vector, InputError
from .fea import _material, _fixed, _solve, _von

SIGNS = np.array(
    [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float
)
GAUSS = list(itertools.product((-1 / math.sqrt(3), 1 / math.sqrt(3)), repeat=3))


def _shape(xi):
    factors = 1 + SIGNS * np.array(xi)
    N = np.prod(factors, axis=1) / 8
    d = np.column_stack([SIGNS[:, i] * factors[:, (i + 1) % 3] * factors[:, (i + 2) % 3] / 8 for i in range(3)])
    return N, d


def _B(g):
    B = np.zeros((6, 24))
    for i, (x, y, z) in enumerate(g):
        B[:, 3 * i : 3 * i + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [y, x, 0], [0, z, y], [z, 0, x]]
    return B


def hexahedral(
    nodes,
    elements,
    materials,
    fixed,
    loads=None,
    body_acceleration=None,
    temperature_K=None,
    reference_K=293.15,
    condition_check=True,
):
    require(isinstance(nodes, list) and 8 <= len(nodes) <= 20000, "Hex8 node budget")
    require(isinstance(elements, list) and 1 <= len(elements) <= 12000, "Hex8 element budget")
    require(isinstance(materials, dict) and 1 <= len(materials) <= 1000, "Material table")
    X = np.array([vector(p, 3, "node m", -1e5, 1e5) for p in nodes])
    n = len(X)
    mats = {}
    for key, m in materials.items():
        require(isinstance(key, str) and len(key) <= 80, "Material identifier")
        E = number(m["E_pa"], "Young modulus", 1, 1e14)
        nu = number(m["nu"], "Poisson ratio", -0.49, 0.49)
        C, _, _ = _material(E, nu)
        # Existing material helper returns the constitutive matrix.
        rho = number(m.get("density_kg_m3", 0), "density", 0, 1e6)
        alpha = number(m.get("alpha_per_K", 0), "thermal expansion", -1, 1)
        mats[key] = (C, rho, alpha)
    require(type(condition_check) is bool, "Condition check flag")
    accel = np.array(vector(body_acceleration or [0, 0, 0], 3, "body acceleration"))
    temp = None if temperature_K is None else np.array([number(t, "temperature", 0, 1e6) for t in temperature_K])
    require(temp is None or temp.shape == (n,), "Nodal temperature count")
    T0 = number(reference_K, "reference temperature", 0, 1e6)
    f = np.zeros(3 * n)
    fields = []
    ii = np.empty(len(elements) * 576, dtype=np.int32)
    jj = ii.copy()
    vv = np.empty(len(ii))
    seen = set()
    used = set()
    for ix, e in enumerate(elements):
        ids = np.array([integer(i, "element node", 0, n - 1) for i in e["nodes"]])
        require(ids.shape == (8,) and len(set(ids)) == 8, "Hex8 connectivity")
        key = tuple(sorted(ids))
        require(key not in seen, "Duplicate element")
        seen.add(key)
        used.update(ids)
        require(e["material"] in mats, "Unknown material")
        C, rho, alpha = mats[e["material"]]
        pts = X[ids]
        dofs = (ids[:, None] * 3 + np.arange(3)).ravel()
        ke = np.zeros((24, 24))
        fe = np.zeros(24)
        volume = 0.0
        sample = []
        min_det = math.inf
        max_cond = 0.0
        for xi in GAUSS:
            N, dN = _shape(xi)
            J = pts.T @ dN
            det = float(np.linalg.det(J))
            cond = float(np.linalg.cond(J))
            require(det > 1e-18 and cond < 1e8, "Inverted, collapsed or ill-conditioned Hex8 Jacobian")
            min_det = min(min_det, det)
            max_cond = max(max_cond, cond)
            grad = dN @ np.linalg.inv(J)
            B = _B(grad)
            ke += B.T @ C @ B * det
            eigenstrain = np.zeros(6)
            if temp is not None:
                eigenstrain[:3] = alpha * (N @ temp[ids] - T0)
            fe += B.T @ C @ eigenstrain * det + (N[:, None] * rho * accel).ravel() * det
            volume += det
            sample.append((B, eigenstrain, det))
        # Also reject inverted element corners and centre. This remains a
        # sampled Jacobian check, not a global positivity proof.
        for xi in [*SIGNS, [0, 0, 0]]:
            _, dN = _shape(xi)
            require(np.linalg.det(pts.T @ dN) > 1e-18, "Inverted Hex8 corner or centre")
        f[dofs] += fe
        sl = slice(ix * 576, (ix + 1) * 576)
        ii[sl] = np.repeat(dofs, 24)
        jj[sl] = np.tile(dofs, 24)
        vv[sl] = ke.ravel()
        fields.append((dofs, C, sample, volume, min_det, max_cond))
    require(len(used) == n, "Unconnected mesh nodes")
    for load in loads or []:
        i = integer(load["node"], "load node", 0, n - 1)
        f[3 * i : 3 * i + 3] += vector(load["force_N"], 3, "force N", -1e12, 1e12)
    K = sparse.coo_matrix((vv, (ii, jj)), shape=(3 * n, 3 * n)).tocsc()
    bc = _fixed(fixed, n, 3)
    free = np.array(sorted(set(range(3 * n)) - set(bc)), dtype=int)
    condition = None
    if condition_check and free.size:
        A = K[free, :][:, free]
        diag = A.diagonal()
        require(np.all(diag > 0), "Nonpositive stiffness diagonal")
        D = sparse.diags(1 / np.sqrt(diag))
        A = D @ A @ D
        try:
            if free.size <= 150:
                ev = np.linalg.eigvalsh(A.toarray())
                lo, hi = float(ev[0]), float(ev[-1])
            else:
                lo = float(eigsh(A, k=1, which="SA", tol=1e-6, maxiter=3000, return_eigenvectors=False)[0])
                hi = float(eigsh(A, k=1, which="LA", tol=1e-6, maxiter=3000, return_eigenvectors=False)[0])
        except (ArpackNoConvergence, RuntimeError, ValueError) as exc:
            raise InputError("Stiffness definiteness not resolved") from exc
        require(lo > 1e-10 and hi / lo < 1e10, "Mechanism or severely ill-conditioned stiffness")
        condition = hi / lo
    u, residual, free = _solve(K, f, bc)
    out = []
    strain_energy = 0.0
    for dofs, C, samples, volume, mindet, maxcond in fields:
        gp = []
        for B, eth, det in samples:
            e = B @ u[dofs] - eth
            s = C @ e
            strain_energy += 0.5 * float(e @ s) * det
            gp.append({"elastic_strain": e, "stress_pa": s, "von_mises_pa": _von(s)})
        out.append(
            {
                "volume_m3": volume,
                "min_gauss_jacobian": mindet,
                "max_gauss_jacobian_condition": maxcond,
                "gauss_points": gp,
            }
        )
    return {
        "displacements_m": u.reshape(-1, 3),
        "reactions_N": residual.reshape(-1, 3),
        "free_residual_N": float(np.linalg.norm(residual[free])),
        "strain_energy_J": strain_energy,
        "equilibrated_force_N": np.sum((residual + f).reshape(-1, 3), axis=0),
        "scaled_stiffness_condition_estimate": condition,
        "elements": out,
        "scope": "multi-material small-strain full-integration Hex8; sampled Jacobian quality checks, no contact or material nonlinearities",
    }
