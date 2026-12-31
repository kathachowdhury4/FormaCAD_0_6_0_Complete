"""Compressible neo-Hookean total Lagrangian finite elements.
Material derivative exact, reference geometry quadrature, positive deformation Jacobian.
Dead reference nodal forces and proportional prescribed displacements."""

import typing as _sl_typing

import numpy as np
from scipy.sparse.linalg import spsolve
from kernels.structures.schema import require, num, integer, vector, items, indexed, obj, ModelError, index_hash
from kernels.structures.isoparametric import dimensions, quadrature, point_data
from kernels.structures.sparse_core import Assembler
from kernels.structures.engine import plain


def response(F: "_sl_typing.Any", mu: "_sl_typing.Any", lam: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
    J = np.linalg.det(F)
    require(J > 1e-8, "Nonpositive current volume Jacobian")
    H = np.linalg.inv(F).T
    I = np.eye(3)
    P = mu * F + (lam * np.log(J) - mu) * H
    A = (
        mu * np.einsum("ik,JL->iJkL", I, I)
        + lam * np.einsum("iJ,kL->iJkL", H, H)
        - (lam * np.log(J) - mu) * np.einsum("iL,kJ->iJkL", H, H)
    )
    W = mu / 2 * (np.sum(F * F) - 3) - mu * np.log(J) + lam / 2 * np.log(J) ** 2
    return P, A, W, J


def solve_hyperelastic(
    project: "_sl_typing.Any", steps: "int" = 8, tolerance: "float | int" = 1e-8, max_iterations: "int" = 40
) -> "_sl_typing.Any":
    p = project
    obj(
        p,
        ("mode", "nodes", "elements", "materials", "loads", "prescribed"),
        ("mode", "nodes", "elements", "materials"),
        "finite strain",
    )
    d = {"plane_strain": 2, "solid": 3}.get(p["mode"])
    require(d is not None, "Mode must be plane_strain or solid")
    ns = items(p["nodes"], "nodes", 1500, d + 1)
    nd = indexed(ns, "node")
    ix = {k: i for i, k in enumerate(nd)}
    X = np.array([vector(n["xyz"], d, "xyz", -1e4, 1e4) for n in ns])
    N = d * len(X)
    fixed = []
    F = np.zeros(N)
    pre = np.zeros(N)
    for i, n in enumerate(ns):
        f = n["fix"]
        require(isinstance(f, list) and len(f) == d and all(type(v) is bool for v in f), "Invalid fixity")
        fixed.extend(d * i + j for j, v in enumerate(f) if v)
    fixed = np.array(fixed, int)
    free = np.setdiff1d(np.arange(N), fixed)
    seen = set()
    for r in p.get("prescribed", []):
        k = r["node"]
        require(k in ix and k not in seen, "Repeated or unknown prescribed node")
        seen.add(k)
        D = np.arange(d * ix[k], d * ix[k] + d)
        v = np.array(vector(r["u"], d, "u", -1e4, 1e4))
        require(
            all(g in fixed or x == 0 for g, x in zip(D, v, strict=False)),
            "Prescribed displacement on free coordinate",
        )
        pre[D] = v
    for r in p.get("loads", []):
        k = r["node"]
        require(k in ix, "Unknown force node")
        F[d * ix[k] : d * ix[k] + d] += vector(r["f"], d, "force", -1e12, 1e12)
    mats = indexed(items(p["materials"], "materials", 100, 1), "material")
    rec = []
    used = set()
    for e in indexed(items(p["elements"], "elements", 3000, 1), "element").values():
        require(e["type"] in (("Q4", "Q8", "T3") if d == 2 else ("H8", "T4", "T10")), "Element mismatch")
        ed, n = dimensions(e["type"])
        ids = e["nodes"]
        require(len(ids) == n and len(set(ids)) == n and set(ids) <= set(ix), "Connectivity")
        a = [ix[k] for k in ids]
        used.update(a)
        M = mats[e["material"]]
        mu = num(M["mu"], "shear modulus", 1, 1e13)
        lam = num(M["lambda"], "first Lame parameter", 0, 1e14)
        thick = num(e.get("thickness", 1), "thickness", 1e-9, 1e4) if d == 2 else 1
        D = np.array([d * i + j for i in a for j in range(d)])
        gp = []
        for xi, w in quadrature(e["type"]):
            _, G, J, pos = point_data(e["type"], X[a], xi)
            gp.append((G, J * w * thick, pos))
        rec.append((e["id"], D, a, mu, lam, gp))
    require(used == set(range(len(ns))), "Isolated node")

    def assemble(u: "_sl_typing.Any", need_output: "bool" = False) -> "tuple[_sl_typing.Any, ...]":
        I = np.zeros(N)
        A = Assembler(N)
        energy = 0.0
        rows = []
        minJ = np.inf
        for name, D, _a, mu, lam, gp in rec:
            U = u[D].reshape(-1, d)
            fe = np.zeros(len(D))
            K = np.zeros((len(D), len(D)))
            pts = []
            for G, w, pos in gp:
                H = np.eye(3)
                H[:d, :d] += U.T @ G
                P, C, W, J = response(H, mu, lam)
                minJ = min(minJ, J)
                energy += W * w
                fe += (G @ P[:d, :d].T).ravel() * w
                K += np.einsum("aJ,iJkL,bL->aibk", G, C[:d, :d, :d, :d], G).reshape(len(D), len(D)) * w
                if need_output:
                    pts.append(
                        {
                            "reference_xyz": pos,
                            "F": H,
                            "J": J,
                            "PK1_pa": P,
                            "cauchy_pa": P @ H.T / J,
                            "strain_energy_density": W,
                        }
                    )
            I[D] += fe
            A.add(D, K)
            if need_output:
                rows.append({"id": name, "gauss": pts})
        return I, A.matrix(), energy, minJ, rows

    nstep = integer(steps, "steps", 1, 500)
    tol = num(tolerance, "tolerance", 1e-12, 1e-4)
    mi = integer(max_iterations, "iterations", 2, 100)
    u = np.zeros(N)
    history = []
    for target in np.linspace(0, 1, nstep + 1)[1:]:
        v = u.copy()
        v[fixed] = target * pre[fixed]
        logs = []
        for j in range(mi):
            I, K, W, J, _ = assemble(v)
            R = I[free] - target * F[free]
            scale = max(1.0, np.linalg.norm(target * F), np.linalg.norm(I[fixed]))
            err = np.linalg.norm(R) / scale
            logs.append(err)
            if err < tol:
                break
            A = K[free, :][:, free]
            delta = spsolve(A, -R)
            require(np.isfinite(delta).all(), "Nonfinite Newton step")
            for trial in range(15):
                x = v.copy()
                x[free] += delta * 2.0 ** (-trial)
                try:
                    f, *_ = assemble(x)
                    e = np.linalg.norm(f[free] - target * F[free]) / scale
                except ModelError:
                    e = np.inf
                if e < err:
                    v = x
                    break
            else:
                raise ModelError("Finite-strain line search failed")
        else:
            raise ModelError("Finite-strain Newton iteration exhausted")
        u = v
        history.append({"factor": target, "iterations": logs, "min_J": J, "energy_J": W})
    I, K, W, J, rows = assemble(u, True)
    return plain(
        {
            "node_ids": list(nd),
            "displacements_m": u.reshape(-1, d),
            "reactions_N": (I - F).reshape(-1, d),
            "elements": rows,
            "history": history,
            "model_sha256": index_hash(p),
            "scope": "Total Lagrangian compressible neo-Hookean, dead load, no contact, no plasticity or incompressibility guarantee",
        }
    )
