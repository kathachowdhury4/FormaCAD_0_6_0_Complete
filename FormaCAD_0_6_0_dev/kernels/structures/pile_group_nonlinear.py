"""Rigid pile cap coupled to vertical flexural piles with nonlinear soil springs."""

import typing as _sl_typing

import numpy as np
from scipy import sparse, linalg
from kernels.structures.schema import require, num, integer, vector, items
from kernels.structures.engine import local_stiffness, plain
from kernels.structures.reference_frame3d import Frame3D
from kernels.structures.sparse_core import Assembler


def pile_group_nonlinear(
    piles: "_sl_typing.Any",
    cap_force: "_sl_typing.Any",
    cap_moment: "_sl_typing.Any",
    elements: "int" = 16,
    steps: "int" = 20,
    max_iterations: "int" = 50,
) -> "_sl_typing.Any":
    ne = integer(elements, "elements per pile", 3, 60)
    ns = integer(steps, "increments", 1, 100)
    mi = integer(max_iterations, "iterations", 5, 100)
    ps = items(piles, "piles", 20, 1)
    n = 6 + 6 * ne * len(ps)
    require(n <= 2406, "Pile group DOF budget")
    asm = Assembler(n)
    maps = []
    soil = []
    capF = np.r_[vector(cap_force, 3, "cap force"), vector(cap_moment, 3, "cap moment"), np.zeros(n - 6)]
    require(np.linalg.norm(capF) > 0, "Zero cap load")
    for i, p in enumerate(ps):
        xy = vector(p["xy"], 2, "pile head xy")
        x, y = xy
        L = num(p["length"], "length", 0.01, 1000)
        E = num(p["E"], "E", 1e4, 1e13)
        G = num(p["G"], "G", 1e3, 1e13)
        sec = {k: num(p[k], k, 1e-14, 1e6) for k in ("A", "Iy", "Iz", "J")}
        le = L / ne
        profile = items(p["soil_profile"], "soil profile", 100, 2)
        z = np.array([num(r["depth"], "depth", 0, L) for r in profile])
        require(z[0] == 0 and z[-1] == L and np.all(np.diff(z) > 0), "Soil depth profile covers pile")
        props = {
            k: np.array([num(r[k], k, 1e-6, 1e16) for r in profile])
            for k in ("lateral_k", "lateral_ultimate", "axial_k", "axial_ultimate", "torsion_k")
        }
        toeK = num(p["toe_k"], "toe stiffness", 1e-6, 1e16)
        toeQ = num(p["toe_ultimate"], "toe ultimate", 1e-6, 1e15)
        ker = Frame3D()
        ker.node(x, y, 0.0)
        ker.node(x, y, -le)
        j = ker.member(0, 1, E, G, sec["A"], sec["Iy"], sec["Iz"], sec["J"], rho=0.0)
        T, _ = ker._T(ker.elems[j])
        ke = T.T @ local_stiffness({"E": E, "G": G, **sec, "rel": False}, le, "frame", "euler", sec) @ T
        # head translation = cap translation + omega cross head offset
        head = np.eye(6)
        head[:3, 3:] = [[0, 0, -y], [0, 0, x], [y, -x, 0]]
        offset = 6 + i * ne * 6

        def local_map(
            j: "_sl_typing.Any", *, head: "_sl_typing.Any" = head, offset: "_sl_typing.Any" = offset
        ) -> "tuple[_sl_typing.Any, ...]":
            if j == 0:
                return np.arange(6), head
            return np.arange(offset + 6 * (j - 1), offset + 6 * j), np.eye(6)

        for j in range(ne):
            a, A = local_map(j)
            b, B = local_map(j + 1)
            Q = linalg.block_diag(A, B)
            asm.add(np.r_[a, b], Q.T @ ke @ Q)
        for j in range(ne + 1):
            a, A = local_map(j)
            depth = j * le
            weight = le * (0.5 if j in (0, ne) else 1.0)
            v = {k: float(np.interp(depth, z, r)) * weight for k, r in props.items()}
            soil.append((i, j, a, A, v, toeK if j == ne else 0.0, toeQ))
        maps.append((xy, L, T, ke, [local_map(j) for j in range(ne + 1)]))
    K = asm.matrix().tocsc()

    def evaluate(u: "_sl_typing.Any", tangent: "bool" = True) -> "tuple[_sl_typing.Any, ...]":
        R = K @ u
        S = Assembler(n)
        rec = []
        for i, j, a, A, p, kt, qt in soil:
            w = A @ u[a]
            f = np.zeros(6)
            C = np.zeros((6, 6))
            # Radial p-y law with circular yield envelope, consistent tangent.
            r = np.linalg.norm(w[:2])
            k = p["lateral_k"]
            q = p["lateral_ultimate"]
            v = k * r / q
            if r < 1e-14:
                f[:2] = k * w[:2]
                C[:2, :2] = k * np.eye(2)
            else:
                g = np.tanh(v)
                normal = w[:2] / r
                f[:2] = q * g * normal
                C[:2, :2] = q * g / r * (np.eye(2) - np.outer(normal, normal)) + k * (1 - g * g) * np.outer(
                    normal, normal
                )
            k = p["axial_k"]
            q = p["axial_ultimate"]
            g = np.tanh(k * w[2] / q)
            f[2] = q * g
            C[2, 2] = k * (1 - g * g)
            if kt and w[2] < 0:
                g = np.tanh(kt * w[2] / qt)
                f[2] += qt * g
                C[2, 2] += kt * (1 - g * g)
            f[5] = p["torsion_k"] * w[5]
            C[5, 5] = p["torsion_k"]
            R[a] += A.T @ f
            if tangent:
                S.add(a, A.T @ C @ A)
            rec.append((i, j, w, f))
        return R, K + S.matrix() if tangent else None, rec

    u = np.zeros(n)
    R, J, _ = evaluate(u)
    require(np.all(J.diagonal() > 0), "Inactive coordinates in pile model")
    D = 1 / np.sqrt(J.diagonal())
    scale = max(1.0, np.linalg.norm(D * capF))
    history = []
    from scipy.sparse.linalg import spsolve

    for factor in np.linspace(1 / ns, 1, ns):
        for it in range(mi):
            R, J, rec = evaluate(u)
            res = factor * capF - R
            err = np.linalg.norm(D * res) / scale
            if err < 1e-8:
                break
            Q = sparse.diags(D)
            v = D * spsolve(Q @ J @ Q, D * res)
            require(np.all(np.isfinite(v)), "Pile tangent failure")
            for j in range(16):
                w = u + v / 2**j
                if np.linalg.norm(D * (factor * capF - evaluate(w, False)[0])) < np.linalg.norm(D * res):
                    u = w
                    break
            else:
                raise ValueError("Pile group line search failed; soil capacity may be exceeded")
        else:
            raise ValueError("Pile group did not converge")
        history.append(
            {
                "load_factor": factor,
                "cap_displacement_rotation": u[:6].copy(),
                "scaled_residual": err,
                "iterations": it + 1,
            }
        )
    out = []
    for i, (xy, L, T, ke, mp) in enumerate(maps):
        us = np.array([A @ u[a] for a, A in mp])
        rows = [
            {"depth_m": L * j / ne, "displacement_rotation": w, "soil_reaction": -f} for k, j, w, f in rec if k == i
        ]
        head_force = ke @ np.r_[us[0], us[1]]
        out.append({"pile": i + 1, "head_xy": xy, "head_actions_global": head_force[:6], "soil_nodes": rows})
    resultant = np.zeros(6)
    for i, j, w, f in rec:
        xy, L, *_ = maps[i]
        pos = np.r_[xy, -L * j / ne]
        resultant[:3] -= f[:3]
        resultant[3:] -= f[3:] + np.cross(pos, f[:3])
    err = np.linalg.norm(resultant + capF[:6]) / max(1, np.linalg.norm(capF[:6]))
    require(err < 1e-6, "Pile group global equilibrium")
    return plain(
        {
            "history": history,
            "piles": out,
            "soil_resultant": resultant,
            "global_equilibrium_ratio": err,
            "scope": "Rigid cap and elastic vertical 3D frame piles with independent radial p-y, axial t-z, compression-only q-z toe, and torsional soil springs. Supplied depth curves, no group soil interaction, consolidation, lateral spreading or code capacity.",
        }
    )
