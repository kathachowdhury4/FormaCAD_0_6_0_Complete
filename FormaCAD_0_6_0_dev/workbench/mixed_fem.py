"""Mixed small-displacement spatial frame, tetrahedral and membrane FEM.

Frame nodes carry six DOFs; continuum nodes carry translations. Coincident
shared node IDs couple translations exactly, not shell/solid rotational ties.
SI units throughout; no large-displacement or material nonlinearity.
"""

from __future__ import annotations
import numpy as np
from scipy.linalg import eigvalsh
from .core import require, number, integer, vector
from .fea import _B, _material


def _frame_matrix(p, q, section):
    d = q - p
    L = float(np.linalg.norm(d))
    require(L > 1e-9, "Zero frame length")
    x = d / L
    up = np.array(vector(section["local_y"], 3, "local y direction"))
    y = up - x * (x @ up)
    require(np.linalg.norm(y) > 1e-9, "Local y parallel to frame")
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    R = np.vstack((x, y, z))
    E = number(section["E_pa"], "Young modulus", 1, 1e13)
    G = number(section["G_pa"], "shear modulus", 1, 1e13)
    A = number(section["area_m2"], "area", 1e-14, 1e4)
    Iy = number(section["Iy_m4"], "Iy", 1e-20, 1e8)
    Iz = number(section["Iz_m4"], "Iz", 1e-20, 1e8)
    J = number(section["J_m4"], "torsion constant", 1e-20, 1e8)
    k = np.zeros((12, 12))
    for idx, s in (([0, 6], E * A / L), ([3, 9], G * J / L)):
        k[np.ix_(idx, idx)] = s * np.array([[1, -1], [-1, 1]])
    # local v/rz and w/ry bending, opposite sign for w/ry.
    for idx, I, sign in (([1, 5, 7, 11], Iz, 1), ([2, 4, 8, 10], Iy, -1)):
        phi = 0.0
        if "shear_area_y_m2" in section and sign == 1:
            phi = 12 * E * I / (G * number(section["shear_area_y_m2"], "effective shear area y", 1e-14, 1e4) * L * L)
        if "shear_area_z_m2" in section and sign == -1:
            phi = 12 * E * I / (G * number(section["shear_area_z_m2"], "effective shear area z", 1e-14, 1e4) * L * L)
        block = (
            E
            * I
            / (L**3 * (1 + phi))
            * np.array(
                [
                    [12, sign * 6 * L, -12, sign * 6 * L],
                    [sign * 6 * L, (4 + phi) * L * L, -sign * 6 * L, (2 - phi) * L * L],
                    [-12, -sign * 6 * L, 12, -sign * 6 * L],
                    [sign * 6 * L, (2 - phi) * L * L, -sign * 6 * L, (4 + phi) * L * L],
                ]
            )
        )
        k[np.ix_(idx, idx)] = block
    T = np.zeros((12, 12))
    for i in range(0, 12, 3):
        T[i : i + 3, i : i + 3] = R
    return T.T @ k @ T, T, k


def _membrane(p, E, nu, thickness):
    a, b = p[1] - p[0], p[2] - p[0]
    L = np.linalg.norm(a)
    normal = np.cross(a, b)
    area = np.linalg.norm(normal) / 2
    require(L > 1e-9 and area > 1e-12 * max(L * L, np.linalg.norm(b) ** 2), "Degenerate membrane triangle")
    x = a / L
    z = normal / (2 * area)
    y = np.cross(z, x)
    R = np.vstack((x, y))
    local = (p - p[0]) @ R.T
    grad = np.linalg.inv(np.column_stack((np.ones(3), local)))[1:, :].T
    B = np.zeros((3, 6))
    T = np.zeros((6, 9))
    for i, (gx, gy) in enumerate(grad):
        B[:, 2 * i : 2 * i + 2] = [[gx, 0], [0, gy], [gy, gx]]
        T[2 * i : 2 * i + 2, 3 * i : 3 * i + 3] = R
    D = E / (1 - nu * nu) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    H = B @ T
    return thickness * area * H.T @ D @ H, H, D


def mixed_structure(nodes, elements, fixed, loads):
    require(isinstance(nodes, list) and 2 <= len(nodes) <= 100, "Mixed mesh node budget")
    X = np.array([vector(p, 3, "node m", -1e5, 1e5) for p in nodes])
    n = len(X)
    require(isinstance(elements, list) and 1 <= len(elements) <= 400, "Mixed element count")
    prepared = []
    beam_nodes = set()
    used = set()
    keys = set()
    for e in elements:
        kind = e["kind"]
        require(kind in ("frame", "tet", "membrane"), "Unsupported element")
        count = {"frame": 2, "tet": 4, "membrane": 3}[kind]
        require(isinstance(e["nodes"], list) and len(e["nodes"]) == count, "Connectivity count")
        idx = [integer(i, "connectivity", 0, n - 1) for i in e["nodes"]]
        key = (kind, tuple(sorted(idx)))
        require(len(set(idx)) == count and key not in keys, "Duplicate or degenerate element")
        keys.add(key)
        used.update(idx)
        prepared.append((e, kind, idx))
        if kind == "frame":
            beam_nodes.update(idx)
    require(len(used) == n, "Unused nodes")
    rot = {i: 3 * n + 3 * j for j, i in enumerate(sorted(beam_nodes))}
    nd = 3 * n + 3 * len(rot)
    require(nd <= 600, "Mixed system DOF budget")

    def dof(i, j):
        if j < 3:
            return 3 * i + j
        require(i in rot, "Rotation only available at frame nodes")
        return rot[i] + j - 3

    K = np.zeros((nd, nd))
    records = []
    for e, kind, idx in prepared:
        p = X[idx]
        m = e["material"]
        if kind == "frame":
            k, T, local = _frame_matrix(*p, m)
            ids = [dof(i, j) for i in idx for j in range(6)]
            extra = (T, local)
        else:
            E = number(m["E_pa"], "Young modulus", 1, 1e13)
            nu = number(m["nu"], "Poisson ratio", -0.49, 0.49)
            ids = [dof(i, j) for i in idx for j in range(3)]
            if kind == "tet":
                transform = np.column_stack((np.ones(4), p - p[0]))
                ell = max(np.linalg.norm(a - b) for a in p for b in p)
                volume = abs(float(np.linalg.det(transform))) / 6
                require(ell > 0 and volume > max(1e-30, ell**3 * 1e-10), "Degenerate tetrahedron")
                H = _B(np.linalg.inv(transform)[1:, :].T)
                D = _material(E, nu)[0]
                k = volume * H.T @ D @ H
                extra = (H, D)
            else:
                k, H, D = _membrane(p, E, nu, number(m["thickness_m"], "membrane thickness", 1e-8, 1e3))
                extra = (H, D)
        K[np.ix_(ids, ids)] += k
        records.append((kind, idx, ids, k, extra))
    require(isinstance(fixed, list) and 1 <= len(fixed) <= nd, "Constraint count")
    bc = {}
    for r in fixed:
        i = dof(integer(r["node"], "fixed node", 0, n - 1), integer(r["component"], "component", 0, 5))
        a = number(r.get("value", 0), "prescribed displacement or radians", -1e3, 1e3)
        require(i not in bc or bc[i] == a, "Conflicting prescribed values")
        bc[i] = a
    require(isinstance(loads, list) and len(loads) <= 2 * nd, "Load count")
    f = np.zeros(nd)
    for r in loads:
        f[dof(integer(r["node"], "load node", 0, n - 1), integer(r["component"], "component", 0, 5))] += number(
            r["value"], "force N or moment Nm", -1e15, 1e15
        )
    lock = np.array(sorted(bc))
    free = np.setdiff1d(np.arange(nd), lock)
    u = np.zeros(nd)
    u[lock] = [bc[i] for i in lock]
    if len(free):
        M = K[np.ix_(free, free)]
        diag = np.diag(M)
        require(np.all(diag > 0), "Unrestrained zero-stiffness DOF")
        scale = 1 / np.sqrt(diag)
        Ms = scale[:, None] * M * scale[None, :]
        spectrum = eigvalsh(Ms)
        require(spectrum[0] > 1e-12 * spectrum[-1], "Mechanism or ill-conditioned mixed stiffness")
        rhs = f[free] - K[np.ix_(free, lock)] @ u[lock]
        u[free] = scale * np.linalg.solve(Ms, scale * rhs)
    reaction = K @ u - f
    res = float(np.linalg.norm(reaction[free], ord=2))
    require(res <= 1e-7 * max(1.0, np.linalg.norm(f), np.linalg.norm(K @ u)), "Mixed-system equilibrium failure")
    out = []
    for kind, idx, ids, k, extra in records:
        ue = u[ids]
        row = {"kind": kind, "nodes": idx, "strain_energy_J": float(0.5 * ue @ k @ ue)}
        H, D = extra
        if kind == "frame":
            row["local_end_actions"] = D @ H @ ue
        else:
            row["stress_pa"] = D @ H @ ue
        out.append(row)
    return {
        "displacement_m": u[: 3 * n].reshape(n, 3),
        "rotation_rad": {str(i): u[j : j + 3] for i, j in rot.items()},
        "reaction_force_N": reaction[: 3 * n].reshape(n, 3),
        "reaction_moment_Nm": {str(i): reaction[j : j + 3] for i, j in rot.items()},
        "element_results": out,
        "free_residual": res,
        "strain_energy_J": float(0.5 * u @ K @ u),
        "scope": "linear spatial frame, tetrahedral continuum and membrane shared translations; membrane has no bending, no nonlinear shell/solid tie",
        "release_authorized": False,
    }
