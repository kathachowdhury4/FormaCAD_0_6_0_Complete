"""Small-strain isotropic continuum FE: CST plane stress/strain, constant-strain
tetrahedron. Consistent simplex body and boundary tractions; SI. No shells."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import obj, require, num, vector, items, indexed, index_hash, integer
from kernels.structures.sparse_core import Assembler, SparseSystem
from kernels.structures.engine import plain
import copy
import itertools


def elasticity(E: "_sl_typing.Any", nu: "_sl_typing.Any", mode: "_sl_typing.Any") -> "_sl_typing.Any":
    if mode == "plane_stress":
        return E / (1 - nu * nu) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    if mode == "plane_strain":
        return E / ((1 + nu) * (1 - 2 * nu)) * np.array([[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, (1 - 2 * nu) / 2]])
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[3:, 3:] = mu * np.eye(3)
    return D


def simplex(X: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
    dim = X.shape[1]
    centered = X - X[0]
    L = np.max(np.linalg.norm(centered, axis=1))
    require(L > 1e-8, "Degenerate simplex length")
    A = np.c_[np.ones(dim + 1), centered / L]
    det = np.linalg.det(A)
    require(abs(det) > 1e-9, "Degenerate or severely sliver simplex")
    G = np.linalg.inv(A)[1:, :] / L
    measure = abs(det) * L**dim / (2 if dim == 2 else 6)
    B = np.zeros((3 if dim == 2 else 6, dim * (dim + 1)))
    for j, g in enumerate(G.T):
        if dim == 2:
            x, y = g
            B[:, 2 * j : 2 * j + 2] = [[x, 0], [0, y], [y, x]]
        else:
            x, y, z = g
            B[:, 3 * j : 3 * j + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [y, x, 0], [0, z, y], [z, 0, x]]
    return measure, B, abs(det)


def stress_tensor(stress: "_sl_typing.Any", mode: "_sl_typing.Any", nu: "_sl_typing.Any") -> "_sl_typing.Any":
    if mode == "plane_stress":
        x, y, xy = stress
        z = 0
        return np.array([[x, xy, 0], [xy, y, 0], [0, 0, z]])
    if mode == "plane_strain":
        x, y, xy = stress
        z = nu * (x + y)
        return np.array([[x, xy, 0], [xy, y, 0], [0, 0, z]])
    x, y, z, xy, yz, zx = stress
    return np.array([[x, xy, zx], [xy, y, yz], [zx, yz, z]])


def solve_continuum(project: "_sl_typing.Any") -> "_sl_typing.Any":
    p = copy.deepcopy(project)
    obj(
        p,
        ("mode", "nodes", "elements", "materials", "loads", "body_acceleration", "tractions", "prescribed"),
        ("mode", "nodes", "elements", "materials"),
        "continuum",
    )
    mode = p["mode"]
    require(
        mode in ("plane_stress", "plane_strain", "solid"),
        "Continuum mode must be plane_stress, plane_strain or solid",
    )
    d = 3 if mode == "solid" else 2
    ns = items(p["nodes"], "nodes", 5000, d + 1)
    for n in ns:
        obj(n, ("id", "xyz", "fix"), ("id", "xyz"), "continuum node")
        n["xyz"] = vector(n["xyz"], d, "position", -1e5, 1e5)
        n["fix"] = n.get("fix", [False] * d)
        require(
            isinstance(n["fix"], list) and len(n["fix"]) == d and all(type(x) is bool for x in n["fix"]),
            "Invalid continuum restraint",
        )
    nd = indexed(ns, "node")
    ix = {k: i for i, k in enumerate(nd)}
    xyz = np.array([n["xyz"] for n in ns])
    fixed = [d * i + j for i, n in enumerate(ns) for j, f in enumerate(n["fix"]) if f]
    mats = items(p["materials"], "materials", 100, 1)
    for m in mats:
        obj(m, ("id", "E", "nu", "rho"), ("id", "E", "nu"), "continuum material")
        m["E"] = num(m["E"], "E", 1e4, 1e13)
        m["nu"] = num(m["nu"], "nu", -0.99, 0.499)
        m["rho"] = num(m.get("rho", 0), "density", 0, 1e5)
    mt = indexed(mats, "material")
    es = items(p["elements"], "elements", 20000, 1)
    indexed(es, "element")
    asm = Assembler(d * len(ns))
    el = {}
    used = set()
    faces = {}
    connectivity = set()
    F = np.zeros(d * len(ns))
    g = np.array(vector(p.get("body_acceleration", [0] * d), d, "body acceleration", -1000, 1000))
    for e in es:
        obj(e, ("id", "nodes", "material", "thickness"), ("id", "nodes", "material"), "simplex")
        ids = items(e["nodes"], "element nodes", d + 1, d + 1)
        require(
            all(isinstance(k, str) and k in nd for k in ids) and len(set(ids)) == len(ids),
            "Invalid simplex connectivity",
        )
        key = tuple(sorted(ids))
        require(key not in connectivity, "Duplicate simplex")
        connectivity.add(key)
        require(isinstance(e["material"], str) and e["material"] in mt, "Unknown continuum material")
        require(d == 2 or "thickness" not in e, "Solid tetrahedron cannot have thickness")
        t = num(e.get("thickness", 1), "thickness", 1e-7, 1e4) if d == 2 else 1.0
        D = elasticity(mt[e["material"]]["E"], mt[e["material"]]["nu"], mode)
        P = xyz[[ix[k] for k in ids]]
        measure, B, quality = simplex(P)
        vol = measure * t
        dof = np.array([d * ix[k] + j for k in ids for j in range(d)])
        asm.add(dof, vol * (B.T @ D @ B))
        F[dof] += np.tile(mt[e["material"]]["rho"] * vol * g / (d + 1), d + 1)
        used.update(ids)
        el[e["id"]] = (ids, dof, B, D, vol, quality, t, mt[e["material"]]["nu"])
        for face in itertools.combinations(ids, d):
            faces.setdefault(tuple(sorted(face)), []).append(e["id"])
    require(used == set(nd), "Isolated continuum node")
    require(all(len(v) <= 2 for v in faces.values()), "Nonmanifold continuum face")
    for r in items(p.get("loads", []), "nodal forces", 20000):
        obj(r, ("node", "f"), ("node", "f"), "continuum force")
        require(isinstance(r["node"], str) and r["node"] in nd, "Unknown load node")
        F[d * ix[r["node"]] : d * ix[r["node"]] + d] += vector(r["f"], d, "nodal force", -1e12, 1e12)
    for r in items(p.get("tractions", []), "boundary tractions", 20000):
        obj(r, ("nodes", "traction_pa"), ("nodes", "traction_pa"), "boundary traction")
        ids = items(r["nodes"], "face nodes", d, d)
        require(
            all(isinstance(k, str) and k in nd for k in ids) and len(set(ids)) == d,
            "Unknown or duplicate traction node",
        )
        face = tuple(sorted(ids))
        require(face in faces and len(faces[face]) == 1, "Traction must reference an exterior simplex face")
        traction = np.array(vector(r["traction_pa"], d, "traction", -1e12, 1e12))
        Y = xyz[[ix[k] for k in ids]]
        area = (
            np.linalg.norm(Y[1] - Y[0]) * el[faces[face][0]][6]
            if d == 2
            else np.linalg.norm(np.cross(Y[1] - Y[0], Y[2] - Y[0])) / 2
        )
        for k in ids:
            F[d * ix[k] : d * ix[k] + d] += traction * area / d
    pre = np.zeros_like(F)
    seen = set()
    for r in items(p.get("prescribed", []), "prescribed motion", 5000):
        obj(r, ("node", "u"), ("node", "u"), "prescribed motion")
        k = r["node"]
        require(isinstance(k, str) and k in nd and k not in seen, "Unknown or duplicate prescribed node")
        seen.add(k)
        vals = vector(r["u"], d, "prescribed motion", -0.5, 0.5)
        require(
            all(x == 0 or f for x, f in zip(vals, nd[k]["fix"], strict=False)),
            "Prescribed displacement needs a restraint",
        )
        pre[d * ix[k] : d * ix[k] + d] = vals
    K = asm.matrix()
    sys = SparseSystem(K, fixed)
    u, r, diag = sys.solve(F, pre)
    R = np.zeros_like(r)
    R[fixed] = r[fixed]
    forces = (R + F).reshape(-1, d)
    bal = forces.sum(0)
    moment = (xyz[:, 0] * forces[:, 1] - xyz[:, 1] * forces[:, 0]).sum() if d == 2 else np.cross(xyz, forces).sum(0)
    scale = max(1.0, np.linalg.norm(F), np.linalg.norm(R))
    require(
        np.linalg.norm(bal) < 1e-7 * scale
        and np.linalg.norm(moment) < 1e-7 * scale * (1 + np.max(np.linalg.norm(xyz, axis=1))),
        "Continuum equilibrium failed",
    )
    out = []
    for k, (ids, dof, B, D, vol, q, t, nu) in el.items():
        strain = B @ u[dof]
        stress = D @ strain
        S = stress_tensor(stress, mode, nu)
        principal = np.linalg.eigvalsh(S)[::-1]
        vm = np.sqrt(
            0.5
            * (
                (principal[0] - principal[1]) ** 2
                + (principal[1] - principal[2]) ** 2
                + (principal[2] - principal[0]) ** 2
            )
        )
        out.append(
            {
                "id": k,
                "nodes": ids,
                "strain": strain,
                "stress_pa": stress,
                "stress_tensor_pa": S,
                "principal_stress_pa": principal,
                "von_mises_pa": vm,
                "volume_m3": vol,
                "normalized_determinant": q,
                "strain_energy_J": 0.5 * vol * strain @ stress,
            }
        )
    return plain(
        {
            "model_sha256": index_hash(p),
            "mode": mode,
            "nodes": [
                {
                    "id": n["id"],
                    "xyz_m": n["xyz"],
                    "u_m": u[d * i : d * i + d],
                    "reaction_N": R[d * i : d * i + d],
                }
                for i, n in enumerate(ns)
            ],
            "elements": out,
            "solver": diag,
            "force_balance_N": bal,
            "moment_balance_Nm": moment,
            "strain_energy_J": 0.5 * u @ (K @ u),
            "scope": "Constant-strain isotropic linear simplex; no shell bending, contact, material plasticity or design qualification",
        }
    )


def rectangle_mesh(
    width: "float | int",
    height: "float | int",
    nx: "int",
    ny: "int",
    thickness: "float | int",
    E: "float | int",
    nu: "float | int",
    mode: "str" = "plane_stress",
    traction_pa: "float | int" = 1000,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    w = num(width, "width", 1e-5, 1e3)
    h = num(height, "height", 1e-5, 1e3)
    nx = integer(nx, "nx", 1, 70)
    ny = integer(ny, "ny", 1, 70)
    t = num(thickness, "thickness", 1e-7, 1e3)
    E = num(E, "E", 1e4, 1e13)
    nu = num(nu, "nu", -0.99, 0.499)
    q = num(traction_pa, "traction", -1e12, 1e12)
    require(mode in ("plane_stress", "plane_strain"), "Invalid rectangular mesh mode")

    def name(i: "_sl_typing.Any", j: "_sl_typing.Any") -> "_sl_typing.Any":
        return f"N{i}_{j}"

    nodes = [
        {"id": name(i, j), "xyz": [w * i / nx, h * j / ny], "fix": [i == 0, i == 0 and j == 0]}
        for i in range(nx + 1)
        for j in range(ny + 1)
    ]
    require(len(nodes) <= 5000, "Mesh node bound")
    es = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = name(i, j), name(i + 1, j), name(i + 1, j + 1), name(i, j + 1)
            for tri in ([a, b, c], [a, c, d]):
                es.append({"id": f"T{len(es) + 1}", "nodes": tri, "material": "M", "thickness": t})
    return {
        "mode": mode,
        "nodes": nodes,
        "elements": es,
        "materials": [{"id": "M", "E": E, "nu": nu, "rho": 0}],
        "tractions": [{"nodes": [name(nx, j), name(nx, j + 1)], "traction_pa": [q, 0]} for j in range(ny)],
    }
