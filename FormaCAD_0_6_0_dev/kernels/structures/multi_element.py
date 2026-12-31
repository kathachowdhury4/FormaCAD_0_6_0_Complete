"""Mixed frame, shell and solid assembly on a common six-DOF node ledger.
Solid translations only, shell and beam rotations explicit. Frame-to-solid
rigid-face coupling through exact multipoint constraints; inactive loaded DOFs
are rejected. Linear static elastic, dead actions only."""

import typing as _sl_typing

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from kernels.structures.schema import require, num, vector, items, indexed
from kernels.structures.engine import plain
from kernels.structures.sparse_core import Assembler
from kernels.structures.reference_frame3d import Frame3D
from kernels.structures.engine import local_stiffness
from kernels.structures.isoparametric import point_data, quadrature, dimensions, Bmatrix
from kernels.structures.continuum import elasticity
from kernels.structures.shell import local_element
from kernels.structures.advanced_frame import line_equivalent


def solve_mixed(project: "_sl_typing.Any") -> "_sl_typing.Any":
    p = project
    nodes = indexed(items(p["nodes"], "nodes", 1500, 2), "node")
    nd = {k: i for i, k in enumerate(nodes)}
    X = np.array([vector(v["xyz"], 3, "xyz", -1e5, 1e5) for v in nodes.values()])
    N = 6 * len(X)
    F = np.zeros(N)
    A = Assembler(N)
    fixed = []
    rec = {}
    used = set()
    mat = indexed(items(p["materials"], "materials", 100, 1), "material")
    secs = indexed(items(p.get("sections", []), "sections", 100), "section")
    for i, n in enumerate(nodes.values()):
        f = n["fix"]
        require(len(f) == 6 and all(type(v) is bool for v in f), "Fixity")
        fixed.extend(6 * i + j for j, v in enumerate(f) if v)
    k3 = Frame3D()
    for x in X:
        k3.node(*x)
    for e in indexed(items(p["elements"], "elements", 4000, 1), "element").values():
        key = e["id"]
        kind = e["type"]
        ids = e["nodes"]
        require(len(set(ids)) == len(ids) and set(ids) <= set(nd), "Connectivity")
        a = [nd[k] for k in ids]
        used.update(a)
        P = X[a]
        m = mat[e["material"]]
        E = num(m["E"], "E", 1e3, 1e13)
        nu = num(m["nu"], "nu", -0.95, 0.499)
        G = E / (2 * (1 + nu))
        if kind == "FRAME":
            require(len(a) == 2, "Frame connectivity")
            s = secs[e["section"]]
            v = {k: num(s[k], k, 1e-15, 1e8) for k in ("A", "Iy", "Iz", "J")}
            z = k3.member(a[0], a[1], E, G, v["A"], v["Iy"], v["Iz"], v["J"], vecxz=e.get("ref"))
            T, L = k3._T(k3.elems[z])
            k = local_stiffness({**v, "E": E, "G": G, "rel": False}, L, "frame", "euler", v)
            d = np.array([6 * i + j for i in a for j in range(6)])
            A.add(d, T.T @ k @ T)
            rec[key] = {"kind": kind, "d": d, "T": T, "L": L, "k": k, "f": np.zeros(12)}
        elif kind == "SHELL":
            require(len(a) == 4, "Shell connectivity")
            d = np.array([6 * i + j for i in a for j in range(6)])
            t = num(e["thickness"], "thickness", 1e-8, 1000)
            K, T, gp = local_element(P, E, nu, t, e.get("ABD"))
            A.add(d, K)
            rec[key] = {"kind": kind, "d": d, "T": T, "gp": gp}
        else:
            require(kind in ("T4", "T10", "H8"), "Unsupported mixed volume element")
            _, n = dimensions(kind)
            require(len(a) == n, "Solid connectivity")
            D = elasticity(E, nu, "solid")
            d = np.array([6 * i + j for i in a for j in range(3)])
            k = np.zeros((3 * n, 3 * n))
            gp = []
            for xi, w in quadrature(kind):
                Nsh, Grad, J, pos = point_data(kind, P, xi)
                B = Bmatrix(Grad, Nsh, pos, "solid")
                k += B.T @ D @ B * J * w
                gp.append((B, D, pos, J * w))
            A.add(d, k)
            rec[key] = {"kind": kind, "d": d, "gp": gp}
    require(used == set(range(len(X))), "Isolated node")
    for r in p.get("nodal_loads", []):
        i = nd[r["node"]]
        F[6 * i : 6 * i + 6] += vector(r["f"], 6, "force", -1e15, 1e15)
    for r in p.get("frame_uniform", []):
        e = rec[r["element"]]
        require(e["kind"] == "FRAME", "Frame action")
        q = e["T"][:3, :3] @ np.array(vector(r["q"], 3, "global line load"))
        f = line_equivalent(0, 1, q, q, e["L"])
        e["f"] += f
        F[e["d"]] += e["T"].T @ f
    for r in p.get("shell_pressure", []):
        e = rec[r["element"]]
        require(e["kind"] == "SHELL", "Shell pressure")
        q = num(r["pressure"], "pressure", -1e12, 1e12)
        f = np.zeros(24)
        for Nsh, pos, B, S, D, Ds, w in e["gp"]:
            f[2::6] += Nsh * q * w
        F[e["d"]] += e["T"].T @ f
    C = []
    names = []
    for i in fixed:
        v = np.zeros(N)
        v[i] = 1
        C.append(v)
        names.append("fixed:" + str(i))
    for r in p.get("rigid_faces", []):
        master = nd[r["master"]]
        slaves = r["slaves"]
        require(len(set(slaves)) == len(slaves) and r["master"] not in slaves, "Invalid master/slaves")
        for s in slaves:
            i = nd[s]
            x, y, z = X[i] - X[master]
            S = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            for j in range(3):
                v = np.zeros(N)
                v[6 * i + j] = 1
                v[6 * master + j] = -1
                v[6 * master + 3 : 6 * master + 6] = S[j]
                C.append(v)
                names.append(f"rigid:{r['master']}:{s}:{j}")
    K = A.matrix()
    C = np.array(C).reshape(-1, N)
    active = np.union1d(
        np.where(abs(K.diagonal()) > 1e-12)[0], np.where(np.any(C != 0, axis=0))[0] if len(C) else []
    ).astype(int)
    inactive = np.setdiff1d(np.arange(N), active)
    require(np.linalg.norm(F[inactive]) < 1e-9, "Load applied to inactive DOF")
    require(len(active) <= 3500, "Mixed KKT scale bound")
    Kf = K[active, :][:, active]
    Ca = C[:, active]
    require(len(Ca) > 0, "Missing constraints")
    scale = 1 / np.sqrt(np.maximum(Kf.diagonal(), max(1, np.max(abs(Kf.diagonal()))) * 1e-12))
    D = sparse.diags(scale)
    B = Ca * scale
    norms = np.linalg.norm(B, axis=1)
    require(np.min(norms) > 0, "Empty constraint")
    B = B / norms[:, None]
    require(np.linalg.matrix_rank(B) == len(B), "Dependent constraints")
    M = sparse.bmat([[D @ Kf @ D, sparse.csr_matrix(B.T)], [sparse.csr_matrix(B), None]], format="csc")
    z = spsolve(M, np.r_[scale * F[active], np.zeros(len(B))])
    require(np.isfinite(z).all(), "Singular mixed system")
    u = np.zeros(N)
    u[active] = scale * z[: len(active)]
    lam = z[len(active) :] / norms
    reaction = -C.T @ lam
    residual = np.linalg.norm(K @ u - F - reaction) / max(1, np.linalg.norm(F), np.linalg.norm(reaction))
    require(residual < 1e-7 and np.linalg.norm(C @ u) < 1e-7, "Mixed equilibrium or constraint failure")
    rows = []
    for key, e in rec.items():
        v = u[e["d"]]
        kind = e["kind"]
        if kind == "FRAME":
            out = {"end_actions": e["k"] @ e["T"] @ v - e["f"]}
        elif kind == "SHELL":
            q = e["T"] @ v
            out = {
                "gauss": [
                    {"xy": pos, "membrane_and_moment": D @ B @ q, "shear": Ds @ S @ q}
                    for Nsh, pos, B, S, D, Ds, w in e["gp"]
                ]
            }
        else:
            out = {"gauss": [{"xyz": pos, "stress_pa": D @ B @ v} for B, D, pos, w in e["gp"]]}
        rows.append({"id": key, "type": kind, **out})
    return plain(
        {
            "nodes": [
                {"id": k, "xyz_m": X[i], "u": u[6 * i : 6 * i + 6], "reaction": reaction[6 * i : 6 * i + 6]}
                for k, i in nd.items()
            ],
            "elements": rows,
            "constraint_labels": names,
            "relative_residual": residual,
            "scope": "Shared-node linear elastic frame/shell/solid assembly and explicit rigid face MPC. Not automatic mortar contact or nonlinear multiphysics.",
        }
    )


def mixed_example() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return {
        "nodes": [
            {"id": "A", "xyz": [0, 0, 0], "fix": [True] * 6},
            {"id": "B", "xyz": [1, 0, 0], "fix": [True] * 6},
            {"id": "C", "xyz": [1, 1, 0], "fix": [False] * 6},
            {"id": "D", "xyz": [0, 1, 0], "fix": [False] * 6},
            {"id": "E", "xyz": [1, 2, 0], "fix": [False] * 6},
        ],
        "materials": [{"id": "MAT", "E": 2e11, "nu": 0.3}],
        "sections": [{"id": "S", "A": 0.01, "Iy": 0.0001, "Iz": 0.0001, "J": 0.0001}],
        "elements": [
            {
                "id": "SHELL1",
                "type": "SHELL",
                "nodes": ["A", "B", "C", "D"],
                "material": "MAT",
                "thickness": 0.05,
            },
            {"id": "FRAME1", "type": "FRAME", "nodes": ["C", "E"], "material": "MAT", "section": "S"},
        ],
        "nodal_loads": [{"node": "E", "f": [0, 0, -100, 0, 0, 0]}],
    }
