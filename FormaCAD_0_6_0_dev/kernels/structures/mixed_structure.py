"""Unified sparse assembly of frame, Q4 shell and solid elements.

Shared nodes couple translations and, for frame-shell, rotations. Explicit
rigid spiders transfer beam/shell master translations and rotations to
solid-only interface nodes, with exact elimination, not a penalty spring.
"""

import typing as _sl_typing

import numpy as np
from scipy import sparse
from kernels.structures.schema import require, num, items, indexed, vector
from kernels.structures.engine import plain, local_stiffness
from kernels.structures.reference_frame3d import Frame3D
from kernels.structures.shell import local_element
from kernels.structures.laminate_shell import laminate_properties, recover_plies
from kernels.structures.isoparametric import dimensions, quadrature, point_data, Bmatrix
from kernels.structures.continuum import elasticity, stress_tensor
from kernels.structures.sparse_core import Assembler, SparseSystem


def mixed_structure(project: "_sl_typing.Any") -> "_sl_typing.Any":
    nd = indexed(items(project["nodes"], "nodes", 3000, 2), "node")
    ids = list(nd)
    ix = {k: i for i, k in enumerate(ids)}
    X = np.array([vector(r["xyz"], 3, "xyz") for r in nd.values()])
    n = 6 * len(ids)
    fixed = []
    pre = np.zeros(n)
    for k, r in nd.items():
        f = r.get("fix", [False] * 6)
        require(isinstance(f, list) and len(f) == 6 and all(type(v) is bool for v in f), "Six coordinate fixity")
        fixed.extend(6 * ix[k] + j for j, v in enumerate(f) if v)
    K = Assembler(n)
    F = np.zeros(n)
    frame = []
    shell = []
    solid = []
    used = set()
    rot = set()
    solid_nodes = set()
    frame_shell_nodes = set()
    eids = set()

    def name(e: "_sl_typing.Any") -> "_sl_typing.Any":
        k = e["id"]
        require(isinstance(k, str) and k not in eids, "Unique element ID")
        eids.add(k)
        return k

    kernel = Frame3D()
    for p in X:
        kernel.node(*p)
    for e in items(project.get("frames", []), "frames", 4000):
        k = name(e)
        a, b = ix[e["i"]], ix[e["j"]]
        require(a != b, "Zero frame length")
        used.update((a, b))
        rot.update((a, b))
        frame_shell_nodes.update((a, b))
        E = num(e["E"], "frame E", 1e3, 1e13)
        G = num(e["G"], "frame G", 1e3, 1e13)
        sec = {j: num(e[j], j, 1e-15, 1e6) for j in ("A", "Iy", "Iz", "J")}
        index = kernel.member(a, b, E, G, sec["A"], sec["Iy"], sec["Iz"], sec["J"], rho=0.0, vecxz=e.get("ref"))
        T, L = kernel._T(kernel.elems[index])
        ke = local_stiffness({"E": E, "G": G, **sec, "rel": False}, L, "frame", "euler", sec)
        d = np.r_[np.arange(6 * a, 6 * a + 6), np.arange(6 * b, 6 * b + 6)]
        K.add(d, T.T @ ke @ T)
        frame.append((k, d, T, ke, L))
    for e in items(project.get("shells", []), "shells", 5000):
        k = name(e)
        a = [ix[i] for i in e["nodes"]]
        require(len(a) == 4 and len(set(a)) == 4, "Q4 connectivity")
        used.update(a)
        rot.update(a)
        frame_shell_nodes.update(a)
        d = np.array([6 * i + j for i in a for j in range(6)])
        rec = None
        if "plies" in e:
            t, ABD, S, rec = laminate_properties(e["plies"], e.get("shear_factor", 5 / 6))
            E = float(2.6 * ABD[2, 2] / t)
            nu = 0.3
        else:
            t = num(e["thickness"], "shell thickness", 1e-8, 100)
            E = num(e["E"], "shell E", 1e3, 1e13)
            nu = num(e["nu"], "shell nu", -0.95, 0.49)
            ABD = None
            S = None
        ke, T, gp = local_element(X[a], E, nu, t, ABD, num(e.get("drill_factor", 1e-4), "drill", 1e-8, 0.01), S)
        K.add(d, ke)
        pressure = num(e.get("pressure", 0.0), "signed shell pressure")
        f = np.zeros(24)
        for N, pos, B, S0, D, Ds, w in gp:
            f[2::6] += N * pressure * w
        F[d] += T.T @ f
        shell.append((k, d, T, gp, rec))
    for e in items(project.get("solids", []), "solids", 4000):
        k = name(e)
        kind = e["type"]
        require(kind in ("H8", "T4", "T10"), "Supported solid types H8/T4/T10")
        _, count = dimensions(kind)
        a = [ix[i] for i in e["nodes"]]
        require(len(a) == count and len(set(a)) == count, "Solid connectivity")
        used.update(a)
        solid_nodes.update(a)
        E = num(e["E"], "solid E", 1e4, 1e13)
        nu = num(e["nu"], "solid nu", -0.95, 0.499)
        D = elasticity(E, nu, "solid")
        q = np.zeros((3 * count, 3 * count))
        d = np.array([6 * i + j for i in a for j in range(3)])
        integration = []
        rho = num(e.get("rho", 0), "solid density", 0, 1e5)
        g = np.array(vector(e.get("gravity", [0, 0, 0]), 3, "gravity"))
        f = np.zeros(3 * count)
        for xi, w in quadrature(kind):
            N, G, J, pos = point_data(kind, X[a], xi)
            B = Bmatrix(G, N, pos, "solid")
            dv = J * w
            q += B.T @ D @ B * dv
            f += np.outer(N, rho * g).ravel() * dv
            integration.append((pos, B, D))
        K.add(d, q)
        F[d] += f
        solid.append((k, d, integration, nu))
    require(eids, "No elements")
    # Exact rigid interface interpolation. Slave nodes are solid-only,
    # without prescribed translations, and may not be chained masters.
    slaves = {}
    masters = set()
    for e in items(project.get("rigid_interfaces", []), "rigid interfaces", 1000):
        ma = ix[e["master"]]
        require(ma in frame_shell_nodes, "Master must attach to beam or shell")
        masters.add(ma)
        for s in items(e["slaves"], "slave nodes", 1000, 1):
            j = ix[s]
            require(
                j != ma and j in solid_nodes and j not in frame_shell_nodes and j not in slaves,
                "Slave must be unique solid-only node",
            )
            require(not any(6 * j + a in fixed for a in range(3)), "Rigid slave cannot be fixed")
            slaves[j] = ma
    require(not set(slaves) & masters and used == set(range(len(ids))), "Invalid interface or isolated nodes")
    for r in items(project.get("loads", []), "loads", 10000):
        i = ix[r["node"]]
        F[6 * i : 6 * i + 6] += vector(r["f"], 6, "nodal action")
    for r in items(project.get("prescribed", []), "prescribed", 3000):
        i = ix[r["node"]]
        v = vector(r["u"], 6, "prescribed", -0.5, 0.5)
        require(all(not x or 6 * i + j in fixed for j, x in enumerate(v)), "Prescribed coordinate must be fixed")
        pre[6 * i : 6 * i + 6] = v
    excluded = {6 * j + a for j in slaves for a in range(3)}
    retained = [i for i in range(n) if i not in excluded]
    lookup = {a: i for i, a in enumerate(retained)}
    rows = retained.copy()
    cols = list(range(len(retained)))
    vals = [1.0] * len(retained)
    for j, ma in slaves.items():
        x, y, z = X[j] - X[ma]
        B = np.column_stack([np.eye(3), np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])])
        for a in range(3):
            for b in range(6):
                if B[a, b]:
                    rows.append(6 * j + a)
                    cols.append(lookup[6 * ma + b])
                    vals.append(B[a, b])
    P = sparse.coo_matrix((vals, (rows, cols)), shape=(n, len(retained))).tocsc()
    full = K.matrix()
    A = (P.T @ full @ P).tocsc()
    rhs = np.asarray(P.T @ F).ravel()
    f = [lookup[i] for i in fixed if i in lookup]
    inactive = [lookup[6 * i + j] for i in range(len(ids)) if i not in rot for j in range(3, 6)]
    sys = SparseSystem(A, f, allow_inactive=inactive)
    a, re, diag = sys.solve(rhs, pre[retained])
    u = np.asarray(P @ a).ravel()
    fullres = full @ u - F
    # Recover physical support resultants on retained coordinates plus
    # constraint force residuals at each dependent interface node.
    reaction = np.zeros(n)
    reaction[np.array(retained)[sys.fixed]] = re[sys.fixed]
    bal = (reaction + F).reshape(-1, 6)
    force = bal[:, :3].sum(0)
    moment = (bal[:, 3:] + np.cross(X, bal[:, :3])).sum(0)
    scale = max(1.0, np.linalg.norm(F), np.linalg.norm(reaction))
    require(
        np.linalg.norm(force) < 1e-7 * scale
        and np.linalg.norm(moment) < 1e-7 * scale * (1 + np.max(np.linalg.norm(X, axis=1))),
        "Mixed model global equilibrium",
    )
    fo = [{"id": k, "local_end_actions": ke @ (T @ u[d]), "length_m": L} for k, d, T, ke, L in frame]
    sh = []
    for k, d, T, gp, rec in shell:
        z = T @ u[d]
        ans = []
        for N, pos, B, S0, D, Ds, w in gp:
            e = B @ z
            g = S0 @ z
            q = D @ e
            r = {"local_xy_m": pos, "membrane_N_m": q[:3], "moments_N": q[3:], "shear_N_m": Ds @ g}
            if rec:
                r["plies"] = recover_plies(e, g, rec)
            ans.append(r)
        sh.append({"id": k, "gauss": ans})
    so = []
    for k, d, gp, nu in solid:
        out = []
        for pos, B, D in gp:
            strain = B @ u[d]
            sig = D @ strain
            S = stress_tensor(sig, "solid", nu)
            dev = S - np.trace(S) / 3 * np.eye(3)
            out.append(
                {
                    "xyz_m": pos,
                    "strain": strain,
                    "stress_pa": sig,
                    "von_mises_pa": np.sqrt(1.5 * np.sum(dev * dev)),
                }
            )
        so.append({"id": k, "gauss": out})
    return plain(
        {
            "nodes": [
                {
                    "id": k,
                    "xyz_m": X[i],
                    "displacements": u[6 * i : 6 * i + 6],
                    "support_reaction": reaction[6 * i : 6 * i + 6],
                }
                for k, i in ix.items()
            ],
            "frames": fo,
            "shells": sh,
            "solids": so,
            "interface_forces": [
                {
                    "slave": ids[j],
                    "master": ids[ma],
                    "constraint_force_on_slave_N": fullres[6 * j : 6 * j + 3],
                }
                for j, ma in slaves.items()
            ],
            "force_balance_N": force,
            "moment_balance_Nm": moment,
            "solver": diag,
            "scope": "Small-strain mixed frame, flat Q4 shell (including layered orthotropic composite), and solid analysis. Shared translations/rotations or exact rigid solid face spider. Drilling stabilization, linear elasticity; no contact, nonmatching interpolation, failure or code approval.",
        }
    )
