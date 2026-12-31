"""Linearized shell initial-stress eigenvalue buckling.

Uses verified-positive elastic stiffness and prescribed uniform membrane stress
resultants per flat shell. Geometric tangent includes membrane stress acting
on all three translational perturbation components. It is not a nonlinear
postbuckling or imperfection-sensitive resistance solver.
"""

import typing as _sl_typing

import numpy as np
from scipy import sparse, linalg
from scipy.sparse import linalg as sl
from kernels.structures.schema import require, num, integer, vector, items, indexed
from kernels.structures.shell import local_element
from kernels.structures.isoparametric import quadrature, point_data
from kernels.structures.sparse_core import Assembler, SparseSystem
from kernels.structures.engine import plain


def shell_buckling(project: "_sl_typing.Any", mode_count: "int" = 3) -> "_sl_typing.Any":
    nd = indexed(items(project["nodes"], "nodes", 2000, 4), "node")
    ids = list(nd)
    ix = {k: i for i, k in enumerate(ids)}
    X = np.array([vector(r["xyz"], 3, "xyz") for r in nd.values()])
    n = 6 * len(ids)
    fixed = []
    used = set()
    A = Assembler(n)
    B = Assembler(n)
    records = []
    for k, r in nd.items():
        f = r.get("fix", [False] * 6)
        require(isinstance(f, list) and len(f) == 6 and all(type(v) is bool for v in f), "Six coordinate fixity")
        fixed.extend(6 * ix[k] + j for j, v in enumerate(f) if v)
    es = indexed(items(project["elements"], "shell elements", 4000, 1), "element")
    for k, e in es.items():
        a = [ix[i] for i in e["nodes"]]
        require(len(a) == 4 and len(set(a)) == 4, "Q4 shell connectivity")
        used.update(a)
        d = np.array([6 * i + j for i in a for j in range(6)])
        E = num(e["E"], "E", 1e4, 1e13)
        nu = num(e["nu"], "nu", -0.95, 0.49)
        t = num(e["thickness"], "thickness", 1e-7, 10)
        ke, T, _ = local_element(
            X[a],
            E,
            nu,
            t,
            drill_factor=num(e.get("drill_factor", 1e-4), "drilling stabilization", 1e-8, 0.01),
        )
        nx, ny, nxy = vector(e["membrane_N_m"], 3, "tension-positive prestress resultants")
        S = -np.array([[nx, nxy], [nxy, ny]])
        R = T[:3, :3]
        P = ((X[a] - X[a[0]]) @ R.T)[:, :2]
        kg = np.zeros((24, 24))
        for xi, w in quadrature("Q4"):
            N, G, J, pos = point_data("Q4", P, xi)
            h = G @ S @ G.T * J * w
            for j in range(3):
                kg[np.ix_(np.arange(j, 24, 6), np.arange(j, 24, 6))] += h
        A.add(d, ke)
        B.add(d, T.T @ kg @ T)
        records.append({"id": k, "nodes": e["nodes"], "membrane_N_m": [nx, ny, nxy]})
    require(used == set(range(len(ids))), "Isolated shell nodes")
    K = A.matrix()
    G = B.matrix()
    sys = SparseSystem(K, fixed)
    free = sys.free
    m = integer(mode_count, "mode count", 1, 20)
    require(len(free) > m, "Insufficient free coordinates")
    D = sparse.diags(sys.d)
    Ks = (D @ K[free, :][:, free] @ D).tocsc()
    Gs = (D @ G[free, :][:, free] @ D).tocsc()
    if len(free) <= 350:
        vals, vs = linalg.eigh(Gs.toarray(), Ks.toarray())
        order = np.argsort(vals)[::-1][:m]
        vals = vals[order]
        vs = vs[:, order]
    else:
        inv = sl.LinearOperator(Ks.shape, matvec=sys.lu.solve, dtype=float)
        vals, vs = sl.eigsh(
            Gs,
            k=m,
            M=Ks,
            Minv=inv,
            v0=np.random.default_rng(1).random(Gs.shape[0]),
            which="LA",
            tol=1e-8,
            maxiter=max(300, 10 * len(free)),
        )
        order = np.argsort(vals)[::-1]
        vals = vals[order]
        vs = vs[:, order]
    modes = []
    for mu, v in zip(vals, vs.T, strict=False):
        if mu <= 1e-14:
            continue
        z = 1 / mu
        err = np.linalg.norm(Ks @ v - z * (Gs @ v)) / max(1e-20, np.linalg.norm(Ks @ v))
        require(err < 1e-5, "Buckling eigen residual")
        full = np.zeros(n)
        full[free] = sys.d * v
        u = full.reshape(-1, 6)
        amp = max(np.max(np.linalg.norm(u[:, :3], axis=1)), 1e-15)
        u /= amp
        modes.append({"load_factor": z, "shape": u, "relative_eigen_residual": err})
    require(modes, "No positive compression-driven eigenmode in the computed range")
    return plain(
        {
            "node_ids": ids,
            "coordinates_m": X,
            "elements": records,
            "modes": modes,
            "scope": "Prescribed constant membrane stress per shell, initial-stress linear eigenbuckling. Input stress must be physically equilibrated separately. No nonlinear postbuckling, local imperfection, residual stress or design-code resistance.",
        }
    )


def folded_section_buckling(
    points: "_sl_typing.Any",
    thickness: "float | int",
    lengths: "_sl_typing.Any",
    E: "float | int",
    nu: "float | int",
    reference_stress: "float | int" = 1e6,
    longitudinal_elements: "int" = 12,
    wall_subdivisions: "int" = 2,
    mode_count: "int | float" = 3,
) -> "_sl_typing.Any":
    require(isinstance(points, list) and 2 <= len(points) <= 40, "Cross-section polyline")
    p = np.array([vector(v, 2, "section yz") for v in points])
    ne = integer(longitudinal_elements, "longitudinal elements", 2, 100)
    nw = integer(wall_subdivisions, "wall subdivision", 1, 20)
    E = num(E, "E", 1e4, 1e13)
    nu = num(nu, "nu", -0.95, 0.49)
    sig = num(reference_stress, "compression stress", 1, 1e11)
    ts = (
        [num(thickness, "wall thickness", 1e-7, 10)] * (len(p) - 1)
        if type(thickness) in (int, float)
        else vector(thickness, len(p) - 1, "wall thickness", 1e-7, 10)
    )
    sec = [p[0]]
    th = []
    for j, (a, b) in enumerate(zip(p, p[1:], strict=False)):
        require(np.linalg.norm(b - a) > 1e-8, "Zero wall segment")
        for k in range(1, nw + 1):
            sec.append(a + (b - a) * k / nw)
            th.append(ts[j])
    sec = np.array(sec)
    nc = len(sec)
    require((ne + 1) * nc <= 2000, "Section mesh budget")
    require(isinstance(lengths, list) and 1 <= len(lengths) <= 30, "Length sweep bound")
    out = []
    for L in vector(lengths, len(lengths), "length", 0.001, 1000):
        # End transverse translations restrained, axial datum at first node only.
        nodes = [
            {
                "id": f"N{i}_{j}",
                "xyz": [float(x), *sec[j].tolist()],
                "fix": [i == j == 0, i in (0, ne), i in (0, ne), False, False, False],
            }
            for i, x in enumerate(np.linspace(0, L, ne + 1))
            for j in range(nc)
        ]
        es = [
            {
                "id": f"E{i}_{j}",
                "nodes": [f"N{i}_{j}", f"N{i + 1}_{j}", f"N{i + 1}_{j + 1}", f"N{i}_{j + 1}"],
                "E": E,
                "nu": nu,
                "thickness": t,
                "membrane_N_m": [-sig * t, 0, 0],
            }
            for i in range(ne)
            for j, t in enumerate(th)
        ]
        r = shell_buckling({"nodes": nodes, "elements": es}, mode_count)
        for v in r["modes"]:
            v["critical_stress_pa"] = sig * v["load_factor"]
            # Mid-span rigid transverse section fit; residual distinguishes
            # section distortion from an approximately rigid translation/twist,
            # without claiming a rigorous local/distortional decomposition.
            U = np.array(v["shape"]).reshape(ne + 1, nc, 6)[ne // 2, :, 1:3]
            yz = sec - sec.mean(axis=0)
            M = np.zeros((2 * nc, 3))
            M[0::2, 0] = 1
            M[1::2, 1] = 1
            M[0::2, 2] = -yz[:, 1]
            M[1::2, 2] = yz[:, 0]
            a = np.linalg.lstsq(M, U.ravel(), rcond=None)[0]
            v["midsection_nonrigid_fraction"] = np.linalg.norm(M @ a - U.ravel()) / max(1e-15, np.linalg.norm(U))
        out.append(
            {
                "length_m": L,
                "critical_stress_pa": r["modes"][0]["critical_stress_pa"],
                "node_ids": r["node_ids"],
                "coordinates_m": r["coordinates_m"],
                "modes": r["modes"],
            }
        )
    return plain(
        {
            "length_sweep": out,
            "minimum": min(
                ({"length_m": r["length_m"], "critical_stress_pa": r["critical_stress_pa"]} for r in out),
                key=lambda r: r["critical_stress_pa"],
            ),
            "scope": "Folded open-section shell eigenbuckling under uniform axial compression, sampled lengths, explicit end transverse restraints. Nonrigid-mode indicator only; no automatic code local/distortional classification, effective width, postbuckling or design qualification.",
        }
    )
