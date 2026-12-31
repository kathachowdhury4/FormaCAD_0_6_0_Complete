"""Flat-facet Q4 membrane + Mindlin bending with MITC-type covariant shear.
Six nodal DOFs, objective small-increment drilling stabilization. Warped facets
rejected, no geometric nonlinearity. User-provided laminate ABD optional."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, vector, items, indexed, obj
from kernels.structures.isoparametric import point_data, derivatives, quadrature
from kernels.structures.sparse_core import Assembler, SparseSystem
from kernels.structures.engine import plain


def local_element(
    X: "_sl_typing.Any",
    E: "_sl_typing.Any",
    nu: "_sl_typing.Any",
    t: "_sl_typing.Any",
    abd: "_sl_typing.Any" = None,
    drill_factor: "int | float" = 1e-4,
    shear_matrix: "_sl_typing.Any" = None,
) -> "tuple[_sl_typing.Any, ...]":
    X = np.array(X, float)
    u = X[1] - X[0]
    n = np.cross(u, X[3] - X[0])
    require(np.linalg.norm(n) > 1e-12, "Degenerate shell")
    u /= np.linalg.norm(u)
    n /= np.linalg.norm(n)
    v = np.cross(n, u)
    R = np.vstack([u, v, n])
    xy = (X - X[0]) @ R.T
    require(
        np.max(abs(xy[:, 2])) < 1e-8 * max(1e-10, np.max(np.linalg.norm(xy, axis=1))),
        "Nonplanar facets not supported",
    )
    P = xy[:, :2]
    T = np.kron(np.eye(8), R)
    Q = E / (1 - nu * nu) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    if abd is None:
        D = np.block([[Q * t, np.zeros((3, 3))], [np.zeros((3, 3)), Q * t**3 / 12]])
    else:
        D = np.array(abd, float)
        require(
            D.shape == (6, 6) and np.allclose(D, D.T) and np.min(np.linalg.eigvalsh(D)) > 0,
            "Positive symmetric ABD needed",
        )
    Ds = 5 / 6 * E / (2 * (1 + nu)) * t * np.eye(2) if shear_matrix is None else np.array(shear_matrix, float)
    require(
        Ds.shape == (2, 2) and np.allclose(Ds, Ds.T) and np.min(np.linalg.eigvalsh(Ds)) > 0,
        "Positive shear matrix required",
    )
    k = np.zeros((24, 24))
    gp = []

    def bmat(xi: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        N, G, J, pos = point_data("Q4", P, xi)
        B = np.zeros((6, 24))
        S = np.zeros((2, 24))
        dr = np.zeros(24)
        for i, (x, y) in enumerate(G):
            j = 6 * i
            B[:3, j : j + 2] = [[x, 0], [0, y], [y, x]]
            # section rotation convention theta_x,theta_y, w derivatives.
            B[3:, j + 3 : j + 5] = [[0, x], [-y, 0], [-x, y]]
            S[:, j + 2 : j + 5] = [[x, 0, N[i]], [y, -N[i], 0]]
            dr[j : j + 2] = [y / 2, -x / 2]
            dr[j + 5] = N[i]
        return N, G, J, pos, B, S, dr

    def covariant(xi: "_sl_typing.Any", j: "_sl_typing.Any") -> "_sl_typing.Any":
        _, Gref = derivatives("Q4", xi)
        Jac = P.T @ Gref
        return Jac[:, j] @ bmat(xi)[5]

    r0 = covariant([0, -1], 0)
    r1 = covariant([0, 1], 0)
    s0 = covariant([-1, 0], 1)
    s1 = covariant([1, 0], 1)
    for xi, w in quadrature("Q4"):
        N, G, J, pos, B, _, dr = bmat(xi)
        r, s = xi
        _, Gref = derivatives("Q4", xi)
        Jac = P.T @ Gref
        S = np.linalg.solve(
            Jac.T, np.vstack(((1 - s) * r0 / 2 + (1 + s) * r1 / 2, (1 - r) * s0 / 2 + (1 + r) * s1 / 2))
        )
        k += (B.T @ D @ B + S.T @ Ds @ S + drill_factor * E * t * np.outer(dr, dr)) * J * w
        gp.append((N, pos, B, S, D, Ds, J * w))
    return T.T @ k @ T, T, gp


def solve_shell(project: "_sl_typing.Any") -> "_sl_typing.Any":
    p = project
    obj(p, ("nodes", "elements", "loads", "pressures", "prescribed"), ("nodes", "elements"), "shell")
    ns = items(p["nodes"], "nodes", 2000, 4)
    nd = indexed(ns, "node")
    ix = {k: i for i, k in enumerate(nd)}
    X = np.array([vector(n["xyz"], 3, "xyz", -1e5, 1e5) for n in ns])
    N = 6 * len(ns)
    F = np.zeros(N)
    pre = np.zeros(N)
    fixed = []
    A = Assembler(N)
    records = {}
    used = set()
    for i, n in enumerate(ns):
        f = n["fix"]
        require(isinstance(f, list) and len(f) == 6 and all(type(x) is bool for x in f), "Fixity mask")
        fixed.extend(6 * i + j for j, v in enumerate(f) if v)
    for e in indexed(items(p["elements"], "elements", 5000, 1), "element").values():
        ids = e["nodes"]
        require(len(ids) == 4 and len(set(ids)) == 4 and set(ids) <= set(ix), "Invalid Q4 connectivity")
        a = [ix[k] for k in ids]
        used.update(a)
        d = np.array([6 * i + j for i in a for j in range(6)])
        E = num(e["E"], "E", 1e4, 1e13)
        nu = num(e["nu"], "nu", -0.95, 0.49)
        t = num(e["thickness"], "thickness", 1e-8, 1e3)
        k, T, gp = local_element(X[a], E, nu, t, e.get("ABD"), num(e.get("drill_factor", 1e-4), "drill", 1e-8, 0.01))
        A.add(d, k)
        records[e["id"]] = (d, T, gp)
    require(used == set(range(len(X))), "Isolated shell nodes")
    for r in p.get("loads", []):
        i = ix[r["node"]]
        F[6 * i : 6 * i + 6] += vector(r["f"], 6, "forces", -1e12, 1e12)
    for r in p.get("pressures", []):
        d, T, gp = records[r["element"]]
        q = num(r["pressure"], "signed normal traction", -1e12, 1e12)
        f = np.zeros(24)
        for N, _, B, S, D, Ds, w in gp:
            f[2::6] += N * q * w
        F[d] += T.T @ f
    for r in p.get("prescribed", []):
        i = ix[r["node"]]
        v = vector(r["u"], 6, "prescribed", -0.5, 0.5)
        require(all(x == 0 or 6 * i + j in fixed for j, x in enumerate(v)), "Prescribed free coordinate")
        pre[6 * i : 6 * i + 6] = v
    K = A.matrix()
    system = SparseSystem(K, fixed)
    u, r, diag = system.solve(F, pre)
    result = []
    for name, (d, T, gp) in records.items():
        local = T @ u[d]
        out = []
        for _, pos, B, S, D, Ds, w in gp:
            q = D @ (B @ local)
            out.append({"local_xy_m": pos, "membrane_N_m": q[:3], "moments_N": q[3:], "shear_N_m": Ds @ (S @ local)})
        result.append({"id": name, "gauss": out})
    return plain(
        {
            "nodes": [
                {"id": k, "xyz_m": X[i], "u": u[6 * i : 6 * i + 6], "reaction": r[6 * i : 6 * i + 6]}
                for k, i in ix.items()
            ],
            "elements": result,
            "solver": diag,
            "scope": "Flat-facet linear Q4 shell with covariant assumed shear and drilling stabilization. Warped surfaces, nonlinear behavior and certification excluded.",
        }
    )


def shell_example() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return {
        "nodes": [
            {"id": "A", "xyz": [0, 0, 0], "fix": [True] * 6},
            {"id": "B", "xyz": [1, 0, 0], "fix": [True] * 6},
            {"id": "C", "xyz": [1, 1, 0], "fix": [False] * 6},
            {"id": "D", "xyz": [0, 1, 0], "fix": [False] * 6},
        ],
        "elements": [{"id": "Q", "nodes": ["A", "B", "C", "D"], "E": 2e11, "nu": 0.3, "thickness": 0.05}],
        "pressures": [{"element": "Q", "pressure": -1000}],
    }
