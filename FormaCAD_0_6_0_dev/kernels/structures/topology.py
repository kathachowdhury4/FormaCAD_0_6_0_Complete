"""2D density-based topology optimization, plane-stress Q4, SIMP with density
filter and OC iteration. Design domain and loads explicitly supplied.
Research output, not a fabrication-ready design."""

import typing as _sl_typing

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from kernels.structures.isoparametric import point_data, quadrature, Bmatrix
from kernels.structures.continuum import elasticity
from kernels.structures.schema import require, num, integer, vector, items
from kernels.structures.engine import plain


def optimize_topology(
    width: "float | int",
    height: "float | int",
    nx: "int",
    ny: "int",
    E: "float | int",
    nu: "float | int",
    thickness: "float | int",
    volume_fraction: "float | int",
    filter_radius: "float | int",
    loads: "_sl_typing.Any",
    fixed_nodes: "_sl_typing.Any",
    iterations: "int" = 60,
    penalty: "float | int" = 3.0,
    Emin_fraction: "float | int" = 1e-6,
    move: "float | int" = 0.15,
) -> "_sl_typing.Any":
    a = num(width, "width", 1e-6, 1e4)
    b = num(height, "height", 1e-6, 1e4)
    nx = integer(nx, "nx", 2, 120)
    ny = integer(ny, "ny", 2, 80)
    require(nx * ny <= 8000, "Topology mesh bound")
    E = num(E, "E", 1e3, 1e13)
    nu = num(nu, "nu", -0.9, 0.49)
    t = num(thickness, "thickness", 1e-8, 100)
    vf = num(volume_fraction, "volume fraction", 0.05, 0.95)
    rad = num(filter_radius, "filter radius in metres", 1e-6, max(a, b))
    pen = num(penalty, "SIMP penalty", 1, 6)
    emin = num(Emin_fraction, "minimum stiffness ratio", 1e-10, 0.01)
    mv = num(move, "move limit", 0.001, 0.5)
    nit = integer(iterations, "iterations", 1, 300)
    X = np.array([[i * a / nx, j * b / ny] for i in range(nx + 1) for j in range(ny + 1)])
    ll = lambda i, j: i * (ny + 1) + j
    el = np.array([[ll(i, j), ll(i + 1, j), ll(i + 1, j + 1), ll(i, j + 1)] for i in range(nx) for j in range(ny)])
    ed = (2 * el[:, :, None] + np.arange(2)).reshape(-1, 8)
    ne = len(el)
    N = 2 * len(X)
    cent = X[el].mean(1)
    P = X[el[0]]
    D = elasticity(E, nu, "plane_stress")
    ke = np.zeros((8, 8))
    for xi, w in quadrature("Q4"):
        Nsh, G, J, pos = point_data("Q4", P, xi)
        B = Bmatrix(G, Nsh, pos, "plane_stress")
        ke += B.T @ D @ B * J * w * t
    from scipy.spatial import cKDTree

    tree = cKDTree(cent)
    rr = []
    cc = []
    ww = []
    for i, neighbors in enumerate(tree.query_ball_point(cent, rad)):
        for j in neighbors:
            weight = max(0, rad - np.linalg.norm(cent[i] - cent[j]))
            if weight:
                rr.append(i)
                cc.append(j)
                ww.append(weight)
    H = sparse.csr_matrix((ww, (rr, cc)), shape=(ne, ne))
    Hs = np.asarray(H.sum(1)).ravel()
    H = sparse.diags(1 / Hs) @ H
    F = np.zeros(N)
    fixed = set()
    for r in items(fixed_nodes, "fixed node list", len(X), 1):
        i, j = integer(r["i"], "i", 0, nx), integer(r["j"], "j", 0, ny)
        f = r["fix"]
        require(len(f) == 2 and all(type(k) is bool for k in f), "Fix flags")
        fixed.update(2 * ll(i, j) + k for k, v in enumerate(f) if v)
    for r in items(loads, "nodal forces", 10000, 1):
        i, j = integer(r["i"], "i", 0, nx), integer(r["j"], "j", 0, ny)
        F[2 * ll(i, j) : 2 * ll(i, j) + 2] += vector(r["f"], 2, "force")
    free = np.setdiff1d(np.arange(N), list(fixed))
    require(np.linalg.norm(F[free]) > 0, "No free force")
    row = np.repeat(ed, 8, axis=1).ravel()
    col = np.tile(ed, (1, 8)).ravel()
    x = np.full(ne, vf)
    history = []
    u = np.zeros(N)
    dv = np.asarray(H.T @ np.ones(ne)).ravel()

    def solve(x: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        rho = H @ x
        fac = emin + (1 - emin) * rho**pen
        K = sparse.coo_matrix(((fac[:, None, None] * ke).ravel(), (row, col)), shape=(N, N)).tocsc()
        u = np.zeros(N)
        u[free] = spsolve(K[free, :][:, free], F[free])
        require(np.isfinite(u).all(), "Topology stiffness mechanism")
        require(
            np.linalg.norm((K @ u - F)[free]) < 1e-6 * max(1, np.linalg.norm(F)),
            "Topology equilibrium residual",
        )
        ce = np.einsum("ei,ij,ej->e", u[ed], ke, u[ed])
        return rho, u, float(F @ u), ce

    for it in range(nit):
        rho, u, c, ce = solve(x)
        dc = np.asarray(H.T @ (-(1 - emin) * pen * rho ** (pen - 1) * ce)).ravel()
        require(np.min(dc) < 0, "Degenerate compliance derivative")
        lo = 0.0
        hi = max(1.0, float(np.max(-dc / dv)) * 1e5)
        for _ in range(75):
            mid = (lo + hi) / 2
            candidate = np.minimum(x + mv, np.maximum(x - mv, x * np.sqrt(np.maximum(0.0, -dc / dv / max(mid, 1e-30)))))
            candidate = np.clip(candidate, 0.001, 1.0)
            if np.mean(H @ candidate) > vf:
                lo = mid
            else:
                hi = mid
        change = float(np.max(abs(candidate - x)))
        history.append(
            {
                "iteration": it + 1,
                "compliance_J": c,
                "volume_fraction": np.mean(rho),
                "maximum_change": change,
            }
        )
        x = candidate
        if change < 0.005:
            break
    rho, u, c, _ = solve(x)
    return plain(
        {
            "density": rho.reshape(nx, ny),
            "design_variables": x.reshape(nx, ny),
            "nodes_xyz": X,
            "connectivity": el,
            "displacement": u.reshape(-1, 2),
            "volume_fraction": np.mean(rho),
            "compliance_J": c,
            "history": history,
            "scope": "Filtered SIMP compliance minimization, plane stress, single supplied nodal load case. Local optimum, gray density and minimum stiffness; no stress or manufacturing guarantee.",
        }
    )


def topology_example() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return {
        "width": 4,
        "height": 2,
        "nx": 24,
        "ny": 12,
        "E": 2e11,
        "nu": 0.3,
        "thickness": 0.1,
        "volume_fraction": 0.45,
        "filter_radius": 0.3,
        "loads": [{"i": 24, "j": 6, "f": [0, -10000]}],
        "fixed_nodes": [{"i": 0, "j": j, "fix": [True, True]} for j in range(13)],
        "iterations": 25,
    }
