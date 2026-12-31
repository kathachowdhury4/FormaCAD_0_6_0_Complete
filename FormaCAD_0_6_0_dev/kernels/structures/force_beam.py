"""Force-based elastic beam with position-dependent fully coupled sectional compliance.
Equilibrated section force interpolation, 3D straight beam. Nodal actions only."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.schema import require, num, vector, items, integer
from kernels.structures.advanced_frame import extended_model
from kernels.structures.reference_frame3d import Frame3D
from kernels.structures.sparse_core import Assembler, SparseSystem
from kernels.structures.engine import plain


def basic_matrix(L: "_sl_typing.Any") -> "_sl_typing.Any":
    B = np.zeros((6, 12))
    B[0, [0, 6]] = [-1, 1]
    B[1, [3, 9]] = [-1, 1]
    B[2, [2, 8, 4]] = [-1 / L, 1 / L, 1]
    B[3, [2, 8, 10]] = [-1 / L, 1 / L, 1]
    B[4, [1, 7, 5]] = [1 / L, -1 / L, 1]
    B[5, [1, 7, 11]] = [1 / L, -1 / L, 1]
    return B


def equilibrium_matrix(t: "_sl_typing.Any", L: "_sl_typing.Any") -> "_sl_typing.Any":
    S = np.zeros((6, 6))
    S[0, 0] = 1
    S[3, 1] = 1
    S[1, [4, 5]] = -1 / L
    S[2, [2, 3]] = 1 / L
    S[4, [2, 3]] = [t - 1, t]
    S[5, [4, 5]] = [t - 1, t]
    return S


def sectional_matrix(r: "_sl_typing.Any") -> "_sl_typing.Any":
    if "D" in r:
        A = np.array([vector(x, 6, "section rigidity", -1e16, 1e16) for x in r["D"]])
        require(
            A.shape == (6, 6) and np.allclose(A, A.T, rtol=1e-10, atol=1e-8),
            "Symmetric sectional rigidity required",
        )
    else:
        A = np.diag([num(r[k], k, 1e-8, 1e16) for k in ("EA", "GAy", "GAz", "GJ", "EIy", "EIz")])
    d = np.sqrt(np.diag(A))
    require(np.all(np.isfinite(d)) and np.all(d > 0), "Positive diagonal required")
    require(linalg.eigvalsh(A / d[:, None] / d[None, :])[0] > 1e-10, "Section rigidity must be positive definite")
    return A


def element(L: "float | int", stations: "_sl_typing.Any", quadrature: "int" = 8) -> "tuple[_sl_typing.Any, ...]":
    L = num(L, "length", 1e-8, 1e5)
    n = integer(quadrature, "quadrature", 2, 20)
    r = items(stations, "stations", 100, 2)
    t = np.array([num(x["t"], "station", 0, 1) for x in r])
    require(t[0] == 0 and t[-1] == 1 and np.all(np.diff(t) > 0), "Stations must span [0,1]")
    D = [sectional_matrix(x) for x in r]
    x, w = np.polynomial.legendre.leggauss(n)
    F = np.zeros((6, 6))
    for i, (a, b) in enumerate(zip(t, t[1:], strict=False)):
        for xi, wt in zip(x, w, strict=False):
            z = (1 + xi) / 2
            s = a + z * (b - a)
            A = (1 - z) * D[i] + z * D[i + 1]
            S = equilibrium_matrix(s, L)
            F += S.T @ linalg.solve(A, S, assume_a="pos") * wt * L * (b - a) / 2
    Kb = linalg.solve(F, np.eye(6), assume_a="pos")
    B = basic_matrix(L)
    return B.T @ Kb @ B, Kb, B


def force_based_frame(
    model: "_sl_typing.Any", sections: "_sl_typing.Any", quadrature: "int | float" = 8
) -> "_sl_typing.Any":
    m = extended_model(model)
    require(isinstance(sections, dict), "Section station mapping required")
    nd = {n["id"]: i for i, n in enumerate(m["nodes"])}
    X = np.array([n["xyz"] for n in m["nodes"]])
    kernel = Frame3D()
    for x in X:
        kernel.node(*x)
    mat = {v["id"]: v for v in m["materials"]}
    sec = {v["id"]: v for v in m["sections"]}
    N = 6 * len(X)
    A = Assembler(N)
    rec = []
    require(set(sections) <= {b["id"] for b in m["members"]}, "Unknown member station key")
    for b in m["members"]:
        require(b["kind"] == "frame" and not b["release"], "Frame and no releases required")
        i, j = nd[b["i"]], nd[b["j"]]
        M, S = mat[b["material"]], sec[b["section"]]
        e = kernel.member(i, j, M["E"], M["G"], S["A"], S["Iy"], S["Iz"], S["J"], vecxz=b.get("ref"))
        T, L = kernel._T(kernel.elems[e])
        D = np.r_[np.arange(6 * i, 6 * i + 6), np.arange(6 * j, 6 * j + 6)]
        default = {
            "EA": M["E"] * S["A"],
            "GAy": M["G"] * S["A"] * S.get("ky", 5 / 6),
            "GAz": M["G"] * S["A"] * S.get("kz", 5 / 6),
            "GJ": M["G"] * S["J"],
            "EIy": M["E"] * S["Iy"],
            "EIz": M["E"] * S["Iz"],
        }
        stations = sections.get(b["id"], [{"t": 0, **default}, {"t": 1, **default}])
        k, kb, B = element(float(L), stations, quadrature)
        A.add(D, T.T @ k @ T)
        rec.append((b["id"], D, T, L, kb, B))
    from scipy.sparse import diags

    springs = np.array([n["spring"] for n in m["nodes"]]).ravel()
    K = A.matrix() + diags(springs)
    fixed = [6 * i + j for i, n in enumerate(m["nodes"]) for j, v in enumerate(n["fix"]) if v]
    system = SparseSystem(K, fixed)
    out = {}
    for c in m["cases"]:
        require(
            not any(c["gravity"]) and not any(c[key] for key in ("uniform", "line", "thermal", "point", "settlement")),
            "Force-based solver supports nodal actions only",
        )
        F = np.zeros(N)
        for r in c["nodal"]:
            F[6 * nd[r["node"]] : 6 * nd[r["node"]] + 6] += r["f"]
        u, R, diag = system.solve(F)
        rows = []
        for name, D, T, L, kb, B in rec:
            q = kb @ B @ T @ u[D]
            rows.append(
                {
                    "id": name,
                    "end_actions": B.T @ q,
                    "stations": [
                        {"t": t, "section_actions_N_Nm": equilibrium_matrix(t, L) @ q} for t in np.linspace(0, 1, 21)
                    ],
                }
            )
        out[c["id"]] = {
            "displacements": u.reshape(-1, 6),
            "reactions": R.reshape(-1, 6),
            "spring_reactions": (-springs * u).reshape(-1, 6),
            "members": rows,
            "solver": diag,
        }
    return plain(
        {
            "results": out,
            "node_ids": list(nd),
            "omitted_combinations": [c["id"] for c in m["combinations"]],
            "scope": "Force-based 3D straight elastic beams with varying coupled six-resultant sectional rigidity, nodal actions only",
        }
    )
