"""Independent foundation contact, rigid cap and plate-ground interaction."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from scipy.optimize import minimize
from kernels.structures.schema import require, num, integer, vector, items
from kernels.structures.engine import plain


def footing_contact(
    width: "float | int",
    length: "float | int",
    vertical_force: "float | int",
    moment_x: "float | int",
    moment_y: "float | int",
    subgrade: "float | int",
    quadrature: "int" = 32,
) -> "_sl_typing.Any":
    b = num(width, "width", 1e-4, 1e4)
    l = num(length, "length", 1e-4, 1e4)
    N = num(vertical_force, "compression", 1e-5, 1e15)
    Mx = num(moment_x, "Mx")
    My = num(moment_y, "My")
    k = num(subgrade, "Winkler modulus", 1e-4, 1e15)
    n = integer(quadrature, "quadrature", 8, 100)
    require(abs(My / N) < b / 2 and abs(Mx / N) < l / 2, "Resultant outside footing")
    # Scaled positions and rotations, mid-cell quadrature; minimization of convex potential.
    x = (np.arange(n) + 0.5) / n - 0.5
    y = x.copy()
    A = np.array([[1, yy, xx] for xx in x for yy in y])
    w = b * l / n**2
    target = np.array([N, Mx / l, My / b])
    s = N / (b * l * k)

    def state(q: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        z = A @ q
        positive = np.maximum(z, 0)
        return (
            0.5 * positive @ positive * w / (b * l) - q @ target / N,
            A.T @ positive * w / (b * l) - target / N,
        )

    opt = minimize(
        lambda q: state(q),
        np.array([1.0, 12 * Mx / (N * l), 12 * My / (N * b)]),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-10, "maxiter": 250},
    )
    q = opt.x
    z = A @ q
    p = k * s * np.maximum(z, 0)
    r = A.T @ p * w
    res = np.linalg.norm(r - target) / N
    require(res < 1e-6, "Contact equilibrium unresolved; refine quadrature")
    return plain(
        {
            "settlement_m": s * q[0],
            "rotation_about_x": s * q[1] / l,
            "rotation_about_y_slope": s * q[2] / b,
            "contact_area_m2": w * np.count_nonzero(p),
            "maximum_cell_pressure_pa": p.max(),
            "cell_pressure_pa": p.reshape(n, n),
            "resultant": [r[0], r[1] * l, r[2] * b],
            "relative_equilibrium": res,
            "scope": "Rigid rectangular footing, compression-only linear Winkler contact, cell quadrature; no ultimate bearing or geotechnical code design.",
        }
    )


def pile_cap(
    piles: "_sl_typing.Any",
    force: "_sl_typing.Any",
    moment: "_sl_typing.Any",
    origin: "tuple[_sl_typing.Any, ...]" = (0, 0, 0),
) -> "_sl_typing.Any":
    O = np.array(vector(list(origin), 3, "origin"))
    F = np.r_[vector(force, 3, "force"), vector(moment, 3, "moment")]
    P = []
    K = np.zeros((6, 6))
    for p in items(piles, "piles", 1000, 2):
        r = np.array(vector(p["xyz"], 3, "pile position")) - O
        k = np.array(vector(p["stiffness"], 3, "global translation stiffness", 0, 1e15))
        x, y, z = r
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        B = np.c_[np.eye(3), -cross]
        K += B.T @ np.diag(k) @ B
        P.append((r, k, B))
    d = K.diagonal()
    require(np.all(d > 0), "Unrestrained cap rigid coordinate")
    D = 1 / np.sqrt(d)
    A = D[:, None] * K * D[None, :]
    ev = linalg.eigvalsh(A)
    require(ev[0] > ev[-1] * 1e-11, "Pile cap mechanism")
    q = D * linalg.solve(A, D * F, assume_a="pos")
    results = []
    for r, k, B in P:
        u = B @ q
        f = k * u
        results.append({"xyz_m": r + O, "displacement_m": u, "pile_force_N": f})
    return plain(
        {
            "cap_translation_m": q[:3],
            "cap_rotation_rad": q[3:],
            "piles": results,
            "force_moment_residual": K @ q - F,
            "scope": "Rigid cap with independent three-direction linear pile-head springs; no group soil continuum, bending head fixity or uplift law.",
        }
    )


def strut_tie(
    nodes: "_sl_typing.Any",
    members: "_sl_typing.Any",
    loads: "_sl_typing.Any",
    concrete_strut_limit: "float | int",
    steel_tie_limit: "float | int",
) -> "_sl_typing.Any":
    from scipy.optimize import linprog

    X = np.array([vector(x, 3, "node") for x in items(nodes, "nodes", 100, 2)])
    n = len(X)
    fc = num(concrete_strut_limit, "compression", 1, 1e12)
    fy = num(steel_tie_limit, "tension", 1, 1e12)
    B = np.zeros((3 * n, len(members)))
    L = []
    kind = []
    require(isinstance(members, list) and 1 <= len(members) <= 300, "Member limit")
    for j, m in enumerate(members):
        i = integer(m["i"], "i", 0, n - 1)
        k = integer(m["j"], "j", 0, n - 1)
        v = X[k] - X[i]
        l = np.linalg.norm(v)
        require(l > 1e-9, "Coincident nodes")
        B[3 * i : 3 * i + 3, j] = v / l
        B[3 * k : 3 * k + 3, j] = -v / l
        L.append(l)
        kind.append(m.get("kind", "both"))
        require(kind[-1] in ("strut", "tie", "both"), "Unknown member type")
    # Known nodal forces including support reactions. Positive tie/negative strut.
    F = np.array([vector(v, 3, "nodal force") for v in loads]).ravel()
    require(len(F) == 3 * n, "Provide all applied and reaction forces")
    bounds = [(0, 0) if k == "strut" else (0, None) for k in kind] + [(0, 0) if k == "tie" else (0, None) for k in kind]
    cost = np.r_[np.array(L) / fy, np.array(L) / fc]
    r = linprog(cost, A_eq=np.c_[B, -B], b_eq=-F, bounds=bounds, method="highs")
    require(r.success, "No statically admissible strut-and-tie solution")
    count = len(members)
    N = r.x[:count] - r.x[count:]
    return plain(
        {
            "forces_N": N,
            "required_tie_area_m2": r.x[:count] / fy,
            "required_strut_area_m2": r.x[count:] / fc,
            "equilibrium_residual": B @ N + F,
            "minimum_volume_proxy_m3": r.fun,
            "scope": "Linear programming lower-bound equilibrium; user supplies nodal reactions, topology and stress limits. No nodal-zone or anchorage checks.",
        }
    )
