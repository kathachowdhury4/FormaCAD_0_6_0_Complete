"""Small-strain associative J2 isotropic hardening, 3D and plane strain.
Return mapping with committed state; algorithmic tangent in Mandel coordinates.
Numerical global equilibrium with load increments and state rollback."""

import typing as _sl_typing

import numpy as np
from scipy.sparse.linalg import spsolve
from kernels.structures.schema import require, num, integer, vector, items, indexed, ModelError
from kernels.structures.isoparametric import quadrature, dimensions, point_data, Bmatrix
from kernels.structures.sparse_core import Assembler
from kernels.structures.engine import plain

SQ = np.sqrt(2.0)
VOL = np.array([1.0, 1.0, 1.0, 0, 0, 0])
PDEV = np.eye(6) - np.outer(VOL, VOL) / 3


def constitutive(
    E: "_sl_typing.Any", nu: "_sl_typing.Any", fy: "_sl_typing.Any", H: "_sl_typing.Any"
) -> "tuple[_sl_typing.Any, ...]":
    G = E / (2 * (1 + nu))
    K = E / (3 * (1 - 2 * nu))
    C = K * np.outer(VOL, VOL) + 2 * G * PDEV
    return G, K, C


def update(
    eps: "_sl_typing.Any",
    ep: "_sl_typing.Any",
    alpha: "_sl_typing.Any",
    E: "_sl_typing.Any",
    nu: "_sl_typing.Any",
    fy: "_sl_typing.Any",
    H: "_sl_typing.Any",
) -> "tuple[_sl_typing.Any, ...]":
    G, K, C = constitutive(E, nu, fy, H)
    trial = C @ (eps - ep)
    s = PDEV @ trial
    norm = np.linalg.norm(s)
    q = np.sqrt(1.5) * norm
    phi = q - fy - H * alpha
    if phi <= 1e-10 * max(1.0, fy):
        return trial, C, ep, alpha
    require(norm > 0, "Plastic return degenerate")
    n = s / norm
    d = phi / (3 * G + H)
    new_ep = ep + d * np.sqrt(1.5) * n
    new_alpha = alpha + d
    stress = trial - 2 * G * d * np.sqrt(1.5) * n
    # derivative of radial correction using trial deviatoric stress.
    a = 2 * G * np.sqrt(1.5)
    D = C - a * (np.outer(n, np.sqrt(1.5) * 2 * G * n / (3 * G + H)) + d * 2 * G / norm * (PDEV - np.outer(n, n)))
    return stress, D, new_ep, new_alpha


def material_history(
    strains: "_sl_typing.Any",
    E: "float | int",
    nu: "float | int",
    yield_stress: "float | int",
    hardening: "float | int" = 0.0,
) -> "_sl_typing.Any":
    E = num(E, "E", 1e3, 1e13)
    nu = num(nu, "nu", -0.95, 0.499)
    fy = num(yield_stress, "yield", 1, 1e12)
    H = num(hardening, "hardening", 0, 1e13)
    ep = np.zeros(6)
    a = 0.0
    out = []
    for r in items(strains, "engineering strains", 10000, 1):
        e = np.array(vector(r, 6, "xx yy zz xy yz zx", -1, 1))
        e[3:] /= SQ
        s, k, ep, a = update(e, ep, a, E, nu, fy, H)
        p = s.copy()
        p[3:] /= SQ
        out.append(
            {
                "stress_pa": p,
                "von_mises_pa": np.sqrt(1.5) * np.linalg.norm(PDEV @ s),
                "plastic_equivalent_strain": a,
                "plastic_strain_mandel": ep,
                "tangent_mandel_pa": k,
            }
        )
    return plain(
        {
            "history": out,
            "scope": "3D small strain J2 with linear isotropic hardening, engineering input shear; Mandel tangent. No cyclic kinematic hardening or damage.",
        }
    )


def continuum_plastic(
    project: "_sl_typing.Any", steps: "int" = 8, max_iterations: "int" = 35, tolerance: "float | int" = 1e-7
) -> "_sl_typing.Any":
    p = project
    d = {"solid": 3, "plane_strain": 2}.get(p["mode"])
    require(d is not None, "Mode")
    ns = indexed(items(p["nodes"], "nodes", 1000, d + 1), "node")
    ix = {k: i for i, k in enumerate(ns)}
    X = np.array([vector(r["xyz"], d, "xyz") for r in ns.values()])
    N = d * len(X)
    fix = []
    F = np.zeros(N)
    pre = np.zeros(N)
    for i, r in enumerate(ns.values()):
        f = r["fix"]
        require(len(f) == d and all(type(x) is bool for x in f), "Fixity")
        fix.extend(d * i + j for j, v in enumerate(f) if v)
    fixed = np.array(fix, int)
    free = np.setdiff1d(np.arange(N), fixed)
    mats = indexed(items(p["materials"], "materials", 100, 1), "material")
    records = []
    st = []
    used = set()
    for r in indexed(items(p["elements"], "elements", 2000, 1), "element").values():
        kind = r["type"]
        require(kind in (("Q4", "Q8", "T3") if d == 2 else ("T4", "T10", "H8")), "Type")
        _, n = dimensions(kind)
        require(len(r["nodes"]) == n and len(set(r["nodes"])) == n and set(r["nodes"]) <= set(ns), "Connectivity")
        a = [ix[k] for k in r["nodes"]]
        used.update(a)
        idx = np.array([d * i + j for i in a for j in range(d)])
        m = mats[r["material"]]
        params = (
            num(m["E"], "E", 1e3, 1e13),
            num(m["nu"], "nu", -0.95, 0.499),
            num(m["fy"], "fy", 1, 1e12),
            num(m.get("H", 0), "H", 0, 1e13),
        )
        t = num(r.get("thickness", 1), "thickness", 1e-8, 1e4) if d == 2 else 1
        gp = []
        for xi, w in quadrature(kind):
            Nsh, G, J, pos = point_data(kind, X[a], xi)
            Q = Bmatrix(G, Nsh, pos, p["mode"])
            B = np.zeros((6, len(idx)))
            if d == 2:
                B[[0, 1, 3]] = Q
                B[3] /= SQ
            else:
                B = Q
                B[3:] /= SQ
            gp.append((B, J * w * t, pos))
            st.append((np.zeros(6), 0.0))
        records.append((r["id"], idx, params, gp))
    require(used == set(range(len(X))), "Isolated node")
    for r in p.get("loads", []):
        i = ix[r["node"]]
        F[d * i : d * i + d] += vector(r["f"], d, "force")
    for r in p.get("prescribed", []):
        i = ix[r["node"]]
        v = vector(r["u"], d, "prescribed", -0.5, 0.5)
        require(all(not k or d * i + j in fixed for j, k in enumerate(v)), "Prescribed free coordinate")
        pre[d * i : d * i + d] = v

    def assemble(u: "_sl_typing.Any", state: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        A = Assembler(N)
        I = np.zeros(N)
        new = []
        rows = []
        j = 0
        for name, idx, par, gp in records:
            K = np.zeros((len(idx), len(idx)))
            f = np.zeros(len(idx))
            out = []
            for B, w, pos in gp:
                ep, a = state[j]
                j += 1
                s, C, epp, ap = update(B @ u[idx], ep, a, *par)
                new.append((epp, ap))
                K += B.T @ C @ B * w
                f += B.T @ s * w
                out.append({"xyz": pos, "stress_mandel_pa": s, "equivalent_plastic_strain": ap})
            I[idx] += f
            A.add(idx, K)
            rows.append({"id": name, "gauss": out})
        return I, A.matrix(), new, rows

    n = integer(steps, "steps", 1, 500)
    mi = integer(max_iterations, "max iterations", 2, 100)
    tol = num(tolerance, "tolerance", 1e-10, 1e-4)
    u = np.zeros(N)
    hist = []
    for target in np.linspace(0, 1, n + 1)[1:]:
        v = u.copy()
        v[fixed] = target * pre[fixed]
        logs = []
        for _it in range(mi):
            I, K, ss, rr = assemble(v, st)
            R = I[free] - target * F[free]
            scale = max(1, np.linalg.norm(I), np.linalg.norm(target * F))
            err = np.linalg.norm(R) / scale
            logs.append(err)
            if err < tol:
                break
            delta = spsolve(K[free, :][:, free], -R)
            require(np.isfinite(delta).all(), "Plastic tangent singular")
            for ls in range(15):
                z = v.copy()
                z[free] += 2.0 ** (-ls) * delta
                J, *_ = assemble(z, st)
                if np.linalg.norm(J[free] - target * F[free]) / scale < err:
                    v = z
                    break
            else:
                raise ModelError("Plastic continuum line search failed")
        else:
            raise ModelError("Plastic continuum not converged")
        u, st = v, ss
        hist.append({"factor": target, "residuals": logs, "max_equivalent_plastic_strain": max(a for _, a in st)})
    return plain(
        {
            "nodes": [
                {"id": k, "u": u[d * i : d * i + d], "reaction": (I - F)[d * i : d * i + d]} for i, k in enumerate(ns)
            ],
            "elements": rr,
            "history": hist,
            "scope": "Small-strain J2 associative plastic continuum, isotropic hardening, fixed prescribed motions and nodal actions; no localization regularization or large-strain plasticity",
        }
    )
