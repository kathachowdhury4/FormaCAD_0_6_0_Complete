"""Linear Euler-Bernoulli assembly with constrained joint/spring mechanics.
Bounded dense KKT solver with exact constraints and optional penalty comparison."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.advanced_frame import extended_model, shapes, line_equivalent
from kernels.structures.engine import local_stiffness, plain
from kernels.structures.reference_frame3d import Frame3D
from kernels.structures.schema import require, obj, items, num, integer, vector


def skew(x: "_sl_typing.Any") -> "_sl_typing.Any":
    a, b, c = x
    return np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])


def stiffness6(value: "_sl_typing.Any", label: "_sl_typing.Any") -> "_sl_typing.Any":
    require(isinstance(value, list) and len(value) == 6, label + " must be 6x6")
    A = np.array([vector(v, 6, label, -1e15, 1e15) for v in value])
    require(np.allclose(A, A.T, rtol=1e-10, atol=1e-9), "Non-symmetric " + label)
    scale = max(1.0, np.linalg.norm(A, 2))
    require(min(linalg.eigvalsh(A)) >= -1e-11 * scale, "Nonpositive " + label)
    return A


def offset_map(a: "_sl_typing.Any", b: "_sl_typing.Any") -> "_sl_typing.Any":
    O = np.eye(12)
    O[:3, 3:6] = -skew(a)
    O[6:9, 9:12] = -skew(b)
    return O


def connector(k: "_sl_typing.Any", values: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
    """Private local element DOFs on flexible/released coordinates; condense."""
    r = np.array(sorted(values), int)
    _a = np.setdiff1d(np.arange(12), r)
    # private variables q_r, existing q_a; elastic end connectors to nodal q_r
    if not len(r):
        return k, np.eye(12), np.zeros((12, 12))
    P = np.eye(12)
    P[r, :] = 0
    Z = np.eye(12)[:, r]
    S = np.diag([values[int(i)] for i in r])
    B = P.T @ k @ Z
    B[r, :] -= S
    C = Z.T @ k @ Z + S
    D = P.T @ k @ P
    D[np.ix_(r, r)] += S
    ev = linalg.eigvalsh(C)
    require(ev[0] > 1e-12 * ev[-1], "Dependent flexible-end coordinates")
    inv = linalg.solve(C, np.eye(len(r)), assume_a="pos")
    return D - B @ inv @ B.T, P - Z @ inv @ B.T, Z @ inv @ Z.T


def joint_frame(
    model: "_sl_typing.Any",
    connections: "_sl_typing.Any" = None,
    grounds: "_sl_typing.Any" = None,
    links: "_sl_typing.Any" = None,
    constraints: "_sl_typing.Any" = None,
    foundations: "_sl_typing.Any" = None,
    extra_loads: "_sl_typing.Any" = None,
    penalty: "float | int" = None,
) -> "_sl_typing.Any":
    m = extended_model(model)
    require(
        len(m["nodes"]) <= 100 and len(m["members"]) <= 400,
        "Joint constraints bounded to 100 nodes/400 members",
    )
    nd = {n["id"]: i for i, n in enumerate(m["nodes"])}
    X = np.array([n["xyz"] for n in m["nodes"]])
    N = 6 * len(nd)
    mats = {a["id"]: a for a in m["materials"]}
    secs = {a["id"]: a for a in m["sections"]}
    conns = connections or {}
    require(isinstance(conns, dict) and set(conns) <= {b["id"] for b in m["members"]}, "Unknown connection member")
    _base = Frame3D()
    K = np.zeros((N, N))
    Kg = K.copy()
    records = {}
    _load_records = {}

    def dof(k: "_sl_typing.Any") -> "_sl_typing.Any":
        require(k in nd, "Unknown node")
        return np.arange(6 * nd[k], 6 * nd[k] + 6)

    for b in m["members"]:
        require(b["kind"] == "frame", "Joint solver supports frames only")
        o = conns.get(b["id"], {})
        obj(o, ("offset_i", "offset_j", "end_stiffness", "rigid_zone_i", "rigid_zone_j"), (), "connection")
        a = np.array(vector(o.get("offset_i", [0] * 3), 3, "offset", -100, 100))
        z = np.array(vector(o.get("offset_j", [0] * 3), 3, "offset", -100, 100))
        i, j = nd[b["i"]], nd[b["j"]]
        v = X[j] - X[i]
        L = np.linalg.norm(v)
        require(L > 1e-8, "Zero length")
        zi = num(o.get("rigid_zone_i", 0), "rigid zone", 0, L * 0.49)
        zj = num(o.get("rigid_zone_j", 0), "rigid zone", 0, L * 0.49)
        a += zi * v / L
        z -= zj * v / L
        p0 = X[i] + a
        p1 = X[j] + z
        kn = Frame3D()
        kn.node(*p0)
        kn.node(*p1)
        mat = mats[b["material"]]
        sec = secs[b["section"]]
        idx = kn.member(
            0,
            1,
            mat["E"],
            mat["G"],
            sec["A"],
            sec["Iy"],
            sec["Iz"],
            sec["J"],
            rho=mat["rho"],
            vecxz=b.get("ref"),
        )
        T, l = kn._T(kn.elems[idx])
        require(l > 1e-8, "Zero offset member length")
        D = np.r_[dof(b["i"]), dof(b["j"])]
        T = T @ offset_map(a, z)
        k = local_stiffness({**mat, **sec, "rel": False}, l, "frame", "euler", sec)
        values = {int(j): 0.0 for j in b["release"]}
        extra = o.get("end_stiffness", {})
        require(isinstance(extra, dict), "End springs must be coordinate map")
        for j, s in extra.items():
            require(isinstance(j, str) and j.isdigit() and 0 <= int(j) < 12, "End coordinate index")
            require(int(j) not in values, "Repeated connection release")
            values[int(j)] = num(s, "end stiffness", 0, 1e15)
        kc, P, Z = connector(k, values)
        K[np.ix_(D, D)] += T.T @ kc @ T
        records[b["id"]] = (b, D, T, l, k, P, Z, mat, sec, values)
    for r in foundations or []:
        obj(r, ("member", "ky", "kz"), ("member", "ky", "kz"), "foundation")
        require(r["member"] in records, "Unknown foundation member")
        b, D, T, L, k, P, Z, _, _, v = records[r["member"]]
        require(not v, "Foundation with end releases not supported")
        ky = num(r["ky"], "ky per length", 0, 1e15)
        kz = num(r["kz"], "kz per length", 0, 1e15)
        q = np.zeros((12, 12))
        x, w = np.polynomial.legendre.leggauss(4)
        for a, wt in zip(x, w, strict=False):
            sh = shapes((a + 1) / 2, L)
            q += (ky * np.outer(sh[1], sh[1]) + kz * np.outer(sh[2], sh[2])) * L * wt / 2
        K[np.ix_(D, D)] += T.T @ q @ T
    for n in m["nodes"]:
        D = dof(n["id"])
        Kg[np.ix_(D, D)] += np.diag(n["spring"])
    for r in grounds or []:
        obj(r, ("node", "K"), ("node", "K"), "ground")
        D = dof(r["node"])
        Kg[np.ix_(D, D)] += stiffness6(r["K"], "ground stiffness")
    for r in links or []:
        obj(r, ("i", "j", "K"), ("i", "j", "K"), "link")
        require(r["i"] != r["j"], "Link endpoints coincide")
        D = np.r_[dof(r["i"]), dof(r["j"])]
        Q = stiffness6(r["K"], "link stiffness")
        K[np.ix_(D, D)] += np.block([[Q, -Q], [-Q, Q]])
    K += Kg
    C = []
    labels = []

    def row(co: "_sl_typing.Any", label: "_sl_typing.Any") -> "None":
        C.append(co)
        labels.append(label)

    for n in m["nodes"]:
        for j, f in enumerate(n["fix"]):
            if f:
                r = np.zeros(N)
                r[dof(n["id"])[j]] = 1
                row(r, f"fixed:{n['id']}:{j}")
    for h, c in enumerate(constraints or []):
        obj(c, ("type", "node", "axis", "rotational", "master", "slave", "dofs"), ("type",), "constraint")
        kind = c["type"]
        if kind == "axis":
            r = np.zeros(N)
            axis = np.array(vector(c["axis"], 3, "local axis", -1, 1))
            require(abs(np.linalg.norm(axis) - 1) < 1e-9, "Axis must be unit")
            rot = c.get("rotational", False)
            require(type(rot) is bool, "Bad rotational flag")
            r[dof(c["node"])[3:] if rot else dof(c["node"])[:3]] = axis
            row(r, f"axis:{h}")
        else:
            require(kind in ("equal", "rigid", "diaphragm"), "Unknown constraint type")
            a, b = c["master"], c["slave"]
            require(a != b, "Self constraint")
            A = dof(a)
            B = dof(b)
            offset = X[nd[b]] - X[nd[a]]
            if kind == "equal":
                D = items(c["dofs"], "tied dofs", 6, 1)
                require(len(set(D)) == len(D), "Duplicate DOF")
            elif kind == "rigid":
                D = list(range(6))
            else:
                require(abs(offset[2]) < 1e-8, "Diaphragm requires same elevation")
                D = [0, 1, 5]
            for j in D:
                j = integer(j, "dof", 0, 5)
                r = np.zeros(N)
                r[B[j]] = 1
                r[A[j]] = -1
                if kind != "equal" and j < 3:
                    r[A[3:]] = skew(offset)[j]
                row(r, f"{kind}:{h}:{j}")
    # Inactive coordinates not carrying any constraint are explicitly removed.
    C = np.array(C).reshape(-1, N)
    active = np.where((np.max(abs(K), axis=0) > 1e-12) | ((np.max(abs(C), axis=0) > 0) if len(C) else False))[0]
    inactive = np.setdiff1d(np.arange(N), active)
    Ka = K[np.ix_(active, active)]
    Ca = C[:, active]
    require(len(Ca) > 0, "No constraints")
    diag = np.sqrt(np.maximum(np.diag(Ka), max(1.0, np.max(abs(Ka))) * 1e-14))
    D = 1 / diag
    A = D[:, None] * Ka * D[None, :]
    B = Ca * D
    norms = np.linalg.norm(B, axis=1)
    require(np.all(norms > 0), "Empty constraint")
    B = B / norms[:, None]
    require(np.linalg.matrix_rank(B, tol=1e-10) == len(B), "Dependent or cyclic constraints")
    Q = linalg.null_space(B)
    require(Q.shape[1] > 0, "No free constrained coordinates")
    ev = linalg.eigvalsh(Q.T @ A @ Q)
    require(ev[0] > max(1e-12, 1e-11 * ev[-1]), "Constrained system mechanism or instability")
    M = np.block([[A, B.T], [B, np.zeros((len(B), len(B)))]])
    out = {}
    for c in m["cases"]:
        require(not c["settlement"], "Use advanced_frame for settlements; joint model assumes zero constraint RHS")
        F = np.zeros(N)
        loads = {k: np.zeros(12) for k in records}
        for r in c["nodal"]:
            F[dof(r["node"])] += r["f"]
        for k, (_b, _D, T, L, _k, _P, _Z, mat, sec, _) in records.items():
            # rotations from offset map leave translation block invariant
            R = T[:3, :3]
            q = R @ (mat["rho"] * sec["A"] * np.array(c["gravity"]))
            loads[k] += line_equivalent(0, 1, q, q, L)
        for n in m["nodes"]:
            F[dof(n["id"])[:3]] += n["mass_kg"] * np.array(c["gravity"])
        for r in c["uniform"] + c["line"]:
            k = r["member"]
            T, L = records[k][2:4]
            a, b = r.get("a", 0), r.get("b", 1)
            qa = np.array(r.get("qa", r.get("q")))
            qb = np.array(r.get("qb", r.get("q")))
            if r["system"] == "global":
                qa = T[:3, :3] @ qa
                qb = T[:3, :3] @ qb
            loads[k] += line_equivalent(a, b, qa, qb, L)
        for r in c["point"]:
            k = r["member"]
            T, L = records[k][2:4]
            f = np.array(r["f"])
            R = T[:3, :3]
            if r["system"] == "global":
                f = np.r_[R @ f[:3], R @ f[3:]]
            loads[k] += shapes(r["t"], L).T @ f
        for r in c["thermal"]:
            k = r["member"]
            mat, sec = records[k][7:9]
            f = mat["alpha"] * mat["E"] * sec["A"] * r["delta_k"]
            loads[k][[0, 6]] += np.array([-f, f])
        for r in extra_loads or []:
            obj(
                r,
                ("case", "member", "kind", "a", "b", "value", "axis"),
                ("case", "member", "kind", "a", "b", "value"),
                "additional action",
            )
            if r["case"] != c["id"]:
                continue
            k = r["member"]
            T, L = records[k][2:4]
            a = num(r["a"], "a", 0, 1)
            b = num(r["b"], "b", 0, 1)
            require(b > a, "Invalid load interval")
            val = num(r["value"], "value", -1e12, 1e12)
            if r["kind"] == "torsion":
                x, w = np.polynomial.legendre.leggauss(3)
                for z, wt in zip(x, w, strict=False):
                    loads[k] += shapes(a + (z + 1) * (b - a) / 2, L)[3] * val * L * (b - a) * wt / 2
            elif r["kind"] == "thermal_gradient":
                axis = integer(r.get("axis", 2), "bending rotation axis", 1, 2)
                mat, sec = records[k][7:9]
                I = sec["Iy" if axis == 1 else "Iz"]
                curv = mat["alpha"] * val
                loads[k] += mat["E"] * I * curv * (shapes(b, L)[3 + axis] - shapes(a, L)[3 + axis])
            else:
                raise ValueError("Unknown additional distributed action")
        for k, (_, D, T, L, ke, P, Z, _, _, _) in records.items():
            F[D] += T.T @ P.T @ loads[k]
        require(not len(inactive) or np.linalg.norm(F[inactive]) < 1e-8, "Load on inactive coordinate")
        scalevec = 1 / diag
        sol = linalg.solve(M, np.r_[scalevec * F[active], np.zeros(len(B))], assume_a="sym")
        u = np.zeros(N)
        u[active] = scalevec * sol[: len(active)]
        lam = sol[len(active) :] / norms
        R = -C.T @ lam
        res = np.linalg.norm(K @ u - F - R) / max(1, np.linalg.norm(F), np.linalg.norm(R))
        require(res < 1e-7 and np.linalg.norm(C @ u) < 1e-7, "Constraint equilibrium failed")
        mem = []
        for k, (_, D, T, L, ke, P, Z, _, _, v) in records.items():
            local = P @ (T @ u[D]) + Z @ loads[k]
            end = ke @ local - loads[k]
            mem.append(
                {
                    "id": k,
                    "local_end_actions": end,
                    "local_end_u": local,
                    "joint_end_u": T @ u[D],
                    "flexible_coordinates": list(v),
                }
            )
        ans = {
            "nodes": [
                {
                    "id": k,
                    "u": u[dof(k)],
                    "constraint_reaction": R[dof(k)],
                    "ground_reaction": -(Kg @ u)[dof(k)],
                }
                for k in nd
            ],
            "members": mem,
            "constraint_multipliers": -lam,
            "constraint_labels": labels,
            "residual": res,
            "constraint_error": np.linalg.norm(C @ u),
        }
        if penalty is not None:
            p = num(penalty, "dimensionless scaled penalty", 1e2, 1e10)
            up = linalg.solve(A + p * B.T @ B, scalevec * F[active], assume_a="pos")
            ans["penalty"] = {
                "factor": p,
                "constraint_error_scaled": np.linalg.norm(B @ up),
                "relative_displacement_difference": np.linalg.norm(up - sol[: len(active)])
                / max(1e-16, np.linalg.norm(sol[: len(active)])),
            }
        out[c["id"]] = ans
    return plain(
        {
            "results": out,
            "omitted_combinations": [c["id"] for c in m["combinations"]],
            "scope": "Linear frame with end-flexibility condensation, eccentric offsets, coupled links/supports and exact KKT constraints; base cases only; no nonlinear connections or design qualification",
        }
    )
