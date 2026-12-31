"""Incremental staged axial structure with linear viscoelastic Kelvin chains.
Implicit end-of-step stress over each interval. Stress-free activation reference."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.schema import require, num, vector, indexed, items
from kernels.structures.engine import plain


def staged_creep_truss(nodes: "_sl_typing.Any", bars: "_sl_typing.Any", stages: "_sl_typing.Any") -> "_sl_typing.Any":
    nd = indexed(items(nodes, "nodes", 200, 2), "node")
    ix = {k: i for i, k in enumerate(nd)}
    X = np.array([vector(r["xyz"], 3, "xyz") for r in nd.values()])
    N = 3 * len(X)
    fix = np.zeros(N, dtype=bool)
    u = np.zeros(N)
    F = np.zeros(N)
    models = {}
    for key, r in nd.items():
        f = r["fix"]
        require(isinstance(f, list) and len(f) == 3 and all(type(v) is bool for v in f), "Invalid restraints")
        fix[3 * ix[key] : 3 * ix[key] + 3] = f
    for b in indexed(items(bars, "bars", 600, 1), "bar").values():
        i, j = ix[b["i"]], ix[b["j"]]
        v = X[j] - X[i]
        L = np.linalg.norm(v)
        require(L > 1e-7, "Zero length bar")
        B = np.r_[-v / L, v / L]
        D = np.r_[np.arange(3 * i, 3 * i + 3), np.arange(3 * j, 3 * j + 3)]
        A = num(b["A"], "area", 1e-12, 1e5)
        E = num(b["E"], "E", 1e3, 1e13)
        terms = items(b.get("kelvin_terms", []), "Kelvin terms", 30)
        Es = np.array([num(t["E"], "Kelvin E", 1e3, 1e13) for t in terms])
        tau = np.array([num(t["tau"], "retardation s", 1e-6, 1e15) for t in terms])
        models[b["id"]] = (D, B, L, A, E, Es, tau)
    active = {}
    prev = 0.0
    history = []
    for i, s in enumerate(items(stages, "stages", 300, 1)):
        t = num(s["time_s"], "time", prev, 1e15)
        dt = t - prev
        prev = t
        for key in s.get("remove", []):
            require(key in active, "Inactive removal")
            active.pop(key)
        fresh = set()
        for key in s.get("activate", []):
            require(key in models and key not in active, "Invalid activation")
            D, B, L, A, E, Es, tau = models[key]
            active[key] = {"reference": B @ u[D] / L, "creep": np.zeros(len(Es)), "shrinkage": 0.0, "E": E}
            fresh.add(key)
        require(active, "No active bars")
        for key, val in s.get("shrinkage", {}).items():
            require(key in active, "Shrinkage for inactive bar")
            active[key]["shrinkage"] = num(val, "total free shrinkage", -0.1, 0.1)
        for key, val in s.get("age_modulus", {}).items():
            require(key in active, "Age modulus for inactive bar")
            active[key]["E"] = num(val, "instantaneous E", 1e3, 1e13)
        for r in s.get("restraints", []):
            j = ix[r["node"]]
            v = r["fix"]
            require(isinstance(v, list) and len(v) == 3 and all(type(a) is bool for a in v), "Invalid restraint")
            fix[3 * j : 3 * j + 3] = v
        for r in s.get("load_increment", []):
            j = ix[r["node"]]
            F[3 * j : 3 * j + 3] += vector(r["f"], 3, "force")
        K = np.zeros((N, N))
        rhs = F.copy()
        terms = {}
        for key, st in active.items():
            D, B, L, A, E, Es, tau = models[key]
            age = 0.0 if key in fresh else dt
            decay = np.exp(-age / tau)
            J = (1 - decay) / Es
            old = st["creep"] * decay
            effective = 1 / (1 / st["E"] + J.sum())
            offset = st["reference"] + st["shrinkage"] + old.sum()
            K[np.ix_(D, D)] += effective * A / L * np.outer(B, B)
            rhs[D] += effective * A * offset * B
            terms[key] = (old, J, effective, offset)
        free = np.where(~fix)[0]
        fixed = np.where(fix)[0]
        inactive = free[np.diag(K)[free] < 1e-12]
        require(np.linalg.norm(rhs[inactive]) < 1e-8, "Load on inactive coordinate")
        free = np.setdiff1d(free, inactive)
        if len(free):
            A = K[np.ix_(free, free)]
            d = 1 / np.sqrt(A.diagonal())
            Q = d[:, None] * A * d[None, :]
            ev = linalg.eigvalsh(Q)
            require(ev[0] > max(1e-12, ev[-1] * 1e-11), "Unstable stage")
            u[free] = d * linalg.solve(Q, d * (rhs[free] - K[np.ix_(free, fixed)] @ u[fixed]), assume_a="pos")
        reaction = K @ u - rhs
        err = np.linalg.norm(reaction[free]) / max(1, np.linalg.norm(rhs))
        require(err < 1e-7, "Stage equilibrium failed")
        out = []
        for key, st in active.items():
            D, B, L, A, E, Es, tau = models[key]
            old, J, eff, offset = terms[key]
            stress = eff * (B @ u[D] / L - offset)
            st["creep"] = old + J * stress
            out.append(
                {
                    "id": key,
                    "stress_pa": stress,
                    "axial_force_N": stress * A,
                    "creep_strain": st["creep"].sum(),
                    "shrinkage_strain": st["shrinkage"],
                    "instantaneous_modulus_pa": st["E"],
                }
            )
        history.append(
            {
                "time_s": t,
                "stage": s.get("id", str(i + 1)),
                "nodes": u.reshape(-1, 3).copy(),
                "reactions": reaction.reshape(-1, 3),
                "members": out,
                "free_residual": err,
            }
        )
    return plain(
        {
            "node_ids": list(nd),
            "history": history,
            "scope": "Small displacement axial staged Kelvin creep with stress-free activation, cumulative nodal loads, supplied shrinkage/age modulus. End-step stress approximation; no cracked concrete or bending.",
        }
    )
