"""Small-displacement staged elastic axial structure, stress-free element
activation, removal with force redistribution, changing restraints and cumulative
loads. Initial strain/stress reference offsets explicit. No creep integration."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.schema import require, num, vector, items, indexed
from kernels.structures.engine import plain


def staged_truss(nodes: "_sl_typing.Any", bars: "_sl_typing.Any", stages: "_sl_typing.Any") -> "_sl_typing.Any":
    nd = indexed(items(nodes, "nodes", 200, 2), "node")
    ix = {k: i for i, k in enumerate(nd)}
    X = np.array([vector(n["xyz"], 3, "xyz") for n in nd.values()])
    N = 3 * len(X)
    elements = {}
    fix = np.zeros(N, bool)
    u = np.zeros(N)
    F = np.zeros(N)
    for k, n in nd.items():
        f = n["fix"]
        require(len(f) == 3 and all(type(x) is bool for x in f), "Fixity")
        fix[3 * ix[k] : 3 * ix[k] + 3] = f
    for e in indexed(items(bars, "bars", 600, 1), "bar").values():
        i, j = ix[e["i"]], ix[e["j"]]
        v = X[j] - X[i]
        L = np.linalg.norm(v)
        require(L > 1e-8, "Zero span")
        B = np.r_[-v / L, v / L]
        D = np.r_[np.arange(3 * i, 3 * i + 3), np.arange(3 * j, 3 * j + 3)]
        A = num(e["A"], "area", 1e-12, 1e4)
        E = num(e["E"], "E", 1e3, 1e13)
        elements[e["id"]] = (D, B, E * A / L, L, A, E)
    active = {}
    history = []
    for s in items(stages, "stages", 200, 1):
        for k in s.get("remove", []):
            require(k in active, "Removal of inactive bar")
            del active[k]
        for r in s.get("activate", []):
            k = r["id"]
            require(k in elements and k not in active, "Invalid activation")
            D, B, stiff, L, A, E = elements[k]
            init = num(r.get("initial_strain", 0), "initial strain", -0.2, 0.2)
            stress = num(r.get("initial_stress", 0), "initial stress", -1e12, 1e12)
            # Stress-free at current state by default, with explicit eigenstrain and initial stress.
            active[k] = B @ u[D] + L * init - stress * A / stiff
        require(active, "No active bars")
        for r in s.get("restraints", []):
            i = ix[r["node"]]
            v = r["fix"]
            require(len(v) == 3 and all(type(x) is bool for x in v), "Fixity")
            fix[3 * i : 3 * i + 3] = v
        for r in s.get("load_increment", []):
            i = ix[r["node"]]
            F[3 * i : 3 * i + 3] += vector(r["f"], 3, "load", -1e12, 1e12)
        K = np.zeros((N, N))
        RHS = F.copy()
        for k, z in active.items():
            D, B, c, L, A, E = elements[k]
            K[np.ix_(D, D)] += c * np.outer(B, B)
            RHS[D] += c * z * B
        free = np.where(~fix)[0]
        restrained = np.where(fix)[0]
        inactive = free[np.diag(K)[free] < 1e-12]
        require(np.linalg.norm(RHS[inactive]) < 1e-8, "Loaded inactive degree")
        free = np.setdiff1d(free, inactive)
        if len(free):
            Kf = K[np.ix_(free, free)]
            diag = np.sqrt(np.diag(Kf))
            require(np.min(linalg.eigvalsh(Kf / diag[:, None] / diag[None, :])) > 1e-10, "Unstable stage")
            u[free] = linalg.solve(Kf, RHS[free] - K[np.ix_(free, restrained)] @ u[restrained], assume_a="pos")
        # Newly installed restraints keep previously staged coordinate value.
        reaction = K @ u - RHS
        require(np.linalg.norm(reaction[free]) < 1e-7 * max(1, np.linalg.norm(RHS)), "Stage equilibrium failed")
        history.append(
            {
                "id": s.get("id", str(len(history) + 1)),
                "active_bars": list(active),
                "u": u.reshape(-1, 3).copy(),
                "reaction": reaction.reshape(-1, 3),
                "cumulative_loads": F.reshape(-1, 3).copy(),
                "bar_forces": [
                    {"id": k, "force_N": elements[k][2] * (elements[k][1] @ u[elements[k][0]] - z)}
                    for k, z in active.items()
                ],
            }
        )
    return plain(
        {
            "node_ids": list(nd),
            "history": history,
            "scope": "Linear staged axial structure with activation reference and fixed-coordinate installation; no time-dependent concrete or bending stage design",
        }
    )


def stage_example() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return {
        "nodes": [
            {"id": "A", "xyz": [0, 0, 0], "fix": [True] * 3},
            {"id": "B", "xyz": [2, 0, 0], "fix": [False, True, True]},
        ],
        "bars": [
            {"id": "E1", "i": "A", "j": "B", "A": 0.01, "E": 2e11},
            {"id": "E2", "i": "A", "j": "B", "A": 0.01, "E": 2e11},
        ],
        "stages": [
            {
                "id": "first",
                "activate": [{"id": "E1"}],
                "load_increment": [{"node": "B", "f": [10000, 0, 0]}],
            },
            {
                "id": "second",
                "activate": [{"id": "E2"}],
                "load_increment": [{"node": "B", "f": [10000, 0, 0]}],
            },
            {"id": "third", "remove": ["E1"]},
        ],
    }
