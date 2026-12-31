"""Incremental 3D elastic frame construction with generalized Kelvin creep.

At installation, reference local end displacements equal the current geometry.
The constitutive model applies scalar creep compliance to the full elastic
member stiffness (including bending and torsion). This approximates uniform
viscoelastic material and does not model cracking or nonuniform aging.
"""

import typing as _sl_typing

import numpy as np
from kernels.structures.advanced_frame import extended_model, make_element
from kernels.structures.reference_frame3d import Frame3D
from kernels.structures.sparse_core import Assembler, SparseSystem
from kernels.structures.schema import require, num, items, vector
from kernels.structures.engine import plain


def staged_frame(
    model: "_sl_typing.Any", stages: "_sl_typing.Any", creep_models: "_sl_typing.Any" = None
) -> "_sl_typing.Any":
    m = extended_model(model)
    nd = {r["id"]: i for i, r in enumerate(m["nodes"])}
    n = 6 * len(nd)
    xyz = np.array([r["xyz"] for r in m["nodes"]])
    require(not any(any(r["spring"]) for r in m["nodes"]), "Staged elastic support springs not yet supported")
    require(
        all(r["kind"] == "frame" and not r["release"] for r in m["members"]),
        "Prismatic unreleased frame members only",
    )
    kernel = Frame3D()
    for p in xyz:
        kernel.node(*p)
    mats = {r["id"]: r for r in m["materials"]}
    secs = {r["id"]: r for r in m["sections"]}
    elements = {r["id"]: make_element(r, nd, xyz, mats, secs, kernel) for r in m["members"]}
    cm = creep_models or {}
    require(isinstance(cm, dict) and set(cm) <= set(elements), "Unknown creep member")
    kelvin = {}
    for k in elements:
        terms = items(cm.get(k, []), "Kelvin terms", 30)
        kelvin[k] = (
            np.array([num(t["ratio"], "compliance ratio", 0, 100) for t in terms]),
            np.array([num(t["tau_s"], "retardation time", 1e-6, 1e15) for t in terms]),
        )
    u = np.zeros(n)
    F = np.zeros(n)
    fix = np.array([v for r in m["nodes"] for v in r["fix"]], bool)
    active = {}
    history = []
    t0 = 0.0
    for s in items(stages, "stages", 200, 1):
        t = num(s["time_s"], "stage time", t0, 1e15)
        dt = t - t0
        t0 = t
        for k in s.get("remove", []):
            require(k in active, "Remove inactive member")
            del active[k]
        fresh = set()
        for r in items(s.get("activate", []), "activation", 4000):
            k = r["member"]
            require(k in elements and k not in active, "Invalid member activation")
            e = elements[k]
            z = e.T @ u[e.dof]
            initial = np.array(
                vector(r.get("free_local_deformation", [0] * 12), 12, "initial free deformation", -0.5, 0.5)
            )
            strain = num(r.get("initial_axial_strain", 0.0), "initial axial strain", -0.1, 0.1)
            initial[6] += strain * e.L
            initial_force = num(r.get("initial_axial_force", 0.0), "initial axial tension", -1e12, 1e12)
            initial[6] -= initial_force * e.L / (e.mat["E"] * e.sec["A"])
            active[k] = {
                "reference": z + initial,
                "creep": np.zeros((len(kelvin[k][0]), 12)),
                "shrinkage": 0.0,
                "age_ratio": 1.0,
            }
            fresh.add(k)
        require(active, "No active members")
        for k, value in s.get("shrinkage", {}).items():
            require(k in active, "Shrinkage for inactive member")
            active[k]["shrinkage"] = num(value, "total axial free shrinkage", -0.1, 0.1)
        for k, value in s.get("age_ratio", {}).items():
            require(k in active, "Age ratio for inactive member")
            active[k]["age_ratio"] = num(value, "elastic stiffness age ratio", 1e-4, 10)
        for r in items(s.get("restraints", []), "restraint changes", 2000):
            i = nd[r["node"]]
            b = r["fix"]
            require(isinstance(b, list) and len(b) == 6 and all(type(v) is bool for v in b), "Invalid restraint")
            fix[6 * i : 6 * i + 6] = b
            if "u" in r:
                prescribed = vector(r["u"], 6, "prescribed displacement", -0.5, 0.5)
                for j, v in enumerate(b):
                    if v:
                        u[6 * i + j] = prescribed[j]
                    else:
                        require(prescribed[j] == 0, "Motion only on restrained coordinate")
        for r in items(s.get("load_increment", []), "load increments", 4000):
            i = nd[r["node"]]
            F[6 * i : 6 * i + 6] += vector(r["f"], 6, "nodal load")
        asm = Assembler(n)
        rhs = F.copy()
        states = {}
        connected = set()
        for k, st in active.items():
            e = elements[k]
            ratios, tau = kelvin[k]
            decay = np.exp(-(0 if k in fresh else dt) / tau)
            J = ratios * (1 - decay)
            old = decay[:, None] * st["creep"]
            effective = 1 / (1 / st["age_ratio"] + J.sum())
            offset = st["reference"] + old.sum(axis=0)
            offset = offset.copy()
            offset[6] += st["shrinkage"] * e.L
            asm.add(e.dof, effective * (e.T.T @ e.k @ e.T))
            rhs[e.dof] += effective * (e.T.T @ e.k @ offset)
            states[k] = (old, J, effective, offset)
            connected.update(e.dof.tolist())
        K = asm.matrix()
        allowed = [i for i in range(n) if i not in connected]
        sys = SparseSystem(K, np.flatnonzero(fix), allow_inactive=allowed)
        prescribed = np.zeros(n)
        prescribed[fix] = u[fix]
        sol, re, diag = sys.solve(rhs, prescribed)
        sol[sys.inactive] = u[sys.inactive]
        u = sol
        members = []
        for k, st in active.items():
            e = elements[k]
            old, J, eff, offset = states[k]
            strain_equiv = eff * (e.T @ u[e.dof] - offset)
            st["creep"] = old + J[:, None] * strain_equiv
            actions = e.k @ strain_equiv
            members.append(
                {
                    "id": k,
                    "local_end_actions": actions,
                    "creep_local_deformation": st["creep"].sum(axis=0),
                    "effective_stiffness_ratio": eff,
                    "shrinkage_strain": st["shrinkage"],
                    "age_ratio": st["age_ratio"],
                }
            )
        history.append(
            {
                "stage": s.get("id", str(len(history) + 1)),
                "time_s": t,
                "displacements": u.reshape(-1, 6).copy(),
                "support_reactions": re.reshape(-1, 6),
                "cumulative_nodal_loads": F.reshape(-1, 6).copy(),
                "active_members": members,
                "solver": diag,
            }
        )
    return plain(
        {
            "node_ids": list(nd),
            "history": history,
            "scope": "Staged small-displacement 3D elastic frame with stress-free activation, initial axial prestress, restraint motion, and generalized Kelvin compliance. Nodal loading only; no span-load history, cracking, geometric nonlinearity, or certified construction model.",
        }
    )
