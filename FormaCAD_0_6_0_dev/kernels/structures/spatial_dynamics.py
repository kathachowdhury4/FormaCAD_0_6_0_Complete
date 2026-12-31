"""Geometrically nonlinear 3D frame dynamics in bounded rotation-vector charts.

Six reference-coordinate DOFs per node, finite-rotation midpoint Cosserat
elements, consistent strain-energy tangent and optional uncoupled kinematic
section plasticity. Lumped chart inertia is an approximation to rigid-body
rotational dynamics (not a full SO(3) momentum integrator).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import solve

from kernels.structures.advanced_frame import extended_model
from kernels.structures.engine import plain
from kernels.structures.force_beam import sectional_matrix
from kernels.structures.rod3d import basis, strain_vector
from kernels.structures.schema import index_hash, indexed, integer, items, ModelError, num, obj, require, vector


@dataclass(frozen=True)
class Rod:
    name: str
    X: np.ndarray
    Q: np.ndarray
    L: float
    D: np.ndarray
    dofs: np.ndarray
    yield_limit: np.ndarray
    hardening: np.ndarray


def strain_derivatives(rod: Rod, q: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First and second central-difference derivatives of objective strains."""
    X, Q, L = rod.X, rod.Q, rod.L
    g = strain_vector(X, q, Q, L)
    h = step * np.tile([L, L, L, 1.0, 1.0, 1.0], 2)
    eye = np.diag(h)
    J = np.zeros((6, 12))
    H = np.zeros((6, 12, 12))
    for i in range(12):
        a = strain_vector(X, q + eye[i], Q, L)
        b = strain_vector(X, q - eye[i], Q, L)
        J[:, i] = (a - b) / (2 * h[i])
        H[:, i, i] = (a + b - 2 * g) / h[i] ** 2
        for j in range(i):
            v, w = eye[i], eye[j]
            z = (
                strain_vector(X, q + v + w, Q, L)
                - strain_vector(X, q + v - w, Q, L)
                - strain_vector(X, q - v + w, Q, L)
                + strain_vector(X, q - v - w, Q, L)
            ) / (4 * h[i] * h[j])
            H[:, i, j] = H[:, j, i] = z
    return g, J, H


def section_response(
    rod: Rod, g: np.ndarray, p_old: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return map in generalized strain space, no committed-state mutation."""
    D = rod.D
    if not np.any(np.isfinite(rod.yield_limit)):
        return D @ g, D, p_old.copy(), float(0.5 * rod.L * g @ D @ g), 0.0
    k = np.diag(D)
    trial = k * (g - p_old)
    eta = trial - rod.hardening * p_old
    gamma = np.maximum(np.abs(eta) - rod.yield_limit, 0) / (k + rod.hardening)
    p = p_old + gamma * np.sign(eta)
    s = k * (g - p)
    tangent = np.diag(np.where(gamma > 0, k * rod.hardening / (k + rod.hardening), k))
    finite = np.isfinite(rod.yield_limit)
    diss = float(rod.L * (rod.yield_limit[finite] @ gamma[finite]))
    elastic = g - p
    energy = float(0.5 * rod.L * (elastic @ D @ elastic + np.dot(rod.hardening, p * p)))
    return s, tangent, p, energy, diss


def response(
    rod: Rod, q: np.ndarray, p: np.ndarray, step: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], float, float]:
    g, J, H = strain_derivatives(rod, q, step)
    s, D, p_new, energy, diss = section_response(rod, g, p)
    force = rod.L * J.T @ s
    tangent = rod.L * (J.T @ D @ J + np.einsum("i,ijk->jk", s, H))
    return (
        force,
        tangent,
        p_new,
        {"id": rod.name, "generalized_strain": g, "section_resultants_N_Nm": s, "plastic_strain": p_new},
        energy,
        diss,
    )


class SpatialSystem:
    """Assemble finite-rotation rod elements and explicit lumped chart inertia."""

    def __init__(self, project: dict[str, Any]) -> None:
        obj(project, ("nodes", "members", "loads"), ("nodes", "members"), "spatial dynamic project")
        ns = indexed(items(project["nodes"], "nodes", 24, 2), "node")
        self.ids = list(ns)
        ix = {k: i for i, k in enumerate(ns)}
        n = len(ns) * 6
        self.mass = np.zeros(n)
        self.spring = np.zeros(n)
        self.force = np.zeros(n)
        self.fixed: list[int] = []
        self.X = np.zeros((len(ns), 3))
        for i, node in enumerate(ns.values()):
            obj(
                node,
                ("id", "xyz", "fix", "mass_kg", "inertia_kg_m2", "spring"),
                ("id", "xyz", "fix", "mass_kg", "inertia_kg_m2"),
                "node",
            )
            self.X[i] = vector(node["xyz"], 3, "coordinates", -1e4, 1e4)
            f = node["fix"]
            require(
                isinstance(f, list) and len(f) == 6 and all(type(x) is bool for x in f),
                "Six Boolean restraints",
            )
            self.fixed.extend(6 * i + d for d, x in enumerate(f) if x)
            self.mass[6 * i : 6 * i + 6] = [num(node["mass_kg"], "lumped mass kg", 0, 1e10)] * 3 + vector(
                node["inertia_kg_m2"], 3, "chart inertia", 0, 1e12
            )
            springs = vector(node.get("spring", [0] * 6), 6, "support stiffness", 0, 1e15)
            require(
                not any(x and y for x, y in zip(f, springs, strict=True)),
                "Fixed and elastic support conflict",
            )
            self.spring[6 * i : 6 * i + 6] = springs
        self.free = np.setdiff1d(np.arange(n), self.fixed)
        require(
            0 < len(self.free) <= 90 and np.all(self.mass[self.free] > 0),
            "Every free DOF requires positive mass/inertia; free DOF budget 90",
        )
        self.rods: list[Rod] = []
        for e in indexed(items(project["members"], "members", 36, 1), "member").values():
            obj(
                e,
                ("id", "i", "j", "section", "ref", "yield_limits", "hardening"),
                ("id", "i", "j", "section"),
                "member",
            )
            require(e["i"] in ix and e["j"] in ix and e["i"] != e["j"], "Invalid rod connectivity")
            i, j = ix[e["i"]], ix[e["j"]]
            X = self.X[[i, j]]
            ref = None if "ref" not in e else vector(e["ref"], 3, "reference")
            Q, L = basis(*X, ref)
            section = e["section"]
            obj(section, ("EA", "GAy", "GAz", "GJ", "EIy", "EIz", "D"), (), "rigidity section")
            require(
                set(section) == {"D"} or set(section) == {"EA", "GAy", "GAz", "GJ", "EIy", "EIz"},
                "Specify complete rigidity matrix or six diagonal rigidities",
            )
            D = sectional_matrix(section)
            limits = e.get("yield_limits", [None] * 6)
            require(isinstance(limits, list) and len(limits) == 6, "Six yield limits or null")
            fy = np.array([np.inf if v is None else num(v, "yield resultant N/Nm", 1e-8, 1e16) for v in limits])
            H = np.array(vector(e.get("hardening", [0] * 6), 6, "kinematic hardening rigidity", 0, 1e16))
            require(
                not np.any(np.isfinite(fy)) or np.allclose(D, np.diag(np.diag(D)), rtol=0, atol=0),
                "Plasticity requires diagonal section rigidity",
            )
            d = np.r_[np.arange(6 * i, 6 * i + 6), np.arange(6 * j, 6 * j + 6)]
            self.rods.append(Rod(e["id"], X, Q, L, D, d, fy, H))
        for row in items(project.get("loads", []), "nodal load", 300):
            obj(row, ("node", "f"), ("node", "f"), "nodal load")
            require(row["node"] in ix, "Unknown load node")
            i = ix[row["node"]]
            self.force[6 * i : 6 * i + 6] += vector(row["f"], 6, "dead force/chart moment", -1e12, 1e12)

    def assemble(
        self, u: np.ndarray, plastic: list[np.ndarray], step: float
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[dict[str, Any]], float, float]:
        require(
            np.max(np.linalg.norm(u.reshape(-1, 6)[:, 3:], axis=1)) < 1.5,
            "Absolute rotation chart range exceeded",
        )
        f = self.spring * u
        K = np.diag(self.spring)
        states = []
        rows = []
        W = float(0.5 * np.dot(self.spring, u * u))
        diss = 0.0
        for rod, p in zip(self.rods, plastic, strict=True):
            force, tangent, new, row, w, d = response(rod, u[rod.dofs], p, step)
            f[rod.dofs] += force
            K[np.ix_(rod.dofs, rod.dofs)] += tangent
            states.append(new)
            rows.append(row)
            W += w
            diss += d
        return f, K, states, rows, W, diss


def spatial_frame_history(
    project: dict[str, Any],
    dt: float,
    load_factors: list[float],
    ground_acceleration: list[list[float]] | None = None,
    alpha: float = 0.0,
    beta: float = 0.0,
    tolerance: float = 1e-7,
    max_iterations: int = 24,
    difference_step: float = 2e-5,
) -> dict[str, Any]:
    """Three-axis uniform base acceleration and arbitrary nodal load pattern history."""
    sy = SpatialSystem(project)
    require(isinstance(load_factors, list) and 2 <= len(load_factors) <= 300, "History sample count 2–300")
    require(len(sy.rods) * len(load_factors) <= 1800, "Element-time-step budget")
    P = np.array(vector(load_factors, len(load_factors), "load multiplier", -1e4, 1e4))
    if ground_acceleration is None:
        ag = np.zeros((len(P), 3))
    else:
        require(
            isinstance(ground_acceleration, list) and len(ground_acceleration) == len(P),
            "Ground record count",
        )
        ag = np.array([vector(v, 3, "ground xyz acceleration", -1000, 1000) for v in ground_acceleration])
    dt = num(dt, "dt s", 1e-5, 2)
    alpha = num(alpha, "mass proportional damping", 0, 1000)
    beta = num(beta, "initial tangent damping", 0, 1000)
    tol = num(tolerance, "dynamic tolerance", 1e-10, 1e-4)
    mi = integer(max_iterations, "maximum iterations", 2, 80)
    dh = num(difference_step, "strain derivative step", 1e-7, 1e-3)
    free = sy.free
    u = np.zeros(len(sy.mass))
    v = u.copy()
    a = u.copy()
    plastic = [np.zeros(6) for _ in sy.rods]
    I, K, _, members, W, _ = sy.assemble(u, plastic, dh)
    require(np.linalg.eigvalsh(K[np.ix_(free, free)])[0] > 0, "Initial unrestrained mechanism")
    M = np.diag(sy.mass)
    C = alpha * M + beta * K
    F = np.outer(P, sy.force)
    for j, base in enumerate(ag):
        F[j] -= sy.mass * np.tile(np.r_[base, [0, 0, 0]], len(sy.ids))
    a[free] = (F[0] - I)[free] / sy.mass[free]
    work = visc = pl_diss = 0.0
    history = []

    def record(j: int, iterations: list[float], rows: list[dict[str, Any]], strain_energy: float) -> None:
        imbalance = M @ a + C @ v + I - F[j]
        reaction = -sy.spring * u
        reaction[sy.fixed] = imbalance[sy.fixed]
        absolute = a.reshape(-1, 6).copy()
        absolute[:, :3] += ag[j]
        kinetic = float(0.5 * np.dot(sy.mass, v * v))
        history.append(
            {
                "time_s": j * dt,
                "displacements": u.reshape(-1, 6).copy(),
                "velocities": v.reshape(-1, 6).copy(),
                "absolute_accelerations": absolute,
                "support_reactions": reaction.reshape(-1, 6),
                "members": rows,
                "iteration_relative_residuals": iterations,
                "strain_energy_J": strain_energy,
                "kinetic_energy_J": kinetic,
                "input_work_J": work,
                "plastic_dissipation_J": pl_diss,
                "viscous_dissipation_J": visc,
                "energy_balance_error_J": work - strain_energy - kinetic - pl_diss - visc,
            }
        )

    record(0, [0.0], members, W)
    for j in range(1, len(P)):
        up = u + dt * v + dt**2 * a / 4
        vp = v + dt * a / 2
        x = up.copy()
        logs = []
        for _ in range(mi):
            I, K, new, members, W, diss = sy.assemble(x, plastic, dh)
            an = 4 * (x - up) / dt**2
            vn = vp + dt * an / 2
            R = F[j] - I - C @ vn - M @ an
            scale = max(1.0, np.linalg.norm(F[j, free]), np.linalg.norm(I[free]), np.linalg.norm((M @ an)[free]))
            err = float(np.linalg.norm(R[free]) / scale)
            logs.append(err)
            if err <= tol:
                break
            jac = K + 2 * C / dt + 4 * M / dt**2
            delta = solve(jac[np.ix_(free, free)], R[free], assume_a="sym")
            # Backtracking reduces true residual while preserving committed history.
            accepted = False
            for power in range(8):
                trial = x.copy()
                trial[free] += delta * 2.0 ** (-power)
                try:
                    fi, *_ = sy.assemble(trial, plastic, dh)
                except ModelError:
                    continue
                aa = 4 * (trial - up) / dt**2
                vv = vp + dt * aa / 2
                rr = (F[j] - fi - C @ vv - M @ aa)[free]
                if np.linalg.norm(rr) < np.linalg.norm(R[free]):
                    x = trial
                    accepted = True
                    break
            require(accepted, f"Dynamic line search failed at sample {j}")
        else:
            raise ModelError(f"Spatial nonlinear dynamics did not converge at sample {j}")
        work += float(0.5 * (F[j - 1] + F[j]) @ (x - u))
        vv = (v + vn) / 2
        visc += float(dt * (vv @ C @ vv))
        pl_diss += diss
        u, v, a, plastic = x, vn, an, new
        record(j, logs, members, W)
    return plain(
        {
            "nodes": sy.ids,
            "input_sha256": index_hash(
                {
                    "project": project,
                    "dt": dt,
                    "load_factors": load_factors,
                    "ground_acceleration": ag.tolist(),
                    "alpha": alpha,
                    "beta": beta,
                    "tolerance": tol,
                    "max_iterations": mi,
                    "difference_step": dh,
                }
            ),
            "history": history,
            "max_equilibrium_residual": max(r["iteration_relative_residuals"][-1] for r in history),
            "peak_translation_m": np.max(
                np.linalg.norm(np.array([r["displacements"] for r in history])[:, :, :3], axis=2), axis=0
            ),
            "plastic_dissipation_J": pl_diss,
            "max_energy_balance_error_J": max(abs(r["energy_balance_error_J"]) for r in history),
            "scope": "Finite-rotation midpoint rods, six chart DOFs, constant lumped chart inertia, uncoupled generalized section plasticity; no full SO(3) inertia, distributed/follower loading, fracture, warping or independent qualification.",
        }
    )


def frame_to_spatial(model: dict[str, Any], case: str) -> dict[str, Any]:
    """Convert a compatible ordinary structural model to the dynamic rod project.

    Member translational mass and sectional inertia are lumped at end nodes.
    Refuse physics that the bridge cannot represent; no silent deletion.
    """
    m = extended_model(model)
    require(len(m["nodes"]) <= 24 and len(m["members"]) <= 36, "Spatial model size limit")
    require(
        all(e["kind"] == "frame" and not e["release"] for e in m["members"]),
        "Frame members without end releases required",
    )
    cases = {c["id"]: c for c in m["cases"]}
    require(case in cases, "Specify a primary load case")
    c = cases[case]
    require(
        not any(c[k] for k in ("uniform", "thermal", "line", "point", "settlement")) and not any(c["gravity"]),
        "Only nodal loads supported; no silent load conversion",
    )
    nodes = {
        n["id"]: {
            "id": n["id"],
            "xyz": n["xyz"],
            "fix": n["fix"],
            "mass_kg": n["mass_kg"],
            "inertia_kg_m2": [0.0, 0.0, 0.0],
            "spring": n["spring"],
        }
        for n in m["nodes"]
    }
    S = {s["id"]: s for s in m["sections"]}
    M = {a["id"]: a for a in m["materials"]}
    members = []
    for e in m["members"]:
        s, a = S[e["section"]], M[e["material"]]
        i, j = nodes[e["i"]], nodes[e["j"]]
        axis = np.array(j["xyz"]) - np.array(i["xyz"])
        axis /= np.linalg.norm(axis)
        ref = e.get("ref", [0.0, 0.0, 1.0] if abs(axis[2]) < 0.99 else [1.0, 0.0, 0.0])
        Q, L = basis(np.array(i["xyz"]), np.array(j["xyz"]), ref)
        rho = a["rho"]
        mass = rho * s["A"] * L
        inertia = rho * L * np.array([s["Iy"] + s["Iz"], s["Iy"], s["Iz"]])
        # Global diagonal approximation preserves nonnegative inertia; not a consistent mass matrix.
        diag = np.diag(Q @ np.diag(inertia) @ Q.T)
        for n in (i, j):
            n["mass_kg"] += float(mass / 2)
            n["inertia_kg_m2"] = (np.array(n["inertia_kg_m2"]) + diag / 2).tolist()
        member = {
            "id": e["id"],
            "i": e["i"],
            "j": e["j"],
            "section": {
                "EA": a["E"] * s["A"],
                "GAy": a["G"] * s["A"] * s["ky"],
                "GAz": a["G"] * s["A"] * s["kz"],
                "GJ": a["G"] * s["J"],
                "EIy": a["E"] * s["Iy"],
                "EIz": a["E"] * s["Iz"],
            },
        }
        member["ref"] = ref
        members.append(member)
    project = {"nodes": list(nodes.values()), "members": members, "loads": c["nodal"]}
    SpatialSystem(project)
    return {
        "project": project,
        "source_model_sha256": index_hash(m),
        "case": case,
        "scope": "Lumped diagonal sectional inertia; use explicit spatial project to supply calibrated mass/inertia.",
    }
