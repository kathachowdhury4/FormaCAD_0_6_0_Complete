"""Sparse incremental SO(3) rod equilibrium and three continuation methods.

The nodal orientations are accumulated on SO(3), not stored in a bounded
absolute rotation-vector chart. Element relative rotations still require
adequate spatial discretization, and midpoint shear interpolation is not
a locking-free general frame element. Dead or follower nodal forces and spatial moments.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation
from kernels.structures.engine import plain
from kernels.structures.force_beam import sectional_matrix
from kernels.structures.rod3d import basis
from kernels.structures.schema import ModelError, indexed, integer, items, num, obj, require, vector, index_hash
from kernels.structures.spatial_dynamics import Rod, section_response

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Element:
    rod: Rod
    i: int
    j: int


def _strains(element: Element, positions: np.ndarray, orientations: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Batch geodesic-midpoint objective strains."""
    rod = element.rod
    r0 = Rotation.from_rotvec(q[:, 3:6]).as_matrix() @ orientations[element.i] @ rod.Q
    r1 = Rotation.from_rotvec(q[:, 9:12]).as_matrix() @ orientations[element.j] @ rod.Q
    rel = Rotation.from_matrix(np.swapaxes(r0, 1, 2) @ r1).as_rotvec()
    require(
        np.max(np.linalg.norm(rel, axis=1)) < np.pi - 0.015,
        "Relative director angle approaches pi: refine the member mesh",
    )
    rm = r0 @ Rotation.from_rotvec(rel / 2).as_matrix()
    d = (positions[element.j] - positions[element.i] + q[:, 6:9] - q[:, :3]) / rod.L
    return np.c_[np.einsum("nji,nj->ni", rm, d) - [1.0, 0.0, 0.0], rel / rod.L]


def _element_response(
    element: Element,
    positions: np.ndarray,
    orientations: np.ndarray,
    q: np.ndarray,
    p: np.ndarray,
    step: float,
) -> tuple:
    """Vectorized central differences with consistent material/geometric tangent."""
    rod = element.rod
    h = step * np.tile([rod.L, rod.L, rod.L, 1, 1, 1], 2)
    eye = np.diag(h)
    pairs = [(i, j) for i in range(12) for j in range(i)]
    perturb = [np.zeros(12), *eye, *(-eye)]
    for i, j in pairs:
        perturb.extend([eye[i] + eye[j], eye[i] - eye[j], -eye[i] + eye[j], -eye[i] - eye[j]])
    g = _strains(element, positions, orientations, q + np.asarray(perturb))
    J = ((g[1:13] - g[13:25]) / (2 * h[:, None])).T
    force, D, new, energy, diss = section_response(rod, g[0], p)
    H = np.diag(((g[1:13] + g[13:25] - 2 * g[0]) @ force) / h**2)
    for k, (i, j) in enumerate(pairs):
        a, b, c, d = g[25 + 4 * k : 29 + 4 * k]
        H[i, j] = H[j, i] = (a - b - c + d) @ force / (4 * h[i] * h[j])
    K = rod.L * (J.T @ D @ J + H)
    return rod.L * J.T @ force, K, new, energy, diss, force


class RotationPathSystem:
    """Validated static project; sparse assembly and committed orientation state."""

    def __init__(self, project: dict[str, Any], allow_follower: bool) -> None:
        obj(project, ("nodes", "members", "loads"), ("nodes", "members", "loads"), "finite rotation project")
        ns = indexed(items(project["nodes"], "nodes", 300, 2), "node")
        self.ids = list(ns)
        self.ix = {n: i for i, n in enumerate(ns)}
        self.X = np.array([vector(n["xyz"], 3, "xyz", -1e5, 1e5) for n in ns.values()])
        self.N = 6 * len(ns)
        self.fixed = []
        self.spring = np.zeros(self.N)
        for i, n in enumerate(ns.values()):
            obj(n, ("id", "xyz", "fix", "spring"), ("id", "xyz", "fix"), "node")
            f = n["fix"]
            require(
                isinstance(f, list) and len(f) == 6 and all(type(x) is bool for x in f),
                "Six Boolean restraints required",
            )
            require(sum(f[3:]) in (0, 2, 3), "Rotational restraints must allow all, one, or zero axes")
            self.fixed.extend(6 * i + j for j, v in enumerate(f) if v)
            ss = vector(n.get("spring", [0] * 3), 3, "translational springs", 0, 1e15)
            require(
                not any(k and a for k, a in zip(ss, f[:3], strict=True)),
                "Spring and rigid restraint conflict",
            )
            self.spring[6 * i : 6 * i + 3] = ss
        self.free = np.setdiff1d(np.arange(self.N), self.fixed)
        require(len(self.free) > 0, "No free coordinates")
        self.elements = []
        for e in indexed(items(project["members"], "members", 500, 1), "member").values():
            obj(
                e,
                ("id", "i", "j", "section", "ref", "yield_limits", "hardening"),
                ("id", "i", "j", "section"),
                "rod",
            )
            require(e["i"] in ns and e["j"] in ns and e["i"] != e["j"], "Invalid rod connectivity")
            i, j = self.ix[e["i"]], self.ix[e["j"]]
            X = self.X[[i, j]]
            ref = vector(e["ref"], 3, "reference") if "ref" in e else None
            Q, L = basis(*X, ref)
            sec = e["section"]
            obj(sec, ("D", "EA", "GAy", "GAz", "GJ", "EIy", "EIz"), (), "section")
            require(
                set(sec) == {"D"} or set(sec) == {"EA", "GAy", "GAz", "GJ", "EIy", "EIz"},
                "Complete sectional rigidity required",
            )
            D = sectional_matrix(sec)
            lim = e.get("yield_limits", [None] * 6)
            require(isinstance(lim, list) and len(lim) == 6, "Six yield limits required")
            fy = np.array([np.inf if x is None else num(x, "yield resultant", 1e-8, 1e16) for x in lim])
            hard = np.array(vector(e.get("hardening", [0] * 6), 6, "hardening", 0, 1e16))
            require(
                not np.any(np.isfinite(fy)) or np.allclose(D, np.diag(np.diag(D)), atol=0, rtol=0),
                "Generalized plasticity requires diagonal rigidity",
            )
            dofs = np.r_[np.arange(6 * i, 6 * i + 6), np.arange(6 * j, 6 * j + 6)]
            self.elements.append(Element(Rod(e["id"], X, Q, L, D, dofs, fy, hard), i, j))
        self.length = float(np.median([e.rod.L for e in self.elements]))
        self.scale = np.tile([self.length] * 3 + [1.0] * 3, len(ns))
        self.dead = np.zeros(self.N)
        self.follower = np.zeros((len(ns), 3))
        self.moment = np.zeros((len(ns), 3))
        self.follower_moment = np.zeros((len(ns), 3))
        for row in items(project["loads"], "loads", 2000, 1):
            obj(row, ("node", "force", "moment", "follower"), ("node",), "nodal force/moment")
            require(row["node"] in ns, "Unknown load node")
            i = self.ix[row["node"]]
            fl = row.get("follower", False)
            require(type(fl) is bool and (not fl or allow_follower), "Follower force requires follower solver")
            f = vector(row.get("force", [0] * 3), 3, "force N", -1e12, 1e12)
            moment = vector(row.get("moment", [0] * 3), 3, "spatial moment Nm", -1e12, 1e12)
            if fl:
                self.follower[i] += f
                self.follower_moment[i] += moment
            else:
                self.dead[6 * i : 6 * i + 3] += f
                self.moment[i] += moment
        require(
            np.any(self.dead[self.free])
            or np.any(self.follower)
            or np.any(self.moment)
            or np.any(self.follower_moment),
            "No excitation on free coordinates",
        )
        self.pos = self.X.copy()
        self.rot = np.tile(np.eye(3), (len(ns), 1, 1))
        self.plastic = [np.zeros(6) for _ in self.elements]
        self.diss = 0.0
        self.travel = np.zeros(len(ns))

    def external(self, q: np.ndarray, step: float) -> tuple[np.ndarray, sparse.csc_matrix]:
        """Dead and director-following nodal force and nonsymmetric load tangent."""
        F = self.dead.copy()
        rows, cols, vals = [], [], []
        for i, f in enumerate(self.follower):
            if not (np.any(f) or np.any(self.moment[i]) or np.any(self.follower_moment[i])):
                continue
            d = 6 * i
            r = q[d + 3 : d + 6]
            fv = self.rot[i] @ f
            mv = self.rot[i] @ self.follower_moment[i]

            def generalized(rvec: np.ndarray) -> np.ndarray:
                R = Rotation.from_rotvec(rvec)
                # Work-conjugate chart moment: J_l(r)^T times spatial torque.
                x, y, z = rvec
                cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                theta = np.linalg.norm(rvec)
                if theta < 1e-4:
                    aa = 0.5 - theta**2 / 24
                    bb = 1 / 6 - theta**2 / 120
                else:
                    aa = (1 - np.cos(theta)) / theta**2
                    bb = (theta - np.sin(theta)) / theta**3
                J = np.eye(3) + aa * cross + bb * (cross @ cross)
                return np.r_[R.apply(fv), J.T @ (self.moment[i] + R.apply(mv))]

            F[d : d + 6] += generalized(r)
            H = np.empty((6, 3))
            for j, v in enumerate(step * np.eye(3)):
                H[:, j] = (generalized(r + v) - generalized(r - v)) / (2 * step)
            rows.extend(np.repeat(np.arange(d, d + 6), 3))
            cols.extend(np.tile(np.arange(d + 3, d + 6), 6))
            vals.extend(H.ravel())
        return F, sparse.coo_matrix((vals, (rows, cols)), shape=(self.N, self.N)).tocsc()

    def evaluate(self, x: np.ndarray, lam: float, step: float) -> tuple:
        q = self.scale * x
        require(
            np.max(np.linalg.norm(q.reshape(-1, 6)[:, 3:], axis=1)) < 2.5,
            "Incremental rotation chart exceeded; cut back step",
        )
        u = self.pos - self.X + q.reshape(-1, 6)[:, :3]
        z = np.c_[u, np.zeros_like(u)].ravel()
        I = self.spring * z
        rows, cols, vals = [], [], []
        state = []
        energy = float(0.5 * np.dot(self.spring, z * z))
        diss = 0.0
        actions = []
        for e, p in zip(self.elements, self.plastic, strict=True):
            d = e.rod.dofs
            f, K, new, w, dd, s = _element_response(e, self.pos, self.rot, q[d], p, step)
            I[d] += f
            rows.extend(np.repeat(d, 12))
            cols.extend(np.tile(d, 12))
            vals.extend(K.ravel())
            state.append(new)
            energy += w
            diss += dd
            actions.append({"id": e.rod.name, "section_resultants_N_Nm": s, "plastic_strain": new})
        K = sparse.coo_matrix((vals, (rows, cols)), shape=(self.N, self.N)).tocsc() + sparse.diags(self.spring)
        F, Kf = self.external(q, step)
        D = sparse.diags(self.scale)
        return (
            self.scale * (I - lam * F),
            D @ (K - lam * Kf) @ D,
            self.scale * F,
            state,
            energy,
            diss,
            actions,
        )

    def commit(self, x: np.ndarray, evaluation: tuple, lam: float, iterations: int, residual: float) -> dict:
        q = (self.scale * x).reshape(-1, 6)
        self.pos += q[:, :3]
        self.rot = Rotation.from_rotvec(q[:, 3:]).as_matrix() @ self.rot
        self.travel += np.linalg.norm(q[:, 3:], axis=1)
        R, _, _, self.plastic, energy, diss, actions = evaluation
        self.diss += diss
        reaction = np.zeros(self.N)
        reaction[self.fixed] = R[self.fixed] / self.scale[self.fixed]
        reaction -= self.spring * np.c_[self.pos - self.X, np.zeros_like(self.pos)].ravel()
        return {
            "load_factor": lam,
            "positions_m": self.pos.copy(),
            "translations_m": self.pos - self.X,
            "orientation_quaternions_xyzw": Rotation.from_matrix(self.rot).as_quat(),
            "accumulated_increment_rotation_rad": self.travel.copy(),
            "reactions_N_Nm": reaction.reshape(-1, 6),
            "section": actions,
            "strain_energy_J": energy,
            "plastic_dissipation_J": self.diss,
            "iterations": iterations,
            "relative_equilibrium_residual": residual,
        }


def _solve(A: sparse.spmatrix, b: np.ndarray) -> np.ndarray:
    """Scaled sparse LU, no silent regularization or pseudo-inverse."""
    a = A.tocsc()
    # Row/column equilibration also handles nonsymmetric bordered systems.
    rmax = np.asarray(abs(a).max(axis=1).toarray()).ravel()
    require(np.all(rmax > 0), "Zero tangent row")
    R = sparse.diags(1 / rmax)
    ra = R @ a
    cmax = np.asarray(abs(ra).max(axis=0).toarray()).ravel()
    require(np.all(cmax > 0), "Zero tangent column")
    C = sparse.diags(1 / cmax)
    equilibrated = (ra @ C).tocsc()
    try:
        lu = splu(equilibrated)
        x = C @ lu.solve(R @ b)
        # Refinement in the original equations, not in a regularized surrogate.
        for _ in range(3):
            r = b - a @ x
            if np.linalg.norm(r) <= 1e-9 * max(1.0, np.linalg.norm(b)):
                break
            x += C @ lu.solve(R @ r)
    except RuntimeError as exc:
        raise ModelError("Nonlinear tangent singular; try another continuation or refine mesh") from exc
    require(
        np.isfinite(x).all() and np.linalg.norm(a @ x - b) <= 1e-6 * max(1.0, np.linalg.norm(b)),
        "Tangent solve residual",
    )
    return x


def _path(
    project: dict,
    method: str,
    targets: list[float],
    control: dict | None,
    arc_radius: float,
    arc_steps: int,
    tolerance: float,
    max_iterations: int,
    allow_follower: bool,
) -> dict:
    sy = RotationPathSystem(project, allow_follower)
    tol = num(tolerance, "tolerance", 1e-10, 1e-4)
    mi = integer(max_iterations, "max iterations", 2, 50)
    require(len(sy.elements) * max(len(targets), arc_steps) <= 12000, "Increment-element budget")
    free = sy.free
    q0 = np.zeros(sy.N)
    initial = sy.evaluate(q0, 0.0, 2e-5)
    require(np.linalg.norm(initial[0][free]) < 1e-5, "Nonzero initial internal equilibrium unsupported")
    if method == "displacement":
        obj(control, ("node", "axis"), ("node", "axis"), "controlled translation")
        require(control["node"] in sy.ix, "Unknown control node")
        c = 6 * sy.ix[control["node"]] + integer(control["axis"], "axis", 0, 2)
        require(c in free, "Control coordinate restrained")
        ci = int(np.where(free == c)[0][0])
    lam = 0.0
    history = [sy.commit(q0, initial, lam, 0, 0.0)]
    cutbacks = 0
    prev_direction = None
    pending = list(targets)
    count = 0
    radius = num(arc_radius, "arc length radius", 1e-6, 2)
    while count < arc_steps if method == "arc" else bool(pending):
        require(len(history) < 1001, "Continuation accepted step budget")
        a0 = sy.evaluate(q0, lam, 2e-5)
        K0 = a0[1][free, :][:, free]
        P0 = a0[2][free]
        x = np.zeros(sy.N)
        oldlam = lam
        if method == "arc":
            du = _solve(K0, P0)
            dr = np.r_[du, 1.0]
            dr *= radius / np.linalg.norm(dr)
            if prev_direction is not None and np.dot(dr, prev_direction) < 0:
                dr = -dr
            x[free], trial_lam = dr[:-1], lam + dr[-1]
        elif method == "load":
            target = pending[0]
            trial_lam = target
            try:
                predictor = _solve(K0, (target - lam) * P0)
                if np.max(abs(predictor)) < 0.5:
                    x[free] = predictor
            except ModelError:
                pass
        else:
            target = pending[0]
            displacement = sy.pos[c // 6, c % 6] - sy.X[c // 6, c % 6]
            change = (target - displacement) / sy.scale[c]
            trial_lam = lam
            try:
                predictor = _solve(K0, P0)
                if abs(predictor[ci]) > 1e-14:
                    dp = change / predictor[ci]
                    if np.max(abs(dp * predictor)) < 0.5:
                        x[free] = dp * predictor
                        trial_lam += dp
            except ModelError:
                pass
        converged = False
        try:
            for it in range(1, mi + 1):
                ev = sy.evaluate(x, trial_lam, 2e-5)
                R, K, P = ev[:3]
                r = R[free]
                p = P[free]
                denom = max(1.0, abs(trial_lam) * np.linalg.norm(p), np.linalg.norm(r + trial_lam * p))
                res = np.linalg.norm(r) / denom
                dl = trial_lam - oldlam
                constraint = 0.0
                if method == "displacement":
                    constraint = x[c] - change
                elif method == "arc":
                    constraint = (x @ x + dl * dl - radius * radius) / (2 * radius)
                if res < tol and abs(constraint) < tol * max(1.0, radius):
                    converged = True
                    break
                A = K[free, :][:, free].tocsc()
                if method == "load":
                    dx = _solve(A, -r)
                    dlam = 0.0
                else:
                    tail = np.zeros(len(free))
                    if method == "displacement":
                        tail[ci] = 1.0
                        last = 0.0
                    else:
                        tail = x[free] / radius
                        last = dl / radius
                    # Scale constraint row to comparable force units.
                    sc = max(1.0, np.linalg.norm(p))
                    B = sparse.bmat(
                        [
                            [A, sparse.csc_matrix(-p[:, None])],
                            [sparse.csc_matrix((sc * tail)[None, :]), sparse.csc_matrix([[sc * last]])],
                        ],
                        format="csc",
                    )
                    delta = _solve(B, -np.r_[r, sc * constraint])
                    dx, dlam = delta[:-1], delta[-1]
                merit = res + abs(constraint)
                accepted = False
                for j in range(9):
                    delta = 2.0 ** (-j)
                    tx = x.copy()
                    tx[free] += delta * dx
                    tl = trial_lam + delta * dlam
                    try:
                        tr, _, tp, *_ = sy.evaluate(tx, tl, 2e-5)
                    except ModelError:
                        continue
                    rr = np.linalg.norm(tr[free]) / max(
                        1.0, abs(tl) * np.linalg.norm(tp[free]), np.linalg.norm(tr[free] + tl * tp[free])
                    )
                    con = 0.0
                    if method == "displacement":
                        con = tx[c] - change
                    elif method == "arc":
                        con = (tx @ tx + (tl - oldlam) ** 2 - radius**2) / (2 * radius)
                    if rr + abs(con) < merit:
                        x, trial_lam = tx, tl
                        accepted = True
                        break
                require(accepted, "Nonlinear line search failed")
        except ModelError:
            converged = False
        if not converged:
            cutbacks += 1
            require(cutbacks <= 16, "Nonlinear continuation did not converge within cutback budget")
            if method == "arc":
                radius *= 0.5
                require(radius >= 1e-6, "Arc radius fell below tolerance")
            else:
                current = lam if method == "load" else displacement
                mid = (current + target) / 2
                require(abs(mid - current) > 1e-9, "Continuation increment fell below tolerance")
                pending.insert(0, mid)
            continue
        lam = trial_lam
        if method == "arc":
            prev_direction = np.r_[x[free], lam - oldlam]
        else:
            pending.pop(0)
        history.append(sy.commit(x, ev, lam, it, float(res)))
        count += 1
    LOG.info("Finite rotation %s path: %d accepted steps, %d cutbacks", method, count, cutbacks)
    return plain(
        {
            "method": method,
            "nodes": sy.ids,
            "project_sha256": index_hash(project),
            "history": history,
            "cutbacks": cutbacks,
            "max_relative_residual": max(r["relative_equilibrium_residual"] for r in history),
            "scope": "Sparse incremental SO(3) rod static path; no absolute rotation chart cap. Relative member director branch, finite budget, midpoint shear, sectional diagonal plasticity, dead/follower nodal forces and spatial moments; not full shell/solid/contact/dynamic qualification.",
        }
    )


def native_rotation_project(project: dict, case: str | None) -> dict:
    """Convert supported ordinary frame input without silently dropping physics."""
    if "units" not in project:
        require(case is None, "Case is only used with a standard frame model")
        return project
    from kernels.structures.advanced_frame import extended_model

    m = extended_model(project)
    require(case is not None, "Select a primary load case for standard model conversion")
    cases = {c["id"]: c for c in m["cases"]}
    require(case in cases, "Unknown primary load case")
    c = cases[case]
    require(
        not any(c[key] for key in ("uniform", "thermal", "line", "point", "settlement")) and not any(c["gravity"]),
        "Conversion accepts nodal force cases only; distributed and thermal loads cannot be discarded",
    )
    require(all(not any(n["spring"][3:]) for n in m["nodes"]), "Rotational springs not supported by this solver")
    require(
        all(e["kind"] == "frame" and not e["release"] for e in m["members"]),
        "Conversion requires frame members without end releases",
    )
    sec = {s["id"]: s for s in m["sections"]}
    mat = {a["id"]: a for a in m["materials"]}
    nodes = [{"id": n["id"], "xyz": n["xyz"], "fix": n["fix"], "spring": n["spring"][:3]} for n in m["nodes"]]
    rods = []
    for e in m["members"]:
        a = mat[e["material"]]
        s = sec[e["section"]]
        row = {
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
        if "ref" in e:
            row["ref"] = e["ref"]
        rods.append(row)
    return {
        "nodes": nodes,
        "members": rods,
        "loads": [{"node": r["node"], "force": r["f"][:3], "moment": r["f"][3:]} for r in c["nodal"]],
    }


def nonlinear_rotation_load(
    project: dict,
    load_factors: list[float],
    tolerance: float = 1e-7,
    max_iterations: int = 20,
    case: str | None = None,
) -> dict:
    """Adaptive load-controlled large rotation sparse equilibrium."""
    targets = vector(load_factors, len(items(load_factors, "load factors", 200, 1)), "load factor", -1e4, 1e4)
    return _path(
        native_rotation_project(project, case),
        "load",
        targets,
        None,
        0.05,
        0,
        tolerance,
        max_iterations,
        False,
    )


def nonlinear_rotation_displacement(
    project: dict,
    control: dict,
    displacements_m: list[float],
    tolerance: float = 1e-7,
    max_iterations: int = 20,
    case: str | None = None,
) -> dict:
    """Displacement continuation with force scale as unknown."""
    targets = vector(displacements_m, len(items(displacements_m, "targets", 200, 1)), "displacement", -1e5, 1e5)
    return _path(
        native_rotation_project(project, case),
        "displacement",
        targets,
        control,
        0.05,
        0,
        tolerance,
        max_iterations,
        False,
    )


def nonlinear_rotation_arc(
    project: dict,
    arc_radius: float,
    steps: int,
    tolerance: float = 1e-7,
    max_iterations: int = 20,
    case: str | None = None,
) -> dict:
    """Spherical arc-length continuation through limit points (elastic or section plastic)."""
    return _path(
        native_rotation_project(project, case),
        "arc",
        [],
        None,
        arc_radius,
        integer(steps, "arc steps", 1, 200),
        tolerance,
        max_iterations,
        False,
    )


def nonlinear_rotation_follower(
    project: dict,
    load_factors: list[float],
    tolerance: float = 1e-7,
    max_iterations: int = 20,
    case: str | None = None,
) -> dict:
    """Nonconservative follower-force equilibrium with consistent unsymmetric load tangent."""
    targets = vector(load_factors, len(items(load_factors, "load factors", 200, 1)), "factor", -1e4, 1e4)
    return _path(
        native_rotation_project(project, case),
        "load",
        targets,
        None,
        0.05,
        0,
        tolerance,
        max_iterations,
        True,
    )
