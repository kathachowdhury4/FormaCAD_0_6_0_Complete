"""Sparse shared-node nonlinear frame, triangular shell and tetrahedral solid equilibrium.

Shells use objective total-Lagrangian St Venant–Kirchhoff membrane energy,
with explicit edge-dihedral bending hinges. Solids use compressible
neo-Hookean T4 elements. Rods use incremental SO(3) kinematics.
Shared translations enforce compatibility; no general rigid-face moment MPC.
"""

from __future__ import annotations
from dataclasses import dataclass
import logging
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation
from kernels.structures.engine import plain
from kernels.structures.finite_rotation_path import RotationPathSystem, _solve
from kernels.structures.finite_strain import response as neo_hookean
from kernels.structures.schema import obj, items, indexed, num, vector, integer, require, ModelError

LOG = logging.getLogger(__name__)


def _gradient(x: np.ndarray) -> np.ndarray:
    """Linear shape derivatives in reference coordinates."""
    return np.linalg.inv(np.c_[np.ones(len(x)), x])[1:, :].T


def membrane_tangent(X: np.ndarray, x: np.ndarray, E: float, nu: float, t: float) -> tuple:
    """Objective plane-stress membrane gradient and consistent tangent."""
    a = X[1] - X[0]
    b = X[2] - X[0]
    ar = np.linalg.norm(np.cross(a, b)) / 2
    require(ar > 1e-12, "Degenerate reference triangle")
    e = a / np.linalg.norm(a)
    normal = np.cross(a, b) / (2 * ar)
    v = np.cross(normal, e)
    local = np.column_stack(((X - X[0]) @ e, (X - X[0]) @ v))
    G = _gradient(local)
    F = x.T @ G
    require(np.linalg.norm(np.cross(F[:, 0], F[:, 1])) > 1e-8, "Collapsed membrane")
    strain = (F.T @ F - np.eye(2)) / 2
    mu = E / (2 * (1 + nu))
    lam = E * nu / (1 - nu * nu)
    S = lam * np.trace(strain) * np.eye(2) + 2 * mu * strain
    P = F @ S
    w = ar * t
    f = (G @ P.T).ravel() * w
    K = np.empty((9, 9))
    for j in range(9):
        dF = np.zeros((3, 2))
        dF[j % 3, :] = G[j // 3]
        de = (F.T @ dF + dF.T @ F) / 2
        dS = lam * np.trace(de) * np.eye(2) + 2 * mu * de
        K[:, j] = (G @ (dF @ S + F @ dS).T).ravel() * w
    W = w * (lam * 0.5 * np.trace(strain) ** 2 + mu * np.sum(strain**2))
    return f, K, W, strain


def solid_tangent(X: np.ndarray, x: np.ndarray, mu: float, lam: float) -> tuple:
    """Linear tetrahedron total-Lagrangian compressible neo-Hookean response."""
    vol = abs(np.linalg.det(X[1:] - X[0])) / 6
    require(vol > 1e-15, "Degenerate tetrahedron")
    G = _gradient(X)
    F = x.T @ G
    P, C, W, J = neo_hookean(F, mu, lam)
    f = (G @ P.T).ravel() * vol
    K = np.einsum("aJ,iJkL,bL->aibk", G, C, G).reshape(12, 12) * vol
    return f, K, W * vol, J


def _dihedral(x: np.ndarray) -> np.ndarray:
    """Signed edge dihedral for batch ordered a,b,c,d."""
    a, b, c, d = np.moveaxis(x, 1, 0)
    edge = b - a
    le = np.linalg.norm(edge, axis=1)
    n1 = np.cross(edge, c - a)
    n2 = np.cross(d - a, edge)
    n1l = np.linalg.norm(n1, axis=1)
    n2l = np.linalg.norm(n2, axis=1)
    require(np.min(le) > 1e-12 and np.min(n1l) > 1e-12 and np.min(n2l) > 1e-12, "Collapsed shell hinge")
    n1 = n1 / n1l[:, None]
    n2 = n2 / n2l[:, None]
    return np.arctan2(np.sum(edge / le[:, None] * np.cross(n1, n2), axis=1), np.sum(n1 * n2, axis=1))


def hinge_tangent(X: np.ndarray, x: np.ndarray, k: float) -> tuple:
    """Discrete elastic dihedral bending with finite-difference consistent tangent."""
    th0 = _dihedral(X[None, :, :])[0]
    th = _dihedral(x[None, :, :])[0]
    h = max(1e-7, np.linalg.norm(X[1] - X[0]) * 2e-5)
    eye = h * np.eye(12)
    pairs = [(i, j) for i in range(12) for j in range(i)]
    perturb = [np.zeros(12), *eye, *(-eye)]
    for i, j in pairs:
        perturb.extend([eye[i] + eye[j], eye[i] - eye[j], -eye[i] + eye[j], -eye[i] - eye[j]])
    raw = _dihedral(x[None, :, :] + np.asarray(perturb).reshape(-1, 4, 3))
    th1 = th + np.arctan2(np.sin(raw - th), np.cos(raw - th))
    delta = np.arctan2(np.sin(th - th0), np.cos(th - th0))
    require(abs(delta) < np.pi - 0.015, "Hinge angle branch exceeded: refine shell")
    J = (th1[1:13] - th1[13:25]) / (2 * h)
    H = np.diag((th1[1:13] + th1[13:25] - 2 * th) / h**2)
    for p, (i, j) in enumerate(pairs):
        a, b, c, d = th1[25 + 4 * p : 29 + 4 * p]
        H[i, j] = H[j, i] = (a - b - c + d) / (4 * h * h)
    return k * delta * J, k * (np.outer(J, J) + delta * H), 0.5 * k * delta**2, delta


def rigid_offset_tangent(
    reference_offset: np.ndarray,
    master: np.ndarray,
    slave: np.ndarray,
    orientation: np.ndarray,
    increment: np.ndarray,
    stiffness: float,
) -> tuple:
    """Objective elastic rigid-offset constraint, including master moment transfer.

    Local coordinates: master translation, spatial rotation increment, slave
    translation. The penalty is finite; constraint violation is reported.
    """
    length = max(np.linalg.norm(reference_offset), 1e-3)
    h = 2e-5 * np.array([length] * 3 + [1.0] * 3 + [length] * 3)
    eye = np.diag(h)
    pairs = [(i, j) for i in range(9) for j in range(i)]
    perturb = [np.zeros(9), *eye, *(-eye)]
    for i, j in pairs:
        perturb.extend([eye[i] + eye[j], eye[i] - eye[j], -eye[i] + eye[j], -eye[i] - eye[j]])
    d = np.asarray(perturb)
    arms = Rotation.from_rotvec(increment + d[:, 3:6]).apply(orientation @ reference_offset)
    gap = slave + d[:, 6:9] - master - d[:, :3] - arms
    energy = 0.5 * stiffness * np.sum(gap * gap, axis=1)
    J = ((gap[1:10] - gap[10:19]) / (2 * h[:, None])).T
    H = np.diag(((gap[1:10] + gap[10:19] - 2 * gap[0]) @ gap[0]) / h**2)
    for k, (i, j) in enumerate(pairs):
        a, b, c, d0 = gap[19 + k * 4 : 23 + k * 4]
        H[i, j] = H[j, i] = (a - b - c + d0) @ gap[0] / (4 * h[i] * h[j])
    return stiffness * J.T @ gap[0], stiffness * (J.T @ J + H), energy[0], gap[0]


@dataclass
class MixElement:
    name: str
    kind: str
    ids: np.ndarray
    dofs: np.ndarray
    material: tuple


def nonlinear_mixed_structure(
    project: dict, load_factors: list[float], tolerance: float = 1e-7, max_iterations: int = 35
) -> dict:
    """Nonlinear sparse shared-translation frame/shell/solid equilibrium.

    Shell hinges must be explicitly supplied with calibrated bending stiffness.
    Rotational DOFs of shell-only and solid-only nodes must be restrained (they
    are absent from these translational elements). No follower pressure.
    """
    obj(
        project,
        ("nodes", "members", "shells", "solids", "hinges", "ties", "loads"),
        ("nodes", "members", "loads"),
        "mixed project",
    )
    sy = RotationPathSystem({k: project[k] for k in ("nodes", "members", "loads")}, True)
    require(all(not np.any(np.isfinite(e.rod.yield_limit)) for e in sy.elements), "Mixed formulation is elastic")
    rod_nodes = {i for e in sy.elements for i in (e.i, e.j)}
    rec = []
    used = set(rod_nodes)
    ids = set(e.rod.name for e in sy.elements)
    for kind, key, count in [("shell", "shells", 3), ("solid", "solids", 4), ("hinge", "hinges", 4)]:
        for e in indexed(items(project.get(key, []), key, 1000), "element").values():
            require(e["id"] not in ids, "Duplicate element ID")
            ids.add(e["id"])
            a = e["nodes"]
            require(
                isinstance(a, list) and len(a) == count and len(set(a)) == count and set(a) <= set(sy.ix),
                "Element connectivity",
            )
            ix = np.array([sy.ix[i] for i in a])
            used.update(ix)
            if kind == "shell":
                obj(
                    e,
                    ("id", "nodes", "E", "nu", "thickness"),
                    ("id", "nodes", "E", "nu", "thickness"),
                    "shell",
                )
                mat = (
                    num(e["E"], "E", 1, 1e15),
                    num(e["nu"], "nu", -0.95, 0.49),
                    num(e["thickness"], "thickness", 1e-9, 100),
                )
            elif kind == "solid":
                obj(e, ("id", "nodes", "mu", "lambda"), ("id", "nodes", "mu", "lambda"), "solid")
                mat = (num(e["mu"], "mu", 1, 1e15), num(e["lambda"], "lambda", 0, 1e15))
            else:
                obj(e, ("id", "nodes", "k"), ("id", "nodes", "k"), "hinge")
                mat = (num(e["k"], "edge bending rigidity", 1e-9, 1e15),)
            rec.append(MixElement(e["id"], kind, ix, (6 * ix[:, None] + np.arange(3)).ravel(), mat))
    ties = []
    for e in indexed(items(project.get("ties", []), "rigid offset ties", 1000), "tie").values():
        obj(
            e,
            ("id", "master", "slave", "stiffness"),
            ("id", "master", "slave", "stiffness"),
            "rigid offset tie",
        )
        require(e["id"] not in ids and e["master"] in sy.ix and e["slave"] in sy.ix, "Tie identity")
        i, j = sy.ix[e["master"]], sy.ix[e["slave"]]
        require(
            i in rod_nodes and j not in rod_nodes and i != j,
            "Tie master must be rod node; slave continuum-only",
        )
        require(j in used, "Tie slave must belong to continuum")
        ids.add(e["id"])
        ties.append(
            (
                e["id"],
                i,
                j,
                num(e["stiffness"], "tie penalty", 1, 1e15),
                np.r_[np.arange(6 * i, 6 * i + 6), np.arange(6 * j, 6 * j + 3)],
            )
        )
    require(rec and used == set(range(len(sy.ids))), "Mixed model requires connected element coverage")
    fixed = set(sy.fixed)
    require(
        all(all(6 * i + j in fixed for j in range(3, 6)) for i in used - rod_nodes),
        "Non-rod rotation coordinates must be fixed",
    )
    require(len(sy.elements) + len(rec) <= 700, "Mixed nonlinear work budget")
    tol = num(tolerance, "tolerance", 1e-10, 1e-4)
    mi = integer(max_iterations, "iterations", 2, 80)
    factors = vector(load_factors, len(items(load_factors, "load factors", 200, 1)), "factor", -1000, 1000)
    require(len(factors) * (len(rec) + len(sy.elements)) <= 12000, "Mixed element-step budget")
    free = sy.free
    scales = sy.scale
    q0 = np.zeros(sy.N)

    def evaluate(z: np.ndarray, lam: float) -> tuple:
        ev = sy.evaluate(z, lam, 2e-5)
        R = ev[0].copy()
        K = ev[1].tocsc()
        q = (z * scales).reshape(-1, 6)
        current = sy.pos + q[:, :3]
        rows = []
        rr = []
        cc = []
        vv = []
        W = ev[4]
        for e in rec:
            fn = {"shell": membrane_tangent, "solid": solid_tangent, "hinge": hinge_tangent}[e.kind]
            f, k, w, output = fn(sy.X[e.ids], current[e.ids], *e.material)
            d = e.dofs
            R[d] += scales[d] * f
            Klocal = k * scales[d, None] * scales[d][None, :]
            rr.extend(np.repeat(d, len(d)))
            cc.extend(np.tile(d, len(d)))
            vv.extend(Klocal.ravel())
            W += w
            rows.append({"id": e.name, "kind": e.kind, "strain_or_J_or_angle": output, "energy_J": w})
        for name, i, j, stiff, d in ties:
            f, k, w, gap = rigid_offset_tangent(sy.X[j] - sy.X[i], current[i], current[j], sy.rot[i], q[i, 3:], stiff)
            R[d] += scales[d] * f
            rr.extend(np.repeat(d, len(d)))
            cc.extend(np.tile(d, len(d)))
            vv.extend((k * scales[d, None] * scales[d][None, :]).ravel())
            W += w
            rows.append({"id": name, "kind": "rigid_offset", "gap_m": gap, "energy_J": w, "master_moment_Nm": f[3:6]})
        K = K + sparse.coo_matrix((vv, (rr, cc)), shape=K.shape).tocsc()
        return R, K, ev, rows, W

    previous = 0.0
    pending = list(factors)
    history = []
    cuts = 0
    last = None
    while pending:
        t = pending[0]
        z = q0.copy()
        conv = False
        try:
            for it in range(mi):
                R, K, ev, rows, W = evaluate(z, t)
                residual = R[free]
                scale = max(1.0, abs(t) * np.linalg.norm(ev[2][free]))
                err = np.linalg.norm(residual) / scale
                if err < tol:
                    conv = True
                    break
                delta = _solve(K[free, :][:, free], -residual)
                for ls in range(14):
                    v = z.copy()
                    v[free] += delta * 2.0 ** (-ls)
                    try:
                        a, *_ = evaluate(v, t)
                    except ModelError:
                        continue
                    if np.linalg.norm(a[free]) < np.linalg.norm(residual):
                        z = v
                        break
                else:
                    raise ModelError("Mixed line search failure")
        except ModelError:
            conv = False
        if not conv:
            cuts += 1
            require(cuts < 24 and abs(t - previous) > 1e-10, "Mixed nonlinear equilibrium failed")
            pending.insert(0, (previous + t) / 2)
            continue
        last = sy.commit(z, ev, t, it + 1, float(err))
        # Replace rod-only reaction with fully assembled interface equilibrium.
        reaction = np.zeros(sy.N)
        reaction[sy.fixed] = R[sy.fixed] / scales[sy.fixed]
        reaction -= sy.spring * np.c_[sy.pos - sy.X, np.zeros_like(sy.pos)].ravel()
        last["reactions_N_Nm"] = reaction.reshape(-1, 6)
        last["mixed_elements"] = rows
        last["total_strain_energy_J"] = W
        history.append(last)
        previous = t
        pending.pop(0)
    LOG.info("Mixed nonlinear structure: %s accepted steps", len(history))
    return plain(
        {
            "nodes": sy.ids,
            "history": history,
            "cutbacks": cuts,
            "max_relative_residual": max(r["relative_equilibrium_residual"] for r in history),
            "scope": "SO(3) rods plus geometrically nonlinear triangular membrane/explicit bending hinge shells and T4 hyperelastic solids. Shared translations and explicit finite-penalty rigid-offset moment transfer; no exact general MPC, contact, locking-free shells or mixed inelastic materials",
        }
    )
