"""Finite rotation 3D two-node shear-deformable Cosserat rod.
Midpoint director, objective relative rotation, coupled section stiffness.
Numerical differentiation of discrete energy in global rotation-vector charts.
Dead translational nodal loads; rotation-vector generalized moments explicitly
conjugate to chart coordinates. No assertion of production beam certification.
"""

import typing as _sl_typing

import numpy as np
from scipy.spatial.transform import Rotation
from scipy import linalg
from kernels.structures.schema import require, num, vector, integer, items, indexed, ModelError
from kernels.structures.engine import plain
from kernels.structures.force_beam import sectional_matrix


def basis(a: "_sl_typing.Any", b: "_sl_typing.Any", reference: "_sl_typing.Any" = None) -> "tuple[_sl_typing.Any, ...]":
    t = np.asarray(b) - a
    L = np.linalg.norm(t)
    require(L > 1e-8, "Zero rod length")
    e = t / L
    r = np.array(reference if reference is not None else ([0, 0, 1] if abs(e[2]) < 0.95 else [0, 1, 0]), float)
    y = np.cross(r, e)
    require(np.linalg.norm(y) > 1e-8, "Parallel reference vector")
    y /= np.linalg.norm(y)
    z = np.cross(e, y)
    return np.column_stack((e, y, z)), L


def strain_vector(
    X: "_sl_typing.Any", q: "_sl_typing.Any", Q: "_sl_typing.Any", L: "_sl_typing.Any"
) -> "_sl_typing.Any":
    q = np.asarray(q, float)
    a = X[0] + q[:3]
    b = X[1] + q[6:9]
    R0 = Rotation.from_rotvec(q[3:6]).as_matrix() @ Q
    R1 = Rotation.from_rotvec(q[9:12]).as_matrix() @ Q
    omega = Rotation.from_matrix(R0.T @ R1).as_rotvec()
    require(np.linalg.norm(omega) < np.pi - 0.05, "Relative rotation too close to chart branch")
    Rm = R0 @ Rotation.from_rotvec(omega / 2).as_matrix()
    return np.r_[Rm.T @ (b - a) / L - np.array([1.0, 0, 0]), omega / L]


def element_energy(
    X: "_sl_typing.Any", q: "_sl_typing.Any", Q: "_sl_typing.Any", L: "_sl_typing.Any", D: "_sl_typing.Any"
) -> "float":
    g = strain_vector(X, q, Q, L)
    return float(0.5 * L * g @ D @ g)


def element_response(
    X: "_sl_typing.Any",
    q: "_sl_typing.Any",
    Q: "_sl_typing.Any",
    L: "_sl_typing.Any",
    D: "_sl_typing.Any",
    step: "int | float" = 2e-5,
) -> "tuple[_sl_typing.Any, ...]":
    """Hybrid discrete gradient/tangent from central strain differences.
    Includes geometric Hessian of each generalized strain, not only BᵀDB."""
    q = np.asarray(q, float)
    g = strain_vector(X, q, Q, L)
    S = D @ g
    h = step * np.tile([L, L, L, 1.0, 1.0, 1.0], 2)
    J = np.zeros((6, 12))
    H = np.zeros((12, 12))
    eye = np.diag(h)
    plus = []
    minus = []
    for j in range(12):
        a = strain_vector(X, q + eye[j], Q, L)
        b = strain_vector(X, q - eye[j], Q, L)
        plus.append(a)
        minus.append(b)
        J[:, j] = (a - b) / (2 * h[j])
        H[j, j] = S @ (a + b - 2 * g) / h[j] ** 2
    for j in range(12):
        for k in range(j):
            a, b = eye[j], eye[k]
            z = (
                strain_vector(X, q + a + b, Q, L)
                - strain_vector(X, q + a - b, Q, L)
                - strain_vector(X, q - a + b, Q, L)
                + strain_vector(X, q - a - b, Q, L)
            ) / (4 * h[j] * h[k])
            H[j, k] = H[k, j] = S @ z
    return L * J.T @ S, L * (J.T @ D @ J + H), g, S, 0.5 * L * g @ S


class RodSystem:
    def __init__(self, project: "_sl_typing.Any") -> "None":
        self.project = project
        ns = indexed(items(project["nodes"], "nodes", 60, 2), "node")
        self.ids = list(ns)
        self.ix = {k: i for i, k in enumerate(ns)}
        self.X = np.array([vector(n["xyz"], 3, "xyz", -1e5, 1e5) for n in ns.values()])
        N = 6 * len(ns)
        self.F = np.zeros(N)
        fixed = []
        for i, n in enumerate(ns.values()):
            f = n["fix"]
            require(isinstance(f, list) and len(f) == 6 and all(type(v) is bool for v in f), "Invalid restraint")
            fixed.extend(6 * i + j for j, v in enumerate(f) if v)
        self.fixed = np.array(fixed, int)
        self.free = np.setdiff1d(np.arange(N), fixed)
        require(len(self.free), "No free coordinates")
        self.rec = []
        for e in indexed(items(project["members"], "members", 100, 1), "member").values():
            i, j = self.ix[e["i"]], self.ix[e["j"]]
            require(i != j, "Repeated endpoint")
            X = self.X[[i, j]]
            Q, L = basis(*X, e.get("ref"))
            D = sectional_matrix(e["section"])
            d = np.r_[np.arange(6 * i, 6 * i + 6), np.arange(6 * j, 6 * j + 6)]
            self.rec.append((e["id"], X, Q, L, D, d))
        for r in items(project["loads"], "loads", 300, 1):
            i = self.ix[r["node"]]
            self.F[6 * i : 6 * i + 6] += vector(r["f"], 6, "force and chart moment", -1e12, 1e12)
        require(np.linalg.norm(self.F[self.free]) > 0, "No free reference load")

    def assemble(self, q: "_sl_typing.Any", step: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        f = np.zeros(len(q))
        K = np.zeros((len(q), len(q)))
        out = []
        W = 0.0
        for name, X, Q, L, D, d in self.rec:
            force, k, g, s, w = element_response(X, q[d], Q, L, D, step)
            K[np.ix_(d, d)] += k
            f[d] += force
            W += w
            out.append({"id": name, "generalized_strain": g, "section_resultants": s, "energy_J": w})
        return f, K, W, out


def rod_static(
    project: "_sl_typing.Any",
    steps: "int" = 10,
    tolerance: "float | int" = 1e-7,
    max_iterations: "int" = 35,
    difference_step: "float | int" = 2e-5,
) -> "_sl_typing.Any":
    sy = RodSystem(project)
    n = integer(steps, "steps", 1, 200)
    tol = num(tolerance, "tolerance", 1e-9, 1e-4)
    mi = integer(max_iterations, "iterations", 2, 100)
    h = num(difference_step, "difference step", 1e-7, 1e-3)
    u = np.zeros(len(sy.F))
    f = sy.free
    history = []
    for target in np.linspace(0, 1, n + 1)[1:]:
        x = u.copy()
        F = target * sy.F
        logs = []
        for _i in range(mi):
            I, K, W, r = sy.assemble(x, h)
            R = I[f] - F[f]
            err = np.linalg.norm(R) / max(1, np.linalg.norm(F[f]))
            logs.append(err)
            if err < tol:
                break
            d = linalg.solve(K[np.ix_(f, f)], -R, assume_a="sym")
            accepted = False
            for j in range(12):
                z = x.copy()
                z[f] += 2.0 ** (-j) * d
                try:
                    J, *_ = sy.assemble(z, h)
                    new = np.linalg.norm(J[f] - F[f]) / max(1, np.linalg.norm(F[f]))
                except ModelError:
                    new = np.inf
                if new < err:
                    x = z
                    accepted = True
                    break
            require(accepted, "3D rod line search failed")
        else:
            raise ModelError("3D rod equilibrium did not converge")
        u = x
        history.append(
            {
                "factor": target,
                "displacements": u.reshape(-1, 6).copy(),
                "relative_equilibrium": logs,
                "energy_J": W,
                "members": r,
                "reactions": (I - F).reshape(-1, 6),
            }
        )
    return plain(
        {
            "nodes": sy.ids,
            "history": history,
            "scope": "3D finite-rotation midpoint rod, numerical energy Hessian, limited chart increments, dead loads; no production certification or code design",
        }
    )


def rod_example() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return {
        "nodes": [
            {"id": "A", "xyz": [0, 0, 0], "fix": [True] * 6},
            {"id": "B", "xyz": [1, 0, 0], "fix": [False] * 6},
            {"id": "C", "xyz": [2, 0, 0], "fix": [False] * 6},
        ],
        "members": [
            {
                "id": id,
                "i": i,
                "j": j,
                "section": {"EA": 2e8, "GAy": 5e7, "GAz": 5e7, "GJ": 2e5, "EIy": 3e5, "EIz": 3e5},
            }
            for id, i, j in [("M1", "A", "B"), ("M2", "B", "C")]
        ],
        "loads": [{"node": "C", "f": [0, 0, -1000, 0, 0, 0]}],
    }
