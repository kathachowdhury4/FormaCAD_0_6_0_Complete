"""Planar finite-rotation, small-deformation co-rotational frame mechanics.
Exact derivatives of chord length and orientation. Dead nodal actions only.
Spherical continuation with a scaled displacement/load metric.
"""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.schema import require, num, integer, vector, items, indexed, obj, ModelError
from kernels.structures.engine import plain


def element_response(
    X: "_sl_typing.Any", u: "_sl_typing.Any", EA: "_sl_typing.Any", EI: "_sl_typing.Any"
) -> "tuple[_sl_typing.Any, ...]":
    X = np.asarray(X, float)
    u = np.asarray(u, float)
    L = np.linalg.norm(X[1] - X[0])
    require(L > 1e-8, "Zero reference chord")
    a = X[1] - X[0]
    v = a + u[3:5] - u[:2]
    l = np.linalg.norm(v)
    require(l > L * 0.1, "Current chord collapsed")
    n = v / l
    t = np.array([-n[1], n[0]])
    phi = np.arctan2(a[0] * v[1] - a[1] * v[0], a @ v)
    q = np.array([l - L, u[2] - phi, u[5] - phi])
    require(abs(q[0] / L) < 0.2 and max(abs(q[1:])) < 0.8, "Local deformation beyond formulation range")
    k = np.array([[EA / L, 0, 0], [0, 4 * EI / L, 2 * EI / L], [0, 2 * EI / L, 4 * EI / L]])
    D = np.array([[-1, 0, 0, 1, 0, 0], [0, -1, 0, 0, 1, 0]])
    g = t @ D / l
    B = np.vstack((n @ D, -g, -g))
    B[1, 2] += 1
    B[2, 5] += 1
    Hlen = D.T @ (np.outer(t, t) / l) @ D
    Hphi = D.T @ (-(np.outer(n, t) + np.outer(t, n)) / l**2) @ D
    f = k @ q
    return B.T @ f, B.T @ k @ B + f[0] * Hlen - (f[1] + f[2]) * Hphi, q, f, 0.5 * q @ f


class Frame:
    def __init__(self, project: "_sl_typing.Any") -> "None":
        p = project
        obj(p, ("nodes", "members", "loads"), ("nodes", "members", "loads"), "planar frame")
        self.nodes = items(p["nodes"], "nodes", 150, 2)
        nd = indexed(self.nodes, "node")
        self.ids = list(nd)
        self.ix = {n: i for i, n in enumerate(nd)}
        self.X = np.array([vector(n["xy"], 2, "xy", -1e4, 1e4) for n in self.nodes])
        N = len(nd) * 3
        self.F = np.zeros(N)
        fixed = []
        self.members = []
        for i, n in enumerate(self.nodes):
            obj(n, ("id", "xy", "fix"), ("id", "xy", "fix"), "node")
            f = n["fix"]
            require(isinstance(f, list) and len(f) == 3 and all(type(x) is bool for x in f), "Fixity mask")
            fixed.extend(3 * i + j for j, v in enumerate(f) if v)
        self.fixed = np.array(fixed, int)
        self.free = np.setdiff1d(np.arange(N), self.fixed)
        require(len(self.free) > 0, "No free coordinates")
        for e in indexed(items(p["members"], "members", 350, 1), "member").values():
            obj(e, ("id", "i", "j", "EA", "EI"), ("id", "i", "j", "EA", "EI"), "member")
            require(e["i"] in nd and e["j"] in nd and e["i"] != e["j"], "Invalid member endpoints")
            a, b = self.ix[e["i"]], self.ix[e["j"]]
            D = np.r_[np.arange(3 * a, 3 * a + 3), np.arange(3 * b, 3 * b + 3)]
            self.members.append((e["id"], a, b, D, num(e["EA"], "EA", 1, 1e15), num(e["EI"], "EI", 1e-8, 1e15)))
        for r in items(p["loads"], "loads", 500, 1):
            require(r["node"] in nd, "Unknown load node")
            i = self.ix[r["node"]]
            self.F[3 * i : 3 * i + 3] += vector(r["f"], 3, "load", -1e12, 1e12)
        require(np.linalg.norm(self.F[self.free]) > 0, "No reference load on free coordinates")
        self.project = p

    def evaluate(self, u: "_sl_typing.Any", state: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        F = np.zeros_like(u)
        K = np.zeros((len(u), len(u)))
        rows = []
        energy = 0.0
        for name, i, j, D, EA, EI in self.members:
            f, k, q, r, W = element_response(self.X[[i, j]], u[D], EA, EI)
            F[D] += f
            K[np.ix_(D, D)] += k
            energy += W
            rows.append({"id": name, "basic_deformation": q, "basic_force": r})
        return F, K, [], rows, [], energy


def continuation(
    project: "_sl_typing.Any",
    method: "str" = "arc_length",
    steps: "int" = 20,
    arc_radius: "float | int" = 0.02,
    load_scale: "float | int" = 0.05,
    displacement_scale: "float | int" = 1.0,
    load_targets: "_sl_typing.Any" = None,
    system: "str" = "frame",
    direction: "int | float" = 1,
    tolerance: "float | int" = 1e-8,
    max_iterations: "int" = 35,
) -> "_sl_typing.Any":
    from kernels.structures.nonlinear import Truss

    require(system in ("frame", "truss"), "Choose frame or truss")
    sy = Frame(project) if system == "frame" else Truss(project)
    n = len(sy.F)
    f = sy.F[sy.free]
    free = sy.free
    u = np.zeros(n)
    lam = 0.0
    state = [] if system == "frame" else [(0.0, 0.0) for _ in sy.bars]
    radius = num(arc_radius, "arc radius", 1e-7, 1)
    ls = num(load_scale, "load scale", 1e-9, 1e5)
    us = num(displacement_scale, "displacement scale", 1e-8, 1e5)
    tol = num(tolerance, "relative tolerance", 1e-11, 1e-4)
    mi = integer(max_iterations, "iterations", 3, 100)
    require(direction in (-1, 1), "Direction")
    require(method in ("arc_length", "load"), "Continuation method")
    targets = (
        vector(load_targets, len(load_targets), "load targets", -1e4, 1e4)
        if method == "load" and isinstance(load_targets, list)
        else []
    )
    require(method != "load" or 1 <= len(targets) <= 1000, "Load targets required")
    count = integer(steps, "arc steps", 1, 500) if method == "arc_length" else len(targets)
    prev = None
    history = []
    cutbacks = 0

    def evaluate(v: "_sl_typing.Any") -> "_sl_typing.Any":
        return sy.evaluate(v, state)

    scale = max(1.0, np.linalg.norm(f))
    for step in range(count):
        start = u.copy()
        l0 = lam
        rad = radius
        for _attempt in range(9):
            I, K, *_ = evaluate(start)
            Kf = K[np.ix_(free, free)]
            if method == "arc_length":
                # Tangent nullspace of equilibrium constraint in scaled coordinates; remains valid at limit points.
                A = np.column_stack((Kf * us, -f / ls))
                A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-20)
                _, _, V = linalg.svd(A, full_matrices=True)
                z = V[-1]
                z *= (1 if z[-1] * direction >= 0 else -1) if prev is None else (1 if z @ prev >= 0 else -1)
                v = start.copy()
                v[free] += rad * z[:-1] * us
                L = l0 + rad * z[-1] / ls
            else:
                v = start.copy()
                L = targets[step]
            logs = []
            converged = False
            for _it in range(mi):
                try:
                    I, K, st, rows, spr, W = evaluate(v)
                except ModelError:
                    break
                R = I[free] - L * f
                du = (v[free] - start[free]) / us
                dl = (L - l0) * ls
                g = du @ du + dl * dl - rad * rad if method == "arc_length" else 0.0
                err = np.linalg.norm(R) / max(scale, abs(L) * scale)
                logs.append({"equilibrium": err, "constraint": abs(g) / rad**2 if method == "arc_length" else 0.0})
                if err < tol and abs(g) < tol * rad**2:
                    converged = True
                    break
                A = K[np.ix_(free, free)]
                try:
                    if method == "arc_length":
                        J = np.block([[A * us, -f[:, None] / ls], [2 * du[None, :], np.array([[2 * dl]])]])
                        d = linalg.solve(J, np.r_[-R, -g])
                        v[free] += us * d[:-1]
                        L += d[-1] / ls
                    else:
                        v[free] += linalg.solve(A, -R)
                except (linalg.LinAlgError, ValueError):
                    break
            if converged:
                u, lam, state = v, L, st
                prev = np.r_[(u[free] - start[free]) / us, (lam - l0) * ls]
                history.append(
                    {
                        "step": step + 1,
                        "load_factor": lam,
                        "displacements": u.reshape(-1, 3),
                        "fixed_reactions": (I - lam * sy.F)[sy.fixed if system == "frame" else sy.fix],
                        "energy_J": W,
                        "members": rows,
                        "springs": spr,
                        "iterations": logs,
                        "arc_radius": rad,
                    }
                )
                break
            cutbacks += 1
            rad *= 0.5
            if method == "load":
                break
        require(converged, "Continuation failed; no unconverged step returned")
    return plain(
        {
            "node_ids": sy.ids,
            "history": history,
            "cutbacks": cutbacks,
            "scope": "Planar corotational elastic frame or axial truss; spherical continuation, dead nodal reference loading, limited local deformation; no 3D frame certification",
        }
    )


def arch_example() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return {
        "nodes": [
            {"id": "A", "xy": [0, 0], "fix": [True] * 3},
            {"id": "B", "xy": [2, 0.15], "fix": [False, False, False]},
            {"id": "C", "xy": [4, 0], "fix": [True] * 3},
        ],
        "members": [
            {"id": "AB", "i": "A", "j": "B", "EA": 2e8, "EI": 2e4},
            {"id": "BC", "i": "B", "j": "C", "EA": 2e8, "EI": 2e4},
        ],
        "loads": [{"node": "B", "f": [0, -10000, 0]}],
    }
