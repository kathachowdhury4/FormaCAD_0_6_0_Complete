"""Geometrically nonlinear axial bars and unilateral ground springs. Small
engineering strain, finite rotations, 1D rate-independent combined hardening.
Load and displacement control with committed history and cutback."""

import typing as _sl_typing

import copy
import numpy as np
from kernels.structures.schema import require, obj, num, integer, items, indexed, vector, index_hash, ModelError
from kernels.structures.engine import plain
from scipy import linalg


def law(
    strain: "_sl_typing.Any",
    E: "_sl_typing.Any",
    fy: "_sl_typing.Any",
    Hiso: "_sl_typing.Any",
    Hkin: "_sl_typing.Any",
    state: "_sl_typing.Any",
) -> "tuple[_sl_typing.Any, ...]":
    ep, a = state
    trial = E * (strain - ep)
    back = Hkin * ep
    eta = trial - back
    f = abs(eta) - (fy + Hiso * a)
    if f <= 1e-10 * max(fy, 1):
        return trial, E, (ep, a)
    s = np.sign(eta)
    gamma = f / (E + Hiso + Hkin)
    return trial - E * gamma * s, E * (Hiso + Hkin) / (E + Hiso + Hkin), (ep + gamma * s, a + gamma)


def material_path(
    strains: "_sl_typing.Any",
    E: "float | int",
    yield_stress: "float | int",
    isotropic_hardening: "float | int" = 0,
    kinematic_hardening: "float | int" = 0,
) -> "_sl_typing.Any":
    E = num(E, "E", 1e3, 1e13)
    fy = num(yield_stress, "yield stress", 1, 1e12)
    hi = num(isotropic_hardening, "isotropic modulus", 0, 1e13)
    hk = num(kinematic_hardening, "kinematic modulus", 0, 1e13)
    require(isinstance(strains, list) and 1 <= len(strains) <= 10000, "Strain history bound")
    eps = vector(strains, len(strains), "strain", -1, 1)
    state = (0.0, 0.0)
    out = []
    for e in eps:
        sig, t, state = law(e, E, fy, hi, hk, state)
        out.append(
            {
                "strain": e,
                "stress_pa": sig,
                "tangent_pa": t,
                "plastic_strain": state[0],
                "accumulated_plastic_strain": state[1],
                "backstress_pa": hk * state[0],
            }
        )
    return plain(
        {
            "history": out,
            "scope": "Uniaxial small-strain combined linear hardening; no multiaxial material or calibration",
        }
    )


class Truss:
    def __init__(self, project: "_sl_typing.Any") -> "None":
        p = copy.deepcopy(project)
        obj(p, ("nodes", "bars", "springs", "loads"), ("nodes", "bars", "loads"), "nonlinear truss")
        ns = items(p["nodes"], "nodes", 120, 2)
        nd = indexed(ns, "node")
        self.ix = {k: i for i, k in enumerate(nd)}
        self.ids = list(nd)
        self.X = np.array([vector(n["xyz"], 3, "coords", -1e4, 1e4) for n in ns])
        self.N = len(ns) * 3
        fix = []
        for i, n in enumerate(ns):
            obj(n, ("id", "xyz", "fix"), ("id", "xyz", "fix"), "node")
            f = n["fix"]
            require(
                isinstance(f, list) and len(f) == 3 and all(type(x) is bool for x in f),
                "Invalid truss restraints",
            )
            fix += [3 * i + j for j, v in enumerate(f) if v]
        self.free = np.setdiff1d(np.arange(self.N), fix)
        self.fix = np.array(fix, int)
        require(len(self.free) > 0, "No free DOF")
        self.F = np.zeros(self.N)
        self.bars = []
        self.spr = []
        for e in items(p["bars"], "bars", 500, 1):
            obj(
                e,
                ("id", "i", "j", "A", "E", "kind", "yield_stress", "Hiso", "Hkin", "slack_length"),
                ("id", "i", "j", "A", "E"),
                "bar",
            )
            require(e["i"] in nd and e["j"] in nd and e["i"] != e["j"], "Bad bar nodes")
            i, j = self.ix[e["i"]], self.ix[e["j"]]
            L = np.linalg.norm(self.X[j] - self.X[i])
            require(L > 1e-8, "Zero length")
            A = num(e["A"], "area", 1e-12, 1e4)
            E = num(e["E"], "E", 1e3, 1e13)
            kind = e.get("kind", "elastic")
            require(kind in ("elastic", "plastic", "tension_only", "compression_only"), "Bad bar kind")
            fy = num(e.get("yield_stress", 1e12), "yield stress", 1, 1e13)
            hi = num(e.get("Hiso", 0), "isotropic hardening", 0, 1e13)
            hk = num(e.get("Hkin", 0), "kinematic hardening", 0, 1e13)
            L0 = num(e.get("slack_length", float(L)), "reference length", 1e-8, 1e5)
            self.bars.append((e["id"], i, j, A, E, kind, fy, hi, hk, L0))
        require(len({e[0] for e in self.bars}) == len(self.bars), "Duplicate bar ID")
        for r in items(p.get("springs", []), "springs", 500):
            obj(r, ("id", "node", "axis", "k", "gap", "kind"), ("id", "node", "axis", "k"), "spring")
            require(r["node"] in nd, "Unknown spring node")
            n = np.array(vector(r["axis"], 3, "axis", -1, 1))
            require(abs(np.linalg.norm(n) - 1) < 1e-9, "Spring axis must be unit")
            kind = r.get("kind", "linear")
            require(kind in ("linear", "compression", "tension"), "Unknown spring")
            self.spr.append(
                (
                    r["id"],
                    self.ix[r["node"]],
                    n,
                    num(r["k"], "k", 1e-4, 1e15),
                    num(r.get("gap", 0), "gap", 0, 100),
                    kind,
                )
            )
        for r in items(p["loads"], "load", 500):
            obj(r, ("node", "f"), ("node", "f"), "load")
            require(r["node"] in nd, "Unknown load")
            i = self.ix[r["node"]]
            self.F[3 * i : 3 * i + 3] += vector(r["f"], 3, "force", -1e12, 1e12)
        require(np.linalg.norm(self.F[self.free]) > 0, "Zero free reference load")
        self.p = p

    def evaluate(self, u: "_sl_typing.Any", state: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        fint = np.zeros(self.N)
        K = np.zeros((self.N, self.N))
        X = self.X + u.reshape(-1, 3)
        states = []
        rows = []
        sr = []
        energy = 0.0
        for b, st in zip(self.bars, state, strict=False):
            eid, i, j, A, E, kind, fy, hi, hk, L0 = b
            v = X[j] - X[i]
            L = np.linalg.norm(v)
            require(L > 1e-8, "Bar collapse")
            n = v / L
            eps = (L - L0) / L0
            require(abs(eps) < 0.5, "Engineering strain bound exceeded")
            sig = E * eps
            t = E
            new = st
            if kind == "plastic":
                sig, t, new = law(eps, E, fy, hi, hk, st)
            elif kind == "tension_only" and eps <= 0 or kind == "compression_only" and eps >= 0:
                sig = t = 0.0
            N = A * sig
            v = N * n
            dof = np.r_[np.arange(3 * i, 3 * i + 3), np.arange(3 * j, 3 * j + 3)]
            fint[dof] += np.r_[-v, v]
            k = A * t / L0 * np.outer(n, n) + N / L * (np.eye(3) - np.outer(n, n))
            K[np.ix_(dof, dof)] += np.block([[k, -k], [-k, k]])
            states.append(new)
            energy += 0.5 * A * L0 * (sig * sig / E + hi * new[1] ** 2 + hk * new[0] ** 2)
            rows.append(
                {
                    "id": eid,
                    "force_N": N,
                    "strain": eps,
                    "stress_pa": sig,
                    "active": bool(t != 0 or sig != 0),
                    "plastic_strain": new[0],
                }
            )
        for eid, i, n, k, gap, kind in self.spr:
            d = float(n @ u[3 * i : 3 * i + 3])
            delta = d if kind == "linear" else min(0, d + gap) if kind == "compression" else max(0, d - gap)
            active = kind == "linear" or delta != 0
            f = k * delta * n
            fint[3 * i : 3 * i + 3] += f
            if active:
                K[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] += k * np.outer(n, n)
            energy += 0.5 * k * delta**2
            sr.append({"id": eid, "reaction_N": -f, "active": active, "gap_projection_m": d})
        return fint, K, states, rows, sr, energy


def solve_truss(
    project: "_sl_typing.Any",
    targets: "_sl_typing.Any",
    control: "str" = "load",
    monitor: "_sl_typing.Any" = None,
    axis: "int" = 0,
    tolerance: "float | int" = 1e-8,
    max_iterations: "int" = 35,
    line_search: "bool" = True,
    modified: "bool" = False,
    max_cutbacks: "int" = 6,
) -> "_sl_typing.Any":
    sy = Truss(project)
    tol = num(tolerance, "relative residual", 1e-12, 1e-4)
    mi = integer(max_iterations, "maximum iterations", 2, 150)
    mc = integer(max_cutbacks, "cutbacks", 0, 10)
    require(type(line_search) is bool and type(modified) is bool, "Boolean options required")
    require(control in ("load", "displacement"), "Invalid control")
    targets = (
        vector(targets, len(targets), "targets", -1e4, 1e4)
        if isinstance(targets, list) and 1 <= len(targets) <= 2000
        else None
    )
    require(targets is not None, "Target count bound")
    free = sy.free
    f = sy.F[free]
    scale = max(np.linalg.norm(f), 1.0)
    u = np.zeros(sy.N)
    lam = 0.0
    st = [(0.0, 0.0) for _ in sy.bars]
    history = []
    failed = 0
    current = 0.0
    if control == "displacement":
        require(monitor in sy.ix, "Invalid monitor")
        q = 3 * sy.ix[monitor] + integer(axis, "axis", 0, 2)
        require(q in free, "Monitor restrained")
        j = int(np.where(free == q)[0][0])
        a = np.zeros(len(free))
        a[j] = 1

    def attempt(target: "_sl_typing.Any") -> "None | tuple[_sl_typing.Any, ...]":
        v = u.copy()
        L = lam if control == "displacement" else target
        iterlog = []
        saved = None
        for _it in range(mi):
            try:
                I, K, s, b, sp, en = sy.evaluate(v, st)
            except ModelError:
                return None
            R = I[free] - L * f
            err = np.linalg.norm(R) / max(scale, abs(L) * scale)
            de = 0.0 if control == "load" else abs(v[q] - target) / max(0.001, abs(target))
            merit = err + de
            iterlog.append(float(merit))
            if err <= tol and de <= tol:
                return v, L, s, b, sp, en, iterlog, I
            Kf = K[np.ix_(free, free)]
            if modified:
                if saved is None:
                    saved = Kf.copy()
                Kf = saved
            try:
                if control == "load":
                    delta = linalg.solve(Kf, -R)
                    dl = 0.0
                else:
                    B = np.block([[Kf, -f[:, None]], [a[None, :], np.zeros((1, 1))]])
                    w = linalg.solve(B, np.r_[-R, target - v[q]])
                    delta, dl = w[:-1], w[-1]
            except (linalg.LinAlgError, ValueError):
                return None
            step = 1.0
            for _ls in range(12 if line_search else 1):
                v2 = v.copy()
                v2[free] += step * delta
                L2 = L + step * dl
                try:
                    I2, *_ = sy.evaluate(v2, st)
                    err2 = np.linalg.norm(I2[free] - L2 * f) / max(scale, abs(L2) * scale) + (
                        0 if control == "load" else abs(v2[q] - target) / max(0.001, abs(target))
                    )
                except ModelError:
                    err2 = np.inf
                if (not line_search and np.isfinite(err2)) or err2 < merit or err2 < tol:
                    v, L = v2, L2
                    break
                step *= 0.5
            else:
                return None
        return None

    def step(target: "_sl_typing.Any", depth: "_sl_typing.Any") -> "None":
        nonlocal u, lam, st, current, failed
        ans = attempt(target)
        if ans is None:
            failed += 1
            require(
                depth < mc and abs(target - current) > 1e-10,
                "Nonlinear increment failed after cutbacks; no false convergence",
            )
            mid = (target + current) / 2
            step(mid, depth + 1)
            step(target, depth + 1)
            return
        u, lam, st, b, s, en, logs, I = ans
        current = target
        history.append(
            {
                "target": target,
                "load_factor": lam,
                "u_m": u.reshape(-1, 3).copy(),
                "bars": b,
                "springs": s,
                "stored_energy_J": en,
                "residual_history": logs,
                "relative_residual": logs[-1],
                "iterations": len(logs),
                "fixed_reactions_N": (I - lam * sy.F).reshape(-1, 3)[np.unique(sy.fix // 3)],
            }
        )

    for target in targets:
        step(target, 0)
    return plain(
        {
            "node_ids": sy.ids,
            "control": control,
            "history": history,
            "cutbacks": failed,
            "model_sha256": index_hash(sy.p),
            "scope": "Corotational axial bars, engineering strain, optional uniaxial hardening and unilateral springs. No bending frame nonlinearity, shell contact or code strength",
        }
    )


def catenary(
    span: "float | int",
    weight_per_length: "float | int",
    horizontal_tension: "float | int",
    samples: "int" = 41,
) -> "_sl_typing.Any":
    L = num(span, "span", 1e-6, 1e5)
    w = num(weight_per_length, "weight per actual cable length", 1e-8, 1e9)
    H = num(horizontal_tension, "horizontal tension", 1e-6, 1e12)
    n = integer(samples, "samples", 3, 1001)
    a = H / w
    require(L / (2 * a) < 20, "Sag outside numeric limit")
    x = np.linspace(0, L, n)
    z = a * (np.cosh((x - L / 2) / a) - np.cosh(L / (2 * a)))
    length = 2 * a * np.sinh(L / (2 * a))
    V = H * np.sinh(L / (2 * a))
    return plain(
        {
            "x_m": x,
            "z_m": z,
            "sag_m": -min(z),
            "exact_midspan_sag_m": a * (np.cosh(L / (2 * a)) - 1),
            "length_m": length,
            "end_vertical_reaction_N": V,
            "end_tension_N": np.hypot(H, V),
            "scope": "Symmetric inextensible self-weight catenary with specified horizontal tension and equal elevation; no cable stress design",
        }
    )


def truss_example() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return {
        "nodes": [
            {"id": "A", "xyz": [0, 0, 0], "fix": [True, True, True]},
            {"id": "B", "xyz": [2, 0, 0], "fix": [False, True, True]},
        ],
        "bars": [{"id": "E", "i": "A", "j": "B", "A": 0.01, "E": 2e11}],
        "loads": [{"node": "B", "f": [10000, 0, 0]}],
    }
