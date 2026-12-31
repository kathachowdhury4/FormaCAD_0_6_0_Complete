"""Extended sketch solver: splines, ellipses, tangency, curvature, symmetry, diagnosis and drag."""

from __future__ import annotations
import math
import numpy as np
from scipy.optimize import least_squares
from .core import require, number, integer, vector, InputError

SIZE = {"point": 2, "line": 4, "circle": 3, "arc": 5, "ellipse": 5}


def _bern(n, t):
    return np.array([math.comb(n, i) * t**i * (1 - t) ** (n - i) for i in range(n + 1)])


class Sketch:
    """Unknowns of all entities in one vector; every constraint yields scaled residuals."""

    def __init__(self, entities, constraints):
        require(isinstance(entities, list) and 1 <= len(entities) <= 200, "Entity count")
        require(isinstance(constraints, list) and len(constraints) <= 600, "Constraint count")
        self.e = {}
        x = []
        for q in entities:
            k = q["id"]
            kind = q["kind"]
            require(isinstance(k, str) and k not in self.e, "Entity identity")
            if kind == "point":
                v = [*vector(q["at"], 2, "point")]
            elif kind == "line":
                v = [*vector(q["start"], 2, "start"), *vector(q["end"], 2, "end")]
                require(math.dist(v[:2], v[2:]) > 1e-9, "Zero length line")
            elif kind == "circle":
                v = [*vector(q["center"], 2, "center"), number(q["radius"], "radius", 1e-6, 1e6)]
            elif kind == "arc":
                v = [
                    *vector(q["center"], 2, "center"),
                    number(q["radius"], "radius", 1e-6, 1e6),
                    math.radians(number(q["start_deg"], "start", -3600, 3600)),
                    math.radians(number(q["sweep_deg"], "sweep", 0.001, 359.999)),
                ]
            elif kind == "ellipse":
                v = [
                    *vector(q["center"], 2, "center"),
                    number(q["major"], "major", 1e-6, 1e6),
                    number(q["minor"], "minor", 1e-6, 1e6),
                    math.radians(number(q.get("angle_deg", 0), "angle", -3600, 3600)),
                ]
            elif kind == "spline":
                p = [vector(c, 2, "control point") for c in q["controls"]]
                require(3 <= len(p) <= 12, "Spline has 3 to 12 control points")
                v = [c for r in p for c in r]
            else:
                raise InputError(f"Unsupported sketch entity {kind}")
            self.e[k] = (kind, slice(len(x), len(x) + len(v)))
            x += v
        self.x0 = np.array(x, float)
        self.c = constraints
        self.scale = max(1.0, float(np.max(np.abs(self.x0))))
        self.names = [c.get("id", f"K{i + 1}") for i, c in enumerate(constraints)]
        require(len(set(self.names)) == len(self.names), "Unique constraint identifiers required")
        for c in constraints:
            self._res(self.x0, c)

    def v(self, x, k, *kinds):
        require(k in self.e, f"Unknown entity {k}")
        kind, s = self.e[k]
        require(not kinds or kind in kinds, f"{k}: entity type {kind} not allowed here")
        return x[s]

    def curve(self, x, k, where):
        """point, tangent and signed curvature at start, end or a parameter 0..1"""
        kind, _ = self.e.get(k, (None, None))
        require(kind in ("line", "arc", "spline", "ellipse", "circle"), f"Curve required: {k}")
        v = self.v(x, k)
        t = {"start": 0.0, "end": 1.0, "midpoint": 0.5}.get(where, where)
        t = number(t, "curve parameter", 0, 1)
        if kind == "line":
            d = v[2:] - v[:2]
            return v[:2] + t * d, d / max(np.linalg.norm(d), 1e-12), 0.0
        if kind in ("arc", "circle"):
            a = v[3] + t * v[4] if kind == "arc" else 2 * math.pi * t
            u = np.array([math.cos(a), math.sin(a)])
            return v[:2] + v[2] * u, np.array([-u[1], u[0]]), 1 / v[2]
        if kind == "ellipse":
            a = 2 * math.pi * t
            c, s = math.cos(v[4]), math.sin(v[4])
            R = np.array([[c, -s], [s, c]])
            p = np.array([v[2] * math.cos(a), v[3] * math.sin(a)])
            d = np.array([-v[2] * math.sin(a), v[3] * math.cos(a)])
            n = np.linalg.norm(d)
            return v[:2] + R @ p, R @ d / n, v[2] * v[3] / n**3
        P = v.reshape(-1, 2)
        n = len(P) - 1
        p = _bern(n, t) @ P
        d = n * _bern(n - 1, t) @ np.diff(P, axis=0)
        dd = n * (n - 1) * _bern(n - 2, t) @ np.diff(P, 2, axis=0) if n > 1 else np.zeros(2)
        m = max(np.linalg.norm(d), 1e-12)
        return p, d / m, (d[0] * dd[1] - d[1] * dd[0]) / m**3

    def pt(self, x, r):
        k, role = r["entity"], r.get("point", "at")
        kind, _ = self.e.get(k, (None, None))
        v = self.v(x, k)
        if kind == "point":
            return v
        if role == "center":
            require(kind in ("circle", "arc", "ellipse"), "Centre of a circular entity required")
            return v[:2]
        if kind == "spline" and isinstance(role, int):
            P = v.reshape(-1, 2)
            return P[integer(role, "control index", 0, len(P) - 1)]
        return self.curve(x, k, role)[0]

    def _res(self, x, c):
        k = c["kind"]
        cross = lambda a, b: a[0] * b[1] - a[1] * b[0]
        S = self.scale
        L = lambda n: (self.v(x, n, "line")[:2], self.v(x, n, "line")[2:])
        unit = lambda d: d / max(np.linalg.norm(d), 1e-12)
        num = lambda lo=-1e6, hi=1e6: number(c["value"], k, lo, hi)
        if k == "fix":
            return (self.pt(x, c["a"]) - np.array(vector(c["value"], 2, "fixed point"))) / S
        if k == "coincident":
            return (self.pt(x, c["a"]) - self.pt(x, c["b"])) / S
        if k == "distance":
            return [(np.linalg.norm(self.pt(x, c["a"]) - self.pt(x, c["b"])) - num(0)) / S]
        if k in ("dx", "dy"):
            return [((self.pt(x, c["b"]) - self.pt(x, c["a"]))[k == "dy"] - num()) / S]
        if k in ("horizontal", "vertical"):
            a, b = L(c["entity"])
            return [(b - a)[1 if k == "horizontal" else 0] / S]
        if k == "length":
            a, b = L(c["entity"])
            return [(np.linalg.norm(b - a) - num(1e-9)) / S]
        if k in ("parallel", "perpendicular", "angle", "equal_length", "collinear"):
            a, b = L(c["a"])
            p, q = L(c["b"])
            u, w = b - a, q - p
            if k == "equal_length":
                return [(np.linalg.norm(u) - np.linalg.norm(w)) / S]
            if k == "parallel":
                return [cross(unit(u), unit(w))]
            if k == "perpendicular":
                return [unit(u) @ unit(w)]
            if k == "collinear":
                return [cross(unit(u), unit(w)), cross(unit(u), p - a) / S]
            d = math.atan2(cross(u, w), u @ w) - math.radians(num(-180, 180))
            return [math.atan2(math.sin(d), math.cos(d))]
        if k == "radius":
            return [(self.v(x, c["entity"], "circle", "arc")[2] - num(1e-9)) / S]
        if k == "equal_radius":
            return [(self.v(x, c["a"], "circle", "arc")[2] - self.v(x, c["b"], "circle", "arc")[2]) / S]
        if k == "major":
            return [(self.v(x, c["entity"], "ellipse")[2] - num(1e-9)) / S]
        if k == "minor":
            return [(self.v(x, c["entity"], "ellipse")[3] - num(1e-9)) / S]
        if k == "point_on_line":
            a, b = L(c["b"])
            return [cross(unit(b - a), self.pt(x, c["a"]) - a) / S]
        if k == "point_on_circle":
            v = self.v(x, c["b"], "circle", "arc")
            return [(np.linalg.norm(self.pt(x, c["a"]) - v[:2]) - v[2]) / S]
        if k == "point_on_ellipse":
            v = self.v(x, c["b"], "ellipse")
            d = self.pt(x, c["a"]) - v[:2]
            cs, sn = math.cos(v[4]), math.sin(v[4])
            return [math.hypot((cs * d[0] + sn * d[1]) / v[2], (-sn * d[0] + cs * d[1]) / v[3]) - 1]
        if k == "line_tangent":
            a, b = L(c["a"])
            v = self.v(x, c["b"], "circle", "arc")
            return [(abs(cross(unit(b - a), v[:2] - a)) - v[2]) / S]
        if k in ("join_g0", "join_g1", "join_g2"):
            (e1, w1), (e2, w2) = c["a"], c["b"]
            require(w1 in ("start", "end") and w2 in ("start", "end"), "Joins use curve ends")
            p, t, r = self.curve(x, e1, w1)
            q, u, s = self.curve(x, e2, w2)
            # orient both curves so that they are traversed through the joint
            if w1 == "start":
                t, r = -t, -r
            if w2 == "end":
                u, s = -u, -s
            out = [*(p - q) / S]
            if k != "join_g0":
                out.append(math.atan2(cross(t, u), t @ u))
            if k == "join_g2":
                out.append((r - s) * S)
            return out
        if k == "curvature":
            return [(self.curve(x, c["entity"], c["at"])[2] - num()) * S]
        if k == "symmetric":
            a, b = L(c["axis"])
            p, q = self.pt(x, c["a"]), self.pt(x, c["b"])
            u = unit(b - a)
            return [cross(u, (p + q) / 2 - a) / S, (q - p) @ u / S]
        raise InputError(f"Unsupported constraint {k}")

    def blocks(self, x, which=None):
        return [
            np.atleast_1d(np.asarray(self._res(x, c), float))
            for i, c in enumerate(self.c)
            if which is None or i in which
        ]

    def residual(self, x, which=None):
        r = self.blocks(x, which)
        return np.concatenate(r) if r else np.zeros(0)

    def jac(self, x, which=None):
        r0 = self.residual(x, which)
        J = np.zeros((len(r0), len(x)))
        h = 1e-6 * self.scale
        for i in range(len(x)):
            d = np.zeros(len(x))
            d[i] = h if i not in self.angular else 1e-6
            J[:, i] = (self.residual(x + d, which) - self.residual(x - d, which)) / (2 * d[i])
        return J * np.array([self.scale if i not in self.angular else 1.0 for i in range(len(x))])

    @property
    def angular(self):
        out = set()
        for kind, s in self.e.values():
            if kind == "arc":
                out |= {s.start + 3, s.start + 4}
            elif kind == "ellipse":
                out.add(s.start + 4)
        return out

    def solve(self, x, which=None, target=None):
        n = len(x)
        S = np.array([1.0 if i in self.angular else self.scale for i in range(n)])
        y0 = x / S
        if target is None:
            if not self.c or which == set():
                return x, 0.0
            f = lambda y: self.residual(y * S, which)
        else:
            f = lambda y: np.concatenate([100 * self.residual(y * S, which), target(y * S)])

        def newton(y, steps):
            """damped least-norm Gauss-Newton: moves every entity as little as possible"""
            r = f(y)
            best = float(np.linalg.norm(r))
            for _ in range(steps):
                if best < 1e-13:
                    break
                J = np.zeros((len(r), n))
                for i in range(n):
                    d = np.zeros(n)
                    d[i] = 1e-6
                    J[:, i] = (f(y + d) - f(y - d)) / 2e-6
                step = -np.linalg.lstsq(J, r, rcond=1e-8)[0]
                m = np.max(np.abs(step))
                step *= min(1, 0.25 / m) if m > 0 else 1
                t = 1.0
                while t > 1e-6:
                    z = y + t * step
                    q = f(z)
                    e = float(np.linalg.norm(q))
                    if e < best * (1 - 1e-4 * t):
                        break
                    t /= 2
                else:
                    break
                y, r, best = z, q, e
            return y, best

        y, e = newton(y0, 60)
        if e > 1e-9 and target is None:
            z = least_squares(f, y0, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=400).x
            z, e2 = newton(z, 20)
            if e2 < e:
                y = z
        r = self.residual(y * S, which)
        return y * S, float(np.max(np.abs(r))) if len(r) else 0.0

    def data(self, x):
        out = []
        for k, (kind, s) in self.e.items():
            v = x[s]
            if kind == "point":
                q = {"at": v}
            elif kind == "line":
                q = {"start": v[:2], "end": v[2:]}
            elif kind == "circle":
                q = {"center": v[:2], "radius": v[2]}
            elif kind == "arc":
                q = {"center": v[:2], "radius": v[2], "start_deg": math.degrees(v[3]), "sweep_deg": math.degrees(v[4])}
            elif kind == "ellipse":
                q = {"center": v[:2], "major": v[2], "minor": v[3], "angle_deg": math.degrees(v[4])}
            else:
                q = {"controls": v.reshape(-1, 2)}
            out.append({"id": k, "kind": kind, **q})
        return out


def _valid(s, x):
    for kind, sl in s.e.values():
        v = x[sl]
        if kind == "line" and math.dist(v[:2], v[2:]) < 1e-7 * s.scale:
            return False
        if kind in ("circle", "arc") and v[2] <= 0:
            return False
        if kind == "ellipse" and min(v[2], v[3]) <= 0:
            return False
        if kind == "arc" and not 0 < v[4] < 2 * math.pi:
            return False
    return True


def solve_sketch(entities, constraints, drag=None, tolerance=1e-9):
    """Solve, count free dimensions, find redundant and conflicting constraints, optional drag."""
    tol = number(tolerance, "relative tolerance", 1e-13, 1e-3)
    s = Sketch(entities, constraints)
    x, err = s.solve(s.x0)
    ok = err <= tol and _valid(s, x)
    base = {"constraint_count": len(constraints), "unknowns": len(x)}
    if not ok:
        # keep constraints one by one; then shrink around each rejected one
        good = set()
        y = s.x0
        bad = []
        for i in range(len(constraints)):
            z, e = s.solve(y, good | {i})
            if e <= tol and _valid(s, z):
                good.add(i)
                y = z
            else:
                bad.append(i)
        groups = []
        for b in bad:
            core = set(good) | {b}
            for i in sorted(good):
                z, e = s.solve(y, core - {i})
                if not (e <= tol and _valid(s, z)):
                    core.discard(i)
            groups.append([s.names[i] for i in sorted(core)])
        return {
            **base,
            "status": "inconsistent",
            "committed": False,
            "entities": s.data(s.x0),
            "max_residual": err,
            "conflicts": groups,
            "suggestion": "remove or change one constraint of every listed group; the sketch was not changed",
        }
    J = s.jac(x)
    scale = np.linalg.norm(J, axis=1)
    J = J / np.where(scale > 0, scale, 1)[:, None]
    sv = np.linalg.svd(J, compute_uv=False) if J.size else np.zeros(0)
    rank = int(np.sum(sv > 1e-6 * max(1, sv[0] if len(sv) else 1)))
    owner = [i for i, b in enumerate(s.blocks(x)) for _ in b]
    redundant = []
    have = np.zeros((0, len(x)))
    rk = 0
    for i in range(len(constraints)):
        rows = J[[j for j, o in enumerate(owner) if o == i]]
        t = np.vstack([have, rows])
        r = int(np.linalg.matrix_rank(t, tol=1e-6 * max(1, np.linalg.norm(t, 2))))
        if r - rk < len(rows):
            redundant.append(s.names[i])
        have, rk = t, r
    free = []
    if rank < len(x):
        _, _, Vt = np.linalg.svd(J) if J.size else (0, 0, np.eye(len(x)))
        N = Vt[rank:]
        for k, (kind, sl) in s.e.items():
            if np.linalg.norm(N[:, sl]) > 1e-5:
                free.append(k)
    dof = len(x) - rank
    out = {
        **base,
        "status": "fully_constrained" if dof == 0 else "underconstrained",
        "committed": True,
        "degrees_of_freedom": dof,
        "rank": rank,
        "condition": float(sv[0] / sv[rank - 1]) if rank else 1.0,
        "redundant_constraints": redundant,
        "movable_entities": free,
        "max_residual": err,
    }
    if drag is not None:
        goal = np.array(vector(drag["to"], 2, "drag target"))
        ref = drag["point"]
        x_old = x.copy()
        z = x
        for f in np.linspace(0.1, 1, 10):
            g = s.pt(x_old, ref) + f * (goal - s.pt(x_old, ref))
            w, e = s.solve(
                z, target=lambda q, g=g: np.concatenate([(s.pt(q, ref) - g) / s.scale, 1e-3 * (q - x_old) / s.scale])
            )
            w, e = s.solve(w)
            if e <= tol and _valid(s, w):
                z = w
            else:
                break
        x = z
        out["drag"] = {"reached": s.pt(x, ref), "remaining_mm": float(np.linalg.norm(s.pt(x, ref) - goal))}
        out["max_residual"] = float(np.max(np.abs(s.residual(x)))) if constraints else 0.0
    out["entities"] = s.data(x)
    return out
