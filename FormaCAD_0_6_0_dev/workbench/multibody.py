"""Rigid multibody dynamics with joints, gears, end stops, friction-free contacts and drives."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, integer, vector


def _sk(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _exp(w):
    a = np.linalg.norm(w)
    if a < 1e-12:
        return np.eye(3) + _sk(w)
    K = _sk(w / a)
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


class System:
    """All velocities in world axes: [v, w] per body. Units mm, kg, s, N; torque N·mm."""

    def __init__(self, bodies, joints, gears, stops, contacts, gravity, pairs=()):
        self.id = [b["id"] for b in bodies]
        require(len(set(self.id)) == len(self.id) and 1 <= len(bodies) <= 60, "Bodies")
        self.ix = {k: i for i, k in enumerate(self.id)}
        n = len(bodies)
        self.m = np.array([number(b["mass_kg"], "mass", 1e-9, 1e9) for b in bodies])
        self.I = []
        for b in bodies:
            J = np.array([vector(r, 3, "inertia", -1e15, 1e15) for r in b["inertia_kg_mm2"]])
            e = np.linalg.eigvalsh(J)
            require(
                np.allclose(J, J.T) and e[0] > 0 and e[2] <= e[0] + e[1] + 1e-9 * e[2],
                f"{b['id']}: inertia is not possible",
            )
            self.I.append(J)
        self.x = np.array([vector(b["center"], 3, "centre", -1e6, 1e6) for b in bodies])
        self.R = np.array([_exp(np.radians(vector(b.get("rotation_deg", [0, 0, 0]), 3, "rotation"))) for b in bodies])
        self.v = np.zeros((n, 6))
        for i, b in enumerate(bodies):
            self.v[i] = [
                *vector(b.get("velocity_mm_s", [0, 0, 0]), 3, "velocity"),
                *np.radians(vector(b.get("rate_deg_s", [0, 0, 0]), 3, "rate", -1e6, 1e6)),
            ]
        self.g = np.array(vector(gravity, 3, "gravity", -1e6, 1e6))
        self.J = []
        self.jd = {}
        for j in joints:
            k = j["kind"]
            require(k in ("fixed", "revolute", "prismatic", "spherical", "cylindrical"), "Joint kind")
            a, b = (None if j[q] is None else self.ix[j[q]] for q in ("a", "b"))
            require(a != b, "Joint needs two bodies")
            p = np.array(vector(j["point"], 3, "joint point", -1e6, 1e6))
            u = np.array(vector(j.get("axis", [0, 0, 1]), 3, "axis", -1, 1))
            u /= np.linalg.norm(u)
            t = np.linalg.svd(u[None])[2][1:]
            loc = lambda i, w: w if i is None else self.R[i].T @ w
            pl = lambda i: p if i is None else self.R[i].T @ (p - self.x[i])
            q = {
                "id": j["id"],
                "kind": k,
                "a": a,
                "b": b,
                "pa": pl(a),
                "pb": pl(b),
                "ua": loc(a, u),
                "ub": loc(b, u),
                "ta": [loc(a, w) for w in t],
                "tb": [loc(b, w) for w in t],
                "d": number(j.get("damping", 0), "damping", 0, 1e12),
                "tau": j.get("force", 0),
                "angle": 0.0,
                "stiff": number(j.get("stiffness", 0), "stiffness", 0, 1e12),
                "free": number(j.get("spring_zero", 0), "spring zero"),
            }
            self.J.append(q)
            self.jd[q["id"]] = q
        self.G = []
        for g in gears:
            a, b = self.jd[g["a"]], self.jd[g["b"]]
            require(
                all(q["kind"] in ("revolute", "prismatic") for q in (a, b)), "Gears couple revolute or prismatic joints"
            )
            self.G.append((a, b, number(g["ratio"], "ratio", -1e6, 1e6)))
        self.S = []
        for s in stops:
            lo, hi = vector(s["range"], 2, "stop range", -1e9, 1e9)
            require(lo < hi and self.jd[s["joint"]]["kind"] in ("revolute", "prismatic"), "Stop range")
            self.S.append((self.jd[s["joint"]], lo, hi, number(s.get("restitution", 0), "restitution", 0, 1)))
        self.C = [
            (
                self.ix[c["body"]],
                np.array(vector(c.get("point", [0, 0, 0]), 3, "contact point")),
                number(c.get("radius_mm", 0), "radius", 0, 1e6),
                np.array(vector(c["plane_normal"], 3, "normal", -1, 1)) / np.linalg.norm(c["plane_normal"]),
                number(c["plane_offset_mm"], "offset"),
                number(c.get("restitution", 0), "restitution", 0, 1),
            )
            for c in contacts
        ]
        self.hull = {
            b["id"]: np.array([vector(p, 3, "hull vertex", -1e5, 1e5) for p in b["hull"]])
            for b in bodies
            if b.get("hull")
        }
        for k, h in self.hull.items():
            require(4 <= len(h) <= 64, f"{k}: hull has 4 to 64 vertices")
        self.F = []
        for c in pairs:
            require(
                c["a"] in self.hull and (c["b"] is None or c["b"] in self.hull) and c["a"] != c["b"],
                "Contact pair needs bodies with a hull; b may be null for the ground plane",
            )
            self.F.append(
                (
                    self.ix[c["a"]],
                    None if c["b"] is None else self.ix[c["b"]],
                    self.hull[c["a"]],
                    None if c["b"] is None else self.hull[c["b"]],
                    number(c.get("friction", 0), "friction", 0, 5),
                    number(c.get("restitution", 0), "restitution", 0, 1),
                    number(c.get("ground_z_mm", 0), "ground height"),
                )
            )

    def touching(self, reach):
        """contact rows: normal and two tangents for every vertex that can touch within one step"""

        out = []
        n = 6 * len(self.id)

        def row(i, j, p, d):
            r = np.zeros(n)
            r[6 * i : 6 * i + 3] = d
            r[6 * i + 3 : 6 * i + 6] = np.cross(p - self.x[i], d)
            if j is not None:
                r[6 * j : 6 * j + 3] = -d
                r[6 * j + 3 : 6 * j + 6] = -np.cross(p - self.x[j], d)
            return r

        for i, j, A, B, mu, e, z0 in self.F:
            VA = A @ self.R[i].T + self.x[i]
            if j is None:
                hits = [(p, np.array([0, 0, 1.0]), p[2] - z0) for p in VA if p[2] - z0 < reach]
            else:
                VB = B @ self.R[j].T + self.x[j]
                if np.any(VA.max(0) + reach < VB.min(0)) or np.any(VB.max(0) + reach < VA.min(0)):
                    continue
                gap, nrm = _separation(VA, VB)
                if gap > reach:
                    continue
                # vertices of either body that lie over the other body near the separating plane
                hits = []
                a = VA @ nrm
                b = VB @ nrm
                t = np.linalg.svd(nrm[None])[2][1:]
                for V, O, h, side in ((VA, VB, a - b.max(), 1), (VB, VA, a.min() - b, -1)):
                    f = O[np.abs((O @ nrm) - ((O @ nrm).max() if side > 0 else (O @ nrm).min())) < reach + 1e-6] @ t.T
                    for p, g in zip(V, h):
                        if g < reach and _inside2(p @ t.T, f):
                            hits.append((p, nrm, g))
                if not hits:
                    p, q = _closest(VA, VB, nrm)
                    hits = [((p + q) / 2, nrm, gap)]
            for p, d, g in hits:
                t1 = np.cross(d, [1, 0, 0] if abs(d[0]) < 0.7 else [0, 1, 0])
                t1 /= np.linalg.norm(t1)
                out.append((row(i, j, p, d), row(i, j, p, t1), row(i, j, p, np.cross(d, t1)), g, mu, e))
        return out

    def W(self, i, l):
        return l if i is None else self.R[i] @ l

    def P(self, i, l):
        return l if i is None else self.x[i] + self.R[i] @ l

    def row(self, q, lin, at):
        """row for relative velocity (b minus a) of a point along lin"""
        r = np.zeros(6 * len(self.id))
        for i, s in ((q["a"], -1), (q["b"], 1)):
            if i is not None:
                r[6 * i : 6 * i + 3] += s * lin
                r[6 * i + 3 : 6 * i + 6] += s * np.cross(at - self.x[i], lin)
        return r

    def ang(self, q, w):
        r = np.zeros(6 * len(self.id))
        for i, s in ((q["a"], -1), (q["b"], 1)):
            if i is not None:
                r[6 * i + 3 : 6 * i + 6] += s * w
        return r

    def axis_row(self, q):
        u = self.W(q["a"], q["ua"])
        return self.ang(q, u) if q["kind"] == "revolute" else self.row(q, u, self.P(q["b"], q["pb"]))

    def coordinate(self, q):
        """unwrapped angle (rad) or displacement (mm)"""
        u = self.W(q["a"], q["ua"])
        if q["kind"] == "revolute":
            x, y, z = self.W(q["a"], q["ta"][0]), np.cross(u, self.W(q["a"], q["ta"][0])), self.W(q["b"], q["tb"][0])
            a = math.atan2(z @ y, z @ x)
            return a + 2 * math.pi * round((q["angle"] - a) / (2 * math.pi))
        return float((self.P(q["b"], q["pb"]) - self.P(q["a"], q["pa"])) @ u)

    def constraints(self):
        A = []
        e = []
        for q in self.J:
            pa, pb = self.P(q["a"], q["pa"]), self.P(q["b"], q["pb"])
            d = pb - pa
            k = q["kind"]
            T = [self.W(q["a"], t) for t in q["ta"]]
            u = self.W(q["a"], q["ua"])
            w = self.W(q["b"], q["ub"])
            dirs = np.eye(3) if k in ("fixed", "revolute", "spherical") else T
            for t in dirs:
                A.append(self.row(q, t, pb))
                e.append(d @ t)
            if k != "spherical":
                c = np.cross(u, w)
                for t in T:
                    A.append(self.ang(q, t))
                    e.append(c @ t)
            if k in ("fixed", "prismatic"):
                A.append(self.ang(q, u))
                e.append(np.cross(T[0], self.W(q["b"], q["tb"][0])) @ u)
        for a, b, r in self.G:
            A.append(self.axis_row(a) - r * self.axis_row(b))
            e.append(self.coordinate(a) - r * self.coordinate(b))
        n = 6 * len(self.id)
        return np.array(A).reshape(-1, n), np.array(e)

    def mass(self):
        M = np.zeros((6 * len(self.id),) * 2)
        for i in range(len(self.id)):
            M[6 * i : 6 * i + 3, 6 * i : 6 * i + 3] = np.eye(3) * self.m[i]
            M[6 * i + 3 : 6 * i + 6, 6 * i + 3 : 6 * i + 6] = self.R[i] @ self.I[i] @ self.R[i].T
        return M

    def energy(self):
        e = 0.0
        for i in range(len(self.id)):
            w = self.v[i, 3:]
            e += (
                0.5 * self.m[i] * self.v[i, :3] @ self.v[i, :3]
                + 0.5 * w @ (self.R[i] @ self.I[i] @ self.R[i].T) @ w
                - self.m[i] * self.g @ self.x[i]
            )
        return (
            e + sum(0.5 * q["stiff"] * 1e3 * (self.coordinate(q) - q["free"]) ** 2 for q in self.J if q["stiff"])
        ) * 1e-6

    def limits(self):
        """unilateral rows: value gap >= 0"""
        N = []
        g = []
        r = []
        for q, lo, hi, c in self.S:
            x = self.coordinate(q)
            a = self.axis_row(q)
            N += [a, -a]
            g += [x - lo, hi - x]
            r += [c, c]
        for i, p, R, n, o, c in self.C:
            w = self.P(i, p)
            a = np.zeros(6 * len(self.id))
            a[6 * i : 6 * i + 3] = n
            a[6 * i + 3 : 6 * i + 6] = np.cross(w - R * n - self.x[i], n)
            N.append(a)
            g.append(w @ n - R - o)
            r.append(c)
        return np.array(N).reshape(-1, 6 * len(self.id)), np.array(g), np.array(r)


def _separation(A, B):
    """largest gap (or smallest overlap) and its direction from B to A, over face normals and edge pairs"""
    from scipy.spatial import ConvexHull
    from .machine_twin import convex_distance

    lo, hi, p, q = convex_distance(A, B)
    if hi > 1e-7:
        n = p - q
        return hi, n / np.linalg.norm(n)
    HA, HB = ConvexHull(A), ConvexHull(B)
    N = [*HA.equations[:, :3], *(-HA.equations[:, :3]), *HB.equations[:, :3], *(-HB.equations[:, :3])]
    E = lambda P, H: np.unique(
        np.round([(P[s[1]] - P[s[0]]) / np.linalg.norm(P[s[1]] - P[s[0]]) for s in H.simplices], 9), axis=0
    )
    for a in E(A, HA):
        for b in E(B, HB):
            c = np.cross(a, b)
            l = np.linalg.norm(c)
            if l > 1e-6:
                N += [c / l, -c / l]
    N = np.array(N)
    g = (A @ N.T).min(0) - (B @ N.T).max(0)
    k = int(g.argmax())
    return float(g[k]), N[k]


def _inside2(p, F):
    """point inside the convex hull of a few 2D points, with a small margin"""
    if len(F) < 3:
        return False
    from scipy.spatial import ConvexHull, QhullError

    try:
        H = ConvexHull(F)
    except QhullError:
        return False
    return bool(np.all(H.equations[:, :2] @ p + H.equations[:, 2] <= 1e-6))


def _closest(A, B, n):
    from .machine_twin import convex_distance

    lo, hi, p, q = convex_distance(A, B)
    return (p, q) if p is not None else (A[int((A @ n).argmin())], B[int((B @ n).argmax())])


def _friction(M, A, rows, target, u0, sweeps=400):
    """projected Gauss-Seidel on the contact impulses; joints are eliminated exactly"""
    Mi = np.linalg.inv(M)
    if len(A):
        Mi = Mi - Mi @ A.T @ np.linalg.pinv(A @ Mi @ A.T, rcond=1e-12) @ A @ Mi
    J = np.array([r for q in rows for r in q[:3]])
    D = J @ Mi @ J.T
    v = J @ u0
    p = np.zeros(len(J))
    d = np.maximum(D.diagonal(), 1e-300)
    for _ in range(sweeps):
        old = p.copy()
        for k, q in enumerate(rows):
            i = 3 * k
            p[i] = max(0.0, p[i] - (v[i] + D[i] @ p - target[k]) / d[i])
            t = p[i + 1 : i + 3] - (v[i + 1 : i + 3] + D[i + 1 : i + 3] @ p) / max(d[i + 1], d[i + 2])
            l = q[4] * p[i]
            m = np.linalg.norm(t)
            p[i + 1 : i + 3] = t if m <= l else t * (l / m if m > 0 else 0)
        if np.abs(p - old).max() <= 1e-10 * (1 + np.abs(p).max()):
            break
    return u0 + Mi @ J.T @ p, p


def simulate_multibody(
    bodies,
    joints,
    duration_s,
    step_s,
    gears=(),
    stops=(),
    contacts=(),
    contact_pairs=(),
    gravity=(0, 0, -9806.65),
    record_every=1,
    constraint_tolerance=1e-6,
):
    """Midpoint-type time stepping with exact velocity constraints and impulsive stops; reports energy and joint loads.

    joint force/stiffness are N or N·mm (per mm or rad); angles are radians internally and degrees in the output.
    """
    s = System(bodies, joints, gears, stops, contacts, gravity, contact_pairs)
    h = number(step_s, "step", 1e-7, 0.1)
    T = number(duration_s, "duration", h, 1e4)
    n = math.ceil(T / h - 1e-9)
    require(n <= 200000, "Too many steps")
    A, e = s.constraints()
    require(len(e) == 0 or np.abs(e).max() < 1e-6, "Joints do not fit the start position")
    nb = len(s.id)
    rank = np.linalg.matrix_rank(A) if len(A) else 0
    V = lambda: s.v.reshape(-1)

    def project():
        """positions back onto the joints (mass weighted)"""
        for _ in range(12):
            A, e = s.constraints()
            N, g, _ = s.limits()
            if not len(e) or np.abs(e).max() < constraint_tolerance * 0.01:
                return
            Mi = np.linalg.inv(s.mass())
            d = -Mi @ A.T @ np.linalg.lstsq(A @ Mi @ A.T, e, rcond=1e-12)[0]
            d = d.reshape(-1, 6)
            s.x += d[:, :3]
            s.R = np.array([_exp(w) @ R for w, R in zip(d[:, 3:], s.R)])

    def push(M, A, N, b, rhs):
        """min 1/2 (u-u*)M(u-u*) with A u=0 and N u>=b"""
        Mi = np.linalg.inv(M)
        u = Mi @ rhs
        act = []
        for _ in range(50):
            C = np.vstack([A, N[act]])
            t = np.concatenate([np.zeros(len(A)), b[act]])
            l = np.linalg.lstsq(C @ Mi @ C.T, t - C @ u, rcond=1e-12)[0] if len(C) else np.zeros(0)
            w = u + Mi @ C.T @ l
            mu = l[len(A) :]
            if len(mu) and mu.min() < -1e-9 * (1 + np.abs(mu).max()):
                act.pop(int(mu.argmin()))
                continue
            viol = N @ w - b if len(N) else np.zeros(0)
            if not len(viol) or viol.min() >= -1e-8 * (1 + np.abs(w).max()):
                return w, l, act
            k = int(viol.argmin())
            if k in act:
                return w, l, act
            act.append(k)
        return w, l, act

    M = s.mass()
    s.v = push(M, A, np.zeros((0, 6 * nb)), np.zeros(0), M @ V())[0].reshape(-1, 6)
    E0 = s.energy()
    rec = []
    work = 0.0
    hits = 0
    load = 0.0
    worst = 0.0
    drift = 0.0
    t = 0.0
    touch = 0

    def note():
        rec.append(
            {
                "time_s": t,
                "position": s.x.copy(),
                "joint": {
                    q["id"]: (math.degrees(s.coordinate(q)) if q["kind"] == "revolute" else s.coordinate(q))
                    for q in s.J
                    if q["kind"] in ("revolute", "prismatic")
                },
                "rotation": s.R.copy(),
                "energy_J": s.energy(),
            }
        )

    note()
    for k in range(n):
        v0 = V().copy()
        x0, R0 = s.x.copy(), s.R.copy()
        ang = {q["id"]: q["angle"] for q in s.J}
        N0, g0, r0 = s.limits()
        pre = N0 @ v0 if len(g0) else np.zeros(0)
        # half step to the middle configuration, forces and constraints evaluated there
        vm = s.v.copy()
        for it in range(3):
            s.x = x0 + h / 2 * vm[:, :3]
            s.R = np.array([_exp(h / 2 * w) @ R for w, R in zip(vm[:, 3:], R0)])
            A, _ = s.constraints()
            N, g, _ = s.limits()
            M = s.mass()
            f = np.zeros(6 * nb)
            for i in range(nb):
                f[6 * i : 6 * i + 3] = s.m[i] * s.g
            u = vm.reshape(-1)
            D = np.zeros_like(M)
            for q in s.J:
                if q["kind"] in ("revolute", "prismatic"):
                    a = s.axis_row(q)
                    F = (q["tau"](t + h / 2) if callable(q["tau"]) else float(q["tau"])) - q["stiff"] * (
                        s.coordinate(q) - q["free"]
                    )
                    f += a * F * 1e3
                    D += np.outer(a, a) * q["d"] * 1e3
            # M is in kg and mm: 1 N = 1000 kg mm/s2; momentum uses the rotated inertia at both ends
            I0 = [R0[i] @ s.I[i] @ R0[i].T for i in range(nb)]
            p = np.concatenate(
                [np.concatenate([s.m[i] * v0[6 * i : 6 * i + 3], I0[i] @ v0[6 * i + 3 : 6 * i + 6]]) for i in range(nb)]
            )
            I1 = [_exp(h * vm[i, 3:]) @ I0[i] @ _exp(h * vm[i, 3:]).T for i in range(nb)]
            M1 = np.zeros_like(M)
            for i in range(nb):
                M1[6 * i : 6 * i + 3, 6 * i : 6 * i + 3] = np.eye(3) * s.m[i]
                M1[6 * i + 3 : 6 * i + 6, 6 * i + 3 : 6 * i + 6] = I1[i]
            gate = np.where(g <= np.maximum(0, -(N @ u)) * h / 2 + 1e-9)[0] if len(g) else np.zeros(0, int)
            b = np.where(pre[gate] < -1e-6, -r0[gate] * pre[gate], 0) if len(gate) else np.zeros(0)
            w, l, act = push(M1 + h / 2 * D, A, N[gate], b, p + h * f - h / 2 * D @ v0)
            vm = ((w + v0) / 2).reshape(-1, 6)
        if s.F:
            C = s.touching(max(1.0, 2 * h * float(np.abs(vm[:, :3]).max())))
            if C:
                goal = np.array(
                    [
                        (
                            -q[5] * (q[0] @ v0)
                            if q[0] @ v0 < -50 * h * 1000 and q[3] + h * (q[0] @ v0) <= 0
                            else -2 * max(q[3], 0.0) / h - q[0] @ v0
                            if q[3] > 0
                            else 0.2 * max(-q[3] - 0.01, 0.0) / h
                        )
                        for q in C
                    ]
                )
                w, imp = _friction(M1 + h / 2 * D, A, C, goal, w)
                touch += int((imp[::3] > 0).sum())
                vm = ((w + v0) / 2).reshape(-1, 6)
        s.x = x0 + h * vm[:, :3]
        s.R = np.array([_exp(h * q) @ R for q, R in zip(vm[:, 3:], R0)])
        s.v = w.reshape(-1, 6)
        hits += len(act)
        for q in s.J:
            if q["kind"] in ("revolute", "prismatic"):
                F = q["tau"](t + h / 2) if callable(q["tau"]) else float(q["tau"])
                c = s.coordinate(q)
                dx = c - ang[q["id"]]
                rate = dx / h
                work += (F * dx - q["d"] * rate * rate * h) * 1e-3
                q["angle"] = c
        A, e = s.constraints()
        worst = max(worst, float(np.abs(e).max()) if len(e) else 0)
        project()
        M = s.mass()
        A, _ = s.constraints()
        if len(A):
            Mi = np.linalg.inv(M)
            u = V()
            s.v = (u - Mi @ A.T @ np.linalg.lstsq(A @ Mi @ A.T, A @ u, rcond=1e-12)[0]).reshape(-1, 6)
        load = max(load, float(np.abs(l[: len(A)]).max() / h / 1e3) if len(A) else 0)
        t += h
        _, g, _ = s.limits()
        drift = min(drift, float(g.min()) if len(g) else 0)
        if (k + 1) % integer(record_every, "record interval", 1, 10**6) == 0:
            note()
    E1 = s.energy()
    swing = max(abs(r["energy_J"] - E0) for r in rec)
    return {
        "records": rec,
        "degrees_of_freedom": 6 * nb - rank,
        "redundant_constraints": len(e) - rank,
        "energy_start_J": E0,
        "energy_end_J": E1,
        "drive_and_damping_work_J": work,
        "energy_balance_error_J": E1 - E0 - work if not hits and not touch else None,
        "max_energy_change_J": swing,
        "unilateral_impulses": hits,
        "body_contact_impulses": touch,
        "deepest_penetration": -drift,
        "joint_error_before_projection": worst,
        "largest_constraint_force": load,
        "scope": "rigid bodies; contacts: spheres against planes without friction, and convex hulls against each other or the ground with Coulomb friction",
    }


def gear_pair(module_mm, teeth_1, teeth_2, pressure_angle_deg=20, internal=False, backlash_mm=0):
    """Involute geometry check for a gear coupling: ratio, centre distance, contact ratio, undercut."""
    m = number(module_mm, "module", 0.05, 100)
    a = math.radians(number(pressure_angle_deg, "pressure angle", 10, 35))
    z1, z2 = integer(teeth_1, "teeth", 5, 1000), integer(teeth_2, "teeth", 5, 2000)
    s = -1 if internal else 1
    require(not internal or z2 > z1 + 8, "Internal gear needs more teeth")
    r1, r2 = m * z1 / 2, m * z2 / 2
    C = r2 + s * r1
    e1 = math.sqrt((r1 + m) ** 2 - (r1 * math.cos(a)) ** 2)
    ra2 = r2 + s * m
    require(ra2 > r2 * math.cos(a), "Internal tooth tips go below the base circle")
    e2 = math.sqrt(ra2**2 - (r2 * math.cos(a)) ** 2)
    L = e1 + s * e2 - s * C * math.sin(a) if not internal else e1 - e2 + C * math.sin(a)
    eps = L / (math.pi * m * math.cos(a))
    zmin = 2 / math.sin(a) ** 2
    return {
        "ratio": -s * z2 / z1,
        "centre_distance_mm": C,
        "contact_ratio": eps,
        "undercut": z1 < zmin,
        "minimum_teeth_without_undercut": math.ceil(zmin),
        "usable": eps >= 1.2 and z1 >= zmin,
        "backlash_deg": math.degrees(backlash_mm / r1),
    }
