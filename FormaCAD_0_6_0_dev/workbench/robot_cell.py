"""Serial robot cell: calibrated links, inverse kinematics with redundancy, torque, self-collision and deposition."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, integer, vector
from .machine_twin import _rot, check_motion


class Robot:
    """DH rows: a_mm, alpha_deg, d_mm, offset_deg, limits_deg, max_speed_deg_s, max_torque_Nm; optional mass_kg, com_mm, inertia_kg_m2 per link."""

    def __init__(self, links, tool=None, base=None):
        require(3 <= len(links) <= 8, "Robot has 3 to 8 joints")
        self.L = links
        self.n = len(links)
        self.off = np.radians([number(l.get("offset_deg", 0), "offset", -360, 360) for l in links])
        self.lim = np.radians([vector(l["limits_deg"], 2, "joint limits", -720, 720) for l in links])
        self.dh = [
            (
                number(l["a_mm"], "a", -1e4, 1e4),
                math.radians(number(l["alpha_deg"], "alpha", -360, 360)),
                number(l["d_mm"], "d", -1e4, 1e4),
            )
            for l in links
        ]
        require(np.all(self.lim[:, 0] < self.lim[:, 1]), "Joint limits")
        self.T = self.pose(tool)
        self.B = self.pose(base)

    @staticmethod
    def pose(p):
        M = np.eye(4)
        if p:
            M[:3, 3] = vector(p.get("translation", [0, 0, 0]), 3, "translation")
            u = np.array(vector(p.get("axis", [0, 0, 1]), 3, "axis", -1, 1))
            M[:3, :3] = _rot(u / np.linalg.norm(u), math.radians(p.get("angle_deg", 0)))
        return M

    def frames(self, q):
        M = self.B.copy()
        F = [M]
        for (a, al, d), t in zip(self.dh, np.asarray(q) + self.off):
            c, s, e, f = math.cos(t), math.sin(t), math.cos(al), math.sin(al)
            M = M @ np.array([[c, -s * e, s * f, a * c], [s, c * e, -c * f, a * s], [0, f, e, d], [0, 0, 0, 1]])
            F.append(M)
        return F

    def tcp(self, q):
        return self.frames(q)[-1] @ self.T

    def jac(self, q):
        F = self.frames(q)
        p = (F[-1] @ self.T)[:3, 3]
        return np.array([[*np.cross(f[:3, 2], p - f[:3, 3]), *f[:3, 2]] for f in F[:-1]]).T

    def ik(self, G, seed, rows=6, it=100):
        """damped least squares; rows=5 leaves the rotation about the tool axis free"""
        q = np.array(seed, float)
        S = np.array([1, 1, 1, 300, 300, 300.0])
        for k in range(it):
            M = self.tcp(q)
            R = G[:3, :3] @ M[:3, :3].T
            w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
            c = (np.trace(R) - 1) / 2
            s = np.linalg.norm(w)
            w = w / s * math.atan2(s, c) if s > 1e-12 else w
            e = np.concatenate([G[:3, 3] - M[:3, 3], w])
            J = self.jac(q)
            if rows == 5:
                z = M[:3, 2]
                w = np.cross(z, G[:3, 2])
                w = w / max(np.linalg.norm(w), 1e-15) * math.atan2(np.linalg.norm(w), z @ G[:3, 2])
                b = np.linalg.svd(G[:3, 2][None])[2][1:]
                e = np.concatenate([e[:3], b @ w])
                J = np.vstack([J[:3], b @ J[3:]])
            sc = S[: len(e)]
            if np.linalg.norm(e[:3]) < 1e-7 and np.linalg.norm(e[3:]) < 1e-10:
                break
            A = J * sc[:, None]
            r = e * sc
            d = A.T @ np.linalg.solve(
                A @ A.T + max(1e-9, 1e-6 * (r @ r)) * np.eye(len(e)) * np.trace(A @ A.T) / len(e) * 1e-3, r
            )
            m = np.abs(d).max()
            q = q + d * min(1, 0.5 / m if m > 0 else 1)
        q = (q + math.pi) % (2 * math.pi) - math.pi
        q = np.where(q < self.lim[:, 0], q + 2 * math.pi, q)
        q = np.where(q > self.lim[:, 1], q - 2 * math.pi, q)
        M = self.tcp(q)
        ok = (
            np.linalg.norm(M[:3, 3] - G[:3, 3]) < 1e-4
            and (
                np.linalg.norm(np.cross(M[:3, 2], G[:3, 2])) < 1e-6
                if rows == 5
                else np.abs(M[:3, :3] - G[:3, :3]).max() < 1e-6
            )
            and M[:3, 2] @ G[:3, 2] > 0
        )
        return q if ok and np.all(q >= self.lim[:, 0] - 1e-9) and np.all(q <= self.lim[:, 1] + 1e-9) else None

    def torque(self, q, v, a, gravity=(0, 0, -9.80665), payload=None):
        """recursive Newton-Euler in metres; Nm at every joint"""
        F = self.frames(q)
        z = [f[:3, 2] for f in F]
        p = [f[:3, 3] / 1000 for f in F]
        w = np.zeros(3)
        dw = np.zeros(3)
        ac = -np.array(gravity, float)
        O = []
        for i in range(self.n):
            u = z[i]
            w0 = w
            w = w0 + u * v[i]
            dw = dw + u * a[i] + np.cross(w0, u * v[i])
            r = p[i + 1] - p[i]
            ac = ac + np.cross(dw, r) + np.cross(w, np.cross(w, r))
            R = F[i + 1][:3, :3]
            l = self.L[i]
            m = l.get("mass_kg", 0.0)
            c = R @ np.array(l.get("com_mm", [0, 0, 0]), float) / 1000
            I = R @ np.array(l.get("inertia_kg_m2", np.zeros((3, 3))), float) @ R.T
            ag = ac + np.cross(dw, c) + np.cross(w, np.cross(w, c))
            f = m * ag
            t = I @ dw + np.cross(w, I @ w) + np.cross(c, f)
            if i == self.n - 1 and payload:
                M = F[-1] @ self.T
                cp = (M[:3, 3] + M[:3, :3] @ np.array(payload.get("com_mm", [0, 0, 0]), float)) / 1000 - p[-1]
                g = payload["mass_kg"] * (ac + np.cross(dw, cp) + np.cross(w, np.cross(w, cp)))
                f = f + g
                t = t + np.cross(cp, g)
            O.append((f, t, r))
        f = np.zeros(3)
        t = np.zeros(3)
        T = np.zeros(self.n)
        for i in range(self.n - 1, -1, -1):
            fi, ti, r = O[i]
            t = t + np.cross(r, f) + ti + np.cross(r, fi)
            f = f + fi
            T[i] = t @ z[i]
        return T

    def twin(self, bodies, scene):
        """axes and bodies at joint zero, for the continuous collision check"""
        F = self.frames(np.zeros(self.n))
        ax = [
            {
                "id": f"J{i + 1}",
                "parent": f"J{i}" if i else None,
                "kind": "rotary",
                "axis": F[i][:3, 2].tolist(),
                "origin": F[i][:3, 3].tolist(),
                "limits": np.degrees(self.lim[i]).tolist(),
            }
            for i in range(self.n)
        ]
        out = [{**b, "on": None} for b in scene]
        for b in bodies:
            k = b["link"]
            V = np.array(b["vertices"], float)
            M = self.B if k == 0 else F[-1] @ self.T if k == "tool" else F[k]
            out.append(
                {
                    "id": b["id"],
                    "on": None if k == 0 else f"J{self.n if k == 'tool' else k}",
                    "vertices": (V @ M[:3, :3].T + M[:3, 3]).tolist(),
                    "radius_mm": b.get("radius_mm", 0),
                }
            )
        return ax, out


def calibrate_robot(links, measurements, tool=None, base=None, holdout=0.25, seed=0):
    """Identify DH errors from measured tool points; error on held-out poses decides."""
    from scipy.optimize import least_squares

    R = Robot(links, tool, base)
    Q = np.radians([m["joints_deg"] for m in measurements])
    P = np.array([vector(m["position_mm"], 3, "measured point") for m in measurements])
    n = len(P)
    require(n * 3 >= 4 * R.n + 6, "More measured poses are needed")
    o = np.random.default_rng(seed).permutation(n)
    k = max(3, round(n * holdout))
    h, t = o[:k], o[k:]
    D0, O0, B0 = list(R.dh), R.off.copy(), R.B.copy()
    S = np.tile([1, 1e-3, 1, 1e-3], R.n)

    def setp(x):
        y = (x[: 4 * R.n] * S).reshape(-1, 4)
        R.dh = [(a + e[0], al + e[1], d + e[2]) for (a, al, d), e in zip(D0, y)]
        R.off = O0 + y[:, 3]
        R.B = B0.copy()
        R.B[:3, 3] += x[4 * R.n : 4 * R.n + 3]

    def res(x, i):
        setp(x)
        return np.concatenate([(np.array([R.tcp(q)[:3, 3] for q in Q[i]]) - P[i]).ravel(), 1e-4 * x])

    x = least_squares(res, np.zeros(4 * R.n + 3), args=(t,)).x
    e0 = np.linalg.norm(res(np.zeros_like(x), h)[: 3 * k].reshape(-1, 3), axis=1)
    e = np.linalg.norm(res(x, h)[: 3 * k].reshape(-1, 3), axis=1)
    setp(x)
    out = [
        {**l, "a_mm": float(a), "alpha_deg": math.degrees(al), "d_mm": float(d), "offset_deg": math.degrees(f)}
        for l, (a, al, d), f in zip(links, R.dh, R.off)
    ]
    return {
        "links": out,
        "base_shift_mm": x[4 * R.n :],
        "holdout_max_before_mm": float(e0.max()),
        "holdout_max_mm": float(e.max()),
        "improved": bool(e.max() < e0.max()),
    }


def robot_program(
    links,
    poses,
    speed_mm_s,
    bodies=(),
    scene=(),
    tool=None,
    base=None,
    payload=None,
    free_tool_rotation=True,
    rotation_samples=24,
    min_manipulability=0.02,
    clearance_mm=5,
    start_deg=None,
    uncertainty_mm=0,
    ignore_pairs=(),
):
    """Joint path along tool poses with the best tool rotation at every point, then speed, torque and collision checks."""
    R = Robot(links, tool, base)
    require(2 <= len(poses) <= 2000, "Pose count")
    v = number(speed_mm_s, "speed", 0.01, 1e4)
    G = []
    for p in poses:
        z = np.array(vector(p["axis"], 3, "tool axis", -1, 1))
        z /= np.linalg.norm(z)
        x = np.cross([0, 1, 0] if abs(z[1]) < 0.9 else [1, 0, 0], z)
        x /= np.linalg.norm(x)
        M = np.eye(4)
        M[:3, :3] = np.stack([x, np.cross(z, x), z], 1)
        M[:3, 3] = vector(p["position"], 3, "position")
        G.append(M)
    A = (
        [2 * math.pi * k / rotation_samples for k in range(integer(rotation_samples, "rotation samples", 1, 180))]
        if free_tool_rotation
        else [math.radians(p.get("rotation_deg", 0)) for p in poses[:1]]
    )
    rng = np.random.default_rng(0)
    seeds = [np.radians(start_deg)] if start_deg is not None else []
    seeds += [R.lim[:, 0] + rng.random(R.n) * (R.lim[:, 1] - R.lim[:, 0]) for _ in range(40)]
    np.array([1, 1, 1, 1 / 300, 1 / 300, 1 / 300])
    ch = np.max([abs(d[0]) + abs(d[2]) for d in R.dh])

    def quality(q):
        J = R.jac(q).copy()
        J[:3] /= ch
        s = np.linalg.svd(J, compute_uv=False)
        return float(s[-1] / s[0])

    def nodes(i, prev):
        out = []
        for ka, a in enumerate(A):
            T = G[i].copy()
            b = a if free_tool_rotation else math.radians(poses[i].get("rotation_deg", 0))
            c, s = math.cos(b), math.sin(b)
            T[:3, :3] = T[:3, :3] @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            got = []
            for z in (prev[ka] if prev else []) + (seeds if not prev or not prev[ka] else []):
                if len(got) >= 4 or (len(got) >= 1 and prev and len(got) >= len(prev[ka])):
                    break
                q = R.ik(T, z)
                if (
                    q is not None
                    and quality(q) >= min_manipulability
                    and not any(np.abs(q - g).max() < 1e-3 for g in got)
                ):
                    got.append(q)
            out.append(got)
        return out

    layers = []
    prev = None
    w = np.array([1 / math.radians(l.get("max_speed_deg_s", 100)) for l in links])
    tot = None
    for i in range(len(G)):
        N = nodes(i, prev)
        flat = [q for g in N for q in g]
        if not flat:
            return {"status": "unreachable_or_singular", "pose": i}
        Q = np.array(flat)
        c0 = np.array([0.002 / quality(q) for q in flat])
        dt = 0 if i == 0 else max(np.linalg.norm(G[i][:3, 3] - G[i - 1][:3, 3]) / v, 1e-4)
        if i == 0:
            c = c0 + (0 if start_deg is None else np.abs((Q - np.radians(start_deg)) * w).max(1))
            bk = np.zeros(len(Q), int)
        else:
            D = np.abs((Q[:, None] - layers[-1][0][None]) * w).max(2) / dt
            D = np.where(D > 1, 1e6 * D, D)
            Z = D + tot[None]
            bk = Z.argmin(1)
            c = Z.min(1) + c0
        layers.append((Q, bk))
        tot = c
        prev = N
    j = int(tot.argmin())
    P = []
    for Q, b in layers[::-1]:
        P.append(Q[j])
        j = int(b[j])
    P = np.array(P[::-1])
    dt = np.array([max(np.linalg.norm(b[:3, 3] - a[:3, 3]) / v, 1e-4) for a, b in zip(G, G[1:])])
    V = np.diff(P, axis=0) / dt[:, None]
    ratio = np.abs(V) * w
    slow = np.maximum(1, ratio.max(1))
    dt = dt * slow
    t = np.concatenate([[0], np.cumsum(dt)])
    V = np.gradient(P, t, axis=0) if len(P) > 2 else np.repeat(np.diff(P, axis=0) / dt[:, None], 2, 0)
    A_ = np.gradient(V, t, axis=0) if len(P) > 2 else np.zeros_like(V)
    TQ = np.array([R.torque(*z, payload=payload) for z in zip(P, V, A_)])
    mx = np.array([l.get("max_torque_Nm", math.inf) for l in links])
    tr = (np.abs(TQ) / mx).max(0)
    err = 0.0
    for a, b, x, y in zip(P, P[1:], G, G[1:]):
        m = R.tcp((a + b) / 2)[:3, 3]
        d = y[:3, 3] - x[:3, 3]
        u = np.clip((m - x[:3, 3]) @ d / max(d @ d, 1e-12), 0, 1)
        err = max(err, float(np.linalg.norm(m - x[:3, 3] - u * d)))
    col = None
    if bodies:
        ax, bo = R.twin(bodies, scene)
        pos = [{f"J{i + 1}": math.degrees(q[i]) for i in range(R.n)} for q in P]
        nb = {
            frozenset((a["id"], b["id"]))
            for a in bodies
            for b in bodies
            if a["link"] != b["link"]
            and isinstance(a["link"], int)
            and isinstance(b["link"], int)
            and abs(a["link"] - b["link"]) == 1
        } | {
            frozenset((a["id"], b["id"]))
            for a in bodies
            for b in bodies
            if a["link"] == "tool" and b["link"] in (R.n, R.n - 1)
        }
        col = check_motion(ax, bo, pos, clearance_mm, uncertainty_mm, [tuple(x) for x in nb] + list(ignore_pairs))
    ok = (col is None or col["clear"]) and tr.max() <= 1
    return {
        "status": "ok" if ok and col is not None else "not_collision_checked" if ok else "rejected",
        "joints_deg": np.degrees(P),
        "time_s": t,
        "slowed_segments": int((slow > 1 + 1e-9).sum()),
        "max_speed_ratio": float((ratio / slow[:, None]).max()),
        "torque_ratio": tr,
        "max_torque_Nm": np.abs(TQ).max(0),
        "smallest_dexterity": min(quality(q) for q in P),
        "path_error_mid_mm": err,
        "collision": col,
        "qualified_for_machine": False,
        "scope": "ideal joint servo; collision result is limited to the supplied bodies",
    }


def deposition_plan(
    layer_polygon,
    layers,
    bead_width_mm,
    bead_height_mm,
    wire_diameter_mm,
    travel_speed_mm_s,
    overlap=0.738,
    interpass_s=30,
    arc_power_W=None,
    efficiency=0.8,
    density_kg_m3=7850,
):
    """Directed energy deposition: raster beads with flat-top overlap, wire feed, layer timing and heat input."""
    from shapely.geometry import Polygon, LineString
    from shapely.affinity import rotate

    P = Polygon([vector(p, 2, "outline") for p in layer_polygon])
    require(P.is_valid, "Outline")
    w, h = number(bead_width_mm, "bead width", 0.1, 100), number(bead_height_mm, "bead height", 0.05, 50)
    o = number(overlap, "centre distance ratio", 0.3, 1)
    v = number(travel_speed_mm_s, "travel speed", 0.1, 1e3)
    d = number(wire_diameter_mm, "wire", 0.1, 10)
    n = integer(layers, "layers", 1, 5000)
    A = 2 / 3 * w * h
    s = o * w
    hh = A / s
    inner = P.buffer(-w / 2)
    require(not inner.is_empty, "Bead does not fit")
    out = []
    L = 0
    for k in range(n):
        a = 0 if k % 2 == 0 else 90
        q = rotate(inner, -a, origin=(0, 0))
        x0, y0, x1, y1 = q.bounds
        m = max(1, math.ceil((y1 - y0) / s - 1e-9))
        T = []
        for i, y in enumerate(np.linspace(y0, y1, m + 1)):
            z = q.intersection(LineString([(x0 - 1, y), (x1 + 1, y)]))
            for g in z.geoms if hasattr(z, "geoms") else [z]:
                if g.length > 0:
                    c = list(rotate(g, a, origin=(0, 0)).coords)
                    T.append([[*p, hh * (k + 1)] for p in (c if i % 2 == 0 else c[::-1])])
        L += sum(math.dist(a[0], a[-1]) for a in T)
        if k < 2 or k == n - 1:
            out.append({"layer": k, "beads": T})
    wire = A * v / (math.pi * d * d / 4)
    t = L / v + (n - 1) * interpass_s
    return {
        "sample_layers": out,
        "layer_height_mm": hh,
        "bead_spacing_mm": s,
        "wire_feed_m_min": wire * 60 / 1000,
        "total_time_s": t,
        "deposited_mass_kg": A * L * 1e-9 * density_kg_m3,
        "heat_input_J_mm": None if arc_power_W is None else efficiency * arc_power_W / v,
        "scope": "parabolic bead with flat-top overlap; bead size must come from test beads",
    }
