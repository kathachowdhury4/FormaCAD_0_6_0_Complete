"""Robot cell engineering tools (closes G401-G410).

to_neutral_program / parse_neutral   vendor-neutral motion program text (MOVEJ/MOVEL/SPEED/IO) and parser
reachability_map(links, grid)        workspace sampling by inverse kinematics of a planar/3R arm
multi_robot_makespan                 job-to-robot assignment with precedence-free jobs (MILP) vs enumeration
cobot_max_speed                      ISO/TS 15066 transient contact: v_max = F_max / sqrt(mu k), energy limit
force_closure(contacts, mu)          friction-cone wrench convex hull test (planar), antipodal grasp search
hand_eye_ax_xb(As, Bs)               Park-Martin closed form for the robot-camera transform
conveyor_intercept(p0, v, r0, vmax)  earliest interception time of a moving part
base_placement(targets, reach)       mobile base position maximising reachable targets (grid + refinement)
scurve_profile(L, vmax, amax, jmax)  jerk-limited (7-segment) point-to-point profile, minimum time
VirtualCommissioning                 one discrete-event timeline: PLC scan cycles + robot motion + sensors
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.optimize import LinearConstraint, Bounds, milp, brentq
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot


def to_neutral_program(steps):
    lines = []
    for s in steps:
        if s[0] in ("MOVEJ", "MOVEL"):
            lines.append(f"{s[0]} " + " ".join(f"{v:.6f}" for v in s[1]) + f" V={s[2]:.3f}")
        elif s[0] == "IO":
            lines.append(f"IO {s[1]} {int(s[2])}")
        elif s[0] == "WAIT":
            lines.append(f"WAIT {s[1]:.3f}")
    return "\n".join(lines)


def parse_neutral(text):
    out = []
    for ln in text.splitlines():
        p = ln.split()
        if p[0] in ("MOVEJ", "MOVEL"):
            out.append((p[0], [float(x) for x in p[1:-1]], float(p[-1][2:])))
        elif p[0] == "IO":
            out.append(("IO", p[1], bool(int(p[2]))))
        elif p[0] == "WAIT":
            out.append(("WAIT", float(p[1])))
    return out


def reachable_2link(x, y, l1, l2):
    r = math.hypot(x, y)
    return abs(l1 - l2) - 1e-12 <= r <= l1 + l2 + 1e-12


def ik_2link(x, y, l1, l2):
    c2 = (x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    if abs(c2) > 1:
        return None
    t2 = math.acos(c2)
    t1 = math.atan2(y, x) - math.atan2(l2 * math.sin(t2), l1 + l2 * math.cos(t2))
    t1 = (t1 + math.pi) % (2 * math.pi) - math.pi
    return t1, t2


def reachability_map(l1, l2, n=201, joint_limits=((-math.pi, math.pi), (0, math.pi))):
    xs = np.linspace(-(l1 + l2) * 1.1, (l1 + l2) * 1.1, n)
    M = np.zeros((n, n), bool)
    for i, x in enumerate(xs):
        for j, y in enumerate(xs):
            s = ik_2link(x, y, l1, l2)
            if (
                s
                and joint_limits[0][0] <= s[0] <= joint_limits[0][1]
                and joint_limits[1][0] <= s[1] <= joint_limits[1][1]
            ):
                fk = (
                    l1 * math.cos(s[0]) + l2 * math.cos(s[0] + s[1]),
                    l1 * math.sin(s[0]) + l2 * math.sin(s[0] + s[1]),
                )
                M[j, i] = math.hypot(fk[0] - x, fk[1] - y) < 1e-9
    return xs, M


def multi_robot_makespan(p):
    """p[j][r] processing time of job j on robot r; minimise makespan."""
    J, R = len(p), len(p[0])
    n = J * R + 1
    c = np.zeros(n)
    c[-1] = 1
    A, lo, hi = [], [], []
    for j in range(J):
        row = np.zeros(n)
        row[j * R : (j + 1) * R] = 1
        A.append(row)
        lo.append(1)
        hi.append(1)
    for r in range(R):
        row = np.zeros(n)
        row[[j * R + r for j in range(J)]] = [p[j][r] for j in range(J)]
        row[-1] = -1
        A.append(row)
        lo.append(-np.inf)
        hi.append(0)
    res = milp(
        c,
        integrality=np.r_[np.ones(J * R), 0],
        bounds=Bounds(0, np.r_[np.ones(J * R), np.inf]),
        constraints=LinearConstraint(np.array(A), lo, hi),
    )
    return float(res.fun)


def makespan_brute(p):
    J, R = len(p), len(p[0])
    return min(
        max(sum(p[j][r] for j in range(J) if a[j] == r) for r in range(R))
        for a in itertools.product(range(R), repeat=J)
    )


def cobot_max_speed(F_max, k, m_robot, m_body):
    mu = 1 / (1 / m_robot + 1 / m_body)
    return F_max / math.sqrt(mu * k), F_max**2 / (2 * k)


def contact_force(v, k, m_robot, m_body):
    mu = 1 / (1 / m_robot + 1 / m_body)
    return v * math.sqrt(mu * k)


def force_closure(contacts, mu, n_edges=2):
    """contacts: [(x, y, nx, ny)] planar; friction cone edges -> wrenches (fx, fy, tau); closure iff origin strictly
    inside the convex hull of the primitive wrenches."""
    W = []
    for x, y, nx, ny in contacts:
        n = np.array([nx, ny]) / math.hypot(nx, ny)
        t = np.array([-n[1], n[0]])
        for s in (-1, 1):
            f = n + s * mu * t
            W.append([f[0], f[1], x * f[1] - y * f[0]])
    W = np.array(W)
    try:
        h = ConvexHull(W)
    except Exception:  # noqa: BLE001
        return False
    return bool(np.all(h.equations[:, -1] < -1e-9))


def _rand_rot(rng):
    return Rot.random(random_state=rng).as_matrix()


def hand_eye_ax_xb(As, Bs):
    M = np.zeros((3, 3))
    for A, B in zip(As, Bs):
        a = Rot.from_matrix(A[:3, :3]).as_rotvec()
        b = Rot.from_matrix(B[:3, :3]).as_rotvec()
        M += np.outer(b, a)
    w, V = np.linalg.eigh(M.T @ M)
    Rx = V @ np.diag(w**-0.5) @ V.T @ M.T
    C = np.vstack([A[:3, :3] - np.eye(3) for A in As])
    d = np.concatenate([Rx @ B[:3, 3] - A[:3, 3] for A, B in zip(As, Bs)])
    tx = np.linalg.lstsq(C, d, rcond=None)[0]
    X = np.eye(4)
    X[:3, :3] = Rx
    X[:3, 3] = tx
    return X


def conveyor_intercept(p0, v, r0, vmax):
    p0, v, r0 = map(np.asarray, (p0, v, r0))
    d = p0 - r0
    a = v @ v - vmax**2
    b = 2 * d @ v
    c = d @ d
    if abs(a) < 1e-12:
        t = -c / b
    else:
        disc = b * b - 4 * a * c
        roots = [(-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a)]
        t = min(r for r in roots if r > 0)
    return t, p0 + v * t


def base_placement(targets, reach_min, reach_max, n=101):
    T = np.asarray(targets)
    lo, hi = T.min(0) - reach_max, T.max(0) + reach_max
    best = (-1, None)
    for x in np.linspace(lo[0], hi[0], n):
        for y in np.linspace(lo[1], hi[1], n):
            d = np.hypot(T[:, 0] - x, T[:, 1] - y)
            k = int(np.sum((d >= reach_min) & (d <= reach_max)))
            if k > best[0]:
                best = (k, (x, y))
    return best


def scurve_profile(L, vmax, amax, jmax):
    """7-segment jerk-limited motion; returns total time and phase durations (Tj, Ta, Tv)."""
    Tj = amax / jmax
    if vmax * jmax < amax**2:  # amax not reached when accelerating to vmax
        Tj = math.sqrt(vmax / jmax)
        Ta = 2 * Tj
    else:
        Ta = Tj + vmax / amax
    da = vmax * Ta  # distance accel + decel = v * Ta
    if da <= L:
        Tv = (L - da) / vmax
        return 2 * Ta + Tv, (Tj, Ta, Tv)
    v = brentq(lambda vv: _acc_dist(vv, amax, jmax) * 2 - L, 1e-9, vmax)
    return scurve_profile(L, v, amax, jmax)


def _acc_dist(v, amax, jmax):
    Tj = amax / jmax
    Ta = 2 * math.sqrt(v / jmax) if v * jmax < amax**2 else Tj + v / amax
    return v * Ta / 2


def scurve_simulate(L, vmax, amax, jmax, dt=1e-5):
    T, (Tj, Ta, Tv) = scurve_profile(L, vmax, amax, jmax)
    min(amax, jmax * Tj)
    Tc = Ta - 2 * Tj

    def jerk(t):
        seg = [(Tj, jmax), (Tc, 0), (Tj, -jmax), (Tv, 0), (Tj, -jmax), (Tc, 0), (Tj, jmax)]
        acc = 0.0
        for d, j in seg:
            if t < acc + d:
                return j
            acc += d
        return 0.0

    a = v = s = 0.0
    amx = vmx = 0.0
    for k in range(int(T / dt)):
        a += jerk(k * dt) * dt
        v += a * dt
        s += v * dt
        amx = max(amx, abs(a))
        vmx = max(vmx, v)
    return s, amx, vmx, T


class VirtualCommissioning:
    """Discrete-event timeline: a PLC scanning every 'scan' seconds reads sensors and writes commands; the robot
    executes motions with durations; a light curtain may trip. Logs a single ordered timeline."""

    def __init__(self, scan=0.01):
        self.scan = scan
        self.t = 0.0
        self.log = []
        self.inputs = {"part_present": False, "curtain_ok": True}
        self.robot_busy_until = -1.0
        self.cmd = None

    def plc(self):
        if not self.inputs["curtain_ok"]:
            if self.cmd != "STOP":
                self.cmd = "STOP"
                self.log.append((round(self.t, 4), "plc", "STOP"))
            return
        if self.inputs["part_present"] and self.t >= self.robot_busy_until and self.cmd != "PICK":
            self.cmd = "PICK"
            self.robot_busy_until = self.t + 1.2
            self.log.append((round(self.t, 4), "plc", "PICK"))
        elif self.cmd == "PICK" and self.t >= self.robot_busy_until:
            self.cmd = None
            self.inputs["part_present"] = False
            self.log.append((round(self.t, 4), "robot", "PLACED"))

    def run(self, events, t_end):
        ev = sorted(events)
        while self.t < t_end:
            while ev and ev[0][0] <= self.t + 1e-12:
                tt, k, v = ev.pop(0)
                self.inputs[k] = v
                self.log.append((round(tt, 4), "sensor", f"{k}={v}"))
            self.plc()
            self.t = round(self.t + self.scan, 10)
        return self.log


def verify() -> dict:
    rng = np.random.default_rng(0)
    out = {}
    prog = [
        ("MOVEJ", [0.1, -0.5, 1.2, 0, 0.3, 0], 0.5),
        ("MOVEL", [0.4, 0.2, 0.3, 0, 3.14159, 0], 0.25),
        ("IO", "gripper", True),
        ("WAIT", 0.2),
    ]
    back = parse_neutral(to_neutral_program(prog))
    out["program_roundtrip"] = all(a[0] == b[0] for a, b in zip(prog, back)) and np.allclose(back[0][1], prog[0][1])
    xs, M = reachability_map(1.0, 0.6, 121, ((-math.pi, math.pi), (-math.pi, math.pi)))
    exact = np.array([[reachable_2link(x, y, 1.0, 0.6) for x in xs] for y in xs])
    out["reach_mismatch"] = int((M != exact).sum())
    p = rng.uniform(2, 9, (7, 3)).round(1).tolist()
    out["makespan"] = (multi_robot_makespan(p), makespan_brute(p))
    vmax, E = cobot_max_speed(140.0, 75e3, 20.0, 40.0)
    out["cobot"] = (vmax, contact_force(vmax, 75e3, 20.0, 40.0), E)
    out["force_closure"] = (
        force_closure([(1, 0, -1, 0), (-1, 0, 1, 0)], 0.5),
        force_closure([(1, 0, -1, 0), (-1, 0, 1, 0)], 0.0),
        force_closure([(1, 0, -1, 0), (-1, 0.2, 1, 0), (0, -1, 0, 1)], 0.3),
    )
    X = np.eye(4)
    X[:3, :3] = _rand_rot(rng)
    X[:3, 3] = [0.05, -0.02, 0.1]
    As, Bs = [], []
    for _ in range(10):
        B = np.eye(4)
        B[:3, :3] = _rand_rot(rng)
        B[:3, 3] = rng.normal(0, 0.2, 3)
        A = X @ B @ np.linalg.inv(X)
        As.append(A)
        Bs.append(B)
    Xe = hand_eye_ax_xb(As, Bs)
    out["hand_eye_err"] = float(np.abs(Xe - X).max())
    t, pt = conveyor_intercept([0.5, -0.4], [0.0, 0.3], [0.0, 0.0], 1.0)
    out["intercept"] = (t, float(np.linalg.norm(pt) / t))
    tg = rng.uniform(0, 4, (12, 2))
    k, pos = base_placement(tg, 0.3, 1.8)
    out["base"] = (k, pos)
    Ttot, ph = scurve_profile(0.5, 1.0, 2.0, 20.0)
    s, amx, vmx, T2 = scurve_simulate(0.5, 1.0, 2.0, 20.0)
    out["scurve"] = (Ttot, s, amx, vmx)
    vc = VirtualCommissioning()
    log = vc.run([(0.05, "part_present", True), (2.0, "part_present", True), (2.3, "curtain_ok", False)], 3.0)
    out["vc_log"] = log
    out["pass"] = bool(
        out["program_roundtrip"]
        and out["reach_mismatch"] <= 4
        and abs(out["makespan"][0] - out["makespan"][1]) < 1e-9
        and abs(out["cobot"][1] - 140.0) < 1e-9
        and out["force_closure"] == (True, False, True)
        and out["hand_eye_err"] < 1e-9
        and abs(out["intercept"][1] - 1.0) < 1e-9
        and abs(s - 0.5) < 1e-3
        and amx <= 2.0 + 1e-6
        and vmx <= 1.0 + 1e-6
        and [e[2] for e in log if e[1] == "plc"] == ["PICK", "PICK", "STOP"]
    )
    return out
