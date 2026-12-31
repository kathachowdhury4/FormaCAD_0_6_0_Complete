"""Serial robot arms: Denavit-Hartenberg kinematics, Jacobian, inverse kinematics, reach and collision checks,
trajectory planning and cycle time, and impedance control (gap items 15 and 16).

* Forward kinematics from standard DH parameters (a, alpha, d, theta offset) with revolute joints.
* Geometric Jacobian (6 x n) and manipulability.
* Inverse kinematics.
    Traditional:  undamped Newton (pseudo-inverse) iteration, which diverges near singularities.
    Upgraded:     damped least squares (Levenberg-Marquardt) with joint limits and an adaptive damping factor.
* Reach map: sampled workspace and reach check of target points.
* Collision: links as capsules (segment + radius) against sphere and box obstacles, checked along a path.
* Trajectories: quintic joint-space polynomials (zero velocity and acceleration at both ends) and trapezoidal
  velocity profiles with speed and acceleration limits per joint; synchronised multi-joint moves; cycle time.
* Impedance control (item 16): 1-DOF and Cartesian end-effector impedance M x'' + B x' + K (x - x_d) = F_ext,
  simulated against a stiff environment (contact force regulation). Traditional: position control (infinite
  stiffness); upgraded: impedance, which bounds contact force.
"""

from __future__ import annotations

import math

import numpy as np


class ArmError(ValueError):
    pass


def dh(a, alpha, d, theta):
    ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])


class Arm:
    def __init__(
        self,
        dh_params: list[tuple],
        limits: list[tuple] | None = None,
        radii: list[float] | None = None,
        name: str = "arm",
    ):
        self.p = [tuple(map(float, r)) for r in dh_params]
        self.n = len(self.p)
        self.limits = limits or [(-math.pi, math.pi)] * self.n
        self.radii = radii or [0.05] * self.n
        self.name = name

    def frames(self, q) -> list[np.ndarray]:
        T = np.eye(4)
        out = [T]
        for (a, al, d, off), qi in zip(self.p, q):
            T = T @ dh(a, al, d, qi + off)
            out.append(T)
        return out

    def fk(self, q) -> np.ndarray:
        return self.frames(q)[-1]

    def jacobian(self, q) -> np.ndarray:
        F = self.frames(q)
        pe = F[-1][:3, 3]
        J = np.zeros((6, self.n))
        for i in range(self.n):
            z = F[i][:3, 2]
            o = F[i][:3, 3]
            J[:3, i] = np.cross(z, pe - o)
            J[3:, i] = z
        return J

    def manipulability(self, q) -> float:
        J = self.jacobian(q)
        return (
            float(math.sqrt(max(0.0, np.linalg.det(J @ J.T))))
            if self.n >= 6
            else float(math.sqrt(max(0.0, np.linalg.det(J[:3] @ J[:3].T))))
        )

    # ------------------------------------------------------------------ inverse kinematics
    def _err(self, q, target, orient):
        T = self.fk(q)
        e = np.zeros(6 if orient else 3)
        e[:3] = target[:3, 3] - T[:3, 3]
        if orient:
            R = target[:3, :3] @ T[:3, :3].T
            e[3:] = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        return e

    def ik(
        self,
        target,
        q0=None,
        method: str = "dls",
        orient: bool = False,
        tol: float = 1e-6,
        iters: int = 300,
        lam: float = 0.05,
    ) -> dict:
        target = np.asarray(target, float)
        if target.shape == (3,):
            T = np.eye(4)
            T[:3, 3] = target
            target = T
            orient = False
        q = np.array(q0 if q0 is not None else [0.1] * self.n, float)
        lo = np.array([l[0] for l in self.limits])
        hi = np.array([l[1] for l in self.limits])
        e = self._err(q, target, orient)
        for k in range(iters):
            if np.linalg.norm(e) < tol:
                return {"q": q, "converged": True, "iterations": k, "error": float(np.linalg.norm(e))}
            J = self.jacobian(q)[: 6 if orient else 3]
            if method == "newton":
                dq = np.linalg.pinv(J, rcond=1e-12) @ e
            else:
                A = J @ J.T + (lam**2) * np.eye(J.shape[0])
                dq = J.T @ np.linalg.solve(A, e)
            qn = np.clip(q + dq, lo, hi) if method != "newton" else q + dq
            en = self._err(qn, target, orient)
            if method != "newton":
                if np.linalg.norm(en) < np.linalg.norm(e):
                    q, e, lam = qn, en, max(lam * 0.5, 1e-4)
                else:
                    lam = min(lam * 4, 10.0)
            else:
                q, e = qn, en
                if not np.all(np.isfinite(q)):
                    break
        return {
            "q": q,
            "converged": bool(np.linalg.norm(e) < tol),
            "iterations": iters,
            "error": float(np.linalg.norm(e)),
        }

    # ------------------------------------------------------------------ reach and collision
    def reach_samples(self, n: int = 3000, seed: int = 1) -> np.ndarray:
        rng = np.random.default_rng(seed)
        lo = np.array([l[0] for l in self.limits])
        hi = np.array([l[1] for l in self.limits])
        Q = lo + (hi - lo) * rng.random((n, self.n))
        return np.array([self.fk(q)[:3, 3] for q in Q])

    def reachable(self, point, tol: float = 1e-4) -> bool:
        for seed in range(6):
            rng = np.random.default_rng(seed)
            lo = np.array([l[0] for l in self.limits])
            hi = np.array([l[1] for l in self.limits])
            r = self.ik(np.asarray(point, float), q0=lo + (hi - lo) * rng.random(self.n), tol=tol)
            if r["converged"]:
                return True
        return False

    def link_segments(self, q) -> list[tuple[np.ndarray, np.ndarray, float]]:
        F = self.frames(q)
        return [(F[i][:3, 3], F[i + 1][:3, 3], self.radii[i]) for i in range(self.n)]

    def collides(self, q, obstacles: list[dict]) -> list[str]:
        hits = []
        for i, (a, b, r) in enumerate(self.link_segments(q)):
            for ob in obstacles:
                if ob["type"] == "sphere":
                    d = _seg_point_dist(a, b, np.asarray(ob["center"], float))
                    if d < r + ob["radius"]:
                        hits.append(f"link{i + 1}:{ob.get('name', 'sphere')}")
                elif ob["type"] == "box":
                    lo, hi = np.asarray(ob["min"], float), np.asarray(ob["max"], float)
                    for s in np.linspace(0, 1, 21):
                        p = a + s * (b - a)
                        if np.linalg.norm(p - np.clip(p, lo, hi)) < r:
                            hits.append(f"link{i + 1}:{ob.get('name', 'box')}")
                            break
        return hits

    def check_path(self, path_q: np.ndarray, obstacles: list[dict]) -> dict:
        for k, q in enumerate(path_q):
            h = self.collides(q, obstacles)
            if h:
                return {"collision_free": False, "first_hit_index": k, "hits": h}
        return {"collision_free": True}


def _seg_point_dist(a, b, p):
    ab = b - a
    L = float(ab @ ab)
    t = 0.0 if L == 0 else max(0.0, min(1.0, float((p - a) @ ab) / L))
    return float(np.linalg.norm(a + t * ab - p))


# ---------------------------------------------------------------------- trajectories
def quintic(q0, q1, T, n=101):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    t = np.linspace(0, T, n)
    s = t / T
    b = 10 * s**3 - 15 * s**4 + 6 * s**5
    db = (30 * s**2 - 60 * s**3 + 30 * s**4) / T
    ddb = (60 * s - 180 * s**2 + 120 * s**3) / T**2
    d = q1 - q0
    return t, q0 + np.outer(b, d), np.outer(db, d), np.outer(ddb, d)


def trapezoid_time(dist: float, vmax: float, amax: float) -> float:
    dist = abs(dist)
    if dist == 0:
        return 0.0
    if dist <= vmax**2 / amax:
        return 2 * math.sqrt(dist / amax)
    return dist / vmax + vmax / amax


def move_time(q0, q1, vmax, amax) -> dict:
    """Synchronised point-to-point move: every joint finishes with the slowest one (trapezoidal profiles)."""
    times = [trapezoid_time(b - a, v, ac) for a, b, v, ac in zip(q0, q1, vmax, amax)]
    T = max(times)
    return {"time_s": T, "limiting_joint": int(np.argmax(times)) + 1, "joint_times": times}


def quintic_time(q0, q1, vmax, amax) -> float:
    """Shortest quintic duration that respects joint speed (peak 1.875 d/T) and acceleration (peak 5.7735 d/T^2) limits."""
    T = 0.0
    for a, b, v, ac in zip(q0, q1, vmax, amax):
        d = abs(b - a)
        T = max(T, 1.875 * d / v, math.sqrt(5.7735 * d / ac))
    return T


def cell_cycle(
    arm: Arm, waypoints: list, vmax, amax, dwell_s: list[float] | None = None, method: str = "trapezoid"
) -> dict:
    """Cycle time of a pick-and-place cell through Cartesian waypoints (IK at each, then joint moves)."""
    qs = []
    q = None
    for p in waypoints:
        r = arm.ik(np.asarray(p, float), q0=q)
        if not r["converged"]:
            raise ArmError(f"waypoint {p} is out of reach")
        q = r["q"]
        qs.append(q)
    moves = []
    for a, b in zip(qs, qs[1:] + qs[:1]):
        moves.append(move_time(a, b, vmax, amax)["time_s"] if method == "trapezoid" else quintic_time(a, b, vmax, amax))
    dwell = sum(dwell_s or [])
    return {"cycle_s": sum(moves) + dwell, "moves_s": moves, "joint_targets": qs}


# ---------------------------------------------------------------------- impedance control
def impedance_contact(
    M: float, B: float, K: float, x_wall: float, k_env: float, x_cmd: float, T: float = 2.0, dt: float = 1e-4
) -> dict:
    """1-DOF end effector commanded to x_cmd behind a wall at x_wall with stiffness k_env.
    Impedance law: M x'' + B x' + K (x - x_cmd) = F_ext, F_ext = -k_env * max(0, x - x_wall).
    Steady contact force = K k_env (x_cmd - x_wall) / (K + k_env)."""
    x = v = 0.0
    fmax = 0.0
    for _ in range(int(T / dt)):
        f = -k_env * max(0.0, x - x_wall)
        a = (f - B * v - K * (x - x_cmd)) / M
        v += a * dt
        x += v * dt
        fmax = max(fmax, -f)
    f_ss = K * k_env * (x_cmd - x_wall) / (K + k_env)
    return {
        "final_force": -(-k_env * max(0.0, x - x_wall)),
        "peak_force": fmax,
        "steady_force_theory": f_ss,
        "final_x": x,
    }


def position_control_contact(x_wall: float, k_env: float, x_cmd: float) -> float:
    """Traditional stiff position control: the controller drives x to x_cmd, so contact force = k_env (x_cmd - x_wall)."""
    return k_env * max(0.0, x_cmd - x_wall)


def ur5() -> Arm:
    """Universal Robots UR5 standard DH parameters (manufacturer data)."""
    d1, a2, a3, d4, d5, d6 = 0.089159, -0.425, -0.39225, 0.10915, 0.09465, 0.0823
    p = [
        (0, math.pi / 2, d1, 0),
        (a2, 0, 0, 0),
        (a3, 0, 0, 0),
        (0, math.pi / 2, d4, 0),
        (0, -math.pi / 2, d5, 0),
        (0, 0, d6, 0),
    ]
    return Arm(p, limits=[(-2 * math.pi, 2 * math.pi)] * 6, radii=[0.06, 0.05, 0.04, 0.04, 0.04, 0.03], name="UR5")


def planar2(l1=1.0, l2=0.8) -> Arm:
    return Arm([(l1, 0, 0, 0), (l2, 0, 0, 0)], name="planar 2R")


def verify() -> dict:
    out = {}
    # 1) planar 2R forward kinematics against closed form
    a = planar2(1.0, 0.8)
    q = (0.3, 0.7)
    x = 1.0 * math.cos(0.3) + 0.8 * math.cos(1.0)
    y = 1.0 * math.sin(0.3) + 0.8 * math.sin(1.0)
    out["fk_err"] = float(np.linalg.norm(a.fk(q)[:2, 3] - [x, y]))
    # 2) UR5 home pose: with all joints at zero the tool is at x = a2 + a3, y = -(d4 + d6), z = d1 - d5
    u = ur5()
    p0 = u.fk([0] * 6)[:3, 3]
    out["ur5_home"] = [round(float(v), 5) for v in p0]
    out["ur5_home_err"] = float(np.linalg.norm(p0 - np.array([-0.81725, -0.19145, -0.005491])))
    # 3) Jacobian vs finite differences
    qq = np.array([0.2, -1.0, 1.2, -0.5, 0.8, 0.3])
    J = u.jacobian(qq)
    Jn = np.zeros((3, 6))
    for i in range(6):
        e = np.zeros(6)
        e[i] = 1e-6
        Jn[:, i] = (u.fk(qq + e)[:3, 3] - u.fk(qq - e)[:3, 3]) / 2e-6
    out["jacobian_err"] = float(np.abs(J[:3] - Jn).max())
    # 4) IK: DLS converges to a full pose near a singularity where undamped Newton fails
    target = u.fk(qq)
    dls = u.ik(target, q0=qq + 0.4, orient=True)
    out["ik_dls_pose_err"] = dls["error"]
    near = np.array(
        [1.79 * math.cos(0.03), 1.79 * math.sin(0.03), 0.0]
    )  # just inside the reach boundary, start at the stretched singularity
    newton = a.ik(near, q0=[0.0, 1e-6], method="newton", iters=50)
    dls2 = a.ik(near, q0=[0.0, 1e-6], method="dls", iters=300)
    out["near_singular_newton_converged"] = newton["converged"]
    out["near_singular_dls_converged"] = dls2["converged"]
    # 5) quintic boundary conditions and limits
    t, qp, qd, qdd = quintic([0, 0], [1.0, -0.5], 2.0)
    out["quintic_bc_err"] = float(
        max(abs(qd[0]).max(), abs(qd[-1]).max(), abs(qdd[0]).max(), abs(qdd[-1]).max(), abs(qp[-1] - [1.0, -0.5]).max())
    )
    out["trapezoid_time"] = trapezoid_time(1.0, 1.0, 2.0)  # 1/1 + 1/2 = 1.5 s
    # 6) collision: arm stretched along x hits a sphere on the x axis
    hits = a.collides((0.0, 0.0), [{"type": "sphere", "center": [0.5, 0.0, 0.0], "radius": 0.1, "name": "ball"}])
    free = a.collides(
        (math.pi / 2, 0.0), [{"type": "sphere", "center": [0.5, 0.0, 0.0], "radius": 0.1, "name": "ball"}]
    )
    out["collision_detected"] = bool(hits) and not free
    # 7) impedance: steady force matches K k_env dx / (K + k_env); position control gives k_env dx
    r = impedance_contact(M=2.0, B=200.0, K=1000.0, x_wall=0.01, k_env=1e5, x_cmd=0.02)
    out["impedance_force_err_pct"] = abs(r["final_force"] - r["steady_force_theory"]) / r["steady_force_theory"] * 100
    out["position_control_force"] = position_control_contact(0.01, 1e5, 0.02)
    out["impedance_force"] = r["final_force"]
    out["pass"] = (
        out["fk_err"] < 1e-12
        and out["ur5_home_err"] < 1e-5
        and out["jacobian_err"] < 1e-6
        and out["ik_dls_pose_err"] < 1e-6
        and dls2["converged"]
        and out["quintic_bc_err"] < 1e-9
        and abs(out["trapezoid_time"] - 1.5) < 1e-12
        and out["collision_detected"]
        and out["impedance_force_err_pct"] < 1.0
    )
    return out
