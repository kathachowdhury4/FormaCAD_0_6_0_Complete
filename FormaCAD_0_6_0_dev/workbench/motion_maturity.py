"""Offline multi-axis motion planning with conservative interpolation bounds."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, vector
from .cam_engineering import rotary_envelope


def quintic_timing(positions, axis_velocity, axis_acceleration, axis_jerk, minimum_duration_s=0.0):
    """Rest-to-rest quintic synchronization; zero endpoint velocity and acceleration.

    Mixed axis units remain separate (linear mm and rotary degrees). The
    result never represents a controller-specific blending implementation.
    """
    require(isinstance(positions, list) and 2 <= len(positions) <= 10000, "Pose count")
    n = len(positions[0])
    require(1 <= n <= 6, "Axis dimension")
    P = np.array([vector(p, n, "axis pose") for p in positions])
    v = np.array(vector(axis_velocity, n, "axis velocity", 1e-8, 1e6))
    a = np.array(vector(axis_acceleration, n, "axis acceleration", 1e-8, 1e8))
    j = np.array(vector(axis_jerk, n, "axis jerk", 1e-8, 1e10))
    floor = number(minimum_duration_s, "minimum segment duration", 0, 1e5)
    segments = []
    total = 0
    for i, delta in enumerate(np.diff(P, axis=0)):
        D = np.abs(delta)
        T = max(
            floor,
            1e-9,
            float(np.max(1.875 * D / v)),
            float(np.max(np.sqrt((10 / math.sqrt(3)) * D / a))),
            float(np.max(np.cbrt(60 * D / j))),
        )
        total += T
        segments.append(
            {
                "segment": i,
                "duration_s": T,
                "peak_axis_velocity": 1.875 * D / T,
                "peak_axis_acceleration": (10 / math.sqrt(3)) * D / T**2,
                "peak_axis_jerk": 60 * D / T**3,
            }
        )
    return {
        "segments": segments,
        "cycle_time_s": total,
        "qualified_for_machine": False,
        "scope": "ideal rest-to-rest quintic axis interpolation; discontinuous jerk at junctions, no controller blending",
    }


def _axis(a, c):
    a, c = math.radians(a), math.radians(c)
    return np.array([math.sin(a) * math.sin(c), -math.sin(a) * math.cos(c), math.cos(a)])


def continuous_ac(
    points,
    tool_length_mm,
    limits,
    axis_velocity,
    axis_acceleration,
    axis_jerk,
    tcp_error_mm=0.05,
    initial_angles=(0, 0),
    components=None,
    obstacles=None,
):
    """Global dynamic programming over A/C inverse branches and windings.

    The ideal machine has intersecting rotary axes with fixed tool length.
    A conservative second-derivative bound controls TCP chord deviation
    during axis-linear interpolation. Stops at every sample; no NC export.
    """
    require(isinstance(points, list) and 2 <= len(points) <= 2000, "Pose count")
    L = number(tool_length_mm, "tool length", 0.01, 2000)
    tol = number(tcp_error_mm, "TCP chord tolerance", 1e-5, 100)
    al, ah = vector(limits["A"], 2, "A limits", -180, 180)
    cl, ch = vector(limits["C"], 2, "C limits", -1080, 1080)
    require(al <= ah and cl <= ch, "Rotary ranges")
    xyz = np.asarray(limits["xyz"], dtype=float)
    require(xyz.shape == (2, 3), "XYZ limits shape")
    xyz = np.array([vector(row, 3, "XYZ bounds") for row in limits["xyz"]])
    require(np.all(xyz[0] <= xyz[1]), "XYZ limits")
    vel = np.array(vector(axis_velocity, 5, "axis velocity", 1e-8, 1e6))
    acc = np.array(vector(axis_acceleration, 5, "axis acceleration", 1e-8, 1e8))
    jerk = np.array(vector(axis_jerk, 5, "axis jerk", 1e-8, 1e10))
    initial = np.array(vector(initial_angles, 2, "initial angles", -1080, 1080))
    candidates = []
    singular = []
    for i, p in enumerate(points):
        tcp = np.array(vector(p["tcp"], 3, "TCP"))
        n = np.array(vector(p["axis"], 3, "tool axis", -1, 1))
        norm = np.linalg.norm(n)
        require(norm > 1e-9, "Zero tool axis")
        n /= norm
        aa = math.degrees(math.acos(float(np.clip(n[2], -1, 1))))
        if abs(math.sin(math.radians(aa))) < 1e-7:
            # C is unobservable at a pole; use explicit fixed index and
            # identify the singularity rather than silently switching branches.
            cc = float(initial[1])
            singular.append(i)
        else:
            cc = math.degrees(math.atan2(n[0], -n[1]))
        pos = tcp + L * n
        choices = []
        if np.all(pos >= xyz[0]) and np.all(pos <= xyz[1]):
            for a, c in ((aa, cc), (-aa, cc + 180)):
                for k in range(-4, 5):
                    w = c + 360 * k
                    if al <= a <= ah and cl <= w <= ch and np.linalg.norm(_axis(a, w) - n) < 1e-6:
                        q = np.r_[pos, a, w]
                        if not any(np.linalg.norm(q - r) < 1e-9 for r in choices):
                            choices.append(q)
        if not choices:
            return {
                "feasible": False,
                "failed_point": i,
                "reason": "no axis-limited inverse solution",
                "qualified_for_machine": False,
            }
        candidates.append(np.array(choices))
    costs = np.linalg.norm((candidates[0][:, 3:] - initial) / vel[3:], axis=1) * 1e-6
    parents = []
    bounds = []
    for i in range(1, len(candidates)):
        P = candidates[i - 1]
        Q = candidates[i]
        D = np.abs(Q[None, :, :] - P[:, None, :])
        T = np.maximum.reduce(
            [
                np.max(1.875 * D / vel, axis=2),
                np.max(np.sqrt((10 / math.sqrt(3)) * D / acc), axis=2),
                np.max(np.cbrt(60 * D / jerk), axis=2),
            ]
        )
        chord = L * np.radians(D[:, :, 3] + D[:, :, 4]) ** 2 / 8
        score = costs[:, None] + np.maximum(T, 1e-9)
        score[chord > tol] = np.inf
        prev = np.argmin(score, axis=0)
        costs = score[prev, np.arange(len(Q))]
        if not np.any(np.isfinite(costs)):
            return {
                "feasible": False,
                "failed_point": i,
                "reason": "no continuous branch satisfies TCP chord-error bound; subdivide/replan",
                "qualified_for_machine": False,
            }
        parents.append(prev)
        bounds.append(chord)
    idx = [int(np.argmin(costs))]
    for parent in reversed(parents):
        idx.append(int(parent[idx[-1]]))
    idx.reverse()
    poses = [candidates[i][k] for i, k in enumerate(idx)]
    errors = [float(b[idx[i], idx[i + 1]]) for i, b in enumerate(bounds)]
    timing = quintic_timing([p.tolist() for p in poses], axis_velocity, axis_acceleration, axis_jerk)
    collision = None
    if components is not None or obstacles is not None:
        require(bool(components) and bool(obstacles), "Both components and obstacles required for collision screen")
        collision = rotary_envelope([p.tolist() for p in poses], components, obstacles)
    return {
        "poses": poses,
        "tcp_chord_error_bounds_mm": errors,
        "max_tcp_chord_error_bound_mm": max(errors),
        "singular_waypoints": singular,
        "timing": timing,
        "collision_screen": collision,
        "feasible": not singular and (collision is None or collision["screen_pass"]),
        "qualified_for_machine": False,
        "scope": "global inverse branch selection on ideal intersecting A/C head; near poles flagged, no real-machine calibration or controller qualification",
    }


def robot_ik(dh, targets, initial_deg=None, max_position_error_mm=0.01, max_angle_error_deg=0.1):
    """Serial revolute DH-chain pose solving with bounded joint limits."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    require(isinstance(dh, list) and 2 <= len(dh) <= 8, "Robot link count")
    require(isinstance(targets, list) and 1 <= len(targets) <= 100, "Robot target count")
    a = []
    d = []
    alpha = []
    offset = []
    lower = []
    upper = []
    for q in dh:
        a.append(number(q["a_mm"], "DH a"))
        d.append(number(q["d_mm"], "DH d"))
        alpha.append(math.radians(number(q["alpha_deg"], "DH alpha", -360, 360)))
        offset.append(math.radians(number(q.get("offset_deg", 0), "DH offset", -360, 360)))
        lo, hi = vector(q["limits_deg"], 2, "joint limits", -720, 720)
        require(lo < hi, "Joint range")
        lower.append(math.radians(lo))
        upper.append(math.radians(hi))
    lower = np.array(lower)
    upper = np.array(upper)
    q = np.radians(vector(initial_deg or [0] * len(dh), len(dh), "initial joint angles", -720, 720))
    require(np.all(lower <= q) and np.all(q <= upper), "Initial joint outside limits")
    pt = number(max_position_error_mm, "position tolerance", 1e-6, 10)
    at = math.radians(number(max_angle_error_deg, "angle tolerance", 1e-6, 10))

    def fk(q):
        T = np.eye(4)
        for t, ai, di, al, off in zip(q, a, d, alpha, offset):
            t += off
            c, s = math.cos(t), math.sin(t)
            ca, sa = math.cos(al), math.sin(al)
            T = T @ np.array(
                [[c, -s * ca, s * sa, ai * c], [s, c * ca, -c * sa, ai * s], [0, sa, ca, di], [0, 0, 0, 1]]
            )
        return T

    rows = []
    for target in targets:
        p = np.array(vector(target["position_mm"], 3, "target position"))
        R = Rotation.from_rotvec(
            np.radians(vector(target["rotation_vector_deg"], 3, "target orientation", -360, 360))
        ).as_matrix()

        def residual(x):
            T = fk(x)
            return np.r_[(T[:3, 3] - p) / pt, Rotation.from_matrix(R.T @ T[:3, :3]).as_rotvec() / at]

        fit = least_squares(residual, q, bounds=(lower, upper), max_nfev=250)
        T = fk(fit.x)
        position = float(np.linalg.norm(T[:3, 3] - p))
        angle = float(np.linalg.norm(Rotation.from_matrix(R.T @ T[:3, :3]).as_rotvec()))
        rank = int(np.linalg.matrix_rank(fit.jac, tol=1e-6))
        ok = bool(position <= pt and angle <= at)
        rows.append(
            {
                "joint_angles_deg": np.degrees(fit.x),
                "position_error_mm": position,
                "angle_error_deg": math.degrees(angle),
                "jacobian_rank": rank,
                "pose_converged": ok,
            }
        )
        if ok:
            q = fit.x
    return {
        "targets": rows,
        "all_pose_targets_converged": all(r["pose_converged"] for r in rows),
        "qualified_for_machine": False,
        "scope": "local serial-chain pose IK only; no continuous motion, collision or dynamic qualification",
    }
