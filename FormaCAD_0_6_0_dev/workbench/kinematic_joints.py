"""Rigid-body joint trees with passive-joint loop closure and range enforcement."""

from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from .core import require, number, vector


def _frame(raw):
    T = np.eye(4)
    T[:3, 3] = vector(raw.get("translation_mm", [0, 0, 0]), 3, "frame translation")
    T[:3, :3] = Rotation.from_rotvec(
        np.radians(vector(raw.get("rotation_vector_deg", [0, 0, 0]), 3, "frame rotvec", -360, 360))
    ).as_matrix()
    return T


def joint_motion(joints, closure_constraints, driver_history, position_tolerance_mm=0.001, angle_tolerance_deg=0.01):
    """Tree transformations plus six-component frame closure constraints.

    Joint coordinate is degrees for revolute and mm for prismatic. Each joint
    composes parent frame * local motion * inverse(child joint frame).
    Passive joints are solved locally within bounds at each driven position.
    """
    require(isinstance(joints, list) and 1 <= len(joints) <= 30, "Joint count")
    require(isinstance(closure_constraints, list) and len(closure_constraints) <= 30, "Loop constraint count")
    require(isinstance(driver_history, list) and 1 <= len(driver_history) <= 300, "Driver history count")
    pt = number(position_tolerance_mm, "position tolerance", 1e-7, 10)
    at = np.radians(number(angle_tolerance_deg, "angle tolerance", 1e-6, 10))
    known = {"ground"}
    all_ids = set()
    prepared = []
    passive = []
    driven = []
    init = []
    lower = []
    upper = []
    for row in joints:
        name = row["id"]
        child = row["child"]
        parent = row["parent"]
        kind = row["kind"]
        require(isinstance(name, str) and name and name not in all_ids, "Duplicate joint ID")
        require(
            isinstance(child, str) and child and child not in known and parent in known,
            "Joint tree must be parent-before-child",
        )
        require(kind in ("fixed", "revolute", "prismatic"), "Joint kind")
        all_ids.add(name)
        known.add(child)
        axis = np.array(vector(row.get("axis", [0, 0, 1]), 3, "joint axis", -1, 1))
        require(np.linalg.norm(axis) > 1e-10, "Zero joint axis")
        axis /= np.linalg.norm(axis)
        a = _frame(row.get("parent_frame", {}))
        b = np.linalg.inv(_frame(row.get("child_frame", {})))
        if kind != "fixed":
            lo, hi = vector(row["limits"], 2, "joint limits", -1e5, 1e5)
            require(lo < hi, "Invalid joint range")
            initial = number(row.get("initial", 0), "initial coordinate", lo, hi)
            if row.get("passive", False):
                passive.append(name)
                init.append(initial)
                lower.append(lo)
                upper.append(hi)
            else:
                driven.append(name)
        else:
            lo = hi = 0
        prepared.append((name, parent, child, kind, axis, a, b, lo, hi))
    require(not passive or closure_constraints, "Passive joints require closure constraints")
    closures = []
    for c in closure_constraints:
        require(c["a"] in known and c["b"] in known and c["a"] != c["b"], "Closure body IDs")
        kind = c.get("kind", "frame")
        require(kind in ("frame", "point", "axis"), "Closure type")
        closures.append((c["a"], c["b"], _frame(c.get("frame_a", {})), _frame(c.get("frame_b", {})), kind))
    bounds = {name: (lo, hi) for name, _, _, _, _, _, _, lo, hi in prepared}

    def poses(values):
        out = {"ground": np.eye(4)}
        for name, parent, child, kind, axis, A, B, _, _ in prepared:
            M = np.eye(4)
            if kind == "revolute":
                M[:3, :3] = Rotation.from_rotvec(axis * np.radians(values[name])).as_matrix()
            if kind == "prismatic":
                M[:3, 3] = axis * values[name]
            out[child] = out[parent] @ A @ M @ B
        return out

    results = []
    x = np.array(init)
    for command in driver_history:
        require(isinstance(command, dict) and set(command) == set(driven), "Driver command IDs")
        base = {k: number(v, "driven coordinate", *bounds[k]) for k, v in command.items()}

        def evaluate(q):
            vals = {**base, **dict(zip(passive, q))}
            out = poses(vals)
            r = []
            physical = []
            for a, b, A, B, kind in closures:
                T = out[a] @ A
                S = out[b] @ B
                d = S[:3, 3] - T[:3, 3]
                if kind == "axis":
                    v = T[:3, 2]
                    w = S[:3, 2]
                    angle = float(np.arctan2(np.linalg.norm(np.cross(v, w)), v @ w))
                    # Aligned directions, no free twist restriction.
                    r.extend((w - v) / at)
                    physical.append({"position_error_mm": None, "angle_error_deg": np.degrees(angle)})
                else:
                    r.extend(d / pt)
                    rot = Rotation.from_matrix(T[:3, :3].T @ S[:3, :3]).as_rotvec()
                    if kind == "frame":
                        r.extend(rot / at)
                    physical.append(
                        {
                            "position_error_mm": float(np.linalg.norm(d)),
                            "angle_error_deg": float(np.degrees(np.linalg.norm(rot))) if kind == "frame" else None,
                        }
                    )
            return np.array(r), out, physical, vals

        if passive:
            fit = least_squares(
                lambda q: evaluate(q)[0], x, bounds=(lower, upper), max_nfev=300, xtol=1e-11, ftol=1e-11, gtol=1e-11
            )
            q = fit.x
            sv = np.linalg.svd(fit.jac, compute_uv=False)
            rank = int(np.sum(sv > max(1e-8, sv[0] * 1e-8))) if len(sv) else 0
        else:
            q = x
            rank = 0
        _, out, errors, values = evaluate(q)
        ok = all(
            (e["position_error_mm"] is None or e["position_error_mm"] <= pt)
            and (e["angle_error_deg"] is None or e["angle_error_deg"] <= np.degrees(at))
            for e in errors
        )
        results.append(
            {
                "joint_coordinates": values,
                "body_frames": out,
                "closure_errors": errors,
                "closure_pass": ok,
                "passive_jacobian_rank": rank,
                "remaining_passive_dof": len(passive) - rank,
            }
        )
        if ok:
            x = q
    return {
        "positions": results,
        "all_closures_pass": all(r["closure_pass"] for r in results),
        "scope": "rigid kinematic joint tree and local passive-loop closure at discrete poses; no dynamics, contact or swept collision checks",
        "release_authorized": False,
    }
