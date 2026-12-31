"""Probing routines, datum alignment with uncertainty, deviation maps and position tolerance."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, integer, vector, InputError


def probing_cycle(
    kind, nominal, ball_radius_mm, approach_mm=5, overtravel_mm=3, safe_z_mm=50, feed_mm_min=100, obstacles=()
):
    """Touch paths (approach, touch direction, retract) with ball offset; checks for obstacle boxes."""
    from .motion_depth import segment_box_distance

    r = number(ball_radius_mm, "ball radius", 0.05, 20)
    ap = number(approach_mm, "approach", 0.1, 200)
    ot = number(overtravel_mm, "overtravel", 0.1, 100)
    sz = number(safe_z_mm, "safe height", -1e4, 1e4)
    T = []
    add = lambda p, n: T.append(
        (np.array(p, float), np.array(n, float) / np.linalg.norm(n))
    )  # surface point, outward normal of the material
    if kind in ("bore", "boss"):
        x, y, z = vector(nominal["center"], 3, "centre")
        R = number(nominal["diameter_mm"], "diameter", 0.1, 1e4) / 2
        m = integer(nominal.get("points", 4), "points", 3, 64)
        require(kind == "boss" or R > r + 0.1, "Ball does not fit the bore")
        ap = min(ap, (R - r) * 0.8) if kind == "bore" else ap
        for k in range(m):
            a = 2 * math.pi * k / m
            d = np.array([math.cos(a), math.sin(a), 0])
            add([x + R * d[0], y + R * d[1], z], -d if kind == "bore" else d)
    elif kind in ("web", "slot"):
        c = np.array(vector(nominal["center"], 3, "centre"))
        u = np.array(vector(nominal["direction"], 3, "direction", -1, 1))
        u /= np.linalg.norm(u)
        w = number(nominal["width_mm"], "width", 0.1, 1e4) / 2
        require(kind == "web" or w > r + 0.1, "Ball does not fit the slot")
        ap = min(ap, (w - r) * 0.8) if kind == "slot" else ap
        for s in (1, -1):
            add(c + s * w * u, s * u if kind == "web" else -s * u)
    elif kind == "plane":
        for p in nominal["points"]:
            add(vector(p, 3, "point"), vector(nominal["normal"], 3, "normal", -1, 1))
    else:
        raise InputError("Unknown probing cycle")
    M = []
    boxes = [(np.array(vector(b[0], 3, "box")), np.array(vector(b[1], 3, "box"))) for b in obstacles]
    hit = []
    for i, (p, n) in enumerate(T):
        c = p + r * n
        a = c + ap * n
        top = [a[0], a[1], sz]
        require(sz >= a[2], "Safe height is below the approach point")
        seq = [("rapid", top), ("rapid", a), ("probe", c - ot * n), ("rapid", a), ("rapid", top)]
        M.append({"touch": i, "surface_point": p, "direction": -n, "expected_ball_center": c, "moves": seq})
        for q, s in ((top, a), (a, c)):
            for j, (lo, hi) in enumerate(boxes):
                if segment_box_distance(q, s, lo, hi) < r:
                    hit.append({"touch": i, "obstacle": j})
    text = ["(OFFLINE PROBING PROGRAM - NOT MACHINE QUALIFIED)", "G21 G90 G94 G40"]
    for m in M:
        for k, q in m["moves"]:
            text.append(
                ("G31 " if k == "probe" else "G0 ")
                + " ".join(f"{a}{v:.3f}" for a, v in zip("XYZ", q))
                + (f" F{feed_mm_min:g}" if k == "probe" else "")
            )
        text.append(f"#{100 + m['touch'] * 3}=#5061 #{101 + m['touch'] * 3}=#5062 #{102 + m['touch'] * 3}=#5063")
    return {
        "touches": M,
        "obstacle_contacts": hit,
        "program": "\n".join(text + ["M30"]) + "\n" if not hit else None,
        "qualified_for_machine": False,
    }


def evaluate_probing(kind, ball_centers, directions, ball_radius_mm, uncertainty_mm=0):
    """Feature from measured ball centres; radius compensation along the touch direction, with uncertainty."""
    ball_radius_mm = number(ball_radius_mm, "ball radius", 0.05, 20)
    P = np.array([vector(p, 3, "ball centre") for p in ball_centers])
    d = np.array([vector(q, 3, "direction", -1, 1) for q in directions])
    d /= np.linalg.norm(d, axis=1)[:, None]
    S = P + ball_radius_mm * d
    u = number(uncertainty_mm, "uncertainty", 0, 10)
    if kind in ("bore", "boss"):
        require(len(P) >= 3, "Three touches needed")
        A = np.column_stack([2 * P[:, :2], np.ones(len(P))])
        x = np.linalg.lstsq(A, (P[:, :2] ** 2).sum(1), rcond=None)[0]
        c = x[:2]
        R = np.linalg.norm(P[:, :2] - c, axis=1).mean()
        for _ in range(30):
            v = P[:, :2] - c
            q = np.linalg.norm(v, axis=1)
            J = np.column_stack([-v / q[:, None], -np.ones(len(P))])
            s = np.linalg.lstsq(J, -(q - R), rcond=None)[0]
            c = c + s[:2]
            R += s[2]
            if np.max(np.abs(s)) < 1e-13:
                break
        cov = np.linalg.inv(J.T @ J) * u * u
        e = np.linalg.norm(P[:, :2] - c, axis=1) - R
        D = 2 * (R + (ball_radius_mm if kind == "bore" else -ball_radius_mm))
        return {
            "center": [c[0], c[1], float(P[:, 2].mean())],
            "diameter_mm": D,
            "form_error_mm": float(np.ptp(e)),
            "center_covariance": cov[:2, :2],
            "diameter_uncertainty_k2_mm": float(4 * math.sqrt(cov[2, 2])),
        }
    if kind in ("web", "slot"):
        require(len(P) == 2, "Two touches needed")
        return {
            "center": S.mean(0),
            "width_mm": float(abs((S[0] - S[1]) @ d[0])),
            "width_uncertainty_k2_mm": 2 * math.sqrt(2) * u,
        }
    require(kind == "plane" and len(P) >= 3, "Unknown feature")
    c = S.mean(0)
    w = np.linalg.svd(S - c)[2][2]
    w = w * np.sign(-(w @ d.mean(0)) or 1)
    return {"point": c, "normal": w, "form_error_mm": float(np.ptp((S - c) @ w))}


def _datum(prim, sec, ter):
    """3-2-1 frame: primary plane, secondary line direction, tertiary point; rows are frame axes"""
    c = prim.mean(0)
    z = np.linalg.svd(prim - c)[2][2]
    s = sec - np.outer((sec - c) @ z, z)
    m = s.mean(0)
    x = np.linalg.svd(s - m)[2][0]
    x -= z * (x @ z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    o = np.linalg.solve(np.array([z, y, x]), [z @ c, y @ m, x @ ter.mean(0)])
    return np.array([x, y, z]), o


def align_datums(nominal, measured, uncertainty_mm, samples=2000, seed=0):
    """Machine-to-part transform from 3-2-1 datum points, with covariance by sampling and a condition check."""
    k = ("primary", "secondary", "tertiary")
    rd = lambda q: [np.array([vector(p, 3, "datum point") for p in q[a]]) for a in k]
    A, B = rd(nominal), rd(measured)
    require(
        all(a.shape == b.shape for a, b in zip(A, B)) and len(A[0]) >= 3 and len(A[1]) >= 2 and len(A[2]) >= 1,
        "3-2-1 points needed",
    )
    spread = np.linalg.svd(A[0] - A[0].mean(0), compute_uv=False)[1]
    require(spread > 1e-3 and np.ptp(A[1], axis=0).max() > 1e-3, "Datum points are nearly collinear or too close")
    u = number(uncertainty_mm, "uncertainty", 0, 10)
    n = integer(samples, "samples", 100, 20000)
    Ra, oa = _datum(*A)

    def tr(Q):
        R, o = _datum(*Q)
        # singular vectors have a free sign: take the orientation closest to the nominal frame
        best = min(
            ((np.diag(s) @ R) for s in ((1, 1, 1), (-1, -1, 1), (1, -1, -1), (-1, 1, -1))),
            key=lambda M: np.linalg.norm(M - Ra),
        )
        T = best.T @ Ra
        return T, o - T @ oa

    R, t = tr(B)
    rng = np.random.default_rng(seed)
    c = A[0].mean(0)
    V = []
    if u:
        for _ in range(n):
            Rs, ts = tr([q + rng.normal(0, u, q.shape) for q in B])
            D = Rs @ R.T
            V.append([*(Rs @ c + ts - R @ c - t), D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
    V = np.array(V) if V else np.zeros((2, 6))
    V[:, 3:] /= 2
    cov = np.cov(V.T)
    res = [float(np.abs((q - t) @ R - a).max()) for q, a in zip(B, A)]
    return {
        "rotation": R,
        "translation": t,
        "reference_point": c,
        "covariance_mm_rad": cov,
        "position_uncertainty_k2_mm": 2 * np.sqrt(np.diag(cov))[:3],
        "angle_uncertainty_k2_deg": np.degrees(2 * np.sqrt(np.diag(cov))[3:]),
        "largest_datum_residual_mm": dict(zip(k, res)),
        "scope": "least-squares datum planes; convention nominal to measured",
    }


def deviation_map(document, points, alignment=None, uncertainty_mm=0, tolerance_mm=0.1):
    """Signed distance of measured surface points to the named CAD faces, with conformance decision."""
    import cadquery as cq
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN
    from OCP.gp import gp_Pnt
    from .identity import named_build

    s = named_build(document)
    P = np.array([vector(p, 3, "point") for p in points])
    require(1 <= len(P) <= 5000, "Point count")
    u = np.full(len(P), number(uncertainty_mm, "uncertainty", 0, 10) * 2.0)
    tol = number(tolerance_mm, "tolerance", 1e-6, 100)
    if alignment:
        R, t = np.array(alignment["rotation"], float), np.array(alignment["translation"], float)
        P = (P - t) @ R
        C = np.array(alignment.get("covariance_mm_rad", np.zeros((6, 6))), float)
        q = P - np.array(alignment.get("reference_point", [0, 0, 0]))
        for i, (x, y, z) in enumerate(q):
            J = np.hstack([np.eye(3), np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])])
            u[i] = 2 * math.sqrt((u[i] / 2) ** 2 + np.linalg.eigvalsh(J @ C @ J.T)[-1])
    F = [(n, f.wrapped) for n, fs in s.names.items() for f in fs]
    out = []
    cl = BRepClass3d_SolidClassifier(s.shape.wrapped)
    for p, e in zip(P, u):
        v = cq.Vertex.makeVertex(*p).wrapped
        best = (math.inf, None, None)
        for n, f in F:
            d = BRepExtrema_DistShapeShape(v, f)
            if d.Value() < best[0]:
                q = d.PointOnShape2(1)
                best = (d.Value(), n, [q.X(), q.Y(), q.Z()])
        cl.Perform(gp_Pnt(*p), 1e-9)
        dev = -best[0] if cl.State() == TopAbs_IN else best[0]
        out.append(
            {
                "face": best[1],
                "nearest": best[2],
                "deviation_mm": dev,
                "uncertainty_k2_mm": e,
                "decision": "conforms"
                if abs(dev) + e <= tol
                else "does_not_conform"
                if abs(dev) - e > tol
                else "undecided",
            }
        )
    by = {}
    for r in out:
        by.setdefault(r["face"], []).append(r["deviation_mm"])
    return {
        "points": out,
        "faces": {
            k: {"count": len(v), "min_mm": min(v), "max_mm": max(v), "mean_mm": sum(v) / len(v)} for k, v in by.items()
        },
        "conforms": all(r["decision"] == "conforms" for r in out),
        "undecided": sum(r["decision"] == "undecided" for r in out),
        "scope": "decision rule with guard band equal to the expanded uncertainty (k=2)",
    }


def position_tolerance(
    nominal_xy,
    measured_axis,
    tolerance_mm,
    size_mm=None,
    size_limits=None,
    kind="hole",
    modifier=None,
    uncertainty_mm=0,
):
    """Position of a hole or pin axis inside its cylindrical zone, with maximum or least material bonus."""
    n = np.array(vector(nominal_xy, 2, "nominal"))
    t = number(tolerance_mm, "position tolerance", 0, 100)
    require(modifier in (None, "M", "L") and kind in ("hole", "pin"), "Modifier or feature")
    pts = [vector(p, 3, "axis point") for p in measured_axis]
    require(len(pts) >= 1, "Axis points")
    d = max(2 * math.dist(p[:2], n) for p in pts)
    bonus = 0.0
    size_ok = None
    if modifier or size_mm is not None:
        require(size_mm is not None and size_limits, "Size and size limits needed")
        lo, hi = vector(size_limits, 2, "size limits", 0, 1e5)
        size_ok = lo <= size_mm <= hi
        mmc, lmc = (lo, hi) if kind == "hole" else (hi, lo)
        if modifier and size_ok:
            bonus = abs(size_mm - (mmc if modifier == "M" else lmc))
    u = 2 * number(uncertainty_mm, "uncertainty", 0, 10) * 2
    z = t + bonus
    return {
        "position_error_diameter_mm": d,
        "zone_diameter_mm": z,
        "bonus_mm": bonus,
        "size_within_limits": size_ok,
        "decision": "does_not_conform" if size_ok is False or d - u > z else "conforms" if d + u <= z else "undecided",
        "virtual_condition_mm": None
        if not modifier
        else ((mmc - t) if kind == "hole" else (mmc + t))
        if modifier == "M"
        else ((lmc + t) if kind == "hole" else (lmc - t)),
    }
