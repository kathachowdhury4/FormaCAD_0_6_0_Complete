"""Robust bounded geometric diagnostics and planar mechanism kinematics."""

from __future__ import annotations
import math
import numpy as np
from .cad import build
from .core import require, number, integer, vector, digest


def assembly_clearance(parts, minimum_clearance_mm=0.1, volume_tol_mm3=1e-6, max_exact_pairs=5000):
    """Sweep-and-prune broadphase, exact B-rep narrowphase on nearby components."""
    require(isinstance(parts, list) and 2 <= len(parts) <= 1000, "Assembly part count")
    gap = number(minimum_clearance_mm, "clearance", 0, 1000)
    vtol = number(volume_tol_mm3, "volume tolerance", 1e-12, 1)
    budget = integer(max_exact_pairs, "exact query budget", 1, 20000)
    built = []
    ids = set()
    cache = {}
    for p in parts:
        key = p["id"]
        require(isinstance(key, str) and key and key not in ids, "Duplicate part ID")
        ids.add(key)
        doc = p["document"]
        sha = digest(doc)
        if sha not in cache:
            cache[sha] = build(doc["features"], doc.get("parameters"))[0]
        s = cache[sha]
        rot = np.array(vector(p.get("rotation_vector_deg", [0, 0, 0]), 3, "rotation vector", -360, 360))
        angle = float(np.linalg.norm(rot))
        if angle > 1e-12:
            s = s.rotate((0, 0, 0), tuple(rot / angle), angle)
        s = s.translate(vector(p.get("translation", [0, 0, 0]), 3, "translation"))
        b = s.BoundingBox()
        lo = np.array([b.xmin, b.ymin, b.zmin])
        hi = np.array([b.xmax, b.ymax, b.zmax])
        built.append((key, s, lo, hi))
    built.sort(key=lambda row: row[2][0])
    active = []
    findings = []
    count = 0
    minimum = None
    for key, s, l, h in built:
        active = [r for r in active if r[3][0] + gap + 1e-7 >= l[0]]
        for k, t, ll, hh in active:
            delta = np.maximum(np.maximum(l - hh, ll - h), 0)
            if np.linalg.norm(delta) > gap + 1e-7:
                continue
            count += 1
            require(count <= budget, "Assembly narrowphase budget exceeded")
            v = float(s.intersect(t).Volume())
            d = 0.0 if v > vtol else float(s.distance(t))
            minimum = d if minimum is None else min(minimum, d)
            # A positive-volume sliver below tolerance remains a review finding.
            if v > 0 or d <= gap + 1e-7:
                findings.append(
                    {
                        "a": k,
                        "b": key,
                        "distance_mm": d,
                        "overlap_mm3": v,
                        "status": "interference" if v > vtol else "review_near_contact",
                    }
                )
        active.append((key, s, l, h))
    return {
        "part_count": len(parts),
        "possible_pairs": len(parts) * (len(parts) - 1) // 2,
        "exact_pairs": count,
        "geometry_cache_size": len(cache),
        "findings": findings,
        "minimum_queried_distance_mm": minimum,
        "clearance_screen_pass": not findings,
        "scope": "static placed B-rep clearance screen; no motion or GD&T qualification",
        "release_authorized": False,
    }


def bezier_join(left, right, position_tol_mm=0.001, tangent_tol_deg=0.1, curvature_tol_per_mm=0.001):
    """Endpoint C0/C1/C2 and geometric G0/G1/G2 checks for two Bézier curves."""

    def controls(raw):
        require(isinstance(raw, list) and 4 <= len(raw) <= 20, "Bézier control count")
        return np.array([vector(p, 3, "control point") for p in raw])

    P = controls(left)
    Q = controls(right)
    pt = number(position_tol_mm, "position tolerance", 1e-9, 10)
    angle_tol = number(tangent_tol_deg, "tangent tolerance", 1e-7, 10)
    ktol = number(curvature_tol_per_mm, "curvature tolerance", 1e-9, 100)
    n = len(P) - 1
    m = len(Q) - 1
    d1 = n * (P[-1] - P[-2])
    d2 = m * (Q[1] - Q[0])
    dd1 = n * (n - 1) * (P[-1] - 2 * P[-2] + P[-3])
    dd2 = m * (m - 1) * (Q[2] - 2 * Q[1] + Q[0])
    v1 = np.linalg.norm(d1)
    v2 = np.linalg.norm(d2)
    require(min(v1, v2) > 1e-9, "Cusp at seam; tangent undefined")
    u1 = d1 / v1
    u2 = d2 / v2
    k1 = (dd1 - u1 * np.dot(dd1, u1)) / v1**2
    k2 = (dd2 - u2 * np.dot(dd2, u2)) / v2**2
    pos = float(np.linalg.norm(P[-1] - Q[0]))
    angle = math.degrees(math.atan2(np.linalg.norm(np.cross(u1, u2)), np.dot(u1, u2)))
    curv = float(np.linalg.norm(k1 - k2))
    g0 = pos <= pt
    g1 = g0 and angle <= angle_tol
    g2 = g1 and curv <= ktol
    return {
        "position_gap_mm": pos,
        "tangent_angle_deg": angle,
        "curvature_vector_gap_per_mm": curv,
        "G0": g0,
        "G1": g1,
        "G2": g2,
        "C1_derivative_gap_mm": float(np.linalg.norm(d1 - d2)),
        "C2_derivative_gap_mm": float(np.linalg.norm(dd1 - dd2)),
        "left_curvature_per_mm": k1,
        "right_curvature_per_mm": k2,
        "scope": "curve endpoint continuity only; not trimmed surface or styling qualification",
    }


def four_bar(ground_mm, crank_mm, coupler_mm, rocker_mm, input_angles_deg, branch="open"):
    """Planar 4R mechanism position analysis on a consistent analytical branch."""
    a = number(ground_mm, "ground", 0.001, 1e6)
    b = number(crank_mm, "crank", 0.001, 1e6)
    c = number(coupler_mm, "coupler", 0.001, 1e6)
    d = number(rocker_mm, "rocker", 0.001, 1e6)
    require(branch in ("open", "crossed"), "Assembly branch")
    sign = 1 if branch == "open" else -1
    require(isinstance(input_angles_deg, list) and 1 <= len(input_angles_deg) <= 10000, "Mechanism sample count")
    rows = []
    for theta in input_angles_deg:
        rad = math.radians(number(theta, "crank angle", -36000, 36000))
        P = np.array([b * math.cos(rad), b * math.sin(rad)])
        O = np.array([a, 0.0])
        v = O - P
        L = float(np.linalg.norm(v))
        if L < 1e-10 or L > c + d + 1e-9 or L < abs(c - d) - 1e-9:
            rows.append({"input_deg": theta, "status": "no_unique_closure"})
            continue
        x = (c * c - d * d + L * L) / (2 * L)
        h2 = c * c - x * x
        if h2 < -1e-7:
            rows.append({"input_deg": theta, "status": "no_unique_closure"})
            continue
        unit = v / L
        perp = np.array([-unit[1], unit[0]])
        Q = P + x * unit + sign * math.sqrt(max(0, h2)) * perp
        u = (Q - P) / c
        w = (Q - O) / d
        transmission = abs(float(u[0] * w[1] - u[1] * w[0]))
        rows.append(
            {
                "input_deg": theta,
                "status": "toggle_near_singularity" if transmission <= 1e-6 else "closed",
                "crank_tip_mm": P,
                "rocker_tip_mm": Q,
                "rocker_angle_deg": math.degrees(math.atan2(w[1], w[0])),
                "closure_residual_mm": max(abs(np.linalg.norm(Q - P) - c), abs(np.linalg.norm(Q - O) - d)),
                "transmission_sine": transmission,
            }
        )
    return {
        "positions": rows,
        "all_closed": all(r["status"] == "closed" for r in rows),
        "scope": "rigid planar four-bar positions; no contact, loading or continuous collision qualification",
    }


def plane_segments(points, distance_tol_mm=0.05, min_points=20, max_planes=10, trials=300, seed=0):
    """Deterministic RANSAC plane extraction and orthogonal least squares refinement."""
    require(isinstance(points, list) and 6 <= len(points) <= 20000, "Scan point count")
    X = np.array([vector(p, 3, "scan point") for p in points])
    tol = number(distance_tol_mm, "plane tolerance", 1e-7, 100)
    minimum = integer(min_points, "minimum segment", 3, len(X))
    limit = integer(max_planes, "maximum segments", 1, 50)
    trials = integer(trials, "trial count", 1, 1000)
    require(len(X) * limit * trials <= 150_000_000, "Segmentation budget")
    rng = np.random.default_rng(integer(seed, "seed", 0, 2**32 - 1))
    remaining = np.arange(len(X))
    rows = []
    for _ in range(limit):
        if len(remaining) < minimum:
            break
        Y = X[remaining]
        best = np.array([], dtype=int)
        for __ in range(trials):
            a, b, c = Y[rng.choice(len(Y), 3, replace=False)]
            n = np.cross(b - a, c - a)
            norm = np.linalg.norm(n)
            if norm < 1e-12:
                continue
            inside = np.flatnonzero(np.abs((Y - a) @ (n / norm)) <= tol)
            if len(inside) > len(best):
                best = inside
        if len(best) < minimum:
            break
        center = Y[best].mean(axis=0)
        _, sv, vh = np.linalg.svd(Y[best] - center, full_matrices=False)
        require(sv[1] > 1e-10, "Degenerate plane support")
        normal = vh[-1]
        if normal[np.argmax(np.abs(normal))] < 0:
            normal = -normal
        distance = np.abs((Y - center) @ normal)
        best = np.flatnonzero(distance <= tol)
        if len(best) < minimum:
            break
        rows.append(
            {
                "point_indices": remaining[best],
                "normal": normal,
                "point_mm": center,
                "rms_mm": float(np.sqrt(np.mean(distance[best] ** 2))),
                "max_mm": float(distance[best].max()),
            }
        )
        keep = np.ones(len(Y), dtype=bool)
        keep[best] = False
        remaining = remaining[keep]
    return {
        "planes": rows,
        "unassigned_indices": remaining,
        "scope": "planar scan segmentation only; no arbitrary freeform surface reconstruction",
    }
