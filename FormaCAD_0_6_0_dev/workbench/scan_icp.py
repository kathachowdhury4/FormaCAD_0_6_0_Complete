"""Robust local point-to-plane scan registration with observability checks."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .core import require, number, integer, vector


def point_plane_icp(
    source_points, target_points, target_normals, max_distance_mm, huber_mm=0.1, iterations=40, tolerance_mm=1e-7
):
    require(6 <= len(source_points) <= 20000 and 6 <= len(target_points) <= 20000, "ICP point budget")
    p = np.array([vector(v, 3, "source") for v in source_points])
    q = np.array([vector(v, 3, "target") for v in target_points])
    n = np.array([vector(v, 3, "normal") for v in target_normals])
    require(n.shape == q.shape and min(np.linalg.norm(n, axis=1)) > 1e-12, "Target normal count or length")
    n /= np.linalg.norm(n, axis=1)[:, None]
    distance = number(max_distance_mm, "correspondence distance", 1e-8, 1e6)
    h = number(huber_mm, "Huber threshold", 1e-9, 1e6)
    tol = number(tolerance_mm, "tolerance", 1e-12, 1)
    count = integer(iterations, "iterations", 1, 200)
    tree = cKDTree(q)
    R = np.eye(3)
    t = np.zeros(3)
    history = []
    converged = False
    for _ in range(count):
        x = p @ R.T + t
        d, ix = tree.query(x)
        mask = d <= distance
        require(np.count_nonzero(mask) >= 6, "Insufficient ICP correspondences")
        a = x[mask]
        b = q[ix[mask]]
        norm = n[ix[mask]]
        center = a.mean(0)
        scale = max(np.linalg.norm(a - center, axis=1).max(), 1e-12)
        r = np.sum((a - b) * norm, axis=1)
        J = np.column_stack((np.cross((a - center) / scale, norm), norm))
        weights = np.sqrt(np.minimum(1, h / np.maximum(abs(r), 1e-30)))
        fit, _, rank, s = np.linalg.lstsq(J * weights[:, None], -r * weights, rcond=1e-10)
        require(rank == 6 and s[-1] > s[0] * 1e-8, "Unobservable scan pose")

        def cost(r):
            z = abs(r)
            return np.sum(np.where(z <= h, 0.5 * z * z, h * (z - 0.5 * h)))

        accepted = False
        for alpha in 2.0 ** (-np.arange(12)):
            rot = Rotation.from_rotvec(alpha * fit[:3] / scale).as_matrix()
            shift = center - rot @ center + alpha * fit[3:]
            new = a @ rot.T + shift
            rr = np.sum((new - b) * norm, axis=1)
            if cost(rr) <= cost(r) + 1e-20:
                R = rot @ R
                t = rot @ t + shift
                accepted = True
                break
        history.append(float(np.sqrt(np.mean(r * r))))
        if not accepted:
            break
        if np.linalg.norm(alpha * fit) <= tol:
            converged = True
            break
    x = p @ R.T + t
    d, ix = tree.query(x)
    mask = d <= distance
    r = np.sum((x[mask] - q[ix[mask]]) * n[ix[mask]], axis=1)
    return {
        "rotation": R,
        "translation_mm": t,
        "converged": converged,
        "matched_points": int(mask.sum()),
        "point_plane_rms_mm": float(np.sqrt(np.mean(r * r))) if len(r) else None,
        "point_distance_rms_mm": float(np.sqrt(np.mean(d[mask] ** 2))) if len(r) else None,
        "iteration_rms_mm": history,
        "scope": "local robust rigid registration with supplied normals; no global initialization or metrological certification",
        "release_authorized": False,
    }
