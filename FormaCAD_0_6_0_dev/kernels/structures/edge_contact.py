"""Finite sliding frictional capsule edge-to-edge contact."""

from __future__ import annotations
import logging
import numpy as np
from scipy.optimize import root
from kernels.structures.schema import obj, items, indexed, vector, num, require
from kernels.structures.engine import plain

LOG = logging.getLogger(__name__)


def closest_segments(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> tuple:
    """Exact constrained closest-point problem over two finite segments."""
    u = b - a
    v = d - c
    w = a - c
    uu = u @ u
    vv = v @ v
    uv = u @ v
    require(min(uu, vv) > 1e-16, "Collapsed contact edge")
    candidates = [
        (0.0, float(np.clip(v @ w / vv, 0, 1))),
        (1.0, float(np.clip(v @ (b - c) / vv, 0, 1))),
        (float(np.clip(-u @ w / uu, 0, 1)), 0.0),
        (float(np.clip(u @ (d - a) / uu, 0, 1)), 1.0),
    ]
    den = uu * vv - uv * uv
    if den > 1e-12 * uu * vv:
        s = (uv * (v @ w) - vv * (u @ w)) / den
        t = (uu * (v @ w) - uv * (u @ w)) / den
        if 0 <= s <= 1 and 0 <= t <= 1:
            candidates.append((float(s), float(t)))
    s, t = min(candidates, key=lambda st: np.linalg.norm(w + st[0] * u - st[1] * v))
    p = a + s * u
    q = c + t * v
    return s, t, p, q


def frictional_edge_contact(
    project: dict, load_factors: list, normal_penalty: float, tangent_penalty: float, friction: float
) -> dict:
    """Deformable segment/capsule pair contact and regularized Coulomb friction.

    Each edge is attached to two deformable spring-supported nodes. Explicit
    nonincident pairs allow self-contact. Equal-opposite forces distribute by
    segment shape functions. Edge-contact radii are physical capsule radii,
    not arbitrary zero-thickness shell surfaces.
    """
    obj(project, ("nodes", "edges", "pairs"), ("nodes", "edges", "pairs"), "edge contact")
    nd = indexed(items(project["nodes"], "nodes", 300, 4), "node")
    ids = list(nd)
    ix = {k: i for i, k in enumerate(ids)}
    X = []
    K = []
    fixed = []
    F = []
    for n in nd.values():
        obj(n, ("id", "xyz", "spring", "fix", "force"), ("id", "xyz", "spring", "fix"), "edge node")
        X.append(vector(n["xyz"], 3, "xyz", -1e5, 1e5))
        K.append(vector(n["spring"], 3, "spring", 0, 1e15))
        f = n["fix"]
        require(isinstance(f, list) and len(f) == 3 and all(type(v) is bool for v in f), "Boolean fixity")
        fixed.append(f)
        F.append(vector(n.get("force", [0] * 3), 3, "force", -1e15, 1e15))
    X, K, fixed, F = map(np.asarray, (X, K, fixed, F))
    free = np.flatnonzero(~fixed.ravel())
    require(len(free) > 0 and np.all(K.ravel()[free] > 0), "Positive free spring stiffness")
    edges = {}
    for e in indexed(items(project["edges"], "edges", 1000, 2), "edge").values():
        obj(e, ("id", "nodes", "radius"), ("id", "nodes", "radius"), "edge")
        a = e["nodes"]
        require(len(a) == 2 and len(set(a)) == 2 and set(a) <= set(ix), "Edge connectivity")
        edges[e["id"]] = (np.array([ix[k] for k in a]), num(e["radius"], "capsule radius", 1e-8, 1e5))
    pairs = []
    seen = set()
    for pair in items(project["pairs"], "pairs", 1000, 1):
        require(
            isinstance(pair, list) and len(pair) == 2 and len(set(pair)) == 2 and set(pair) <= set(edges),
            "Edge pair",
        )
        key = tuple(sorted(pair))
        require(key not in seen, "Duplicate edge pair")
        seen.add(key)
        a, ra = edges[pair[0]]
        b, rb = edges[pair[1]]
        require(not set(a) & set(b), "Contact edges must be nonincident")
        pairs.append((pair, a, b, ra + rb))
    kn = num(normal_penalty, "normal penalty", 1, 1e15)
    kt = num(tangent_penalty, "tangent penalty", 1, 1e15)
    mu = num(friction, "friction", 0, 10)
    factors = vector(load_factors, len(items(load_factors, "load factors", 300, 1)), "factor", -1e6, 1e6)
    require(len(factors) * len(pairs) * len(free) <= 2_000_000, "Edge work budget")
    xold = X.copy()
    old = {}
    cumulative = 0.0
    history = []

    def contact(x: np.ndarray) -> tuple:
        N = np.zeros_like(x)
        rows = []
        current = {}
        loss = 0.0
        for k, (pair, a, b, radius) in enumerate(pairs):
            s, t, p, q = closest_segments(*x[a], *x[b])
            delta = p - q
            distance = np.linalg.norm(delta)
            gap = distance - radius
            if gap >= 0:
                continue
            require(distance > 1e-10, "Intersecting capsule axes: subdivide load path")
            normal = delta / distance
            magnitude = -kn * gap
            wa = np.array([1 - s, s])
            wb = np.array([1 - t, t])
            previous = old.get(k, np.zeros(3)).copy()
            previous -= normal * (normal @ previous)
            slip = wa @ (x[a] - xold[a]) - wb @ (x[b] - xold[b])
            slip -= normal * (normal @ slip)
            trial = previous - kt * slip
            tang = trial * min(1.0, mu * magnitude / max(np.linalg.norm(trial), 1e-30))
            loss += np.linalg.norm(tang) * np.linalg.norm(trial - tang) / kt
            f = magnitude * normal + tang
            N[a] += wa[:, None] * f
            N[b] -= wb[:, None] * f
            rows.append(
                {
                    "edges": pair,
                    "s": s,
                    "t": t,
                    "gap_m": gap,
                    "normal_force_N": magnitude,
                    "tangent_force_N": tang,
                    "contact_force_N": f,
                    "sliding": np.linalg.norm(trial) > mu * magnitude + 1e-8,
                }
            )
            current[k] = tang
        return N, rows, current, loss

    for factor in factors:
        scale = max(1.0, abs(factor) * np.linalg.norm(F.ravel()[free]))

        def residual(q: np.ndarray) -> tuple:
            x = xold.copy()
            x.ravel()[free] = q
            data = contact(x)
            R = K * (x - X) - factor * F - data[0]
            return x, R, data

        sol = root(
            lambda q: residual(q)[1].ravel()[free] / scale,
            xold.ravel()[free],
            method="hybr",
            options={"xtol": 1e-10},
        )
        x, R, data = residual(sol.x)
        err = np.linalg.norm(R.ravel()[free]) / scale
        require(err < 1e-7, "Edge contact equilibrium failed")
        N, rows, old, loss = data
        cumulative += loss
        xold = x
        history.append(
            {
                "factor": factor,
                "positions_m": x.copy(),
                "contacts": rows,
                "contact_nodal_forces_N": N,
                "force_balance_N": N.sum(axis=0),
                "relative_residual": err,
                "friction_dissipation_J": cumulative,
            }
        )
    LOG.info("Edge contact solved %s increments", len(history))
    return plain(
        {
            "nodes": ids,
            "history": history,
            "scope": "Explicit deformable capsule edge-pair contact, Coulomb return and nodal spring supports; no automatic all-surface discovery or shell thickness representation",
        }
    )
