"""Collision-aware layered optimization of supplied ideal A/C orientations."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, integer, vector
from .motion_maturity import _axis, quintic_timing
from .motion_depth import ac_machine_clearance


def collision_aware_ac(
    waypoints,
    tool_length_mm,
    axis_limits,
    axis_velocity,
    axis_acceleration,
    axis_jerk,
    components,
    obstacles,
    tcp_chord_tolerance_mm=0.05,
    clearance_mm=0,
    query_budget=30000,
):
    """Minimum rest-to-rest time among a finite graph of supplied orientations.

    Each edge must pass the ideal continuous capsule envelope and TCP chord
    deviation bound before being considered by dynamic programming. Endpoint
    tool-axis tolerance is enforced; no continuous machining-normal check.
    """
    require(isinstance(waypoints, list) and 2 <= len(waypoints) <= 100, "Waypoint count")
    L = number(tool_length_mm, "tool length", 0.01, 2000)
    chord_tol = number(tcp_chord_tolerance_mm, "chord tolerance", 1e-6, 100)
    budget = integer(query_budget, "collision queries", 1, 100000)
    gap = number(clearance_mm, "clearance", 0, 1000)
    require(isinstance(axis_limits, list) and len(axis_limits) == 2, "Machine limit shape")
    low, high = np.array([vector(r, 5, "axis limits") for r in axis_limits])
    require(np.all(high >= low), "Invalid axis range")
    vel = np.array(vector(axis_velocity, 5, "axis velocity", 1e-8, 1e6))
    acc = np.array(vector(axis_acceleration, 5, "axis acceleration", 1e-8, 1e8))
    jerk = np.array(vector(axis_jerk, 5, "axis jerk", 1e-8, 1e10))
    require(
        isinstance(components, list)
        and 1 <= len(components) <= 20
        and isinstance(obstacles, list)
        and 1 <= len(obstacles) <= 30,
        "Collision component/obstacle count",
    )
    per_edge_limit = 5_000_000 // (len(components) * len(obstacles))
    layers = []
    original = []
    for p in waypoints:
        tcp = np.array(vector(p["tcp"], 3, "TCP"))
        ref = np.array(vector(p["reference_axis"], 3, "reference axis", -1, 1))
        require(np.linalg.norm(ref) > 1e-10, "Zero reference axis")
        ref /= np.linalg.norm(ref)
        tolerance = number(p.get("axis_tolerance_deg", 0), "endpoint axis tolerance", 0, 90)
        require(
            isinstance(p["candidates_deg"], list) and 1 <= len(p["candidates_deg"]) <= 20, "Orientation candidate count"
        )
        poses = []
        indices = []
        for i, angles in enumerate(p["candidates_deg"]):
            a, c = vector(angles, 2, "A/C orientation", -1080, 1080)
            n = _axis(a, c)
            ang = math.degrees(math.atan2(np.linalg.norm(np.cross(n, ref)), n @ ref))
            q = np.r_[tcp + L * n, a, c]
            if ang <= tolerance + 1e-9 and np.all(q >= low) and np.all(q <= high):
                poses.append(q)
                indices.append(i)
        if not poses:
            return {
                "feasible": False,
                "reason": "no endpoint candidate within limits and orientation tolerance",
                "failed_waypoint": len(layers),
                "release_authorized": False,
            }
        layers.append(poses)
        original.append(indices)
    require(sum(len(a) * len(b) for a, b in zip(layers, layers[1:])) <= 20000, "Edge count budget")
    states = np.zeros(len(layers[0]))
    parents = []
    checks = []
    queries = 0
    rejected = 0
    for i, (P, Q) in enumerate(zip(layers, layers[1:])):
        next_cost = np.full(len(Q), np.inf)
        parent = np.full(len(Q), -1)
        bounds = {}
        for a, p in enumerate(P):
            if not np.isfinite(states[a]):
                continue
            for b, q in enumerate(Q):
                D = abs(q - p)
                bound = L * math.radians(D[3] + D[4]) ** 2 / 8
                if bound > chord_tol:
                    rejected += 1
                    continue
                if queries >= budget:
                    return {
                        "feasible": False,
                        "reason": "global collision query budget exhausted",
                        "queries": queries,
                        "release_authorized": False,
                    }
                screen = ac_machine_clearance(
                    [p.tolist(), q.tolist()],
                    L,
                    components,
                    obstacles,
                    gap,
                    query_budget=min(budget - queries, per_edge_limit),
                )
                queries += screen["queries"]
                if not screen["screen_pass"]:
                    rejected += 1
                    continue
                T = max(
                    1e-9,
                    float(np.max(1.875 * D / vel)),
                    float(np.max(np.sqrt(10 / math.sqrt(3) * D / acc))),
                    float(np.max(np.cbrt(60 * D / jerk))),
                )
                cost = states[a] + T
                if cost < next_cost[b]:
                    next_cost[b] = cost
                    parent[b] = a
                    bounds[(a, b)] = bound
        if not np.any(np.isfinite(next_cost)):
            return {
                "feasible": False,
                "reason": "no collision-screened continuation",
                "failed_waypoint": i + 1,
                "queries": queries,
                "rejected_edges": rejected,
                "release_authorized": False,
            }
        states = next_cost
        parents.append(parent)
        checks.append(bounds)
    selection = [int(np.argmin(states))]
    for p in reversed(parents):
        selection.append(int(p[selection[-1]]))
    selection.reverse()
    poses = [layer[k].tolist() for layer, k in zip(layers, selection)]
    return {
        "feasible": True,
        "poses": poses,
        "candidate_indices": [original[i][k] for i, k in enumerate(selection)],
        "tcp_chord_bounds_mm": [checks[i][(selection[i], selection[i + 1])] for i in range(len(checks))],
        "timing": quintic_timing(poses, axis_velocity, axis_acceleration, axis_jerk),
        "queries": queries,
        "rejected_edges": rejected,
        "scope": "optimal among supplied ideal A/C pose graph and conservative capsule/box screen; no full-machine geometry, continuous cutting-normal constraints or controller qualification",
        "release_authorized": False,
    }
