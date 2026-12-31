"""Associative parameter links and deterministic orthogonal pipe routing."""

from __future__ import annotations
from copy import deepcopy
import heapq
import math
import numpy as np
from .core import require, number, integer, vector, digest
from .cad import parameter_values, build, properties
from .cam import box, intersects_segment_box
from .cad_engineering import pipe_route


def linked_assembly(parts, links):
    """Regenerate a directed graph of explicit scalar inter-part parameter links.

    Each link copies one scalar into a target parameter with affine conversion.
    A target's local definition is replaced only in the returned regenerated
    revision, never in the caller's original documents.
    """
    require(isinstance(parts, list) and 1 <= len(parts) <= 100, "Part count")
    require(isinstance(links, list) and len(links) <= 500, "Link count")
    table = {}
    incoming = {}
    outgoing = {}
    for part in parts:
        key = part["id"]
        require(isinstance(key, str) and key and key not in table, "Unique part ID required")
        table[key] = deepcopy(part["document"])
        incoming[key] = []
        outgoing[key] = set()
    targets = set()
    for link in links:
        src, dst = link["source_part"], link["target_part"]
        sp, tp = link["source_parameter"], link["target_parameter"]
        require(src in table and dst in table and src != dst, "Invalid inter-part link")
        require(isinstance(sp, str) and sp in table[src].get("parameters", {}), "Source parameter missing")
        require(isinstance(tp, str) and tp in table[dst].get("parameters", {}), "Target parameter missing")
        require((dst, tp) not in targets, "Multiple writers for one parameter")
        targets.add((dst, tp))
        scale = number(link.get("scale", 1), "link scale", -1e6, 1e6)
        offset = number(link.get("offset", 0), "link offset", -1e7, 1e7)
        incoming[dst].append((src, sp, tp, scale, offset))
        outgoing[src].add(dst)
    indegree = {k: len({r[0] for r in v}) for k, v in incoming.items()}
    queue = [k for k, v in indegree.items() if v == 0]
    heapq.heapify(queue)
    order = []
    evaluated = {}
    rows = []
    while queue:
        key = heapq.heappop(queue)
        order.append(key)
        document = table[key]
        for source, sp, tp, scale, offset in incoming[key]:
            document["parameters"][tp] = number(evaluated[source][sp] * scale + offset, "linked value")
        evaluated[key] = parameter_values(document.get("parameters"))
        solid, _ = build(document["features"], document.get("parameters"))
        rows.append(
            {
                "id": key,
                "document": document,
                "parameter_values": evaluated[key],
                "properties": properties(solid),
                "sha256": digest(document),
            }
        )
        for child in sorted(outgoing[key]):
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(queue, child)
    require(len(order) == len(table), "Cyclic inter-part dependencies")
    return {
        "parts": rows,
        "regeneration_order": order,
        "input_sha256": digest([parts, links]),
        "scope": "Explicit DAG scalar associations only; no automatic topology naming or assembly constraint propagation.",
        "release_authorized": False,
    }


def orthogonal_pipe_route(
    start, end, bounds, obstacles, grid_mm, outer_diameter_mm, wall_mm, bend_radius_mm, clearance_mm=0, max_nodes=50000
):
    """Obstacle-aware A* routing on a 3D orthogonal lattice.

    Obstacle inflation includes the bend setback and pipe radius. This is a
    deliberately conservative envelope for every rounded corner; no fittings
    catalogue or pressure-code qualification is implied.
    """
    a = np.array(vector(start, 3, "start"))
    b = np.array(vector(end, 3, "end"))
    low, high = map(np.array, box(bounds, "routing bounds"))
    step = number(grid_mm, "grid pitch", 0.01, 1e5)
    diameter = number(outer_diameter_mm, "diameter", 0.01, 1e4)
    radius = number(bend_radius_mm, "bend radius", diameter / 2 + 1e-6, 1e5)
    clearance = number(clearance_mm, "clearance", 0, 1e4)
    require(step > 2 * radius + 1e-6, "Grid pitch must exceed two bend setbacks")
    budget = integer(max_nodes, "search budget", 1, 200000)
    require(isinstance(obstacles, list) and len(obstacles) <= 100, "Obstacle count")
    pad = diameter / 2 + clearance + radius
    blocked = []
    for raw in obstacles:
        lo, hi = map(np.array, box(raw, "obstacle"))
        blocked.append((lo - pad, hi + pad))
    # Keep all rounded centerlines and outer walls inside route bounds.
    inner_low = low + pad
    inner_high = high - pad
    require(np.all(inner_low <= inner_high), "Routing box too small")
    require(
        np.all(a >= inner_low) and np.all(a <= inner_high) and np.all(b >= inner_low) and np.all(b <= inner_high),
        "Endpoints outside safe routing bounds",
    )
    ijk = np.rint((b - a) / step).astype(int)
    require(np.linalg.norm(a + step * ijk - b) < 1e-7, "Endpoints must share the declared lattice")
    source = (0, 0, 0)
    target = tuple(map(int, ijk))

    def xyz(p):
        return a + step * np.array(p)

    def allowed(p):
        q = xyz(p)
        return (
            np.all(q >= inner_low)
            and np.all(q <= inner_high)
            and not any(np.all(q >= lo) and np.all(q <= hi) for lo, hi in blocked)
        )

    require(allowed(source) and allowed(target) and source != target, "Endpoints blocked or identical")

    def heuristic(p):
        return sum(abs(x - y) for x, y in zip(p, target))

    # Direction is part of the state: favor fewer bends without altering the
    # feasibility screen. Orthogonal grid cells make all segments exact.
    dirs = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    initial = (source, -1)
    cost = {initial: 0.0}
    parent = {}
    queue = [(heuristic(source), 0.0, initial)]
    visited = 0
    final = None
    while queue and visited < budget:
        _, g, state = heapq.heappop(queue)
        if g != cost[state]:
            continue
        p, last = state
        visited += 1
        if p == target:
            final = state
            break
        for k, d in enumerate(dirs):
            if last >= 0 and k == (last ^ 1):
                continue
            q = tuple(x + y for x, y in zip(p, d))
            if not allowed(q):
                continue
            if any(intersects_segment_box(xyz(p), xyz(q), obstacle) for obstacle in blocked):
                continue
            new = (q, k)
            ng = g + 1 + (0.25 if last >= 0 and last != k else 0)
            if ng < cost.get(new, math.inf):
                cost[new] = ng
                parent[new] = state
                heapq.heappush(queue, (ng + heuristic(q), ng, new))
    if final is None:
        return {
            "feasible": False,
            "searched_states": visited,
            "reason": "search_exhausted_or_no_grid_route",
            "release_authorized": False,
        }
    path = [final[0]]
    while final != initial:
        final = parent[final]
        path.append(final[0])
    path.reverse()
    compressed = [path[0]]
    for i in range(1, len(path) - 1):
        if tuple(np.array(path[i]) - path[i - 1]) != tuple(np.array(path[i + 1]) - path[i]):
            compressed.append(path[i])
    compressed.append(path[-1])
    require(len(compressed) <= 100, "Route exceeds pipe fitting budget")
    points = [xyz(p).tolist() for p in compressed]
    result = pipe_route(points, diameter, wall_mm, radius)
    return {
        "feasible": True,
        "waypoints_mm": points,
        "searched_states": visited,
        "inflation_mm": pad,
        "pipe": result,
        "release_authorized": False,
        "scope": "Conservative fixed-grid route with exact circular elbow sweep; no pressure or fitting qualification.",
    }
