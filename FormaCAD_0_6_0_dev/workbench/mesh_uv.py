"""Positive-weight harmonic disk UV mapping of a connected oriented triangle mesh."""

from collections import defaultdict
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from .core import require, integer, vector


def harmonic_disk_uv(nodes, triangles):
    """Map one manifold disk to a convex unit-circle boundary by Tutte weights."""
    require(3 <= len(nodes) <= 5000 and 1 <= len(triangles) <= 10000, "Mesh UV budget")
    x = np.asarray([vector(p, 3, "node") for p in nodes])
    n = len(x)
    edges = defaultdict(list)
    neighbors = [set() for _ in x]
    faces = []
    seen = set()
    for row in triangles:
        require(len(row) == 3, "Triangle size")
        a, b, c = [integer(i, "node", 0, n - 1) for i in row]
        key = tuple(sorted((a, b, c)))
        require(len(set(key)) == 3 and key not in seen, "Duplicate or degenerate face")
        seen.add(key)
        faces.append((a, b, c))
        require(np.linalg.norm(np.cross(x[b] - x[a], x[c] - x[a])) > 1e-12, "Zero triangle area")
        for i, j in ((a, b), (b, c), (c, a)):
            edges[tuple(sorted((i, j)))].append((i, j))
            neighbors[i].add(j)
            neighbors[j].add(i)
    require(all(neighbors), "Unused mesh vertices")
    boundary = {}
    for es in edges.values():
        require(len(es) <= 2, "Nonmanifold edge")
        if len(es) == 2:
            require(es[0] == es[1][::-1], "Inconsistent face winding")
        else:
            i, j = es[0]
            require(i not in boundary, "Branched boundary")
            boundary[i] = j
    require(len(boundary) >= 3, "Disk requires boundary")
    start = min(boundary)
    cycle = [start]
    current = boundary[start]
    while current != start:
        require(current in boundary and current not in cycle, "Boundary is not a simple loop")
        cycle.append(current)
        current = boundary[current]
    require(len(cycle) == len(boundary) and n - len(edges) + len(faces) == 1, "Mesh must have one disk topology")
    reached = {start}
    pending = [start]
    while pending:
        for j in neighbors[pending.pop()] - reached:
            reached.add(j)
            pending.append(j)
    require(len(reached) == n, "Disconnected chart")
    # Vertex-link manifold check: a boundary fan is a path, an interior fan a cycle.
    links = [defaultdict(set) for _ in x]
    for a, b, c in faces:
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            links[i][j].add(k)
            links[i][k].add(j)
    for i, link in enumerate(links):
        degrees = [len(v) for v in link.values()]
        require(
            all(d in (1, 2) for d in degrees) and degrees.count(1) == (2 if i in boundary else 0),
            "Nonmanifold vertex fan",
        )
        root = next(iter(link))
        visited = {root}
        queue = [root]
        while queue:
            for j in link[queue.pop()] - visited:
                visited.add(j)
                queue.append(j)
        require(len(visited) == len(link), "Disconnected vertex fan")
    length = np.linalg.norm(x[np.roll(cycle, -1)] - x[cycle], axis=1)
    angle = 2 * np.pi * np.r_[0, np.cumsum(length[:-1])] / length.sum()
    uv = np.zeros((n, 2))
    uv[cycle] = np.column_stack((np.cos(angle), np.sin(angle)))
    free = sorted(set(range(n)) - set(cycle))
    index = {i: j for j, i in enumerate(free)}
    if free:
        A = lil_matrix((len(free), len(free)))
        rhs = np.zeros((len(free), 2))
        for i in free:
            k = index[i]
            A[k, k] = len(neighbors[i])
            for j in neighbors[i]:
                if j in index:
                    A[k, index[j]] = -1
                else:
                    rhs[k] += uv[j]
        uv[free] = spsolve(A.tocsr(), rhs)
    oriented = []
    stretch = []
    for a, b, c in faces:
        e = uv[b] - uv[a]
        f = uv[c] - uv[a]
        area = 0.5 * (e[0] * f[1] - e[1] * f[0])
        oriented.append(area)
        original = 0.5 * np.linalg.norm(np.cross(x[b] - x[a], x[c] - x[a]))
        stretch.append(area / original)
    return {
        "uv": uv,
        "boundary": cycle,
        "minimum_signed_uv_area": min(oriented),
        "nonpositive_faces": sum(a <= 1e-13 for a in oriented),
        "area_scale_range": [min(stretch), max(stretch)],
        "valid_chart": bool(min(oriented) > 1e-13),
        "scope": "single connected manifold disk, uniform positive harmonic weights, not automatic chart cuts or low-distortion optimization",
        "release_authorized": False,
    }
