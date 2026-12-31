"""Exact material removal with solids, for tools from any direction and for several setups.

Each cutting move sweeps a convex tool, so its volume is the convex hull of the tool at both ends. The swept
solids are joined and taken from the blank. The result is compared with the part: what is left and what was cut
too much, in cubic millimetres and as mean thickness of the largest piece.
"""

from __future__ import annotations

import base64
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable

import manifold3d as mf
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from .core import require
from .part_view import polygons, quad_segs

ROUND = 96
BALL_ROUND, BALL_RINGS = 36, 7
MESH_CHORD = 0.004
REAL_THICKNESS = 0.02
HULL_LIMIT = 150
Solid = mf.Manifold


def _ring(radius: float, z: float, count: int) -> np.ndarray:
    """Regular polygon with the area of the true circle."""
    a = 2 * np.pi * np.arange(count) / count
    r = radius * math.sqrt((2 * math.pi / count) / math.sin(2 * math.pi / count))
    return np.column_stack([r * np.cos(a), r * np.sin(a), np.full(count, z)])


def tool_profile(tool) -> list[tuple[float, float]]:
    """Radius and height of the cutting outline, from the tip upwards."""
    r = tool.radius
    if tool.kind == "ball_end":
        a = np.linspace(0, math.pi / 2, BALL_RINGS)
        return [(r * math.sin(q), r * (1 - math.cos(q))) for q in a]
    if tool.tip_height > 0:
        return [(tool.tip_radius, 0.0), (r, tool.tip_height)]
    return [(r, 0.0)]


def tool_points(tool, height: float) -> np.ndarray:
    """Corner points of the convex cutter from the tip to a height above it."""
    rows, count = [], BALL_ROUND if tool.kind == "ball_end" else ROUND
    profile = [(r, z) for r, z in tool_profile(tool) if z < height]
    for r, z in [*profile, (tool.radius if height >= profile[-1][1] else profile[-1][0], height)]:
        rows.append(_ring(r, z, count) if r > 1e-9 else np.array([[0.0, 0.0, z]]))
    return np.vstack(rows)


def solid_of_shape(shape, chord: float = MESH_CHORD, angle: float = 0.06) -> Solid:
    """Closed triangle solid of a CAD shape."""
    points, triangles = shape.tessellate(chord, angle)
    v = np.array([p.toTuple() for p in points])
    keys, back = np.unique(np.round(v / 1e-7).astype(np.int64), axis=0, return_inverse=True)
    t = back.reshape(-1)[np.array(triangles, int)]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    out = Solid(mf.Mesh64(vert_properties=keys * 1e-7, tri_verts=t.astype(np.uint64)))
    require(out.status() == mf.Error.NoError and not out.is_empty(), "The part could not be turned into a closed solid")
    return out


def join(solids: Iterable[Solid]) -> Solid:
    rows = [s for s in solids if not s.is_empty()]
    return Solid.batch_boolean(rows, mf.OpType.Add) if rows else Solid()


def _prism(region, low: float, high: float) -> Solid:
    """Upright solid over a flat region."""
    rows = []
    for p in polygons(region):
        loops = [np.array(r.coords)[:-1] for r in (p.exterior, *p.interiors)]
        rows.append(mf.CrossSection(loops).extrude(high - low).translate((0, 0, low)))
    return join(rows)


def swept(
    moves: list[dict], start, tools: dict, top: float, stop: Callable[[], None] = lambda: None
) -> dict[int, Solid]:
    """Volume swept by the cutting moves of each operation, in the coordinates of the setup."""
    flat: dict[tuple, list] = defaultdict(list)
    sloped: dict[int, list[tuple]] = defaultdict(list)
    hulls: dict[int, list[Solid]] = defaultdict(list)
    domes: dict[tuple, list[tuple]] = defaultdict(list)
    cache: dict[tuple, np.ndarray] = {}
    pointed = Counter(m["operation"] for m in moves if m["kind"] == "cut" and tools[m["tool"]].kind == "ball_end")
    dense = {m["operation"]: pointed[m["operation"]] > HULL_LIMIT for m in moves}
    at, lean = np.array(start, float), np.array([0, 0, 1.0])
    for k, m in enumerate(moves):
        end, axis = np.array(m["end"], float), np.array(m.get("axis", (0, 0, 1)), float)
        if m["kind"] == "cut" and min(at[2], end[2]) < top - 1e-9:
            tool, op = tools[m["tool"]], m["operation"]
            upright = "axis" not in m
            level = upright and len(tool_profile(tool)) == 1
            if level and abs(at[2] - end[2]) >= 1e-9:
                sloped[op].append((tool, at, end))
            elif level:
                rows = flat[op, tool.id, round(float(end[2]), 7)]
                if rows and np.array_equal(rows[-1][-1], at[:2]):
                    rows[-1].append(end[:2])
                else:
                    rows.append([at[:2], end[:2]])
            elif upright and dense[op]:
                domes[op, tool.id].append((at, end))
            else:
                height = max(top - min(at[2], end[2]), tool.radius) + 1 if upright else tool.length
                body = _body(cache, tool, height)
                first = body if upright else body @ _lean(lean).T
                last = body if upright else body @ _lean(axis).T
                hulls[op].append(Solid.hull_points(np.vstack([first + at, last + end])))
        at, lean = end, axis
        if k % 500 == 0:
            stop()
    regions: dict[int, list[tuple]] = defaultdict(list)
    for (op, tool, z), rows in flat.items():
        radius = tools[tool].radius
        lines = [LineString(r) for r in rows if len(r) > 1]
        region = shapely.union_all([q.buffer(radius, quad_segs=quad_segs(radius, 0.002)) for q in lines])
        regions[op].append((z, region.simplify(0.0005)))
        stop()
    for op, rows in regions.items():
        hulls[op] += _layers(rows, top + 1)
        stop()
    for op, rows in sloped.items():
        for tool, a, b in _uncovered(rows, regions[op]):
            body = _body(cache, tool, top - min(a[2], b[2]) + 1)
            hulls[op].append(Solid.hull_points(np.vstack([body + a, body + b])))
        stop()
    for (op, tool), rows in domes.items():
        hulls[op].append(_envelope(rows, tools[tool], top + 1))
        stop()
    out = {}
    for op, rows in sorted(hulls.items()):
        out[op] = join(rows)
        out[op].num_tri()
        stop()
    return out


def _layers(rows: list[tuple], top: float) -> list[Solid]:
    """Prisms from each cutting height upwards; an area that a lower cut covers already is left out."""
    out, below = [], Polygon()
    for z, region in sorted(rows, key=lambda r: r[0]):
        new = region.difference(below)
        if new.area > 1e-6:
            # the small overlap joins the prism to the lower ones without a gap
            out.append(_prism(new.buffer(1e-4, join_style="mitre").intersection(region), z, top))
            below = shapely.union_all([below, region])
    return out


def _envelope(rows: list[tuple], tool, top: float) -> Solid:
    """Volume above the lowest tool position on a fine grid, for ball paths with thousands of short moves.

    The surface between the grid points is flat, and the rim stays up to one cell short of the true edge.
    """
    from .program import Grid, _tool_heights

    a, b = (np.array([r[k] for r in rows]) for k in (0, 1))
    low, high = np.minimum(a, b).min(0)[:2] - tool.radius, np.maximum(a, b).max(0)[:2] + tool.radius
    size = high - low
    cell = max(tool.radius / 30, math.sqrt(size[0] * size[1] / 400_000), 0.02)
    grid = Grid(low[0], low[1], math.ceil(size[0] / cell) + 1, math.ceil(size[1] / cell) + 1, cell, 0.0)
    z = np.full((grid.nx, grid.ny), np.inf)
    for p, q in zip(a, b):
        lo, hi = np.minimum(p, q) - tool.radius, np.maximum(p, q) + tool.radius
        w = grid.window(lo[0], hi[0], lo[1], hi[1])
        z[w] = np.minimum(z[w], _tool_heights(grid, w, p, q, tool.radius, tool.kind == "ball_end"))
    return _roof(grid, np.minimum(z, top), top)


def _roof(grid, z: np.ndarray, top: float) -> Solid:
    """Closed solid between a height map and a level; points at the level itself belong to no material."""
    nx, ny = z.shape
    used = z < top - 1e-6
    full = used[:-1, :-1] & used[1:, :-1] & used[:-1, 1:] & used[1:, 1:]
    i, j = np.where(full)
    if not len(i):
        return Solid()
    x, y = grid.x0 + (np.arange(nx) + 0.5) * grid.cell, grid.y0 + (np.arange(ny) + 0.5) * grid.cell
    gx, gy = np.meshgrid(x, y, indexing="ij")
    points = np.concatenate(
        [
            np.column_stack([gx.ravel(), gy.ravel(), z.ravel()]),
            np.column_stack([gx.ravel(), gy.ravel(), np.full(nx * ny, top)]),
        ]
    )
    k, up = lambda a, b: a * ny + b, nx * ny
    p, q, r, s = k(i, j), k(i + 1, j), k(i + 1, j + 1), k(i, j + 1)
    tris = [np.column_stack(t) for t in ((p, r, q), (p, s, r), (p + up, q + up, r + up), (p + up, r + up, s + up))]
    # upright walls where a cell has no neighbour
    for di, dj, a, b in ((0, -1, p, q), (1, 0, q, r), (0, 1, r, s), (-1, 0, s, p)):
        ni, nj = i + di, j + dj
        inside = (ni >= 0) & (nj >= 0) & (ni < nx - 1) & (nj < ny - 1)
        bare = ~inside
        bare[inside] = ~full[ni[inside], nj[inside]]
        a, b = a[bare], b[bare]
        tris += [np.column_stack((a, b, b + up)), np.column_stack((a, b + up, a + up))]
    faces = np.concatenate(tris)
    keep, back = np.unique(faces, return_inverse=True)
    solid = Solid(mf.Mesh64(vert_properties=points[keep], tri_verts=back.reshape(-1, 3).astype(np.uint64)))
    require(solid.status() == mf.Error.NoError, "The finished surface could not be closed to a solid")
    return solid


def _uncovered(rows: list[tuple], regions: list[tuple]) -> list[tuple]:
    """Ramps and plunges that take material no level cut of the same operation takes."""
    lower = {z: shapely.union_all([r for h, r in regions if h <= z + 1e-9]).buffer(0.003) for z, _ in regions}
    for region in lower.values():
        shapely.prepare(region)
    out = []
    for tool, a, b in rows:
        z = max((h for h in lower if h <= min(a[2], b[2]) + 1e-9), default=None)
        foot = LineString([a[:2], b[:2]]).buffer(tool.radius, quad_segs=16)
        if z is None or not lower[z].covers(foot):
            out.append((tool, a, b))
    return out


def _body(cache: dict, tool, height: float) -> np.ndarray:
    key = (tool.id, round(height, 1))
    if key not in cache:
        cache[key] = tool_points(tool, math.ceil(height * 10) / 10)
    return cache[key]


def _lean(axis: np.ndarray) -> np.ndarray:
    """Rotation that turns +Z to a tool axis."""
    from .part_view import turn_matrix

    return turn_matrix(axis / np.linalg.norm(axis)).T


def placed(solid: Solid, turn: np.ndarray) -> Solid:
    """Rotate a solid about the origin."""
    return solid.transform(np.column_stack([turn, np.zeros(3)]))


def pieces(solid: Solid, limit: int = 40) -> list[dict]:
    """Separate pieces with volume, mean thickness and place, largest first."""
    rows = []
    for p in solid.decompose():
        volume, area = p.volume(), p.surface_area()
        if volume <= 1e-6 or area <= 0:
            continue
        b = p.bounding_box()
        rows.append(
            {"volume_mm3": volume, "thickness_mm": 2 * volume / area, "box": [list(b[:3]), list(b[3:])], "solid": p}
        )
    rows.sort(key=lambda r: -r["volume_mm3"])
    return rows[:limit]


def compare(stock: Solid, part: Solid) -> dict:
    """What is left on the part and what was cut out of it. Skins thinner than the tolerance are arc chords."""
    left, lost = stock - part, part - stock
    rest, over = pieces(left), pieces(lost)
    real = lambda rows: [r for r in rows if r["thickness_mm"] > REAL_THICKNESS]
    return {
        "remaining_mm3": left.volume(),
        "overcut_mm3": lost.volume(),
        "real_rest": real(rest),
        "real_overcut": real(over),
        "remaining_real_mm3": sum(r["volume_mm3"] for r in real(rest)),
        "overcut_real_mm3": sum(r["volume_mm3"] for r in real(over)),
    }


def packed(solid: Solid) -> dict:
    """Triangles for the screen, as base64."""
    mesh = solid.to_mesh()
    points = np.ascontiguousarray(mesh.vert_properties[:, :3], "<f4")
    index = np.ascontiguousarray(mesh.tri_verts, "<u4")
    text = lambda a: base64.b64encode(a.tobytes()).decode("ascii")
    return {"vertices": text(points), "triangles": text(index), "triangle_count": len(index)}


def heights(solid: Solid, x: np.ndarray, y: np.ndarray, low: float) -> tuple[np.ndarray, np.ndarray]:
    """Highest and lowest material over a grid; ``low`` where the grid point is empty."""
    mesh = solid.to_mesh64()
    p, tri = mesh.vert_properties[:, :3], mesh.tri_verts
    top = np.full((len(x), len(y)), -np.inf)
    bottom = np.full((len(x), len(y)), np.inf)
    for a, b, c in p[tri.astype(int)]:
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area) < 1e-12:
            continue
        i = slice(*np.searchsorted(x, [min(a[0], b[0], c[0]), max(a[0], b[0], c[0])]))
        j = slice(*np.searchsorted(y, [min(a[1], b[1], c[1]), max(a[1], b[1], c[1])]))
        if i.start == i.stop or j.start == j.stop:
            continue
        gx, gy = x[i][:, None], y[j][None, :]
        u = ((gx - a[0]) * (c[1] - a[1]) - (gy - a[1]) * (c[0] - a[0])) / area
        v = ((b[0] - a[0]) * (gy - a[1]) - (b[1] - a[1]) * (gx - a[0])) / area
        inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        z = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
        top[i, j] = np.where(inside, np.maximum(top[i, j], z), top[i, j])
        bottom[i, j] = np.where(inside, np.minimum(bottom[i, j], z), bottom[i, j])
    return np.where(np.isfinite(top), top, low), np.where(np.isfinite(bottom), bottom, low)


__all__ = ["Polygon", "Solid", "compare", "heights", "join", "packed", "placed", "solid_of_shape", "swept"]
