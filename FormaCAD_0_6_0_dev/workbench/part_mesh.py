"""Tetrahedral mesh of any solid part, with every outer triangle bound to a named face.

Points are placed on edges, then on faces, then inside, with a spacing that is finer at small radii and thin walls.
A Delaunay mesh joins them. Where an edge or a face is not yet covered, points are added there and the mesh is made
again. The result is refused unless its outer triangles cover every face and its volume fits the solid.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import cadquery as cq
import numpy as np
import shapely
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Pnt2d, gp_Vec
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.ShapeAnalysis import ShapeAnalysis_Surface
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED, TopAbs_VERTEX
from OCP.TopExp import TopExp
from OCP.TopTools import TopTools_IndexedMapOfShape
from scipy.spatial import Delaunay, cKDTree

from .core import InputError, number, require
from .part_store import BuiltPart

LOG = logging.getLogger("workbench.part_mesh")
GROWTH = 0.45  # change of the element size per mm of distance
ARC = 0.35  # length of an element on a round place, as a share of the radius
FACETS = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
NODE_LIMIT = 40_000


@dataclass
class TetMesh:
    """Nodes in mm, tetrahedra, and the outer triangles with the number of their face."""

    nodes: np.ndarray
    tets: np.ndarray
    facets: np.ndarray
    facet_face: np.ndarray
    face_names: list[str]
    faces: list[cq.Face]
    size: float
    volume_error: float
    worst_quality: float
    on_edge: dict[tuple[int, int], tuple[int, float, float]]
    edge_curves: list[BRepAdaptor_Curve]

    def nodes_of(self, names: list[str]) -> np.ndarray:
        return np.unique(self.facets[np.isin(self.facet_face, self.numbers(names))])

    def numbers(self, names: list[str]) -> list[int]:
        missing = [n for n in names if n not in self.face_names]
        require(not missing, f"The face {', '.join(missing)} is not on the part any more")
        return [i for i, n in enumerate(self.face_names) if n in names]


class SizeField:
    """Wanted distance of points: a general size, and finer values at given places that fade with distance."""

    def __init__(self, size: float) -> None:
        self.size = size
        self._at: list[np.ndarray] = []
        self._value: list[float] = []
        self._levels: list[tuple[float, cKDTree]] | None = None

    def add(self, at, value: float) -> None:
        if value < self.size * 0.98:
            self._at.append(np.asarray(at, float))
            self._value.append(value)
            self._levels = None

    def __call__(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        out = np.full(len(points), self.size)
        if not self._at:
            return out
        if self._levels is None:
            level = np.round(np.log(np.array(self._value)) / math.log(1.15)).astype(int)
            at = np.array(self._at)
            self._levels = [(1.15**k, cKDTree(at[level == k])) for k in np.unique(level)]
        for value, tree in self._levels:
            out = np.minimum(out, value + GROWTH * tree.query(points)[0])
        return out


class Mesher:
    """Builds the mesh of one solid."""

    def __init__(self, part: BuiltPart, size: float, seconds: float, arc: float = ARC) -> None:
        self.arc = arc
        solids = part.shape.Solids()
        require(len(solids) == 1, "The part has several bodies. Join them, or calculate them one by one.")
        self.solid = solids[0]
        self.volume = self.solid.Volume()
        self.end = time.monotonic() + seconds
        self.field = SizeField(size)
        self.size = size
        self._topology(part)
        self.points: list[np.ndarray] = []
        self.owner: list[frozenset[int]] = []  # faces on which a point lies
        self.chains: dict[int, list[tuple[float, int]]] = {}
        self.random = np.random.default_rng(5)

    def _topology(self, part: BuiltPart) -> None:
        found = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(self.solid.wrapped, TopAbs_FACE, found)
        self.faces = [cq.Shape.cast(found.FindKey(i)) for i in range(1, found.Extent() + 1)]
        named = [(n, f) for n, rows in sorted(part.solid.names.items()) for f in rows]
        self.names = [
            next((n for n, q in named if q.wrapped.IsSame(f.wrapped)), f"face{i}") for i, f in enumerate(self.faces)
        ]
        edges = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(self.solid.wrapped, TopAbs_EDGE, edges)
        self.edges = []
        self.edge_faces = []
        for i in range(1, edges.Extent() + 1):
            edge = cq.Shape.cast(edges.FindKey(i))
            shape = edge.wrapped
            if BRep_Tool.Degenerated_s(shape):
                continue
            self.edges.append(edge)
            self.edge_faces.append(
                frozenset(k for k, f in enumerate(self.faces) if any(e.wrapped.IsSame(shape) for e in f.Edges()))
            )
        corners = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(self.solid.wrapped, TopAbs_VERTEX, corners)
        self.corners = corners

    # -- spacing ---------------------------------------------------------------------------------
    def _prepare_sizes(self) -> None:
        """Finer points at small radii and in thin walls."""
        for edge in self.edges:
            curve = BRepAdaptor_Curve(edge.wrapped)
            if edge.geomType() != "LINE":
                for t in np.linspace(curve.FirstParameter(), curve.LastParameter(), 13):
                    bend = _curvature(curve, t)
                    if bend > 1e-9:
                        p = curve.Value(float(t))
                        self.field.add([p.X(), p.Y(), p.Z()], max(self.arc / bend, self.size / 12))
        rays = IntCurvesFace_ShapeIntersector()
        rays.Load(self.solid.wrapped, 1e-6)
        for face in self.faces:
            for p, normal, bend in _face_samples(face, self.size):
                if bend > 1e-9:
                    self.field.add(p, max(self.arc / bend, self.size / 12))
                start = p - normal * 1e-4
                rays.Perform(gp_Lin(gp_Pnt(*start), gp_Dir(*(-normal))), 0, 4 * self.size)
                if rays.NbPnt():
                    wall = min(rays.WParameter(i) for i in range(1, rays.NbPnt() + 1)) + 1e-4
                    self.field.add(p, max(wall * 1.15, self.size / 12))

    # -- points ----------------------------------------------------------------------------------
    def _add(self, p, faces) -> int:
        self.points.append(np.asarray(p, float))
        self.owner.append(frozenset(faces))
        require(len(self.points) <= NODE_LIMIT, "The mesh needs too many points; choose a larger element size")
        return len(self.points) - 1

    def _corner_points(self) -> dict[int, int]:
        out = {}
        for i in range(1, self.corners.Extent() + 1):
            v = cq.Shape.cast(self.corners.FindKey(i))
            faces = [
                f
                for e, rows in zip(self.edges, self.edge_faces, strict=True)
                for f in rows
                if any(q.wrapped.IsSame(v.wrapped) for q in e.Vertices())
            ]
            out[i] = self._add(v.toTuple(), faces)
        return out

    def _edge_points(self) -> None:
        corner = self._corner_points()
        for k, edge in enumerate(self.edges):
            curve = BRepAdaptor_Curve(edge.wrapped)
            a, b = curve.FirstParameter(), curve.LastParameter()
            t = np.linspace(a, b, 201)
            p = np.array([(q.X(), q.Y(), q.Z()) for q in (curve.Value(float(v)) for v in t)])
            step = np.linalg.norm(np.diff(p, axis=0), axis=1)
            weight = step / self.field((p[1:] + p[:-1]) / 2)
            total = float(weight.sum())
            closed = edge.IsClosed()
            count = max(3 if closed else 2 if edge.geomType() != "LINE" else 1, round(total))
            at = np.interp(np.linspace(0, total, count + 1), np.r_[0, np.cumsum(weight)], t)
            # a little irregular: equal places on parallel edges would span flat elements
            at[1:-1] += self.random.uniform(-0.08, 0.08, max(count - 1, 0)) * np.diff(at)[1:]
            ends = [
                self.corners.FindIndex(TopExp.FirstVertex_s(edge.wrapped)),
                self.corners.FindIndex(TopExp.LastVertex_s(edge.wrapped)),
            ]
            chain = [(float(a), corner[ends[0]])]
            for v in at[1:-1]:
                q = curve.Value(float(v))
                chain.append((float(v), self._add((q.X(), q.Y(), q.Z()), self.edge_faces[k])))
            chain.append((float(b), corner[ends[1]]))
            self.chains[k] = chain

    def _face_points(self) -> None:
        taken = Near(self.points, self.size)
        for k, face in enumerate(self.faces):
            candidates = _face_candidates(face, self.field, self.size, self.random)
            if not len(candidates):
                continue
            wanted = self.field(candidates)
            for p, s in zip(candidates, wanted, strict=True):
                if taken.free(p, 0.72 * s):
                    taken.add(p)
                    self._add(p, [k])

    def _inner_points(self) -> None:
        """Points of a dense packing inside, at a distance from the surface."""
        b = self.solid.BoundingBox()
        low, high = np.array([b.xmin, b.ymin, b.zmin]), np.array([b.xmax, b.ymax, b.zmax])
        surface = cKDTree(np.array(self.points))
        inside = Inside(self.solid, self.size / 25)
        taken = Near(self.points, self.size)
        level = self.size
        smallest = float(self.field(np.array(self.points)).min())
        while True:
            grid = _packing(low, high, level)
            require(len(grid) < 3_000_000, "The part is too large for this element size")
            wanted = self.field(grid)
            use = (wanted <= level * 1.0001) & (wanted > level / 1.42) if level > smallest else wanted <= level * 1.0001
            grid, wanted = grid[use], wanted[use]
            far = surface.query(grid)[0] > 0.6 * wanted if len(grid) else np.zeros(0, bool)
            grid, wanted = grid[far], wanted[far]
            good = inside(grid)
            for p, s in zip(grid[good], wanted[good], strict=True):
                if taken.free(p, 0.7 * s):
                    taken.add(p)
                    self._add(p + self.random.normal(0, 0.03 * s, 3), [])
            if level <= smallest:
                return
            level = max(level / 1.4, smallest)

    # -- joining ---------------------------------------------------------------------------------
    def build(self) -> TetMesh:
        self._prepare_sizes()
        self._edge_points()
        self._face_points()
        inside = Inside(self.solid, self.size / 60)
        self._inner_points()
        self._report(f"{len(self.points)} points")
        for attempt in range(14):
            require(time.monotonic() < self.end, "The mesh took too long; choose a larger element size")
            points = np.array(self.points)
            tets = self._delaunay(points, inside)
            self._report(f"pass {attempt}: {len(points)} points, {len(tets)} elements")
            if self._repair(points, tets, attempt):
                continue
            break
        points, tets = self._smooth(np.array(self.points), tets, inside)
        return self._finish(points, tets)

    def _report(self, text: str) -> None:
        LOG.debug("mesh: %s, %.1f s left", text, self.end - time.monotonic())

    def _delaunay(self, points: np.ndarray, inside: Inside) -> np.ndarray:
        tets = Delaunay(points, qhull_options="Qbb Qc Qz Q12").simplices
        volume = _volumes(points, tets)
        longest = _longest(points, tets)
        # flat elements on one face carry nothing; inside the part every element is kept, so no gap opens
        thin = np.flatnonzero(np.abs(volume) < 0.01 * longest**3)
        drop = [i for i in thin if frozenset.intersection(*(self.owner[k] for k in tets[i]))]
        tets = np.delete(tets, drop, axis=0)
        tets = tets[inside(points[tets].mean(axis=1))]
        turned = _volumes(points, tets) < 0
        tets[turned] = tets[turned][:, [0, 2, 1, 3]]
        return tets

    def _repair(self, points: np.ndarray, tets: np.ndarray, attempt: int) -> bool:
        """Add points where an edge or a face of the part is missing in the mesh. True when something was added."""
        added = 0
        pairs = {
            tuple(sorted(e))
            for e in np.sort(tets[:, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]].reshape(-1, 2)).tolist()
        }
        for k, chain in self.chains.items():
            curve = BRepAdaptor_Curve(self.edges[k].wrapped)
            new = [chain[0]]
            for (ta, a), (tb, b) in zip(chain, chain[1:], strict=False):
                if tuple(sorted((a, b))) not in pairs:
                    t = (ta + tb) / 2
                    q = curve.Value(t)
                    new.append((t, self._add((q.X(), q.Y(), q.Z()), self.edge_faces[k])))
                    added += 1
                new.append((tb, b))
            self.chains[k] = new
        if added:
            return True
        facets, _ = outer_facets(tets)
        tree, new, drop = cKDTree(points), [], set()
        for f in facets:
            if frozenset.intersection(*(self.owner[i] for i in f)):
                continue
            inner = {int(i) for i in f if not self.owner[i]}
            if inner:
                drop |= inner  # an inner point hides the surface behind it
            else:
                added += self._cover(points, f, tree, new)
        for i in np.unique(_pinched(facets)):
            added += self._shake(self.points, i, 0.1 * self.field(points[i])[0])
        self._drop(drop)
        return bool(added or drop) and attempt < 12

    def _shake(self, points, i: int, amount: float) -> bool:
        """Move a point a little, on its face if it lies on one. Points on edges stay."""
        if len(self.owner[i]) > 1:
            return False
        p = points[i] + self.random.normal(0, amount, 3)
        if self.owner[i]:
            p = _project(self.faces[min(self.owner[i])], p)
            if p is None:
                return False
        points[i] = p
        return True

    def _drop(self, gone: set[int]) -> None:
        if not gone:
            return
        kept = [i for i in range(len(self.points)) if i not in gone]
        number_of = {old: new for new, old in enumerate(kept)}
        self.points = [self.points[i] for i in kept]
        self.owner = [self.owner[i] for i in kept]
        self.chains = {k: [(t, number_of[i]) for t, i in c] for k, c in self.chains.items()}

    def _cover(self, points: np.ndarray, facet: np.ndarray, tree: cKDTree, new: list) -> int:
        """A triangle across a corner or a missing part of a face: put a point on the nearest face there."""
        middle = points[facet].mean(axis=0)
        edge = float(np.linalg.norm(points[facet][0] - points[facet][1]))
        best = None
        for k in {q for i in facet for q in self.owner[i]}:
            p = _project(self.faces[k], middle)
            if p is not None and (best is None or np.linalg.norm(p - middle) < best[0]):
                best = (np.linalg.norm(p - middle), p, k)
        if best is None:
            return 0
        gap = min([tree.query(best[1])[0], *(np.linalg.norm(q - best[1]) for q in new)])
        if gap < 0.12 * edge:
            return 0
        new.append(best[1])
        self._add(best[1], [best[2]])
        return 1

    def _smooth(self, points: np.ndarray, tets: np.ndarray, inside: Inside) -> tuple[np.ndarray, np.ndarray]:
        """Move inner points to the middle of their neighbourhood as long as the worst elements improve."""
        free = np.array([not o for o in self.owner])
        best = (self._score(points, tets), points, tets)
        for k in range(18):
            worst = float(_quality(best[1], best[2]).min())
            if time.monotonic() > self.end - 5 or (k >= 5 and worst > 0.04):
                break
            if k >= 5:  # only single flat elements are left: try again from the best mesh
                points, tets = best[1], best[2]
            volume = np.abs(_volumes(points, tets))
            centre = points[tets].mean(axis=1) * volume[:, None]
            total, weight = np.zeros_like(points), np.zeros(len(points))
            for j in range(4):
                np.add.at(total, tets[:, j], centre)
                np.add.at(weight, tets[:, j], volume)
            moved = points.copy()
            use = free & (weight > 0)
            blend = 0.7 if k < 5 else 0.0
            moved[use] = (1 - blend) * points[use] + blend * total[use] / weight[use][:, None]
            bad = np.unique(tets[_quality(points, tets) < (0.08 if k < 5 else 0.05)])
            if k >= 5 and k % 2:  # points on edges cannot move, so their neighbours do
                bad = np.unique(tets[np.isin(tets, bad).any(axis=1)])
            for i, h in zip(bad, self.field(points[bad]) if len(bad) else [], strict=True):
                self._shake(moved, i, 0.07 * h)
            new = self._delaunay(moved, inside)
            if self._broken(new):
                points, tets = best[1], best[2]
                continue
            points = moved
            tets = new
            score = self._score(points, tets)
            if score > best[0]:
                best = (score, points, tets)
        return best[1], best[2]

    @staticmethod
    def _score(points: np.ndarray, tets: np.ndarray) -> float:
        q = _quality(points, tets)
        return float(q.min() + 0.2 * np.percentile(q, 1) - 0.02 * np.sum(q < 0.02))

    def _broken(self, tets: np.ndarray) -> bool:
        pairs = {
            tuple(e) for e in np.sort(tets[:, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]].reshape(-1, 2)).tolist()
        }
        if any(
            tuple(sorted((a[1], b[1]))) not in pairs
            for c in self.chains.values()
            for a, b in zip(c, c[1:], strict=False)
        ):
            return True
        facets, _ = outer_facets(tets)
        if len(_pinched(facets)):
            return True
        return any(not frozenset.intersection(*(self.owner[i] for i in f)) for f in facets)

    def _finish(self, points: np.ndarray, tets: np.ndarray) -> TetMesh:
        used = np.unique(tets)
        number_of = -np.ones(len(points), int)
        number_of[used] = np.arange(len(used))
        facets, count = outer_facets(tets)
        require(count <= 2, "The mesh of this part is not sound; choose another element size")
        require(not len(_pinched(facets)), "The surface of the mesh is not closed; choose another element size")
        shared = [frozenset.intersection(*(self.owner[i] for i in f)) for f in facets]
        lost = sum(not s for s in shared)
        require(lost == 0, f"The mesh does not follow the part at {lost} places; choose a smaller element size")
        faces = np.array([self._which(points[f], s) for f, s in zip(facets, shared, strict=True)])
        areas = np.bincount(faces, _areas(points, facets), len(self.faces))
        for k, f in enumerate(self.faces):
            require(
                abs(areas[k] - f.Area()) < 0.12 * f.Area() + 0.15 * self.size**2,
                f"The mesh does not cover the face {self.names[k]}; choose a smaller element size",
            )
        volume = float(_volumes(points, tets).sum())
        error = abs(volume - self.volume) / self.volume
        require(error < 0.05, "The mesh misses more than 5 % of the volume; choose a smaller element size")
        spans = {}
        for k, chain in self.chains.items():
            for (ta, a), (tb, b) in zip(chain, chain[1:], strict=False):
                spans[tuple(sorted((int(number_of[a]), int(number_of[b]))))] = (k, ta, tb)
        return TetMesh(
            points[used], number_of[tets], number_of[facets], faces, self.names, self.faces, self.size, error,
            float(_quality(points, tets).min()), spans, [BRepAdaptor_Curve(e.wrapped) for e in self.edges],
        )  # fmt: skip

    def _which(self, corners: np.ndarray, shared: frozenset[int]) -> int:
        """A triangle between three points of an edge line can belong to two faces; the nearer one counts."""
        if len(shared) == 1:
            return next(iter(shared))
        middle = corners.mean(axis=0)
        gap = lambda k: np.inf if (p := _project(self.faces[k], middle)) is None else np.linalg.norm(p - middle)
        return min(shared, key=gap)


# -- helpers -------------------------------------------------------------------------------------
class Near:
    """Fast test whether a place is free of other points."""

    def __init__(self, points: list[np.ndarray], cell: float) -> None:
        self.cell = cell
        self.boxes: dict[tuple[int, int, int], list[np.ndarray]] = {}
        for p in points:
            self.add(p)

    def _key(self, p) -> tuple[int, int, int]:
        return (math.floor(p[0] / self.cell), math.floor(p[1] / self.cell), math.floor(p[2] / self.cell))

    def add(self, p) -> None:
        self.boxes.setdefault(self._key(p), []).append(p)

    def free(self, p, gap: float) -> bool:
        x, y, z = p
        low = self._key((x - gap, y - gap, z - gap))
        high = self._key((x + gap, y + gap, z + gap))
        limit = gap * gap
        for i in range(low[0], high[0] + 1):
            for j in range(low[1], high[1] + 1):
                for k in range(low[2], high[2] + 1):
                    for q in self.boxes.get((i, j, k), ()):
                        if (q[0] - x) ** 2 + (q[1] - y) ** 2 + (q[2] - z) ** 2 < limit:
                            return False
        return True


class Inside:
    """Points inside a solid: a ray through a turned triangle mesh is crossed an odd number of times."""

    def __init__(self, solid: cq.Shape, chord: float) -> None:
        from scipy.spatial.transform import Rotation

        raw, triangles = solid.copy().tessellate(max(chord, 1e-4), 0.12)
        self.turn = Rotation.from_rotvec([0.377, 0.541, 0.213]).as_matrix()
        p = np.array([v.toTuple() for v in raw]) @ self.turn.T
        self.corners = p[np.array(triangles, int)]
        flat = self.corners[:, :, :2]
        size = np.abs(
            np.cross(
                np.c_[flat[:, 1] - flat[:, 0], np.zeros(len(flat))], np.c_[flat[:, 2] - flat[:, 0], np.zeros(len(flat))]
            )[:, 2]
        )
        self.corners = self.corners[size > 1e-14]
        self.tree = shapely.STRtree(shapely.polygons(self.corners[:, :, :2]))

    def __call__(self, points: np.ndarray) -> np.ndarray:
        if not len(points):
            return np.zeros(0, bool)
        p = np.asarray(points) @ self.turn.T
        i, j = self.tree.query(shapely.points(p[:, :2]), predicate="intersects")
        a, b, c = self.corners[j, 0], self.corners[j, 1], self.corners[j, 2]
        normal = np.cross(b - a, c - a)
        height = a[:, 2] - (normal[:, 0] * (p[i, 0] - a[:, 0]) + normal[:, 1] * (p[i, 1] - a[:, 1])) / normal[:, 2]
        above = height > p[i, 2]
        return np.bincount(i[above], minlength=len(p)) % 2 == 1


def _curvature(curve: BRepAdaptor_Curve, t: float) -> float:
    p, d1, d2 = gp_Pnt(), gp_Vec(), gp_Vec()
    curve.D2(float(t), p, d1, d2)
    speed = d1.Magnitude()
    return d1.Crossed(d2).Magnitude() / speed**3 if speed > 1e-12 else 0.0


def _face_samples(face: cq.Face, size: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Points on a face with their outward normals and the largest curvature."""
    surface = BRepAdaptor_Surface(face.wrapped)
    flat = face.geomType() == "PLANE"
    test = BRepTopAdaptor_FClass2d(face.wrapped, 1e-7)
    box = _span(surface)
    count = (6, 6) if flat else tuple(int(np.clip(math.ceil(w / (0.7 * size)), 6, 40)) for w in _widths(surface, box))
    sign = -1 if face.wrapped.Orientation() == TopAbs_REVERSED else 1
    out = []
    for u in box[0] + (box[1] - box[0]) * (np.arange(count[0]) + 0.5) / count[0]:
        for v in box[2] + (box[3] - box[2]) * (np.arange(count[1]) + 0.5) / count[1]:
            if test.Perform(gp_Pnt2d(float(u), float(v))) != TopAbs_IN:
                continue
            at = BRepLProp_SLProps(surface, float(u), float(v), 1 if flat else 2, 1e-7)
            if not at.IsNormalDefined():
                continue
            n, p, bend = at.Normal(), at.Value(), 0.0
            if not flat and at.IsCurvatureDefined():
                bend = max(abs(at.MaxCurvature()), abs(at.MinCurvature()))
            out.append((np.array([p.X(), p.Y(), p.Z()]), sign * np.array([n.X(), n.Y(), n.Z()]), bend))
    return out


def _span(surface: BRepAdaptor_Surface) -> tuple[float, float, float, float]:
    return surface.FirstUParameter(), surface.LastUParameter(), surface.FirstVParameter(), surface.LastVParameter()


def _widths(surface: BRepAdaptor_Surface, box: tuple) -> tuple[float, float]:
    """Largest length of a face along each parameter."""
    u0, u1, v0, v1 = box
    along_u = max(_path(surface, [(u, v) for u in np.linspace(u0, u1, 25)]) for v in (v0, (v0 + v1) / 2, v1))
    along_v = max(_path(surface, [(u, v) for v in np.linspace(v0, v1, 25)]) for u in (u0, (u0 + u1) / 2, u1))
    return along_u, along_v


def _face_candidates(face: cq.Face, field: SizeField, size: float, random) -> np.ndarray:
    """Places on a face, from wide to dense spacing, that a new point may take."""
    surface = BRepAdaptor_Surface(face.wrapped)
    test = BRepTopAdaptor_FClass2d(face.wrapped, 1e-7)
    border = np.array(
        [
            e.positionAt(t).toTuple()
            for e in face.Edges()
            if not BRep_Tool.Degenerated_s(e.wrapped)
            for t in np.linspace(0, 1, 9)
        ]
    )
    smallest = float(field(border).min()) if len(border) else size
    rows = []
    level = size
    while True:
        rows.append(_face_grid(surface, test, _span(surface), level, field, level <= smallest, random))
        if level <= smallest:
            break
        level = max(level / 1.5, smallest)
    return np.vstack(rows)


def _face_grid(surface, test, box: tuple, level: float, field: SizeField, last: bool, random) -> np.ndarray:
    """Rows of triangles in the parameters of the surface, a little irregular, so that no two faces repeat each other."""
    u0, u1, v0, v1 = box
    along_u, along_v = _widths(surface, box)
    nu, nv = max(1, math.ceil(along_u / level)), max(1, math.ceil(along_v / (level * 0.866)))
    require(nu * nv < 400_000, "A face needs too many points; choose a larger element size")
    phase = random.random(2)
    points = []
    for j in range(-1, nv + 1):
        for i in range(-1, nu + 1):
            shake = random.normal(0, 0.05, 2)
            u = u0 + (u1 - u0) * (i + phase[0] + 0.5 * (j % 2) + shake[0]) / nu
            v = v0 + (v1 - v0) * (j + phase[1] + shake[1]) / nv
            if u0 < u < u1 and v0 < v < v1 and test.Perform(gp_Pnt2d(u, v)) == TopAbs_IN:
                q = surface.Value(u, v)
                points.append((q.X(), q.Y(), q.Z()))
    p = np.array(points).reshape(-1, 3)
    if not len(p):
        return p
    wanted = field(p)
    return p[wanted <= level * 1.0001] if last else p[(wanted <= level * 1.0001) & (wanted > level / 1.55)]


def _path(surface, places: list) -> float:
    p = np.array([(q.X(), q.Y(), q.Z()) for q in (surface.Value(float(u), float(v)) for u, v in places)])
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def _project(face: cq.Face, p: np.ndarray) -> np.ndarray | None:
    """Nearest point on the surface of a face, if it lies inside the face."""
    tool = ShapeAnalysis_Surface(BRep_Tool.Surface_s(face.wrapped))
    uv = tool.ValueOfUV(gp_Pnt(*map(float, p)), 1e-6)
    box = BRepAdaptor_Surface(face.wrapped)
    u, v = uv.X(), uv.Y()
    if box.IsUPeriodic():
        u = box.FirstUParameter() + (u - box.FirstUParameter()) % box.UPeriod()
    if BRepTopAdaptor_FClass2d(face.wrapped, 1e-6).Perform(gp_Pnt2d(u, v)) != TopAbs_IN:
        return None
    q = tool.Value(uv)
    return np.array([q.X(), q.Y(), q.Z()])


def _packing(low: np.ndarray, high: np.ndarray, size: float) -> np.ndarray:
    """Body-centred grid whose neighbours are ``size`` apart."""
    a = size * 2 / math.sqrt(3)
    axes = [np.arange(l + a * 0.31, h, a) for l, h in zip(low, high, strict=True)]
    first = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    second = first + a / 2
    return np.vstack([first, second[np.all(second < high, axis=1)]])


def _volumes(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    a = p[t[:, 0]]
    return np.einsum("ij,ij->i", p[t[:, 1]] - a, np.cross(p[t[:, 2]] - a, p[t[:, 3]] - a)) / 6


def _longest(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.max(
        [np.linalg.norm(p[t[:, i]] - p[t[:, j]], axis=1) for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))],
        axis=0,
    )


def _quality(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """1 for a regular tetrahedron, 0 for a flat one (volume against the mean edge length)."""
    square = sum(
        np.sum((p[t[:, i]] - p[t[:, j]]) ** 2, axis=1) for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    )
    return 12 * np.cbrt(9 * _volumes(p, t).clip(0) ** 2) / square


def _areas(p: np.ndarray, f: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1) / 2


def outer_facets(tets: np.ndarray) -> tuple[np.ndarray, int]:
    """Triangles that belong to one element only, seen from outside, and the largest use of any triangle."""
    f = tets[:, FACETS].reshape(-1, 3)
    _, first, count = np.unique(np.sort(f, axis=1), axis=0, return_index=True, return_counts=True)
    return f[np.sort(first[count == 1])], int(count.max(initial=0))


def _pinched(facets: np.ndarray) -> np.ndarray:
    """Edges at which more than two outer triangles meet."""
    edges = np.sort(facets[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2), axis=1)
    pairs, count = np.unique(edges, axis=0, return_counts=True)
    return pairs[count != 2]


def suggested_size(part: BuiltPart, level: str = "medium") -> float:
    """Element size from the volume and the area of the part."""
    require(level in ("coarse", "medium", "fine"), "Mesh must be coarse, medium or fine")
    goal = {"coarse": 1500, "medium": 5000, "fine": 14000}[level]
    volume, area = part.facts["volume_mm3"], part.facts["area_mm2"]
    size = (volume / goal * 6) ** (1 / 3)
    wall = 2 * volume / area
    return float(min(size, max(wall * 1.3, size / 3), max(part.facts["dimensions_mm"]) / 4))


def mesh_part(part: BuiltPart, size: float, seconds: float = 60, arc: float = ARC) -> TetMesh:
    size = number(size, "element size", 1e-3, 1e4)
    try:
        return Mesher(part, size, seconds, arc).build()
    except InputError:
        raise
    except Exception as exc:
        raise InputError("This part could not be meshed; choose another element size") from exc
