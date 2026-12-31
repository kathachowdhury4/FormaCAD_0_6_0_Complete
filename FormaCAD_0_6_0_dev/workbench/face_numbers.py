"""Numbers that describe each face of a solid and each solid as a whole, for the learned recognition of shapes.

Only the geometry is read, never the names or the steps. An imported part therefore gives the same numbers as a
part that was drawn here.
"""

from __future__ import annotations

import math

import cadquery as cq
import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Pnt2d, gp_Vec
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopTools import TopTools_IndexedMapOfShape

from .part_mesh import _face_samples
from .scene import _curved

KINDS = ("PLANE", "CYLINDER", "CONE", "SPHERE", "TORUS")
FACE_NAMES = [
    *(f"is_{k.lower()}" for k in KINDS), "is_free", "inward", "turn", "log_area", "log_hull", "stretch", "sunk", "level",
    "radius", "length_ratio", "wall", "gap", "convex", "concave", "smooth", "neighbours", "rings", "next_plane", "next_round",
    "next_inward", "next_area", "next_concave", "next_sunk", "tilt",
]  # fmt: skip


class ShapeNumbers:
    """Faces, their neighbours and the kind of edge between them."""

    def __init__(self, shape: cq.Shape) -> None:
        self.shape = shape
        found = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(shape.wrapped, TopAbs_FACE, found)
        self.faces = [cq.Shape.cast(found.FindKey(i)) for i in range(1, found.Extent() + 1)]
        self._index = found
        b = shape.BoundingBox()
        self.low, self.high = np.array([b.xmin, b.ymin, b.zmin]), np.array([b.xmax, b.ymax, b.zmax])
        self.size = float(np.linalg.norm(self.high - self.low))
        self.area = shape.Area()
        self.samples = [_face_samples(f, self.size / 6) for f in self.faces]
        self.links = self._links()

    def _links(self) -> list[list[tuple[int, float, str]]]:
        """For each face: (neighbour, length of the edge, convex, concave or smooth)."""
        sides: dict[int, list[tuple[int, np.ndarray, np.ndarray, float]]] = {}
        edges = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(self.shape.wrapped, TopAbs_EDGE, edges)
        for i, face in enumerate(self.faces):
            walk = TopExp_Explorer(face.wrapped, TopAbs_EDGE)
            while walk.More():
                edge = cq.Shape.cast(walk.Current())
                walk.Next()
                if BRep_Tool.Degenerated_s(edge.wrapped) or BRep_Tool.IsClosed_s(edge.wrapped, face.wrapped):
                    continue
                side = _side(edge, face)
                if side is not None:
                    sides.setdefault(edges.FindIndex(edge.wrapped), []).append((i, *side))
        links: list[list] = [[] for _ in self.faces]
        for rows in sides.values():
            if len(rows) != 2:
                continue
            (a, na, da, long), (b, nb, _, _) = rows
            bend = float(da @ nb)
            angle = float(na @ nb)
            kind = "smooth" if angle > 0.996 else "convex" if bend < 0 else "concave"
            links[a].append((b, long, kind))
            links[b].append((a, long, kind))
        return links

    def matrix(self) -> np.ndarray:
        """One row of numbers for each face."""
        rays = IntCurvesFace_ShapeIntersector()
        rays.Load(self.shape.wrapped, 1e-6)
        own = [self._own(i, rays) for i in range(len(self.faces))]
        position = {n: k for k, n in enumerate(FACE_NAMES)}
        rows = np.zeros((len(self.faces), len(FACE_NAMES)))
        for i, values in enumerate(own):
            for name, v in values.items():
                rows[i, position[name]] = v
        for i, links in enumerate(self.links):
            total = sum(q[1] for q in links) or 1.0
            share = lambda test, links=links, total=total: sum(q[1] for q in links if test(q)) / total
            mean = lambda key, links=links, total=total: sum(q[1] * own[q[0]].get(key, 0.0) for q in links) / total
            extra = {
                "convex": share(lambda q: q[2] == "convex"),
                "concave": share(lambda q: q[2] == "concave"),
                "smooth": share(lambda q: q[2] == "smooth"),
                "neighbours": len({q[0] for q in links}),
                "next_plane": mean("is_plane"),
                "next_round": mean("is_cylinder"),
                "next_inward": mean("inward"),
                "next_area": mean("log_area"),
                "next_sunk": mean("sunk"),
                "next_concave": sum(
                    q[1]
                    * sum(p[1] for p in self.links[q[0]] if p[2] == "concave")
                    / (sum(p[1] for p in self.links[q[0]]) or 1)
                    for q in links
                )
                / total,
            }
            for name, v in extra.items():
                rows[i, position[name]] = v
        return rows

    def _own(self, i: int, rays) -> dict[str, float]:
        face, samples = self.faces[i], self.samples[i]
        kind = face.geomType()
        area = face.Area()
        out = {
            f"is_{kind.lower()}" if kind in KINDS else "is_free": 1.0,
            "log_area": math.log(max(area / self.area, 1e-9)),
            "rings": len(face.innerWires()),
        }
        b = face.BoundingBox()
        spans = sorted([b.xlen, b.ylen, b.zlen])
        out["log_hull"] = math.log(max(area / max(spans[2] * spans[1], 1e-9), 1e-6))
        out["stretch"] = math.log(max(spans[2], 1e-9) / max(spans[1], 1e-3 * spans[2], 1e-9))
        if kind in ("CYLINDER", "CONE", "SPHERE"):
            data = _curved(face)
            out["inward"] = float(data.get("inside", False))
            if "radius" in data:
                out["radius"] = data["radius"] / self.size
        if kind == "CYLINDER":
            radius = data["radius"]
            axis = np.array(data["axis"])
            along = [np.array(v.toTuple()) @ axis for v in face.Vertices()]
            length = max(max(along) - min(along), 1e-9)
            out["length_ratio"] = min(length / radius, 40.0)
            out["turn"] = min(area / (radius * length) / (2 * math.pi), 1.0)
            out["level"] = abs(axis[2])
        if not samples:
            return out
        points, normals = np.array([s[0] for s in samples]), np.array([s[1] for s in samples])
        if kind == "PLANE":
            n = normals[0]
            corners = np.array(
                [
                    [x, y, z]
                    for x in (self.low[0], self.high[0])
                    for y in (self.low[1], self.high[1])
                    for z in (self.low[2], self.high[2])
                ]
            )
            out["sunk"] = max(float((corners @ n).max() - points[0] @ n), 0) / self.size
            out["level"] = abs(n[2])
            out["tilt"] = 1.0 - float(np.abs(n).max())
        else:
            gap = np.minimum(points - self.low, self.high - points).min(axis=1)
            out["sunk"] = float(np.median(gap)) / self.size
        walls, gaps = [], []
        for p, n in list(zip(points, normals, strict=True))[:: max(1, len(points) // 5)]:
            walls.append(_hit(rays, p - n * 1e-5 * self.size, -n, self.size))
            gaps.append(_hit(rays, p + n * 1e-5 * self.size, n, self.size))
        out["wall"], out["gap"] = float(np.median(walls)) / self.size, float(np.median(gaps)) / self.size
        return out


def _hit(rays, start: np.ndarray, way: np.ndarray, far: float) -> float:
    rays.Perform(gp_Lin(gp_Pnt(*map(float, start)), gp_Dir(*map(float, way))), 0, 1.5 * far)
    return min((rays.WParameter(k) for k in range(1, rays.NbPnt() + 1)), default=1.5 * far)


def _side(edge: cq.Edge, face: cq.Face) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Outward normal at the middle of an edge, the way into the face from there, and the length of the edge."""
    curve = BRepAdaptor_Curve(edge.wrapped)
    t = 0.45 * curve.FirstParameter() + 0.55 * curve.LastParameter()
    flat = BRep_Tool.CurveOnSurface_s(edge.wrapped, face.wrapped, 0.0, 1.0)
    if flat is None:
        return None
    uv = gp_Pnt2d()
    flat.D0(t, uv)
    p, du, dv, tangent = gp_Pnt(), gp_Vec(), gp_Vec(), gp_Vec()
    BRep_Tool.Surface_s(face.wrapped).D1(uv.X(), uv.Y(), p, du, dv)
    curve.D1(t, p, tangent)
    n = np.cross([du.X(), du.Y(), du.Z()], [dv.X(), dv.Y(), dv.Z()])
    way = np.array([tangent.X(), tangent.Y(), tangent.Z()])
    if np.linalg.norm(n) < 1e-12 or np.linalg.norm(way) < 1e-12:
        return None
    n = n / np.linalg.norm(n) * (-1 if face.wrapped.Orientation() == TopAbs_REVERSED else 1)
    way = way / np.linalg.norm(way) * (-1 if edge.wrapped.Orientation() == TopAbs_REVERSED else 1)
    return n, np.cross(n, way), edge.Length()


def whole_numbers(numbers: ShapeNumbers, rows: np.ndarray) -> np.ndarray:
    """Numbers of a part that do not change when it is moved, turned or scaled."""
    spans = np.sort(numbers.high - numbers.low)[::-1]
    share = np.exp(rows[:, FACE_NAMES.index("log_area")])
    mix = share @ rows[:, :6]
    volume = numbers.shape.Volume()
    inertia = np.sort(np.linalg.eigvalsh(np.array(cq.Shape.matrixOfInertia(numbers.shape))))
    points = np.array([s[0] for q in numbers.samples for s in q])
    weights = np.concatenate([np.full(len(q), a / max(len(q), 1)) for q, a in zip(numbers.samples, share, strict=True)])
    chosen = np.random.default_rng(1)
    i, j = chosen.choice(len(points), (2, 4000), p=weights / weights.sum())
    distance = np.linalg.norm(points[i] - points[j], axis=1)
    spread = np.histogram(distance / max(np.sqrt(np.mean(distance**2)), 1e-12), bins=12, range=(0, 2.4))[0] / 4000
    at = FACE_NAMES.index
    edges = [
        float(share @ rows[:, at(k)]) for k in ("convex", "concave", "smooth", "inward", "turn", "wall", "gap", "sunk")
    ]
    return np.concatenate(
        [
            [spans[1] / spans[0], spans[2] / spans[0], volume / np.prod(spans), numbers.area / np.sum(spans * np.roll(spans, 1)) / 2],
            inertia[:2] / inertia[2], mix, edges,
            [math.log(len(rows)) / 5, rows[:, at("rings")].sum() / 10, float(np.mean(rows[:, at("inward")]))],
            spread * 2,
        ]
    )  # fmt: skip
