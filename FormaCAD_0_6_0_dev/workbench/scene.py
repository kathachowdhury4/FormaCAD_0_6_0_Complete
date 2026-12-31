"""Geometry for the interactive 3D screen: faces and edges that can be selected by name.

The screen receives triangles for each named face, polylines for each named edge and
the sketch plane of each flat face. A click therefore leads to a lasting reference in
the feature list, not to a triangle number.
"""

from __future__ import annotations

import base64
import math

import cadquery as cq
import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools_WireExplorer
from OCP.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location

from .cad import default_x, properties, validate_pmi
from .core import InputError, digest, number, require
from .identity import NamedSolid, named_build

TRIANGLE_LIMIT = 400_000
EDGE_LIMIT = 20_000


def _pack(values: np.ndarray, kind: str) -> str:
    """Little-endian numbers as base64; far smaller and faster than JSON lists."""
    return base64.b64encode(np.ascontiguousarray(values, dtype=kind).tobytes()).decode("ascii")


def _face_triangles(face: cq.Face) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and outward triangles of one face from the mesh stored on the solid."""
    place = TopLoc_Location()
    mesh = BRep_Tool.Triangulation_s(face.wrapped, place)
    if mesh is None:
        return np.empty((0, 3)), np.empty((0, 3), int)
    move = place.Transformation()
    points = [mesh.Node(i).Transformed(move) for i in range(1, mesh.NbNodes() + 1)]
    vertices = np.array([[p.X(), p.Y(), p.Z()] for p in points])
    triangles = np.array([mesh.Triangle(i).Get() for i in range(1, mesh.NbTriangles() + 1)], int) - 1
    if face.wrapped.Orientation() == TopAbs_REVERSED:
        triangles = triangles[:, [0, 2, 1]]
    return vertices, triangles


def _plane(face: cq.Face) -> dict:
    normal = np.array(face.normalAt().toTuple())
    origin = normal * (np.array(face.Center().toTuple()) @ normal)
    return {"origin": origin.tolist(), "normal": normal.tolist(), "x": default_x(normal).tolist()}


def _curved(face: cq.Face) -> dict:
    """Radius and axis of round faces, for dimensions and for drilling."""
    surface = BRepAdaptor_Surface(face.wrapped)
    kind = face.geomType()
    if kind == "CYLINDER":
        body = surface.Cylinder()
    elif kind == "CONE":
        body = surface.Cone()
    elif kind == "SPHERE":
        sphere = surface.Sphere()
        return {"radius": sphere.Radius(), "axis_at": [getattr(sphere.Location(), k)() for k in "XYZ"]}
    else:
        return {}
    axis = body.Axis()
    data = {
        "axis_at": [getattr(axis.Location(), k)() for k in "XYZ"],
        "axis": [getattr(axis.Direction(), k)() for k in "XYZ"],
    }
    if kind == "CYLINDER":
        data["radius"] = body.Radius()
        middle = face.positionAt(
            (surface.FirstUParameter() + surface.LastUParameter()) / 2,
            (surface.FirstVParameter() + surface.LastVParameter()) / 2,
        )
        outward = np.array(face.normalAt(middle).toTuple())
        arm = np.array(middle.toTuple()) - np.array(data["axis_at"])
        data["inside"] = bool(outward @ arm < 0)
    return data


def _polyline(edge: cq.Edge, chord: float) -> np.ndarray:
    kind = edge.geomType()
    if kind == "LINE":
        count = 2
    else:
        count = int(np.clip(math.ceil(edge.Length() / max(chord * 4, 0.2)), 12, 96)) + 1
    return np.array([edge.positionAt(t).toTuple() for t in np.linspace(0, 1, count)])


def _edge_row(name: str, edge: cq.Edge) -> dict:
    row = {"name": name, "type": edge.geomType(), "length": edge.Length()}
    if row["type"] == "CIRCLE":
        circle = BRepAdaptor_Curve(edge.wrapped).Circle()
        row["radius"] = circle.Radius()
        row["center"] = [getattr(circle.Location(), k)() for k in "XYZ"]
    return row


def _loops(face: cq.Face, plane: dict, chord: float) -> list[list[list[float]]]:
    """Outline and holes of a flat face in its own sketch coordinates."""
    origin, x = np.array(plane["origin"]), np.array(plane["x"])
    y = np.cross(plane["normal"], x)
    result = []
    for wire in [face.outerWire(), *face.innerWires()]:
        points: list[np.ndarray] = []
        walk = BRepTools_WireExplorer(wire.wrapped, face.wrapped)
        while walk.More():
            line = _polyline(cq.Edge(walk.Current().Oriented(TopAbs_FORWARD)), chord)
            points.extend(line[:0:-1] if walk.Orientation() == TopAbs_REVERSED else line[:-1])
            walk.Next()
        result.append([[float((p - origin) @ x), float((p - origin) @ y)] for p in points])
    return result


def scene_of(solid: NamedSolid, chord_mm: float = 0.2) -> dict:
    """Triangles, edges and planes of a named solid, ready for the screen."""
    chord = number(chord_mm, "display tolerance", 0.005, 20)
    BRepMesh_IncrementalMesh(solid.shape.wrapped, chord, False, 0.25, True)
    vertices, triangles, faces = [], [], []
    points = count = 0
    for name, group in sorted(solid.names.items()):
        for piece, face in enumerate(group):
            if solid.owner(face)[0] != name:
                continue  # a face with two names is drawn once, under its first name
            v, t = _face_triangles(face)
            kind = face.geomType()
            row = {
                "name": name,
                "piece": piece,
                "pieces": len(group),
                "type": kind,
                "area": face.Area(),
                "center": list(face.Center().toTuple()),
                "first": count,
                "count": len(t),
            }
            if kind == "PLANE":
                row["plane"] = _plane(face)
                row["loops"] = _loops(face, row["plane"], chord)
            else:
                row.update(_curved(face))
            faces.append(row)
            vertices.append(v)
            triangles.append(t + points)
            points += len(v)
            count += len(t)
            require(count <= TRIANGLE_LIMIT, "The model is too detailed for the screen; use a larger display tolerance")
    edges, lines, at = [], [], 0
    for name, edge in solid.edges():
        if name.endswith("|seam") or BRep_Tool.Degenerated_s(edge.wrapped):
            continue
        require(len(edges) < EDGE_LIMIT, "The model has too many edges for the screen")
        line = _polyline(edge, chord)
        edges.append({**_edge_row(name, edge), "first": at, "count": len(line)})
        lines.append(line)
        at += len(line)
    return {
        "faces": faces,
        "edges": edges,
        "vertices": _pack(np.concatenate(vertices), "<f4"),
        "triangles": _pack(np.concatenate(triangles), "<u4"),
        "lines": _pack(np.concatenate(lines) if lines else np.empty((0, 3)), "<f4"),
        "triangle_count": count,
        "chord_mm": chord,
    }


def model_scene(document: dict) -> dict:
    """Regenerate a feature document and return the selectable scene."""
    require(isinstance(document, dict) and "features" in document, "A document with features is needed")
    solid = named_build(document)
    # measured before meshing, because a mesh on the solid would widen the bounding box
    facts = properties(solid.shape, document.get("density"))
    try:
        scene = scene_of(solid, document.get("mesh_tolerance", 0.2))
    except InputError:
        raise
    except Exception as exc:
        raise InputError("The solid was built but cannot be displayed") from exc
    return {
        **scene,
        "properties": facts,
        "history": solid.history,
        "pmi": validate_pmi(document.get("pmi", [])),
        "document_sha256": digest(document),
    }
