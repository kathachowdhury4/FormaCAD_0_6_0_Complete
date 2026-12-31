"""Bounded rational patch construction and native B-rep operations.

All geometry is in mm. UV trims are polygonal in parameter space, not
polygonal approximations of the resulting three-dimensional surface.
"""

from __future__ import annotations

import base64
import hashlib
import numpy as np
import cadquery as cq
from OCP.gp import gp_Pnt, gp_Pnt2d
from OCP.TColgp import TColgp_Array2OfPnt
from OCP.TColStd import TColStd_Array1OfReal, TColStd_Array1OfInteger, TColStd_Array2OfReal
from OCP.Geom import Geom_BSplineSurface
from OCP.GCE2d import GCE2d_MakeSegment
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_Sewing,
)
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
from OCP.BRepLib import BRepLib
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.TopAbs import TopAbs_IN
from .industrial_geometry import _spline
from .cad import build, mesh, export_shape
from .core import require, number, integer, vector, InputError


def _kernel_surface(spec):
    points = spec["control_points"]
    require(isinstance(points, list) and 2 <= len(points) <= 30, "Patch control count")
    nu, nv = len(points), len(points[0])
    require(2 <= nv <= 30 and all(len(row) == nv for row in points), "Rectangular control net")
    weights = spec["weights"]
    require(len(weights) == nu and all(len(row) == nv for row in weights), "Weight grid")
    poles = TColgp_Array2OfPnt(1, nu, 1, nv)
    w = TColStd_Array2OfReal(1, nu, 1, nv)
    for i, row in enumerate(points, 1):
        for j, p in enumerate(row, 1):
            poles.SetValue(i, j, gp_Pnt(*vector(p, 3, "control point")))
            w.SetValue(i, j, number(weights[i - 1][j - 1], "weight", 1e-8, 1e8))

    def knots(axis, n):
        raw = spec[axis + "_knots"]
        degree = spec[axis + "_degree"]
        _, lo, hi, d = _spline(raw, n, degree, axis)
        vals, mult = np.unique(raw, return_counts=True)
        # OCCT requires interior multiplicity <= degree.
        require(all(m <= d for m in mult[1:-1]), "Discontinuous interior knot")
        k = TColStd_Array1OfReal(1, len(vals))
        m = TColStd_Array1OfInteger(1, len(vals))
        for i, (a, b) in enumerate(zip(vals, mult), 1):
            k.SetValue(i, float(a))
            m.SetValue(i, int(b))
        return k, m, d

    uk, um, ud = knots("u", nu)
    vk, vm, vd = knots("v", nv)
    return Geom_BSplineSurface(poles, w, uk, vk, um, vm, ud, vd)


def _uv_loop(raw, bounds, positive):
    require(isinstance(raw, list) and 3 <= len(raw) <= 100, "Trim polygon size")
    p = np.array([vector(q, 2, "UV trim") for q in raw])
    u0, u1, v0, v1 = bounds
    require(
        np.all(p[:, 0] >= u0) and np.all(p[:, 0] <= u1) and np.all(p[:, 1] >= v0) and np.all(p[:, 1] <= v1),
        "Trim outside patch",
    )
    require(np.min(np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)) > 1e-10, "Degenerate trim edge")
    q = p - p[0]
    area = float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)))
    require(abs(area) > 1e-14, "Degenerate trim area")
    return p if (area > 0) == positive else p[::-1]


def _wire(surface, points):
    maker = BRepBuilderAPI_MakeWire()
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        curve = GCE2d_MakeSegment(gp_Pnt2d(*a), gp_Pnt2d(*b)).Value()
        edge = BRepBuilderAPI_MakeEdge(curve, surface)
        require(edge.IsDone(), "UV edge construction failed")
        maker.Add(edge.Edge())
    require(maker.IsDone(), "UV boundary not connected")
    return maker.Wire()


def _planar_wire(points):
    return cq.Wire.makePolygon([cq.Vector(float(a), float(b), 0) for a, b in points], close=True)


def _face(spec, tol):
    """Validate loops in a planar UV model before mapping to exact surface."""
    try:
        s = _kernel_surface(spec)
        bounds = s.Bounds()
        u0, u1, v0, v1 = bounds
        outer = _uv_loop(spec.get("outer_uv", [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]), bounds, True)
        raw_holes = spec.get("holes_uv", [])
        require(isinstance(raw_holes, list) and len(raw_holes) <= 12, "Trim hole count")
        holes = [_uv_loop(h, bounds, False) for h in raw_holes]
        ow = _planar_wire(outer)
        hw = [_planar_wire(h) for h in holes]
        planar = cq.Face.makeFromWires(ow)
        require(planar.isValid(), "Self-crossing outer trim")
        hole_faces = [cq.Face.makeFromWires(w) for w in hw]
        for i, (h, hf) in enumerate(zip(holes, hole_faces)):
            require(hf.isValid(), "Self-crossing hole")
            require(
                all(
                    BRepClass_FaceClassifier(planar.wrapped, gp_Pnt(float(x), float(y), 0), 1e-9).State() == TopAbs_IN
                    for x, y in h
                ),
                "Hole must be strictly inside exterior",
            )
            require(ow.distance(hw[i]) > 1e-9, "Hole touches or crosses exterior")
            for j in range(i):
                require(hf.distance(hole_faces[j]) > 1e-9, "Overlapping or touching holes")
        require(cq.Face.makeFromWires(ow, hw).isValid(), "Invalid UV trim topology")
        maker = BRepBuilderAPI_MakeFace(s, _wire(s, outer), True)
        for h in holes:
            maker.Add(_wire(s, h))
        require(maker.IsDone(), "Trim face construction failed")
        f = maker.Face()
        require(BRepLib.BuildCurves3d_s(f, tol), "3D trim curve construction failed")
        face = cq.Face(f)
        require(face.isValid() and face.Area() > 1e-12, "Invalid or degenerate trimmed patch")
        return face
    except InputError:
        raise
    except Exception as exc:
        raise InputError("Rational patch or trim kernel rejected input") from exc


def _native(shape):
    raw = export_shape(shape, "BREP")
    require(len(raw) <= 15_000_000, "Native output budget")
    return {"format": "BREP", "encoded": base64.b64encode(raw).decode(), "sha256": hashlib.sha256(raw).hexdigest()}


def trimmed_patch(surface, tolerance_mm=1e-6, display_chord_mm=0.05):
    tol = number(tolerance_mm, "kernel tolerance", 1e-8, 0.001)
    f = _face(surface, tol)
    return {
        "area_mm2": f.Area(),
        "edge_count": len(f.Edges()),
        "wire_count": len(f.Wires()),
        "native_face": _native(f),
        "mesh": mesh(f, display_chord_mm),
        "valid": True,
        "scope": "rational tensor patch with polygonal UV trim and optional holes; no global surface qualification",
    }


def patch_intersection(left, right, tolerance_mm=1e-6, samples_per_edge=21):
    tol = number(tolerance_mm, "kernel tolerance", 1e-8, 0.001)
    n = integer(samples_per_edge, "edge samples", 2, 200)
    a, b = _face(left, tol), _face(right, tol)
    try:
        section = BRepAlgoAPI_Section(a.wrapped, b.wrapped, False)
        section.Approximation(True)
        section.Build()
        require(section.IsDone(), "Patch section failed")
        s = cq.Shape.cast(section.Shape())
        # An area overlap is not an isolated intersection curve.
        common = a.intersect(b)
        overlap = float(common.Area())
        edges = s.Edges()
        require(len(edges) * n <= 20000, "Section sample budget")
        result = []
        for e in edges:
            pts = e.positions(np.linspace(0, 1, n).tolist())
            err = max(
                max(a.distance(cq.Vertex.makeVertex(*p.toTuple())), b.distance(cq.Vertex.makeVertex(*p.toTuple())))
                for p in pts
            )
            result.append(
                {"length_mm": e.Length(), "points_mm": [p.toTuple() for p in pts], "max_sample_residual_mm": err}
            )
        return {
            "curves": result,
            "isolated_points_mm": [
                v.toTuple() for v in s.Vertices() if not any(v.isSame(x) for e in edges for x in e.Vertices())
            ],
            "overlap_area_mm2": overlap,
            "status": "area_overlap_review"
            if overlap > tol**2
            else ("section_curves" if edges else "no_section_curve"),
            "sample_residual_pass": all(row["max_sample_residual_mm"] <= 10 * tol for row in result),
            "scope": "kernel section of bounded trimmed faces; sampled residual only, not certified global tangency or coincidence",
        }
    except InputError:
        raise
    except Exception as exc:
        raise InputError("Patch intersection kernel failed") from exc


def sew_patches(patches, tolerance_mm=1e-5, display_chord_mm=0.1):
    require(isinstance(patches, list) and 2 <= len(patches) <= 30, "Patch sewing count")
    tol = number(tolerance_mm, "sewing tolerance", 1e-8, 0.01)
    faces = [_face(p, min(tol, 1e-3)) for p in patches]
    sewing = BRepBuilderAPI_Sewing(tol)
    for face in faces:
        sewing.Add(face.wrapped)
    sewing.Perform()
    s = cq.Shape.cast(sewing.SewedShape())
    free = sewing.NbFreeEdges()
    multiple = sewing.NbMultipleEdges()
    solid = None
    if free == 0 and multiple == 0 and len(s.Shells()) == 1 and len(s.Faces()) == len(faces):
        candidate = cq.Solid.makeSolid(s.Shells()[0])
        if BRepLib.OrientClosedSolid_s(candidate.wrapped) and candidate.isValid() and candidate.Volume() > 1e-10:
            solid = candidate
    result = {
        "free_edges": free,
        "multiple_edges": multiple,
        "face_count": len(s.Faces()),
        "shell_count": len(s.Shells()),
        "closed_solid": solid is not None,
        "volume_mm3": solid.Volume() if solid else None,
        "mesh": mesh(solid if solid else s, display_chord_mm),
        "scope": "bounded patch sewing; no unrestricted healing or self-intersection certification",
    }
    if solid is not None:
        result["native_solid"] = _native(solid)
    return result


def boolean_partition(left, right, volume_tolerance_mm3=1e-5):
    """Disjoint volumetric partition plus reconstruction conservation checks."""
    tol = number(volume_tolerance_mm3, "volume tolerance", 1e-10, 1.0)
    a = build(left["features"], left.get("parameters"))[0]
    b = build(right["features"], right.get("parameters"))[0]
    try:
        pieces = [a.cut(b), a.intersect(b), b.cut(a)]
        union = a.fuse(b)
        volumes = [float(p.Volume()) for p in pieces]
        va, vb = float(a.Volume()), float(b.Volume())
        vu = float(union.Volume())
        residual = max(abs(va - volumes[0] - volumes[1]), abs(vb - volumes[1] - volumes[2]), abs(vu - sum(volumes)))
        valid = all(p.isValid() or not p.Solids() for p in pieces) and union.isValid()
        overlap = max(
            [
                float(pieces[i].intersect(pieces[j]).Volume())
                for i, j in ((0, 1), (0, 2), (1, 2))
                if volumes[i] > 0 and volumes[j] > 0
            ]
            or [0.0]
        )
        rows = []
        for name, p, v in zip(("left_only", "common", "right_only"), pieces, volumes):
            row = {"region": name, "volume_mm3": v, "solid_count": len(p.Solids())}
            if v > tol and p.isValid():
                row["native_solid"] = _native(p)
            rows.append(row)
        return {
            "regions": rows,
            "union_volume_mm3": vu,
            "balance_error_mm3": residual,
            "mutual_overlap_mm3": overlap,
            "partition_pass": valid and residual <= tol and overlap <= tol,
            "scope": "kernel volumetric Boolean partition; no general topology naming or healing guarantee",
        }
    except InputError:
        raise
    except Exception as exc:
        raise InputError("Boolean partition failed") from exc
