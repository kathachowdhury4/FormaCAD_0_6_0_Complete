"""Hidden-line model projections, view alignment and parametric datum dimensions."""

from __future__ import annotations
import base64
import io
import numpy as np
import cadquery as cq
import ezdxf
from OCP.BRepLib import BRepLib
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.BRepAdaptor import BRepAdaptor_Curve
from .cad import build
from .core import require, number

VIEWS = {
    "front": ((0, -1, 0), (1, 0, 0)),
    "top": ((0, 0, 1), (1, 0, 0)),
    "right": ((1, 0, 0), (0, 1, 0)),
    "isometric": ((1, -1, 1), (1, 1, 0)),
}


def project(document, views=None, deflection_mm=0.05, hidden=True, dimensions=True):
    """Exact OCCT HLR computation, exported as chord-toleranced drawing paths.

    View definitions use an explicit horizontal axis. Dimensions identify the
    projected bounding extents only, not automatic drawing tolerances or PMI.
    """
    shape, _ = build(document["features"], document.get("parameters"))
    names = views or ["front", "top", "right", "isometric"]
    require(
        isinstance(names, list) and 1 <= len(names) <= 4 and len(set(names)) == len(names) and set(names) <= set(VIEWS),
        "View selection",
    )
    tolerance = number(deflection_mm, "drawing deflection", 0.001, 5)
    results = []
    for name in names:
        eye, horizontal = VIEWS[name]
        alg = HLRBRep_Algo()
        alg.Add(shape.wrapped)
        alg.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(), gp_Dir(*eye), gp_Dir(*horizontal))))
        alg.Update()
        alg.Hide()
        converted = HLRBRep_HLRToShape(alg)
        paths = []
        seen = set()
        categories = [
            ("visible", converted.VCompound()),
            ("visible", converted.Rg1LineVCompound()),
            ("visible", converted.OutLineVCompound()),
        ]
        if hidden:
            categories.extend(
                [
                    ("hidden", converted.HCompound()),
                    ("hidden", converted.OutLineHCompound()),
                    ("hidden", converted.Rg1LineHCompound()),
                ]
            )
        for kind, raw in categories:
            if raw.IsNull():
                continue
            BRepLib.BuildCurves3d_s(raw, tolerance / 10)
            for edge in cq.Shape.cast(raw).Edges():
                curve = BRepAdaptor_Curve(edge.wrapped)
                sampler = GCPnts_QuasiUniformDeflection(curve, tolerance)
                require(sampler.IsDone(), "Projected curve discretization failed")
                points = []
                for i in range(1, sampler.NbPoints() + 1):
                    p = sampler.Value(i)
                    points.append([float(p.X()), float(p.Y())])
                if len(points) < 2:
                    continue
                key = tuple(tuple(round(v, 7) for v in p) for p in points)
                canonical = min(key, key[::-1])
                if canonical in seen:
                    continue
                seen.add(canonical)
                paths.append({"kind": kind, "points": points, "curve_type": str(edge.geomType())})
                require(len(paths) <= 30000, "Projected edge budget")
        visible = [p for row in paths if row["kind"] == "visible" for p in row["points"]]
        require(len(visible) > 0, "Projection produced no visible paths")
        lo = np.min(visible, axis=0)
        hi = np.max(visible, axis=0)
        results.append(
            {
                "name": name,
                "paths": paths,
                "bounds_mm": [lo.tolist(), hi.tolist()],
                "dimensions_mm": {"width": float(hi[0] - lo[0]), "height": float(hi[1] - lo[1])}
                if dimensions and name != "isometric"
                else None,
            }
        )
    return {
        "views": results,
        "deflection_mm": tolerance,
        "scope": "exact HLR classification with discretized 2D drawing paths; bounding extents are reference dimensions",
    }


def drawing_sheet(document, views=None, scale=1, spacing_mm=15, deflection_mm=0.05):
    result = project(document, views, deflection_mm)
    scale = number(scale, "drawing scale", 0.001, 100)
    gap = number(spacing_mm, "view spacing", 5, 1000)
    doc = ezdxf.new("R2010")
    doc.units = 4
    doc.layers.new("VISIBLE", dxfattribs={"color": 7})
    if "DASHED" not in doc.linetypes:
        doc.linetypes.new("DASHED", dxfattribs={"description": "Hidden edges", "pattern": [4, 2, -2]})
    doc.layers.new("HIDDEN", dxfattribs={"color": 8, "linetype": "DASHED"})
    doc.layers.new("REFERENCE", dxfattribs={"color": 3})
    msp = doc.modelspace()
    x_offset = gap
    positions = []
    for v in result["views"]:
        lo, hi = np.asarray(v["bounds_mm"])
        width, height = (hi - lo) * scale

        def pos(pt):
            return tuple((np.asarray(pt) - lo) * scale + [x_offset, gap])

        for p in v["paths"]:
            msp.add_lwpolyline([pos(q) for q in p["points"]], dxfattribs={"layer": p["kind"].upper()})
        msp.add_text(v["name"].upper(), dxfattribs={"height": 2.5, "layer": "REFERENCE", "insert": (x_offset, 2)})
        if v["dimensions_mm"]:
            msp.add_text(
                f"{v['dimensions_mm']['width']:.3f} x {v['dimensions_mm']['height']:.3f} REF MM",
                dxfattribs={"height": 2.5, "layer": "REFERENCE", "insert": (x_offset, gap + height + 3)},
            )
        positions.append(
            {"view": v["name"], "origin_mm": [x_offset, gap], "width_mm": float(width), "height_mm": float(height)}
        )
        x_offset += width + gap
    stream = io.StringIO()
    doc.write(stream)
    return {
        "dxf_base64": base64.b64encode(stream.getvalue().encode()).decode(),
        "views": positions,
        "scale": scale,
        "scope": "reference drawing geometry; actual drafting tolerances and inspection plan require approval",
    }
