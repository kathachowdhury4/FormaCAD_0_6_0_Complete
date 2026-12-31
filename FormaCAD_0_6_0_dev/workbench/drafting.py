"""2-D section drawing exchange and deterministic rectangular dimension annotations."""

from __future__ import annotations
import tempfile
from pathlib import Path
import ezdxf
from .core import number
from .cad import build, properties


def drawing(document, z):
    import cadquery as cq

    s, _ = build(document["features"], document.get("parameters"))
    z = number(z, "section elevation")
    cross = cq.Workplane("XY").newObject([s]).section(z).val()
    doc = ezdxf.new("R2010")
    doc.units = 4
    model = doc.modelspace()
    doc.layers.new("SECTION", dxfattribs={"color": 7})
    doc.layers.new("DIMENSIONS", dxfattribs={"color": 3})
    for e in cross.Edges():
        # Circle and line faithfully exported; curves otherwise sampled with labelled approximation.
        if e.geomType() == "LINE":
            a, b = e.startPoint(), e.endPoint()
            model.add_line((a.x, a.y), (b.x, b.y), dxfattribs={"layer": "SECTION"})
        else:
            pts = [e.positionAt(i / 64) for i in range(65)]
            model.add_lwpolyline([(p.x, p.y) for p in pts], dxfattribs={"layer": "SECTION"})
    parts = properties(s)
    lo, hi = parts["bounds_mm"]
    dim = model.add_linear_dim(
        base=(lo[0], lo[1] - 5),
        p1=(lo[0], lo[1]),
        p2=(hi[0], lo[1]),
        angle=0,
        dimstyle="EZDXF",
        dxfattribs={"layer": "DIMENSIONS"},
    )
    dim.render()
    model.add_text(f"SECTION Z={z:g} mm; nonline curves sampled", dxfattribs={"height": 2}).set_placement(
        (lo[0], hi[1] + 3)
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "section.dxf"
        doc.saveas(path)
        return path.read_bytes()
