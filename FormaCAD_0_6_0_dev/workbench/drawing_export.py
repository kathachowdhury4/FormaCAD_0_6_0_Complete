"""PDF and DXF files from the marks of a drawing sheet. One mm on the sheet is one mm in the file."""

from __future__ import annotations

import io
import math

import ezdxf

from .drawing_marks import CAP, _font

# layer: (line width in mm, dash pattern in mm, DXF colour, DXF line type)
LAYERS = {
    "visible": (0.5, None, 7, "CONTINUOUS"),
    "smooth": (0.18, None, 8, "CONTINUOUS"),
    "hidden": (0.25, (3.0, 1.2), 8, "HIDDEN"),
    "centre": (0.18, (6.0, 1.2, 0.8, 1.2), 1, "CENTER"),
    "cut": (0.35, (6.0, 1.2, 0.8, 1.2), 1, "CENTER"),
    "hatch": (0.13, None, 9, "CONTINUOUS"),
    "dimension": (0.18, None, 5, "CONTINUOUS"),
    "frame": (0.7, None, 7, "CONTINUOUS"),
    "frame_thin": (0.25, None, 7, "CONTINUOUS"),
    "text": (0.25, None, 7, "CONTINUOUS"),
    "label": (0.18, None, 8, "CONTINUOUS"),
}
POINT = 72 / 25.4


def to_pdf(sheet: dict, title: str) -> bytes:
    from reportlab.pdfgen.canvas import Canvas

    stream = io.BytesIO()
    size = (sheet["sheet"]["width"] * POINT, sheet["sheet"]["height"] * POINT)
    canvas = Canvas(stream, pagesize=size, pageCompression=1)
    canvas.setTitle(title)
    canvas.scale(POINT, POINT)
    canvas.setLineCap(1)
    canvas.setLineJoin(1)
    for m in sheet["marks"]:
        width, dash, _, _ = LAYERS[m["layer"]]
        canvas.setLineWidth(width)
        canvas.setDash(*((list(dash), 0) if dash else ([], 0)))
        if m["t"] == "line":
            path = canvas.beginPath()
            path.moveTo(*m["p"][0])
            for p in m["p"][1:]:
                path.lineTo(*p)
            canvas.drawPath(path)
        elif m["t"] == "circle":
            canvas.circle(*m["c"], m["r"])
        elif m["t"] == "arc":
            (x, y), r, (a, b) = m["c"], m["r"], m["a"]
            canvas.arc(x - r, y - r, x + r, y + r, a, b - a)
        elif m["t"] == "fill":
            path = canvas.beginPath()
            path.moveTo(*m["p"][0])
            for p in m["p"][1:]:
                path.lineTo(*p)
            path.close()
            canvas.drawPath(path, stroke=0, fill=1)
        else:
            _pdf_text(canvas, m)
    canvas.showPage()
    canvas.save()
    return stream.getvalue()


def _pdf_text(canvas, m: dict) -> None:
    canvas.saveState()
    canvas.translate(*m["at"])
    canvas.rotate(m["angle"])
    canvas.setFont(_font(), m["size"] * CAP)
    {"start": canvas.drawString, "middle": canvas.drawCentredString, "end": canvas.drawRightString}[m["align"]](
        0, 0, m["text"]
    )
    canvas.restoreState()


def to_dxf(sheet: dict) -> bytes:
    doc = ezdxf.new("R2010", setup=True)
    doc.units = 4
    doc.header["$LTSCALE"] = 0.25
    if "FORMA" not in doc.styles:
        doc.styles.new("FORMA", dxfattribs={"font": "DejaVuSans.ttf"})
    space = doc.modelspace()
    for name, (width, _, color, kind) in LAYERS.items():
        linetype = kind if kind in doc.linetypes else "CONTINUOUS"
        weight = min(ezdxf.lldxf.const.VALID_DXF_LINEWEIGHTS, key=lambda w: abs(w - width * 100))
        doc.layers.new(name.upper(), dxfattribs={"color": color, "linetype": linetype, "lineweight": weight})
    done = set()
    for m in sheet["marks"]:
        if "dim" in m:
            if m["id"] not in done:
                done.add(m["id"])
                _dxf_dimension(space, m["dim"])
            continue
        _dxf_mark(space, m)
    stream = io.StringIO()
    doc.write(stream)
    return stream.getvalue().encode("utf-8")


def _dxf_mark(space, m: dict) -> None:
    layer = {"layer": m["layer"].upper()}
    if m["t"] == "line":
        if len(m["p"]) == 2:
            space.add_line(*m["p"], dxfattribs=layer)
        else:
            space.add_lwpolyline(m["p"], dxfattribs=layer)
    elif m["t"] == "circle":
        space.add_circle(m["c"], m["r"], dxfattribs=layer)
    elif m["t"] == "arc":
        space.add_arc(m["c"], m["r"], *m["a"], dxfattribs=layer)
    elif m["t"] == "fill":
        p = m["p"]
        space.add_solid([p[0], p[1], p[-1], p[-1]] if len(p) == 3 else [p[0], p[1], p[3], p[2]], dxfattribs=layer)
    else:
        from ezdxf.enums import TextEntityAlignment as Align

        row = {**layer, "height": m["size"], "rotation": m["angle"], "style": "FORMA"}
        align = {"start": Align.LEFT, "middle": Align.CENTER, "end": Align.RIGHT}[m["align"]]
        space.add_text(m["text"], dxfattribs=row).set_placement(m["at"], align=align)


def _dxf_dimension(space, d: dict) -> None:
    """A real dimension; its measured value is the size of the part, not the size on paper."""
    text = d["text"] + (f"{{\\H0.73x;\\S{d['upper'] or ' '}^{d['lower'] or ' '};}}" if d["upper"] or d["lower"] else "")
    override = {
        "dimlfac": 1 / d["scale"], "dimtxt": 3.0, "dimasz": 3.0, "dimexe": 1.8, "dimexo": 1.0, "dimtad": 1,
        "dimgap": 0.9, "dimtxsty": "FORMA", "dimblk": "", "dimdec": 3, "dimzin": 8,
    }  # fmt: skip
    space.add_linear_dim(
        base=d["place"], p1=d["a"], p2=d["b"], angle=math.degrees(math.atan2(d["way"][1], d["way"][0])),
        text=text, dimstyle="EZDXF", override=override, dxfattribs={"layer": "DIMENSION"},
    ).render()  # fmt: skip
