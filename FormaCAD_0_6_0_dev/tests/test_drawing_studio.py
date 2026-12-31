"""Drawings: line lengths, hidden lines, sections, dimensions and files are compared with hand calculations."""

import base64
import io
import math

import ezdxf
import pytest

from workbench.core import InputError
from workbench.drawing_studio import export_drawing, make_drawing
from workbench.drawing_views import Projection, cut_faces, cut_open, hidden_line_curves
from workbench.hole_list import holes_of
from workbench.operations import execute
from workbench.part_store import STORE


def cylinder(key, r, h, at, op="cut"):
    return {"id": key, "op": op, "shape": {"type": "cylinder", "radius": r, "height": h, "at": at}}


def part():
    """100 x 60 x 20 block: a through hole of 12, two blind holes of 8 x 10, a stepped hole 16/9."""
    return {
        "name": "Block",
        "density": 7850,
        "features": [
            {"id": "B", "op": "base", "shape": {"type": "box", "width": 100, "depth": 60, "height": 20}},
            cylinder("T", 6, 20, [20, 30, 0]),
            cylinder("H1", 4, 10, [50, 15, 10]),
            cylinder("H2", 4, 10, [50, 45, 10]),
            cylinder("S1", 4.5, 20, [80, 30, 0]),
            cylinder("S2", 8, 5, [80, 30, 15]),
        ],
    }


VIEWS = [{"id": k, "kind": k} for k in ("front", "top", "left", "iso")]
length = lambda rows: sum(math.dist(*c.points) for c in rows if c.kind == "line")
value = lambda sheet, key: next(v for v in sheet["values"] if v["id"] == key)


def test_hidden_lines_of_the_front_view():
    curves = hidden_line_curves(STORE.of_document(part()).shape, Projection("front"), True)
    assert length([c for c in curves if c.layer == "visible"]) == pytest.approx(2 * (100 + 20))
    # through hole 2 x 20; blind holes lie behind each other 2 x 10 + bottom 8; stepped: 2 x 15 + 2 x 5 + two shoulders
    hidden = 2 * 20 + (2 * 10 + 8) + (2 * 15 + 2 * 5 + 16)
    assert length([c for c in curves if c.layer == "hidden"]) == pytest.approx(hidden, abs=0.05)


def test_top_view_has_the_circles_and_no_hidden_line_under_a_visible_one():
    curves = hidden_line_curves(STORE.of_document(part()).shape, Projection("top"), True)
    circles = sorted((c.radius, c.layer) for c in curves if c.kind == "circle")
    assert circles == [(4.0, "visible"), (4.0, "visible"), (4.5, "visible"), (6.0, "visible"), (8.0, "visible")]
    assert not [c for c in curves if c.kind == "line" and c.layer == "hidden"]


def test_section_area_and_the_removed_half():
    shape = STORE.of_document(part()).shape
    cut = cut_open(shape, "y", 30)
    area = sum(p.area for p in cut_faces(cut, "y", 30, Projection("front")))
    assert area == pytest.approx(100 * 20 - 12 * 20 - 9 * 15 - 16 * 5)
    assert cut.BoundingBox().ymin == pytest.approx(30)
    with pytest.raises(InputError, match="does not meet"):
        cut_open(shape, "y", 90)


def test_holes_are_found_with_depth_and_steps():
    words = sorted(h.words() for h in holes_of(STORE.of_document(part())))
    assert words == ["Ø12 through", "Ø16 × 5 deep, Ø9 through", "Ø8 × 10 deep", "Ø8 × 10 deep"]


def test_automatic_dimensions_and_views_in_line():
    s = make_drawing(part(), {"views": VIEWS, "size": "A2"})
    assert [value(s, f"auto:{k}")["value"] for k in ("width", "height", "depth")] == pytest.approx([100, 20, 60])
    assert {v["text"] for v in s["values"] if ":x:" in v["id"]} == {"20", "50", "80"}
    assert {v["text"] for v in s["values"] if ":y:" in v["id"]} == {"15", "30", "45"}
    assert any(v["text"] == "2× Ø8 × 10 deep" for v in s["values"])
    at = {v["id"]: v["at"] for v in s["views"]}
    assert at["front"][0] == pytest.approx(at["top"][0]) and at["front"][1] == pytest.approx(at["left"][1])
    assert at["top"][1] < at["front"][1]  # first angle: the top view stands below
    third = make_drawing(
        part(), {"views": [{"id": k, "kind": k} for k in ("front", "top", "right")], "projection": "third"}
    )
    at = {v["id"]: v["at"] for v in third["views"]}
    assert at["top"][1] > at["front"][1] and at["right"][0] > at["front"][0]
    assert s["warnings"] == []


def test_dimensions_of_the_user_hold_on_to_edges():
    on = lambda e, at, **k: {"edge": e, "at": at, **k}
    drawing = {
        "views": VIEWS,
        "scale": 0.5,
        "auto_size": False,
        "auto_holes": False,
        "dimensions": [
            {"id": "1", "view": "top", "on": [on("B/z+|T/cylinder", "centre"), on("B/z+|H1/cylinder", "centre")], "way": "along", "place": [0, 0]},
            {"id": "2", "view": "top", "on": [on("B/z+|T/cylinder", "centre"), on("B/z+|H1/cylinder", "centre")], "way": "h", "place": [0, 30]},
            {"id": "3", "view": "top", "on": [on("B/z+|T/cylinder", "circle")], "place": [40, 30], "tolerance": {"kind": "fit", "zone": "H7"}},
            {"id": "4", "view": "front", "on": [on("B/x-|B/y-", "line")], "place": [-60, 0], "tolerance": {"kind": "plus_minus", "value": 0.1}},
            {"id": "5", "view": "front", "on": [on("B/x-|B/y-", "line"), on("B/y-|B/z-", "line")], "place": [-10, 8]},
            {"id": "6", "view": "front", "on": [on("Gone/x-|B/y-", "line")], "place": [0, 0]},
        ],
    }  # fmt: skip
    s = make_drawing(part(), drawing)
    assert value(s, "dim:1")["value"] == pytest.approx(math.hypot(30, 15))
    assert value(s, "dim:2")["text"] == "30"
    assert value(s, "dim:3")["text"] == "Ø12 H7"
    texts = {m["text"] for m in s["marks"] if m["t"] == "text" and m.get("id") == "dim:3"}
    assert "+0.018" in texts and "0" in texts  # ISO 286: H7 at 12 mm is +18 µm
    assert value(s, "dim:4")["text"] == "20 ±0.1"
    assert value(s, "dim:5") == {"id": "dim:5", "value": pytest.approx(90), "text": "90°", "unit": "°"}
    assert s["warnings"] == ["Dimension 6: the edge it holds is not in the model any more"]
    grown = part()
    grown["features"][0]["shape"]["height"] = 35
    assert value(make_drawing(grown, drawing), "dim:4")["text"] == "35 ±0.1"


def test_tolerance_frames_are_checked_against_the_faces():
    line = {"edge": "B/x-|B/z-", "at": "a"}
    base = {
        "views": VIEWS,
        "datums": [{"letter": "A", "view": "front", "on": {"edge": "B/y-|B/z-", "at": "line"}, "place": [0, -30]}],
        "frames": [
            {"id": "1", "kind": "perpendicularity", "value_mm": 0.05, "datums": ["A"], "view": "front", "on": {"edge": "B/x-|B/y-", "at": "line"}, "place": [-70, 20]},
            {"id": "2", "kind": "position", "value_mm": 0.1, "diameter": True, "datums": ["A"], "modifier": "M", "view": "top", "on": {"edge": "B/z+|T/cylinder", "at": "circle"}, "place": [-70, 40]},
        ],
    }  # fmt: skip
    assert make_drawing(part(), base)["warnings"] == []
    base["frames"][1]["datums"] = ["C"]
    assert any("datum C is not defined" in w for w in make_drawing(part(), base)["warnings"])
    base["frames"][0]["on"] = {**line, "at": "nothing"}
    assert any("not in the model" in w for w in make_drawing(part(), base)["warnings"])


def test_hole_table_lists_every_hole():
    s = make_drawing(part(), {"views": VIEWS, "hole_table": True, "size": "A2"})
    texts = [m["text"] for m in s["marks"] if m["t"] == "text"]
    assert {"A1", "A2", "A3", "A4"} <= set(texts) and value(s, "table:top")["value"] == 4


@pytest.mark.parametrize("scale", [1, 0.5, 2])
def test_files_have_the_true_scale(scale):
    drawing = {"views": [{"id": "top", "kind": "top"}], "size": "A1", "scale": scale}
    raw = base64.b64decode(export_drawing(part(), "DXF", drawing)["base64"]).decode()
    doc = ezdxf.read(io.StringIO(raw))
    assert not doc.audit().errors
    radii = sorted(c.dxf.radius for c in doc.modelspace().query('CIRCLE[layer=="VISIBLE"]'))
    assert radii == pytest.approx([r * scale for r in (4, 4, 4.5, 6, 8)])
    sizes = sorted(
        round(d.get_measurement() * d.override().get("dimlfac"), 6) for d in doc.modelspace().query("DIMENSION")
    )
    assert sizes == pytest.approx(sorted([100, 60, 20, 50, 80, 15, 30, 45]))  # sizes of the part at every scale
    import pdfplumber

    raw = base64.b64decode(export_drawing(part(), "PDF", drawing)["base64"])
    with pdfplumber.open(io.BytesIO(raw)) as pdf:
        page = pdf.pages[0]
        assert page.width == pytest.approx(841 * 72 / 25.4, abs=0.01)
        wide = [c["x1"] - c["x0"] for c in page.curves]
        assert any(w == pytest.approx(12 * scale * 72 / 25.4, abs=0.02) for w in wide)
        assert "Block" in page.extract_text()


def test_assembly_sheet_has_list_and_balloons():
    from workbench.studio_operations import _pinned

    asm = _pinned()
    s = make_drawing(
        {"name": "Set"},
        {"subject": "assembly", "views": [*VIEWS, {"id": "s", "kind": "section", "axis": "y", "at": 20}]},
        asm,
    )
    texts = [m["text"] for m in s["marks"] if m["t"] == "text"]
    assert "Plate" in texts and "Pin" in texts and texts.count("1") >= 2
    assert any(a["ref"].get("part") == "pin-1" for v in s["views"] for a in v["anchors"])


def test_workflow_runs_in_the_helper_and_names_the_fault():
    r = execute("cad", "cad.drawing_sheet_live", {"document": part(), "drawing": {"views": VIEWS}})
    assert len(r["marks"]) > 100
    with pytest.raises(InputError, match="does not meet the part"):
        execute(
            "cad",
            "cad.drawing_sheet_live",
            {"document": part(), "drawing": {"views": [{"kind": "section", "axis": "x", "at": 500}]}},
        )


def test_helper_stops_after_its_time():
    from workbench.failures import ResourceLimitExceeded
    from workbench.heavy import HeavyWorker

    worker = HeavyWorker()
    try:
        with pytest.raises(ResourceLimitExceeded, match="Stopped after 1 s"):
            worker.run("subprocess:run", {"args": ["sleep", "20"]}, 1)
        assert worker.run("workbench.core:digest", {"value": 1}, 20)
    finally:
        worker.stop()
