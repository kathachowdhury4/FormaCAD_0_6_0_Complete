"""Sheet metal: flat lengths, volumes, places and files against hand calculations."""

import base64
import io
import math

import ezdxf
import numpy as np
import pytest

from workbench.cad import build
from workbench.core import InputError
from workbench.design import single_bend
from workbench.identity import named_build
from workbench.operations import execute
from workbench.sheet_metal import flat_pattern_file, neutral_factor, sheet_metal_part
from workbench.studio_operations import tray


def sheet(flanges=(), cutouts=(), **more):
    row = {"type": "sheet_metal", "thickness": 2, "radius": 3, "k_factor": 0.4, "base": {"width": 80, "depth": 50}}
    return {**row, "flanges": list(flanges), "cutouts": list(cutouts), **more}


def flange(key="F", on="base", edge=1, height=30, **more):
    return {"id": key, "on": on, "edge": edge, "height": height, **more}


def solid(row):
    return build([{"op": "base", "shape": row}])[0]


@pytest.mark.parametrize("angle", [30, 90, 135])
@pytest.mark.parametrize("up", [True, False])
def test_one_bend_matches_the_hand_calculation(angle, up):
    row = sheet([flange(angle=angle, up=up)])
    r = sheet_metal_part(row)
    allowance = math.radians(angle) * (3 + 0.4 * 2)
    assert r["flat"]["size_mm"] == pytest.approx([80 + allowance + 30, 50])
    other = single_bend(50, 80, 30, 2, 3, angle, 0.4)  # the older calculation for a single bend
    assert r["flat"]["size_mm"][0] == pytest.approx(other["flat_length_mm"])
    assert r["folded_volume_mm3"] == pytest.approx(other["geometry"]["volume_mm3"])
    a = math.radians(angle)
    # the outer side ends 5 mm and the inner side 3 mm from the centre of the bend, plus the straight length
    reach = [-q * math.cos(a) + 30 * math.sin(a) for q in (3, 5)]
    box = solid(row).BoundingBox()
    if up:
        assert box.zmax == pytest.approx(2 + 3 + max(reach), abs=1e-6)
    else:
        assert box.zmin == pytest.approx(-3 - max(reach), abs=1e-6)
    assert r["bends"][0]["deduction_mm"] == pytest.approx(2 * 5 * math.tan(a / 2) - allowance)


def test_ninety_degree_flange_stands_at_the_right_place():
    box = solid(sheet([flange()])).BoundingBox()
    assert (box.xmax, box.zmax) == pytest.approx((80 + 3 + 2, 2 + 3 + 30))
    box = solid(sheet([flange(edge=3, up=False)])).BoundingBox()
    assert (box.xmin, box.zmin) == pytest.approx((-(3 + 2), -(3 + 30)))


def test_tray_with_lip_and_hole():
    r = sheet_metal_part(tray(), density=7850)
    allowance = math.pi / 2 * (3 + 0.44 * 2)
    assert r["flat"]["size_mm"] == pytest.approx([100 + 3 * allowance + 30 + 30 + 12, 60])
    bend = math.pi / 4 * (25 - 9) * 60
    volume = (100 + 30 + 30 + 12) * 60 * 2 + 3 * bend - math.pi * 64 * 2
    assert r["folded_volume_mm3"] == pytest.approx(volume)
    assert r["mass_kg"] == pytest.approx(volume * 7850e-9)
    assert r["flat"]["area_mm2"] == pytest.approx((172 + 3 * allowance) * 60 - math.pi * 64)
    assert r["flat"]["cut_length_mm"] == pytest.approx(2 * (172 + 3 * allowance + 60) + 16 * math.pi)
    assert [b["direction"] for b in r["bends"]] == ["up", "up", "up"]


def test_narrow_flange_gets_relief_notches():
    r = sheet_metal_part(sheet([flange(start=10, end=5)], relief={"width": 3, "depth": 6}))
    allowance = math.pi / 2 * 3.8
    assert r["bends"][0]["length_mm"] == pytest.approx(35)
    assert r["flat"]["area_mm2"] == pytest.approx(80 * 50 + 35 * (allowance + 30) - 2 * 3 * 6)
    assert len(r["flat"]["outline"]) == 4 + 4 + 8 - 4  # rectangle, flange and two notches


def test_faults_are_explained():
    with pytest.raises(InputError, match="carries F already"):
        sheet_metal_part(sheet([flange(), flange("G")]))
    with pytest.raises(InputError, match="cuts the bend of F"):
        sheet_metal_part(sheet([flange()], [{"id": "C", "on": "base", "center": [78, 25], "radius": 5}]))
    with pytest.raises(InputError, match="overlaps itself"):
        base = {"points": [[0, 0], [100, 0], [100, 20], [20, 20], [20, 40], [100, 40], [100, 60], [0, 60]]}
        sheet_metal_part(sheet([flange("F", edge=2), flange("G", edge=4)], base=base))
    with pytest.raises(InputError, match="runs into itself"):
        inward = [flange("A", height=60, angle=135), flange("B", edge=3, height=60, angle=135)]
        sheet_metal_part(sheet(inward))
    assert "is short" in sheet_metal_part(sheet([flange(height=4)]))["warnings"][0]


def test_rule_of_din_6935():
    row = {"k_rule": "din6935"}
    assert neutral_factor(row, 2, 2) == pytest.approx(0.325)
    assert neutral_factor(row, 20, 2) == 0.5
    assert neutral_factor(row, 4, 2) == pytest.approx((0.65 + 0.5 * math.log10(2)) / 2)


def test_flat_pattern_file_has_true_sizes_and_layers():
    raw = base64.b64decode(flat_pattern_file(tray())["base64"]).decode()
    doc = ezdxf.read(io.StringIO(raw))
    assert not doc.audit().errors
    space = doc.modelspace()
    outline = np.array([p[:2] for p in space.query("LWPOLYLINE").first.get_points()])
    assert np.ptp(outline, axis=0) == pytest.approx([172 + 3 * math.pi / 2 * 3.88, 60])
    assert space.query("CIRCLE").first.dxf.radius == 8
    assert len(space.query('LINE[layer=="BEND_UP"]')) == 3


def test_sheet_is_an_ordinary_step_with_lasting_face_names():
    steps = lambda h: {
        "features": [
            {
                "id": "S",
                "op": "base",
                "shape": sheet([flange(height=h)], [{"id": "C", "on": "F", "center": [25, 15], "radius": 4}]),
            }
        ]
    }
    a, b = named_build(steps(30)), named_build(steps(44))
    assert set(a.names) == set(b.names)
    assert {"S/base-top", "S/F-bend-inside", "S/F-edge2", "S/hole"} <= set(a.names)
    drilled = steps(30)
    drilled["features"].append({"id": "R", "op": "fillet", "radius": 3, "edges": [["S/F-edge1", "S/F-edge2"]]})
    assert named_build(drilled).shape.Volume() < a.shape.Volume()


def test_workflow():
    r = execute("cad", "cad.sheet_metal_part", {"shape": tray()})
    assert len(r["edges"]) == 2 + 2 + 3 + 3 and r["warnings"] == []
