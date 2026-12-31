"""Turned, swept and lofted sketches, circular and mirrored patterns: volumes by hand."""

import math

import pytest

from workbench.cad import build, measured_volume
from workbench.core import InputError
from workbench.identity import named_build
from workbench.surface_shapes import smooth_path

SQUARE = {"points": [[10, 0], [20, 0], [20, 5], [10, 5]]}
UPRIGHT = {"origin": [0, 0, 0], "normal": [0, -1, 0], "x": [1, 0, 0]}
BLOCK = {"id": "B", "op": "base", "shape": {"type": "box", "width": 60, "depth": 40, "height": 20}}


def body(shape):
    return build([{"id": "S", "op": "base", "shape": shape}])[0]


@pytest.mark.parametrize("angle", [360, 90, 200])
def test_turned_by_the_rule_of_pappus(angle):
    s = body(
        {"type": "turned", "loops": [SQUARE], "axis": {"at": [0, 0], "way": [0, 1]}, "angle": angle, "plane": UPRIGHT}
    )
    assert s.Volume() == pytest.approx(50 * math.radians(angle) * 15)
    if angle == 360:
        b = s.BoundingBox()
        assert (b.xmax, b.zmin, b.zmax) == pytest.approx((20, 0, 5), abs=1e-6)


def test_turned_ring_with_a_hole_and_an_oblique_axis():
    loops = [{"center": [30, 0], "radius": 6}, {"center": [30, 0], "radius": 2}]
    s = body({"type": "turned", "loops": loops, "axis": {"at": [0, 0], "way": [0, 1]}})
    assert s.Volume() == pytest.approx(math.pi * 32 * 2 * math.pi * 30, rel=1e-6)
    s = body({"type": "turned", "loops": [{"center": [30, 0], "radius": 6}], "axis": {"at": [0, 0], "way": [1, 1]}})
    assert s.Volume() == pytest.approx(math.pi * 36 * 2 * math.pi * 30 / math.sqrt(2), rel=1e-6)
    with pytest.raises(InputError, match="both sides of the axis"):
        body({"type": "turned", "loops": [SQUARE], "axis": {"at": [15, 0], "way": [0, 1]}})


def test_swept_along_straight_pieces_and_a_curve():
    loop = {"points": [[-2, -3], [2, -3], [2, 3], [-2, 3]]}
    s = body({"type": "swept", "loops": [loop], "path": [[0, 0, 0], [0, 0, 40], [30, 0, 40]], "smooth": False})
    assert s.Volume() == pytest.approx(24 * 70, rel=1e-6)  # the mitred corner keeps the length of the middle line
    # a slightly bent pipe: cross-section times the length of its middle line (Pappus)
    circle = {"center": [0, 0], "radius": 3}
    row = {
        "type": "swept",
        "loops": [circle, {"center": [0, 0], "radius": 1}],
        "path": [[0, 0, 0], [0, 0, 30], [10, 0, 60]],
    }
    s = body(row)
    assert s.Volume() == pytest.approx(8 * math.pi * smooth_path(row["path"]).Length(), rel=1e-4)
    with pytest.raises(InputError, match="leave the plane"):
        body({**row, "path": [[0, 0, 0], [10, 0, 0]]})


def test_lofted_frustum_and_round_to_square():
    low, high = (
        {"points": [[-20, -20], [20, -20], [20, 20], [-20, 20]]},
        {"points": [[-10, -10], [10, -10], [10, 10], [-10, 10]]},
    )
    s = body({"type": "lofted", "loops": [low], "sections": [{"height": 30, "loop": high}], "ruled": True})
    assert s.Volume() == pytest.approx(30 / 3 * (1600 + 400 + 800))
    s = body({"type": "lofted", "loops": [low], "sections": [{"height": 30, "loop": {"center": [0, 0], "radius": 12}}]})
    b = s.BoundingBox()
    assert (b.zmin, b.zmax) == pytest.approx((0, 30), abs=1e-6)
    assert math.pi * 144 * 30 < s.Volume() < 1600 * 30
    with pytest.raises(InputError, match="follow each other"):
        body(
            {"type": "lofted", "loops": [low], "sections": [{"height": 30, "loop": high}, {"height": 20, "loop": high}]}
        )


def test_surface_bodies_stand_on_faces_and_keep_names():
    boss = {
        "id": "L",
        "op": "add",
        "shape": {
            "type": "lofted",
            "plane": {"face": "B/z+"},
            "loops": [{"center": [30, 20], "radius": 10}],
            "sections": [{"height": 12, "loop": {"center": [30, 20], "radius": 5}}],
        },
    }
    s = named_build({"features": [BLOCK, boss]})
    assert s.shape.Volume() == pytest.approx(48000 + math.pi * 12 / 3 * (100 + 25 + 50))
    assert s.names["L/z+"][0].Center().z == pytest.approx(32)
    groove = {
        "id": "G",
        "op": "cut",
        "shape": {
            "type": "turned",
            "plane": {"face": "B/x+"},
            "loops": [{"points": [[15, 15], [20, 15], [20, 20], [15, 20]]}],
            "axis": {"at": [20, 0], "way": [0, 1]},
        },
    }
    assert named_build({"features": [BLOCK, groove]}).shape.Volume() == pytest.approx(48000 - math.pi * 25 * 5 / 2)


def test_circular_and_mirrored_patterns():
    hole = {"id": "H", "op": "cut", "shape": {"type": "cylinder", "radius": 2, "height": 20, "at": [40, 20, 0]}}
    ring = {
        "id": "R",
        "op": "feature_pattern",
        "source_feature": "H",
        "layout": "circular",
        "count": 6,
        "origin": [30, 20, 0],
        "axis": [0, 0, 1],
    }
    s = named_build({"features": [BLOCK, hole, ring]})
    assert s.shape.Volume() == pytest.approx(48000 - 6 * math.pi * 4 * 20)
    image = {"id": "M", "op": "feature_pattern", "source_feature": "H", "layout": "mirror", "plane": "YZ", "at": 30}
    shape, _ = build([BLOCK, {**hole, "shape": {**hole["shape"], "at": [45, 10, 0]}}, image])
    centres = sorted(round(f.Center().x, 6) for f in shape.Faces() if f.geomType() == "CYLINDER")
    assert centres == [15, 45]
    assert shape.Volume() == pytest.approx(48000 - 2 * math.pi * 4 * 20)


def test_body_mirrored_at_its_side():
    for rows in ([BLOCK], [BLOCK, {"id": "F", "op": "fillet", "radius": 3, "edges": [["B/x-", "B/y-"]]}]):
        before = build(rows)[0].Volume()
        s = build([*rows, {"id": "M", "op": "mirror", "plane": "YZ", "at": 60}])[0]
        assert s.Volume() == pytest.approx(2 * before)
        assert s.BoundingBox().xmax == pytest.approx(120)


def test_bent_pipe_joins_a_disc_with_the_right_volume():
    """The kernel's quick volume of free-form faces is too rough for the balance check; the finer one closes it."""
    row = {
        "type": "swept",
        "plane": {"face": "D/z+"},
        "loops": [{"center": [0, 0], "radius": 15}, {"center": [0, 0], "radius": 11}],
        "path": [[0, 0, 0], [0, 0, 40], [40, 0, 90]],
    }
    disc = {"id": "D", "op": "base", "shape": {"type": "cylinder", "radius": 50, "height": 10}}
    s = named_build({"features": [disc, {"id": "P", "op": "add", "shape": row}]})
    known = math.pi * 25000 + math.pi * 104 * smooth_path(row["path"]).Length()
    assert measured_volume(s.shape) == pytest.approx(known, rel=1e-6)
