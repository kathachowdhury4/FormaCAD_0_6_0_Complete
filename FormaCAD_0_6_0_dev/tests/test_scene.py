"""The scene for the 3D screen: selectable names, sketch planes and direct changes."""

import base64

import numpy as np
import pytest
import shapely

from workbench.cad import build
from workbench.core import InputError
from workbench.identity import named_build
from workbench.industry import example
from workbench.scene import model_scene

BLOCK = {"id": "B", "op": "base", "shape": {"type": "box", "width": 60, "depth": 40, "height": 20}}


def numbers(text, kind):
    return np.frombuffer(base64.b64decode(text), kind).reshape(-1, 3)


def mesh_volume(scene):
    v, t = numbers(scene["vertices"], "<f4").astype(float), numbers(scene["triangles"], "<u4")
    return np.einsum("ij,ij->i", v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])).sum() / 6


@pytest.mark.parametrize("industry", range(1, 52))
def test_every_example_is_closed_and_outlines_match_the_faces(industry):
    document = example(industry)["cad"]
    scene = model_scene(document)
    exact = build(document["features"])[0].Volume()
    assert scene["properties"]["volume_mm3"] == pytest.approx(exact, rel=1e-9)
    assert mesh_volume(scene) == pytest.approx(exact, rel=0.01)
    assert sum(f["count"] for f in scene["faces"]) == scene["triangle_count"]
    for face in scene["faces"]:
        if face["type"] == "PLANE":
            shape = shapely.Polygon(face["loops"][0], face["loops"][1:])
            assert shape.is_valid and shape.area == pytest.approx(face["area"], rel=0.02)


@pytest.mark.parametrize(
    "face,size", [("B/x+", (67, 40, 20)), ("B/x-", (67, 40, 20)), ("B/y+", (60, 47, 20)), ("B/z-", (60, 40, 27))]
)
def test_push_pull_keeps_all_face_names(face, size):
    names = set(named_build({"features": [BLOCK]}).names)
    for d in (7, -7):
        solid = named_build({"features": [BLOCK, {"id": "P", "op": "push_pull", "face": face, "distance": d}]})
        assert set(solid.names) == names
        grown = np.prod(size) if d > 0 else 2 * 60 * 40 * 20 - np.prod(size)
        assert solid.shape.Volume() == pytest.approx(grown)


def test_sketch_on_a_face_follows_the_face():
    boss = {
        "id": "S",
        "op": "add",
        "shape": {
            "type": "profile",
            "height": 8,
            "plane": {"face": "B/z+"},
            "loops": [{"center": [12, 12], "radius": 5}, {"center": [12, 12], "radius": 2}],
        },
    }
    for height in (20, 35):
        block = {**BLOCK, "shape": {**BLOCK["shape"], "height": height}}
        solid = named_build({"features": [block, boss]})
        assert solid.names["S/z+"][0].Center().z == pytest.approx(height + 8)
        assert solid.shape.Volume() == pytest.approx(60 * 40 * height + np.pi * 21 * 8)


@pytest.mark.parametrize("face,axis", [("B/x+", 0), ("B/x-", 0), ("B/y+", 1), ("B/y-", 1), ("B/z+", 2), ("B/z-", 2)])
def test_a_cut_goes_into_the_material_on_every_side(face, axis):
    centre = named_build({"features": [BLOCK]}).plane_of(face)
    middle = np.array([30, 20, 10]) - np.array(centre["origin"])
    x = np.array(centre["x"])
    y = np.cross(centre["normal"], x)
    cut = {
        "id": "C",
        "op": "cut",
        "shape": {
            "type": "profile",
            "height": 5,
            "reverse": True,
            "plane": {"face": face},
            "loops": [{"center": [float(middle @ x), float(middle @ y)], "radius": 3}],
        },
    }
    solid, _ = build([BLOCK, cut])
    assert solid.Volume() == pytest.approx(48000 - np.pi * 9 * 5)


def test_moved_tools_stay_with_the_body():
    """A pattern after a move repeats the hole at its moved place."""
    hole = {"id": "H", "op": "cut", "shape": {"type": "cylinder", "radius": 3, "height": 20, "at": [10, 10, 0]}}
    rows = [
        BLOCK,
        hole,
        {"id": "T", "op": "translate", "delta": [100, 0, 0]},
        {
            "id": "L",
            "op": "feature_pattern",
            "source_feature": "H",
            "layout": "linear",
            "pitch": [15, 0, 0],
            "count": 3,
        },
    ]
    want = 48000 - 3 * np.pi * 9 * 20
    assert build(rows)[0].Volume() == pytest.approx(want)
    rounded = [*rows, {"id": "F", "op": "fillet", "radius": 2, "edges": [["B/x-", "B/z+"]]}]
    assert build(rounded)[0].Volume() == pytest.approx(want - 40 * 4 * (1 - np.pi / 4))


def test_faults_name_the_step():
    with pytest.raises(InputError, match="Step P: Unresolved face reference B/top"):
        model_scene({"features": [BLOCK, {"id": "P", "op": "push_pull", "face": "B/top", "distance": 5}]})
    with pytest.raises(InputError, match="Step P"):
        model_scene({"features": [BLOCK, {"id": "P", "op": "push_pull", "face": "B/z+", "distance": -20}]})
    with pytest.raises(InputError, match="Step F"):
        model_scene({"features": [BLOCK, {"id": "F", "op": "fillet", "radius": 50, "edges": [["B/x-", "B/z+"]]}]})
