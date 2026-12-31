"""Assemblies on the screen: every expected place, angle, volume and mass is calculated by hand."""

import math
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.assembly_studio import drag_component, repeat_component, solve_assembly
from workbench.core import InputError
from workbench.operations import execute
from workbench.studio_operations import pin, plate


def box(x, y, z, name="Box", **more):
    shape = {"type": "box", "width": x, "depth": y, "height": z}
    return {"document": {"name": name, "features": [{"id": "B", "op": "base", "shape": shape}], **more}}


def mate(kind, a, b, **more):
    side = lambda s: dict(zip(("component", "edge" if "|" in s else "face"), s.split(":")))
    return {"id": f"{kind}-{a}-{b}", "kind": kind, "a": side(a), "b": side(b), **more}


def world(place, point):
    return Rotation.from_rotvec(np.radians(place["turn"])).apply(point) + np.array(place["at"])


BAR = {
    "document": {
        "name": "Bar",
        "features": [
            {"id": "B", "op": "base", "shape": {"type": "box", "width": 100, "depth": 10, "height": 5}},
            {"id": "H", "op": "cut", "shape": {"type": "cylinder", "radius": 2, "height": 5, "at": [10, 5, 0]}},
            {"id": "K", "op": "cut", "shape": {"type": "cylinder", "radius": 2, "height": 5, "at": [90, 5, 0]}},
        ],
    }
}


def test_pin_goes_into_its_hole_and_can_only_turn():
    r = solve_assembly(
        {"plate": {"document": plate()}, "pin": {"document": pin()}},
        [
            {"id": "p", "part": "plate", "fixed": True},
            {"id": "q", "part": "pin", "at": [70, 5, 30], "turn": [40, 9, 0]},
        ],
        [mate("concentric", "p:Hole1/cylinder", "q:Shank1/cylinder"), mate("coincident", "p:Base1/z+", "q:Head1/z-")],
    )
    assert r["solved"] and r["degrees_of_freedom"] == 1
    assert r["freedom"]["q"]["text"] == "Can turn about Z"
    # underside of the head at 20 in the pin, top of the plate at 10
    assert world(r["places"]["q"], [0, 0, 20]) == pytest.approx([20, 20, 10], abs=1e-6)
    assert r["collision_check"]["collisions"] == []  # same diameter, so they only touch
    assert r["explode"]["q"][2] > 20  # the head leaves upwards, not through the plate


@pytest.mark.parametrize(
    "kind,value,check",
    [
        ("distance", 7, lambda p: p([0, 0, 0])[2] == pytest.approx(17, abs=1e-6)),
        ("coincident", 0, lambda p: p([0, 0, 0])[2] == pytest.approx(10, abs=1e-6)),
        ("parallel", 0, lambda p: (p([0, 0, 5]) - p([0, 0, 0])) / 5 == pytest.approx([0, 0, 1], abs=1e-7)),
        ("angle", 60, lambda p: ((p([0, 0, 0]) - p([0, 0, 5])) / 5)[2] == pytest.approx(0.5, abs=1e-7)),
    ],
)
def test_each_mate_between_flat_faces(kind, value, check):
    parts = {"a": box(50, 40, 10), "b": box(20, 20, 5)}
    r = solve_assembly(
        parts,
        [{"id": "a", "part": "a", "fixed": True}, {"id": "b", "part": "b", "at": [5, 5, 40], "turn": [25, -30, 10]}],
        [mate(kind, "a:B/z+", "b:B/z-", value=value)],
    )
    assert r["solved"]
    assert check(lambda q: world(r["places"]["b"], q))
    # flat on flat leaves 3 freedoms, one angle leaves 5, parallel leaves 4
    assert r["degrees_of_freedom"] == {"distance": 3, "coincident": 3, "parallel": 4, "angle": 5}[kind]


def test_part_that_lies_the_wrong_way_round_is_turned():
    r = solve_assembly(
        {"a": box(50, 40, 10), "b": box(20, 20, 5)},
        [{"id": "a", "part": "a", "fixed": True}, {"id": "b", "part": "b", "at": [0, 0, 30]}],
        [mate("coincident", "a:B/z+", "b:B/z+")],
    )
    assert r["solved"]
    p = r["places"]["b"]
    assert world(p, [0, 0, 5])[2] == pytest.approx(10, abs=1e-6)
    assert world(p, [0, 0, 0])[2] == pytest.approx(15, abs=1e-6)


def test_round_edges_meet_at_their_centres_and_axes_keep_a_distance():
    r = solve_assembly(
        {"a": BAR, "b": BAR},
        [{"id": "a", "part": "a", "fixed": True}, {"id": "b", "part": "b", "at": [3, 9, 22], "turn": [5, 0, 60]}],
        [mate("coincident", "a:B/z+|K/cylinder", "b:B/z-|H/cylinder")],
    )
    assert r["solved"] and r["degrees_of_freedom"] == 1
    assert world(r["places"]["b"], [10, 5, 0]) == pytest.approx([90, 5, 5], abs=1e-6)
    r = solve_assembly(
        {"a": BAR, "b": BAR},
        [{"id": "a", "part": "a", "fixed": True}, {"id": "b", "part": "b", "at": [3, 40, 0], "turn": [5, 0, 10]}],
        [mate("distance", "a:H/cylinder", "b:H/cylinder", value=33)],
    )
    p = world(r["places"]["b"], [10, 5, 0]) - [10, 5, 0]
    assert math.hypot(p[0], p[1]) == pytest.approx(33, abs=1e-6)


def test_mates_that_contradict_are_named():
    r = solve_assembly(
        {"a": box(50, 40, 10), "b": box(20, 20, 5)},
        [{"id": "a", "part": "a", "fixed": True}, {"id": "b", "part": "b", "at": [0, 0, 12]}],
        [mate("distance", "a:B/z+", "b:B/z-", value=3), mate("distance", "a:B/z+", "b:B/z-", value=9, aligned=False)],
    )
    assert not r["solved"]
    assert [m["ok"] for m in r["mates"]] == [False, False]
    # the best compromise lies in the middle, 3 mm away from both
    assert [m["off_mm"] for m in r["mates"]] == pytest.approx([3, 3], abs=1e-4)


def crank():
    parts = {"base": box(200, 60, 5), "bar": BAR}
    rows = [
        {"id": "base", "part": "base", "fixed": True, "at": [-10, -5, -5]},
        {"id": "one", "part": "bar"},
        {"id": "two", "part": "bar", "at": [80, 0, 5]},
    ]
    mates = [
        mate("coincident", "base:B/z+", "one:B/z-"),
        # the bar turns about a fixed corner line of the base: distance 0 between axes is a hinge
        mate("coincident", "one:B/z+|K/cylinder", "two:B/z-|H/cylinder"),
    ]
    return parts, rows, mates


def test_drag_keeps_every_mate():
    parts, rows, mates = crank()
    for target in ([150, 60, 10], [40, 90, 10], [-30, 20, 40]):
        r = drag_component(parts, rows, mates, "two", [90, 5, 5], target)
        one, two = r["places"]["one"], r["places"]["two"]
        assert world(one, [90, 5, 5]) == pytest.approx(world(two, [10, 5, 0]), abs=1e-4)
        assert world(one, [0, 0, 0])[2] == pytest.approx(0, abs=1e-4)
        got = world(two, [90, 5, 5])
        assert got[:2] == pytest.approx(target[:2], abs=1e-2)  # the plane is free, so the point arrives
        assert got[2] == pytest.approx(10, abs=1e-4)  # the height is held by the mates


def test_hinge_turns_when_its_end_is_pulled():
    parts = {"a": BAR, "b": BAR}
    rows = [{"id": "a", "part": "a", "fixed": True}, {"id": "b", "part": "b", "at": [0, 0, 5]}]
    mates = [mate("coincident", "a:B/z+|H/cylinder", "b:B/z-|H/cylinder")]
    r = drag_component(parts, rows, mates, "b", [90, 5, 0], [10 + 80 * math.cos(1), 5 + 80 * math.sin(1), 5])
    assert world(r["places"]["b"], [90, 5, 0]) == pytest.approx(
        [10 + 80 * math.cos(1), 5 + 80 * math.sin(1), 5], abs=1e-3
    )
    assert r["places"]["b"]["turn"][2] == pytest.approx(math.degrees(1), abs=1e-3)


def test_free_part_slides_without_turning_and_a_fixed_part_refuses():
    parts = {"a": box(20, 20, 20)}
    rows = [{"id": "a", "part": "a", "fixed": True}, {"id": "b", "part": "a", "at": [50, 0, 0], "turn": [0, 0, 30]}]
    r = drag_component(parts, rows, [], "b", [20, 20, 20], [100, 50, 7])
    assert r["places"]["b"]["turn"] == pytest.approx([0, 0, 30], abs=1e-6)
    assert world(r["places"]["b"], [20, 20, 20]) == pytest.approx([100, 50, 7], abs=1e-4)
    with pytest.raises(InputError, match="is fixed"):
        drag_component(parts, rows, [], "a", [0, 0, 0], [1, 0, 0])


def test_collision_volume_and_stop_in_front_of_the_contact():
    parts = {"a": box(20, 20, 20)}
    rows = [{"id": "a", "part": "a", "fixed": True}, {"id": "b", "part": "a", "at": [15, 10, 0]}]
    r = solve_assembly(parts, rows)
    assert r["collision_check"]["collisions"][0]["volume_mm3"] == pytest.approx(5 * 10 * 20)
    rows[1]["at"] = [60, 0, 0]
    assert drag_component(parts, rows, [], "b", [0, 0, 0], [12, 0, 0])["collisions"] == [["a", "b"]]
    r = drag_component(parts, rows, [], "b", [0, 0, 0], [12, 0, 0], stop_at_contact=True)
    assert r["stopped"] and r["collisions"] == []
    assert r["places"]["b"]["at"][0] == pytest.approx(20, abs=0.15)
    rows[1]["at"] = [20, 0, 0]
    assert solve_assembly(parts, rows)["collision_check"]["collisions"] == []


def test_copy_in_the_same_place_and_part_inside_another_are_collisions():
    parts = {"a": box(20, 20, 20), "s": box(4, 4, 4)}
    rows = [{"id": "a", "part": "a", "fixed": True}, {"id": "b", "part": "a", "at": [50, 0, 0]}]
    assert drag_component(parts, rows, [], "b", [0, 0, 0], [0, 0, 0])["collisions"] == [["a", "b"]]
    rows = [{"id": "a", "part": "a", "fixed": True}, {"id": "b", "part": "s", "at": [50, 0, 0]}]
    assert drag_component(parts, rows, [], "b", [0, 0, 0], [8, 8, 8])["collisions"] == [["a", "b"]]


def test_parts_list_counts_and_weighs():
    steel = box(100, 50, 10, "Plate", density=7850)
    r = solve_assembly(
        {"p": steel, "q": box(10, 10, 10, "Block")},
        [{"id": f"p{i}", "part": "p", "at": [0, 0, 20 * i], "fixed": i == 0} for i in range(3)]
        + [{"id": "q", "part": "q", "at": [200, 0, 0]}],
    )["parts_list"]
    first, second = r["rows"]
    assert (first["quantity"], second["quantity"]) == (3, 1)
    assert first["mass_kg"] == pytest.approx(100 * 50 * 10 * 7850e-9)
    assert r["total_mass_kg"] == pytest.approx(3 * 0.3925)
    assert second["mass_kg"] is None and r["without_material"] == ["Block"]


def test_repeat_in_a_circle_and_a_grid():
    r = repeat_component({"part": "p", "at": [30, 0, 0]}, "circular", 4, [0, 0, 1])["copies"]
    assert [c["at"] for c in r] == [pytest.approx(v, abs=1e-9) for v in ([0, 30, 0], [-30, 0, 0], [0, -30, 0])]
    assert len(repeat_component({"part": "p"}, "grid", 10, [5, 0, 0], 100, [0, 5, 0])["copies"]) == 999


def test_a_thousand_parts_are_solved_and_dragged_in_time():
    parts = {"a": box(10, 10, 10)}
    rows = [{"id": f"c{i}", "part": "a", "at": [12.0 * (i % 40), 12.0 * (i // 40), 0]} for i in range(1200)]
    start = time.perf_counter()
    r = solve_assembly(parts, rows, [], exact_check=True)
    assert r["collision_check"]["collisions"] == [] and r["degrees_of_freedom"] == 7200
    solved = time.perf_counter() - start
    start = time.perf_counter()
    r = drag_component(parts, rows, [], "c0", [0, 0, 0], [4, 0, 0])
    assert r["collisions"] == [["c0", "c1"]]
    assert solved < 20 and time.perf_counter() - start < 2


def test_known_part_is_used_by_its_fingerprint_and_a_lost_face_is_named():
    scene = execute("cad", "cad.part_scene", {"document": plate("Known part")})
    rows = [{"id": "a", "part": "k", "fixed": True}, {"id": "b", "part": "k", "at": [0, 0, 40]}]
    r = solve_assembly({"k": {"sha256": scene["document_sha256"]}}, rows)
    assert r["parts"]["k"]["name"] == "Known part"
    with pytest.raises(InputError, match="not loaded"):
        solve_assembly({"k": {"sha256": "0" * 64}}, rows)
    with pytest.raises(InputError, match="Gone/z.* is not on Known part"):
        solve_assembly({"k": {"document": plate("Known part")}}, rows, [mate("coincident", "a:Gone/z+", "b:Base1/z-")])
