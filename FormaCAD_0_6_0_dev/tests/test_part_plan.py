"""Recognition of features, the plan of a whole part, and the exact proof with solids."""

import copy
import math

import cadquery as cq
import numpy as np
import pytest

from workbench import heavy_runner as heavy, model_pipeline
from workbench.cam_studio_flows import example_part
from workbench.core import InputError
from workbench.failures import ResourceLimitExceeded
from workbench.part_features import recognise
from workbench.part_plan import plan_part, setup_jobs
from workbench.part_view import turn_matrix, turned, view_of
from workbench.plan_proof import plan_proof
from workbench.program import job_tools, plan_program
from workbench.solid_stock import solid_of_shape, swept
from workbench.program import Path
from workbench.region_paths import Cutter, Mover


def box(w, d, h, at=(0, 0, 0)):
    return {"type": "box", "width": w, "depth": d, "height": h, "at": list(at)}


def pin(r, h, at=(0, 0, 0), **more):
    return {"type": "cylinder", "radius": r, "height": h, "at": list(at), **more}


def cut(name, shape):
    return {"id": name, "op": "cut", "shape": shape}


def corners(name):
    return [[f"{name}/x{a}", f"{name}/y{b}"] for a in "+-" for b in "+-"]


HOUSING = {
    "name": "Bearing housing",
    "features": [
        {"id": "Body", "op": "base", "shape": box(120, 80, 30)},
        cut("Step", box(20, 80, 12, (0, 0, 18))),
        cut("Pocket", box(50, 40, 12, (30, 20, 18))),
        {"id": "PocketR", "op": "fillet", "radius": 6, "edges": corners("Pocket")},
        {"id": "Boss", "op": "add", "shape": pin(8, 8, (55, 40, 18))},
        cut("BossHole", pin(3.4, 16, (55, 40, 10))),
        cut("Slot", box(10, 80, 8, (92, 0, 22))),
        cut("H1", pin(4.5, 30, (10, 12, 0))),
        cut("C1", pin(7.5, 8, (10, 12, 10))),
        cut("T1", pin(2.5, 14, (110, 15, 16))),
        cut("S1", pin(2.75, 30, (110, 40, 0))),
        cut("S1c", {"type": "cone", "radius": 2.75, "top_radius": 5.5, "height": 2.75, "at": [110, 40, 27.25]}),
        cut("Side", pin(4, 15, (0, 0, -15), plane={"origin": [60, 0, 9], "normal": [0, -1, 0], "x": [1, 0, 0]})),
    ],
}


@pytest.fixture(scope="module")
def housing():
    return plan_part(HOUSING)


@pytest.fixture(scope="module")
def proof(housing):
    return plan_proof(housing)


def _by_kind(features):
    out = {}
    for f in features:
        out.setdefault(f.kind, []).append(f)
    return out


def test_every_feature_of_the_housing_is_named_with_its_size():
    found = _by_kind(recognise(view_of(HOUSING)))
    assert {k: len(v) for k, v in found.items()} == {
        "blind_hole": 2,
        "counterbore": 1,
        "countersink": 1,
        "top": 2,
        "level": 1,
        "pocket": 1,
        "boss": 1,
        "slot": 1,
        "step": 1,
        "outline": 1,
    }
    bore = found["counterbore"][0].data
    assert [s["diameter_mm"] for s in bore["steps"]] == pytest.approx([15, 9]) and bore["through"]
    assert {f.data["thread"]["size"] for f in found["blind_hole"]} == {"M6", "M8"}
    pocket = found["pocket"][0]
    assert (pocket.data["length_mm"], pocket.data["width_mm"]) == pytest.approx((50, 40), abs=1e-3)
    assert pocket.top - pocket.bottom == pytest.approx(12) and pocket.data["islands"] == 1
    assert found["slot"][0].data["width_mm"] == pytest.approx(10)


def test_shadow_area_agrees_with_the_drawing():
    view = view_of(HOUSING)
    # above the pocket floor: body without step, pocket with round corners, countersink and thread hole; boss with hole
    pocket = 50 * 40 - (4 - math.pi) * 36
    want = 100 * 80 - pocket - math.pi * (2.75**2 + 2.5**2) + math.pi * (64 - 3.4**2)
    assert view.shadow(18.5).area == pytest.approx(want, rel=2e-4)


def test_a_turned_part_keeps_names_and_outward_normals():
    solid = view_of(turned(HOUSING, (0, 0, -1))).solid
    assert solid.names["Body/z-"][0].normalAt().z == pytest.approx(1)
    assert solid.names["Body/x-"][0].normalAt().x == pytest.approx(-1)
    for axis in ((0, 0, 1), (0, 0, -1), (1, 0, 0), (0, -1, 0), (0.6, 0, 0.8)):
        assert turn_matrix(axis) @ np.array(axis) == pytest.approx([0, 0, 1], abs=1e-12)


def test_plan_uses_three_setups_and_reaches_every_face(housing):
    assert [s["axis"] for s in housing["setups"]] == [[0, 0, 1], [0, 0, -1], [0, -1, 0]]
    assert housing["faces_not_reached"] == []
    names = [o["name"] for s in housing["setups"] for o in s["operations"]]
    for word in ("Rough the part", "Counterbore", "Countersink", "Tap M8", "Finish Slot", "Remove the holding stock"):
        assert any(word in n for n in names), word
    for job in setup_jobs(housing):
        plan = plan_program(job)
        assert plan["screen_pass"] and plan["program"], [o["error"] for o in plan["operations"]]


def test_proof_of_the_housing_agrees_with_hand_calculation(proof):
    assert proof["no_overcut"] and proof["programs_ok"] and not proof["finished"]
    # only the cones of the two core holes stay: a drill point of 140 degrees on a flat floor
    cone = lambda r: math.pi * r**2 * (r / math.tan(math.radians(70))) * 2 / 3
    assert proof["remaining_real_mm3"] == pytest.approx(cone(3.4) + cone(2.5), rel=0.01)
    blank = 124 * 84 * (30 + 1 + 6)
    assert proof["blank_mm3"] == pytest.approx(blank)
    assert proof["removed_mm3"] == pytest.approx(blank - proof["part_mm3"], abs=100)
    assert proof["overcut_mm3"] < proof["skin_mm3"]


def test_planted_faults_change_the_verdict(housing):
    deep = copy.deepcopy(housing)
    floor = next(o for o in deep["operations"] if o["name"].startswith("Finish the outer"))
    floor["allowance"] = 0.0
    hole = next(o for o in deep["operations"] if o["name"] == "Drill ⌀ 9")
    hole["holes"][0] = [12.0, 12.0]
    found = plan_proof(deep, meshes=False)
    assert not found["no_overcut"] and found["overcut_pieces"][0]["near"].startswith(("H1", "C1"))
    lazy = copy.deepcopy(housing)
    for o in lazy["operations"]:
        if "Slot" in o["name"]:
            o["enabled"] = False
    found = plan_proof(lazy, meshes=False)
    assert found["no_overcut"] and found["remaining_real_mm3"] > 5000


def test_sweeps_agree_with_exact_solids_of_the_cad_kernel():
    tool = {"id": 1, "kind": "flat_end", "diameter_mm": 8, "length_mm": 40, "feed_mm_min": 500, "rpm": 3000}
    drill = {**tool, "id": 2, "kind": "drill", "diameter_mm": 6, "tip_angle_deg": 120}
    tools = job_tools({"tools": [tool, drill]})
    cutting = lambda end, op, t: {"kind": "cut", "end": end, "operation": op, "tool": t}
    moves = [
        {**cutting([5, 5, 10], 0, 1), "kind": "rapid"},
        cutting([5, 5, 4], 0, 1),
        cutting([25, 5, 4], 0, 1),
        cutting([25, 20, 2], 0, 1),
        {**cutting([40, 20, 12], 1, 2), "kind": "rapid"},
        cutting([40, 20, 1], 1, 2),
    ]
    got = swept(moves, [5, 5, 10], tools, 10)
    top = 11.0
    column = lambda x, y, z: cq.Solid.makeCylinder(4, top - z, cq.Vector(x, y, z))
    flat = column(5, 5, 4).fuse(column(25, 5, 4), cq.Solid.makeBox(20, 8, top - 4, cq.Vector(5, 1, 4)))
    # the ramp: a round column that moves straight is a prism between its two ends plus both ends
    path = [(1.0, -4.0), (1.0, 4.0)]
    del path
    limit = cq.Solid.makeBox(60, 40, 10, cq.Vector(0, 0, 0))
    block = solid_of_shape(limit)
    ramp = _ramp_volume(4, (5, 4), (20, 2), 10)
    common = flat.intersect(limit).Volume() + ramp
    assert (block ^ got[0]).volume() == pytest.approx(common, rel=2e-3)
    cone = math.pi * 9 * (3 / math.tan(math.radians(60))) / 3
    assert (block ^ got[1]).volume() == pytest.approx(
        math.pi * 9 * (9 - 3 / math.tan(math.radians(60))) + cone, rel=1e-3
    )


def _ramp_volume(r, a, b, top):
    """Extra volume of a sloped move in y beyond the level cut before it, by fine slices in x and y."""
    (y0, z0), (y1, z1) = a, b
    x = np.linspace(-r, r, 2001)
    x = (x[1:] + x[:-1]) / 2
    y = np.linspace(y0 - r, y1 + r, 4001)
    y = (y[1:] + y[:-1]) / 2
    gx, gy = np.meshgrid(x, y, indexing="ij")
    half = np.sqrt(r * r - gx**2)
    last = np.clip(gy + half, y0, y1)
    inside = (gy + half >= y0) & (gy - half <= y1)
    z = np.where(inside, z0 + (z1 - z0) * (last - y0) / (y1 - y0), np.inf)
    before = np.where((gx**2 + (gy - y0) ** 2 <= r * r) | ((gx <= 0) & (np.abs(gy - y0) <= r)), z0, top)
    gain = np.clip(before - np.minimum(before, z), 0, None)
    return float(gain.sum() * (x[1] - x[0]) * (y[1] - y[0]))


def test_free_surface_chamfer_window_and_sharp_corners():
    part = {
        "name": "bracket",
        "features": [
            {"id": "Body", "op": "base", "shape": box(90, 60, 20)},
            {
                "id": "Edge",
                "op": "chamfer",
                "distance": 2,
                "edges": [[f"Body/{s}", "Body/z+"] for s in ("x+", "x-", "y+", "y-")],
            },
            cut("Window", box(25, 18, 20, (15, 30, 0))),
            {"id": "WindowR", "op": "fillet", "radius": 4, "edges": corners("Window")},
            cut("Bowl", {"type": "sphere", "radius": 18, "at": [68, 30, 32]}),
            cut("Under", box(30, 20, 5, (50, 20, 0))),
        ],
    }
    job = plan_part(part)
    kinds = {f["kind"] for s in job["setups"] for f in s["features"]}
    assert {"chamfer", "window", "surface", "pocket"} <= kinds
    found = plan_proof(job, meshes=False)
    assert found["no_overcut"] and found["programs_ok"]
    # the pocket below has four sharp corners; a 2 mm mill leaves (1 - pi/4) r^2 in each
    assert found["remaining_real_mm3"] == pytest.approx(4 * 5 * (1 - math.pi / 4), rel=0.02)


def test_limits_and_refusals():
    with pytest.raises(InputError, match="Material"):
        plan_part(example_part(), material_key="wood")
    with pytest.raises(InputError, match="Holding stock"):
        plan_part(example_part(), grip_mm=0.3)
    two = {
        "features": [
            {"id": "A", "op": "base", "shape": box(5, 5, 5)},
            {"id": "B", "op": "add", "shape": box(5, 5, 5, (20, 0, 0))},
        ]
    }
    with pytest.raises(InputError, match="one solid"):
        plan_part(two)


def test_pipeline_runs_plan_and_proof_with_core_first():
    plan = model_pipeline.run("cam", "cam.part_plan", {"part": example_part()})
    assert plan["selected"] == "core" and [s["step"] for s in plan["steps"]][:2] == ["input", "core"]
    checked = model_pipeline.run("cam", "cam.plan_proof", {"job": plan["result"]})["result"]
    assert checked["no_overcut"] and checked["programs_ok"] and checked["qualified_for_machine"] is False


def test_a_calculation_that_takes_too_long_is_stopped():
    runner = heavy.Runner()
    with pytest.raises(ResourceLimitExceeded, match="stopped after"):
        runner.run("part_plan", {"part": HOUSING}, 0.05)
    with pytest.raises(InputError, match="one solid|features"):
        runner.run("part_plan", {"part": {}}, 60)
    runner.stop()


def test_a_ramp_uses_only_the_first_part_of_a_long_line():
    """6 mm down at 3 degrees need 6 / tan 3 = 114.5 mm of way; a longer ring is not followed all around."""
    ring = np.array([[0, 0], [200, 0], [200, 100], [0, 100], [0, 0]], float)
    path = Path((0, 0, 1))
    Mover(path, Cutter(5.0, 30.0, 1000.0, 300.0, 8000.0, 20.0, 0.0)).ramp(ring, 1.0, -5.0, True)
    points = np.array([path.start, *(m[1] for m in path.moves)])
    flat = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    slope = np.degrees(np.arctan2(-np.diff(points[:, 2]), flat))
    assert flat.sum() == pytest.approx(6 / math.tan(math.radians(3)), rel=1e-6)
    assert slope.max() <= 3.0001 and {m[2] for m in path.moves} == {300.0}
    assert points[-1] == pytest.approx([0, 0, -5])
