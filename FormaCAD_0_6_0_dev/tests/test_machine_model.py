"""Machine kinematics, travel, contacts, time with jerk, indexed setups and guided five-axis finishing."""

import base64
import math

import numpy as np
import pytest

from workbench.axis_smoothing import ToolBody, plan_guided, read_guide
from workbench.core import InputError
from workbench.indexed_setup import add_setup
from workbench.machine_model import MACHINES, Machine, motion_times, reachable, simulate
from workbench.part_plan import plan_part
from workbench.plan_proof import plan_proof
from workbench.program import plan_program
from workbench.solid_stock import solid_of_shape
from workbench.part_view import view_of
from workbench.trajectory_filter import plan_trajectory

S = math.sqrt(0.5)
SLOPE = {"origin": [60, 25, 20], "normal": [S, 0, S], "x": [-S, 0, S]}
WEDGE = {
    "name": "wedge",
    "features": [
        {"id": "B", "op": "base", "shape": {"type": "box", "width": 60, "depth": 50, "height": 40}},
        {
            "id": "Bev",
            "op": "cut",
            "shape": {"type": "box", "width": 50, "depth": 60, "height": 30, "at": [0, -30, 0], "plane": SLOPE},
        },
        {
            "id": "H",
            "op": "cut",
            "shape": {"type": "cylinder", "radius": 4, "height": 15, "at": [14, 0, -15], "plane": SLOPE},
        },
    ],
}
DOME = {
    "name": "dome",
    "features": [
        {"id": "B", "op": "base", "shape": {"type": "box", "width": 60, "depth": 50, "height": 15}},
        {"id": "D", "op": "add", "shape": {"type": "sphere", "radius": 14, "at": [30, 25, 15]}},
    ],
}


@pytest.fixture(scope="module")
def wedge():
    return {**plan_part(WEDGE, max_setups=1), "machine_model": {"type": "table_ac"}}


@pytest.mark.parametrize("kind", ["table_ac", "head_b_table_c"])
def test_rotary_axes_bring_the_work_direction_to_the_tool(kind):
    m = Machine.read({"type": kind, "travel": {"A": [-120, 120]} if kind == "table_ac" else {}})
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = rng.normal(size=3)
        n[2] = abs(n[2])
        n /= np.linalg.norm(n)
        turn, _, tool = m.matrices(m.angles(n))
        assert turn @ n == pytest.approx(tool, abs=1e-9)


def test_reach_of_the_machines_is_what_their_axes_allow():
    assert reachable({"type": "mill3"}, [0, 0, 1])["reached"] and not reachable({"type": "mill3"}, [0, 1, 0])["reached"]
    four = {"type": "mill4"}
    assert (
        reachable(four, [0, 1, 0])["angles"] == {"A": pytest.approx(90)} and not reachable(four, [1, 0, 0])["reached"]
    )
    # an A travel of -120 to 30 degrees reaches every direction down to 30 degrees below the horizon
    share = reachable({"type": "table_ac"}, step_deg=3)["share"]
    assert share == pytest.approx((1 - math.cos(math.radians(120))) / 2, abs=0.02)


def test_time_of_one_move_agrees_with_the_formula():
    m = Machine.read(
        {"type": "mill3", "dynamics": {"acceleration_mm_s2": 1000, "jerk_mm_s3": 10000, "rapid_mm_min": 60000}}
    )
    points = np.array([[0.0, 0, 0], [500, 0, 0]])
    one = motion_times(points, np.array([6000.0]), np.array([False]), m, np.array([True]))
    # 100 mm/s: each ramp takes v/a + a/j = 0.2 s at half speed on average
    assert one[0] == pytest.approx(0.2 + 0.2 + (500 - 100 * 0.2) / 100, rel=1e-6)


def test_time_of_a_path_lies_between_the_ideal_and_a_careful_trajectory():
    rng = np.random.default_rng(4)
    points = np.vstack([[0, 0, 0], np.cumsum(rng.uniform(-12, 20, (60, 3)), axis=0)])
    m = Machine.read(
        {"type": "mill3", "dynamics": {"acceleration_mm_s2": 3000, "jerk_mm_s3": 40000, "corner_mm": 0.05}}
    )
    mine = motion_times(points, np.full(60, 3000.0), np.zeros(60, bool), m, np.zeros(60, bool)).sum()
    other = plan_trajectory(points.tolist(), 3000, 3000, 40000, 0.05)
    # faster than the feed alone is impossible; the filtered trajectory keeps all limits with one filter for all corners
    assert other["status"] == "planned" and other["unsmoothed_time_s"] < mine < other["duration_s"]


def test_travel_and_contacts_are_reported_at_the_right_operation(wedge):
    good = simulate(wedge, {"type": "mill3"})
    assert good["clear"] and good["seconds"] > good["plain_seconds"]
    small = simulate(wedge, {"type": "mill3", "travel": {"X": [-10, 10]}})
    assert not small["clear"] and {w["axis"] for w in small["warnings"]} == {"X"}
    assert small["warnings"][0]["excess"] == pytest.approx(max(abs(v) for v in small["used"]["X"]) - 10, abs=1e-3)
    clamp = {**wedge, "fixtures": [[[-30, 10, -6], [-10, 40, 75]]]}
    clamp["setups"] = [
        {**s, "fixtures": clamp["fixtures"]} if s["id"] == clamp["setup"] else s for s in clamp["setups"]
    ]
    hit = (
        simulate({**clamp, "safe_z": 100}, {"type": "mill3"})
        if plan_program({**clamp, "safe_z": 100})["moves"]
        else None
    )
    assert hit and any("clamp" in w["text"] for w in hit["warnings"])


def test_axis_values_put_the_tool_tip_back_on_the_path(wedge):
    job = add_setup(wedge, [S, 0, S])
    found = simulate(job, job["machine_model"])
    values = np.frombuffer(base64.b64decode(found["axis_values"]), "<f4").reshape(found["moves"], -1)
    assert found["machine"]["axes"] == ["X", "Y", "Z", "C", "A"]
    assert values[:, 4] == pytest.approx(-45, abs=1e-4) and values[:, 3] == pytest.approx(-90, abs=1e-4)
    m, plan = Machine.read(job["machine_model"]), plan_program(job)
    turn, place, _ = m.matrices((-90.0, -45.0))
    to_base, shift = np.array(found["to_base"]), np.array(found["shift"])
    tools = {t["id"]: t["length_mm"] + t["holder_length_mm"] for t in job["tools"]}
    for k in (0, 5, found["moves"] - 1):
        q = plan["moves"][k]
        tip = turn @ (to_base @ np.array(q["end"]) + shift) + place
        assert values[k, :3] == pytest.approx(tip + [0, 0, tools[q["tool"]]], abs=1e-2)


def test_indexed_setup_drills_square_to_the_slope_and_finishes_the_part(wedge):
    job = add_setup(wedge, [S, 0, S])
    row = next(s for s in job["setups"] if s["id"] == job["setup"])
    assert row["kind"] == "rotary" and row["angles"] == {"C": pytest.approx(-90), "A": pytest.approx(-45)}
    assert [s["kind"] for s in job["setups"]] == ["clamp", "rotary", "clamp"] and job["faces_not_reached"] == []
    assert [o["name"] for o in row["operations"]] == ["Drill ⌀ 8", "Flatten ⌀ 8"]
    found = plan_proof(job, meshes=False)
    assert found["finished"] and found["programs_ok"] and found["remaining_real_mm3"] == 0


def test_directions_out_of_reach_are_refused_with_the_limits(wedge):
    with pytest.raises(InputError, match="no rotary axis"):
        add_setup({**wedge, "machine_model": {"type": "mill3"}}, [1, 0, 0])
    with pytest.raises(InputError, match="cannot reach.*A -20 to 20"):
        add_setup({**wedge, "machine_model": {"type": "table_ac", "travel": {"A": [-20, 20]}}}, [1, 0, 0])
    with pytest.raises(InputError, match="already a setup"):
        add_setup(wedge, [0, 0, 1])
    with pytest.raises(InputError, match="no axis"):
        Machine.read({"type": "mill3", "travel": {"A": [0, 1]}})
    assert set(MACHINES) == {"mill3", "mill4", "table_ac", "head_b_table_c"}


@pytest.mark.parametrize("limit", [30, 75])
def test_guided_axes_keep_the_tilt_limit_the_contact_and_the_clearance(limit):
    m, body = Machine.read({"type": "table_ac"}), ToolBody(3.0, 40.0, 14.0, 45.0)
    found = plan_guided(DOME, "D/sphere", body, m, read_guide({"lead_deg": 10, "largest_tilt_deg": limit}), 2.0, 2.0)
    part = solid_of_shape(view_of(DOME).shape, 0.01, 0.15)
    rows = [q for line in found["passes"] for q in line]
    assert len(rows) > 100 and found["turn_after_deg_mm"] <= found["turn_before_deg_mm"] + 1e-9
    centre = np.array([30, 25, 15])
    for q in rows[::7]:
        axis, tip = np.array(q["axis"]), np.array(q["tcp"])
        assert math.degrees(math.acos(min(axis[2], 1))) <= limit + 1e-3
        # the ball of 3 mm touches the dome of 14 mm
        assert np.linalg.norm(tip + 3 * axis - centre) == pytest.approx(17, abs=1e-6)
        # a point of the holder rim never lies inside the part
        side = np.cross(axis, [1, 0, 0])
        rim = tip + 40 * axis + 14 * side / np.linalg.norm(side)
        assert not _inside(part, rim)
    assert len({round(q["A"], 3) for q in rows}) > 5


def _inside(solid, p):
    return len(solid.ray_cast(tuple(p), (p[0], p[1], p[2] + 1000))) % 2 == 1
