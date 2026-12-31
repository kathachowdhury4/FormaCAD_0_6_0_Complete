"""Turning from the outline: section, motions, material check, times and program text."""

import copy
import math

import numpy as np
import pytest

from workbench.arc_fit import fit_arcs
from workbench.cam_studio_flows import SHAFT_OUTLINE, example_shaft
from workbench.core import InputError
from workbench.turning_outline import grooves, outline_of, with_corner, without_grooves
from workbench.turning_plan import _seconds, plan_turning, propose_turning, turning_from_part
from workbench.turning_tools import decode_turning


@pytest.fixture(scope="module")
def job():
    out = turning_from_part(example_shaft())
    for o in out["operations"]:
        o["enabled"] = True
    return out


@pytest.fixture(scope="module")
def plan(job):
    return plan_turning(job)


def test_outline_of_the_cad_part_has_the_volume_of_the_part():
    found = outline_of(example_shaft(), "start")
    cone = math.pi * 10 / 3 * (15**2 + 15 * 20 + 20**2)
    solid = math.pi * (100 * 17 + 64 * 3 + 225 * 24 + 400 * 25) + cone + math.pi / 3 * (81 + 90 + 100)
    bore = math.pi * 36 * 30
    assert found["round"] and found["round_volume_mm3"] == pytest.approx(solid - bore, rel=1e-6)
    assert found["outer"][0] == pytest.approx([0, 9]) and found["outer"][-1] == pytest.approx([-80, 20])


def test_groove_is_found_and_bridged():
    outer = with_corner(SHAFT_OUTLINE["outer"])
    (g,) = grooves(outer)
    assert (g["from_z"], g["to_z"], g["bottom_radius"], g["top_radius"]) == pytest.approx((-18, -21, 8, 10))
    assert min(r for z, r in without_grooves(outer, [g]) if -21.01 < z < -17.9) == pytest.approx(10)


def test_the_part_comes_out_right_without_contact(plan):
    assert plan["screen_pass"] and plan["no_overcut"] and plan["finding_count"] == 0
    assert plan["blank_mm3"] == pytest.approx(math.pi * 21**2 * (1 + 89 + 25))
    # material stays only at the bottom of the bore, where the point of the drill and the nose radius end
    assert plan["rest_pieces"] and all(p["z"][1] < -29.5 and p["radius"][1] <= 6.01 for p in plan["rest_pieces"])
    assert plan["remaining_mm3"] < 15


def test_corner_left_by_the_nose_radius_has_the_known_size():
    outline = {"outer": [[0, 10], [-20, 10], [-20, 15], [-40, 15]]}
    found = plan_turning(propose_turning(outline, part_off=False))
    assert found["no_overcut"] and len(found["rest_pieces"]) == 1
    # a round nose of 0.4 mm in a square corner leaves (1 - pi/4) r^2; the insert edge of 93 degrees leaves nothing more
    assert found["rest_pieces"][0]["area_mm2"] == pytest.approx((1 - math.pi / 4) * 0.4**2, rel=0.25)


@pytest.mark.parametrize("controller", ["fanuc_t", "siemens_t"])
def test_program_is_read_back_to_the_planned_motions(job, controller):
    found = plan_turning(job, controller)
    assert found["program"] and "PROPOSAL" in found["program"].splitlines()[0]
    body = "\n".join(found["program"].splitlines()[1:])
    ends = [e for e in decode_turning(body, controller) if e[0] in ("rapid", "feed", "arc", "thread")]
    assert len(ends) == len(found["moves"]) == len(found["line_of_move"])
    for e, m in zip(ends, found["moves"]):
        assert (e[1], e[2]) == pytest.approx(m["to"], abs=0.0011)
        assert (e[0] == "arc") == ("arc" in m)
    assert any("arc" in m for m in found["moves"]) and any(m["kind"] == "thread" for m in found["moves"])


def test_faults_are_found_and_stop_the_program(job):
    near = copy.deepcopy(job)
    near["chuck"]["z_mm"] = -80.5
    found = plan_turning(near)
    assert found["program"] is None and any(o["error"] and "chuck" in o["error"] for o in found["operations"])
    early = copy.deepcopy(job)
    order = early["operations"]
    order.insert(0, order.pop(next(k for k, o in enumerate(order) if o["name"] == "Finish the bore")))
    found = plan_turning(early)
    assert found["finding_count"] and found["program"] is None
    wide = copy.deepcopy(job)
    next(o for o in wide["operations"] if o["strategy"] == "groove")["bottom_diameter_mm"] = 14.0
    found = plan_turning(wide)
    assert not found["no_overcut"]
    assert found["overcut_mm3"] == pytest.approx(math.pi * (64 - 49) * 3, rel=0.01)


def test_time_at_constant_cutting_speed_agrees_with_small_steps():
    a, b, feed, vc, limit = (2.0, 0.0), (30.0, 5.0), 0.2, 180.0, 3000.0
    t = np.linspace(0, 1, 200_001)
    r = a[0] + (b[0] - a[0]) * (t[1:] + t[:-1]) / 2
    rpm = np.minimum(1000 * vc / (2 * math.pi * r), limit)
    want = float((60 * math.dist(a, b) / (len(t) - 1) / (feed * rpm)).sum())
    assert _seconds(np.array([a, b]), "cut", feed, {"vc_m_min": vc}, limit, 1e4) == pytest.approx(want, rel=1e-6)


def test_arcs_replace_chords_within_the_tolerance():
    t = np.linspace(0.2, 2.2, 60)
    points = [(0.0, 0.0), *[(5 + 3 * math.cos(a), 5 + 3 * math.sin(a)) for a in t], (12.0, 3.0)]
    rows = fit_arcs(points)
    arcs = [r for r in rows if "center" in r]
    assert len(rows) <= 4 and len(arcs) == 1 and arcs[0]["center"] == pytest.approx((5, 5), abs=1e-3)
    assert arcs[0]["clockwise"] is False and rows[-1]["to"] == (12.0, 3.0)


def test_corners_of_a_typed_outline():
    rows = with_corner([[0, 5], [0, 10, -1], [-20, 10, 2], [-20, 15], [-30, 15]])
    assert [0.0, 9.0] in [[round(v, 9) for v in p] for p in rows]
    away = [math.dist(p, (-18, 12)) for p in rows if -20 <= p[0] <= -18 and 10 <= p[1] <= 12]
    assert away and away == pytest.approx([2] * len(away), abs=1e-9)
    with pytest.raises(InputError, match="larger than its sides"):
        with_corner([[0, 5], [0, 10, 9], [-20, 10]])


def test_wrong_jobs_are_refused_with_a_reason(job):
    with pytest.raises(InputError, match="thinner"):
        plan_turning({**job, "blank": {**job["blank"], "diameter_mm": 30}})
    with pytest.raises(InputError, match="round faces"):
        outline_of(
            {"features": [{"id": "A", "op": "base", "shape": {"type": "box", "width": 5, "depth": 5, "height": 5}}]}
        )
    wrong = copy.deepcopy(job)
    wrong["operations"][0]["tool"] = next(t["id"] for t in job["tools"] if t["kind"] == "drill")
    assert "needs" in plan_turning(wrong)["operations"][0]["error"]


def test_travel_and_time_of_the_lathe(job, plan):
    assert plan["machine_seconds"] > plan["seconds"] and plan["travel_used"]["X"][1] == pytest.approx(52)
    short = plan_turning({**job, "travel": {"Z": [-50, 200]}})
    assert short["program"] is None and {f["failure"] for f in short["findings"]} == {"axis_limit"}


def test_a_plan_from_a_typed_outline_with_corners():
    job = propose_turning(SHAFT_OUTLINE)
    r = plan_turning(job)
    assert not [o for o in r["operations"] if o["error"]]
    assert r["no_overcut"] and r["overcut_mm3"] < 1
    # the typed corners are in the part: the same outline with sharp corners holds another volume
    sharp = {k: [p[:2] for p in v] for k, v in SHAFT_OUTLINE.items()}
    assert abs(plan_turning(propose_turning(sharp))["part_mm3"] - r["part_mm3"]) > 10
