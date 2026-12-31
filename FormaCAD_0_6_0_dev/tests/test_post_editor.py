"""Post-processor settings, arcs, the tilted plane, reading back any program, and rest machining."""

import copy
import math

import numpy as np
import pytest

from workbench.cam_studio_flows import example_part
from workbench.controller_posts import KITS
from workbench.core import InputError
from workbench.indexed_setup import add_setup
from workbench.part_plan import plan_part
from workbench.plan_proof import plan_proof
from workbench.post_editor import PostSettings, plane_lines, read_plane, with_arcs
from workbench.program import compare_program, plan_program

OWN = {
    "arcs": True,
    "line_step": 5,
    "decimals": 4,
    "first_lines": ["(CUSTOMER 12)"],
    "last_lines": ["(END OF PART)"],
    "coolant_on": "M7",
    "stop_at_tool": True,
}


@pytest.fixture(scope="module")
def job():
    return plan_part(example_part())


@pytest.mark.parametrize("controller", sorted(KITS))
def test_own_settings_change_the_text_but_not_the_motions(job, controller):
    own = (
        {**OWN, "tool_line": "M6 T{t}"}
        if KITS[controller]["family"] == "iso"
        else {**OWN, "first_lines": ["; CUSTOMER 12"], "last_lines": ["; END OF PART"]}
    )
    mine = plan_program({**job, "post": own}, controller)
    text = mine["program"]
    assert (
        text
        and "NOT RELEASED" in text.split("CUSTOMER")[0]
        and "M7" in text
        and "M1\n" in text
        and "END OF PART" in text
    )
    assert ("M6 T1" in text) == (KITS[controller]["family"] == "iso")
    found = compare_program({**job, "post": own}, text, controller)
    assert found["agrees"] and found["largest_gap_mm"] <= 0.005
    assert len(mine["line_of_move"]) == len(mine["moves"]) and mine["line_of_move"] == sorted(mine["line_of_move"])


def test_arcs_shorten_the_program(job):
    long = plan_program({**job, "post": {"arcs": False, "tool_names": False}})["program"]
    short = plan_program({**job, "post": {"arcs": True, "tool_names": False}})["program"]
    assert "G2 " in short and "G2 " not in long and short.count("\n") < 0.8 * long.count("\n")


def test_every_point_replaced_by_an_arc_lies_on_it():
    t = np.linspace(0, 1.5, 40)
    ops = [{"op": "rapid", "to": [10.0, 0.0, 1.0]}, {"op": "feed", "to": [10.0, 0.0, 0.0], "f": 100}]
    ops += [{"op": "feed", "to": [10 * math.cos(a), 10 * math.sin(a), 0.0], "f": 500} for a in t[1:]]
    out = with_arcs(ops)
    assert (
        [o["op"] for o in out] == ["rapid", "feed", "arc"]
        and out[2]["center"] == pytest.approx([0, 0], abs=1e-3)
        and not out[2]["cw"]
    )


def test_a_changed_program_is_noticed_at_the_right_move(job):
    text = plan_program(job)["program"]
    lines = text.split("\n")
    k = next(i for i, line in enumerate(lines) if line.startswith("G1 X") and i > 60)
    x = float(lines[k].split()[1][1:])
    lines[k] = lines[k].replace(lines[k].split()[1], f"X{x + 0.5:.3f}")
    found = compare_program(job, "\n".join(lines))
    assert not found["agrees"] and 0.004 < found["first_difference"]["gap_mm"] < 0.51
    with pytest.raises(InputError, match="Unreadable|Unknown code|decoded"):
        compare_program(job, text.replace("G1 X", "G77 X", 1))


@pytest.mark.parametrize("line", ["G1 X5", "G0 Z100", "X12.5", "G28 Z0"])
def test_own_lines_must_not_move_an_axis(line):
    with pytest.raises(InputError, match="moves an axis"):
        PostSettings.read({"first_lines": [line]}, "iso")


def test_wrong_settings_are_refused():
    for row, word in (
        ({"decimals": 9}, "decimals"),
        ({"tool_line": "M6"}, "tool number"),
        ({"coolant_on": "M30"}, "another meaning"),
        ({"colour": 1}, "Unknown setting"),
        ({"arcs": True, "decimals": 2}, "three decimals"),
    ):
        with pytest.raises(InputError, match=word):
            PostSettings.read(row, "iso")


@pytest.mark.parametrize("controller", ["fanuc_31i", "siemens_840d", "heidenhain_640"])
def test_plane_commands_describe_the_rotation(controller):
    rng = np.random.default_rng(2)
    cases = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(40)]
    cases = [q * np.sign(np.linalg.det(q)) for q in cases] + [
        np.eye(3),
        np.diag([1.0, -1, -1]),
        np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]]),
    ]
    for turn in cases:
        (first, *_), _ = plane_lines(controller, turn)
        assert np.abs(read_plane(controller, first) - turn).max() < 5e-6


def test_program_of_a_rotary_setup_sets_the_plane_first(job):
    tilted = add_setup({**job, "machine_model": {"type": "table_ac"}}, [0, -0.6, 0.8], with_operations=False)
    drill = next(t["id"] for t in tilted["tools"] if t["kind"] == "drill")
    x, y = tilted["stock"][1][0] / 2, (tilted["stock"][0][1] + tilted["stock"][1][1]) / 2
    top = tilted["stock"][1][2]
    tilted["operations"] = [
        {"id": "h", "name": "Hole", "strategy": "hole", "holes": [[x, y]], "top": top, "depth": top - 5, "tool": drill}
    ]
    for controller, word in (("fanuc_31i", "G68.2"), ("siemens_840d", "CYCLE800"), ("heidenhain_640", "PLANE SPATIAL")):
        found = plan_program(tilted, controller)
        assert found["program"], found["program_note"]
        lines = found["program"].split("\n")
        assert next(i for i, q in enumerate(lines) if word in q) < next(
            i for i, q in enumerate(lines) if "X" in q and "Z" in q and word not in q
        )
        flat = copy.deepcopy(tilted)
        assert compare_program(flat, found["program"], controller)["agrees"]
        without = "\n".join(q for q in lines if word not in q)
        assert not compare_program(flat, without, controller)["agrees"]
    assert "no command for a tilted plane" in plan_program(tilted, "linuxcnc")["program_note"]


def test_rest_machining_takes_only_what_the_larger_tool_left(job):
    slot = {
        "features": [
            {"id": "B", "op": "base", "shape": {"type": "box", "width": 80, "depth": 60, "height": 20}},
            {
                "id": "P",
                "op": "cut",
                "shape": {"type": "box", "width": 8, "depth": 60, "height": 10, "at": [40, 0, 10]},
            },
        ]
    }
    base = {**plan_part(slot, grip_mm=0), "part": slot}
    mill = lambda i, d: {
        "id": i,
        "kind": "flat_end",
        "diameter_mm": d,
        "flute_mm": 30,
        "length_mm": 40,
        "holder_radius_mm": 12,
        "feed_mm_min": 900,
        "rpm": 6000,
    }
    one = {
        **base,
        "tools": [mill(1, 16), mill(2, 6)],
        "operations": [
            {"strategy": "rough", "tool": 1, "allowance": 0.3, "stepdown": 5},
            {"strategy": "rest", "tool": 2, "after_diameter_mm": 16, "allowance": 0.3, "stepdown": 5},
        ],
    }
    one.pop("setups")
    one.pop("setup")
    one.pop("blank")
    found = plan_proof(one, meshes=False)["setups"][0]
    assert found["issues"] == 0 and not found["errors"]
    # the slot is 8 mm wide and 9.8 mm deep below the top allowance; 0.3 mm stay on each wall
    assert found["removed_mm3"]["1"] == pytest.approx(7.4 * 60 * 10, rel=0.03)
