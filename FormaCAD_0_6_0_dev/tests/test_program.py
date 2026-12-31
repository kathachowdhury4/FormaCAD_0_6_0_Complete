"""Programs with several tools, their screening, posting and the independent material check."""

import base64
import copy
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from workbench.controller_posts import KITS, decode
from workbench.core import InputError
from workbench.industry import example
from workbench.manufacturing import exact_stock
from workbench.cam import path_plan
from workbench.program import Grid, _tool_heights, job_tools, plan_program, propose_job, verify_program, with_defaults

PART = {
    "name": "plate",
    "features": [
        {"id": "B", "op": "base", "shape": {"type": "box", "width": 60, "depth": 40, "height": 15}},
        {"id": "P", "op": "cut", "shape": {"type": "cylinder", "radius": 11, "height": 6, "at": [20, 20, 9]}},
        {"id": "H", "op": "cut", "shape": {"type": "cylinder", "radius": 3, "height": 15, "at": [48, 20, 0]}},
    ],
}


@pytest.fixture(scope="module")
def job():
    return propose_job(PART)


def test_a_proposed_job_makes_the_part(job):
    plan = plan_program(job)
    assert plan["screen_pass"] and plan["tool_changes"] == len(job["tools"]) - 1
    check = verify_program(job)
    assert check["safe"] and check["finished"] and check["gouge_free"], check
    exact = 64 * 44 * 17 - (60 * 40 * 15 - math.pi * 121 * 6 - math.pi * 9 * 15)
    assert check["removed_mm3"] == pytest.approx(exact, rel=0.01)


@pytest.mark.parametrize("controller", sorted(KITS))
def test_each_controller_program_reaches_every_end_point(job, controller):
    plan = plan_program(job, controller)
    if plan["program"] is None:
        assert "controller" in plan["program_note"]
        return
    ends = [np.array(e[1]) for e in decode(plan["program"], controller) if e[0] in ("rapid", "feed")]
    at = 0
    for move in plan["moves"][:: max(1, len(plan["moves"]) // 200)]:
        while at < len(ends) and np.abs(ends[at] - move["end"]).max() > 0.0015:
            at += 1
        assert at < len(ends), move
    lines = plan["line_of_move"]
    assert len(lines) == len(plan["moves"]) and lines == sorted(lines)


def test_material_check_agrees_with_exact_solids():
    row = example(3)
    old = row["cam"]
    exact = exact_stock(row["cad"], old, path_plan(old))
    check = verify_program({**with_defaults(old), "part": row["cad"]}, cell_mm=0.15)
    assert check["removed_mm3"] == pytest.approx(exact["removed_mm3"], rel=0.005)


@pytest.mark.parametrize("ball", [False, True])
def test_swept_heights_match_dense_sampling(ball):
    rng = np.random.default_rng(3)
    grid = Grid(-10, -10, 90, 80, 0.5, 0)
    whole = (slice(0, 90), slice(0, 80))
    x, y = grid.centres(whole)
    for _ in range(25):
        a, b, r = rng.uniform([0, 0, 2], [25, 20, 12]), rng.uniform([0, 0, 2], [25, 20, 12]), rng.uniform(1, 6)
        got = _tool_heights(grid, whole, a, b, r, ball)
        want = np.full((90, 80), np.inf)
        for t in np.linspace(0, 1, 1500):
            c = a + (b - a) * t
            gap = (x - c[0]) ** 2 + (y - c[1]) ** 2
            want = np.minimum(
                want, np.where(gap <= r * r, c[2] + (r - np.sqrt(np.maximum(r * r - gap, 0)) if ball else 0), np.inf)
            )
        both = np.isfinite(got) & np.isfinite(want)
        # at the rim a cell can belong to one side only; there the exact sweep must be the larger one
        assert (np.isfinite(got) | ~np.isfinite(want)).all()
        assert (np.isfinite(got) != np.isfinite(want)).mean() < 0.01
        assert (got[both] <= want[both] + 1e-9).all() and np.quantile(want[both] - got[both], 0.97) < 0.05


def test_planted_faults_are_found(job):
    deep = copy.deepcopy(job)
    deep["operations"] = [
        {"strategy": "pocket", "tool": 1, "boundary": [[5, 5], [35, 5], [35, 35], [5, 35]], "depth": 3, "stepdown": 3}
    ]
    check = verify_program(deep)
    assert not check["gouge_free"] and not check["safe"] and check["gouge_mm"] == pytest.approx(12, abs=0.1)

    clamp = {**job, "fixtures": [[[20, -12, 0], [40, 2, 25]]]}
    plan = plan_program(clamp)
    assert (
        not plan["screen_pass"] and plan["program"] is None and any("fixture" in f["failure"] for f in plan["issues"])
    )

    short = copy.deepcopy(job)
    short["tools"][0].update(flute_mm=2)
    assert any(f["failure"] == "deeper_than_cutting_length" for f in verify_program(short)["findings"])

    stubby = copy.deepcopy(job)
    stubby["tools"][0].update(length_mm=8, flute_mm=8)
    assert any(f["failure"] == "holder_stock_collision" for f in plan_program(stubby)["issues"])

    low = {**job, "machine": [[-3, -3, -10], [70, 50, 200]]}
    assert any(f["failure"] == "axis_limit" for f in plan_program(low)["issues"])


def test_a_bad_operation_does_not_hide_the_others(job):
    rows = [
        *job["operations"],
        {"strategy": "drill", "tool": 1, "holes": [[500, 0]], "depth": 0, "stepdown": 3, "name": "Far"},
        {"strategy": "surface", "tool": 2, "name": "Wrong tool"},
        {"strategy": "five_axis", "tool": 77},
    ]
    plan = plan_program({**job, "operations": rows})
    errors = [o["error"] for o in plan["operations"]]
    assert errors[: len(job["operations"])] == [None] * len(job["operations"])
    assert errors[-3:] == [
        "Hole outside stock",
        "Surface finishing needs an end mill",
        "The tool of this operation is not in the list",
    ]
    assert plan["moves"] and plan["program"] is None


def test_ball_finishing_leaves_no_gouge_on_a_dome():
    part = {
        "features": [
            {"id": "B", "op": "base", "shape": {"type": "box", "width": 40, "depth": 40, "height": 8}},
            {"id": "D", "op": "add", "shape": {"type": "sphere", "radius": 12, "at": [20, 20, 6]}},
        ]
    }
    job = propose_job(part)
    job["tools"].append(
        {
            "id": 5,
            "kind": "ball_end",
            "diameter_mm": 6,
            "length_mm": 45,
            "feed_mm_min": 800,
            "rpm": 8000,
            "holder_radius_mm": 12,
        }
    )
    # the lower half of the ball is an undercut from above, so the dome is finished down to the plate
    job["operations"].append({"strategy": "surface", "tool": 5, "stepover": 0.6, "name": "Finish"})
    check = verify_program(job)
    assert check["gouge_free"] and check["safe"] and check["rest_cells"] < 0.01 * check["grid"][0] * check["grid"][1], {
        k: v for k, v in check.items() if k != "part_height"
    }
    rough = verify_program({**job, "operations": job["operations"][:-1]})
    assert check["rest_mm3"] < 0.5 * rough["rest_mm3"]


@pytest.mark.parametrize("ball", [False, True])
def test_drop_heights_touch_but_never_cut(ball):
    """Tool lowered on a cone and a box: checked against a dense cloud of points on the surface."""
    from workbench.program import _mesh, drop_heights

    part = {
        "features": [
            {"id": "B", "op": "base", "shape": {"type": "box", "width": 30, "depth": 24, "height": 4}},
            {
                "id": "C",
                "op": "add",
                "shape": {"type": "cone", "radius": 7, "top_radius": 2, "height": 6, "at": [13, 12, 4]},
            },
        ]
    }
    vertices, triangles = _mesh(part, 0.01)
    grid = Grid(-4, -4, 48, 40, 0.8, 0)
    tip = drop_heights(grid, vertices, triangles, 3.0, ball)
    rng = np.random.default_rng(1)
    p = vertices[triangles]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    pick = rng.choice(len(p), 150_000, p=area / area.sum())
    s, t = np.sort(rng.random((2, len(pick))), axis=0)
    cloud = np.concatenate(
        [p[pick, 0] * s[:, None] + p[pick, 1] * (t - s)[:, None] + p[pick, 2] * (1 - t)[:, None], vertices]
    )
    worst = 0.0
    for i in range(0, 48, 3):
        for j in range(0, 40, 3):
            x, y, _ = grid.point(i, j, 0)
            gap = np.hypot(cloud[:, 0] - x, cloud[:, 1] - y)
            near = gap <= 3.0
            if not near.any():
                continue
            low = (cloud[near, 2] + (np.sqrt(9 - gap[near] ** 2) - 3 if ball else 0)).max()
            assert tip[i, j] >= low - 1e-6
            worst = max(worst, tip[i, j] - low)
    assert worst < 0.25


def test_five_axis_tip_and_ball_centre_follow_the_face():
    part = example(3)["cad"]
    job = propose_job(part)
    job["tools"].append(
        {
            "id": 5,
            "kind": "ball_end",
            "diameter_mm": 8,
            "length_mm": 60,
            "feed_mm_min": 800,
            "rpm": 8000,
            "holder_radius_mm": 12,
        }
    )
    job["operations"] = [{"strategy": "five_axis", "tool": 5, "face": "base/z+", "step": 6, "stepover": 5}]
    plan = plan_program(job)
    assert plan["operations"][0]["error"] is None and plan["program"]
    top = max(f["shape"]["height"] for f in part["features"] if f["op"] == "base")
    cuts = [m for m in plan["moves"] if m["kind"] == "cut" and "axis" in m]
    for m in cuts:
        assert np.linalg.norm(m["axis"]) == pytest.approx(1)
        assert m["end"][2] + 4 * m["axis"][2] == pytest.approx(top + 4, abs=1e-6)
    with pytest.raises(InputError, match="vertical tools only"):
        verify_program(job)


def test_older_jobs_with_one_tool_still_work():
    for i in (1, 3, 9):
        old = example(i)["cam"]
        new = plan_program(with_defaults(old))
        before = path_plan(old)
        assert [m["end"] for m in new["moves"][1:]] == [list(m["end"]) for m in before["moves"]]
        assert next(iter(job_tools(old).values())).diameter == old["tool_diameter"]


def test_service_addresses(tmp_path, monkeypatch, job):
    monkeypatch.setenv("CADCAM_DATA_DIR", str(tmp_path))
    from workbench.api import application

    cam = TestClient(application("cam"))
    assert cam.get("/api/example/1").json()["project"]["part"]["features"]
    assert cam.post("/api/program", json={"job": job, "controller": "haas_ngc"}).json()["program"]
    assert cam.post("/api/program/verify", json={"job": job}).json()["safe"]
    saved = cam.post("/api/projects", json={"data": job})
    assert saved.status_code == 200 and saved.json()["revision"] == 1
    wrong = {
        **job,
        "operations": [{"strategy": "drill", "tool": 1, "holes": [[500, 0]], "depth": 0, "stepdown": 3, "name": "Far"}],
    }
    answer = cam.post("/api/projects", json={"data": wrong})
    assert answer.status_code == 422 and "Far" in answer.json()["error"]

    cad = TestClient(application("cad"))
    scene = cad.post("/api/scene", json=PART).json()
    assert {f["name"] for f in scene["faces"]} >= {"B/z+", "P/z-", "H/cylinder"}
    assert cad.post("/api/program", json={"job": job}).status_code in (404, 405)
    step = cad.post("/api/export/step", json=PART).content
    document = cad.post("/api/document/step", json={"base64": base64.b64encode(step).decode(), "name": "plate"}).json()
    again = cad.post("/api/scene", json=document).json()
    assert again["properties"]["volume_mm3"] == pytest.approx(scene["properties"]["volume_mm3"], rel=1e-6)
    assert cad.post("/api/document/step", json={"base64": "bm90IGEgZmlsZQ=="}).status_code == 422
