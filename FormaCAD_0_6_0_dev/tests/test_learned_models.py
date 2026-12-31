"""Learned helpers of the machining screens: they must match their source, show errors on unseen data and stay hints."""

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from workbench import rough_learning, shop_values, wear_learning
from workbench.api import application
from workbench.core import InputError
from workbench.cutting_choice import cutting_values
from workbench.cutting_data import MATERIALS
from workbench.face_learning import second_opinion
from workbench.practice_mill_parts import PartMaker
from workbench.program import plan_program
from workbench.tree_model import TreeModel, pack

MODELS = ("faces_model", "rough_time_model", "rough_force_model", "wear_model")


@pytest.mark.parametrize("kind", ["forest", "boosted", "classes"])
def test_the_stored_trees_calculate_the_same_as_their_source(kind):
    ensemble = pytest.importorskip("sklearn.ensemble")
    rng = np.random.default_rng(4)
    x = rng.normal(size=(600, 5)).astype(np.float32).astype(float)
    y = np.sin(x[:, 0]) + x[:, 1] * x[:, 2]
    facts = {"features": list("abcde")}
    if kind == "classes":
        source = ensemble.RandomForestClassifier(12, max_depth=8, random_state=1).fit(x, (y > 0).astype(int))
        assert pack(source, facts).predict(x) == pytest.approx(source.predict_proba(x), abs=1e-6)
        return
    make = {
        "forest": lambda: ensemble.RandomForestRegressor(12, max_depth=8, random_state=1),
        "boosted": lambda: ensemble.GradientBoostingRegressor(n_estimators=40, random_state=1),
    }[kind]
    source = make().fit(x, y)
    assert pack(source, facts).predict(x)[:, 0] == pytest.approx(source.predict(x), abs=1e-6)


@pytest.mark.parametrize("name", MODELS)
def test_every_model_tells_its_data_and_its_error_on_unseen_data(name):
    facts = TreeModel.load(name).facts
    core = facts.get("core_error", facts.get("rule_error"))
    assert (
        facts["trained_on"]
        and facts.get("tests", facts.get("test_faces", 0)) >= 200
        and 0 < facts["learned_error"]
        and 0 < core
    )


def test_a_learned_model_is_used_only_when_it_was_clearly_better():
    """The rule is the same everywhere: learned error at most 0.8 of the core error on unseen data."""
    for name in ("rough_time_model", "rough_force_model"):
        facts = TreeModel.load(name).facts
        rows = np.zeros((1, len(facts["features"])))
        better = facts["learned_error"] <= 0.8 * facts["core_error"]
        assert rough_learning._estimate(name, rows)[1] is better
        if not better:
            assert rough_learning._estimate(name, rows)[0] == pytest.approx(rows[:, -1])
    # the force model is clearly better; after the core was improved the time model is not
    assert (
        TreeModel.load("rough_force_model").facts["learned_error"]
        < 0.2 * TreeModel.load("rough_force_model").facts["core_error"]
    )


def test_the_force_model_is_better_than_the_formula_on_new_settings():
    rng = np.random.default_rng(987)
    core, learned = [], []
    for _ in range(60):
        key, d, z = str(rng.choice(sorted(MATERIALS))), float(rng.choice([6, 8, 10, 12, 16])), int(rng.integers(2, 6))
        m = MATERIALS[key]
        vc, fz = m.vc_mill * rng.uniform(0.5, 1.3), m.fz_share * d * rng.uniform(0.5, 1.6)
        ap, ae = d * rng.uniform(0.15, 1.5), d * rng.uniform(0.1, 0.5)
        true = cutting_values(key, d, z, 3 * d, 4 * d, vc, fz, ap, ae)["peak_force_N"]
        row = np.array([rough_learning.force_row(key, d, z, vc, fz, ap, ae)])
        core.append(abs(math.exp(row[0, -1]) / true - 1))
        learned.append(abs(math.exp(rough_learning._estimate("rough_force_model", row)[0][0]) / true - 1))
    assert np.median(learned) < 0.05 and np.median(learned) < 0.5 * np.median(core)


def _block() -> tuple[dict, list]:
    maker = PartMaker(7)
    maker.pocket()
    part = {"units": "mm", "features": maker.rows[:2]}
    return part, [[-3, -3, 0], [maker.w + 3, maker.d + 3, maker.h + 1]]


def test_the_ranking_ends_in_full_plans():
    part, stock = _block()
    r = rough_learning.rank_roughing(part, stock, "aluminium", choices=400, confirm=2)
    best = r["best"]
    assert best["minutes"] == min(q["minutes"] for q in r["full_plans"])
    v, t = best["values"], best["tool"]
    # the time that is shown is the time of the ordinary planner for the same line
    job = {
        "units": "mm",
        "stock": stock,
        "safe_z": stock[1][2] + 10,
        "rapid": 8000,
        "machine": [[-300, -300, -100], [500, 500, 500]],
        "fixtures": [],
        "part": part,
        "tools": [
            {**t, "id": 1, "rpm": v["rpm"], "feed_mm_min": v["feed_mm_min"], "plunge_mm_min": v["plunge_mm_min"]}
        ],
        "operations": [
            {
                "id": "a",
                "strategy": "rough",
                "tool": 1,
                "stepdown": v["stepdown"],
                "stepover": v["stepover"],
                "allowance": 0.3,
                "floor_allowance": 0.2,
                "depth": 0,
            }
        ],
    }
    assert plan_program(job)["seconds"] / 60 == pytest.approx(best["minutes"], rel=0.02)
    # and the force is the force of the full calculation
    d = t["diameter_mm"]
    full = cutting_values(
        "aluminium", d, t["flutes"], t["flute_mm"], t["length_mm"], math.pi * d * v["rpm"] / 1000,
        v["feed_mm_min"] / v["rpm"] / t["flutes"], v["stepdown"], v["stepover"],
    )  # fmt: skip
    assert full["allowed"] and full["peak_force_N"] == pytest.approx(best["peak_force_N"], rel=1e-6)


def test_the_second_opinion_changes_nothing_and_names_the_differences():
    part, _ = _block()
    r = second_opinion(part)
    assert r["disagree"] == sum(not f["agree"] for f in r["faces"])
    assert all(0 < f["sure"] <= 1.0001 for f in r["faces"])
    floor = next(f for f in r["faces"] if f["face"] == "pocket1/z-")
    assert floor["rules"] == floor["learned"] == "pocket"


def test_wear_forecast_warns_of_unusual_readings_only():
    data = wear_learning.example_series()
    calm = wear_learning.wear_forecast(**data)
    assert 0 < calm["used_share"] <= 1 and calm["held_out"]["tests"] >= 1000
    late = wear_learning.wear_forecast(**wear_learning.example_series(share=1.0))
    assert late["used_share"] > calm["used_share"]
    loads = list(data["loads"])
    loads[-3] *= 1.6
    marked = wear_learning.wear_forecast(loads, data["expected_parts"])["unusual"]
    assert len(loads) - 2 in {u["part"] for u in marked}
    with pytest.raises(InputError, match="parts with a load"):
        wear_learning.wear_forecast([1.0, 2.0], 10)


def test_wear_model_on_new_simulated_tools():
    rng, core, learned = np.random.default_rng(424242), [], []
    for _ in range(80):
        loads, expected, true = wear_learning.simulated_series(rng)
        n = max(int(rng.uniform(0.35, 1.0) * len(loads)), wear_learning.FEWEST)
        if n > len(loads):
            continue
        share = min(n / true, 1.0)
        r = wear_learning.wear_forecast([float(v) for v in loads[:n]], expected)
        core.append(abs(r["core_share"] - share))
        learned.append(abs(r["learned_share"] - share))
    assert np.mean(learned) < np.mean(core)


def test_shop_values_need_enough_jobs_and_beat_the_table_on_left_out_jobs():
    jobs = shop_values.example_jobs(14)
    few = shop_values.shop_values(jobs[: shop_values.FEWEST_JOBS - 1], "steel", 10)
    assert few["used"] == "core" and few["values"] == few["table"]
    r = shop_values.shop_values(jobs, "steel", 10)
    m = MATERIALS["steel"]
    # the made-up shop runs 35 % faster with 20 % less feed
    assert r["used"] == "learned"
    assert r["values"]["vc_m_min"] == pytest.approx(1.35 * m.vc_mill, rel=0.06)
    assert r["values"]["fz_mm"] == pytest.approx(0.8 * m.fz_share * 10, rel=0.08)
    assert "outside" in shop_values.shop_values(jobs, "steel", 60)["reason"]
    rng = np.random.default_rng(2)
    table = [
        {**j, "operations": j["operations"], "tools": [{**t, "rpm": 1000 * m.vc_mill * math.exp(rng.normal(0, 0.1)) / math.pi / t["diameter_mm"]} for t in j["tools"]]}
        for j in jobs
    ]  # fmt: skip
    speed = shop_values.shop_values(table, "steel", 10)
    assert speed["values"]["vc_m_min"] == m.vc_mill


def test_the_service_reads_its_own_stored_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("CADCAM_DATA_DIR", str(tmp_path))
    with TestClient(application("cam")) as c:
        ask = {"material_key": "steel", "diameter_mm": 10.0}
        r = c.post("/api/cutting/shop-values", json=ask).json()["result"]
        assert r["jobs"] == 0 and r["used"] == "core"
        for n in range(shop_values.FEWEST_JOBS):
            assert c.post("/api/projects", json={"data": _stored_job(n)}).status_code == 200
        r = c.post("/api/cutting/shop-values", json=ask).json()["result"]
        assert r["jobs"] == shop_values.FEWEST_JOBS and r["used"] == "learned"
        assert r["values"]["vc_m_min"] == pytest.approx(1.4 * MATERIALS["steel"].vc_mill, rel=0.03)
        assert c.post("/api/cutting/shop-values", json={**ask, "jobs": []}).status_code == 422


def _stored_job(n: int) -> dict:
    """Two facing lines of a shop that cuts steel 40 % faster than the table."""
    m, d = MATERIALS["steel"], (8.0, 10.0, 12.0)[n % 3]
    rpm = round(1.4 * m.vc_mill * 1000 / math.pi / d)
    tool = {
        "id": 1, "kind": "flat_end", "diameter_mm": d, "flute_mm": 30, "length_mm": 40, "holder_radius_mm": 20,
        "flutes": 4, "rpm": rpm, "feed_mm_min": round(4 * rpm * m.fz_share * d), "plunge_mm_min": 200,
    }  # fmt: skip
    face = {"strategy": "face", "tool": 1, "depth": 9, "stepdown": 1, "stepover": d / 2, "allowance": 0.2}
    lines = [{**face, "id": "a"}, {**face, "id": "b", "allowance": 0}]
    return {
        "units": "mm", "name": f"Job {n}", "material": "steel", "stock": [[0, 0, 0], [40, 30, 10]], "safe_z": 20,
        "machine": [[-100, -100, -50], [200, 200, 200]], "fixtures": [], "rapid": 3000,
        "tools": [tool], "operations": lines,
    }  # fmt: skip
