"""Learned helpers: held-out errors, honest choice between core and learned model, and refusals."""

import json
import math

import numpy as np
import pytest

from workbench import learned_shapes as ls
from workbench import quick_estimate as qe
from workbench.core import InputError
from workbench.face_numbers import FACE_NAMES, ShapeNumbers, whole_numbers
from workbench.forest import Forest
from workbench.identity import named_build
from workbench.industry import example
from workbench.operations import execute
from workbench.part_search import part_numbers
from workbench.practice_pairs import practice_pair
from workbench.practice_parts import LABELS, label_of, practice_part
from workbench.studio_operations import _learn, pin, plate


# -- quick estimate ------------------------------------------------------------------------------
def test_a_power_law_stays_with_the_core_model():
    x = np.log(np.random.default_rng(0).uniform(5, 20, (20, 2)))
    m = qe._best_model(x, 3 + x @ [-2, 0.5])
    assert m["used"] == "core" and m["held_out_error"]["core"] < 1e-6
    assert m["law"] == pytest.approx([3, -2, 0.5], abs=1e-5)


def test_the_learned_model_wins_only_with_a_smaller_unseen_error():
    r = np.random.default_rng(1)
    x = np.log(r.uniform(5, 20, (30, 1)))
    m = qe._best_model(x, np.sin(6 * x[:, 0]))
    assert m["used"] == "learned" and m["held_out_error"]["learned"] < 0.8 * m["held_out_error"]["core"]
    noise = qe._best_model(x, x[:, 0] + r.normal(0, 0.05, 30))
    assert noise["used"] == "core"  # noise gives the learned model no advantage


def test_estimate_against_the_solver_on_a_beam():
    case = {**_learn()["case"]}
    rows = [{"name": "h", "path": "parameters.h", "low": 6, "high": 14}]
    assert execute("cad", "ai.learn_estimate", {"case": case, "variables": rows, "runs": 12})["models"] is None
    model = json.loads(
        json.dumps(execute("cad", "ai.learn_estimate", {"case": case, "variables": rows, "runs": 12, "consent": True}))
    )
    for h in (7.3, 11.1):
        guess = qe.estimate(model, case, {"h": h})
        document = {**case["document"], "parameters": {"h": h}}
        true = part_numbers(**{**case, "document": document})["strength"]
        assert guess["movement"]["value"] == pytest.approx(true["largest_movement_mm"], rel=0.05)
        assert guess["stress"]["value"] == pytest.approx(true["peak_away_mpa"], rel=0.15)
        assert guess["stress"]["low"] < guess["stress"]["value"] < guess["stress"]["high"] and not guess["warning"]
    far = qe.estimate(model, case, {"h": 25})
    assert far["outside"] == ["h"] and "Do not trust" in far["warning"]
    near = qe.estimate(model, case, {"h": 13.9})
    assert math.log(far["stress"]["high"] / far["stress"]["low"]) > 2 * math.log(
        near["stress"]["high"] / near["stress"]["low"]
    )
    other = {**case, "loads": [{"kind": "force", "faces": ["B/x+"], "force_n": [0, 0, -900]}]}
    with pytest.raises(InputError, match="Learn again"):
        qe.estimate(model, other, {"h": 9})


# -- shapes --------------------------------------------------------------------------------------
def test_edges_and_depths_are_measured_right():
    solid = named_build(
        {
            "features": [
                {"id": "B", "op": "base", "shape": {"type": "box", "width": 60, "depth": 40, "height": 20}},
                {
                    "id": "P",
                    "op": "cut",
                    "shape": {"type": "box", "width": 20, "depth": 10, "height": 8, "at": [10, 10, 12]},
                },
            ]
        }
    )
    n = ShapeNumbers(solid.shape)
    rows = {solid.owner(f)[0]: dict(zip(FACE_NAMES, r, strict=True)) for f, r in zip(n.faces, n.matrix(), strict=True)}
    size = math.sqrt(60**2 + 40**2 + 20**2)
    assert rows["B/x-"]["convex"] == 1 and rows["P/z-"]["concave"] == 1
    assert rows["P/z-"]["sunk"] == pytest.approx(8 / size) and rows["P/z-"]["wall"] == pytest.approx(
        12 / size, rel=1e-3
    )
    assert rows["P/x-"]["gap"] == pytest.approx(20 / size, rel=1e-3)
    assert rows["P/x-"]["concave"] == pytest.approx((10 + 8 + 8) / 36)


def test_numbers_of_a_part_do_not_change_with_place_and_scale():
    a = practice_part(12)
    b = {"features": [*a["features"], {"id": "T", "op": "translate", "delta": [30, -20, 11]}]}
    values = []
    for d in (a, b):
        n = ShapeNumbers(named_build(d).shape)
        values.append(whole_numbers(n, n.matrix()))
    assert values[0] == pytest.approx(values[1], abs=0.05)


def test_stored_forest_equals_the_trained_one():
    from sklearn.ensemble import RandomForestClassifier

    r = np.random.default_rng(0)
    x = r.normal(size=(300, 5))
    y = (x[:, 0] > 0).astype(int) + (x[:, 1] * x[:, 2] > 0.3)
    trained = RandomForestClassifier(12, random_state=0).fit(x, y)
    assert Forest.from_trained(trained.estimators_).predict(x) == pytest.approx(trained.predict_proba(x), abs=1e-9)


def test_reported_errors_come_from_families_that_were_left_out():
    """Test parts of a known family are too easy: the screen must show the harder error, not the flattering one."""
    r = ls.report()
    for task, easy in (("features", "known_family"), ("similar", "known_family"), ("mates", "known_kind")):
        assert "left out of the training" in r[task]["tested_on"]
        assert r[task]["error"]["learned"] > r[task][easy]["learned"]
    shown = ls.recognise(plate())
    assert shown["held_out_error"] == r["features"]["error"] and shown["held_out_error"]["learned"] > 0.05


def test_core_error_repeats_on_new_parts():
    """The core rule has no training, so fresh parts of all families must give the stored error again."""
    wrong, truth = [], []
    for seed in range(700_000, 700_060):
        try:
            solid = named_build(practice_part(seed))
        except InputError:
            continue
        n = ShapeNumbers(solid.shape)
        y = np.array([LABELS.index(label_of(solid.owner(f)[0])) for f in n.faces])
        truth.append(y)
        wrong.append(ls.core_labels(n.matrix(), n.links) != y)
    truth, wrong = np.concatenate(truth), np.concatenate(wrong)
    balanced = np.mean([wrong[truth == k].mean() for k in np.unique(truth)])
    assert balanced == pytest.approx(ls.report()["features"]["error"]["core"], abs=0.08)


def test_the_better_model_is_used():
    for task in ("features", "similar", "mates"):
        error = ls.report()[task]["error"]
        assert ls.used_model(task) == ("learned" if error["learned"] < 0.8 * error["core"] else "core")


def test_features_of_an_imported_solid():
    """The names of the steps are lost in a STEP file; the features are found from the shape alone."""
    import base64

    from workbench.cad import exchange_export

    drawn = plate()
    drawn["features"].append(
        {"id": "Pocket", "op": "cut", "shape": {"type": "box", "width": 16, "depth": 24, "height": 5, "at": [36, 8, 5]}}
    )
    raw = exchange_export(drawn, "STEP")
    import hashlib

    from workbench.industrial_geometry import native_document

    document = native_document(base64.b64encode(raw).decode(), hashlib.sha256(raw).hexdigest(), "STEP")["document"]
    r = execute("cad", "ai.find_features", {"document": document})
    kinds = {f["kind"]: f for f in r["features"]}
    assert r["count"] == {"hole": 1, "pocket": 1}
    assert kinds["hole"]["diameter_mm"] == pytest.approx(10) and len(kinds["pocket"]["faces"]) == 5


def test_holes_of_the_industry_examples():
    """Parts that were not made by the practice generator: every full round hole must be found."""
    found = known = 0
    for k in range(1, 52):
        document = example(k)["cad"]
        holes = [f for f in document["features"] if f["op"] == "cut" and f["shape"]["type"] == "cylinder"]
        if not holes:
            continue
        r = ls.recognise(document)
        known += len(holes)
        found += min(r["count"].get("hole", 0), len(holes))
    assert known > 20 and found >= 0.9 * known


def test_similar_parts_come_first():
    others = [{"id": "pin", "document": pin("Another pin", 7)}, {"id": "plate", "document": plate("Another plate", 6)}]
    assert ls.similar_parts(pin(), others)["parts"][0]["id"] == "pin"
    r = ls.similar_parts(plate(), others)
    assert r["parts"][0]["id"] == "plate" and r["parts"][0]["likeness"] > r["parts"][1]["likeness"]


def test_mates_for_a_pin_and_new_pairs():
    r = execute("cad", "ai.propose_mates", {"a": {"document": plate()}, "b": {"document": pin()}})
    best = [(p["kind"], p["a"], p["b"]) for p in r["proposals"][:3]]
    assert ("concentric", "Hole1/cylinder", "Shank1/cylinder") in best
    hits = 0
    for seed in range(800_000, 800_020):
        pair = practice_pair(seed)
        rows = ls.propose_mates({"document": {"features": pair["a"]}}, {"document": {"features": pair["b"]}}, 3)[
            "proposals"
        ]
        hits += any(
            p["kind"] == k and p["a"].startswith(a) and p["b"].startswith(b) for p in rows for k, a, b in pair["true"]
        )
    assert hits >= 17
