"""Train the learned models of the machining screens on calculations of this product.

    python -m workbench.train_models faces rough force wear --folder /tmp/training

The data are made by the product's own part maker, planner and force model. Training and test parts have different
seeds. The error on the test parts is stored inside the model file and shown on the screen.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path

import numpy as np

from .core import InputError

LOG = logging.getLogger("workbench.train")
OWN_DATA = "random parts and settings calculated by this product"


def _parts(seeds: range, folder: Path, name: str, make) -> list[np.ndarray]:
    """Run ``make`` for each seed; finished seeds are kept, so a stopped run can go on."""
    rows, skipped = [], 0
    for seed in seeds:
        path = folder / f"{name}_{seed}.npy"
        if not path.exists():
            try:
                np.save(path, make(seed))
            except (InputError, ValueError) as exc:
                LOG.info("part %d left out: %s", seed, str(exc)[:80])
                np.save(path, np.zeros((0, 1)))
        q = np.load(path, allow_pickle=False)
        if len(q):
            rows.append(q)
        else:
            skipped += 1
    LOG.info("%s: %d parts, %d left out", name, len(rows), skipped)
    return rows


def _face_rows(seed: int) -> np.ndarray:
    from .face_learning import KINDS, face_table, rule_kinds, true_kind
    from .part_view import view_of
    from .practice_mill_parts import practice_part

    view = view_of(practice_part(seed))
    rows, table = face_table(view)
    rules, out = rule_kinds(view, rows), []
    for r, x, rule in zip(rows, table, rules):
        truth = true_kind(r)
        if truth is not None:
            out.append([*x, KINDS.index(rule), KINDS.index(truth)])
    return np.array(out)


def train_faces(folder: Path, train: range, test: range) -> dict:
    from sklearn.ensemble import RandomForestClassifier

    from .face_learning import KINDS, MODEL, feature_names
    from .tree_model import TreeModel, pack

    a, b = (
        np.vstack(q) for q in (_parts(train, folder, "faces", _face_rows), _parts(test, folder, "faces", _face_rows))
    )
    forest = RandomForestClassifier(60, min_samples_leaf=2, max_features=0.35, random_state=1, n_jobs=1).fit(
        a[:, :-2], a[:, -1].astype(int)
    )
    facts = {
        "features": feature_names(),
        "trained_on": OWN_DATA,
        "train_parts": len(train),
        "test_parts": len(test),
        "train_faces": len(a),
        "test_faces": len(b),
        "rule_error": float((b[:, -2] != b[:, -1]).mean()),
    }
    packed = pack(forest, facts)
    # classes that never occurred would shift the columns
    full = np.zeros((len(packed.value), len(KINDS)))
    full[:, forest.classes_] = packed.value
    packed = TreeModel(
        packed.feature,
        packed.threshold,
        packed.left,
        packed.right,
        full,
        packed.first,
        np.zeros(len(KINDS)),
        True,
        facts,
    )
    facts["learned_error"] = float((packed.predict(b[:, :-2]).argmax(1) != b[:, -1]).mean())
    packed.save(MODEL)
    return facts


def _rough_rows(seed: int) -> np.ndarray:
    from .part_view import view_of
    from .practice_mill_parts import practice_part
    from .rough_learning import SampledLevels, planned_minutes, row_of, shape_values

    rng = np.random.default_rng(seed + 90_000)
    part = practice_part(seed)
    view = view_of(part)
    side, top = float(rng.uniform(1, 5)), float(rng.uniform(0.3, 3))
    stock = [
        [view.box_low[0] - side, view.box_low[1] - side, view.low - 5],
        [view.box_high[0] + side, view.box_high[1] + side, view.high + top],
    ]
    stock = [[round(v, 3) for v in q] for q in stock]
    shape, room, out = shape_values(view, stock), SampledLevels(view, stock), []
    size = min(stock[1][0] - stock[0][0], stock[1][1] - stock[0][1])
    for _ in range(4):
        d = float(rng.choice([q for q in (4, 5, 6, 8, 10, 12, 16, 20) if q <= size / 3]))
        feed = float(np.exp(rng.uniform(math.log(150), math.log(6000))))
        gap, rapid = float(rng.uniform(3, 30)), float(rng.uniform(3000, 30000))
        ap = min(d * float(np.exp(rng.uniform(math.log(0.15), math.log(2.0)))), view.high - view.low)
        s = {
            "d": d,
            "ap": max(ap, 0.4),
            "ae": d * float(rng.uniform(0.12, 0.5)),
            "feed": feed,
            "plunge": feed * float(rng.uniform(0.2, 0.5)),
            "rapid": rapid,
            "gap": gap,
        }
        try:
            minutes = planned_minutes(part, stock, s, stock[1][2] + gap, rapid)
        except InputError:
            continue
        out.append([*row_of(shape, room, s), math.log(minutes)])
    return np.array(out)


def _train_correction(name: str, features: list[str], a: np.ndarray, b: np.ndarray, extra: dict) -> dict:
    """Boosted trees for the logarithm of the ratio between the full calculation and the core formula."""
    from sklearn.ensemble import GradientBoostingRegressor

    from .tree_model import pack

    rest = lambda q: q[:, -1] - q[:, -2]
    trees = GradientBoostingRegressor(
        n_estimators=350, max_depth=4, learning_rate=0.05, subsample=0.7, min_samples_leaf=8, random_state=1
    ).fit(a[:, :-1], rest(a))
    facts = {"features": features, "trained_on": OWN_DATA, "tests": len(b), **extra}
    packed = pack(trees, facts)
    error = lambda guess: float(np.median(np.abs(np.exp(guess - rest(b)) - 1)))
    # the fair core gets the one constant that fits the training data best
    facts["core_error"] = min(error(np.zeros(len(b))), error(np.full(len(b), np.median(rest(a)))))
    facts["learned_error"] = error(packed.predict(b[:, :-1])[:, 0])
    packed.save(name)
    return facts


def train_rough(folder: Path, train: range, test: range) -> dict:
    from .rough_learning import SETTINGS, SHAPE, TIME_MODEL

    a, b = (np.vstack(_parts(q, folder, "rough", _rough_rows)) for q in (train, test))
    return _train_correction(
        TIME_MODEL, [*SHAPE, *SETTINGS], a, b, {"train_parts": len(train), "test_parts": len(test)}
    )


def _force_rows(count: int, seed: int) -> np.ndarray:
    from .cutting_choice import cutting_values
    from .cutting_data import MATERIALS
    from .rough_learning import force_row

    rng, out = np.random.default_rng(seed), []
    for _ in range(count):
        key = str(rng.choice(list(MATERIALS)))
        m, d, z = MATERIALS[key], float(rng.uniform(2, 25)), int(rng.integers(2, 7))
        vc, fz = m.vc_mill * float(rng.uniform(0.3, 2)), m.fz_share * d * float(rng.uniform(0.3, 2))
        ap, ae = d * float(np.exp(rng.uniform(math.log(0.03), math.log(2.5)))), d * float(rng.uniform(0.05, 1.0))
        found = cutting_values(key, d, z, 3 * d, 4 * d, vc, fz, ap, ae)
        out.append([*force_row(key, d, z, vc, fz, ap, ae), math.log(found["peak_force_N"])])
    return np.array(out)


def train_force() -> dict:
    from .rough_learning import FORCE_INPUT, FORCE_MODEL

    return _train_correction(FORCE_MODEL, list(FORCE_INPUT), _force_rows(5000, 1), _force_rows(1200, 2), {})


def train_wear() -> dict:
    from .wear_learning import train

    return train()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=["faces", "rough", "force", "wear"])
    parser.add_argument("--folder", type=Path, required=True, help="Folder for the calculated examples")
    parser.add_argument("--train", type=int, default=900)
    parser.add_argument("--test", type=int, default=250)
    a = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    a.folder.mkdir(parents=True, exist_ok=True)
    seeds = range(a.train), range(100_000, 100_000 + a.test)
    for name in a.models:
        started = time.monotonic()
        run = {
            "faces": lambda: train_faces(a.folder, *seeds),
            "rough": lambda: train_rough(a.folder, *seeds),
            "force": train_force,
            "wear": train_wear,
        }[name]
        facts = {k: v for k, v in run().items() if k != "features"}
        LOG.info("%s trained in %.0f s: %s", name, time.monotonic() - started, facts)


if __name__ == "__main__":
    main()
