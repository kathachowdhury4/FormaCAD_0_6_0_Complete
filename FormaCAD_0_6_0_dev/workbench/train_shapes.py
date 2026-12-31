"""Training of the learned recognition. Run ``python -m workbench.train_shapes``; it takes some minutes.

Only parts that this product draws are used. Test parts have other numbers than the training parts, and one test
leaves a whole family of parts out of the training.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable

import numpy as np

from .core import InputError
from .face_numbers import ShapeNumbers, whole_numbers
from .forest import Forest
from .identity import named_build
from .learned_shapes import FILE, core_labels, core_scores, pair_numbers
from .practice_pairs import KINDS, practice_pair
from .practice_parts import FAMILIES, LABELS, label_of, practice_part

LOG = logging.getLogger("workbench.train_shapes")
TRAIN, TEST = 900, 240
DESIGNS, VARIANTS = 130, 5
PAIRS, TEST_PAIRS = 420, 150


def _drawn(document: dict):
    """Solid with its numbers, or nothing when the random sizes do not work."""
    try:
        solid = named_build(document)
        numbers = ShapeNumbers(solid.shape)
        return solid, numbers, numbers.matrix()
    except InputError:
        return None


# -- faces ---------------------------------------------------------------------------------------
def face_rows(seeds: Iterable[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Numbers, true labels, labels of the core rule, and the family of each face."""
    x, y, rule, family = [], [], [], []
    for seed in seeds:
        made = _drawn(practice_part(seed))
        if made is None:
            continue
        solid, numbers, rows = made
        x.append(rows)
        y.append([LABELS.index(label_of(solid.owner(f)[0])) for f in numbers.faces])
        rule.append(core_labels(rows, numbers.links))
        family.append(np.full(len(rows), seed % len(FAMILIES)))
    return np.vstack(x), np.concatenate(y), np.concatenate(rule), np.concatenate(family)


def _forest(x, y, trees=60, depth=16, leaf=2):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        trees, max_depth=depth, min_samples_leaf=leaf, class_weight="balanced_subsample", random_state=3, n_jobs=2
    ).fit(x, y)


def _balanced_error(truth: np.ndarray, guess: np.ndarray) -> float:
    """Mean error over the kinds, so that the many outer faces do not hide the rare ribs."""
    return float(np.mean([np.mean(guess[truth == k] != k) for k in np.unique(truth)]))


def train_faces() -> tuple[Forest, dict]:
    """The error that counts comes from whole families that were left out: test parts of a known family are too easy,
    because the same generator made them."""
    x, y, rule, family = face_rows(range(1000, 1000 + TRAIN))
    unseen = np.empty(len(y), int)
    for k in range(len(FAMILIES)):
        mine = family == k
        unseen[mine] = _forest(x[~mine], y[~mine]).predict(x[mine])
    forest = Forest.from_trained(_forest(x, y).estimators_)
    tx, ty, easy_rule, _ = face_rows(range(100_000, 100_000 + TEST))
    guess = forest.predict(tx).argmax(axis=1)
    share = lambda wrong, group, names: {n: float(np.mean(wrong[group == k])) for k, n in enumerate(names)}
    return forest, {
        "error": {"core": _balanced_error(y, rule), "learned": _balanced_error(y, unseen)},
        "by_kind": {"core": share(rule != y, y, LABELS), "learned": share(unseen != y, y, LABELS)},
        "by_family": {"core": share(rule != y, family, FAMILIES), "learned": share(unseen != y, family, FAMILIES)},
        "known_family": {
            "core": _balanced_error(ty, easy_rule),
            "learned": _balanced_error(ty, guess),
            "faces": len(ty),
        },
        "measure": "share of faces with a wrong name, mean over the kinds",
        "training": f"{TRAIN} practice parts drawn by this product",
        "tested_on": f"{len(y)} faces of part families that were left out of the training",
    }


# -- similar parts -------------------------------------------------------------------------------
def stretched(document: dict, random: np.random.Generator) -> dict:
    """The same design with other sizes."""
    sx, sy, sz = np.exp(random.uniform(-0.22, 0.22, 3))
    s = min(sx, sy) * float(np.exp(random.uniform(-0.12, 0.0)))
    rows = []
    for f in document["features"]:
        f = {**f}
        if "shape" in f:
            q = dict(f["shape"])
            if q["type"] == "box":
                q.update(width=q["width"] * sx, depth=q["depth"] * sy, height=q["height"] * sz)
            elif q["type"] == "cylinder":
                q.update(radius=q["radius"] * s, height=q["height"] * sz)
            else:
                u, v, w = (sy, sz, sx) if abs(q["plane"]["normal"][0]) > 0.5 else (sx, sz, sy)
                q["loops"] = [
                    {"points": [[a * u, b * v] for a, b in p["points"]]}
                    if "points" in p
                    else {"center": [p["center"][0] * u, p["center"][1] * v], "radius": p["radius"] * s}
                    for p in q["loops"]
                ]
                q["height"] = q["height"] * w
                q["plane"] = {
                    **q["plane"],
                    "origin": [o * k for o, k in zip(q["plane"]["origin"], (sx, sy, sz), strict=True)],
                }
            if "at" in q:
                q["at"] = [a * k for a, k in zip(q["at"], (sx, sy, sz), strict=True)]
            f["shape"] = q
        for key in ("radius", "distance"):
            if key in f:
                f[key] = f[key] * s * 0.95
        rows.append(f)
    return {**document, "features": _plain(rows)}


def _plain(v):
    return (
        round(float(v), 5)
        if isinstance(v, float | np.floating)
        else [_plain(q) for q in v]
        if isinstance(v, list | tuple)
        else {k: _plain(q) for k, q in v.items()}
        if isinstance(v, dict)
        else v
    )


def whole_rows(first: int, designs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, family = [], [], []
    for k in range(designs):
        random = np.random.default_rng(first + k)
        document = practice_part(first + k)
        rows = []
        for v in range(VARIANTS):
            made = _drawn(document if v == 0 else stretched(document, random))
            if made is not None:
                rows.append(whole_numbers(made[1], made[2]))
        if len(rows) >= 3:
            x += rows
            y += [k] * len(rows)
            family += [(first + k) % len(FAMILIES)] * len(rows)
    return np.array(x), np.array(y), np.array(family)


def nearest_error(z: np.ndarray, y: np.ndarray) -> float:
    """Share of parts whose nearest other part is of another design."""
    d = np.linalg.norm(z[:, None] - z[None], axis=2)
    np.fill_diagonal(d, np.inf)
    return float(np.mean(y[d.argmin(axis=1)] != y))


def _axes(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Directions in which sizes of one design lie together and other designs lie apart."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    axes = LinearDiscriminantAnalysis(solver="eigen", shrinkage=0.1).fit(z, y).scalings_[:, :12]
    return axes / np.std(z @ axes, axis=0).mean() / np.sqrt(12)


def train_similar() -> tuple[dict, dict]:
    x, y, family = whole_rows(200_000, DESIGNS)
    tx, ty, tested = whole_rows(300_000, DESIGNS)
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    z, tz = (x - mean) / scale, (tx - mean) / scale
    wrong: dict[str, list[float]] = {"core": [], "learned": []}
    weight = []
    for k in range(len(FAMILIES)):  # designs of one family against each other, with axes that never saw the family
        mine = tested == k
        axes = _axes(z[family != k], y[family != k])
        wrong["core"].append(nearest_error(tz[mine], ty[mine]))
        wrong["learned"].append(nearest_error(tz[mine] @ axes, ty[mine]))
        weight.append(mine.sum())
    axes = _axes(z, y)
    spaces = {"core": tz / np.sqrt(tz.shape[1]), "learned": tz @ axes}
    apart = ty[:, None] != ty[None]
    return {"whole_mean": mean, "whole_scale": scale, "whole_axes": axes}, {
        "error": {n: float(np.average(v, weights=weight)) for n, v in wrong.items()},
        "known_family": {n: nearest_error(v, ty) for n, v in spaces.items()},
        "scale": {
            n: float(np.median(np.linalg.norm(v[:, None] - v[None], axis=2)[apart])) / 2 for n, v in spaces.items()
        },
        "measure": "share of parts whose nearest part is another design of the same family",
        "training": f"{DESIGNS} practice designs, each in {VARIANTS} sizes",
        "tested_on": f"{len(ty)} parts of {len(np.unique(ty))} other designs, each family left out of the training",
    }


# -- mates ---------------------------------------------------------------------------------------
def pair_rows(seeds: Iterable[int]) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """For each pair of parts: the numbers of all face pairs, which of them truly meet, and the kind of the pair."""
    out = []
    for seed in seeds:
        pair = practice_pair(seed)
        a, b = _drawn({"features": pair["a"]}), _drawn({"features": pair["b"]})
        if a is None or b is None:
            continue
        pairs, rows = pair_numbers(a[1], a[2], b[1], b[2])
        names = lambda made, i: made[0].owner(made[1].faces[i])[0]
        truth = np.array(
            [
                any(kind == k and names(a, i).startswith(p) and names(b, j).startswith(q) for k, p, q in pair["true"])
                for i, j, kind in pairs
            ]
        )
        out.append((rows, truth, seed % len(KINDS)))
    return out


def ranking(groups: list, score) -> dict[str, float]:
    """How often the best proposal is wrong, and how often none of the best three is right."""
    first, three = [], []
    for rows, truth, _ in groups:
        order = np.argsort(-score(rows), kind="stable")
        first.append(not truth[order[0]])
        three.append(not truth[order[:3]].any())
    return {"first": float(np.mean(first)), "three": float(np.mean(three))}


def _pair_forest(groups: list) -> Forest:
    truth = np.concatenate([g[1] for g in groups]).astype(int)
    return Forest.from_trained(_forest(np.vstack([g[0] for g in groups]), truth, 50, 14, 3).estimators_)


def train_mates() -> tuple[Forest, dict]:
    train, test = pair_rows(range(5000, 5000 + PAIRS)), pair_rows(range(400_000, 400_000 + TEST_PAIRS))
    forest = _pair_forest(train)
    folds, by_kind = [], {}
    for k, kind in enumerate(KINDS):  # each kind of pair is judged by a model that never saw this kind
        other = _pair_forest([g for g in train if g[2] != k])
        mine = [g for g in test if g[2] == k]
        rows = {
            "core": ranking(mine, core_scores),
            "learned": ranking(mine, lambda r, other=other: other.predict(r)[:, 1]),
        }
        folds.append((len(mine), rows))
        by_kind[kind] = {n: v["first"] for n, v in rows.items()}
    mean = lambda model, key: float(np.average([f[1][model][key] for f in folds], weights=[f[0] for f in folds]))
    return forest, {
        "error": {n: mean(n, "first") for n in ("core", "learned")},
        "none_of_three": {n: mean(n, "three") for n in ("core", "learned")},
        "by_kind": by_kind,
        "known_kind": {
            "core": ranking(test, core_scores)["first"],
            "learned": ranking(test, lambda r: forest.predict(r)[:, 1])["first"],
        },
        "measure": "share of pairs whose first proposal is wrong",
        "training": f"{PAIRS} practice pairs drawn by this product",
        "tested_on": f"{len(test)} other pairs, each kind of pair left out of the training",
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    started = time.monotonic()
    faces, a = train_faces()
    LOG.info("faces %s, %.0f s", a, time.monotonic() - started)
    space, b = train_similar()
    LOG.info("similar %s, %.0f s", b, time.monotonic() - started)
    mates, c = train_mates()
    LOG.info("mates %s, %.0f s", c, time.monotonic() - started)
    FILE.parent.mkdir(exist_ok=True)
    text = json.dumps({"features": a, "similar": b, "mates": c})
    np.savez_compressed(FILE, report=np.array(text), **faces.arrays("faces"), **mates.arrays("mates"), **space)
    LOG.info("%s, %d kB", FILE, FILE.stat().st_size // 1024)


if __name__ == "__main__":
    main()
