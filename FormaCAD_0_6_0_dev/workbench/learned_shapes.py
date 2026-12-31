"""Recognition of shapes: features on a part, similar parts, and mates between two parts.

For each task a simple core rule stands beside a learned model. The training file holds the error of both on parts
that neither has seen, and the learned model is used only where its error is clearly smaller. All training parts
were drawn by this product; see ``train_shapes``. Results are proposals: nothing is changed or released by them.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .core import InputError, integer, require
from .face_numbers import FACE_NAMES, ShapeNumbers, whole_numbers
from .forest import Forest
from .part_store import STORE, BuiltPart
from .practice_parts import LABELS

FILE = Path(__file__).parent / "data" / "learned_shapes.npz"
AT = {n: k for k, n in enumerate(FACE_NAMES)}
CLEAR = 0.8  # the learned error must stay below this share of the core error
WORDS = {
    "body": "Outer faces",
    "hole": "Hole",
    "pocket": "Pocket",
    "boss": "Boss",
    "rib": "Rib",
    "rounding": "Rounding",
    "chamfer": "Chamfer",
}


@lru_cache(maxsize=1)
def _data() -> dict[str, Any]:
    if not FILE.exists():
        raise InputError("The training file for the recognition is missing")
    with np.load(FILE, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


@lru_cache(maxsize=1)
def report() -> dict[str, Any]:
    """Errors on held-out parts for the core rule and the learned model of each task."""
    return json.loads(str(_data()["report"]))


@lru_cache(maxsize=4)
def _forest(name: str) -> Forest:
    return Forest.load(_data(), name)


def used_model(task: str) -> str:
    e = report()[task]["error"]
    return "learned" if e["learned"] < CLEAR * e["core"] else "core"


@lru_cache(maxsize=256)
def _numbers(sha: str) -> tuple[ShapeNumbers, np.ndarray]:
    part = STORE.get({"sha256": sha})
    numbers = ShapeNumbers(part.shape)
    return numbers, numbers.matrix()


# -- features ------------------------------------------------------------------------------------
def core_labels(rows: np.ndarray, links: list) -> np.ndarray:
    """Plain rules: round and hollow is a hole, tangent on both sides is a rounding, and so on."""
    get = lambda i, k: rows[i, AT[k]]
    out = []
    for i in range(len(rows)):
        plane, cylinder = get(i, "is_plane") > 0, get(i, "is_cylinder") > 0
        if cylinder and get(i, "inward") and get(i, "turn") > 0.95:
            label = "hole"
        elif (cylinder or get(i, "is_torus") or get(i, "is_sphere") or get(i, "is_free")) and get(i, "smooth") > 0.4:
            label = "rounding"
        elif (plane and get(i, "tilt") > 0.05) or get(i, "is_cone"):
            label = "chamfer"
        elif cylinder and get(i, "concave") > 0.2:
            label = "boss"
        elif plane and get(i, "concave") > 0.55 or plane and get(i, "sunk") > 0.02 and get(i, "gap") < 0.5:
            label = "pocket"
        elif plane and get(i, "wall") < 0.03 and get(i, "concave") > 0.05:
            label = "rib"
        else:
            label = "body"
        out.append(LABELS.index(label))
    return np.array(out)


def recognise(document: dict) -> dict[str, Any]:
    """Holes, pockets, bosses, ribs, roundings and chamfers of a part from its geometry alone."""
    part = STORE.of_document(document)
    numbers, rows = _numbers(part.sha256)
    used = used_model("features")
    if used == "learned":
        share = _forest("faces").predict(rows)
        label, sure = share.argmax(axis=1), share.max(axis=1)
    else:
        label = core_labels(rows, numbers.links)
        sure = np.full(len(label), 1 - report()["features"]["error"]["core"])
    names = [part.solid.owner(f)[0] for f in numbers.faces]
    found = []
    for group in _groups(label, numbers):
        kind = LABELS[label[group[0]]]
        if kind == "body":
            continue
        row = {"kind": kind, "faces": sorted({names[i] for i in group}), "sure": float(np.mean(sure[group]))}
        radius = [rows[i, AT["radius"]] * numbers.size for i in group if rows[i, AT["radius"]] > 0]
        if kind in ("hole", "rounding") and radius:
            row["diameter_mm" if kind == "hole" else "radius_mm"] = round(
                2 * min(radius) if kind == "hole" else radius[0], 4
            )
        found.append(row)
    found.sort(key=lambda q: (LABELS.index(q["kind"]), -q["sure"]))
    count: dict[str, int] = {}
    for row in found:
        count[row["kind"]] = count.get(row["kind"], 0) + 1
        row["name"] = f"{WORDS[row['kind']]} {count[row['kind']]}"
    return {
        "features": found,
        "count": count,
        "unsure_faces": sorted({names[i] for i in np.flatnonzero(sure < 0.6)}),
        **_basis("features", used),
    }


def _groups(label: np.ndarray, numbers: ShapeNumbers) -> list[list[int]]:
    """Neighbouring faces with the same label form one feature."""
    seen, out = set(), []
    for start in range(len(label)):
        if start in seen:
            continue
        group, queue = [], [start]
        seen.add(start)
        while queue:
            i = queue.pop()
            group.append(i)
            for j, _, _ in numbers.links[i]:
                if j not in seen and label[j] == label[start]:
                    seen.add(j)
                    queue.append(j)
        out.append(group)
    return out


def _basis(task: str, used: str) -> dict[str, Any]:
    r = report()[task]
    return {
        "model": used,
        "held_out_error": r["error"],
        "measure": r["measure"],
        "training": r["training"],
        "tested_on": r["tested_on"],
    }


# -- similar parts -------------------------------------------------------------------------------
def place_in_space(x: np.ndarray, used: str) -> np.ndarray:
    """Coordinates in which similar parts lie close together."""
    d = _data()
    z = (np.atleast_2d(x) - d["whole_mean"]) / d["whole_scale"]
    return z @ d["whole_axes"] if used == "learned" else z / np.sqrt(z.shape[1])


def similar_parts(document: dict, others: list, most: int = 5) -> dict[str, Any]:
    """Stored parts in the order of their likeness. Size and place do not count."""
    most = integer(most, "number of parts", 1, 50)
    require(isinstance(others, list) and 1 <= len(others) <= 500, "Store at least one other part first")
    used = used_model("similar")
    whole = lambda part: whole_numbers(*_numbers(part.sha256))
    mine = place_in_space(whole(STORE.of_document(document)), used)[0]
    rows, left_out = [], []
    for row in others:
        try:
            part = STORE.of_document(row["document"])
            gap = float(np.linalg.norm(place_in_space(whole(part), used)[0] - mine))
        except InputError as exc:
            left_out.append({"id": row.get("id"), "reason": str(exc)})
            continue
        rows.append(
            {
                "id": row.get("id"),
                "name": part.name,
                "distance": gap,
                "likeness": float(np.exp(-gap / report()["similar"]["scale"][used])),
            }
        )
    rows.sort(key=lambda q: q["distance"])
    return {"parts": rows[:most], "left_out": left_out, **_basis("similar", used)}


# -- mates ---------------------------------------------------------------------------------------
PAIR_KEYS = (
    "log_area",
    "stretch",
    "sunk",
    "wall",
    "gap",
    "convex",
    "concave",
    "rings",
    "next_round",
    "next_inward",
    "neighbours",
    "length_ratio",
    "turn",
    "level",
)


def pair_numbers(
    a: ShapeNumbers, ra: np.ndarray, b: ShapeNumbers, rb: np.ndarray
) -> tuple[list[tuple[int, int, str]], np.ndarray]:
    """All sensible pairs of faces of two parts with the numbers of each pair."""
    pairs, rows = [], []
    keys = [AT[k] for k in PAIR_KEYS]
    for kind, column in (("coincident", "is_plane"), ("concentric", "is_cylinder")):
        one, two = np.flatnonzero(ra[:, AT[column]] > 0), np.flatnonzero(rb[:, AT[column]] > 0)
        if kind == "concentric":
            one, two = (q[r[q, AT["turn"]] > 0.95] for q, r in ((one, ra), (two, rb)))
        for i in one:
            for j in two:
                pairs.append((int(i), int(j), kind))
                area = np.log(
                    max(np.exp(ra[i, AT["log_area"]]) * a.area, 1e-12)
                    / max(np.exp(rb[j, AT["log_area"]]) * b.area, 1e-12)
                )
                r1, r2 = ra[i, AT["radius"]] * a.size, rb[j, AT["radius"]] * b.size
                ratio = np.log(r1 / r2) if kind == "concentric" else 0.0
                fit = ra[i, AT["inward"]] != rb[j, AT["inward"]]
                gap = (r1 - r2) * (1 if ra[i, AT["inward"]] else -1) if fit else abs(r1 - r2)
                rows.append(
                    np.r_[
                        kind == "concentric",
                        abs(area),
                        area,
                        abs(ratio),
                        fit,
                        gap,
                        ra[i, keys],
                        rb[j, keys],
                        np.abs(ra[i, keys] - rb[j, keys]),
                    ]
                )
    return pairs, np.array(rows).reshape(len(pairs), 6 + 3 * len(keys))


def core_scores(rows: np.ndarray) -> np.ndarray:
    """Plain rule: a shaft in a hole of nearly the same radius first, then flat faces of nearly the same area."""
    round_, area, ratio, fit = rows[:, 0] > 0, rows[:, 1], rows[:, 3], rows[:, 4] > 0
    return np.where(round_, np.exp(-20 * ratio) * np.where(fit, 1.0, 0.6), 0.8 * np.exp(-area))


def propose_mates(a: dict, b: dict, most: int = 6) -> dict[str, Any]:
    """Mates that two parts most likely need, best first."""
    most = integer(most, "number of proposals", 1, 20)
    one, two = STORE.get(a, "First part"), STORE.get(b, "Second part")
    (na, ra), (nb, rb) = _numbers(one.sha256), _numbers(two.sha256)
    pairs, rows = pair_numbers(na, ra, nb, rb)
    require(bool(pairs), "These two parts have no flat or round faces that could meet")
    used = used_model("mates")
    score = _forest("mates").predict(rows)[:, 1] if used == "learned" else core_scores(rows)
    names = lambda part, n, i: part.solid.owner(n.faces[i])[0]
    out, seen = [], set()
    for k in np.argsort(-score, kind="stable"):
        i, j, kind = pairs[k]
        alike = (kind, _twin(ra[i]), _twin(rb[j]))  # one proposal for a whole ring of equal bolt holes
        if alike in seen:
            continue
        seen.add(alike)
        out.append({"kind": kind, "a": names(one, na, i), "b": names(two, nb, j), "score": float(score[k])})
        if len(out) == most:
            break
    return {"proposals": out, **_basis("mates", used)}


def _twin(row: np.ndarray) -> tuple:
    return tuple(np.round(row[[AT[k] for k in ("radius", "log_area", "sunk", "level", "is_plane")]], 3))


__all__ = ["BuiltPart", "propose_mates", "recognise", "report", "similar_parts"]
