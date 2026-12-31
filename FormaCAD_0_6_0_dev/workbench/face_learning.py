"""Learned recognition of milled features from the shape of each face and of its neighbours.

The rules of ``part_features`` are the core. The learned model gives a second opinion for each face. Its error on
parts that it never saw stands beside the error of the rules on the same parts, and the better one is used.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache

import numpy as np

from .part_features import NamedFace, _neighbours, _round_inside, _samples, named_faces, recognise
from .part_view import PartView, exact_box, view_of
from .tree_model import TreeModel

KINDS = (
    "top",
    "base",
    "outline",
    "wall",
    "pocket",
    "slot",
    "step",
    "boss",
    "through_hole",
    "blind_hole",
    "counterbore",
    "countersink",
    "window",
    "chamfer",
    "surface",
)
TYPES = ("PLANE", "CYLINDER", "CONE", "SPHERE")
OWN = (
    "flat",
    "round",
    "cone",
    "ball",
    "other",
    "up",
    "down",
    "upright",
    "slope",
    "hollow",
    "radius",
    "turn",
    "area",
    "height",
    "top_gap",
    "bottom_gap",
    "long",
    "wide",
    "inner_loops",
    "edges",
    "at_side",
)
MODEL = "faces_model"
CLEARLY_BETTER = 0.8  # the learned error must be at most this share of the error of the rules


def _own_values(view: PartView, row: NamedFace) -> list[float]:
    """Numbers that describe one face; lengths are shares of the size of the part."""
    size = max(view.box_high[k] - view.box_low[k] for k in range(3))
    tall = view.high - view.low
    lo, hi = exact_box(row.face)
    _, normals = _samples(row.face, 3)
    nz = float(normals[:, 2].mean())
    ring = _round_inside(row)
    flat = sorted((hi[0] - lo[0], hi[1] - lo[1]))
    side = any(
        abs(a - b) < 1e-4
        for a, b in (
            (lo[0], view.box_low[0]),
            (hi[0], view.box_high[0]),
            (lo[1], view.box_low[1]),
            (hi[1], view.box_high[1]),
        )
    )
    return [
        *(float(row.kind == t) for t in TYPES),
        float(row.kind not in TYPES),
        float(nz > 0.999),
        float(nz < -0.999),
        float(np.abs(normals[:, 2]).max() < 1e-3),
        nz,
        float(ring is not None),
        (ring[1].r_high / size) if ring else 0.0,
        ring[1].turn if ring else 0.0,
        math.sqrt(row.face.Area()) / size,
        (row.high - row.low) / tall,
        (view.high - row.high) / tall,
        (row.low - view.low) / tall,
        flat[1] / size,
        flat[0] / size,
        float(len(row.face.innerWires())),
        min(len(row.face.Edges()), 40.0),
        float(side),
    ]


def face_table(view: PartView) -> tuple[list[NamedFace], np.ndarray]:
    """One row for each face: its own numbers, then the neighbours that rise above it and those that do not."""
    rows = named_faces(view)
    own = np.array([_own_values(view, r) for r in rows])
    place = {r.key: k for k, r in enumerate(rows)}
    near = _neighbours(view, rows)
    out = []
    for k, r in enumerate(rows):
        above, below = [], []
        for q, _ in near[r.key]:
            (above if q.high > r.high + 1e-5 else below).append(place[q.key])
        parts = [own[k], [float(len(set(above))), float(len(set(below)))]]
        for group in (above, below):
            parts.append(own[sorted(set(group))].mean(0) if group else np.zeros(own.shape[1]))
        out.append(np.concatenate(parts))
    return rows, np.array(out)


def feature_names() -> list[str]:
    return [*OWN, "count_above", "count_below", *(f"above_{n}" for n in OWN), *(f"below_{n}" for n in OWN)]


def rule_kinds(view: PartView, rows: list[NamedFace]) -> list[str]:
    """Kind of each face after the rules."""
    out = {}
    for f in recognise(view):
        for key in f.faces:
            out.setdefault(key, "boss" if f.kind == "level" else f.kind)
    return [out.get(r.key) or ("base" if r.kind == "PLANE" and r.face.normalAt().z < -0.999 else "wall") for r in rows]


def true_kind(row: NamedFace) -> str | None:
    """Kind from the name that the part maker gave; None for faces without a clear answer."""
    name = row.key.split("/")[0]
    kind = re.match(r"[a-z_]+", name)
    flat, nz = row.kind == "PLANE", row.face.normalAt().z if row.kind == "PLANE" else 0.0
    if name == "Body":
        return "top" if nz > 0.999 else "base" if nz < -0.999 else "outline"
    word = kind.group() if kind else ""
    if word in ("pocket", "slot", "step"):
        return word if flat and nz > 0.999 else "wall"
    if word == "boss":
        return "boss" if flat else "wall"
    return word if word in KINDS else None


@lru_cache(maxsize=1)
def model() -> TreeModel:
    return TreeModel.load(MODEL)


def second_opinion(part: dict) -> dict:
    """Rules and learned model side by side for every face seen from above."""
    view = view_of(part)
    rows, table = face_table(view)
    rules = rule_kinds(view, rows)
    m = model()
    share = m.predict(table)
    best = share.argmax(1)
    f = m.facts
    learned_better = f["learned_error"] <= CLEARLY_BETTER * f["rule_error"]
    lines = [
        {"face": r.key, "rules": a, "learned": KINDS[b], "sure": float(s[b]), "agree": a == KINDS[b]}
        for r, a, b, s in zip(rows, rules, best, share)
    ]
    return {
        "faces": lines,
        "used": "learned" if learned_better else "rules",
        "reason": f"on {f['test_faces']} faces of {f['test_parts']} unseen parts the rules are wrong for {100 * f['rule_error']:.1f} % and the learned model for {100 * f['learned_error']:.1f} %",
        "disagree": sum(not q["agree"] for q in lines),
        "held_out": {k: f[k] for k in ("rule_error", "learned_error", "test_faces", "test_parts", "train_parts")},
        "trained_on": f["trained_on"],
    }


__all__ = ["KINDS", "face_table", "feature_names", "second_opinion", "true_kind"]
