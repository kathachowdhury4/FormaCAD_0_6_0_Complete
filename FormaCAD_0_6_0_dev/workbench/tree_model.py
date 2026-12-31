"""Small tree ensembles that are stored as plain numbers and need only numpy to run.

scikit-learn grows the trees; ``pack`` copies them to arrays, and ``TreeModel`` calculates with them. No pickled
object is stored, so a model file can hold nothing but numbers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core import require

FOLDER = Path(__file__).with_name("data")


@dataclass(frozen=True)
class TreeModel:
    """Forest (mean of the trees) or boosted trees (start plus the sum of the trees)."""

    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray
    first: np.ndarray
    start: np.ndarray
    mean: bool
    facts: dict

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, float))
        require(x.shape[1] == len(self.facts["features"]), "Wrong number of input values for the learned model")
        rows = np.arange(len(x))
        out = np.tile(self.start, (len(x), 1)).astype(float)
        share = 1 / len(self.first) if self.mean else 1.0
        for root in self.first:
            at = np.full(len(x), root)
            while True:
                f = self.feature[at]
                inner = f >= 0
                if not inner.any():
                    break
                go = x[rows, np.maximum(f, 0)] <= self.threshold[at]
                at = np.where(inner, np.where(go, self.left[at], self.right[at]), at)
            out += share * self.value[at]
        return out

    def save(self, name: str) -> Path:
        path = FOLDER / f"{name}.npz"
        np.savez_compressed(
            path,
            feature=self.feature.astype(np.int16),
            threshold=self.threshold.astype(np.float32),
            left=self.left.astype(np.int32),
            right=self.right.astype(np.int32),
            value=self.value.astype(np.float32),
            first=self.first.astype(np.int32),
            start=self.start,
            mean=np.array(self.mean),
            facts=np.array(json.dumps(self.facts)),
        )
        return path

    @classmethod
    def load(cls, name: str) -> "TreeModel":
        path = FOLDER / f"{name}.npz"
        require(path.exists(), f"The learned model {name} is not installed")
        with np.load(path, allow_pickle=False) as z:
            facts = json.loads(str(z["facts"]))
            return cls(
                z["feature"].astype(int),
                z["threshold"].astype(float),
                z["left"],
                z["right"],
                z["value"].astype(float),
                z["first"],
                z["start"],
                bool(z["mean"]),
                facts,
            )


def pack(model, facts: dict) -> TreeModel:
    """Arrays of a fitted random forest or gradient boosting model of scikit-learn."""
    boosted = hasattr(model, "learning_rate")
    trees = list(model.estimators_[:, 0]) if boosted else list(model.estimators_)
    parts, first, at = [], [], 0
    for t in trees:
        q = t.tree_
        value = (
            q.value[:, 0, :] * (model.learning_rate if boosted else 1.0) if q.value.shape[1] == 1 else q.value[:, :, 0]
        )
        if not boosted and hasattr(model, "classes_"):
            value = value / np.maximum(value.sum(1, keepdims=True), 1e-300)
        parts.append((q.feature, q.threshold, q.children_left + at, q.children_right + at, value))
        first.append(at)
        at += q.node_count
    start = np.array([float(np.ravel(model.init_.constant_)[0])]) if boosted else np.zeros(parts[0][4].shape[1])
    joined = [np.concatenate([p[k] for p in parts]) for k in range(5)]
    # single precision must not move a point to the other branch, so the thresholds are rounded first
    joined[1] = joined[1].astype(np.float32).astype(float)
    return TreeModel(*joined, np.array(first), start, not boosted, facts)
