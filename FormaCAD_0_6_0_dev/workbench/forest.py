"""Decision forest as plain arrays: small to store, and no training library is needed to use it."""

from __future__ import annotations

import numpy as np


class Forest:
    """Trees with one threshold at each node. Every leaf holds the shares of the classes."""

    def __init__(self, feature, threshold, left, right, value, roots) -> None:
        self.feature, self.threshold = np.asarray(feature, np.int32), np.asarray(threshold, float)
        self.left, self.right = np.asarray(left, np.int32), np.asarray(right, np.int32)
        self.value, self.roots = np.asarray(value, float), np.asarray(roots, np.int32)

    @classmethod
    def from_trained(cls, trees: list) -> Forest:
        """From the trees of a trained scikit-learn forest."""
        parts, roots, offset = {k: [] for k in ("feature", "threshold", "left", "right", "value")}, [], 0
        for tree in (t.tree_ for t in trees):
            roots.append(offset)
            leaf = tree.children_left < 0
            parts["feature"].append(np.where(leaf, -1, tree.feature))
            parts["threshold"].append(tree.threshold)
            parts["left"].append(np.where(leaf, 0, tree.children_left + offset))
            parts["right"].append(np.where(leaf, 0, tree.children_right + offset))
            value = tree.value[:, 0]
            parts["value"].append(value / np.maximum(value.sum(axis=1, keepdims=True), 1e-300))
            offset += tree.node_count
        return cls(*(np.concatenate(v) for v in parts.values()), roots)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Mean share of each class over all trees."""
        total = np.zeros((len(x), self.value.shape[1]))
        for root in self.roots:
            at = np.full(len(x), root)
            while True:
                inner = self.feature[at] >= 0
                if not inner.any():
                    break
                rows = np.flatnonzero(inner)
                node = at[rows]
                low = x[rows, self.feature[node]] <= self.threshold[node]
                at[rows] = np.where(low, self.left[node], self.right[node])
            total += self.value[at]
        return total / len(self.roots)

    def arrays(self, prefix: str) -> dict[str, np.ndarray]:
        return {
            f"{prefix}_feature": self.feature.astype(np.int16), f"{prefix}_threshold": self.threshold.astype(np.float32),
            f"{prefix}_left": self.left, f"{prefix}_right": self.right,
            f"{prefix}_value": self.value.astype(np.float16), f"{prefix}_roots": self.roots,
        }  # fmt: skip

    @classmethod
    def load(cls, data, prefix: str) -> Forest:
        return cls(*(data[f"{prefix}_{k}"] for k in ("feature", "threshold", "left", "right", "value", "roots")))
