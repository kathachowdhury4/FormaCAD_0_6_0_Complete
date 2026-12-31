"""Random milled parts with known features, made by the product itself for training the machining models."""

from __future__ import annotations

import numpy as np


def _box(w, d, h, at) -> dict:
    return {"type": "box", "width": float(w), "depth": float(d), "height": float(h), "at": [float(v) for v in at]}


def _pin(r, h, at) -> dict:
    return {"type": "cylinder", "radius": float(r), "height": float(h), "at": [float(v) for v in at]}


class PartMaker:
    """Adds features at random places. The name of each step begins with the kind of the feature."""

    def __init__(self, seed: int):
        self.r = np.random.default_rng(seed)
        self.w, self.d, self.h = (round(float(self.r.uniform(a, b)), 1) for a, b in ((45, 160), (35, 120), (14, 45)))
        self.rows = [{"id": "Body", "op": "base", "shape": _box(self.w, self.d, self.h, (0, 0, 0))}]
        self.count = 0

    def _name(self, kind: str) -> str:
        self.count += 1
        return f"{kind}{self.count}"

    def _size(self, low: float, high: float, digits: int = 1) -> float:
        return round(float(self.r.uniform(low, high)), digits)

    def _place(self, margin: float) -> tuple[float, float]:
        return self._size(margin, max(self.w - margin, margin + 0.1)), self._size(
            margin, max(self.d - margin, margin + 0.1)
        )

    def _cut(self, name: str, shape: dict) -> None:
        self.rows.append({"id": name, "op": "cut", "shape": shape})

    def pocket(self) -> None:
        w, d = self._size(14, self.w * 0.55), self._size(12, self.d * 0.55)
        x, y = self._size(3, self.w - w - 3), self._size(3, self.d - d - 3)
        depth = self._size(3, self.h * 0.7)
        name = self._name("pocket")
        self._cut(name, _box(w, d, depth, (x, y, self.h - depth)))
        if self.r.random() < 0.6:
            edges = [[f"{name}/x{a}", f"{name}/y{b}"] for a in "+-" for b in "+-"]
            self.rows.append(
                {"id": name + "R", "op": "fillet", "radius": self._size(2, min(w, d) * 0.3), "edges": edges}
            )
        if min(w, d) > 24 and self.r.random() < 0.4:
            self.rows.append(
                {
                    "id": self._name("boss"),
                    "op": "add",
                    "shape": _pin(
                        self._size(3, min(w, d) * 0.18),
                        depth * self._size(0.4, 0.9, 2),
                        (x + w / 2, y + d / 2, self.h - depth),
                    ),
                }
            )

    def slot(self) -> None:
        width, depth = self._size(5, 16), self._size(2, self.h * 0.6)
        if self.r.random() < 0.5:
            self._cut(
                self._name("slot"), _box(width, self.d, depth, (self._size(3, self.w - width - 3), 0, self.h - depth))
            )
        else:
            self._cut(
                self._name("slot"), _box(self.w, width, depth, (0, self._size(3, self.d - width - 3), self.h - depth))
            )

    def step(self) -> None:
        depth, wide = self._size(2, self.h * 0.7), self._size(6, self.w * 0.3)
        x = 0.0 if self.r.random() < 0.5 else self.w - wide
        self._cut(self._name("step"), _box(wide, self.d, depth, (x, 0, self.h - depth)))

    def through_hole(self) -> None:
        r = self._size(1.5, 9, 2)
        x, y = self._place(r + 2)
        self._cut(self._name("through_hole"), _pin(r, self.h, (x, y, 0)))

    def blind_hole(self) -> None:
        r, depth = self._size(1.5, 8, 2), self._size(4, self.h * 0.8)
        x, y = self._place(r + 2)
        self._cut(self._name("blind_hole"), _pin(r, depth, (x, y, self.h - depth)))

    def counterbore(self) -> None:
        r = self._size(1.7, 5.5, 2)
        big, depth = r * self._size(1.5, 2, 2), self._size(2, self.h * 0.5)
        x, y = self._place(big + 2)
        name = self._name("counterbore")
        self._cut(name, _pin(r, self.h, (x, y, 0)))
        self._cut(name + "b", _pin(big, depth, (x, y, self.h - depth)))

    def countersink(self) -> None:
        r = self._size(1.7, 5, 2)
        deep = r * self._size(0.6, 1, 2)
        x, y = self._place(2 * r + 2)
        name = self._name("countersink")
        self._cut(name, _pin(r, self.h, (x, y, 0)))
        self._cut(
            name + "b",
            {"type": "cone", "radius": r, "top_radius": r + deep, "height": deep, "at": [x, y, self.h - deep]},
        )

    def window(self) -> None:
        w, d = self._size(10, self.w * 0.4), self._size(10, self.d * 0.4)
        x, y = self._size(3, self.w - w - 3), self._size(3, self.d - d - 3)
        self._cut(self._name("window"), _box(w, d, self.h, (x, y, 0)))

    def surface(self) -> None:
        r = self._size(10, 30)
        x, y = self._place(8)
        self._cut(
            self._name("surface"), {"type": "sphere", "radius": r, "at": [x, y, self.h + r * self._size(0.3, 0.8, 2)]}
        )

    def chamfer(self) -> None:
        sides = [["Body/x+", "Body/z+"], ["Body/x-", "Body/z+"]]
        self.rows.insert(
            1,
            {
                "id": self._name("chamfer"),
                "op": "chamfer",
                "distance": self._size(0.5, 2.5),
                "edges": sides[: int(self.r.integers(1, 3))],
            },
        )

    def make(self) -> dict:
        kinds = (
            "pocket",
            "slot",
            "step",
            "through_hole",
            "blind_hole",
            "counterbore",
            "countersink",
            "window",
            "surface",
        )
        for k in self.r.choice(
            kinds, int(self.r.integers(2, 8)), p=(0.2, 0.13, 0.12, 0.14, 0.12, 0.1, 0.08, 0.06, 0.05)
        ):
            getattr(self, k)()
        if self.r.random() < 0.3 and not any(q["id"].startswith("step") for q in self.rows):
            self.chamfer()
        return {"name": "practice part", "features": self.rows}


def practice_part(seed: int) -> dict:
    return PartMaker(seed).make()


__all__ = ["practice_part"]
