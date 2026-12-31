"""Practice parts for the learned recognition: random plates, blocks, shafts and brackets with known features.

Every part is drawn by the product itself. The name of the step that made a face is its true label.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

LABELS = ("body", "hole", "pocket", "boss", "rib", "rounding", "chamfer")
STEMS = {"Hole": "hole", "Pocket": "pocket", "Boss": "boss", "Rib": "rib", "Round": "rounding", "Edge": "chamfer"}
FAMILIES = ("plate", "block", "shaft", "disc", "bracket", "housing")


def label_of(name: str) -> str:
    """True label from the name of a face."""
    step = name.split("/")[0].split("[")[0]
    return next((label for stem, label in STEMS.items() if step.startswith(stem)), "body")


class PartMaker:
    """Draws one random part of a family."""

    def __init__(self, random: np.random.Generator) -> None:
        self.r = random
        self.rows: list[dict] = []
        self.taken: list[tuple[float, float, float]] = []

    def between(self, low: float, high: float) -> float:
        return round(float(low * (high / low) ** self.r.random()), 2)

    def make(self, family: str) -> dict[str, Any]:
        getattr(self, f"_{family}")()
        return {"name": family, "features": self.rows}

    def _box(self, w: float, d: float, h: float) -> None:
        self.w, self.d, self.h = w, d, h
        self.rows.append({"id": "Body", "op": "base", "shape": {"type": "box", "width": w, "depth": d, "height": h}})

    def _spot(self, radius: float) -> tuple[float, float] | None:
        """A free place on the top face."""
        for _ in range(30):
            x, y = (
                float(self.r.uniform(radius * 1.35, s - radius * 1.35)) if s > 2.8 * radius else None
                for s in (self.w, self.d)
            )
            if x is None or y is None:
                return None
            if all(math.hypot(x - a, y - b) > radius + c + 1 for a, b, c in self.taken):
                self.taken.append((x, y, radius))
                return round(x, 3), round(y, 3)
        return None

    def _step(self, stem: str, op: str, shape: dict) -> None:
        number = 1 + sum(f["id"].startswith(stem) for f in self.rows)
        self.rows.append({"id": f"{stem}{number}", "op": op, "shape": shape})

    def _hole(self, top: float) -> None:
        radius = self.between(0.03, 0.12) * min(self.w, self.d)
        spot = self._spot(radius * 1.6)
        if spot is None:
            return
        depth = self.h if self.r.random() < 0.65 else self.h * self.r.uniform(0.3, 0.8)
        self._step(
            "Hole",
            "cut",
            {
                "type": "cylinder",
                "radius": round(radius, 3),
                "height": round(depth, 3),
                "at": [*spot, round(top - depth, 3)],
            },
        )
        if self.r.random() < 0.25:
            low = round(depth * 0.3, 3)
            self._step(
                "Hole",
                "cut",
                {
                    "type": "cylinder",
                    "radius": round(radius * 1.6, 3),
                    "height": low,
                    "at": [*spot, round(top - low, 3)],
                },
            )

    def _pocket(self, top: float) -> None:
        a, b = self.between(0.15, 0.45) * self.w, self.between(0.15, 0.45) * self.d
        spot = self._spot(math.hypot(a, b) / 2)
        if spot is None:
            return
        depth = round(self.h * self.r.uniform(0.2, 0.75), 3)
        at = [round(spot[0] - a / 2, 3), round(spot[1] - b / 2, 3), round(top - depth, 3)]
        self._step(
            "Pocket", "cut", {"type": "box", "width": round(a, 3), "depth": round(b, 3), "height": depth, "at": at}
        )
        if self.r.random() < 0.4:
            key = self.rows[-1]["id"]
            edges = [[f"{key}/x{s}", f"{key}/y{t}"] for s in "-+" for t in "-+"]
            self._blend("Pocket", 0.2 * min(a, b), edges)

    def _boss(self, top: float) -> None:
        high = round(self.h * self.r.uniform(0.3, 1.2), 3)
        if self.r.random() < 0.7:
            radius = self.between(0.06, 0.2) * min(self.w, self.d)
            spot = self._spot(radius)
            if spot:
                self._step(
                    "Boss", "add", {"type": "cylinder", "radius": round(radius, 3), "height": high, "at": [*spot, top]}
                )
            return
        a, b = (self.between(0.12, 0.3) * s for s in (self.w, self.d))
        spot = self._spot(math.hypot(a, b) / 2)
        if spot:
            self._step(
                "Boss",
                "add",
                {
                    "type": "box",
                    "width": round(a, 3),
                    "depth": round(b, 3),
                    "height": high,
                    "at": [round(spot[0] - a / 2, 3), round(spot[1] - b / 2, 3), top],
                },
            )

    def _rib(self, top: float) -> None:
        thick = self.between(0.03, 0.07) * min(self.w, self.d)
        long = self.r.uniform(0.5, 1.0)
        high = round(min(self.w, self.d) * self.r.uniform(0.2, 0.5), 3)
        along = self.r.random() < 0.5
        size, side = (self.w, self.d) if along else (self.d, self.w)
        for _ in range(20):
            place, start = self.r.uniform(0.05, 0.9) * side, self.r.uniform(0, 1 - long) * size
            free = all(abs((b if along else a) - place - thick / 2) > c + thick for a, b, c in self.taken)
            if free:
                break
        else:
            return
        self.taken += [
            (start + f * long * size, place, thick * 2) if along else (place, start + f * long * size, thick * 2)
            for f in np.linspace(0, 1, 9)
        ]
        at = [start, place] if along else [place, start]
        w, d = (long * size, thick) if along else (thick, long * size)
        self._step(
            "Rib",
            "add",
            {
                "type": "box",
                "width": round(w, 3),
                "depth": round(d, 3),
                "height": high,
                "at": [round(at[0], 3), round(at[1], 3), top],
            },
        )

    def _blend(self, stem: str, size: float, edges: list) -> None:
        number = 1 + sum(f["id"].startswith("Round" if stem == "Pocket" else stem) for f in self.rows)
        name = "Round" if stem in ("Pocket", "Round") else "Edge"
        op, key = ("fillet", "radius") if name == "Round" else ("chamfer", "distance")
        self.rows.append(
            {"id": f"{name}{number}{'p' if stem == 'Pocket' else ''}", "op": op, key: round(size, 3), "edges": edges}
        )

    def _corners(self) -> None:
        if self.r.random() < 0.6:
            corners = [[f"Body/x{s}", f"Body/y{t}"] for s in "-+" for t in "-+"]
            chosen = [c for c in corners if self.r.random() < 0.8] or corners
            self._blend(
                "Round" if self.r.random() < 0.6 else "Edge", min(self.w, self.d) * self.r.uniform(0.03, 0.12), chosen
            )

    def _features(self, plan: dict[str, tuple[int, int]], top: float) -> None:
        for kind in ("rib", "pocket", "boss", "hole"):
            low, high = plan.get(kind, (0, 0))
            for _ in range(int(self.r.integers(low, high + 1))):
                getattr(self, f"_{kind}")(top)

    def _plate(self) -> None:
        self._box(self.between(60, 220), self.between(40, 150), self.between(4, 14))
        self._corners()
        self._features({"hole": (1, 7), "pocket": (0, 2), "boss": (0, 2), "rib": (0, 2)}, self.h)

    def _block(self) -> None:
        self._box(self.between(40, 120), self.between(30, 100), self.between(20, 70))
        self._corners()
        self._features({"hole": (0, 4), "pocket": (0, 2), "boss": (0, 1)}, self.h)

    def _housing(self) -> None:
        self._box(self.between(60, 160), self.between(50, 120), self.between(20, 60))
        self._corners()
        wall = min(self.w, self.d) * self.r.uniform(0.05, 0.12)
        depth = self.h * self.r.uniform(0.6, 0.9)
        self._step(
            "Pocket",
            "cut",
            {
                "type": "box",
                "width": round(self.w - 2 * wall, 3),
                "depth": round(self.d - 2 * wall, 3),
                "height": round(depth, 3),
                "at": [round(wall, 3), round(wall, 3), round(self.h - depth, 3)],
            },
        )
        for _ in range(int(self.r.integers(1, 5))):
            radius = self.between(0.03, 0.08) * min(self.w, self.d)
            spot = self._spot(radius + wall * 1.3)
            if spot:
                self._step(
                    "Hole",
                    "cut",
                    {"type": "cylinder", "radius": round(radius, 3), "height": round(self.h, 3), "at": [*spot, 0]},
                )

    def _shaft(self) -> None:
        radius, long = self.between(6, 30), self.between(50, 200)
        self.rows.append({"id": "Body", "op": "base", "shape": {"type": "cylinder", "radius": radius, "height": long}})
        z = long
        for _ in range(int(self.r.integers(0, 3))):
            radius = round(radius * self.r.uniform(0.6, 0.9), 3)
            step = round(long * self.r.uniform(0.15, 0.4), 3)
            self._step("Boss", "add", {"type": "cylinder", "radius": radius, "height": step, "at": [0, 0, round(z, 3)]})
            z += step
        if self.r.random() < 0.6:
            bore = round(radius * self.r.uniform(0.25, 0.6), 3)
            deep = round(z if self.r.random() < 0.3 else z * self.r.uniform(0.1, 0.4), 3)
            self._step(
                "Hole", "cut", {"type": "cylinder", "radius": bore, "height": deep, "at": [0, 0, round(z - deep, 3)]}
            )
        if self.r.random() < 0.6:
            self._blend("Edge", radius * 0.1, [["Body/cylinder", "Body/z-"]])

    def _disc(self) -> None:
        radius, h = self.between(25, 90), self.between(5, 25)
        self.rows.append({"id": "Body", "op": "base", "shape": {"type": "cylinder", "radius": radius, "height": h}})
        if self.r.random() < 0.5:
            self._step(
                "Boss",
                "add",
                {
                    "type": "cylinder",
                    "radius": round(radius * self.r.uniform(0.3, 0.5), 3),
                    "height": round(h * self.r.uniform(0.5, 2), 3),
                    "at": [0, 0, h],
                },
            )
        if self.r.random() < 0.8:
            self._step(
                "Hole",
                "cut",
                {
                    "type": "cylinder",
                    "radius": round(radius * self.r.uniform(0.1, 0.25), 3),
                    "height": 6 * h,
                    "at": [0, 0, -h],
                },
            )
        count = int(self.r.integers(3, 9))
        small, ring = radius * self.r.uniform(0.04, 0.09), radius * self.r.uniform(0.68, 0.82)
        for k in range(count):
            a = 2 * math.pi * k / count
            self._step(
                "Hole",
                "cut",
                {
                    "type": "cylinder",
                    "radius": round(small, 3),
                    "height": h,
                    "at": [round(ring * math.cos(a), 3), round(ring * math.sin(a), 3), 0],
                },
            )
        if self.r.random() < 0.5:
            self._blend("Edge" if self.r.random() < 0.5 else "Round", h * 0.12, [["Body/cylinder", "Body/z-"]])

    def _bracket(self) -> None:
        self._box(self.between(50, 120), self.between(30, 80), self.between(5, 12))
        thick, high = self.h, self.between(30, 90)
        self.rows.append(
            {
                "id": "Body2",
                "op": "add",
                "shape": {"type": "box", "width": thick, "depth": self.d, "height": high, "at": [0, 0, self.h]},
            }
        )
        self.taken.append((thick / 2, self.d / 2, max(thick, 1)))
        for _ in range(int(self.r.integers(1, 4))):
            self._hole(self.h)
        radius = min(self.d, high) * self.r.uniform(0.06, 0.15)
        plane = {"origin": [0, 0, 0], "normal": [1, 0, 0], "x": [0, 1, 0]}
        for k in range(int(self.r.integers(1, 3))):
            y = self.d * (k + 1) / 3
            self._step(
                "Hole",
                "cut",
                {
                    "type": "profile",
                    "loops": [{"center": [round(y, 3), round(self.h + high * 0.6, 3)], "radius": round(radius, 3)}],
                    "height": thick,
                    "plane": plane,
                },
            )
        if self.r.random() < 0.6:
            wide = max(3.0, self.d * 0.06)
            reach = min(self.w - thick, high) * 0.5
            points = [[thick, self.h], [round(thick + reach, 3), self.h], [thick, round(self.h + reach, 3)]]
            upright = {"origin": [0, round(self.d / 2 + wide / 2, 3), 0], "normal": [0, -1, 0], "x": [1, 0, 0]}
            self._step(
                "Rib",
                "add",
                {"type": "profile", "loops": [{"points": points}], "height": round(wide, 3), "plane": upright},
            )


def practice_part(seed: int, family: str | None = None) -> dict[str, Any]:
    """The same number always gives the same part."""
    random = np.random.default_rng(seed)
    return PartMaker(random).make(family or FAMILIES[seed % len(FAMILIES)])
