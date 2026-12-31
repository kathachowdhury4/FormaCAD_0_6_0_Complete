"""Practice pairs of parts that belong together, with the faces that truly meet. Drawn by the product itself."""

from __future__ import annotations

import math

import numpy as np

KINDS = ("pin", "lid", "ring", "flanges", "bracket")


def practice_pair(seed: int, kind: str | None = None) -> dict:
    """Two documents and the true mates as (kind, face of a, face of b). A face is named by the start of its name."""
    r = np.random.default_rng(seed)
    return {"pin": _pin, "lid": _lid, "ring": _ring, "flanges": _flanges, "bracket": _bracket}[
        kind or KINDS[seed % len(KINDS)]
    ](r)


def _size(r, low: float, high: float) -> float:
    return round(float(low * (high / low) ** r.random()), 2)


def _box(key, w, d, h, at=(0, 0, 0), op="base"):
    return {
        "id": key,
        "op": op,
        "shape": {"type": "box", "width": w, "depth": d, "height": h, "at": [round(float(v), 3) for v in at]},
    }


def _cylinder(key, radius, h, at=(0, 0, 0), op="cut"):
    return {
        "id": key,
        "op": op,
        "shape": {
            "type": "cylinder",
            "radius": round(float(radius), 4),
            "height": round(float(h), 3),
            "at": [round(float(v), 3) for v in at],
        },
    }


def _gap(r) -> float:
    """Play between a shaft and its hole."""
    return float(r.choice([0.0, 0.02, 0.05, 0.1, 0.25]))


def _extras(r, rows: list, w: float, d: float, h: float, keep: list, count: int) -> None:
    """Holes that have nothing to do with the pair."""
    for k in range(count):
        radius = _size(r, 1.5, 0.12 * min(w, d) + 2)
        for _ in range(20):
            x, y = r.uniform(radius + 2, w - radius - 2), r.uniform(radius + 2, d - radius - 2)
            if all(math.hypot(x - a, y - b) > radius + c + 1.5 for a, b, c in keep):
                keep.append((x, y, radius))
                rows.append(_cylinder(f"Extra{k + 1}", radius, h, (x, y, 0)))
                break


def _pin(r) -> dict:
    w, d, h, radius = _size(r, 40, 150), _size(r, 30, 100), _size(r, 5, 25), _size(r, 2.5, 9)
    x, y = r.uniform(radius + 4, w - radius - 4), r.uniform(radius + 4, d - radius - 4)
    plate = [_box("Body", w, d, h), _cylinder("Seat", radius + _gap(r), h, (x, y, 0))]
    _extras(r, plate, w, d, h, [(x, y, 2 * radius)], int(r.integers(0, 5)))
    long, head = h * r.uniform(1, 1.8), radius * r.uniform(1.4, 2)
    pin = [
        _cylinder("Shank", radius, long, op="base"),
        _cylinder("Head", head, radius * r.uniform(0.6, 1.5), (0, 0, long), "add"),
    ]
    return {"a": plate, "b": pin, "true": [("concentric", "Seat/", "Shank/"), ("coincident", "Body/z+", "Head/z-")]}


def _lid(r) -> dict:
    w, d, h, t = _size(r, 50, 160), _size(r, 40, 120), _size(r, 20, 60), _size(r, 3, 8)
    wall, screw = _size(r, 7, 11), _size(r, 1.5, 2.6)
    house = [_box("Body", w, d, h), _box("Pocket", w - 2 * wall, d - 2 * wall, h * 0.8, (wall, wall, h * 0.2), "cut")]
    lid = [_box("Cover", w, d, t)]
    for k, (x, y) in enumerate(
        [(wall / 2, wall / 2), (w - wall / 2, wall / 2), (w - wall / 2, d - wall / 2), (wall / 2, d - wall / 2)]
    ):
        house.append(_cylinder(f"Thread{k + 1}", screw, h * 0.4, (x, y, h * 0.6)))
        lid.append(_cylinder(f"Through{k + 1}", screw + _gap(r), t, (x, y, 0)))
    return {"a": house, "b": lid, "true": [("coincident", "Body/z+", "Cover/z"), ("concentric", "Thread", "Through")]}


def _ring(r) -> dict:
    seat, long, wide = _size(r, 5, 25), _size(r, 40, 150), _size(r, 6, 20)
    shaft = [
        _cylinder("Collar", seat * r.uniform(1.2, 1.5), long * 0.3, op="base"),
        _cylinder("Seat", seat, long * 0.4, (0, 0, long * 0.3), "add"),
        _cylinder("End", seat * r.uniform(0.6, 0.9), long * 0.3, (0, 0, long * 0.7), "add"),
    ]
    ring = [
        _cylinder("Ring", seat * r.uniform(1.7, 2.4), wide, op="base"),
        _cylinder("Bore", seat + _gap(r) * 0.4, wide),
    ]
    return {
        "a": shaft,
        "b": ring,
        "true": [("concentric", "Seat/cylinder", "Bore/"), ("coincident", "Collar/z+", "Ring/z")],
    }


def _flanges(r) -> dict:
    radius, t1, t2 = _size(r, 30, 90), _size(r, 6, 18), _size(r, 6, 18)
    bore, bolt, count = radius * r.uniform(0.25, 0.45), radius * r.uniform(0.05, 0.08), int(r.integers(3, 9))
    out = []
    for t, name in ((t1, "One"), (t2, "Two")):
        rows = [
            _cylinder(name, radius, t, op="base"),
            _cylinder("Neck", bore * 1.35, t * r.uniform(1.5, 4), (0, 0, t), "add"),
            _cylinder("Bore", bore, t * 8, (0, 0, -t)),
        ]
        for k in range(count):
            a = 2 * math.pi * k / count
            rows.append(
                _cylinder(f"Bolt{k + 1}", bolt, t, (0.75 * radius * math.cos(a), 0.75 * radius * math.sin(a), 0))
            )
        out.append(rows)
    return {
        "a": out[0],
        "b": out[1],
        "true": [("coincident", "One/z-", "Two/z-"), ("concentric", "Bore/", "Bore/"), ("concentric", "Bolt", "Bolt")],
    }


def _bracket(r) -> dict:
    w, d, t = _size(r, 40, 90), _size(r, 30, 70), _size(r, 4, 10)
    screw = _size(r, 2, 4)
    foot = [_box("Foot", w, d, t), _box("Wall", t, d, _size(r, 30, 80), (0, 0, t), "add")]
    W, D, H = w * r.uniform(1.4, 2.6), d * r.uniform(1.4, 2.6), _size(r, 8, 30)
    x0, y0 = (W - w) / 2, (D - d) / 2
    plate, keep = [_box("Body", round(W, 2), round(D, 2), H)], []
    for k, (x, y) in enumerate(
        [(0.55, 0.25), (0.55, 0.75)] if r.random() < 0.5 else [(0.4, 0.25), (0.8, 0.25), (0.8, 0.75), (0.4, 0.75)]
    ):
        foot.append(_cylinder(f"Slip{k + 1}", screw + _gap(r), t, (x * w, y * d, 0)))
        plate.append(_cylinder(f"Tap{k + 1}", screw, H * 0.7, (x0 + x * w, y0 + y * d, H * 0.3)))
        keep.append((x0 + x * w, y0 + y * d, screw * 2))
    _extras(r, plate, W, D, H, keep, int(r.integers(0, 3)))
    return {"a": plate, "b": foot, "true": [("coincident", "Body/z+", "Foot/z-"), ("concentric", "Tap", "Slip")]}
