"""Tool wear from the spindle load of equal parts: how much of the tool life is used, and unusual readings.

The core estimate counts the parts against the expected tool life, or follows the rise of the load to its limit;
the better of the two on unseen series stands for the core. The learned estimate was trained on simulated series:
the product's force model with a wear curve of three phases, changing material and noise. A warning for a single
unusual reading is a plain statistical rule.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .core import clean, integer, number, require
from .tree_model import TreeModel

MODEL = "wear_model"
CLEARLY_BETTER = 0.8
FEATURES = (
    "count",
    "used_of_expected",
    "ratio_now",
    "ratio_start",
    "slope_all",
    "slope_last",
    "bend",
    "noise",
    "ratio_max",
)
FEWEST = 8
RISE_AT_END = 0.35  # usual rise of the load at the end of the tool life
UNUSUAL = 5.0


def _slope(y: np.ndarray) -> float:
    x = np.arange(len(y)) - (len(y) - 1) / 2
    return float((x * (y - y.mean())).sum() / max((x * x).sum(), 1e-12))


def _smooth(y: np.ndarray) -> np.ndarray:
    """Running median of five; it keeps the trend and drops single peaks."""
    p = np.pad(y, 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(p, 5), axis=1)


def series_values(loads: np.ndarray, expected: float) -> list[float]:
    """Numbers that describe a load series so far; all loads as a share of the new tool."""
    n = len(loads)
    y = _smooth(loads) / np.median(loads[:5])
    last = y[-max(5, n // 4) :]
    half = n // 2
    return [
        math.log(n),
        n / expected,
        float(np.median(y[-3:])),
        float(np.median(y[: max(3, n // 5)])),
        _slope(y) * expected,
        _slope(last) * expected,
        (_slope(y[half:]) - _slope(y[: half + 1])) * expected,
        float(np.std(loads / np.median(loads[:5]) - y)),
        float(y.max()),
    ]


def core_shares(loads: np.ndarray, expected: float) -> tuple[float, float]:
    """Used share of the life from the count alone, and from the straight rise of the load."""
    y = _smooth(loads) / np.median(loads[:5])
    rise = max(float(np.median(y[-3:])) - 1, 0.0)
    return min(len(loads) / expected, 1.5), min(rise / RISE_AT_END, 1.5)


def simulated_series(rng: np.random.Generator) -> tuple[np.ndarray, float, float]:
    """One tool from new to worn: loads of equal parts, the expected life and the true life in parts."""
    from .cutting_choice import cutting_values
    from .cutting_data import MATERIALS

    key = str(rng.choice(list(MATERIALS)))
    m, d = MATERIALS[key], float(rng.uniform(5, 20))
    speed = m.vc_mill * float(rng.uniform(0.7, 1.4))
    v = cutting_values(
        key,
        d,
        m.flutes,
        3 * d,
        4 * d,
        speed,
        m.fz_share * d,
        d * float(rng.uniform(0.1, 0.8)),
        d * float(rng.uniform(0.1, 0.6)),
    )
    minutes = v["tool_life_min"] / float(rng.uniform(15, 150))
    expected = v["tool_life_min"] / minutes
    true = max(expected * float(np.exp(rng.normal(0, 0.3))), 10.0)
    t = np.arange(1, math.ceil(true) + 1) / true
    # quick start, steady wear, fast end
    start, end = float(rng.uniform(0.1, 0.25)), float(rng.uniform(0.15, 0.4))
    wear = start * (1 - np.exp(-t / 0.06)) + (1 - start - end) * t + end * np.exp((t - 1) / 0.07)
    rise = RISE_AT_END * float(np.exp(rng.normal(0, 0.25)))
    batch = np.repeat(rng.normal(0, 0.02, len(t) // 12 + 1), 12)[: len(t)]
    noise = rng.normal(0, float(rng.uniform(0.004, 0.025)), len(t))
    return v["power_kw"] * (1 + rise * wear) * (1 + batch + noise), expected, true


def _table(seed: int, tools: int) -> np.ndarray:
    rng, rows = np.random.default_rng(seed), []
    for _ in range(tools):
        loads, expected, true = simulated_series(rng)
        for share in rng.uniform(0.15, 1.0, 6):
            n = max(FEWEST, int(share * len(loads)))
            if n <= len(loads):
                rows.append(
                    [*series_values(loads[:n], expected), *core_shares(loads[:n], expected), min(n / true, 1.0)]
                )
    return np.array(rows)


def train() -> dict:
    from sklearn.ensemble import GradientBoostingRegressor

    from .tree_model import pack

    a, b = _table(1, 1500), _table(2, 400)
    k = len(FEATURES)
    trees = GradientBoostingRegressor(
        n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.7, min_samples_leaf=20, random_state=1
    ).fit(a[:, :k], a[:, -1])
    error = lambda guess: float(np.abs(np.clip(guess, 0, 1.0) - b[:, -1]).mean())
    count, rise = error(b[:, k]), error(b[:, k + 1])
    facts = {
        "features": list(FEATURES),
        "trained_on": "simulated load series from the product's force and tool-life models",
        "core": "parts against the expected tool life" if count <= rise else "straight rise of the load",
        "core_error": min(count, rise),
        "count_error": count,
        "rise_error": rise,
        "tests": len(b),
    }
    packed = pack(trees, facts)
    facts["learned_error"] = error(packed.predict(b[:, :k])[:, 0])
    packed.save(MODEL)
    return facts


@lru_cache(maxsize=1)
def model() -> TreeModel:
    return TreeModel.load(MODEL)


def unusual(loads: np.ndarray) -> list[dict]:
    """Rule: a reading far from the middle of its six neighbours before it."""
    out = []
    for k in range(6, len(loads)):
        near = loads[k - 6 : k]
        middle = float(np.median(near))
        width = max(1.4826 * float(np.median(np.abs(near - middle))), 0.005 * abs(middle))
        if abs(loads[k] - middle) > UNUSUAL * width and abs(loads[k] - middle) > 0.05 * abs(middle):
            out.append(
                {"part": k + 1, "load": float(loads[k]), "usual": middle, "change": float(loads[k] / middle - 1)}
            )
    return out


def wear_forecast(loads: list, expected_parts: float, replace_at: float = 0.9) -> dict:
    """Used share of the tool life and the parts that are left, from the load of each part made with this tool."""
    require(
        isinstance(loads, list) and FEWEST <= len(loads) <= 20000, f"At least {FEWEST} parts with a load are needed"
    )
    y = np.array([number(v, "load", 1e-9, 1e9) for v in loads])
    expected = number(expected_parts, "expected tool life in parts", 1, 1e6)
    limit = number(replace_at, "share of the life for a change", 0.2, 1.0)
    f = model().facts
    count, rise = core_shares(y, expected)
    core = count if f["core"].startswith("parts") else rise
    learned = float(np.clip(model().predict(np.array([series_values(y, expected)]))[0, 0], 0.01, 1.0))
    better = f["learned_error"] <= CLEARLY_BETTER * f["core_error"]
    share = learned if better else min(core, 1.0)
    n = len(y)
    left = max(int(n * (limit / max(share, 0.01) - 1)), 0)
    return clean(
        {
            "parts_made": n,
            "used_share": share,
            "parts_left": left,
            "used": "learned" if better else "core",
            "core_share": min(core, 1.0),
            "learned_share": learned,
            "change_tool": share >= limit,
            "unusual": unusual(y),
            "held_out": {k: f[k] for k in ("core_error", "learned_error", "core", "tests")},
            "trained_on": f["trained_on"],
            "reason": f"on {f['tests']} unseen series the core misses the used life by {100 * f['core_error']:.0f} points of 100, the learned model by {100 * f['learned_error']:.0f}",
            "scope": "a hint for the person at the machine; it never changes the program or the tool",
        }
    )


def example_series(seed: int = 11, share: float = 0.8) -> dict:
    """A simulated tool for trying the forecast."""
    loads, expected, _ = simulated_series(np.random.default_rng(integer(seed, "seed", 0, 10**6)))
    return {
        "loads": [round(float(v), 4) for v in loads[: max(FEWEST + 2, int(share * len(loads)))]],
        "expected_parts": round(expected, 1),
    }


__all__ = ["example_series", "wear_forecast"]
