"""Quick estimate of stress and movement while sizes change, learned from runs of the strength solver on this part.

Two models see the same runs. The core is a power law, as in most hand formulas. The learned one is a Gaussian
process on what the power law leaves over. Both are judged on runs that they have not seen, and the learned one is
used only when its error there is clearly smaller. An estimate never replaces a run of the solver.
"""

from __future__ import annotations

import math
import time
from copy import deepcopy
from typing import Any

import numpy as np

from .ai_design_loop import _latin, _read, _write
from .core import InputError, digest, integer, number, require
from .part_search import part_numbers

TARGETS = {"stress": "peak_away_mpa", "movement": "largest_movement_mm"}
GAIN = 0.8  # the learned model must bring the held-out error below this share of the core error
FOLDS = 6


def learn_estimate(
    case: dict, variables: list, runs: int = 24, seed: int = 11, seconds: float = 600, consent: bool = False
) -> dict[str, Any]:
    """Run the solver at spread sizes, fit both models, and keep the better one with its held-out error."""
    require(isinstance(case, dict) and "document" in case, "The strength case is missing")
    rows = _checked(variables, case["document"])
    count = integer(runs, "number of runs", 12, 60)
    if consent is not True:
        return {"models": None, "reason": "no permission to learn; the strength solver is used alone"}
    end, started = time.monotonic() + number(seconds, "time limit", 10, 900), time.monotonic()
    shares = _latin(count, len(rows), np.random.default_rng(seed))
    x, y, refused = [], [], []
    for share in shares:
        require(time.monotonic() < end, "The runs take too long. Choose a coarser mesh or fewer sizes.")
        sizes = [v["low"] * (v["high"] / v["low"]) ** s for v, s in zip(rows, share, strict=True)]
        document = deepcopy(case["document"])
        for v, size in zip(rows, sizes, strict=True):
            _write(document, v["path"], round(float(size), 6))
        try:
            facts = part_numbers(**{**case, "document": document, "mesh": "coarse"})["strength"]
        except InputError as exc:
            refused.append(str(exc))
            continue
        x.append(sizes)
        y.append([facts[k] for k in TARGETS.values()])
    require(
        len(x) >= max(10, 3 * len(rows) + 4),
        f"Only {len(x)} of {count} sizes could be calculated. Choose narrower ranges. Last reason: {(refused or ['none'])[-1]}",
    )
    x, y = np.log(np.array(x)), np.log(np.maximum(np.array(y), 1e-12))
    models = {name: _best_model(x, y[:, k]) for k, name in enumerate(TARGETS)}
    return {
        "variables": rows,
        "case_sha256": _fingerprint(case, rows),
        "x": x.tolist(),
        "models": models,
        "runs": len(x),
        "refused": len(refused),
        "seconds": time.monotonic() - started,
        "training": "only runs of the strength solver of this product, on this part, on a coarse mesh",
    }


def estimate(model: dict, case: dict, sizes: dict) -> dict[str, Any]:
    """Stress and movement at given sizes with a range for the error, and a warning outside of the learned sizes."""
    require(isinstance(model, dict) and "models" in model, "Learn the estimate first")
    rows = model["variables"]
    if _fingerprint(case, rows) != model["case_sha256"]:
        raise InputError("The part, the loads or the material changed in another way. Learn again.")
    values = [number(sizes.get(v["name"]), v["name"], 1e-9, 1e9) for v in rows]
    outside = [
        v["name"] for v, q in zip(rows, values, strict=True) if not v["low"] * (1 - 1e-9) <= q <= v["high"] * (1 + 1e-9)
    ]
    x = np.array(model["x"])
    at = np.log(np.array(values))[None]
    out: dict[str, Any] = {}
    for name, m in model["models"].items():
        mean, spread = _predict(m, x, at)
        margin = max(m["margin"], 1.645 * float(spread[0])) * (3 if outside else 1)
        centre = float(mean[0])
        out[name] = {
            "value": math.exp(centre),
            "low": math.exp(centre - margin),
            "high": math.exp(centre + margin),
            "model": m["used"],
        }
    span = np.maximum(np.ptp(x, axis=0), 1e-9)
    nearest = float(np.min(np.linalg.norm((x - at) / span, axis=1)))
    return {
        **out,
        "outside": outside,
        "warning": f"{', '.join(outside)}: outside of the learned sizes. Do not trust this number." if outside else "",
        "distance_to_runs": nearest,
        "confirmed": False,
        "note": "an estimate; the strength solver decides",
    }


def example_model() -> dict[str, Any]:
    """Input for the workflow example: a beam whose stress and movement follow the hand formula."""
    case = {
        "document": {
            "features": [{"id": "B", "op": "base", "shape": {"type": "box", "width": 40, "depth": 12, "height": 10}}]
        },
        "material": "steel_s235",
    }
    rows = [{"name": "h", "path": "features.0.shape.height", "low": 6.0, "high": 14.0}]
    h = np.exp(np.linspace(math.log(6), math.log(14), 12))
    x = np.log(h)[:, None]
    stress, movement = 6 * 500 * 40 / (12 * h**2), 4 * 500 * 40**3 / (210000 * 12 * h**3)
    models = {"stress": _best_model(x, np.log(stress)), "movement": _best_model(x, np.log(movement))}
    return {
        "model": {"variables": rows, "case_sha256": _fingerprint(case, rows), "x": x.tolist(), "models": models},
        "case": case,
        "sizes": {"h": 9.0},
    }


def _checked(variables: list, document: dict) -> list[dict]:
    require(isinstance(variables, list) and 1 <= len(variables) <= 4, "Choose one to four sizes")
    rows = []
    for v in variables:
        low, high = number(v.get("low"), "smallest size", 1e-6, 1e9), number(v.get("high"), "largest size", 1e-6, 1e9)
        require(low < high, f"{v.get('name')}: the smallest size must be below the largest")
        _read(document, v["path"])
        rows.append({"name": str(v["name"]), "path": v["path"], "low": low, "high": high})
    require(len({r["name"] for r in rows}) == len(rows), "Choose different sizes")
    return rows


def _fingerprint(case: dict, rows: list[dict]) -> str:
    """The case without the sizes that may change."""
    data = {
        k: deepcopy(case.get(k)) for k in ("document", "material", "supports", "loads", "heat", "reference_celsius")
    }
    data["document"].pop("name", None)
    for v in rows:
        _write(data["document"], v["path"], 0.0)
    return digest(data)


# -- models --------------------------------------------------------------------------------------
def _law(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exponents of a power law: a straight line in logarithms."""
    a = np.column_stack([np.ones(len(x)), x])
    return np.linalg.solve(a.T @ a + 1e-8 * np.eye(a.shape[1]), a.T @ y)


def _kernel(a: np.ndarray, b: np.ndarray, p: list[float]) -> np.ndarray:
    """Matérn 5/2 with one length for each size."""
    size, lengths = p[0], np.array(p[1:-1])
    d = np.sqrt(5) * np.sqrt(np.maximum(((a[:, None] - b[None]) ** 2 / lengths**2).sum(-1), 0))
    return size * (1 + d + d * d / 3) * np.exp(-d)


def _process(x: np.ndarray, y: np.ndarray) -> list[float]:
    """Size, lengths and noise with the highest likelihood."""
    from scipy.optimize import minimize

    def loss(q: np.ndarray) -> float:
        p = np.exp(q)
        k = _kernel(x, x, p) + (p[-1] + 1e-10) * np.eye(len(x))
        try:
            c = np.linalg.cholesky(k)
        except np.linalg.LinAlgError:
            return 1e6
        z = np.linalg.solve(c, y)
        return float(0.5 * z @ z + np.log(np.diag(c)).sum())

    spread, span = max(float(np.var(y)), 1e-10), np.maximum(np.ptp(x, axis=0), 1e-6)
    bounds = [
        (math.log(spread * 1e-3), math.log(spread * 1e3)),
        *((math.log(0.1 * s), math.log(20 * s)) for s in span),
        (math.log(1e-8), math.log(max(spread, 2e-8))),
    ]
    starts = [
        np.array([math.log(spread), *np.log(f * span), math.log(max(spread * n, 1.5e-8))])
        for f, n in ((1.0, 0.01), (3.0, 0.1), (0.4, 0.001))
    ]
    best = min(
        (minimize(loss, np.clip(s, [b[0] for b in bounds], [b[1] for b in bounds]), bounds=bounds) for s in starts),
        key=lambda r: r.fun,
    )
    return np.exp(best.x).tolist()


def _fit(x: np.ndarray, y: np.ndarray, kind: str) -> dict[str, Any]:
    law = _law(x, y)
    m: dict[str, Any] = {"used": kind, "law": law.tolist()}
    if kind == "learned":
        rest = y - np.column_stack([np.ones(len(x)), x]) @ law
        p = _process(x, rest)
        k = _kernel(x, x, p) + (p[-1] + 1e-10) * np.eye(len(x))
        m.update(process=p, weights=np.linalg.solve(k, rest).tolist())
    return m


def _predict(m: dict, x: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.column_stack([np.ones(len(at)), at]) @ np.array(m["law"])
    if m["used"] == "core":
        return mean, np.zeros(len(at))
    p = m["process"]
    cross = _kernel(at, x, p)
    k = _kernel(x, x, p) + (p[-1] + 1e-10) * np.eye(len(x))
    left = p[0] - np.einsum("ij,ji->i", cross, np.linalg.solve(k, cross.T))
    return mean + cross @ np.array(m["weights"]), np.sqrt(np.maximum(left + p[-1], 0))


def _held_out(x: np.ndarray, y: np.ndarray, kind: str) -> np.ndarray:
    """Relative error of each run, predicted by a model that has not seen it."""
    out = np.empty(len(x))
    for fold in range(FOLDS):
        test = np.arange(len(x)) % FOLDS == fold
        m = _fit(x[~test], y[~test], kind)
        out[test] = np.abs(np.expm1(_predict(m, x[~test], x[test])[0] - y[test]))
    return out


def _best_model(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    errors = {kind: _held_out(x, y, kind) for kind in ("core", "learned")}
    middle = {k: float(np.mean(e)) for k, e in errors.items()}
    used = "learned" if middle["learned"] < GAIN * middle["core"] else "core"
    m = _fit(x, y, used)
    # nine of ten held-out runs lie inside this range
    m["margin"] = float(np.log1p(np.quantile(errors[used], 0.9, method="higher")))
    m["held_out_error"] = middle
    m["held_out_worst"] = {k: float(e.max()) for k, e in errors.items()}
    return m
