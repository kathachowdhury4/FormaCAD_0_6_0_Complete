"""AI design loop: learn from real runs, propose the next design, check it with the core solver.

A Gaussian process learns the goal and every limit from the runs made so far. The next design is
the one with the largest expected improvement, weighted with the chance that all limits are kept.
Each proposal is calculated by the core workflow. A prediction is never returned as a result.
"""

from __future__ import annotations

import math
import warnings
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np

from .core import InputError, digest, integer, number, require

BLOCKED_GROUPS = {"Intelligence", "Data", "Models"}


@dataclass(frozen=True, slots=True)
class Variable:
    """One value of the input that the loop may change."""

    name: str
    path: str
    low: float
    high: float
    whole: bool = False

    def value(self, share: float) -> float | int:
        x = self.low + share * (self.high - self.low)
        return round(x) if self.whole else float(x)


@dataclass(frozen=True, slots=True)
class Limit:
    """A result that must stay below ``most`` or above ``least``."""

    result: str
    most: float | None
    least: float | None

    def excess(self, value: float) -> float:
        """Positive when the limit is broken, as a share of the limit."""
        parts = []
        if self.most is not None:
            parts.append((value - self.most) / max(abs(self.most), 1e-12))
        if self.least is not None:
            parts.append((self.least - value) / max(abs(self.least), 1e-12))
        return max(parts)


@dataclass(slots=True)
class Run:
    shares: np.ndarray
    values: dict[str, float]
    goal: float | None = None
    excess: list[float] | None = None
    refused: str = ""
    source: str = "start plan"
    predicted: float | None = None

    @property
    def allowed(self) -> bool:
        return self.goal is not None and max(self.excess, default=-1.0) <= 1e-9


def _steps(path: str) -> list[str | int]:
    require(isinstance(path, str) and 1 <= len(path) <= 200, "Path required, for example loads.0.force")
    return [int(p) if p.lstrip("-").isdigit() else p for p in path.split(".")]


def _read(data: Any, path: str) -> float:
    for step in _steps(path):
        try:
            data = data[step]
        except (KeyError, IndexError, TypeError) as exc:
            raise InputError(f"No value at {path}") from exc
    if isinstance(data, list) and data and all(isinstance(v, int | float) for v in data):
        data = max(data, key=abs)
    return number(data, path, -1e30, 1e30)


def _write(data: Any, path: str, value: float) -> None:
    *front, last = _steps(path)
    for step in front:
        try:
            data = data[step]
        except (KeyError, IndexError, TypeError) as exc:
            raise InputError(f"No input at {path}") from exc
    known = (
        last in data
        if isinstance(data, dict)
        else isinstance(last, int) and isinstance(data, list) and -len(data) <= last < len(data)
    )
    require(known, f"No input at {path}")
    data[last] = value


def _latin(count: int, width: int, rng: np.random.Generator) -> np.ndarray:
    """Start plan: every variable is sampled once in each of ``count`` equal parts of its range."""
    return np.column_stack([(rng.permutation(count) + rng.random(count)) / count for _ in range(width)])


def _learn(x: np.ndarray, y: np.ndarray, seed: int) -> Any:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.full(x.shape[1], 0.5), (0.05, 20.0), 2.5) + WhiteKernel(
        1e-6, (1e-10, 1e-2)
    )
    model = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(x, y)


def _normal(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.special import ndtr

    return ndtr(z), np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


class DesignLoop:
    """One search. The calculation is passed in, so the loop can be tested with a plain formula."""

    def __init__(
        self, calculate, variables: list[Variable], terms: list[dict], limits: list[Limit], smaller: bool, seed: int
    ) -> None:
        self._calculate = calculate
        self._variables = variables
        self._terms = terms
        self._limits = limits
        self._sign = 1.0 if smaller else -1.0
        self._rng = np.random.default_rng(seed)
        self._seed = seed
        self.runs: list[Run] = []

    def try_design(self, shares: np.ndarray, source: str, predicted: float | None = None) -> Run:
        values = {v.name: v.value(float(s)) for v, s in zip(self._variables, shares, strict=True)}
        run = Run(np.asarray(shares, float), values, source=source, predicted=predicted)
        try:
            result = self._calculate(values)
            run.goal = sum(
                t["weight"] * (values[t["variable"]] if "variable" in t else _read(result, t["result"]))
                for t in self._terms
            )
            run.excess = [limit.excess(_read(result, limit.result)) for limit in self._limits]
        except (InputError, ValueError, ArithmeticError) as exc:
            run.refused = str(exc)[:160]
        self.runs.append(run)
        return run

    def best(self) -> Run | None:
        allowed = [r for r in self.runs if r.allowed]
        return min(allowed, key=lambda r: self._sign * r.goal) if allowed else None

    def propose(self) -> tuple[np.ndarray, float]:
        """Expected improvement times the chance of keeping every limit."""
        known = [r for r in self.runs if r.goal is not None]
        x = np.array([r.shares for r in known])
        goals = np.array([r.goal for r in known])
        # Goals that span orders of magnitude are learned as logarithms.
        wide = goals.min() > 0 and goals.max() > 10 * goals.min()
        y = self._sign * (np.log(goals) if wide else goals)
        points = self._rng.random((3000, x.shape[1]))
        best = self.best()
        if best is not None:
            near = np.clip(best.shares + self._rng.normal(0, 0.06, (1000, x.shape[1])), 0, 1)
            points = np.vstack([points, near])
        mean, spread = _learn(x, y, self._seed).predict(points, return_std=True)
        spread = np.maximum(spread, 1e-12)
        chance = np.ones(len(points))
        for k in range(len(self._limits)):
            m, s = _learn(x, np.clip([r.excess[k] for r in known], -5, 5), self._seed).predict(points, return_std=True)
            chance *= _normal(-m / np.maximum(s, 1e-12))[0]
        if best is None:
            score = chance + 1e-3 * spread / spread.max()
        else:
            target = self._sign * (math.log(best.goal) if wide else best.goal)
            z = (target - mean) / spread
            area, height = _normal(z)
            score = spread * (z * area + height) * chance
        taken = np.array([r.shares for r in self.runs])
        gap = np.min(np.linalg.norm(points[:, None] - taken[None], axis=2), axis=1)
        score = np.where(gap > 1e-4, score, -np.inf)
        k = int(np.argmax(score))
        guess = self._sign * float(mean[k])
        return points[k], math.exp(guess) if wide else guess


def _variables(rows: list[dict]) -> list[Variable]:
    require(isinstance(rows, list) and 1 <= len(rows) <= 8, "One to eight variables required")
    out = []
    for row in rows:
        require(
            isinstance(row, dict)
            and set(row) <= {"name", "path", "low", "high", "whole"}
            and {"path", "low", "high"} <= set(row),
            "Variable needs path, low and high",
        )
        low, high = number(row["low"], "low", -1e12, 1e12), number(row["high"], "high", -1e12, 1e12)
        require(low < high, "low must be below high")
        out.append(Variable(str(row.get("name", row["path"])), row["path"], low, high, bool(row.get("whole", False))))
    require(len({v.name for v in out}) == len(out), "Variable names must differ")
    return out


def _limits(rows: list[dict]) -> list[Limit]:
    out = []
    for row in rows or []:
        require(
            isinstance(row, dict) and set(row) <= {"result", "most", "least"} and "result" in row and len(row) >= 2,
            "Limit needs result and most or least",
        )
        out.append(
            Limit(
                row["result"],
                *(None if row.get(k) is None else number(row[k], k, -1e30, 1e30) for k in ("most", "least")),
            )
        )
    require(len(out) <= 6, "At most six limits")
    return out


def _terms(rows: list[dict], names: set[str]) -> list[dict]:
    require(isinstance(rows, list) and 1 <= len(rows) <= 6, "One to six goal terms required")
    out = []
    for row in rows:
        require(
            isinstance(row, dict)
            and ("result" in row) != ("variable" in row)
            and set(row) <= {"result", "variable", "weight"},
            "Goal term needs result or variable",
        )
        require("variable" not in row or row["variable"] in names, "Goal term names an unknown variable")
        out.append({**row, "weight": number(row.get("weight", 1), "weight", -1e12, 1e12)})
    return out


def improve_design(
    operation: str,
    payload: dict,
    variables: list[dict],
    goal: list[dict],
    limits: list[dict] | None = None,
    smaller_is_better: bool = True,
    runs: int = 24,
    seed: int = 7,
    min_improvement: float = 0.05,
    compare_plain_search: bool = True,
    consent: bool = False,
) -> dict[str, Any]:
    """Improve the input of any calculation workflow. The start design stays unless a better one is calculated."""
    from .operations import BY_ID

    require(operation in BY_ID and BY_ID[operation].group not in BLOCKED_GROUPS, "Choose a calculation workflow")
    require(isinstance(payload, dict) and type(consent) is bool, "Workflow input and permission required")
    known = _variables(variables)
    terms, bounds = _terms(goal, {v.name for v in known}), _limits(limits or [])
    count = integer(runs, "runs", 8, 80)
    gain = number(min_improvement, "min_improvement", 0, 0.99)
    seed = integer(seed, "seed", 0, 2**31 - 1)

    def calculate(values: dict[str, float]) -> dict:
        data = deepcopy(payload)
        for variable in known:
            _write(data, variable.path, values[variable.name])
        return BY_ID[operation].function(**data)

    start_values = [_read(payload, v.path) for v in known]
    shares = np.array([(x - v.low) / (v.high - v.low) for x, v in zip(start_values, known, strict=True)])
    require(bool(np.all((shares >= 0) & (shares <= 1))), "The start design must lie inside the ranges")
    loop = DesignLoop(calculate, known, terms, bounds, smaller_is_better, seed)
    start = loop.try_design(shares, "start design")
    require(start.goal is not None, f"The start design cannot be calculated: {start.refused}")
    out = {
        "operation": operation,
        "start": _show(start),
        "selected": "start",
        "release_authorized": False,
        "input_sha256": digest(payload),
    }
    if not consent:
        return {
            **out,
            "reason": "the start design is the default; no permission for the AI search",
            "history": [_show(start)],
        }
    first = min(max(5, 2 * len(known) + 1), count - 3)
    for row in _latin(first, len(known), loop._rng):
        loop.try_design(row, "start plan")
    while len(loop.runs) < count:
        if sum(r.goal is not None for r in loop.runs) < 3:
            loop.try_design(loop._rng.random(len(known)), "start plan")
            continue
        loop.try_design(*_with_source(loop.propose()))
    best, sign = loop.best(), 1.0 if smaller_is_better else -1.0
    wins = (
        best is not None
        and best is not start
        and (not start.allowed or sign * (start.goal - best.goal) > gain * max(abs(start.goal), 1e-300))
    )
    if wins:
        out["selected"] = "ai design"
        out["reason"] = "calculated by the core workflow, keeps every limit and " + (
            "is better than the start" if start.allowed else "the start design breaks a limit"
        )
        out["best"] = _show(best)
    else:
        out["reason"] = "no calculated design is better by the minimum gain" if best else "no design keeps every limit"
    guesses = [(r.predicted, r.goal) for r in loop.runs if r.predicted is not None and r.goal is not None]
    out["model_quality"] = {
        "predictions_checked": len(guesses),
        "median_relative_error": float(np.median([abs(a - b) / max(abs(b), 1e-12) for a, b in guesses]))
        if guesses
        else None,
    }
    if compare_plain_search:
        plain = DesignLoop(calculate, known, terms, bounds, smaller_is_better, seed + 1)
        for row in _latin(count, len(known), plain._rng):
            plain.try_design(row, "plain search")
        other = plain.best()
        out["plain_search"] = {"runs": count, "best_goal": other.goal if other else None}
    out["runs"] = len(loop.runs)
    out["history"] = [_show(r) for r in loop.runs]
    return out


def _with_source(proposal: tuple[np.ndarray, float]) -> tuple[np.ndarray, str, float]:
    return proposal[0], "ai proposal", proposal[1]


def _show(run: Run) -> dict[str, Any]:
    row = {"source": run.source, "values": run.values, "goal": run.goal, "allowed": run.allowed}
    if run.predicted is not None:
        row["predicted"] = run.predicted
    if run.refused:
        row["refused"] = run.refused
    return row
