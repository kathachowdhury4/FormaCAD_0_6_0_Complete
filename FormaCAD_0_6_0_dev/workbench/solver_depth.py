"""Checkpointed, bounded numerical refinement. Agreement is not certification."""

from __future__ import annotations

import ast
import hashlib
import logging
import math
import re
import sqlite3
import time
import uuid
from pathlib import Path
from threading import BoundedSemaphore

import mpmath
import numpy as np
from scipy.linalg import solve_banded

from .core import ConflictError, InputError, canonical, digest, integer, number, require
from .models import expression, run_model

LOG = logging.getLogger(__name__)
_SLOTS = BoundedSemaphore(2)
FAMILIES = {
    "root": {"expression": "x*x-2", "interval": ["1", "2"]},
    "quadrature": {"expression": "exp(x)", "interval": ["0", "1"]},
    "elliptic_1d": {"diffusion": "1+x", "reaction": "0", "source": "4*x", "interval": [0, 1], "boundary": [0, 0]},
    "ode": {
        "kind": "ode",
        "states": ["y"],
        "derivatives": ["-y"],
        "initial": [1],
        "time": [0, 1],
        "provenance": "analytic exponential benchmark",
        "samples": 21,
        "method": "DOP853",
    },
}
_DECIMAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE]([+-]?\d+))?")


class ResourceLimit(InputError):
    """A stage needs a larger explicitly requested resource allowance."""


def _decimal(ctx, value):
    require(type(value) in (str, int, float), "Decimal required")
    text = str(value)
    match = _DECIMAL.fullmatch(text)
    require(len(text) <= 512 and match is not None and abs(int(match[1] or 0)) <= 10000, "Invalid decimal")
    result = ctx.mpf(text)
    require(ctx.isfinite(result), "Nonfinite decimal")
    return result


def _formula(ctx, text):
    """Evaluate a small real mathematical language without eval or imports."""
    require(isinstance(text, str) and 1 <= len(text) <= 500, "Expression size")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise InputError("Invalid mathematical expression") from exc
    require(len(list(ast.walk(tree))) <= 100, "Expression complexity")
    functions = {n: getattr(ctx, n) for n in ("sin", "cos", "tan", "exp", "log", "sqrt", "sinh", "cosh", "tanh", "erf")}
    functions["abs"] = abs
    names = {"pi": ctx.pi, "e": ctx.e}

    def bind(node):
        if isinstance(node, ast.Constant):
            require(type(node.value) in (float, int), "Only real constants are supported")
            value = _decimal(ctx, ast.get_source_segment(text, node))
            return lambda x: value
        if isinstance(node, ast.Name):
            require(node.id in {"x", *names}, "Unknown mathematical variable")
            return (lambda x: x) if node.id == "x" else (lambda x: names[node.id])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            f = bind(node.operand)
            return (lambda x: f(x)) if isinstance(node.op, ast.UAdd) else (lambda x: -f(x))
        if isinstance(node, ast.BinOp):
            f, g = bind(node.left), bind(node.right)
            if isinstance(node.op, ast.Add):
                return lambda x: f(x) + g(x)
            if isinstance(node.op, ast.Sub):
                return lambda x: f(x) - g(x)
            if isinstance(node.op, ast.Mult):
                return lambda x: f(x) * g(x)
            if isinstance(node.op, ast.Div):
                return lambda x: f(x) / g(x)
            if isinstance(node.op, ast.Pow):

                def power(x):
                    exponent = g(x)
                    require(abs(exponent) <= 1000, "Exponent budget")
                    return f(x) ** exponent

                return power
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions:
            require(len(node.args) == 1 and not node.keywords, "Function takes one argument")
            f, g = functions[node.func.id], bind(node.args[0])
            return lambda x: f(g(x))
        raise InputError("Unsupported mathematical expression")

    evaluator = bind(tree.body)

    def checked(x):
        try:
            result = evaluator(x)
            require(isinstance(result, ctx.mpf) and ctx.isfinite(result), "Expected finite real result")
            require(abs(result) <= ctx.mpf("1e10000"), "Expression magnitude budget")
            return result
        except (ArithmeticError, ValueError) as exc:
            raise InputError("Expression outside real numerical domain") from exc

    return checked


def _precision(level, max_dps):
    dps = 32 + 16 * level
    if dps > max_dps:
        raise ResourceLimit("Increase decimal precision allowance or stop refinement")
    ctx = mpmath.mp.clone()
    ctx.dps = dps
    return ctx


def _budget(work, budget):
    if work > budget:
        raise ResourceLimit(f"Stage requires at least {work} work units")


def _interval(ctx, problem):
    interval = problem["interval"]
    require(isinstance(interval, list) and len(interval) == 2, "Two interval endpoints required")
    a, b = (_decimal(ctx, v) for v in interval)
    require(a < b, "Interval must be increasing")
    return a, b


def _strings(ctx, values):
    return [ctx.nstr(v, ctx.dps) for v in values]


def _root(problem, level, budget, max_dps):
    ctx = _precision(level, max_dps)
    a, b = _interval(ctx, problem)
    f = _formula(ctx, problem["expression"])
    iterations = math.ceil(ctx.dps * math.log2(10)) + 4
    _budget(iterations + 3, budget)
    fa, fb = f(a), f(b)
    require(fa == 0 or fb == 0 or ctx.sign(fa) != ctx.sign(fb), "Root must be bracketed")
    if fa == 0:
        b = a
    elif fb == 0:
        a = b
    else:
        for _ in range(iterations):
            c = (a + b) / 2
            if c == a or c == b:
                break
            fc = f(c)
            if fc == 0:
                a = b = c
                break
            if ctx.sign(fc) == ctx.sign(fa):
                a, fa = c, fc
            else:
                b, fb = c, fc
    value = (a + b) / 2
    return {
        "values": _strings(ctx, [value]),
        "precision_digits": ctx.dps,
        "work_units": iterations + 3,
        "bracket": _strings(ctx, [a, b]),
        "conditional_bracket_width": ctx.nstr(b - a, ctx.dps),
        "residual": ctx.nstr(abs(f(value)), ctx.dps),
        "scope": "Bisection; bracket is conditional on continuity and finite-precision sign evaluations.",
    }


def _quadrature(problem, level, budget, max_dps):
    ctx = _precision(level, max_dps)
    if level >= budget.bit_length():
        raise ResourceLimit("Panel count exceeds work allowance")
    panels = 2**level
    work = 8 * panels
    _budget(work, budget)
    a, b = _interval(ctx, problem)
    f = _formula(ctx, problem["expression"])
    nodes, weights = ctx.gauss_quadrature(8, "legendre")
    h = (b - a) / panels
    value = ctx.fsum(
        h / 2 * ctx.fsum(weights[j] * f(a + (i + ctx.mpf(".5")) * h + nodes[j] * h / 2) for j in range(8))
        for i in range(panels)
    )
    return {
        "values": _strings(ctx, [value]),
        "precision_digits": ctx.dps,
        "work_units": work,
        "panels": panels,
        "scope": "Composite Gauss–Legendre; agreement is empirical, not a rigorous quadrature error bound.",
    }


def _elliptic(problem, level, budget, max_dps):
    # A conservative flux discretization of -(k u')' + c u = f.
    if level >= budget.bit_length():
        raise ResourceLimit("Grid exceeds work allowance")
    n = 16 * 2**level
    _budget(4 * n, budget)
    require(n <= 1_000_000, "Grid deployment limit")
    a, b = [number(x, "endpoint", -1e6, 1e6) for x in problem["interval"]]
    left, right = [number(x, "boundary", -1e12, 1e12) for x in problem["boundary"]]
    require(b > a, "Interval must be increasing")
    x = np.linspace(a, b, n + 1)
    h = (b - a) / n

    def sample(key, points):
        f = expression(problem[key], {"x"})
        return np.array([f({"x": float(p)}) for p in points])

    k = sample("diffusion", (x[1:] + x[:-1]) / 2)
    c = sample("reaction", x[1:-1])
    rhs = sample("source", x[1:-1])
    require(np.min(k) > 0 and np.min(c) >= 0, "Coercivity requires positive diffusion and nonnegative reaction")
    low, high = k[:-1] / h**2, k[1:] / h**2
    diag = low + high + c
    rhs[0] += low[0] * left
    rhs[-1] += high[-1] * right
    ab = np.zeros((3, n - 1))
    ab[0, 1:] = -high[:-1]
    ab[1] = diag
    ab[2, :-1] = -low[1:]
    u = solve_banded((1, 1), ab, rhs)
    r = diag * u - rhs
    r[1:] -= low[1:] * u[:-1]
    r[:-1] -= high[:-1] * u[1:]
    scaled = np.max(np.abs(r)) / max(1.0, np.max(np.abs(diag * u)), np.max(np.abs(rhs)))
    sample_values = np.interp(np.linspace(a, b, 17), x, np.r_[left, u, right])
    return {
        "values": [repr(float(v)) for v in sample_values],
        "precision_digits": 15,
        "work_units": 4 * n,
        "cells": n,
        "scaled_residual": float(scaled),
        "scope": "Uniform 1D conservative elliptic problem; no arbitrary 3D CAD mesh claim.",
    }


def _ode(problem, level, budget, max_dps):
    if level > 8:
        raise ResourceLimit("Double-precision ODE tolerance floor reached")
    rtol = 10.0 ** (-4 - level)
    atol = 10.0 ** (-6 - level)
    result = run_model({**problem, "rtol": rtol, "atol": atol, "evaluation_budget": min(budget, 200000)})
    sample_values = [v for name in problem["states"] for v in result["states"][name]]
    return {
        "values": [repr(float(v)) for v in sample_values],
        "precision_digits": 15,
        "work_units": result["evaluation_count"],
        "rtol": rtol,
        "atol": atol,
        "scope": "Successively tighter ODE tolerances on identical output samples, double precision.",
    }


RUNNERS = {"root": _root, "quadrature": _quadrature, "elliptic_1d": _elliptic, "ode": _ode}


def catalogue():
    return [
        {"id": key, "example": value, "qualification": "not independently qualified"} for key, value in FAMILIES.items()
    ]


def _validate_spec(family, problem, atol, rtol):
    require(isinstance(family, str) and family in RUNNERS and isinstance(problem, dict), "Unknown depth family")
    require(len(canonical(problem)) <= 50_000, "Problem size")
    ctx = mpmath.mp.clone()
    a, r = _decimal(ctx, atol), _decimal(ctx, rtol)
    require(a > 0 and 0 <= r <= 1, "Positive absolute and nonnegative relative tolerance required")
    if family in ("root", "quadrature"):
        require(set(problem) == {"expression", "interval"}, "Invalid scalar problem fields")
        _interval(ctx, problem)
        _formula(ctx, problem["expression"])
    elif family == "elliptic_1d":
        require(
            set(problem) == {"diffusion", "reaction", "source", "interval", "boundary"},
            "Invalid elliptic problem fields",
        )
        require(
            all(isinstance(problem[k], list) and len(problem[k]) == 2 for k in ("interval", "boundary")),
            "Interval and boundary pairs required",
        )
    else:
        require(problem.get("kind") == "ode", "ODE problem required")


def _agreement(old, stage, atol, rtol):
    ctx = mpmath.mp.clone()
    ctx.dps = max(50, stage["precision_digits"] + 12)
    a, r = _decimal(ctx, atol), _decimal(ctx, rtol)
    v = [ctx.mpf(x) for x in stage["values"]]
    if old is None:
        return False, None
    w = [ctx.mpf(x) for x in old["values"]]
    require(len(v) == len(w), "Changing comparison grid")
    ratio = max(abs(x - y) / (a + r * abs(x)) for x, y in zip(v, w))
    meets = ratio <= 1
    if "conditional_bracket_width" in stage:
        meets = meets and ctx.mpf(stage["conditional_bracket_width"]) <= a + r * abs(v[0])
    if "scaled_residual" in stage:
        meets = meets and stage["scaled_residual"] <= 1e-8
    if stage["precision_digits"] == 15:
        # Reject precision claims below a conservative roundoff floor.
        scale = max(ctx.mpf(1), max(abs(x) for x in v))
        meets = meets and a + r * min(abs(x) for x in v) >= ctx.mpf("2e-15") * scale
    else:
        scale = max(ctx.mpf(1), max(abs(x) for x in v))
        meets = meets and a + r * min(abs(x) for x in v) >= ctx.power(10, 3 - stage["precision_digits"]) * scale
    return bool(meets), ctx.nstr(ratio, 12)


class DepthStore:
    """Product-scoped durable refinement state; compare-and-swap prevents stale writes."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS depth_jobs (id TEXT PRIMARY KEY, version INTEGER NOT NULL, state BLOB NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS depth_history (id TEXT, level INTEGER, stage BLOB NOT NULL, PRIMARY KEY(id,level))"
            )

    def _db(self):
        return sqlite3.connect(self.path, timeout=10)

    def _source(self):
        h = hashlib.sha256()
        for path in (Path(__file__), Path(__file__).with_name("models.py")):
            h.update(path.read_bytes())
        h.update(mpmath.__version__.encode())
        h.update(np.__version__.encode())
        import scipy

        h.update(scipy.__version__.encode())
        return h.hexdigest()

    def create(self, family, problem, atol="1e-8", rtol="1e-8"):
        _validate_spec(family, problem, atol, rtol)
        job = {
            "id": uuid.uuid4().hex,
            "version": 0,
            "family": family,
            "problem": problem,
            "spec_sha256": digest([family, problem, atol, rtol]),
            "source_sha256": self._source(),
            "atol": str(atol),
            "rtol": str(rtol),
            "next_level": 0,
            "streak": 0,
            "latest": None,
            "status": "ready",
            "qualified": False,
            "adopted": False,
        }
        with self._db() as db:
            db.execute("INSERT INTO depth_jobs VALUES (?,?,?)", (job["id"], 0, canonical(job)))
        return job

    def load(self, id):
        import json

        with self._db() as db:
            row = db.execute("SELECT state FROM depth_jobs WHERE id=?", (id,)).fetchone()
        require(row is not None, "Unknown depth job")
        return json.loads(row[0])

    def history(self, id, offset=0, limit=50):
        import json

        self.load(id)
        offset = integer(offset, "offset", 0, 1_000_000)
        limit = integer(limit, "limit", 1, 100)
        with self._db() as db:
            rows = db.execute(
                "SELECT stage FROM depth_history WHERE id=? ORDER BY level LIMIT ? OFFSET ?", (id, limit, offset)
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def advance(self, id, expected_version, stages=1, work_budget=20000, max_dps=256):
        stages = integer(stages, "stages per call", 1, 8)
        work_budget = integer(work_budget, "work budget", 1, 2000000)
        max_dps = integer(max_dps, "precision budget", 32, 2048)
        require(
            type(expected_version) is int and expected_version >= 0, "Expected version must be a nonnegative integer"
        )
        job = self.load(id)
        if job["version"] != expected_version:
            raise ConflictError("Stale refinement revision")
        require(job["source_sha256"] == self._source(), "Solver implementation changed; create a new job")
        require(_SLOTS.acquire(blocking=False), "Refinement capacity busy")
        records = []
        start = time.monotonic()
        try:
            job["status"] = "paused"
            job.pop("reason", None)
            remaining = work_budget
            for _ in range(stages):
                if remaining <= 0 or time.monotonic() - start > 10:
                    job["reason"] = "Per-call cooperative work/time allowance reached"
                    break
                level = job["next_level"]
                try:
                    stage = RUNNERS[job["family"]](job["problem"], level, remaining, max_dps)
                except ResourceLimit as exc:
                    job["status"] = "resource_limit"
                    job["reason"] = str(exc)
                    break
                except InputError as exc:
                    if "evaluation budget" in str(exc):
                        job["status"] = "resource_limit"
                        job["reason"] = str(exc)
                        break
                    raise
                ok, ratio = _agreement(job["latest"], stage, job["atol"], job["rtol"])
                job["streak"] = job["streak"] + 1 if ok else 0
                stage.update(level=level, agreement=ok, normalized_difference=ratio)
                job["latest"] = stage
                job["next_level"] += 1
                remaining -= stage["work_units"]
                records.append(stage)
                if job["streak"] >= 2:
                    job["status"] = "converged_estimate"
                    break
            job["version"] += 1
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                updated = db.execute(
                    "UPDATE depth_jobs SET version=?,state=? WHERE id=? AND version=?",
                    (job["version"], canonical(job), id, expected_version),
                )
                if updated.rowcount != 1:
                    raise ConflictError("Concurrent refinement update")
                for stage in records:
                    db.execute("INSERT INTO depth_history VALUES (?,?,?)", (id, stage["level"], canonical(stage)))
            LOG.info("refinement family=%s stages=%d status=%s", job["family"], len(records), job["status"])
            return job
        finally:
            _SLOTS.release()
