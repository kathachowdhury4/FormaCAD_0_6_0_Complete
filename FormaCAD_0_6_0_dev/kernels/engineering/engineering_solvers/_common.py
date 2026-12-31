"""Shared helpers for the engineering solvers."""

from __future__ import annotations

import math

import numpy as np


def chk(value: float, limit: float, kind: str = "le") -> dict:
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float("nan")
    ok = (v <= limit) if kind == "le" else (v >= limit)
    return {"value": v, "limit": limit, "kind": kind, "pass": bool(ok and math.isfinite(v))}


def order(errors: list[float], h: list[float]) -> float:
    e = np.maximum(np.asarray(errors, float), 1e-300)
    return float(np.polyfit(np.log(h), np.log(e), 1)[0])


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)
