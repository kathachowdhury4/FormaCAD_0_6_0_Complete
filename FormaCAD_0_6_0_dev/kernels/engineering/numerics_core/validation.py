"""Input validation helpers that raise InputValidationError with the offending field in the error context."""

from __future__ import annotations

import math
from typing import Any, Mapping

from kernels.engineering.numerics_core.errors import InputValidationError, NumericalError


def require_finite(name: str, value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError) as e:
        raise InputValidationError(f"{name} must be a number", field=name, value=value) from e
    if not math.isfinite(v):
        raise InputValidationError(f"{name} must be finite", field=name, value=value)
    return v


def require_positive(name: str, value: Any, allow_zero: bool = False) -> float:
    v = require_finite(name, value)
    if v < 0 or (v == 0 and not allow_zero):
        raise InputValidationError(
            f"{name} must be {'non-negative' if allow_zero else 'positive'}", field=name, value=v
        )
    return v


def require_range(name: str, value: Any, lo: float | None = None, hi: float | None = None) -> float:
    v = require_finite(name, value)
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise InputValidationError(f"{name}={v} outside [{lo}, {hi}]", field=name, value=v, lo=lo, hi=hi)
    return v


def require_keys(name: str, mapping: Mapping, keys) -> Mapping:
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise InputValidationError(f"{name} is missing {missing}", field=name, missing=missing)
    return mapping


def ensure_finite_result(name: str, value: Any) -> float:
    """Guard a model output: a non-finite result is a NumericalError, not a silently propagated NaN."""
    try:
        v = float(value)
    except (TypeError, ValueError) as e:
        raise NumericalError(f"{name} returned a non-numeric result", result=value) from e
    if not math.isfinite(v):
        raise NumericalError(f"{name} returned a non-finite result", result=v)
    return v
