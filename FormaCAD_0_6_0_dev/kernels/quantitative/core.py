"""Typed numerical model definitions. Presets are executable configurations,
not claims of 1,500 novel algorithms. No evaluation of uploaded expressions."""

from __future__ import annotations
from dataclasses import dataclass
from copy import deepcopy
from typing import Callable
import math, json, hashlib, unicodedata, re
import numpy as np

FAMILIES = {}
MODELS = {}


@dataclass(frozen=True)
class Family:
    key: str
    title: str
    category: str
    level: str
    equation: str
    solve: Callable
    domain: str
    upgrade: Callable | None


def plain(x):
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, np.generic):
        return plain(x.item())
    if isinstance(x, complex):
        return {"real": plain(x.real), "imag": plain(x.imag)}
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError("Nonfinite numerical output")
        return x
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (str, int, bool, type(None))):
        return x
    raise ValueError("Unsupported numerical value")


def canonical(x):
    return json.dumps(plain(x), sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def bounded(x, depth=0, counter=None):
    if counter is None:
        counter = [0]
    counter[0] += 1
    if depth > 8 or counter[0] > 50000:
        raise ValueError("Parameter structure budget exceeded")
    if isinstance(x, dict):
        if len(x) > 100 or any(not isinstance(k, str) or len(k) > 80 for k in x):
            raise ValueError("Invalid parameter object")
        for v in x.values():
            bounded(v, depth + 1, counter)
    elif isinstance(x, list):
        if len(x) > 10000:
            raise ValueError("Parameter vector too large")
        for v in x:
            bounded(v, depth + 1, counter)
    elif type(x) in (float, int):
        if not math.isfinite(x) or abs(x) > 1e12:
            raise ValueError("Numeric parameter outside bound")
    elif isinstance(x, str):
        if len(x) > 300:
            raise ValueError("Parameter string too large")
    elif x is not None and type(x) != bool:
        raise ValueError("Unsupported parameter type")


def arr(x, ndim=1, max_size=10000):
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Numeric array required") from None
    if a.ndim != ndim or not a.size or a.size > max_size or not np.isfinite(a).all():
        raise ValueError("Invalid numeric array dimensions or bounds")
    return a


def integer(x, lo, hi):
    if type(x) not in (int, float) or int(x) != x or not lo <= x <= hi:
        raise ValueError(f"Integer {lo}–{hi} required")
    return int(x)


def positive(x, lo=0, hi=1e6):
    if type(x) not in (int, float) or not lo < x <= hi:
        raise ValueError("Positive parameter outside domain")
    return float(x)


def verify(value, **checks):
    """Checks are independent identities, residuals, or explicitly advisory diagnostics."""
    out = {}
    for k, v in checks.items():
        if isinstance(v, (bool, np.bool_)):
            out[k] = {"passed": bool(v)}
        else:
            error, tolerance = v
            error = float(error)
            tolerance = float(tolerance)
            out[k] = {
                "error": error,
                "tolerance": tolerance,
                "passed": bool(np.isfinite(error) and abs(error) <= tolerance),
            }
    return {
        "value": plain(value),
        "checks": plain(out),
        "verified": all(x["passed"] for x in out.values()) if out else False,
    }


def add(domain, key, title, category, level, equation, presets, solve, upgrade=None):
    if key in FAMILIES:
        raise RuntimeError("Duplicate family " + key)

    def title_key(v):
        return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKD", v).casefold())

    if any(title_key(title) == title_key(f.title) for f in FAMILIES.values()):
        raise RuntimeError("Duplicate normalized model family title " + title)
    group = Family(key, title, category, level, equation, solve, domain, upgrade)
    FAMILIES[key] = group
    assert len(presets) == 10
    sig = set()
    for i, (variant, p) in enumerate(presets, 1):
        p = plain(p)
        bounded(p)
        s = digest(p)
        if s in sig:
            raise RuntimeError("Duplicate configuration " + key)
        sig.add(s)
        model_id = f"{key}-{i:02d}"
        MODELS[model_id] = {
            "model_id": model_id,
            "family_id": key,
            "title": title + " — " + variant,
            "family": title,
            "domain": domain,
            "category": category,
            "level": level,
            "equation": equation,
            "variant": variant,
            "default_parameters": p,
            "parameter_sha256": s,
            "implementation": solve.__module__ + "." + solve.__name__,
            "upgrade_supported": False,
            "model_kind": "executable mathematical configuration",
        }


def execute(model_id, overrides=None):
    if model_id not in MODELS:
        raise ValueError("Unknown numerical model")
    meta = MODELS[model_id]
    family = FAMILIES[meta["family_id"]]
    overrides = {} if overrides is None else overrides
    if not isinstance(overrides, dict) or set(overrides) - set(meta["default_parameters"]):
        raise ValueError("Unknown model parameter")
    p = {**deepcopy(meta["default_parameters"]), **overrides}
    bounded(p)
    try:
        r = family.solve(p)
    except (ArithmeticError, IndexError, TypeError, np.linalg.LinAlgError) as exc:
        raise ValueError("Invalid problem or numerical failure") from exc
    r = plain(r)
    return {"model_id": model_id, "family_id": family.key, "parameters": p, "parameter_sha256": digest(p), **r}
