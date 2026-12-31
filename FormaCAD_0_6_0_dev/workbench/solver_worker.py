"""Worker process: reads one request, runs one fixed route, writes one answer.

A new kind of route is added by one entry in HANDLERS; the other handlers stay unchanged.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import inspect
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from workbench.core import clean, integer, number, require  # noqa: E402
from workbench.science import ROUTES  # noqa: E402

Result = tuple[Any, str]


def _structures(route: str, params: dict) -> Result:
    from workbench.structural_routes import PREFIX, entry

    function, allowed, required, _, _ = entry(route[len(PREFIX) :])
    require(set(required) <= set(params) <= set(allowed), "Invalid structural solver parameters")
    inspect.signature(function).bind(**params)
    return function(**params), inspect.getsourcefile(function)


def _structures_catalogue(_: str, params: dict) -> Result:
    from kernels.structures import industry
    from workbench.structural_routes import catalogue

    require(not params, "Catalogue accepts no parameters")
    return catalogue(), industry.__file__


def _structures_example(_: str, params: dict) -> Result:
    from kernels.structures import industry
    from workbench.structural_routes import PREFIX, entry

    require(set(params) == {"route"} and params["route"].startswith(PREFIX), "Structural route required")
    return entry(params["route"][len(PREFIX) :])[4], industry.__file__


def _model(_: str, params: dict) -> Result:
    from workbench import model_engine

    require(set(params) <= {"model_id", "discipline", "inputs", "upgraded", "verify"}, "Unknown model parameter")
    return model_engine.solve(**params), model_engine.__file__


def _function(route: str, params: dict) -> Result:
    """A route that names one function: bind the arguments to its signature and call it."""
    import numpy as np

    module, name = ROUTES[route].split(":")
    function = getattr(importlib.import_module(module), name)
    signature = inspect.signature(function)
    signature.bind(**params)
    arrays = {k for k, p in signature.parameters.items() if "ndarray" in str(p.annotation)}
    # JSON has only lists and text keys; give the solver the arrays and period numbers that it declares.
    params = {k: np.asarray(v, float) if k in arrays and isinstance(v, list) else v for k, v in params.items()}
    if route == "engineering.mrp":
        last = integer(params["periods"], "periods", 1, 1000) - 1
        params["demand"] = {
            item: {integer(int(t), "period", 0, last): number(q, "demand", 0, 1e12) for t, q in row.items()}
            for item, row in params["demand"].items()
        }
    return function(**params), inspect.getsourcefile(function)


HANDLERS: dict[str, Callable[[str, dict], Result]] = {
    "structures": _structures,
    "structures_catalogue": _structures_catalogue,
    "structures_example": _structures_example,
    "model": _model,
}


def run(request: dict) -> Result:
    route = request["route"]
    return HANDLERS.get(ROUTES[route], _function)(route, request["params"])


def limit_resources(seconds: int, memory_bytes: int) -> None:
    """Processor and memory limits where the operating system offers them (not on Windows)."""
    try:
        import resource
    except ImportError:
        return
    with contextlib.suppress(ValueError, OSError):
        resource.setrlimit(resource.RLIMIT_CPU, (max(1, seconds - 5), seconds))
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))


def answer(request: dict) -> dict[str, Any]:
    """Turn every outcome of a route into one readable answer."""
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result, path = run(request)
            result = clean(result)
        return {"ok": True, "result": result, "source_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    except ModuleNotFoundError as exc:
        return {"ok": False, "kind": "missing_component", "error": exc.name or str(exc)}
    except MemoryError:
        return {"ok": False, "kind": "memory", "error": "out of memory"}
    except Exception as exc:  # noqa: BLE001 -- process boundary: every failure becomes a readable answer
        return {"ok": False, "kind": "rejected", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def main() -> None:
    seconds, memory_bytes = (int(v) for v in sys.argv[1:3]) if len(sys.argv) > 2 else (45, 3_500_000_000)
    limit_resources(seconds, memory_bytes)
    text = json.dumps(answer(json.loads(sys.stdin.buffer.read())), allow_nan=False, separators=(",", ":"))
    print(text)


if __name__ == "__main__":
    main()
