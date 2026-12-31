"""Gateway to the isolated solver process (Proxy pattern).

Every heavy calculation runs in its own process, so a crash or an endless loop cannot reach the
service. The gateway owns the policies: allowlist, size, time limit, parallel slots, retry of a
failed process start, and a circuit breaker for each route. All of them are passed in, so a test
can replace the process, the clock or a policy.

Only the start of a process is retried. A numerical result is never repeated in silence.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from kernels.runtime import (
    CircuitBreaker,
    CircuitOpenError,
    InfrastructureError,
    RetryPolicy,
    transient_launch_failure,
)

from .core import InputError, canonical, require
from .failures import (
    CapacityReached,
    CircuitOpen,
    OptionalComponentMissing,
    ResourceLimitExceeded,
    ServiceUnavailable,
    SolverRejected,
)

LOG = logging.getLogger("workbench.solver")
WORKER = Path(__file__).with_name("solver_worker.py")
KEPT_ENVIRONMENT = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "LANG", "LD_LIBRARY_PATH")
ONE_THREAD = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


@dataclass(frozen=True, slots=True)
class Limits:
    """Budget of one call."""

    seconds: float = 45.0
    request_bytes: int = 750_000
    response_bytes: int = 12_000_000
    memory_bytes: int = 3_500_000_000


@dataclass(frozen=True, slots=True)
class Completed:
    """What a launcher returns."""

    code: int
    output: bytes


class Launcher(Protocol):
    """Runs the worker once. Replaceable, for example by a queue on another computer."""

    def __call__(self, request: bytes, limits: Limits) -> Completed: ...


def launch_process(request: bytes, limits: Limits) -> Completed:
    """Default launcher: one clean Python process on this computer."""
    environment = {k: v for k, v in os.environ.items() if k in KEPT_ENVIRONMENT}
    environment.update(dict.fromkeys(ONE_THREAD, "1"), PYTHONNOUSERSITE="1", MPLBACKEND="Agg")
    command = [sys.executable, str(WORKER), str(int(limits.seconds)), str(limits.memory_bytes)]
    done = subprocess.run(  # noqa: S603 -- fixed command, no value from the request
        command,
        input=request,
        capture_output=True,
        cwd=WORKER.parents[1],
        env=environment,
        timeout=limits.seconds,
        check=False,
    )
    return Completed(done.returncode, done.stdout)


class SolverGateway:
    """Facade for all isolated routes."""

    def __init__(
        self,
        routes: Mapping[str, str],
        *,
        needs_permission: frozenset[str] = frozenset(),
        limits: Limits = Limits(),
        special_limits: Mapping[str, Limits] | None = None,
        launcher: Launcher = launch_process,
        retry: RetryPolicy = RetryPolicy(),
        breaker: Callable[[], CircuitBreaker] = CircuitBreaker,
        slots: int = 4,
        slot_wait_s: float = 60.0,
    ) -> None:
        self._routes = routes
        self._needs_permission = needs_permission
        self._limits = limits
        self._special = dict(special_limits or {})
        self._launch = launcher
        self._retry = retry
        self._new_breaker = breaker
        self._breakers: dict[str, CircuitBreaker] = {}
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(slots)
        self._slot_wait_s = slot_wait_s
        self._counts: dict[str, dict[str, int]] = {}

    def call(self, route: str, params: dict, *, opt_in: bool = False) -> dict[str, Any]:
        """Run one route. Raises an InputError for the user or a ServiceUnavailable for the operator."""
        require(route in self._routes, "Unknown solver route")
        limits = self._special.get(route, self._limits)
        require(type(params) is dict, "Solver parameters must be an object")
        request = canonical({"route": route, "params": params})
        require(len(request) <= limits.request_bytes, "Solver request too large")
        needs = route in self._needs_permission or params.get("upgraded") is True
        require(not needs or opt_in is True, "Explicit opt-in required for scientific refinement")
        library = route.split(".")[0]
        started = time.monotonic()
        try:
            with self._slot(), self._breaker(route).attempt():
                answer = self._answer(request, limits)
        except CircuitOpenError as exc:
            self._count(library, "paused")
            raise CircuitOpen(f"{route} is paused after repeated failures; try again shortly") from exc
        except InfrastructureError as exc:
            self._count(library, "failed")
            raise ServiceUnavailable(str(exc)) from exc
        except InputError:
            self._count(library, "refused")
            raise
        self._count(library, "completed")
        LOG.info("route=%s seconds=%.3f", route, time.monotonic() - started)
        return {
            "route": route,
            "source": library,
            "result": answer["result"],
            "source_sha256": answer["source_sha256"],
            "research_only": True,
            "qualification": "not independently qualified",
        }

    def health(self) -> dict[str, Any]:
        """Calls per library since the start of the service."""
        with self._lock:
            return {"libraries": {k: dict(v) for k, v in sorted(self._counts.items())}, "routes": len(self._routes)}

    # -- steps of one call ------------------------------------------------------------------------
    def _answer(self, request: bytes, limits: Limits) -> dict[str, Any]:
        try:
            done = self._retry.run(lambda: self._launch(request, limits), transient_launch_failure)
        except subprocess.TimeoutExpired as exc:
            raise ResourceLimitExceeded(f"Solver stopped after {limits.seconds:g} s") from exc
        except OSError as exc:
            LOG.exception("solver process could not be started")
            raise InfrastructureError("The solver process could not be started") from exc
        if done.code < 0 and -done.code in _LIMIT_SIGNALS:
            raise ResourceLimitExceeded("Solver used more processor time or memory than allowed")
        if done.code:
            raise InfrastructureError(f"The solver process ended with code {done.code}")
        if len(done.output) > limits.response_bytes:
            raise ResourceLimitExceeded("Solver result is larger than allowed; ask for fewer values")
        try:
            answer = json.loads(done.output)
        except json.JSONDecodeError as exc:
            raise InfrastructureError("The solver process returned no readable answer") from exc
        if answer.get("ok") is True:
            return answer
        kind, text = answer.get("kind", ""), str(answer.get("error", "unknown error"))
        if kind == "missing_component":
            raise OptionalComponentMissing(f"Optional component is not installed: {text}")
        if kind == "memory":
            raise ResourceLimitExceeded("Solver used more memory than allowed")
        raise SolverRejected(f"Solver rejected request: {text}")

    @contextmanager
    def _slot(self) -> Iterator[None]:
        if not self._slots.acquire(timeout=self._slot_wait_s):
            raise CapacityReached("All calculation slots are in use; try again shortly")
        try:
            yield
        finally:
            self._slots.release()

    def _breaker(self, route: str) -> CircuitBreaker:
        with self._lock:
            return self._breakers.setdefault(route, self._new_breaker())

    def _count(self, library: str, outcome: str) -> None:
        with self._lock:
            row = self._counts.setdefault(library, {"completed": 0, "refused": 0, "failed": 0, "paused": 0})
            row[outcome] += 1


_LIMIT_SIGNALS = {getattr(signal, name) for name in ("SIGKILL", "SIGXCPU") if hasattr(signal, name)}
