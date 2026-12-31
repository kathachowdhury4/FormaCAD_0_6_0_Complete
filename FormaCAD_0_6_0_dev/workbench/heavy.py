"""Heavy work in one helper process with a time limit.

The helper stays alive between calls, so parts that are built already are found again. When a call takes
too long the helper is stopped and the next call starts a new one. The service itself never waits longer.
"""

from __future__ import annotations

import importlib
import logging
import multiprocessing
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from .core import InputError
from .failures import CapacityReached, ResourceLimitExceeded, ServiceUnavailable

LOG = logging.getLogger("workbench.heavy")
START_SECONDS = 60.0


class Kept:
    """A few large results that the next call may need again."""

    def __init__(self, limit: int = 6) -> None:
        self._limit = limit
        self._rows: OrderedDict[tuple, Any] = OrderedDict()

    def get(self, key: tuple, make: Callable[[], Any]) -> Any:
        if key not in self._rows:
            self._rows[key] = make()
            while len(self._rows) > self._limit:
                self._rows.popitem(last=False)
        self._rows.move_to_end(key)
        return self._rows[key]


CACHE = Kept()
_INSIDE = False


def _serve(connection) -> None:
    """Loop of the helper process."""
    import workbench.heavy as here

    here._INSIDE = True
    connection.send("ready")
    while True:
        try:
            target, params = connection.recv()
        except (EOFError, KeyboardInterrupt):
            return
        try:
            module, name = target.split(":")
            answer = ("ok", getattr(importlib.import_module(module), name)(**params))
        except InputError as exc:
            answer = ("refused", str(exc))
        except MemoryError:
            answer = ("refused", "The calculation needs more memory than this computer has; choose a coarser setting")
        except Exception as exc:
            logging.getLogger("workbench.heavy").exception("helper failed in %s", target)
            answer = ("failed", f"{type(exc).__name__}: {exc}"[:300])
        connection.send(answer)


class HeavyWorker:
    """One helper process. Calls wait for each other."""

    def __init__(self, wait_seconds: float = 90.0) -> None:
        self._wait = wait_seconds
        self._lock = threading.Lock()
        self._process = None
        self._connection = None

    def _start(self) -> None:
        context = multiprocessing.get_context("spawn")
        self._connection, other = context.Pipe()
        self._process = context.Process(target=_serve, args=(other,), daemon=True, name="forma-helper")
        self._process.start()
        other.close()
        if not self._connection.poll(START_SECONDS):
            self.stop()
            raise ServiceUnavailable("The helper process could not be started")
        self._connection.recv()

    def stop(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.join(5)
            self._connection.close()
        self._process = self._connection = None

    def run(self, target: str, params: dict[str, Any], seconds: float) -> Any:
        """Call ``module:function`` in the helper. Raises an InputError that says what the user can do."""
        if not self._lock.acquire(timeout=self._wait):
            raise CapacityReached("Another heavy calculation is still running; try again shortly")
        try:
            if self._process is None or not self._process.is_alive():
                self._start()
            self._connection.send((target, params))
            if not self._connection.poll(seconds):
                self.stop()
                raise ResourceLimitExceeded(f"Stopped after {seconds:g} s. Choose a coarser setting or a simpler part.")
            try:
                state, value = self._connection.recv()
            except EOFError as exc:
                self.stop()
                raise ResourceLimitExceeded("The helper process ended early, most likely for lack of memory") from exc
        finally:
            self._lock.release()
        if state == "refused":
            raise InputError(value)
        if state == "failed":
            LOG.error("helper answer: %s", value)
            raise ServiceUnavailable(f"The calculation failed: {value}")
        return value


WORKER = HeavyWorker()


def in_helper(function: Callable, seconds: float) -> Callable:
    """The same function, run in the helper process with a time limit."""
    import functools

    target = f"{function.__module__}:{function.__name__}"

    @functools.wraps(function)
    def call(**params: Any) -> Any:
        if _INSIDE:  # one heavy calculation that uses another one stays in the same process
            return function(**params)
        return WORKER.run(target, params, seconds)

    return call
