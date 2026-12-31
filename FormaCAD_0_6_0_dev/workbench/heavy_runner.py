"""Machining calculations in a second process with a time limit.

A solid Boolean cannot be stopped from outside while it runs. The second process can: when the time is over it is
ended and started again, so an endless calculation never blocks the service. One calculation runs at a time.
"""

from __future__ import annotations

import atexit
import importlib
import logging
import multiprocessing as mp
import os
import threading
from typing import Any

from .core import InputError, require
from .failures import CapacityReached, ResourceLimitExceeded, ServiceUnavailable

LOG = logging.getLogger("workbench.heavy")
# fixed list: a request can never name a function
TASKS = {
    "part_plan": ("workbench.part_plan", "plan_part"),
    "plan_proof": ("workbench.plan_proof", "plan_proof"),
    "add_setup": ("workbench.indexed_setup", "add_setup"),
    "machine_simulation": ("workbench.machine_model", "simulate"),
    "twin_compare": ("workbench.twin_compare", "twin_compare"),
    "simulated_machine": ("workbench.twin_compare", "simulated_machine"),
    "rank_roughing": ("workbench.rough_learning", "rank_roughing"),
    "second_opinion": ("workbench.face_learning", "second_opinion"),
    "cutting_choice": ("workbench.cutting_choice", "cutting_choice"),
}
WAIT_FOR_SLOT_S = 20.0


def _serve(link) -> None:
    """Loop of the second process."""
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    while True:
        try:
            task, params = link.recv()
        except (EOFError, KeyboardInterrupt):
            return
        try:
            module, function = TASKS[task]
            answer = ("ok", getattr(importlib.import_module(module), function)(**params))
        except InputError as exc:
            answer = ("refused", str(exc))
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            LOG.exception("heavy task %s rejected its input", task)
            answer = ("refused", f"Invalid input: {str(exc)[:200]}")
        except Exception as exc:
            LOG.exception("heavy task %s failed", task)
            answer = ("failed", f"{type(exc).__name__}: {str(exc)[:200]}")
        link.send(answer)


class Runner:
    """Owns the second process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: Any = None
        self._link: Any = None

    def _start(self) -> None:
        if self._process is not None and self._process.is_alive():
            return
        context = mp.get_context("spawn")
        self._link, other = context.Pipe()
        self._process = context.Process(target=_serve, args=(other,), daemon=True, name="heavy-calculation")
        self._process.start()
        other.close()

    def stop(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.join(5)
            self._link.close()
        self._process = self._link = None

    def run(self, task: str, params: dict, seconds: float) -> Any:
        require(task in TASKS, "Unknown calculation")
        if not self._lock.acquire(timeout=WAIT_FOR_SLOT_S):
            raise CapacityReached("Another large calculation is still running; try again in a moment")
        try:
            self._start()
            self._link.send((task, params))
            if not self._link.poll(seconds):
                self.stop()
                raise ResourceLimitExceeded(
                    f"The calculation was stopped after {seconds:.0f} s; use a simpler part or larger steps"
                )
            state, value = self._link.recv()
        except (EOFError, OSError) as exc:
            self.stop()
            raise ServiceUnavailable("The calculation process ended unexpectedly; try again") from exc
        finally:
            self._lock.release()
        if state == "refused":
            raise InputError(value)
        if state == "failed":
            raise ServiceUnavailable(f"The calculation failed: {value}")
        return value


RUNNER = Runner()
atexit.register(RUNNER.stop)
