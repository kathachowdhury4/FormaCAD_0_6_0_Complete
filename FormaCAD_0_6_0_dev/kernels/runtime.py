"""Reusable, dependency-injected execution and resilience policies.

Solver failures are not transient infrastructure faults. No automatic retry of
a numerical calculation, database mutation or design-code decision is permitted.
"""

from __future__ import annotations

import errno
import json
import logging
import math
import random
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")
LOG = logging.getLogger("forma.runtime")


class PlatformError(Exception):
    """Safe public failure contract; internal causes remain in the traceback."""

    code = "platform_error"
    http_status = 500
    retryable = False


class CapacityError(PlatformError):
    code = "capacity_exceeded"
    http_status = 503
    retryable = True


class CircuitOpenError(CapacityError):
    code = "circuit_open"


class InfrastructureError(PlatformError):
    code = "infrastructure_failure"
    http_status = 503
    retryable = True


class ConflictError(PlatformError):
    code = "revision_conflict"
    http_status = 409


class Bulkhead:
    """Nonblocking bounded concurrency; no unbounded waiting queue."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("Capacity must be positive")
        self._slots = threading.BoundedSemaphore(capacity)

    @contextmanager
    def slot(self) -> Iterator[None]:
        if not self._slots.acquire(blocking=False):
            raise CapacityError("Execution capacity reached; submit a job or retry later")
        try:
            yield
        finally:
            self._slots.release()


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 3
    initial_delay: float = 0.025
    max_delay: float = 0.2

    def __post_init__(self) -> None:
        if not 1 <= self.attempts <= 5 or not 0 <= self.initial_delay <= self.max_delay <= 2:
            raise ValueError("Invalid retry policy")

    def run(
        self,
        action: Callable[[], T],
        transient: Callable[[Exception], bool],
        *,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> T:
        """Retry only explicitly classified safe pre-execution actions."""
        for attempt in range(self.attempts):
            try:
                return action()
            except Exception as exc:
                if attempt == self.attempts - 1 or not transient(exc):
                    raise
                sleep(min(self.max_delay, self.initial_delay * 2**attempt) * (0.5 + 0.5 * jitter()))
        raise AssertionError("Unreachable retry state")


def transient_launch_failure(exc: Exception) -> bool:
    """Only retry process creation if no child was successfully started."""
    return isinstance(exc, OSError) and exc.errno in (errno.EAGAIN, errno.EINTR)


class CircuitBreaker:
    """Thread-safe closed/open/half-open with generation-bound outcomes."""

    def __init__(
        self, threshold: int = 3, cooldown: float = 15.0, clock: Callable[[], float] = time.monotonic
    ) -> "None":
        if threshold < 1 or cooldown <= 0:
            raise ValueError("Invalid circuit settings")
        self._threshold = threshold
        self._cooldown = cooldown
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._opened: float | None = None
        self._probe = False
        self._generation = 0

    @contextmanager
    def attempt(self) -> Iterator[None]:
        with self._lock:
            if self._opened is not None:
                if self._clock() - self._opened < self._cooldown or self._probe:
                    raise CircuitOpenError("Solver runtime unavailable; retry later")
                self._probe = True
            generation = self._generation
            probe = self._probe
        try:
            yield
        except InfrastructureError:
            with self._lock:
                if generation == self._generation:
                    self._failures += 1
                    if probe or self._failures >= self._threshold:
                        self._opened = self._clock()
                        self._probe = False
                        self._generation += 1
            raise
        except BaseException:
            # Input rejection, deterministic numerical error or cancellation
            # is not evidence that the dependency is down.
            with self._lock:
                if generation == self._generation and probe:
                    self._probe = False
            raise
        else:
            with self._lock:
                if generation == self._generation:
                    self._failures = 0
                    self._opened = None
                    self._probe = False


class ExecutionMetrics:
    """Fixed-cardinality process-local health counters, no model content."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: Counter[str] = Counter()
        self._duration_ms = 0
        self._active = 0

    @contextmanager
    def measure(self) -> Iterator[None]:
        start = time.monotonic()
        with self._lock:
            self._active += 1
        outcome = "success"
        try:
            yield
        except CapacityError:
            outcome = "rejected"
            raise
        except BaseException:
            outcome = "failed"
            raise
        finally:
            with self._lock:
                self._active -= 1
                self._counts[outcome] += 1
                self._duration_ms += round((time.monotonic() - start) * 1000)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "active": self._active,
                "success": self._counts["success"],
                "failed": self._counts["failed"],
                "rejected": self._counts["rejected"],
                "duration_ms": self._duration_ms,
            }


def strict_json(data: bytes | bytearray | str, *, max_depth: int = 64, max_values: int = 300_000) -> object:
    """Reject duplicate keys, overflow to infinity, excessive depth and size."""
    from kernels.structures.schema import ModelError

    def pairs(entries: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in entries:
            if key in result:
                raise ModelError("Duplicate JSON object key")
            result[key] = value
        return result

    def nonfinite(value: str) -> object:
        raise ModelError("Nonfinite JSON number")

    try:
        value = json.loads(data, object_pairs_hook=pairs, parse_constant=nonfinite)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ModelError("Invalid JSON") from exc
    stack = [(value, 0)]
    count = 0
    while stack:
        item, depth = stack.pop()
        count += 1
        if depth > max_depth or count > max_values:
            raise ModelError("JSON complexity limit exceeded")
        if isinstance(item, float) and not math.isfinite(item):
            raise ModelError("Nonfinite JSON number")
        children = item.values() if isinstance(item, dict) else item if isinstance(item, list) else ()
        stack.extend((child, depth + 1) for child in children)
    return value
