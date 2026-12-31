"""Reusable design patterns.

* :class:`Registry`  -- Factory/Registry: name -> factory, populated by decorator (Open/Closed: new engines
                         register themselves; dispatch code is not edited).
* :class:`EventBus`  -- Observer: progress / audit events decoupled from producers.
* :func:`fail_closed` -- the ONE sanctioned catch-all. Used only at process/worker boundaries where any
                         failure must be recorded as failed evidence instead of being lost.
"""

from __future__ import annotations

import logging
import traceback
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Generic, Iterator, TypeVar

from kernels.engineering.flow_core.errors import ConfigurationError

T = TypeVar("T")
log = logging.getLogger(__name__)


class Registry(Generic[T]):
    """Name -> object registry with decorator registration and a typed lookup error."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, T] = {}

    def register(self, name: str) -> Callable[[T], T]:
        def deco(obj: T) -> T:
            if name in self._items:
                raise ConfigurationError(f"duplicate {self.kind} registration", context={"name": name})
            self._items[name] = obj
            return obj

        return deco

    def add(self, name: str, obj: T) -> None:
        self.register(name)(obj)

    def get(self, name: str) -> T:
        try:
            return self._items[name]
        except KeyError:
            raise ConfigurationError(
                f"unknown {self.kind}", context={"name": name, "known": sorted(self._items)}
            ) from None

    def __contains__(self, name: object) -> bool:
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)


class EventBus:
    """Minimal synchronous Observer: subscribers never break the publisher (their errors are logged)."""

    def __init__(self) -> None:
        self._subs: dict[str, list[Callable[[dict], None]]] = defaultdict(list)

    def subscribe(self, topic: str, fn: Callable[[dict], None]) -> None:
        self._subs[topic].append(fn)

    def publish(self, topic: str, payload: dict) -> None:
        for fn in list(self._subs.get(topic, ())):
            try:
                fn(payload)
            except Exception:  # noqa: BLE001 -- observer isolation: a faulty subscriber must not stop work
                log.exception("event subscriber failed on topic %s", topic)


@dataclass(frozen=True)
class Outcome:
    """Result of a fail-closed call: either a value or a recorded error (never both)."""

    value: Any = None
    error: str | None = None
    error_type: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def fail_closed(fn: Callable[[], Any], *, what: str, logger: logging.Logger | None = None) -> Outcome:
    """Run ``fn``; any exception becomes a recorded failure (fail-closed), with full traceback in the log.

    This is the single sanctioned broad catch in the code base (process / worker boundary): a crash in a
    verification, campaign step or external fetch must be stored as failed evidence, never silently skipped
    and never allowed to abort the whole batch."""
    lg = logger or log
    try:
        return Outcome(value=fn())
    except Exception as exc:  # noqa: BLE001 -- documented fail-closed boundary (see docstring)
        lg.error("%s failed: %s: %s\n%s", what, type(exc).__name__, exc, traceback.format_exc(limit=6))
        return Outcome(error=f"{type(exc).__name__}: {exc}"[:300], error_type=type(exc).__name__)
