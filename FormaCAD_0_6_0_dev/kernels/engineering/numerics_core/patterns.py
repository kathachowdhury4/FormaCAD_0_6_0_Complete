"""Design-pattern building blocks used across the frameworks.

Registry[T]         Registry pattern: unique-id store with duplicate protection (Open/Closed: new entries register themselves,
                    no central edit needed)
ModelStrategy       Strategy interface: a callable quantity-of-interest model (traditional, upgraded or reference variant);
                    the upgrade framework depends on this abstraction, not on concrete models (Dependency Inversion)
VerifiableModule    interface of a module that exposes verify() -> {"pass": bool, ...} (Interface Segregation: verification only)
run_verification    Template Method for verification: import, call verify(), normalise the result, never raise
"""

from __future__ import annotations

import importlib
from typing import Callable, Dict, Generic, Iterator, Mapping, Protocol, TypeVar, runtime_checkable

from kernels.engineering.numerics_core.errors import ConfigurationError
from kernels.engineering.numerics_core.logging_setup import get_logger

T = TypeVar("T")
log = get_logger("patterns")


class Registry(Generic[T]):
    def __init__(self, kind: str, store: Dict[str, T] | None = None):
        self.kind = kind
        self._items: Dict[str, T] = store if store is not None else {}

    def register(self, key: str, item: T, replace_same: bool = True) -> T:
        cur = self._items.get(key)
        if cur is not None and not (replace_same and cur is item):
            raise ConfigurationError(f"duplicate {self.kind} id {key} (no repetition allowed)", id=key)
        self._items[key] = item
        log.debug("registered %s %s", self.kind, key)
        return item

    def get(self, key: str) -> T:
        try:
            return self._items[key]
        except KeyError as e:
            raise ConfigurationError(f"unknown {self.kind} id {key}", id=key) from e

    def __contains__(self, key):
        return key in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self):
        return len(self._items)

    def values(self):
        return self._items.values()

    def items(self):
        return self._items.items()


@runtime_checkable
class ModelStrategy(Protocol):
    def __call__(self, case: Mapping) -> float: ...


@runtime_checkable
class VerifiableModule(Protocol):
    def verify(self) -> dict: ...


def run_verification(module_name: str, verifier: Callable[[object], dict] | None = None) -> dict:
    try:
        mod = importlib.import_module(module_name)
        res = (verifier or (lambda m: m.verify()))(mod)
        if not isinstance(res, dict) or "pass" not in res:
            return {"pass": False, "error": "verify() did not return a dict with a 'pass' key"}
        res["pass"] = bool(res["pass"])
        return res
    except Exception as e:  # noqa: BLE001 - verification must report, not raise
        log.exception("verification of %s raised", module_name)
        return {"pass": False, "error": f"{type(e).__name__}: {e}"}
