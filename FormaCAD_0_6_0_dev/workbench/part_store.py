"""Built parts, kept in memory by the fingerprint of their document.

An assembly, a drawing or an analysis asks many times for the same solid. The store builds it once.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import cadquery as cq
import numpy as np

from .cad import properties
from .core import InputError, digest, number, require
from .identity import NamedSolid, named_build
from .scene import scene_of


@dataclass
class BuiltPart:
    """One solid with everything that is derived from it. Derived data is made on first use."""

    document: dict
    sha256: str
    solid: NamedSolid
    facts: dict

    @property
    def shape(self) -> cq.Shape:
        return self.solid.shape

    @property
    def name(self) -> str:
        return str(self.document.get("name") or "Part")[:120]

    @property
    def density(self) -> float | None:
        value = self.document.get("density")
        return None if value in (None, "") else number(value, "density kg/m3", 1e-5, 1e6)

    @cached_property
    def scene(self) -> dict:
        return {
            **scene_of(self.solid, self.document.get("mesh_tolerance", 0.2)),
            "properties": self.facts,
            "document_sha256": self.sha256,
        }

    @cached_property
    def centre(self) -> np.ndarray:
        return np.array(self.facts["centroid_mm"])

    @cached_property
    def size(self) -> float:
        return float(np.linalg.norm(self.facts["dimensions_mm"]))


class PartStore:
    """Least recently used parts leave first."""

    def __init__(self, limit: int = 60) -> None:
        self._limit = limit
        self._parts: OrderedDict[str, BuiltPart] = OrderedDict()
        self._lock = threading.RLock()

    def get(self, row: dict[str, Any], label: str = "part") -> BuiltPart:
        """A part from ``{"document": ...}`` or, when it is known already, from ``{"sha256": ...}``."""
        require(isinstance(row, dict), f"{label}: a part needs a document")
        if "document" not in row:
            with self._lock:
                known = self._parts.get(row.get("sha256", ""))
            if known is None:
                raise InputError(f"{label}: this part is not loaded; send its document")
            return known
        return self.of_document(row["document"], label)

    def of_document(self, document: dict, label: str = "part") -> BuiltPart:
        require(isinstance(document, dict) and bool(document.get("features")), f"{label}: the part has no steps")
        key = digest(document)
        with self._lock:
            if key in self._parts:
                self._parts.move_to_end(key)
                return self._parts[key]
            solid = named_build(document)
            part = BuiltPart(document, key, solid, properties(solid.shape, document.get("density") or None))
            self._parts[key] = part
            while len(self._parts) > self._limit:
                self._parts.popitem(last=False)
            return part


STORE = PartStore()
