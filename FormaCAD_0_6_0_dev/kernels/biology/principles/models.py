"""Resolution of a principle registry entry to its archetype object (single place, used by catalogue, validation,
model API and screening)."""

from __future__ import annotations

from kernels.biology.errors import NotFoundError
from kernels.biology.principles.operators import augment
from kernels.biology.principles.showcase import ARCH


def arch_for(rec: dict):
    """Archetype for a registry entry: an augmented '<base>+<principle>' archetype or a registered key."""
    key = rec.get("archetype", "")
    if rec.get("kind") == "ode" and "+" in key and rec.get("base_archetype"):
        return augment(rec["base_archetype"], rec["principle"])
    try:
        return ARCH[key]
    except KeyError:
        raise NotFoundError(f"unknown archetype {key!r}", context={"model_id": rec.get("model_id")}) from None
