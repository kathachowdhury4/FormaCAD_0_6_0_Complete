"""Runtime object of one stored physics model."""

from __future__ import annotations

from functools import lru_cache

from kernels.engineering.physics_models.archetypes import BY_KEY
from kernels.repository import repository


@lru_cache(maxsize=512)
def _record(uc_id: str) -> dict:
    return repository().get("engineering", uc_id).payload


class ExtModel:
    def __init__(self, uc_id: str):
        self.uc_id = uc_id

    @property
    def spec(self) -> dict:
        return _record(self.uc_id)

    @property
    def archetype(self):
        return BY_KEY[self.spec["archetype"]]

    def _p(self, inputs: dict | None) -> dict:
        return {**self.spec["inputs"], **(inputs or {})}

    def _s(self, p: dict) -> float:
        return 1.0 if self.archetype.scaled else p[self.archetype.upgrade_param]

    def solve(self, variant: int = 0, inputs: dict | None = None, resolution: int | None = None) -> float:
        """variant 0 = base model, 1 = designated upgrade; inputs override the stored design point."""
        if variant not in (0, 1):
            raise ValueError("variant must be 0 (base) or 1 (upgrade)")
        p = self._p(inputs)
        return float(self.archetype.numeric(p, self._s(p) if variant else 0.0, resolution or self.archetype.n_ref))

    def solve_pair(self, inputs: dict | None = None) -> tuple[float, float]:
        return self.solve(0, inputs), self.solve(1, inputs)

    def analytic(self, inputs: dict | None = None) -> float:
        return float(self.archetype.analytic(self._p(inputs)))

    def verify(self, inputs: dict | None = None) -> dict:
        from kernels.engineering.physics_models.validate import validate_model

        return validate_model({**self.spec, "inputs": self._p(inputs)})
