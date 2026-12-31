"""ExtBioModel: one Biology extension model (solve base / upgraded, reference, verification)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kernels.biology.models.archetypes import BY_KEY
from kernels.biology.models.validate import reference, rk4, validate_model
from kernels.biology.errors import NotFoundError


@dataclass
class ExtBioModel:
    rec: dict

    @classmethod
    def from_registry(cls, model_id: str) -> "ExtBioModel":
        if model_id.startswith(("BIO-P", "BIO-C")):  # principle, pack and concept models (kernels.biology.principles)
            from kernels.biology.principles.catalog import get

            return cls(get(model_id))
        from kernels.repository import ModelNotFound, repository

        try:
            return cls(repository().get("biology", model_id).payload)
        except ModelNotFound as exc:
            raise NotFoundError(model_id) from exc

    @property
    def arch(self):
        if self.rec.get("source") in ("principle", "concept"):
            from kernels.biology.principles.catalog import arch_for

            return arch_for(self.rec)
        return BY_KEY[self.rec["archetype"]]

    def solve(self, strength: float | None = None, inputs: dict | None = None) -> dict:
        a, p = self.arch, dict(self.rec["inputs"], **(inputs or {}))
        s = 0.0 if strength is None else float(strength)
        y = rk4(a, p, s, a.steps(p))
        return {
            "state": dict(zip(a.states, map(float, y))),
            "observable": float(y[a.obs]),
            "strength": s,
        }

    def solve_pair(self, inputs: dict | None = None) -> dict:
        p = dict(self.rec["inputs"], **(inputs or {}))
        base = self.solve(0.0, p)["observable"]
        up = self.solve(p[self.arch.upgrade_param], p)["observable"]
        return {
            "base": base,
            "upgraded": up,
            "change": abs(up - base) / max(abs(base), 1e-12),
        }

    def reference(self) -> float:
        return reference(self.arch, self.rec["inputs"])

    def verify(self) -> dict:
        if self.rec.get("source") in ("principle", "concept"):
            from kernels.biology.principles.catalog import validate

            return validate(self.rec)
        return validate_model(self.rec)

    def simulate(self, t_eval, strength: float = 0.0, inputs: dict | None = None) -> np.ndarray:
        """Trajectory of all states on t_eval (used by the P1-P25 paradigm layer)."""
        from scipy.integrate import solve_ivp

        a, p = self.arch, dict(self.rec["inputs"], **(inputs or {}))
        t_eval = np.asarray(t_eval, float)
        r = solve_ivp(
            lambda t, y: a.rhs(t, y, p, strength),
            (0, float(t_eval[-1])),
            np.asarray(a.y0(p), float),
            t_eval=t_eval,
            method="LSODA",
            rtol=1e-8,
            atol=1e-10,
        )
        return r.y.T
