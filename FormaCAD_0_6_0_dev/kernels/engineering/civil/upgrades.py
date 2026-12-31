"""Model upgradation framework.

Every upgrade names a traditional (textbook / code-simplified) model and an upgraded model of the same quantity of
interest. Both are run on a set of cases and judged against a reference: a higher-fidelity solution computed in the
package (FE, exact series, time history), never the upgraded model itself. The upgrade is accepted only when its
error is lower than the traditional model's on the case set and it wins at least 80 % of the cases (no repetition:
each upgrade id is unique).

Design: Upgrade is a value object holding three ModelStrategy callables (Strategy pattern); upgrades self-register in a
Registry (Open/Closed: adding an upgrade never edits this module); the acceptance rule is a separate pure function
(Single Responsibility) so it can be tested and changed on its own. A failing case never crashes the evaluation: it is
logged, recorded in the row, and makes the upgrade fail safe (not accepted).

    Upgrade         record: id, capability domain, QoI, traditional, upgraded, reference, cases, units, rationale
    register(u)     add to REGISTRY (duplicate ids raise ConfigurationError, a ValueError subclass for old callers)
    run_upgrade(u)  evaluate one upgrade -> per-case values, % change, errors, accepted flag
    decide_accept   the acceptance rule
    REGISTRY        id -> Upgrade
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from kernels.engineering.numerics_core.errors import ConfigurationError, PlatformError
from kernels.engineering.numerics_core.logging_setup import get_logger, log_duration
from kernels.engineering.numerics_core.patterns import Registry
from kernels.engineering.numerics_core.validation import ensure_finite_result

log = get_logger("upgrades")
WIN_RATE_MIN = 0.8


class DuplicateUpgradeError(ConfigurationError, ValueError):
    """Raised for a second, different upgrade with an existing id (ValueError kept for backward compatibility)."""


@dataclass
class Upgrade:
    id: str
    code: str
    qoi: str
    traditional: Callable
    upgraded: Callable
    reference: Callable
    cases: list
    units: str = ""
    traditional_name: str = ""
    upgraded_name: str = ""
    rationale: str = ""
    tags: list = field(default_factory=list)

    def __post_init__(self):
        for name in ("traditional", "upgraded", "reference"):
            if not callable(getattr(self, name)):
                raise ConfigurationError(f"upgrade {self.id}: {name} must be callable", id=self.id)
        if not self.cases:
            raise ConfigurationError(f"upgrade {self.id} has no cases", id=self.id)


REGISTRY: dict[str, Upgrade] = {}
_REG: Registry[Upgrade] = Registry("upgrade", REGISTRY)


def register(u: Upgrade) -> Upgrade:
    if u.id in REGISTRY and REGISTRY[u.id] is not u:
        raise DuplicateUpgradeError(f"duplicate upgrade id {u.id} (no repetition allowed)", id=u.id)
    return _REG.register(u.id, u)


def _rel_err(x, ref):
    return 100 * abs(x - ref) / abs(ref) if ref else abs(x - ref)


def decide_accept(err_trad: np.ndarray, err_upg: np.ndarray, win_rate_min: float = WIN_RATE_MIN) -> tuple[bool, float]:
    """Acceptance rule: lower mean error and win rate >= win_rate_min. Returns (accepted, win_rate)."""
    if len(err_trad) == 0 or not np.all(np.isfinite(err_trad)) or not np.all(np.isfinite(err_upg)):
        return False, 0.0
    win = float(np.mean(err_upg <= err_trad + 1e-12))
    return bool(err_upg.mean() < err_trad.mean() and win >= win_rate_min), win


def _evaluate_case(u: Upgrade, c) -> dict:
    t = ensure_finite_result(f"{u.id} traditional", u.traditional(c))
    g = ensure_finite_result(f"{u.id} upgraded", u.upgraded(c))
    r = ensure_finite_result(f"{u.id} reference", u.reference(c))
    return {
        "case": c,
        "traditional": t,
        "upgraded": g,
        "reference": r,
        "pct_change": 100 * (g - t) / abs(t) if t else float("nan"),
        "err_traditional_pct": _rel_err(t, r),
        "err_upgraded_pct": _rel_err(g, r),
    }


def run_upgrade(u: Upgrade) -> dict:
    rows, failures = [], 0
    with log_duration(log, f"upgrade {u.id}"):
        for k, c in enumerate(u.cases):
            try:
                rows.append(_evaluate_case(u, c))
            except Exception as e:  # noqa: BLE001 - one bad case is recorded, not fatal
                failures += 1
                log.warning("upgrade %s case %d failed: %s: %s", u.id, k, type(e).__name__, e)
                rows.append(
                    {
                        "case": c,
                        "traditional": float("nan"),
                        "upgraded": float("nan"),
                        "reference": float("nan"),
                        "pct_change": float("nan"),
                        "err_traditional_pct": float("nan"),
                        "err_upgraded_pct": float("nan"),
                        "error": f"{type(e).__name__}: {e}"[:300],
                    }
                )
    et = np.array([x["err_traditional_pct"] for x in rows])
    eu = np.array([x["err_upgraded_pct"] for x in rows])
    accepted, win = decide_accept(et, eu)
    if failures:
        log.error("upgrade %s: %d of %d cases failed; not accepted", u.id, failures, len(rows))
        accepted = False
    out = {
        "id": u.id,
        "code": u.code,
        "qoi": u.qoi,
        "units": u.units,
        "traditional": u.traditional_name,
        "upgraded": u.upgraded_name,
        "n_cases": len(rows),
        "failed_cases": failures,
        "mean_err_traditional_pct": float(np.nanmean(et)) if failures < len(rows) else float("nan"),
        "mean_err_upgraded_pct": float(np.nanmean(eu)) if failures < len(rows) else float("nan"),
        "max_err_upgraded_pct": float(np.nanmax(eu)) if failures < len(rows) else float("nan"),
        "win_rate": win,
        "accepted": accepted,
        "rationale": u.rationale,
        "rows": rows,
    }
    log.info(
        "upgrade %s %s: error %.3g%% -> %.3g%%, win rate %.2f",
        u.id,
        "ACCEPTED" if accepted else "REJECTED",
        out["mean_err_traditional_pct"],
        out["mean_err_upgraded_pct"],
        win,
    )
    return out


def run_all(code: str | None = None) -> list:
    out = []
    for u in REGISTRY.values():
        if code is None or u.code == code:
            try:
                out.append(run_upgrade(u))
            except PlatformError as e:
                log.error("upgrade %s could not be evaluated: %s", u.id, e)
    return out
