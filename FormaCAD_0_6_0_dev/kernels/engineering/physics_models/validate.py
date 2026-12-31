"""Numerical validation of the extension models.

For every model four checks are run on its own solver:
  V1 accuracy      base numerical solution vs the analytic reference, relative error <= archetype tolerance
  V2 convergence   error at the reference resolution <= error at half resolution (or at round-off level)
  V3 upgrade limit upgrade strength -> 0 reproduces the base numerical solution (relative difference <= 1e-6)
  V4 upgrade effect upgraded solution finite; relative change reported (material when >= 1 %)
A model is NUMERICALLY_VALIDATED when V1-V4 pass. Nothing here is validated against measured data.

    python -m kernels.engineering.physics_models.validate [--workers 2] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from kernels.engineering.physics_models.archetypes import BY_KEY

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "ext_models"


def _rel(a: float, b: float, floor: float = 1e-300) -> float:
    """Relative difference; below `floor` (archetype-specific, for QoIs bounded in [0, 1]) it becomes an absolute difference."""
    return abs(a - b) / max(abs(b), floor)


def validate_model(m: dict) -> dict:
    a = BY_KEY[m["archetype"]]
    p = m["inputs"]
    s_nom = 1.0 if a.scaled else p[a.upgrade_param]
    rec = {"uc_id": m["uc_id"], "domain": m["domain"], "archetype": a.key, "family": a.family}
    t0 = time.time()
    try:
        exact = a.analytic(p)
        n = a.n_ref
        base = a.numeric(p, 0.0, n)
        base_half = a.numeric(p, 0.0, max(n // 2, 4))
        fl = a.extra.get("abs_floor", 1e-300)
        e1, e2 = _rel(base, exact, fl), _rel(base_half, exact, fl)
        up = a.numeric(p, s_nom, n)
        lim = a.numeric(p, s_nom * 1e-9, n)
        v1 = math.isfinite(base) and e1 <= a.tol
        v2 = (
            e1 <= e2 * 1.0001 or e1 <= max(1e-9, a.tol / 100) or abs(e1 - e2) <= 1e-12
        )  # converging, or already far inside tolerance
        v3 = _rel(lim, base, fl) <= 1e-6 if base != 0 else abs(lim) <= 1e-12
        change = _rel(up, base, fl) if base != 0 else abs(up)
        v4 = math.isfinite(up)
        rec.update(analytic=exact, numeric=base, rel_error=e1, rel_error_half=e2, upgraded=up, upgrade_change=change,
                   v1_accuracy=v1, v2_convergence=v2, v3_limit=v3, v4_upgrade=v4, material=change >= 0.01,
                   status="NUMERICALLY_VALIDATED" if (v1 and v2 and v3 and v4) else "FAILED", error="")  # fmt: skip
    except Exception as e:  # noqa: BLE001 -- a failing model is recorded, the run continues
        rec.update(status="ERROR", error=f"{type(e).__name__}: {e}"[:200])
    rec["seconds"] = round(time.time() - t0, 4)
    return rec


def run(models: list[dict], workers: int = 2) -> list[dict]:
    if workers <= 1:
        return [validate_model(m) for m in models]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(validate_model, models, chunksize=50))


def main(argv: list[str] | None = None) -> int:
    from kernels.repository import repository

    def load():
        return [r.payload for r in repository().iterate("engineering", "archetype")]

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    models = load()
    if a.limit:
        models = models[: a.limit]
    res = run(models, a.workers)
    OUT.mkdir(parents=True, exist_ok=True)
    keys = list(res[0].keys())
    for r in res:
        for k in r:
            if k not in keys:
                keys.append(k)
    with (OUT / "validation.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(res)
    by_dom = {}
    for r in res:
        by_dom.setdefault(r["domain"], Counter())[r["status"]] += 1
    summ = {"models": len(res), "status": dict(Counter(r["status"] for r in res)), "material_upgrades": sum(bool(r.get("material")) for r in res),
            "by_domain": {k: dict(v) for k, v in by_dom.items()}, "by_archetype": {k: dict(Counter(r["status"] for r in res if r["archetype"] == k)) for k in sorted({r["archetype"] for r in res})},
            "max_rel_error": max((r.get("rel_error", 0) or 0) for r in res if r["status"] == "NUMERICALLY_VALIDATED")}  # fmt: skip
    (OUT / "validation_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k] for k in ("models", "status", "material_upgrades")}, indent=1))
    return 0 if summ["status"].get("NUMERICALLY_VALIDATED", 0) == len(res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
