"""Numerical validation of the Biology extension models.

V1 accuracy      RK4 base solution vs the closed form (or a Radau rtol 1e-11 reference) within the archetype tolerance
V2 convergence   error at n steps <= error at n/2 steps (or already at round-off)
V3 upgrade limit upgrade strength -> 0 reproduces the base solution (relative difference <= 1e-6)
V4 validity      upgraded solution finite; non-negative where the states are concentrations / populations

  python -m kernels.biology.models.validate [--workers 2] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from kernels.biology.models.archetypes import BY_KEY

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "models_ext"


def rk4(a, p, s, n):
    y = np.asarray(a.y0(p), float)
    T = a.T(p)
    h = T / n
    t = 0.0
    for _ in range(n):
        k1 = a.rhs(t, y, p, s)
        k2 = a.rhs(t + h / 2, y + h / 2 * k1, p, s)
        k3 = a.rhs(t + h / 2, y + h / 2 * k2, p, s)
        k4 = a.rhs(t + h, y + h * k3, p, s)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
    return y


def reference(a, p) -> float:
    if a.exact is not None:
        return float(a.exact(p))
    r = solve_ivp(
        lambda t, y: a.rhs(t, y, p, 0.0),
        (0, a.T(p)),
        np.asarray(a.y0(p), float),
        method="Radau",
        rtol=1e-11,
        atol=1e-14,
    )
    return float(r.y[a.obs, -1])


def _rel(x, y, scale):
    return abs(x - y) / max(abs(y), scale)


def validate_model(m: dict) -> dict:
    a = BY_KEY[m["archetype"]]
    p = m["inputs"]
    s = p[a.upgrade_param]
    rec = {
        "model_id": m["model_id"],
        "domain": m["domain"],
        "archetype": a.key,
        "area": a.area,
    }
    t0 = time.time()
    try:
        ref = reference(a, p)
        n = a.steps(p)
        yb = rk4(a, p, 0.0, n)
        yh = rk4(a, p, 0.0, n // 2)
        scale = max(1e-9 * max(1.0, float(np.abs(yb).max())), a.abs_floor)
        e1, e2 = _rel(yb[a.obs], ref, scale), _rel(yh[a.obs], ref, scale)
        yu = rk4(a, p, s, n)
        yl = rk4(a, p, s * 1e-9, n)
        v1 = bool(np.isfinite(yb).all()) and e1 <= a.tol
        v2 = e1 <= e2 * 1.0001 or e1 <= max(1e-10, a.tol / 100)
        v3 = _rel(yl[a.obs], yb[a.obs], scale) <= 1e-6
        v4 = bool(np.isfinite(yu).all()) and (
            not a.positive or bool((yu >= -1e-6 * max(1.0, float(np.abs(yu).max()))).all())
        )
        change = _rel(yu[a.obs], yb[a.obs], scale)
        rec.update(reference=ref, numeric=float(yb[a.obs]), rel_error=e1, rel_error_half=e2, upgraded=float(yu[a.obs]), upgrade_change=change,
                   v1_accuracy=v1, v2_convergence=v2, v3_limit=v3, v4_validity=v4, material=change >= 0.01,
                   reference_kind="closed form" if a.exact is not None else "Radau rtol 1e-11",
                   status="NUMERICALLY_VALIDATED" if (v1 and v2 and v3 and v4) else "FAILED", error="")  # fmt: skip
    except Exception as e:  # noqa: BLE001 -- a failing model is recorded, the run continues
        rec.update(status="ERROR", error=f"{type(e).__name__}: {e}"[:200])
    rec["seconds"] = round(time.time() - t0, 4)
    return rec


def main(argv: list[str] | None = None) -> int:
    from kernels.biology.models.catalog import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    models = load()
    if a.limit:
        models = models[:: max(1, len(models) // a.limit)][: a.limit]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(validate_model, models, chunksize=40))
    OUT.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in res:
        keys += [k for k in r if k not in keys]
    with (OUT / "validation.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(res)
    summ = {"models": len(res), "status": dict(Counter(r["status"] for r in res)), "material_upgrades": sum(bool(r.get("material")) for r in res),
            "by_archetype": {k: dict(Counter(r["status"] for r in res if r["archetype"] == k)) for k in sorted({r["archetype"] for r in res})}}  # fmt: skip
    (OUT / "validation_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k] for k in ("models", "status", "material_upgrades")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
