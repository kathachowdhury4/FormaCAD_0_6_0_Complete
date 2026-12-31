"""Run every implemented adapter's verification and record normalised evidence.

Each model's evidence is a set of named checks {value, limit, kind, pass}
covering the three acceptance areas of priority 1: analytic (exact or
manufactured) solution, conservation, convergence. Evidence is stamped
with a SHA-256 of the solver source so stale evidence is rejected by the gate.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable
from multiprocessing import Pool
from pathlib import Path

from kernels.engineering.flow_core.logging_setup import get_logger
from kernels.engineering.flow_core.patterns import fail_closed

log = get_logger(__name__)

PKG = Path(__file__).resolve().parent
OUT = PKG.parent / "evidence"


SOLVER_FILES = (
    "mesh.py",
    "variants.py",
    "scalar_engine.py",
    "families_scalar.py",
    "quantum_engine.py",
    "hyperbolic_engine.py",
    "flow_engine.py",
    "rans_channel.py",
    "original_models.py",
    "registry.py",
    "evidence.py",
    "wave2_rans.py",
    "wave2_les.py",
    "wave2_multiphase.py",
    "wave2_reacting.py",
    "wave2_numerics.py",
    "wave2_turbulence.py",
    "wave2_ml.py",
    "wave2_wear.py",
    "wave2_ext.py",
    "gp_kriging.py",
    "wave2_evidence.py",
    "wave3_physics.py",
    "gate.py",
)


def code_hash(files: tuple[str, ...] = SOLVER_FILES) -> str:
    h = hashlib.sha256()
    for p in [PKG / f for f in files]:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def c(value: float, limit: float, kind: str = "le") -> dict:
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float("nan")
    ok = (v <= limit) if kind == "le" else (v >= limit)
    finite = math.isfinite(v) or (kind == "ge" and v == math.inf)
    return {"value": v, "limit": limit, "kind": kind, "pass": bool(ok and finite)}


def category(name: str) -> str:
    n = name.lower()
    if any(
        k in n
        for k in (
            "conserv",
            "drift",
            "budget",
            "balance",
            "unitarity",
            "trace",
            "hermit",
            "mass",
            "energy",
            "divergence",
            "momentum",
            "reciprocity",
            "antisym",
            "invariant",
        )
    ):
        return "conservation"
    if any(k in n for k in ("order", "converg", "self_convergence")):
        return "convergence"
    if any(
        k in n
        for k in (
            "analytic",
            "exact",
            "limit",
            "error",
            "stokes",
            "law",
            "blasius",
            "betz",
            "critical",
            "poiseuille",
            "lifting",
            "flux",
            "plates",
            "cylinders",
            "matches",
            "recover",
            "identity",
            "reference",
            "lambda",
            "fixed_point",
            "kappa",
        )
    ):
        return "analytic"
    return "physical_consistency"


def normalise(engine: str, raw: dict, variant: str | None = None) -> dict[str, dict]:
    ch = {}
    if engine == "scalar_fv":
        m, k = raw["mms"], raw["conservation"]
        ch["analytic_manufactured_solution_error"] = c(m["finest_error"], 1e-3)
        ch["convergence_order"] = c(m["order"], 1.6, "ge")
        ch["conservation_relative_drift"] = c(k["relative_drift"], 1e-12)
        ch["stable"] = c(float(m["stable"] and k["stable"]), 1.0, "ge")
    elif engine == "schrodinger":
        m, k, a = raw["mms"], raw["conservation"], raw.get("analytic")
        ch["analytic_manufactured_solution_error"] = c(m["finest_error"], 1e-3)
        ch["convergence_order"] = c(m["order"], 1.6, "ge")
        ch["norm_conservation_drift"] = c(k["relative_drift"], 1e-12)
        if a:
            ch["analytic_exact_solution_error"] = c(a["error"], 1e-3)
    elif engine == "lindblad":
        ch["time_convergence_order"] = c(raw["order"], 3.5, "ge")
        ch["trace_conservation_drift"] = c(raw["trace_drift"], 1e-12)
        ch["hermiticity_error"] = c(raw["hermiticity"], 1e-12)
        ch["positivity_min_eigenvalue"] = c(raw["min_eigenvalue"], -1e-10, "ge")
        ch["analytic_dephasing_error"] = c(raw["analytic_dephasing_error"], 1e-10)
    elif engine == "tunnelling":
        ch["slice_convergence_order"] = c(raw["order"], 1.8, "ge")
        ch["unitarity_flux_conservation"] = c(raw["unitarity_error"], 1e-9)
        ch["analytic_rectangular_barrier_error"] = c(raw["analytic_rect_error"], 1e-10)
        if "analytic_star_error" in raw:
            ch["analytic_star_junction_error"] = c(raw["analytic_star_error"], 1e-10)
        ch["open_channels"] = c(raw["channels"], 1, "ge")
    elif engine == "wigner":
        if "analytic_error" in raw:
            ch["analytic_exact_solution_error"] = c(raw["analytic_error"], 1e-6)
        else:
            ch["time_convergence_order"] = c(raw["order"], 1.8, "ge")
        if "ehrenfest_error" in raw:
            # floor set by momentum-grid aliasing of the discrete p-moment (~1-2e-3 in 2D/3D, 1e-7 in 1D)
            ch["analytic_ehrenfest_moment_identity"] = c(raw["ehrenfest_error"], 5e-3)
        if "p_grid_order" in raw:
            ch["momentum_grid_convergence_order"] = c(raw["p_grid_order"], 1.8, "ge")
        ch["mass_conservation_drift"] = c(raw["mass_drift"], 1e-12)
        ch["stable"] = c(float(raw["stable"]), 1.0, "ge")
    elif engine == "cattaneo":
        ch["convergence_order"] = c(raw["order"], 1.8, "ge")
        if "analytic_errors" in raw:
            ch["analytic_damped_wave_error"] = c(raw["analytic_errors"][-1], 1e-3)
        ch["energy_conservation_drift"] = c(raw["energy_drift"], 1e-12)
        ch["fourier_limit_error"] = c(raw["fourier_limit_error"], 1e-4)
    elif engine == "euler":
        ch["convergence_order"] = c(raw["order"], 0.85, "ge")
        ch["analytic_density_wave_error"] = c(raw["density_wave_errors"][-1], 0.05)
        ch["conservation_drift"] = c(raw["conservation_drift"], 1e-12)
        if "sod_order" in raw:
            ch["sod_exact_riemann_L1_order"] = c(raw["sod_order"], 0.5, "ge")
    elif engine == "ns_spectral":
        if "analytic_error" in raw:
            ch["analytic_exact_solution_error"] = c(raw["analytic_error"], 1e-10)
            ch["time_convergence_order"] = c(raw["time_order"], 3.5, "ge")
        ch["resolution_self_convergence_order"] = c(raw["order"], 1.0, "ge")
        if "mms_errors" in raw:
            ch["analytic_manufactured_solution_error"] = c(raw["mms_errors"][-1], 1e-3)
        ch["divergence_free"] = c(raw["divergence"], 1e-12)
        ch["momentum_conservation_drift"] = c(raw["momentum_drift"], 1e-12)
        ch["energy_decay"] = c(float(raw["energy_decay"]), 1.0, "ge")
    elif engine == "drag":
        ch["time_convergence_order"] = c(raw["order"], 3.5, "ge")
        ch["momentum_budget_error"] = c(raw["momentum_budget_error"], 1e-12)
        ch["analytic_uniform_flow_error"] = c(raw["analytic_error"], 1e-8)
    elif engine.startswith(("original:", "wave2:", "wave3:")):
        for k, v in raw.items():
            ch[k] = c(v["value"], v["limit"], v["kind"])
    else:
        raise ValueError(engine)
    return ch


def _one(model_id: str) -> dict:

    a = next(x for x in _ADAPTERS() if x.model_id == model_id)
    t0 = time.perf_counter()
    # fail-closed boundary: a crash is recorded as failed evidence, never silently skipped
    res = fail_closed(
        lambda: normalise(a.engine, a.verify(), a.variant), what=f"verification of {model_id}", logger=log
    )
    checks, err = (res.value if res.ok else {}), res.error
    rt = time.perf_counter() - t0
    cats = sorted({category(k) for k in checks})
    return {
        "model_id": model_id,
        "engine": a.engine,
        "checks": checks,
        "categories": cats,
        "passed": bool(checks) and err is None and all(v["pass"] for v in checks.values()),
        "error": err,
        "runtime_s": rt,
    }


_CACHE = {}


def _ADAPTERS() -> list:
    if "a" not in _CACHE:
        from kernels.engineering.field_models.registry import build_adapters

        _CACHE["a"] = build_adapters()
    return _CACHE["a"]


def run_all(processes: int = 2, only: Callable[[str], bool] | None = None, out: Path = OUT) -> dict:
    from kernels.engineering.field_models.registry import build_adapters

    ids = [a.model_id for a in build_adapters() if a.status == "IMPLEMENTED"]
    if only:
        ids = [i for i in ids if only(i)]
    # longest first for load balance
    ids.sort(key=lambda i: 0 if "volume_3d" in i else 1 if "CFD-T" in i else 2)
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    h = code_hash()
    part = out / f"partial_{h[:12]}.jsonl"  # resumable: results for this exact code version
    done = {}
    if part.exists():
        for line in part.read_text().splitlines():
            try:
                r = json.loads(line)
                done[r["model_id"]] = r
            except json.JSONDecodeError:
                pass
    todo = [i for i in ids if i not in done]
    with Pool(processes) as pool, part.open("a") as f:
        for r in pool.imap_unordered(_one, todo, chunksize=1):
            done[r["model_id"]] = r
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
    results = [done[i] for i in ids]
    doc = {
        "code_sha256": h,
        "generated_unix": time.time(),
        "wall_time_s": time.time() - t0,
        "models": {r["model_id"]: r for r in results},
    }
    (out / "verification_evidence.json").write_text(json.dumps(doc, indent=1, default=float))
    return doc


if __name__ == "__main__":
    import sys

    d = run_all(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
    m = d["models"].values()
    print(
        json.dumps(
            {"implemented": len(d["models"]), "passed": sum(x["passed"] for x in m), "wall_time_s": d["wall_time_s"]},
            indent=1,
        )
    )
