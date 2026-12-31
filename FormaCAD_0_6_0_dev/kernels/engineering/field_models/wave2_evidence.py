"""Evidence for wave-2 solvers of previously blocked original-200 models (stand-alone until the
next full registry evidence run folds them into registry.py)."""

from __future__ import annotations

import importlib
import json
import time

from kernels.engineering.flow_core.patterns import fail_closed

from kernels.engineering.field_models.evidence import OUT, category, code_hash

WAVE2_MODULES = {
    "wave2_rans": "WAVE2_RANS",
    "wave2_les": "WAVE2_LES",
    "wave2_multiphase": "WAVE2_MULTIPHASE",
    "wave2_reacting": "WAVE2_REACTING",
    "wave2_numerics": "WAVE2_NUMERICS",
    "wave2_turbulence": "WAVE2_TURBULENCE",
    "wave2_ml": "WAVE2_ML",
    "wave2_wear": "WAVE2_WEAR",
    "wave2_ext": "WAVE2_EXT",
}
WAVE2_FILES = tuple(m + ".py" for m in WAVE2_MODULES) + ("wave2_evidence.py",)


# Models whose checks cover limits/components only; the gate records them as VERIFIED_PARTIAL.
SCOPE_LIMITED = {
    "CFD-TR-03": "component checks only (free-stream decay, transfer terms); no transitional boundary-layer solve",
    "CFD-RO-09": "reference data are another RANS model (SST), not DNS or experiment",
    "CFD-T7-03": "IDDES verified through its DDES branch only; wall-modelled LES branch not exercised",
    "CFD-T7-05": "F2 shielding checked a posteriori on an SST RANS solution, not in a hybrid run",
    "CFD-T7-06": "IDDES verified through its DDES (F2-shielded) branch only",
    "CFD-T7-07": "von Karman length checked on an SST RANS profile; unsteady SAS mode not exercised",
}


def all_models():
    out = {}
    for mod, var in WAVE2_MODULES.items():
        m = importlib.import_module("." + mod, __package__)
        for mid, spec in getattr(m, var).items():
            out[mid] = (mod,) + tuple(spec)
    return out


def run(out=OUT):
    res = {}
    for mid, (mod, key, desc, fn) in all_models().items():
        t0 = time.perf_counter()
        res = fail_closed(fn, what=f"wave-2 verification of {mid}")
        ch, err = (res.value if res.ok else {}), res.error
        res[mid] = {
            "model_id": mid,
            "engine": f"{mod}:{key}",
            "equation": desc,
            "checks": ch,
            "error": err,
            "categories": sorted({category(k) for k in ch}),
            "passed": bool(ch) and err is None and all(v["pass"] for v in ch.values()),
            "runtime_s": time.perf_counter() - t0,
        }
    doc = {"code_sha256": code_hash(WAVE2_FILES), "models": res}
    (out / "wave2_evidence.json").write_text(json.dumps(doc, indent=1, default=float))
    return doc


if __name__ == "__main__":
    d = run()
    print(json.dumps({k: v["passed"] for k, v in d["models"].items()}, indent=1))
