"""Explicit bridge to the engineering kernels. No arbitrary import."""

import typing as _sl_typing

import inspect
import numpy as np
from kernels.engineering.engineering_solvers import (
    structures as S,
    fatigue as F,
    thermal as T,
    dynamics as D,
    reliability as R,
    control as C,
    operations as O,
)
from kernels.structures.schema import require, num, integer
from kernels.structures.engine import plain

# Fixed function objects, not names resolved from user-supplied modules.
GROUPS = {
    "structures": (
        S.rect_section,
        S.utilisation,
        S.beam_deflection,
        S.fe_beam_deflection,
        S.buckling_load_factor,
        S.bolt_utilisation,
        S.weld_utilisation,
    ),
    "fatigue": (
        F.basquin_life,
        F.goodman_equivalent,
        F.rainflow,
        F.miner_damage,
        F.coffin_manson_life,
        F.larson_miller_rupture,
        F.creep_life_consumed,
        F.norton_strain,
    ),
    "thermal": (T.conduction_2d, T.restrained_thermal_stress, T.gradient_bow, T.bimetal_curvature),
    "dynamics": (
        D.beam_modes,
        D.separation_margin,
        D.sdof_harmonic_peak,
        D.base_transmissibility,
        D.frf_modes,
        D.miles_grms,
        D.half_sine_srs,
        D.jeffcott,
        D.vortex_shedding,
    ),
    "reliability": (
        R.weibull_mle,
        R.weibull_conditional_rul,
        R.k_out_of_n_repairable,
        R.archard_wear_depth,
        R.corrosion_loss,
        R.remaining_capacity,
        R.time_to_min_thickness,
        R.arrhenius_life,
        R.consumed_life,
    ),
    "control": (C.fopdt_step, C.simc_pi),
    "operations": (O.erlang_c, O.capability, O.drift_rate),
}
FUNCTIONS = {g + "." + fn.__name__: fn for g, fns in GROUPS.items() for fn in fns}
ARRAYS = {"series", "f_natural", "freq", "mag", "times", "failed", "t", "x"}
COUNTS = {
    "ne": 400,
    "nx": 100,
    "ny": 100,
    "n": 200,
    "k": 200,
    "crews": 200,
    "n_bolts": 10000,
    "c": 200,
    "max_modes": 50,
}


def engineering_kernels() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return {
        "kernels": [
            {"id": k, "signature": str(inspect.signature(f)), "description": (f.__doc__ or "").strip()}
            for k, f in FUNCTIONS.items()
        ],
        "source": "engineering kernels of this product",
    }


def _input(x: "float | int", depth: "int | float" = 0) -> "_sl_typing.Any":
    require(depth <= 5, "Nested input limit")
    if isinstance(x, bool) or x is None:
        return x
    if isinstance(x, (int, float)):
        return num(x, "kernel input", -1e18, 1e18)
    if isinstance(x, str):
        require(len(x) <= 30, "String length limit")
        return x
    if isinstance(x, list):
        require(len(x) <= 2000, "Array length limit")
        return [_input(v, depth + 1) for v in x]
    if isinstance(x, dict):
        require(len(x) <= 25 and all(isinstance(k, str) and len(k) <= 30 for k in x), "Object size limit")
        return {k: _input(v, depth + 1) for k, v in x.items()}
    raise ValueError("Invalid input type")


def engineering_kernel(kernel: "_sl_typing.Any", inputs: "_sl_typing.Any") -> "_sl_typing.Any":
    require(isinstance(kernel, str) and kernel in FUNCTIONS, "Unknown engineering kernel")
    require(isinstance(inputs, dict), "Input object required")
    fn = FUNCTIONS[kernel]
    sig = inspect.signature(fn)
    try:
        sig.bind(**inputs)
    except TypeError as ex:
        raise ValueError("Incorrect kernel inputs: " + str(ex)) from ex
    p = {k: _input(v) for k, v in inputs.items()}
    for k, v in inputs.items():
        if k in ARRAYS:
            p[k] = np.asarray(p[k])
        if (
            k in COUNTS
            and (
                k not in ("n", "k", "c")
                or kernel == "reliability.k_out_of_n_repairable"
                and k in ("n", "k")
                or kernel == "operations.erlang_c"
                and k == "c"
            )
            and isinstance(v, int)
            and not isinstance(v, bool)
        ):
            p[k] = integer(v, k, 1, COUNTS[k])
        elif (
            k in ("ne", "nx", "ny", "crews", "n_bolts", "max_modes")
            or kernel == "reliability.k_out_of_n_repairable"
            and k in ("n", "k")
            or kernel == "operations.erlang_c"
            and k == "c"
        ):
            raise ValueError(k + " requires bounded integer")
    if kernel == "reliability.k_out_of_n_repairable":
        require(p["k"] <= p["n"], "k cannot exceed n")
    if kernel == "dynamics.half_sine_srs":
        require(p["fn"] > 0 and p["T"] > 0 and p["fn"] * p["T"] <= 1000, "Shock integration budget exceeded")
    return plain(
        {
            "kernel": kernel,
            "value": fn(**p),
            "scope": "Scientific kernel; simplified mathematical result, not jurisdiction-specific design acceptance.",
        }
    )
