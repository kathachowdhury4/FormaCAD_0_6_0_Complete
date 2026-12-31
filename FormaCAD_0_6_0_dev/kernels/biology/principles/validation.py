"""Validation of the biological-principle models.

Design:
  * one validator per model kind, chosen from VALIDATORS (open for new kinds without editing validate())
  * the principle-property check (V6) is a strategy looked up by reference archetype first, then by principle;
    new principles register their check with @property_check(...) instead of extending an if-chain
  * validate() is the documented failure boundary for a catalogue run: a failing model is recorded and the run
    continues; programming errors are recorded with their trace so they are visible, not hidden

  ode  V1 base accuracy, V2 convergence, V3 strength -> 0 limit, V4 validity, V5 upgraded accuracy vs Radau,
       V6 principle property
  ssa  S1 drift consistency, S2 finite non-negative ensemble, S3 affine-network mean = ODE, S4 telegraph Fano factor
  sde  E1 OU unit stationary variance, E2 finite non-negative ensemble
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np
from scipy.integrate import solve_ivp

from kernels.biology.errors import NotFoundError, error_boundary
from kernels.biology.models.validate import reference, rk4
from kernels.biology.principles import showcase
from kernels.biology.principles import stochastic as ST
from kernels.biology.principles.models import arch_for
from kernels.biology.principles.operators import _LNACT, PArch, mwc_fraction, mwc_saturation
from kernels.biology.principles.showcase import ARCH

PropertyCheck = Callable[[dict, object, dict, float, np.ndarray], tuple[bool, dict]]
_BY_ARCHETYPE: dict[str, PropertyCheck] = {}
_BY_PRINCIPLE: dict[str, PropertyCheck] = {}


def property_check(
    *, archetype: str | None = None, principle: str | None = None
) -> Callable[[PropertyCheck], PropertyCheck]:
    """Register the V6 check for a reference archetype or for every model of a principle."""

    def deco(fn: PropertyCheck) -> PropertyCheck:
        if archetype:
            _BY_ARCHETYPE[archetype] = fn
        if principle:
            _BY_PRINCIPLE[principle] = fn
        return fn

    return deco


def principle_property(rec: dict, a, p: dict, s: float, yu: np.ndarray) -> tuple[bool, dict]:
    fn = _BY_ARCHETYPE.get(rec["archetype"]) or _BY_PRINCIPLE.get(rec["principle"])
    return fn(rec, a, p, s, yu) if fn else (True, {})


def _rel(x, y, scale):
    return abs(x - y) / max(abs(y), scale)


# ------------------------------------------------------------------------------------------ reference archetypes
@property_check(archetype="homeostat_aif")
def _aif(rec, a, p, s, yu):
    lam = p["g"] + p["dist"]
    r = solve_ivp(
        lambda t, y: a.rhs(t, y, p, s),
        (0, 200 / lam),
        np.asarray(a.y0(p), float),
        method="LSODA",
        rtol=1e-9,
        atol=1e-11,
    )
    sp = p["mu"] / p["theta"]
    err = abs(r.y[0, -1] - sp) / sp
    return err < 0.01, {"setpoint": sp, "steady_state": float(r.y[0, -1]), "adaptation_error": float(err)}


@property_check(archetype="ppi_titration")
def _ppi_ref(rec, a, p, s, yu):
    dev = abs(yu[1] + yu[2] - p["Btot"]) / p["Btot"]
    return dev < 1e-9 and yu[0] + yu[2] <= p["Atot"] * (1 + 1e-9), {"conservation_error": float(dev)}


@property_check(archetype="compartment_tf")
def _compartment_ref(rec, a, p, s, yu):
    d = a.rhs(0.0, yu, p, s)
    resid = d[0] + p["rn"] * d[1] + p["rm"] * d[2] - (p["k"] - p["d"] * yu[0] - p["rn"] * p["dn"] * yu[1])
    return abs(resid) < 1e-9 * max(1.0, p["k"]), {"mass_balance_residual": float(resid)}


@property_check(archetype="allosteric_mwc")
def _mwc_ref(rec, a, p, s, yu):
    L = s * p["L0"] * (1 + p["I"] / p["KI"]) ** p["n"]
    al = np.logspace(-3, 3, 400)
    Y = mwc_saturation(al, L, p["c"], p["n"])
    nH = np.gradient(np.log(Y / (1 - Y)), np.log(al))
    return bool(np.all(np.diff(Y) > 0)) and nH.max() > 1.0, {"hill_max": float(nH.max())}


@property_check(archetype="circadian_pk")
def _cpk_ref(rec, a, p, s, yu):
    ex = showcase.circadian_pk_exact(p, s)
    e = abs(yu[0] - ex) / abs(ex)
    return e < a.tol, {"upgrade_exact": ex, "upgrade_rel_error": float(e)}


# ------------------------------------------------------------------------------------------------ operators
@property_check(principle="homeostasis")
def _homeostasis(rec, a, p, s, yu):
    n, i, sign = a.n_base, a.target[0], a.target[2]
    T = float(a.T(p))
    r = solve_ivp(lambda t, y: a.rhs(t, y, p, s), (0, 100 * T), np.asarray(a.y0(p), float), method="Radau", rtol=1e-7, atol=1e-10,
                  t_eval=np.linspace(50 * T, 100 * T, 8001))  # fmt: skip
    if not r.success:
        return False, {"adaptation_error": float("nan"), "solver_message": r.message}
    # dz/dt = ki (y - y_set)/y_set  =>  time-averaged relative error = (z(100T) - z(50T)) / (ki 50T), exact for fixed
    # points and for oscillations (e.g. calcium spiking) alike
    err = abs(float(r.y[n, -1] - r.y[n, 0])) / (p["pr_ki"] * 50 * T)
    u = -sign * s * float(r.y[n, -1])
    saturated = abs(math.tanh(u / _LNACT)) > 0.8  # set point outside the actuator's 20-fold range
    return err < 0.02 or saturated, {
        "setpoint": p["pr_sp"],
        "late_mean": float(np.mean(r.y[i])),
        "adaptation_error": float(err),
        "actuator_saturated": bool(saturated),
    }


@property_check(principle="ppi")
def _ppi(rec, a, p, s, yu):
    n = a.n_base
    dev = abs(yu[n] + yu[n + 1] - p["pr_Btot"]) / p["pr_Btot"]
    return dev < 1e-9, {"conservation_error": float(dev)}


@property_check(principle="compartment")
def _compartment(rec, a, p, s, yu):
    n, i = a.n_base, a.target
    d = a.rhs(0.0, yu, p, s)
    fi = ARCH[a.base_key].rhs(0.0, yu[:n], p, 0.0)[i]
    resid = d[i] + p["pr_rn"] * d[n] + p["pr_rm"] * d[n + 1] - fi
    return abs(resid) < 1e-9 * max(1.0, abs(fi)), {"mass_balance_residual": float(resid)}


@property_check(principle="allosteric")
def _allosteric(rec, a, p, s, yu):
    _q, _j, mode = a.target
    x = np.logspace(-4, 4, 400) * p["pr_KR" if mode == "activator" else "pr_KT"]
    f = mwc_fraction(x, s * p["pr_L0"], p["pr_n"], p["pr_KR"], p["pr_KT"])
    mono = bool(np.all(np.diff(f) >= -1e-15)) if mode == "activator" else bool(np.all(np.diff(f) <= 1e-15))
    g = np.clip(f, 1e-300, 1 - 1e-16)
    nH = np.abs(np.gradient(np.log(g / (1 - g)), np.log(x)))
    return mono and nH.max() > 1.0, {"hill_max": float(nH.max()), "f_range": [float(f.min()), float(f.max())]}


@property_check(principle="circadian")
def _circadian(rec, a, p, s, yu):
    T, P = float(a.T(p)), p["pr_P"]
    r = solve_ivp(
        lambda t, y: a.rhs(t, y, p, s),
        (0, T),
        np.asarray(a.y0(p), float),
        method="LSODA",
        rtol=1e-9,
        atol=1e-11,
        t_eval=[T - P, T],
    )
    cyc = (r.y[-1, 1] - r.y[-1, 0]) / (2 * math.pi)
    return abs(cyc - 1) < 0.02, {"cycles_last_period": float(cyc)}


# ------------------------------------------------------------------------------------------------ validators
def validate_ode(rec: dict) -> dict:
    a = arch_for(rec)
    p = rec["inputs"]
    s = float(p[a.upgrade_param])
    base = ARCH[a.base_key] if isinstance(a, PArch) else a
    ref = reference(base, p)
    n = a.steps(p)
    yb, yh = rk4(a, p, 0.0, n), rk4(a, p, 0.0, n // 2)
    scale = max(1e-9 * max(1.0, float(np.abs(yb[: len(base.states)]).max())), a.abs_floor)
    e1, e2 = _rel(yb[a.obs], ref, scale), _rel(yh[a.obs], ref, scale)
    yu, yl = rk4(a, p, s, n), rk4(a, p, s * 1e-9, n)
    nonneg = a.nonneg if isinstance(a, PArch) else [a.positive] * len(a.states)
    big = 1e-6 * max(1.0, float(np.abs(yu).max()))
    v1 = bool(np.isfinite(yb).all()) and e1 <= a.tol
    v2 = e1 <= e2 * 1.0001 or e1 <= max(1e-10, a.tol / 100)
    d9 = _rel(yl[a.obs], yb[a.obs], scale)
    d10 = _rel(rk4(a, p, s * 1e-10, n)[a.obs], yb[a.obs], scale) if d9 > 1e-6 else 0.0
    v3 = d9 <= 1e-6 or (d10 > 0 and 5 < d9 / d10 < 20)  # small, or shrinking linearly with the strength
    v4 = bool(np.isfinite(yu).all()) and all(yu[k] >= -big for k in range(len(yu)) if nonneg[k])
    r = solve_ivp(
        lambda t, y: a.rhs(t, y, p, s), (0, a.T(p)), np.asarray(a.y0(p), float), method="Radau", rtol=1e-10, atol=1e-13
    )
    e5 = _rel(yu[a.obs], float(r.y[a.obs, -1]), scale)
    v5 = bool(r.success) and e5 <= max(a.tol, 1e-6) * 10
    v6, prop = principle_property(rec, a, p, s, yu)
    change = _rel(yu[a.obs], yb[a.obs], scale)
    return {"reference": ref, "numeric": float(yb[a.obs]), "rel_error": float(e1), "rel_error_half": float(e2), "upgraded": float(yu[a.obs]),
            "upgraded_radau": float(r.y[a.obs, -1]), "upgraded_rel_error": float(e5), "upgrade_change": float(change), "material": bool(change >= 0.01),
            "v1_accuracy": bool(v1), "v2_convergence": bool(v2), "v3_limit": bool(v3), "v3_limit_d9": float(d9), "v4_validity": bool(v4),
            "v5_upgraded_accuracy": bool(v5), "v6_principle": bool(v6), "property": prop,
            "status": "NUMERICALLY_VALIDATED" if all((v1, v2, v3, v4, v5, v6)) else "FAILED"}  # fmt: skip


def validate_ssa(rec: dict, n_paths: int = 300) -> dict:
    key, p = rec["archetype"], rec["inputs"]
    a = ARCH[key]
    om = p["omega"]
    s1 = ST.drift_consistency(key, p)
    T = float(a.T(p))
    r = solve_ivp(
        lambda t, y: a.rhs(t, y, p, 0.0), (0, T), np.asarray(a.y0(p), float), method="Radau", rtol=1e-10, atol=1e-13
    )
    ode = float(r.y[a.obs, -1])
    tl = ST.tau_leap(key, p, om, n_paths=n_paths, seed=int(rec["model_id"][5:]))
    st = ST.ensemble_stats(tl["y"][:, a.obs])
    s2 = bool(np.isfinite(tl["y"]).all()) and bool((tl["counts"] >= 0).all())
    unit = ST.NETWORKS[key].unit(p)
    diff = abs(st["mean"] - ode)
    s3 = diff <= 4 * st["se"] + 0.01 * max(abs(ode), unit / om) if key in ST.LINEAR else True
    out = {"ode": ode, "drift_consistency": s1, "ensemble": st, "mean_shift": diff / max(abs(ode), unit / om), "tau_steps": tl["steps"],
           "s1_drift": s1 <= 1e-8, "s2_valid": s2, "s3_linear_mean": bool(s3)}  # fmt: skip
    ok = out["s1_drift"] and s2 and s3
    if key == "telegraph_gene":
        tm = ST.telegraph_moments(p["kon"], p["koff"], p["km"], p["dm"], p["kp"], p["dp"])
        Tm = 10 / min(p["dm"], p["kon"] + p["koff"])
        X = ST.telegraph_ssa(
            p["kon"], p["koff"], p["km"], p["dm"], p["kp"], p["dp"], Tm, n_paths=600, seed=7, protein=False
        )
        fano = float(X[:, 1].var(ddof=1) / X[:, 1].mean())
        out.update(
            fano_exact=tm["mRNA_fano"], fano_ssa=fano, s4_fano=abs(fano - tm["mRNA_fano"]) / tm["mRNA_fano"] < 0.2
        )
        ok = ok and out["s4_fano"]
    out["material"] = out["mean_shift"] >= 0.01 or st["cv"] >= 0.05
    out["status"] = "NUMERICALLY_VALIDATED" if ok else "FAILED"
    return out


def validate_sde(rec: dict, n_paths: int = 32) -> dict:
    key, p, q = rec["archetype"], rec["inputs"], rec["target"]
    a = ARCH[key]
    T = float(a.T(p))
    res = ST.sde_extrinsic(key, p, q, p["pr_sig"], p["pr_tcf"] * T, s=p["pr_s"], n_paths=n_paths, n_steps=min(a.steps(p), 3000),
                           seed=int(rec["model_id"][5:]))  # fmt: skip
    yb = rk4(a, p, 0.0, min(a.steps(p), 3000))
    st = ST.ensemble_stats(res["obs"])
    # stationary OU variance is 1; its sampling error depends on the number of independent samples (paths x T/(2 tau))
    n_eff = n_paths * max(1.0, 1.0 / (2.0 * p["pr_tcf"]))
    e1 = abs(res["eta_var"] - 1.0) <= max(0.4, 4.0 * math.sqrt(2.0 / n_eff))
    big = 1e-6 * max(1.0, float(np.abs(res["y"]).max()))
    e2 = bool(np.isfinite(res["y"]).all()) and (not a.positive or bool((res["y"] >= -big).all()))
    scale = max(abs(float(yb[a.obs])), 1e-9)
    return {"deterministic": float(yb[a.obs]), "ensemble": st, "eta_var": res["eta_var"], "e1_noise": e1, "e2_valid": e2,
            "mean_shift": abs(st["mean"] - float(yb[a.obs])) / scale, "material": st["sd"] / scale >= 0.01,
            "status": "NUMERICALLY_VALIDATED" if e1 and e2 else "FAILED"}  # fmt: skip


VALIDATORS: dict[str, Callable[[dict], dict]] = {"ode": validate_ode, "ssa": validate_ssa, "sde": validate_sde}


def validate(rec: dict) -> dict:
    """Validate one registry entry. Failure boundary: the model is recorded as ERROR and the run continues."""
    t0 = time.time()
    out = {k: rec.get(k) for k in ("model_id", "kind", "principle", "archetype")}
    with error_boundary("principle validation", model_id=rec.get("model_id")) as b:
        try:
            fn = VALIDATORS[rec["kind"]]
        except KeyError:
            raise NotFoundError(
                f"no validator for kind {rec.get('kind')!r}", context={"model_id": rec.get("model_id")}
            ) from None
        out.update(fn(rec))
    if not b.ok:
        out.update(status="ERROR", error=f"{b.failure['error']}: {b.failure['message']}"[:300], failure=b.failure)
    out["seconds"] = round(time.time() - t0, 3)
    return out
