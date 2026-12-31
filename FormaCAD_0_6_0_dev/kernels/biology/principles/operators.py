"""Biological-principle operators: each one adds a mechanism to any compatible extension archetype.

An operator takes a base archetype (kernels.biology.models.archetypes) and returns a new archetype whose right-hand
side is the base model plus the principle, scaled by one strength s (parameter 'pr_s'). At s = 0 the added states
are inert and the base model is recovered exactly, so the V1-V4 numerical validation carries over and the 5 %
held-out evidence rule can decide whether the principle is kept.

  homeostasis      integral feedback: controller memory z, dz/dt = ki (y_i - y_set)/y_set, actuating a production
                   or clearance parameter q_eff = q exp(-sign s z)   -> robust perfect adaptation to the set point
  ppi              protein-protein interaction: explicit partner B and complex C, y_i + B <-> C (mass action),
                   J = s kon y_i B - koff C; B + C = Btot is conserved exactly
  compartment      intracellular compartments: nuclear and mitochondrial pools with volume ratios rn = Vn/Vc and
                   rm = Vm/Vc; J_n = s kimp y_i - kexp rn y_n (amount per cytoplasmic volume); amount is conserved
  allosteric       Monod-Wyman-Changeux concerted model: rate parameter q_eff = q f_R(x), f_R = 1 / (1 + L ((1 + x/KT)
                   / (1 + x/KR))^n), L = s L0, effector x = state j (activator binds R, inhibitor binds T)
  circadian        clock-driven parameter q_eff = q (1 + s A cos(theta - phi)) with an entrained phase oscillator
                   dtheta/dt = 2 pi / tau + K sin(2 pi t / P - theta) (free-running period tau, zeitgeber period P)

The sixth principle, stochastic variation, is in stochastic.py (intrinsic noise: SSA, tau-leaping, chemical
Langevin; extrinsic noise: Ornstein-Uhlenbeck parameter fluctuations).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from kernels.biology.errors import InputError, NotFoundError
from kernels.biology.models.archetypes import BY_KEY, BioArch

PRINCIPLES = ("homeostasis", "ppi", "compartment", "allosteric", "circadian")
STOCHASTIC = ("stochastic_intrinsic", "stochastic_extrinsic")
ALL_PRINCIPLES = PRINCIPLES + STOCHASTIC

LABEL = {
    "homeostasis": "Homeostasis (integral feedback to a set point)",
    "ppi": "Protein-protein interaction (partner binding, complex formation)",
    "compartment": "Compartmentalisation (nucleus, cytoplasm, mitochondria)",
    "allosteric": "Allosteric regulation (Monod-Wyman-Changeux)",
    "circadian": "Circadian rhythm (entrained clock phase)",
    "stochastic_intrinsic": "Stochastic variation - intrinsic molecular noise",
    "stochastic_extrinsic": "Stochastic variation - extrinsic parameter noise",
}

# Where each principle acts in each archetype.
#   homeostasis: (regulated state, actuated parameter, sign of d y / d q)
#   ppi / compartment: state index that binds a partner / is transported into organelles
#   allosteric: (modulated rate parameter, effector state, 'activator' | 'inhibitor')
#   circadian / extrinsic: clock-driven / fluctuating parameter
COMPAT: dict[str, dict] = {
    "pk1_iv": {"ppi": 0, "compartment": 0, "circadian": "k", "extrinsic": "k"},
    "pk1_oral": {"ppi": 1, "compartment": 1, "circadian": "ka", "extrinsic": "k"},
    "pk2": {"ppi": 0, "compartment": 0, "circadian": "k10", "extrinsic": "k10"},
    "mm_elim": {"ppi": 0, "compartment": 0, "allosteric": ("Vmax", 0, "activator"), "circadian": "Vmax", "extrinsic": "Vmax"},
    "effect_cpt": {"ppi": 1, "compartment": 1, "circadian": "k", "extrinsic": "ke0"},
    "logistic": {"circadian": "r", "extrinsic": "r"},
    "gompertz": {"circadian": "a", "extrinsic": "a"},
    "resistance": {"circadian": "d", "extrinsic": "g"},
    "sir": {"circadian": "beta", "extrinsic": "beta"},
    "seir": {"circadian": "beta", "extrinsic": "beta"},
    "viral": {"ppi": 2, "circadian": "b", "extrinsic": "pv"},
    "tcell": {"circadian": "rho", "extrinsic": "rho"},
    "lotka": {"circadian": "a", "extrinsic": "a"},
    "competition": {"circadian": "r1", "extrinsic": "r1"},
    "chemostat": {"homeostasis": (1, "Df", -1), "circadian": "mumax", "extrinsic": "mumax"},
    "gene_expr": {"homeostasis": (1, "km", 1), "ppi": 1, "compartment": 1, "allosteric": ("km", 1, "inhibitor"), "circadian": "km", "extrinsic": "km"},
    "toggle": {"ppi": 0, "compartment": 0, "allosteric": ("a1", 0, "activator"), "circadian": "a1", "extrinsic": "a1"},
    "goodwin": {"ppi": 2, "compartment": 1, "allosteric": ("a", 2, "inhibitor"), "circadian": "a", "extrinsic": "a"},
    "cellcycle": {"circadian": "k1", "extrinsic": "k1"},
    "nfkb": {"ppi": 0, "circadian": "kin", "extrinsic": "ks"},
    "cascade": {"homeostasis": (2, "k1", 1), "ppi": 2, "compartment": 2, "allosteric": ("k1", 2, "inhibitor"), "circadian": "k1", "extrinsic": "k1"},
    "enzyme_inhib": {"ppi": 0, "allosteric": ("Vmax", 0, "activator"), "circadian": "Vmax", "extrinsic": "Vmax"},
    "chain": {"ppi": 1, "compartment": 1, "allosteric": ("k1", 2, "inhibitor"), "circadian": "k1", "extrinsic": "k1"},
    "binding": {"compartment": 0, "circadian": "kon", "extrinsic": "kon"},
    "glucose": {"circadian": "Sg", "extrinsic": "p3"},
    "calcium": {"homeostasis": (0, "v0", 1), "ppi": 0, "compartment": 0, "circadian": "v0", "extrinsic": "v0"},
    "fhn": {"circadian": "I", "extrinsic": "I"},
    "morris_lecar": {"circadian": "I", "extrinsic": "I"},
    "windkessel": {"homeostasis": (0, "R", 1), "circadian": "R", "extrinsic": "R"},
    "carbon_pool": {"homeostasis": (0, "Pmax", 1), "compartment": 0, "circadian": "I", "extrinsic": "Pmax"},
    "antibiotic": {"circadian": "g", "extrinsic": "g"},
}  # fmt: skip

AREA = {"homeostasis": "A2", "ppi": "A2", "compartment": "A2", "allosteric": "A3", "circadian": "A2",
        "stochastic_intrinsic": "A3", "stochastic_extrinsic": "A3"}  # fmt: skip


@dataclass
class PArch(BioArch):
    """An archetype with a principle added. nonneg[i] says whether state i must stay >= 0."""

    principle: str = ""
    base_key: str = ""
    n_base: int = 0
    target: object = None
    nonneg: list = field(default_factory=list)
    derived: tuple = ()  # inputs computed from a base trajectory at catalogue build time (see calibrate)


ACT_MAX = 20.0  # an actuated parameter can move at most 20-fold either way (physiological saturation)
_LNACT = math.log(ACT_MAX)


def _expclip(x: float) -> float:
    return math.exp(max(-40.0, min(40.0, x)))


def mwc_fraction(x, L, n, KR, KT):
    """Fraction of enzyme in the active R state (MWC). L = [T0]/[R0] without effector."""
    return 1.0 / (1.0 + L * ((1.0 + x / KT) / (1.0 + x / KR)) ** n)


def mwc_saturation(alpha, L, c, n):
    """MWC fractional saturation by substrate alpha = S / KR with c = KR / KT (L = 0 -> alpha / (1 + alpha))."""
    num = alpha * (1 + alpha) ** (n - 1) + L * c * alpha * (1 + c * alpha) ** (n - 1)
    den = (1 + alpha) ** n + L * (1 + c * alpha) ** n
    return num / den


BUILDERS: dict[str, Callable[[BioArch, object], dict]] = {}


def operator(name: str) -> Callable:
    """Register a principle operator (builder). New principles are added by registration, not by editing augment()."""

    def deco(fn: Callable[[BioArch, object], dict]) -> Callable[[BioArch, object], dict]:
        if name in BUILDERS:
            raise InputError(f"operator {name!r} registered twice")
        BUILDERS[name] = fn
        return fn

    return deco


@operator("homeostasis")
def _homeostasis(a: BioArch, cfg) -> dict:
    i, q, sign = cfg
    n = len(a.states)

    def rhs(t, y, p, s):
        z = y[n]
        u = -sign * s * z  # log actuation, smoothly saturating at +-ln(ACT_MAX): uc = ln(ACT_MAX) tanh(u / ln(ACT_MAX))
        ratio = _LNACT * math.tanh(u / _LNACT) / u if abs(u) > 1e-12 else 1.0
        dy = a.rhs(t, y[:n], dict(p, **{q: p[q] * math.exp(u * ratio)}), 0.0)
        # integral action with conditional anti-windup: integration that pushes the actuator further into saturation
        # is damped by 1 - tanh^2. dz is continuous (the switch happens where the error is zero) and the steady state
        # is exactly y_i = y_set (perfect adaptation) whenever the set point is inside the actuator range.
        dz = p["pr_ki"] * (y[i] - p["pr_sp"]) / p["pr_sp"]
        if -sign * dz * u > 0:
            dz *= 1.0 - math.tanh(u / _LNACT) ** 2
        return np.append(dy, dz)

    return dict(rhs=rhs, y0=lambda p: list(a.y0(p)) + [0.0], extra_states=["controller_z"], extra_nonneg=[False],
                params={"pr_s": (0.5, 1.0), "pr_kf": (0.5, 2.0), "pr_spf": (0.7, 0.9)}, derived=("pr_sp", "pr_ki"),
                equations=f"dz/dt = ki ({a.states[i]} - y_set)/y_set; {q} -> {q} exp({-sign:+d} s z) (smooth 20-fold saturation, conditional anti-windup)",
                upgrade=f"integral feedback holds {a.states[i]} at a set point by adjusting {q}  [homeostasis]")  # fmt: skip


@operator("ppi")
def _ppi(a: BioArch, i) -> dict:
    n = len(a.states)

    def rhs(t, y, p, s):
        dy = a.rhs(t, y[:n], p, 0.0)
        B, C = y[n], y[n + 1]
        J = s * p["pr_kon"] * y[i] * B - p["pr_koff"] * C
        dy = dy.copy()
        dy[i] -= J
        return np.append(dy, [-J, J])

    return dict(rhs=rhs, y0=lambda p: list(a.y0(p)) + [p["pr_Btot"], 0.0], extra_states=["partner_B", "complex_C"],
                extra_nonneg=[True, True], params={"pr_s": (0.5, 1.0), "pr_bf": (0.2, 1.0), "pr_konf": (0.5, 3.0), "pr_kdf": (0.1, 1.0)},
                derived=("pr_Btot", "pr_kon", "pr_koff"),
                equations=f"{a.states[i]} + B <-> C: J = s kon {a.states[i]} B - koff C; dB/dt = -J; dC/dt = J",
                upgrade=f"binding partner sequesters {a.states[i]} into a complex  [protein-protein interaction]")  # fmt: skip


@operator("compartment")
def _compartment(a: BioArch, i) -> dict:
    n = len(a.states)

    def rhs(t, y, p, s):
        dy = a.rhs(t, y[:n], p, 0.0).copy()
        yn, ym = y[n], y[n + 1]
        Jn = s * p["pr_kimp"] * y[i] - p["pr_kexp"] * p["pr_rn"] * yn
        Jm = s * p["pr_kmi"] * y[i] - p["pr_kmo"] * p["pr_rm"] * ym
        dy[i] -= Jn + Jm
        return np.append(dy, [Jn / p["pr_rn"], Jm / p["pr_rm"]])

    return dict(rhs=rhs, y0=lambda p: list(a.y0(p)) + [0.0, 0.0], extra_states=[f"{a.states[i]}_nucleus", f"{a.states[i]}_mitochondria"],
                extra_nonneg=[True, True],
                params={"pr_s": (0.5, 1.0), "pr_rn": (0.1, 0.4), "pr_rm": (0.05, 0.25), "pr_fimp": (0.5, 3.0), "pr_fexp": (0.5, 3.0), "pr_fmi": (0.2, 2.0), "pr_fmo": (0.2, 2.0)},
                derived=("pr_kimp", "pr_kexp", "pr_kmi", "pr_kmo"),
                equations=f"J_n = s kimp {a.states[i]} - kexp rn n; J_m = s kmi {a.states[i]} - kmo rm m; dn/dt = J_n/rn; dm/dt = J_m/rm",
                upgrade=f"{a.states[i]} shuttles into nucleus and mitochondria with volume ratios  [compartmentalisation]")  # fmt: skip


@operator("allosteric")
def _allosteric(a: BioArch, cfg) -> dict:
    q, j, mode = cfg
    n = len(a.states)

    def rhs(t, y, p, s):
        x = max(float(y[j]), 0.0)
        f = mwc_fraction(x, s * p["pr_L0"], p["pr_n"], p["pr_KR"], p["pr_KT"])
        return a.rhs(t, y[:n], dict(p, **{q: p[q] * f}), 0.0)

    L0 = (10.0, 1000.0) if mode == "activator" else (0.01, 1.0)
    return dict(rhs=rhs, y0=a.y0, extra_states=[], extra_nonneg=[],
                params={"pr_s": (0.5, 1.0), "pr_L0": L0, "pr_n": (2.0, 4.0), "pr_cf": (0.01, 0.1), "pr_Kf": (0.2, 2.0)},
                derived=("pr_KR", "pr_KT"),
                equations=f"{q} -> {q} / (1 + s L0 ((1 + x/KT)/(1 + x/KR))^n), x = {a.states[j]} ({mode})",
                upgrade=f"MWC allosteric {mode} {a.states[j]} on {q}  [allosteric regulation]")  # fmt: skip


@operator("circadian")
def _circadian(a: BioArch, q) -> dict:
    n = len(a.states)

    def rhs(t, y, p, s):
        th = y[n]
        pq = dict(p, **{q: p[q] * (1.0 + s * p["pr_A"] * math.cos(th - p["pr_phi"]))})
        dy = a.rhs(t, y[:n], pq, 0.0)
        dth = 2 * math.pi / p["pr_tau"] + p["pr_K"] * math.sin(2 * math.pi * t / p["pr_P"] - th)
        return np.append(dy, dth)

    return dict(rhs=rhs, y0=lambda p: list(a.y0(p)) + [0.0], extra_states=["clock_phase"], extra_nonneg=[False],
                params={"pr_s": (0.5, 1.0), "pr_A": (0.2, 0.6), "pr_phi": (0.0, 2 * math.pi), "pr_cyc": (3.0, 6.0), "pr_det": (-0.03, 0.03), "pr_kap": (0.1, 0.3)},
                derived=("pr_P", "pr_tau", "pr_K"),
                equations=f"{q} -> {q} (1 + s A cos(theta - phi)); dtheta/dt = 2 pi/tau + K sin(2 pi t/P - theta)",
                upgrade=f"clock-driven {q} with an entrained circadian phase  [circadian rhythm]")  # fmt: skip


def compatible(base_key: str) -> list[str]:
    c = COMPAT.get(base_key, {})
    out = [k for k in PRINCIPLES if k in c]
    if "extrinsic" in c:
        out.append("stochastic_extrinsic")
    from kernels.biology.principles.stochastic import NETWORKS

    if base_key in NETWORKS:
        out.append("stochastic_intrinsic")
    return out


@lru_cache(maxsize=256)  # bounded: 31 base archetypes x 5 operators = 155 possible entries
def augment(base_key: str, principle: str) -> PArch:
    """Archetype base_key with the principle added; key '<base>+<principle>'."""
    if principle not in BUILDERS:
        raise NotFoundError(f"unknown principle {principle!r}; known: {sorted(BUILDERS)}")
    if base_key not in BY_KEY:
        raise NotFoundError(f"unknown base archetype {base_key!r}")
    try:
        cfg = COMPAT[base_key][principle]
    except KeyError:
        raise InputError(
            f"principle {principle!r} does not apply to archetype {base_key!r}; compatible: {compatible(base_key)}",
            context={"archetype": base_key, "principle": principle},
        ) from None
    a = BY_KEY[base_key]
    d = BUILDERS[principle](a, cfg)
    nonneg = [a.positive] * len(a.states) + d["extra_nonneg"]
    return PArch(key=f"{base_key}+{principle}", title=f"{a.title} + {LABEL[principle].split(' (')[0].lower()}", category=a.category,
                 equations=f"{a.equations}; {d['equations']}", upgrade=d["upgrade"], area=AREA[principle],
                 params=dict(a.params, **d["params"]), upgrade_param="pr_s", rhs=d["rhs"], y0=d["y0"], T=a.T, obs=a.obs, exact=a.exact,
                 n_ref=a.n_ref, tol=a.tol, positive=a.positive, nsteps=a.nsteps, abs_floor=a.abs_floor, states=list(a.states) + d["extra_states"],
                 principle=principle, base_key=base_key, n_base=len(a.states), target=cfg, nonneg=nonneg, derived=d["derived"])  # fmt: skip


def base_trajectory(a: BioArch, p: dict, npts: int = 400) -> tuple[np.ndarray, np.ndarray]:
    from scipy.integrate import solve_ivp

    T = float(a.T(p))
    te = np.linspace(0, T, npts)
    r = solve_ivp(
        lambda t, y: a.rhs(t, y, p, 0.0),
        (0, T),
        np.asarray(a.y0(p), float),
        t_eval=te,
        method="LSODA",
        rtol=1e-8,
        atol=1e-11,
    )
    return r.t, r.y.T


def calibrate(pa: PArch, p: dict) -> dict:
    """Fill the derived inputs of a principle model from its base trajectory (scales, set point, rate constants)."""
    base = BY_KEY[pa.base_key]
    p = dict(p)
    T = float(base.T(p))
    rate = 3.0 / T  # a rate comparable to the model horizon keeps the added mechanism resolvable by the RK4 grid
    pr = pa.principle
    if pr in ("homeostasis", "ppi", "compartment", "allosteric"):
        _, Y = base_trajectory(base, p)
        st = pa.target[0] if isinstance(pa.target, tuple) else pa.target
        if pr == "allosteric":
            st = pa.target[1]
        scale = max(float(np.abs(Y[:, st]).max()), 1e-12)
    if pr == "homeostasis":
        tail = Y[int(0.8 * len(Y)) :, pa.target[0]]
        p["pr_sp"] = p["pr_spf"] * max(float(np.mean(tail)), 1e-12)
        p["pr_ki"] = p["pr_kf"] * rate
    elif pr == "ppi":
        p["pr_Btot"] = p["pr_bf"] * scale
        p["pr_kon"] = p["pr_konf"] * rate / p["pr_Btot"]
        p["pr_koff"] = p["pr_kon"] * p["pr_kdf"] * scale
    elif pr == "compartment":
        p["pr_kimp"], p["pr_kexp"] = p["pr_fimp"] * rate, p["pr_fexp"] * rate
        p["pr_kmi"], p["pr_kmo"] = p["pr_fmi"] * rate, p["pr_fmo"] * rate
    elif pr == "allosteric":
        p["pr_n"] = float(round(p["pr_n"]))
        K = p["pr_Kf"] * scale
        if pa.target[2] == "activator":
            p["pr_KR"], p["pr_KT"] = K, K / p["pr_cf"]
        else:
            p["pr_KT"], p["pr_KR"] = K, K / p["pr_cf"]
    elif pr == "circadian":
        p["pr_P"] = T / p["pr_cyc"]
        p["pr_tau"] = p["pr_P"] * (1 + p["pr_det"])
        p["pr_K"] = p["pr_kap"] * 2 * math.pi / p["pr_P"]
    return p
