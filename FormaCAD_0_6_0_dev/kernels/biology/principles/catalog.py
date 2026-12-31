"""Catalogue and validation of the biological-principle models (registry_principles.json, IDs BIO-P0001 ...).

Three kinds of entry:
  ode   a base archetype with one principle operator added (operators.py) or one of the six reference archetypes
        (showcase.py)
  ssa   intrinsic noise on an archetype's reaction network at system size Omega (stochastic.py)
  sde   extrinsic lognormal Ornstein-Uhlenbeck noise on one parameter (stochastic.py)

Validation lives in validation.py (re-exported here); python -m kernels.biology.principles validate runs it:
  ode  V1 base accuracy, V2 convergence, V3 strength -> 0 limit, V4 validity (finite, non-negative where required)
       -- the same checks as the extension catalogue --
       V5 upgraded accuracy: RK4 with the principle on vs Radau rtol 1e-10 (or the closed form where one exists)
       V6 principle property: homeostasis reaches its set point; PPI conserves B + C; compartment transport
          conserves amount; MWC response is cooperative and monotone; the clock phase-locks to the zeitgeber
  ssa  S1 drift consistency (reaction network = ODE), S2 finite non-negative ensemble, S3 for networks with
       affine propensities the ensemble mean matches the ODE (|diff| <= 4 SE + 1 %), S4 telegraph mRNA Fano factor
       matches the exact value
  sde  E1 the OU noise has unit stationary variance (0.7 ... 1.3), E2 finite, non-negative ensemble
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from kernels.biology.errors import InputTypeError, NotFoundError
from kernels.biology.models.archetypes import B as BASE_ARCHES
from kernels.biology.models.catalog import DOMAINS, _params
from kernels.biology.principles import showcase
from kernels.biology.principles import stochastic as ST
from kernels.biology.principles.models import arch_for  # noqa: F401  (re-exported: catalog.arch_for is public API)
from kernels.biology.principles.operators import COMPAT, LABEL, PRINCIPLES, augment, calibrate
from kernels.biology.principles import (
    closure_pack,
    closure_pack2,
    discipline_pack,
    mechanism_templates,
    nobel_pack,
    nobel_pack2,
    organ_pack,
    priority_pack,
    specialty_pack,
)
from kernels.biology.principles.showcase import ARCH
from kernels.biology.principles.validation import validate, validate_ode, validate_sde, validate_ssa  # noqa: F401  (re-exported)

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "registry_principles.json"
OUT = ROOT / "output" / "principles"
SETS_OP, SETS_SHOW, SETS_SSA, SETS_SDE, SETS_PACK = 4, 10, 2, 2, 5
OMEGAS = (50.0, 500.0)


def _contexts(key: str) -> list[str]:
    for _dom, _n, keys, ctx in DOMAINS:
        if key in keys:
            return ctx
    return ["reference case"]


def build() -> list[dict]:
    out, n = [], 1

    def add(**kw):
        nonlocal n
        kw = {"model_id": f"BIO-P{n:04d}", "source": "principle", **kw}
        out.append(kw)
        n += 1

    for a in BASE_ARCHES:
        ctx = _contexts(a.key)
        for pr in [x for x in PRINCIPLES if x in COMPAT.get(a.key, {})]:
            pa = augment(a.key, pr)
            for i in range(SETS_OP):
                p = calibrate(pa, _params(pa, 900_000 + n))
                add(kind="ode", principle=pr, principle_label=LABEL[pr], archetype=pa.key, base_archetype=a.key, category=a.category,
                    title=f"{a.title} + {LABEL[pr].split(' (')[0].lower()} - {ctx[i % len(ctx)]} (set {i + 1})", application=ctx[i % len(ctx)],
                    equations=pa.equations, states=pa.states, observable=pa.states[pa.obs], upgrade=pa.upgrade, upgrade_area=pa.area,
                    upgrade_param="pr_s", target=list(pa.target) if isinstance(pa.target, tuple) else pa.target, inputs=p,
                    solver="RK4 fixed step (auto: RK45 / Radau)", n_steps=pa.n_ref, tolerance=pa.tol)  # fmt: skip
    for key in showcase.SHOW_KEYS:
        a, pr = ARCH[key], showcase.SHOW_PRINCIPLE[key]
        for i in range(SETS_SHOW):
            p = _params(a, 910_000 + n)
            add(kind="ode", principle=pr, principle_label=LABEL[pr], archetype=key, base_archetype="", category=a.category,
                title=f"{a.title} (reference set {i + 1})", application="reference archetype", equations=a.equations, states=a.states,
                observable=a.states[a.obs], upgrade=a.upgrade, upgrade_area=a.area, upgrade_param=a.upgrade_param, target=None, inputs=p,
                solver="RK4 fixed step (auto: RK45 / Radau)", n_steps=a.n_ref, tolerance=a.tol)  # fmt: skip
    packs = [
        (k, mod.META)
        for mod in (nobel_pack, nobel_pack2, priority_pack, specialty_pack, organ_pack)
        for k in mod.PACK_KEYS
    ]
    for key, metas in packs:
        a, meta = ARCH[key], metas[key]
        for i in range(SETS_PACK):
            p = _params(a, 940_000 + n)
            add(kind="ode", principle="mechanism_pack", principle_label=f"{meta['prize']}: {meta['concept']}", archetype=key, base_archetype="",
                category=a.category, title=f"{a.title} (set {i + 1})", application=meta["concept"], equations=a.equations, states=a.states,
                observable=a.states[a.obs], upgrade=a.upgrade, upgrade_area=a.area, upgrade_param=a.upgrade_param, target=None, inputs=p,
                prize=meta["prize"], solver="RK4 fixed step (auto: RK45 / Radau)", n_steps=a.n_ref, tolerance=a.tol)  # fmt: skip
    for key, net in ST.NETWORKS.items():
        a = ARCH[key]
        for i, om in enumerate(OMEGAS[:SETS_SSA]):
            p = dict(_params(a, 920_000 + n), omega=om)
            add(kind="ssa", principle="stochastic_intrinsic", principle_label=LABEL["stochastic_intrinsic"], archetype=key, base_archetype=key,
                category=a.category, title=f"{a.title} - intrinsic noise, system size {om:g}", application=_contexts(key)[i % len(_contexts(key))],
                equations=f"{len(net.names)} reactions: " + "; ".join(net.names), states=net.species, observable=a.states[a.obs] if a.states else net.species[0],
                upgrade=f"molecular noise with strength 1/sqrt(Omega) = {1 / math.sqrt(om):.3f}  [stochastic variation]", upgrade_area="A3",
                upgrade_param="omega", target=None, inputs=p, solver="tau-leaping (Cao 2006) | SSA direct | CLE", n_steps=0, tolerance=0.0)  # fmt: skip
    for a in BASE_ARCHES:
        q = COMPAT.get(a.key, {}).get("extrinsic")
        if not q:
            continue
        for i in range(SETS_SDE):
            p = _params(a, 930_000 + n)
            rng = np.random.default_rng(930_000 + n)
            p.update(pr_s=1.0, pr_sig=float(0.1 + 0.3 * rng.random()), pr_tcf=float(0.05 + 0.25 * rng.random()))
            add(kind="sde", principle="stochastic_extrinsic", principle_label=LABEL["stochastic_extrinsic"], archetype=a.key, base_archetype=a.key,
                category=a.category, title=f"{a.title} - extrinsic noise on {q} (set {i + 1})", application=_contexts(a.key)[i % len(_contexts(a.key))],
                equations=f"{a.equations}; {q}(t) = {q} exp(s sigma eta - (s sigma)^2/2), d eta = -eta/tau_c dt + sqrt(2/tau_c) dW",
                states=a.states, observable=a.states[a.obs], upgrade=f"lognormal OU fluctuations of {q}  [stochastic variation]", upgrade_area="A3",
                upgrade_param="pr_s", target=q, inputs=p, solver="RK4 + exact OU update", n_steps=a.n_ref, tolerance=0.0)  # fmt: skip
    from kernels.biology.concept_matrix import records as concept_records  # concepts 701-2700: one concept model each

    for c in concept_records():
        a = ARCH[c["archetypes"][0]]
        p = _params(a, 950_000 + c["id"])
        add(model_id=c["concept_model"], source="concept", kind="ode", principle="concept_model", principle_label=f"{c['mechanism']} in {c['domain']}",
            archetype=a.key, base_archetype="", category=a.category, title=f"{c['concept']} ({a.title} template)", application=c["domain"],
            concept_id=c["id"], mechanism=c["mechanism"], related_models=c["related_models"], coverage=c["status"], equations=a.equations, states=a.states,
            observable=a.states[a.obs], upgrade=a.upgrade, upgrade_area=a.area, upgrade_param=a.upgrade_param, target=None, inputs=p,
            solver="RK4 fixed step (auto: RK45 / Radau)", n_steps=a.n_ref, tolerance=a.tol)  # fmt: skip
    tail = [
        (k, mod.META)
        for mod in (mechanism_templates, discipline_pack, closure_pack, closure_pack2)
        for k in mod.PACK_KEYS
    ]  # appended last: earlier ids stay stable
    for key, metas in tail:
        a, meta = ARCH[key], metas[key]
        for i in range(SETS_PACK):
            p = _params(a, 960_000 + n)
            add(kind="ode", principle="mechanism_pack", principle_label=f"{meta['prize']}: {meta['concept']}", archetype=key, base_archetype="",
                category=a.category, title=f"{a.title} (set {i + 1})", application=meta["concept"], equations=a.equations, states=a.states,
                observable=a.states[a.obs], upgrade=a.upgrade, upgrade_area=a.area, upgrade_param=a.upgrade_param, target=None, inputs=p,
                prize=meta["prize"], solver="RK4 fixed step (auto: RK45 / Radau)", n_steps=a.n_ref, tolerance=a.tol)  # fmt: skip
    return out


def load() -> list[dict]:
    from kernels.repository import repository

    return [r.payload for r in repository().iterate("biology", "principle")]


def get(model_id: str) -> dict:
    from kernels.repository import ModelNotFound, repository

    try:
        return repository().get("biology", model_id).payload
    except ModelNotFound as exc:
        raise NotFoundError(model_id) from exc


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise InputTypeError(f"not JSON serialisable: {type(o).__name__}")
