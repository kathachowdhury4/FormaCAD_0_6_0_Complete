"""Discipline pack: standard textbook models for the disciplines with the fewest models.

Same form as the other packs (base at s = 0, mechanism as the upgrade, exact or Radau reference, property check V6).

  key                     discipline          base -> upgrade
  renogram                Nuclear medicine    renal tracer uptake and drainage -> + outflow obstruction
  fdg_two_tissue          Nuclear medicine    FDG two-tissue compartment model -> + raised hexokinase phosphorylation (k3)
  iodine_thyroid          Nuclear medicine    radio-iodine thyroid uptake and effective decay -> + iodide blockade of uptake
  osseointegration        Orthopaedics        bone-implant contact formation -> + micromotion impairing bone apposition
  cartilage_proteoglycan  Orthopaedics        proteoglycan synthesis and turnover -> + IL-1-driven matrix catabolism
  mechanostat             Orthopaedics        Frost mechanostat bone adaptation -> + disuse (reduced loading)
  gompertz_disease        Plant pathology     Gompertz disease progress -> + partially resistant cultivar
  monomolecular_disease   Plant pathology     monomolecular (soil-borne) disease progress -> + soil inoculum reduction
  protectant_fungicide    Plant pathology     logistic polycyclic epidemic -> + decaying protectant fungicide
  bioenhancer_pk          Plant medicine      oral phytochemical PK -> + bioenhancer inhibiting glucuronidation (piperine-type)
  phyto_first_pass        Plant medicine      gut-liver first-pass of a phytochemical -> + gut efflux/metabolism inhibition
"""

from __future__ import annotations

import math

import numpy as np

from kernels.biology.models.archetypes import BioArch
from kernels.biology.principles.nobel_pack import _base_end, _lin, _lower
from kernels.biology.principles.showcase import SHOW_BY_KEY
from kernels.biology.principles.validation import property_check

PACK: list[BioArch] = []
META: dict[str, dict] = {}
U = (0.5, 1.0)


def _add(disc: str, concept: str, **kw) -> BioArch:
    kw.setdefault("tol", 1e-5)
    kw.setdefault("n_ref", 4000)
    kw.setdefault("area", "A2")
    a = BioArch(**kw)
    PACK.append(a)
    SHOW_BY_KEY[a.key] = a
    META[a.key] = {"prize": f"Discipline pack: {disc}", "concept": concept}
    return a


def _higher(idx):
    def chk(rec, a, p, s, yu):
        yb = _base_end(a, p)
        return bool(yu[idx] >= yb[idx] * (1 - 1e-9) - 1e-9), {"base": float(yb[idx]), "upgraded": float(yu[idx])}

    return chk


def _low(idx):
    return lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, idx)


def _reg(key, chk):
    property_check(archetype=key)(chk)


# Nuclear medicine ----------------------------------------------------------------------------------------------
def _reno_A(p, s=0.0):
    ke = p["ke"] * (1 - s * p["obs"])
    return [[-p["ku"], 0, 0], [p["ku"], -ke, 0], [0, ke, 0]]


_add("nuclear medicine", "Renal scintigraphy (renogram)", key="renogram", title="Renogram: tracer uptake and drainage with obstruction",
     category="PK/PD & PBPK", equations="dB = -ku B; dK = ku B - ke' K; dU = ke' K; ke' = ke (1 - s obs)",
     upgrade="outflow obstruction slows tracer drainage (prolonged renogram)  [nuclear medicine]",
     params={"ku": (0.2, 0.5), "ke": (0.1, 0.3), "obs": (0.5, 0.9), "D": (50.0, 200.0), "obstr": U},
     upgrade_param="obstr", rhs=lambda t, y, p, s: np.array(_reno_A(p, s)) @ y, y0=lambda p: [p["D"], 0.0, 0.0], T=lambda p: 20.0, obs=1,
     exact=lambda p: _lin(_reno_A(p), [0, 0, 0], [p["D"], 0, 0], 20.0, 1), states=["blood", "kidney", "bladder"])  # fmt: skip
_reg("renogram", _higher(1))


def _fdg_A(p, s=0.0):
    k3 = p["k3"] * (1 + s * p["hk"])
    return [[-p["a"], 0, 0], [p["K1"], -(p["k2"] + k3), 0], [0, k3, 0]]


_add("nuclear medicine", "FDG-PET kinetic modelling", key="fdg_two_tissue", title="FDG two-tissue compartment model with raised phosphorylation",
     category="PK/PD & PBPK", equations="dCp = -a Cp; dC1 = K1 Cp - (k2 + k3') C1; dC2 = k3' C1; k3' = k3 (1 + s hk)",
     upgrade="raised hexokinase activity traps more FDG (tumour-like uptake)  [nuclear medicine]",
     params={"a": (0.05, 0.2), "K1": (0.05, 0.15), "k2": (0.1, 0.3), "k3": (0.02, 0.1), "hk": (1.0, 4.0), "Cp0": (5.0, 20.0), "tum": U},
     upgrade_param="tum", rhs=lambda t, y, p, s: np.array(_fdg_A(p, s)) @ y, y0=lambda p: [p["Cp0"], 0.0, 0.0], T=lambda p: 60.0, obs=2,
     exact=lambda p: _lin(_fdg_A(p), [0, 0, 0], [p["Cp0"], 0, 0], 60.0, 2), states=["plasma", "free_FDG", "FDG_6P"])  # fmt: skip
_reg("fdg_two_tissue", _higher(2))


def _iod_A(p, s=0.0):
    ku = p["ku"] * (1 - s * p["blk"])
    return [[-(ku + p["kr"] + p["lam"]), 0], [ku, -(p["kb"] + p["lam"])]]


_add("nuclear medicine", "Radio-iodine thyroid uptake", key="iodine_thyroid", title="Radio-iodine thyroid uptake with iodide blockade",
     category="PK/PD & PBPK", equations="dP = -(ku' + kr + lam) P; dT = ku' P - (kb + lam) T; ku' = ku (1 - s blk)",
     upgrade="stable iodide saturates the sodium-iodide symporter (thyroid blockade)  [nuclear medicine]",
     params={"ku": (0.02, 0.06), "kr": (0.05, 0.12), "lam": (0.003, 0.004), "kb": (0.001, 0.005), "blk": (0.6, 0.95), "A0": (50.0, 150.0), "ki": U},
     upgrade_param="ki", rhs=lambda t, y, p, s: np.array(_iod_A(p, s)) @ y, y0=lambda p: [p["A0"], 0.0], T=lambda p: 48.0, obs=1,
     exact=lambda p: _lin(_iod_A(p), [0, 0], [p["A0"], 0], 48.0, 1), states=["plasma_activity", "thyroid_activity"])  # fmt: skip
_reg("iodine_thyroid", _low(1))


# Orthopaedics --------------------------------------------------------------------------------------------------
_add("orthopaedics", "Implant osseointegration", key="osseointegration", title="Bone-implant contact formation with micromotion",
     category="Integrative physiology", equations="dBIC = kf (1 - s mm) (1 - BIC) - kr BIC",
     upgrade="interface micromotion impairs bone apposition (fibrous encapsulation risk)  [orthopaedics]",
     params={"kf": (0.05, 0.15), "kr": (0.005, 0.02), "mm": (0.3, 0.8), "move": U},
     upgrade_param="move", rhs=lambda t, y, p, s: np.array([p["kf"] * (1 - s * p["mm"]) * (1 - y[0]) - p["kr"] * y[0]]), y0=lambda p: [0.0], T=lambda p: 60.0, obs=0,
     exact=lambda p: p["kf"] / (p["kf"] + p["kr"]) * (1 - math.exp(-(p["kf"] + p["kr"]) * 60.0)), states=["bone_implant_contact"])  # fmt: skip
_reg("osseointegration", _low(0))

_add("orthopaedics", "Cartilage matrix turnover", key="cartilage_proteoglycan", title="Cartilage proteoglycan turnover with IL-1 catabolism",
     category="Integrative physiology", equations="dPG = ks - kd (1 + s il) PG", upgrade="IL-1-driven aggrecanase activity (osteoarthritis)  [orthopaedics]",
     params={"ks": (0.5, 1.5), "kd": (0.01, 0.05), "il": (1.0, 4.0), "PG0": (20.0, 50.0), "infl": U},
     upgrade_param="infl", rhs=lambda t, y, p, s: np.array([p["ks"] - p["kd"] * (1 + s * p["il"]) * y[0]]), y0=lambda p: [p["PG0"]], T=lambda p: 60.0, obs=0,
     exact=lambda p: p["ks"] / p["kd"] + (p["PG0"] - p["ks"] / p["kd"]) * math.exp(-p["kd"] * 60.0), states=["proteoglycan"])  # fmt: skip
_reg("cartilage_proteoglycan", _low(0))


def _mech(t, y, p, s):
    rho = max(y[0], 1e-6)
    stim = p["F"] * (1 - s * p["u"]) / rho
    return np.array([p["k"] * (stim - p["psi"])])


_add("orthopaedics", "Mechanostat bone adaptation", key="mechanostat", title="Frost mechanostat: bone density adapts to loading",
     category="Integrative physiology", equations="drho = k (F (1 - s u)/rho - psi)", upgrade="disuse (bed rest, immobilisation) lowers the mechanical stimulus  [orthopaedics]",
     params={"k": (0.5, 2.0), "F": (1.0, 2.0), "psi": (1.0, 1.5), "u": (0.2, 0.6), "rho0": (1.0, 1.5), "dis": U},
     upgrade_param="dis", rhs=_mech, y0=lambda p: [p["rho0"]], T=lambda p: 10.0, obs=0, states=["bone_density"])  # fmt: skip
_reg("mechanostat", _low(0))


# Plant pathology -----------------------------------------------------------------------------------------------
_add("plant pathology", "Gompertz disease progress", key="gompertz_disease", title="Gompertz disease-progress curve with a partially resistant cultivar",
     category="Plant biology & photosynthesis", equations="dy = r (1 - s res) y (-ln y)", upgrade="partial (quantitative) resistance lowers the apparent infection rate  [plant pathology]",
     params={"r": (0.05, 0.2), "res": (0.3, 0.7), "y0": (0.001, 0.01), "resist": U},
     upgrade_param="resist", rhs=lambda t, y, p, s: np.array([p["r"] * (1 - s * p["res"]) * y[0] * (-math.log(max(y[0], 1e-300)))]), y0=lambda p: [p["y0"]], T=lambda p: 60.0, obs=0,
     exact=lambda p: math.exp(math.log(p["y0"]) * math.exp(-p["r"] * 60.0)), states=["disease_severity"])  # fmt: skip
_reg("gompertz_disease", _low(0))

_add("plant pathology", "Monomolecular soil-borne disease progress", key="monomolecular_disease", title="Monomolecular disease progress with inoculum reduction",
     category="Plant biology & photosynthesis", equations="dy = r (1 - s q) (1 - y)", upgrade="crop rotation / soil treatment reduces primary inoculum  [plant pathology]",
     params={"r": (0.01, 0.05), "q": (0.3, 0.8), "y0": (0.0, 0.01), "rot": U},
     upgrade_param="rot", rhs=lambda t, y, p, s: np.array([p["r"] * (1 - s * p["q"]) * (1 - y[0])]), y0=lambda p: [p["y0"]], T=lambda p: 60.0, obs=0,
     exact=lambda p: 1 - (1 - p["y0"]) * math.exp(-p["r"] * 60.0), states=["disease_incidence"])  # fmt: skip
_reg("monomolecular_disease", _low(0))


def _fung(t, y, p, s):
    F, d = y
    eff = s * p["emax"] * F / (F + p["ec50"])
    return np.array([-p["kd"] * F, p["r"] * (1 - eff) * d * (1 - d)])


_add("plant pathology", "Protectant fungicide decay", key="protectant_fungicide", title="Polycyclic epidemic under a decaying protectant fungicide",
     category="Plant biology & photosynthesis", equations="dF = -kd F; dy = r (1 - s Emax F/(F + EC50)) y (1 - y)",
     upgrade="protectant fungicide lowers the infection rate while its residue decays  [plant pathology]",
     params={"kd": (0.05, 0.15), "emax": (0.6, 0.95), "ec50": (0.5, 2.0), "F0": (2.0, 10.0), "r": (0.1, 0.3), "y0": (0.001, 0.01), "spray": U},
     upgrade_param="spray", rhs=_fung, y0=lambda p: [p["F0"], p["y0"]], T=lambda p: 40.0, obs=1,
     exact=lambda p: 1 / (1 + (1 / p["y0"] - 1) * math.exp(-p["r"] * 40.0)), states=["fungicide_residue", "disease_severity"])  # fmt: skip
_reg("protectant_fungicide", _low(1))


# Plant medicine ------------------------------------------------------------------------------------------------
def _be_A(p, s=0.0):
    k = p["CL"] * (1 - s * p["inh"]) / p["V"]
    return [[-p["ka"], 0, 0], [p["ka"] / p["V"], -k, 0], [0, 1, 0]]


_add("plant medicine", "Bioenhancer effect on phytochemical exposure", key="bioenhancer_pk", title="Oral phytochemical PK with a glucuronidation-inhibiting bioenhancer",
     category="PK/PD & PBPK", equations="dG = -ka G; dC = ka G/V - CL (1 - s inh)/V C; dAUC = C",
     upgrade="bioenhancer (piperine-type) inhibits glucuronidation and raises exposure  [plant medicine]",
     params={"ka": (0.5, 2.0), "CL": (20.0, 60.0), "V": (50.0, 150.0), "inh": (0.3, 0.7), "D": (100.0, 500.0), "enh": U},
     upgrade_param="enh", rhs=lambda t, y, p, s: np.array(_be_A(p, s)) @ y, y0=lambda p: [p["D"], 0.0, 0.0], T=lambda p: 12.0, obs=2,
     exact=lambda p: _lin(_be_A(p), [0, 0, 0], [p["D"], 0, 0], 12.0, 2), states=["gut", "plasma_conc", "AUC"])  # fmt: skip
_reg("bioenhancer_pk", _higher(2))


def _fp_A(p, s=0.0):
    fg = 1 - p["Eg"] * (1 - s * p["gi"])
    return [[-p["ka"], 0, 0], [p["ka"] * fg, -p["kh"], 0], [0, p["kh"] * (1 - p["Eh"]), -p["kel"]]]


_add("plant medicine", "First-pass metabolism of a phytochemical", key="phyto_first_pass", title="Gut-liver first pass of a phytochemical with gut inhibition",
     category="PK/PD & PBPK", equations="dG = -ka G; dPortal = ka Fg' G - kh Portal; dSys = kh (1 - Eh) Portal - kel Sys; Fg' = 1 - Eg (1 - s gi)",
     upgrade="co-constituent inhibits gut efflux / metabolism, raising the fraction escaping the gut wall  [plant medicine]",
     params={"ka": (0.5, 2.0), "Eg": (0.4, 0.8), "gi": (0.3, 0.7), "kh": (1.0, 3.0), "Eh": (0.3, 0.7), "kel": (0.1, 0.3), "D": (100.0, 500.0), "gut": U},
     upgrade_param="gut", rhs=lambda t, y, p, s: np.array(_fp_A(p, s)) @ y, y0=lambda p: [p["D"], 0.0, 0.0], T=lambda p: 8.0, obs=2,
     exact=lambda p: _lin(_fp_A(p), [0, 0, 0], [p["D"], 0, 0], 8.0, 2), states=["gut", "portal", "systemic"])  # fmt: skip
_reg("phyto_first_pass", _higher(2))

PACK_KEYS = [a.key for a in PACK]
