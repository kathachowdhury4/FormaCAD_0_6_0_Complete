"""Organ, tissue and process pack: established models for the concept catalogue 701-2700.

Same form as the other packs: base model at s = 0, one mechanism as the upgrade, an exact (matrix exponential or
closed form) or Radau reference for the base, and a property check (V6). Parameters are generic ranges in each
model's own units; nothing here is calibrated to a dataset.

  key                    concept area                      base -> upgrade
  actin_severing         Cytoskeleton                      monomer addition at fixed filament ends -> + cofilin severing (new ends)
  microtubule_di         Cytoskeleton                      dynamic instability (growth/shrink switching) -> + stabilising MAP (fewer catastrophes)
  crossbridge            Muscle / sarcomere                two-state cross-bridge cycling -> + calcium activation of attachment
  thrombin_feedback      Coagulation                       prothrombin activation and antithrombin -> + factor V/VIII positive feedback
  fibrinolysis_pai       Fibrinolysis                      plasmin generation and fibrin lysis -> + PAI-1 inhibition of plasmin
  hb_bohr                Blood oxygen transport            Hill haemoglobin saturation -> + Bohr shift of P50
  bone_rankl             Bone remodelling                  osteoclast-osteoblast coupling -> + RANKL inhibition
  mmp_timp               Extracellular matrix              collagen synthesis and MMP degradation -> + TIMP inhibition of MMP
  glucose_closed_loop    Metabolic control                 Bergman minimal model, basal insulin -> + proportional closed-loop insulin
  raas_ace               Renal / cardiovascular            renin-angiotensin-aldosterone feedback -> + ACE inhibition
  dialysis_urea          Kidney replacement therapy        urea generation and residual clearance -> + dialyser clearance
  gastric_emptying       Gastrointestinal                  stomach-intestine-absorption chain -> + food-delayed emptying
  enterohepatic_bile     Gut-liver axis                    bile-acid enterohepatic cycle -> + sequestrant faecal loss
  ammonia_scavenger      Liver / urea cycle                urea-cycle ammonia removal -> + nitrogen-scavenger drug
  muscle_fatigue         Skeletal muscle                   active / fatigued / resting motor units -> + training-enhanced recovery
  wound_phases           Wound healing                     inflammation -> fibroblasts -> collagen -> + impaired (diabetic) resolution
  rod_phototransduction  Retina                            rhodopsin -> PDE -> cGMP cascade -> + GCAP calcium feedback
  allee_growth           Population ecology                logistic growth -> + Allee effect
  holling_type2          Predator-prey                     linear (type I) predation -> + handling time (type II)
  stage_harvest          Stage-structured populations      juvenile-adult dynamics -> + adult harvest
  fedbatch               Biomanufacturing                  batch Monod culture -> + substrate feeding (fed-batch)
  lactate_overflow       Cell-culture metabolism           glucose-coupled lactate -> + overflow metabolism
  lumry_eyring           Protein stability                 reversible unfolding -> + irreversible aggregation
  duplex_melting         Nucleic-acid thermodynamics       duplex hybridisation -> + temperature-raised dissociation
  surfactant_film        Respiratory                       surfactant adsorption to the alveolar film -> + surfactant deficiency
  plasma_cell_memory     Vaccine response                  short-lived plasma cells -> + conversion to long-lived plasma cells
  mixture_tk             Toxicology                        saturable clearance of a chemical -> + competitive inhibition by a co-exposure
  aop_chain              Adverse outcome pathways          MIE -> key event -> adverse outcome -> + adaptive (Nrf2-type) response
  gompertz_logkill       Oncology                          Gompertz tumour growth -> + log-kill therapy
  polymer_release        Drug delivery                     first-order release from a matrix -> + polymer erosion
  ffl_incoherent         Gene-network motifs               direct activation -> + incoherent type-1 feed-forward loop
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


def _add(area: str, concept: str, **kw) -> BioArch:
    kw.setdefault("tol", 1e-5)
    kw.setdefault("n_ref", 4000)
    kw.setdefault("area", "A2")
    a = BioArch(**kw)
    PACK.append(a)
    SHOW_BY_KEY[a.key] = a
    META[a.key] = {"prize": f"Organ and process pack: {area}", "concept": concept}
    return a


def _higher(idx):
    def chk(rec, a, p, s, yu):
        yb = _base_end(a, p)
        return bool(yu[idx] >= yb[idx] * (1 - 1e-9) - 1e-9), {"base": float(yb[idx]), "upgraded": float(yu[idx])}

    return chk


def _lower_at(idx):
    return lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, idx)


def _register(key, chk):
    property_check(archetype=key)(chk)


U = (0.5, 1.0)  # upgrade-strength range used by every model


# Cytoskeleton ------------------------------------------------------------------------------------------------
def _actin(t, y, p, s):
    G, N = y
    return np.array([-p["kon"] * N * G + p["koff"] * N, s * p["ksev"] * (p["A0"] - G)])


_add("cytoskeleton", "Actin polymerisation and severing", key="actin_severing", title="Actin polymerisation with cofilin severing",
     category="Receptor / molecular biophysics", equations="dG = -kon N G + koff N; dN = s ksev F, F = A0 - G",
     upgrade="cofilin severing creates new barbed ends  [cytoskeleton]",
     params={"kon": (5.0, 15.0), "koff": (0.5, 1.5), "A0": (5.0, 20.0), "N0": (0.01, 0.05), "ksev": (0.01, 0.05), "sev": U},
     upgrade_param="sev", rhs=_actin, y0=lambda p: [p["A0"], p["N0"]], T=lambda p: 5.0, obs=0,
     exact=lambda p: p["koff"] / p["kon"] + (p["A0"] - p["koff"] / p["kon"]) * math.exp(-p["kon"] * p["N0"] * 5.0), states=["G_actin_uM", "filament_ends"])  # fmt: skip
_register("actin_severing", _lower_at(0))  # more ends -> faster monomer depletion


def _mt(t, y, p, s):
    g, h, L = y
    fc = p["fcat"] * (1 - s * p["m"])
    return np.array([-fc * g + p["fres"] * h, fc * g - p["fres"] * h, p["vg"] * g - p["vs"] * h])


def _mt_A(p):
    return [[-p["fcat"], p["fres"], 0], [p["fcat"], -p["fres"], 0], [p["vg"], -p["vs"], 0]]


_add("cytoskeleton", "Microtubule dynamic instability", key="microtubule_di", title="Microtubule dynamic instability with a stabilising MAP",
     category="Receptor / molecular biophysics", equations="dg = -fcat g + fres h; dh = fcat g - fres h; dL = vg g - vs h; fcat -> fcat (1 - s m)",
     upgrade="stabilising MAP lowers the catastrophe frequency  [cytoskeleton]",
     params={"fcat": (0.005, 0.02), "fres": (0.02, 0.06), "vg": (1.0, 2.0), "vs": (5.0, 15.0), "m": (0.3, 0.8), "map": U},
     upgrade_param="map", rhs=_mt, y0=lambda p: [1.0, 0.0, 1.0], T=lambda p: 300.0, obs=2, positive=False,
     exact=lambda p: _lin(_mt_A(p), [0, 0, 0], [1.0, 0.0, 1.0], 300.0, 2), states=["growing", "shrinking", "mean_length_um"])  # fmt: skip
_register("microtubule_di", _higher(2))


def _xb(t, y, p, s):
    f = p["f"] * (1 + s * p["ca"])
    return np.array([f * (1 - y[0]) - p["g"] * y[0]])


_add("muscle", "Cross-bridge cycling and force", key="crossbridge", title="Two-state cross-bridge model with calcium activation",
     category="Integrative physiology", equations="dA = f (1 + s ca) (1 - A) - g A  (force proportional to A)",
     upgrade="calcium-troponin activation raises the attachment rate  [sarcomere]",
     params={"f": (10.0, 40.0), "g": (20.0, 60.0), "ca": (0.5, 3.0), "act": U},
     upgrade_param="act", rhs=_xb, y0=lambda p: [0.0], T=lambda p: 0.05, obs=0,
     exact=lambda p: p["f"] / (p["f"] + p["g"]) * (1 - math.exp(-(p["f"] + p["g"]) * 0.05)), states=["attached_fraction"])  # fmt: skip
_register("crossbridge", _higher(0))


# Blood -------------------------------------------------------------------------------------------------------
def _thr(t, y, p, s):
    P, T, E = y
    act = p["k1"] * P + s * p["kfb"] * T * P
    return np.array([-act, act - p["kat"] * T, T])


def _thr_A(p):
    return [[-p["k1"], 0, 0], [p["k1"], -p["kat"], 0], [0, 1, 0]]


_add("blood", "Coagulation cascade and thrombin generation", key="thrombin_feedback", title="Thrombin generation with factor V/VIII feedback",
     category="Integrative physiology", equations="dP = -(k1 + s kfb T) P; dT = (k1 + s kfb T) P - kat T; dETP = T",
     upgrade="thrombin activates factors V and VIII (positive feedback)  [coagulation]",
     params={"k1": (0.01, 0.05), "kfb": (0.05, 0.2), "kat": (0.2, 0.6), "P0": (1.0, 1.4), "fb": U},
     upgrade_param="fb", rhs=_thr, y0=lambda p: [p["P0"], 0.0, 0.0], T=lambda p: 20.0, obs=2,
     exact=lambda p: _lin(_thr_A(p), [0, 0, 0], [p["P0"], 0.0, 0.0], 20.0, 2), states=["prothrombin", "thrombin", "ETP"])  # fmt: skip
_register("thrombin_feedback", _higher(2))


def _fib(t, y, p, s):
    plg, pls, fib = y
    return np.array([-p["ka"] * plg, p["ka"] * plg - (p["kd"] + s * p["kpai"]) * pls, -p["kf"] * pls * fib])


_add("blood", "Fibrinolysis", key="fibrinolysis_pai", title="Fibrinolysis with PAI-1 inhibition of plasmin",
     category="Integrative physiology", equations="dPlg = -ka Plg; dPls = ka Plg - (kd + s kpai) Pls; dFib = -kf Pls Fib",
     upgrade="PAI-1 / antiplasmin inhibition of plasmin  [fibrinolysis]",
     params={"ka": (0.05, 0.2), "kd": (0.05, 0.2), "kpai": (0.2, 1.0), "kf": (0.5, 2.0), "plg0": (1.0, 2.0), "pai": U},
     upgrade_param="pai", rhs=_fib, y0=lambda p: [p["plg0"], 0.0, 1.0], T=lambda p: 30.0, obs=2, states=["plasminogen", "plasmin", "fibrin"])  # fmt: skip
_register("fibrinolysis_pai", _higher(2))


def _hill(p, s):
    p50 = p["P50"] * (1 + s * p["bohr"])
    return p["PO2"] ** p["n"] / (p50 ** p["n"] + p["PO2"] ** p["n"])


_add("blood", "Haemoglobin oxygen affinity and the Bohr effect", key="hb_bohr", title="Capillary haemoglobin loading with the Bohr shift",
     category="Receptor / molecular biophysics", equations="dS = k (PO2^n/(P50'^n + PO2^n) - S); P50' = P50 (1 + s bohr)",
     upgrade="acidosis / CO2 raises P50 (Bohr effect)  [oxygen transport]",
     params={"k": (2.0, 6.0), "PO2": (30.0, 100.0), "P50": (24.0, 30.0), "n": (2.5, 2.9), "bohr": (0.1, 0.3), "S0": (0.5, 0.7), "acid": U},
     upgrade_param="acid", rhs=lambda t, y, p, s: np.array([p["k"] * (_hill(p, s) - y[0])]), y0=lambda p: [p["S0"]], T=lambda p: 1.0, obs=0,
     exact=lambda p: _hill(p, 0.0) + (p["S0"] - _hill(p, 0.0)) * math.exp(-p["k"]), states=["saturation"])  # fmt: skip
_register("hb_bohr", _lower_at(0))


# Bone and matrix ---------------------------------------------------------------------------------------------
def _bone(t, y, p, s):
    C, B, z = y
    return np.array([p["aC"] * (1 - s * p["d"]) - p["bC"] * C, p["kB"] * C - p["bB"] * B, p["kf"] * B - p["kr"] * C])


def _bone_A(p):
    return [[-p["bC"], 0, 0], [p["kB"], -p["bB"], 0], [-p["kr"], p["kf"], 0]]


_add("bone", "Bone remodelling unit", key="bone_rankl", title="Osteoclast-osteoblast coupling with RANKL inhibition",
     category="Integrative physiology", equations="dC = aC (1 - s d) - bC C; dB = kB C - bB B; dz = kf B - kr C",
     upgrade="RANKL inhibition (denosumab-type) lowers osteoclast formation in resorption-dominant (osteoporotic) remodelling  [bone]",
     params={"aC": (0.5, 1.5), "bC": (0.2, 0.5), "kB": (0.05, 0.1), "bB": (0.2, 0.4), "kf": (0.5, 1.0), "kr": (0.8, 1.2), "d": (0.2, 0.7), "rankl": U},
     upgrade_param="rankl", rhs=_bone, y0=lambda p: [1.0, 1.0, 100.0], T=lambda p: 60.0, obs=2, positive=False,
     exact=lambda p: _lin(_bone_A(p), [p["aC"], 0, 0], [1.0, 1.0, 100.0], 60.0, 2), states=["osteoclasts", "osteoblasts", "bone_mass"])  # fmt: skip
_register("bone_rankl", _higher(2))


def _mmp(t, y, p, s):
    M, Col = y
    return np.array([p["kM"] - p["dM"] * M - s * p["kt"] * M, p["kc"] - p["kd"] * M * Col])


_add("matrix", "Matrix metalloproteinase and TIMP balance", key="mmp_timp", title="Collagen turnover with MMP and TIMP",
     category="Integrative physiology", equations="dM = kM - dM M - s kt M; dCol = kc - kd M Col",
     upgrade="TIMP binding inactivates MMP  [extracellular matrix]",
     params={"kM": (0.5, 1.5), "dM": (0.2, 0.6), "kt": (0.5, 2.0), "kc": (0.5, 1.5), "kd": (0.05, 0.2), "Col0": (5.0, 10.0), "timp": U},
     upgrade_param="timp", rhs=_mmp, y0=lambda p: [p["kM"] / p["dM"], p["Col0"]], T=lambda p: 40.0, obs=1, states=["MMP", "collagen"])  # fmt: skip
_register("mmp_timp", _higher(1))


# Metabolic and renal control ---------------------------------------------------------------------------------
def _gcl(t, y, p, s):
    G, X, I = y
    u = p["ub"] + s * p["kp"] * max(G - p["Gt"], 0.0)
    return np.array(
        [-(p["SG"] + X) * G + p["SG"] * p["Gb"] + p["Ra"], -p["p2"] * X + p["p3"] * (I - p["Ib"]), -p["n"] * I + u]
    )


_add("metabolic control", "Closed-loop insulin delivery", key="glucose_closed_loop", title="Bergman minimal model with proportional closed-loop insulin",
     category="Insulin / glucose & metabolic signaling", equations="dG = -(SG + X) G + SG Gb + Ra; dX = -p2 X + p3 (I - Ib); dI = -n I + ub + s kp max(G - Gt, 0)",
     upgrade="proportional insulin feedback on glucose (artificial-pancreas controller)  [metabolic control]",
     params={"SG": (0.01, 0.03), "Gb": (90.0, 110.0), "Ra": (1.0, 3.0), "p2": (0.02, 0.05), "p3": (1e-5, 3e-5), "Ib": (8.0, 12.0), "n": (0.1, 0.2),
             "ub": (0.8, 2.4), "kp": (0.02, 0.08), "Gt": (110.0, 120.0), "G0": (180.0, 250.0), "ctl": U},
     upgrade_param="ctl", rhs=_gcl, y0=lambda p: [p["G0"], 0.0, p["ub"] / p["n"]], T=lambda p: 180.0, obs=0, positive=False,
     states=["glucose_mg_dL", "insulin_action", "insulin_uU_mL"])  # fmt: skip
_register("glucose_closed_loop", _lower_at(0))


def _raas(t, y, p, s):
    R, A, Al = y
    return np.array(
        [
            p["kr"] / (1 + A / p["Ka"]) - p["dr"] * R,
            p["ka"] * (1 - s * p["ace"]) * R - p["da"] * A,
            p["kal"] * A - p["dal"] * Al,
        ]
    )


_add("renal and cardiovascular", "Renin-angiotensin-aldosterone system", key="raas_ace", title="Renin-angiotensin-aldosterone feedback with ACE inhibition",
     category="Integrative physiology", equations="dR = kr/(1 + A/Ka) - dr R; dA = ka (1 - s ace) R - da A; dAl = kal A - dal Al",
     upgrade="ACE inhibition lowers angiotensin II formation  [renal pharmacology]",
     params={"kr": (1.0, 3.0), "Ka": (0.5, 2.0), "dr": (0.3, 0.8), "ka": (1.0, 3.0), "da": (1.0, 3.0), "kal": (0.5, 1.5), "dal": (0.3, 1.0), "ace": (0.3, 0.9), "inh": U},
     upgrade_param="inh", rhs=_raas, y0=lambda p: [1.0, 1.0, 1.0], T=lambda p: 24.0, obs=1, states=["renin", "angiotensin_II", "aldosterone"])  # fmt: skip
_register("raas_ace", _lower_at(1))


def _dial(t, y, p, s):
    return np.array([(p["G"] - (p["Kr"] + s * p["Kd"]) * y[0]) / p["V"]])


def _dial_exact(p):
    k = p["Kr"] / p["V"]
    css = p["G"] / p["Kr"]
    return css + (p["C0"] - css) * math.exp(-k * 4.0)


_add("kidney replacement", "Dialysis solute clearance", key="dialysis_urea", title="Single-pool urea kinetics with haemodialysis",
     category="PK/PD & PBPK", equations="V dC = G - (Kr + s Kd) C", upgrade="dialyser urea clearance  [kidney replacement therapy]",
     params={"G": (5.0, 10.0), "Kr": (0.5, 3.0), "Kd": (10.0, 15.0), "V": (30.0, 45.0), "C0": (0.8, 1.5), "hd": U},
     upgrade_param="hd", rhs=_dial, y0=lambda p: [p["C0"]], T=lambda p: 4.0, obs=0, exact=_dial_exact, states=["urea_g_L"])  # fmt: skip
_register("dialysis_urea", _lower_at(0))


# Gastrointestinal and liver ----------------------------------------------------------------------------------
def _ge(t, y, p, s):
    S, I, A = y
    ke = p["ke"] * (1 - s * p["food"])
    return np.array([-ke * S, ke * S - p["ka"] * I, p["ka"] * I])


_add("gastrointestinal", "Gastric emptying and absorption", key="gastric_emptying", title="Stomach-intestine absorption chain with food-delayed emptying",
     category="PK/PD & PBPK", equations="dS = -ke' S; dI = ke' S - ka I; dAbs = ka I; ke' = ke (1 - s food)",
     upgrade="a meal slows gastric emptying  [gastrointestinal]",
     params={"ke": (1.0, 3.0), "ka": (0.5, 2.0), "food": (0.3, 0.8), "D": (50.0, 200.0), "fed": U},
     upgrade_param="fed", rhs=_ge, y0=lambda p: [p["D"], 0.0, 0.0], T=lambda p: 2.0, obs=2,
     exact=lambda p: _lin([[-p["ke"], 0, 0], [p["ke"], -p["ka"], 0], [0, p["ka"], 0]], [0, 0, 0], [p["D"], 0, 0], 2.0, 2), states=["stomach", "intestine", "absorbed"])  # fmt: skip
_register("gastric_emptying", _lower_at(2))


def _bile(t, y, p, s):
    L, G = y
    return np.array([p["ksyn"] - p["ks"] * L + p["kr"] * G, p["ks"] * L - (p["kr"] + p["kf"] + s * p["seq"]) * G])


_add("gut-liver axis", "Bile-acid enterohepatic circulation", key="enterohepatic_bile", title="Bile-acid enterohepatic cycle with a sequestrant",
     category="Kinetic metabolic models", equations="dL = ksyn - ks L + kr G; dG = ks L - (kr + kf + s seq) G",
     upgrade="bile-acid sequestrant raises faecal loss  [gut-liver axis]",
     params={"ksyn": (0.2, 0.5), "ks": (2.0, 6.0), "kr": (2.0, 6.0), "kf": (0.05, 0.15), "seq": (0.2, 0.6), "L0": (2.0, 4.0), "bas": U},
     upgrade_param="bas", rhs=_bile, y0=lambda p: [p["L0"], 0.0], T=lambda p: 24.0, obs=0,
     exact=lambda p: _lin([[-p["ks"], p["kr"]], [p["ks"], -(p["kr"] + p["kf"])]], [p["ksyn"], 0], [p["L0"], 0.0], 24.0, 0), states=["liver_pool", "gut_pool"])  # fmt: skip
_register("enterohepatic_bile", _lower_at(0))


def _nh3(t, y, p, s):
    return np.array([p["prod"] - p["Vm"] * y[0] / (p["Km"] + y[0]) - s * p["ksc"] * y[0]])


_add("liver", "Hepatic ammonia detoxification", key="ammonia_scavenger", title="Urea-cycle ammonia removal with a nitrogen scavenger",
     category="Kinetic metabolic models", equations="dNH3 = prod - Vm NH3/(Km + NH3) - s ksc NH3",
     upgrade="nitrogen-scavenger drug (phenylbutyrate-type) adds a clearance route  [urea cycle]",
     params={"prod": (5.0, 9.0), "Vm": (10.0, 15.0), "Km": (50.0, 150.0), "ksc": (0.02, 0.08), "N0": (80.0, 200.0), "scav": U},
     upgrade_param="scav", rhs=_nh3, y0=lambda p: [p["N0"]], T=lambda p: 24.0, obs=0, states=["ammonia_umol_L"])  # fmt: skip
_register("ammonia_scavenger", _lower_at(0))


# Muscle, skin, retina ----------------------------------------------------------------------------------------
def _fat(t, y, p, s):
    MA, MF = y
    R = p["R"] * (1 + s * p["tr"])
    return np.array([p["kC"] * (1 - MA - MF) - p["F"] * MA, p["F"] * MA - R * MF])


_add("skeletal muscle", "Muscle fatigue accumulation", key="muscle_fatigue", title="Three-compartment motor-unit fatigue with training",
     category="Integrative physiology", equations="dMA = kC MR - F MA; dMF = F MA - R' MF; MR = 1 - MA - MF; R' = R (1 + s tr)",
     upgrade="training raises the recovery rate of fatigued units  [exercise physiology]",
     params={"kC": (0.5, 2.0), "F": (0.01, 0.05), "R": (0.002, 0.01), "tr": (0.5, 2.0), "train": U},
     upgrade_param="train", rhs=_fat, y0=lambda p: [0.0, 0.0], T=lambda p: 120.0, obs=1,
     exact=lambda p: _lin([[-p["kC"] - p["F"], -p["kC"]], [p["F"], -p["R"]]], [p["kC"], 0], [0.0, 0.0], 120.0, 1), states=["active", "fatigued"])  # fmt: skip


@property_check(archetype="muscle_fatigue")
def _fat_check(rec, a, p, s, yu):
    ok = min(yu) >= -1e-9 and yu[0] + yu[1] <= 1 + 1e-9
    return bool(ok), {"active": float(yu[0]), "fatigued": float(yu[1])}


def _wound(t, y, p, s):
    I, F, C = y
    return np.array([-p["kI"] * (1 - s * p["imp"]) * I, p["kF"] * I - p["dF"] * F, p["kc"] * F - p["dc"] * C])


_add("wound healing", "Wound healing phases", key="wound_phases", title="Inflammation-proliferation-remodelling cascade with impaired resolution",
     category="Integrative physiology", equations="dI = -kI (1 - s imp) I; dF = kF I - dF F; dCol = kc F - dc Col",
     upgrade="impaired resolution of inflammation (diabetic / chronic wound)  [wound biology]",
     params={"kI": (0.2, 0.5), "imp": (0.3, 0.8), "kF": (0.5, 1.0), "dF": (0.1, 0.3), "kc": (0.2, 0.5), "dc": (0.01, 0.05), "chronic": U},
     upgrade_param="chronic", rhs=_wound, y0=lambda p: [1.0, 0.0, 0.0], T=lambda p: 21.0, obs=0,
     exact=lambda p: math.exp(-p["kI"] * 21.0), states=["inflammation", "fibroblasts", "collagen"])  # fmt: skip
_register("wound_phases", _higher(0))


def _rod(t, y, p, s):
    R, P, G = y
    Gd = p["alpha"] / p["beta"]
    alpha = p["alpha"] * (1 + s * p["gc"] * max(Gd - G, 0.0) / Gd)
    return np.array([-p["kR"] * R, p["kP"] * R - p["dP"] * P, alpha - (p["beta"] + P) * G])


_add("retina", "Rod phototransduction", key="rod_phototransduction", title="Rod phototransduction cascade with GCAP calcium feedback",
     category="Other cell signaling (GPCR, cAMP, PI3K/Akt, mTOR, kinases)", equations="dR* = -kR R*; dPDE = kP R* - dP PDE; dcGMP = alpha' - (beta + PDE) cGMP",
     upgrade="calcium-dependent guanylate-cyclase activation (GCAP) speeds recovery  [retina]",
     params={"kR": (2.0, 5.0), "kP": (5.0, 20.0), "dP": (2.0, 5.0), "alpha": (5.0, 10.0), "beta": (1.0, 2.0), "gc": (2.0, 6.0), "R0": (0.5, 1.0), "gcap": U},
     upgrade_param="gcap", rhs=_rod, y0=lambda p: [p["R0"], 0.0, p["alpha"] / p["beta"]], T=lambda p: 1.5, obs=2, states=["R_star", "PDE", "cGMP"])  # fmt: skip
_register("rod_phototransduction", _higher(2))


# Populations -------------------------------------------------------------------------------------------------
def _logi(r, K, N0, T):
    return K / (1 + (K / N0 - 1) * math.exp(-r * T))


_add("population ecology", "Allee-effect population dynamics", key="allee_growth", title="Logistic growth with an Allee effect",
     category="Population ecology & microbiome", equations="dN = r N (1 - N/K) (1 - s A/(N + A))", upgrade="mate-finding Allee effect  [population ecology]",
     params={"r": (0.3, 0.8), "K": (500.0, 1000.0), "A": (10.0, 50.0), "N0": (20.0, 80.0), "allee": U},
     upgrade_param="allee", rhs=lambda t, y, p, s: np.array([p["r"] * y[0] * (1 - y[0] / p["K"]) * (1 - s * p["A"] / (y[0] + p["A"]))]),
     y0=lambda p: [p["N0"]], T=lambda p: 15.0, obs=0, exact=lambda p: _logi(p["r"], p["K"], p["N0"], 15.0), states=["N"])  # fmt: skip
_register("allee_growth", _lower_at(0))


def _hol(t, y, p, s):
    N = y[0]
    return np.array([p["r"] * N * (1 - N / p["K"]) - p["a"] * N * p["P"] / (1 + s * p["a"] * p["h"] * N)])


def _hol_exact(p):
    r2 = p["r"] - p["a"] * p["P"]
    return _logi(r2, p["K"] * r2 / p["r"], p["N0"], 20.0)


_add("population ecology", "Predator functional response", key="holling_type2", title="Prey under predation: type I to type II functional response",
     category="Population ecology & microbiome", equations="dN = r N (1 - N/K) - a N P/(1 + s a h N)", upgrade="predator handling time saturates predation (Holling type II)  [ecology]",
     params={"r": (1.0, 2.0), "K": (100.0, 200.0), "a": (0.01, 0.05), "P": (5.0, 10.0), "h": (0.5, 2.0), "N0": (10.0, 30.0), "hand": U},
     upgrade_param="hand", rhs=_hol, y0=lambda p: [p["N0"]], T=lambda p: 20.0, obs=0, exact=_hol_exact, states=["prey"])  # fmt: skip
_register("holling_type2", _higher(0))


def _stage(t, y, p, s):
    J, Ad = y
    return np.array([p["b"] * Ad - (p["m"] + p["dj"]) * J, p["m"] * J - (p["da"] + s * p["hv"]) * Ad])


_add("population ecology", "Stage-structured population dynamics", key="stage_harvest", title="Juvenile-adult population with adult harvest",
     category="Population ecology & microbiome", equations="dJ = b A - (m + dj) J; dA = m J - (da + s hv) A", upgrade="harvest of adults  [conservation biology]",
     params={"b": (0.5, 1.5), "m": (0.1, 0.3), "dj": (0.05, 0.2), "da": (0.05, 0.2), "hv": (0.05, 0.3), "harv": U},
     upgrade_param="harv", rhs=_stage, y0=lambda p: [10.0, 10.0], T=lambda p: 20.0, obs=1,
     exact=lambda p: _lin([[-(p["m"] + p["dj"]), p["b"]], [p["m"], -p["da"]]], [0, 0], [10.0, 10.0], 20.0, 1), states=["juveniles", "adults"])  # fmt: skip
_register("stage_harvest", _lower_at(1))


# Biomanufacturing --------------------------------------------------------------------------------------------
def _fb(t, y, p, s):
    XV, S, V = y
    mu = p["mumax"] * max(S, 0.0) / (p["Ks"] + max(S, 0.0))
    F = s * p["F0"]
    return np.array([mu * XV, -mu * XV / (p["Y"] * V) + F / V * (p["Sf"] - S), F])


_add("biomanufacturing", "Fed-batch nutrient control", key="fedbatch", title="Monod culture: batch to fed-batch",
     category="Bioprocess & fermentation", equations="d(XV) = mu XV; dS = -mu X/Y + F/V (Sf - S); dV = F; mu = mumax S/(Ks + S); F = s F0",
     upgrade="substrate feeding (fed-batch)  [bioprocess]",
     params={"mumax": (0.3, 0.6), "Ks": (0.1, 0.5), "Y": (0.4, 0.6), "Sf": (200.0, 400.0), "F0": (0.02, 0.05), "S0": (5.0, 10.0), "X0": (0.1, 0.3), "feed": U},
     upgrade_param="feed", rhs=_fb, y0=lambda p: [p["X0"], p["S0"], 1.0], T=lambda p: 24.0, obs=0, n_ref=8000, tol=1e-4, states=["biomass_total", "substrate", "volume"])  # fmt: skip
_register("fedbatch", _higher(0))


def _lac(t, y, p, s):
    G, L, X = y
    q = p["qG"] * G / (p["KG"] + G)
    return np.array([-q * X, (p["yl"] + s * p["ov"] * G / (G + p["Kov"])) * q * X, p["mu"] * X])


_add("biomanufacturing", "Lactate accumulation in cell culture", key="lactate_overflow", title="Glucose uptake and lactate with overflow metabolism",
     category="Bioprocess & fermentation", equations="dG = -q X; dL = (yl + s ov G/(G + Kov)) q X; dX = mu X; q = qG G/(KG + G)",
     upgrade="overflow (Warburg-type) metabolism at high glucose  [cell-culture metabolism]",
     params={"qG": (0.1, 0.3), "KG": (0.5, 2.0), "yl": (0.5, 1.0), "ov": (0.3, 0.8), "Kov": (5.0, 15.0), "mu": (0.02, 0.04), "G0": (20.0, 40.0), "ovf": U},
     upgrade_param="ovf", rhs=_lac, y0=lambda p: [p["G0"], 0.0, 1.0], T=lambda p: 48.0, obs=1, states=["glucose", "lactate", "cells"])  # fmt: skip
_register("lactate_overflow", _higher(1))


# Molecular energetics ----------------------------------------------------------------------------------------
def _le_A(p, s=0.0):
    return [[-p["ku"], p["kf"]], [p["ku"], -p["kf"] - s * p["ka"]]]


_add("protein stability", "Thermal denaturation and aggregation", key="lumry_eyring", title="Lumry-Eyring unfolding with irreversible aggregation",
     category="Receptor / molecular biophysics", equations="dN = -ku N + kf U; dU = ku N - kf U - s ka U", upgrade="irreversible aggregation of the unfolded state  [formulation stability]",
     params={"ku": (0.05, 0.2), "kf": (0.5, 2.0), "ka": (0.05, 0.3), "agg": U},
     upgrade_param="agg", rhs=lambda t, y, p, s: np.array(_le_A(p, s)) @ y, y0=lambda p: [1.0, 0.0], T=lambda p: 30.0, obs=0,
     exact=lambda p: _lin(_le_A(p), [0, 0], [1.0, 0.0], 30.0, 0), states=["native", "unfolded"])  # fmt: skip
_register("lumry_eyring", _lower_at(0))


def _dup(t, y, p, s):
    D = y[0]
    S = p["C0"] - D
    return np.array([p["kon"] * S * S - p["koff"] * (1 + s * p["q"]) * D])


_add("nucleic-acid thermodynamics", "Hybridisation and melting", key="duplex_melting", title="Duplex hybridisation with temperature-raised dissociation",
     category="Receptor / molecular biophysics", equations="dD = kon (C0 - D)^2 - koff (1 + s q) D", upgrade="heating raises the dissociation rate (towards Tm)  [nucleic-acid energetics]",
     params={"kon": (0.5, 2.0), "koff": (0.05, 0.2), "q": (1.0, 5.0), "C0": (1.0, 2.0), "heat": U},
     upgrade_param="heat", rhs=_dup, y0=lambda p: [0.0], T=lambda p: 20.0, obs=0, states=["duplex"])  # fmt: skip
_register("duplex_melting", _lower_at(0))


def _surf(t, y, p, s):
    C = p["C"] * (1 - s * p["def"])
    return np.array([p["ka"] * C * (p["Gm"] - y[0]) - p["kd"] * y[0]])


def _surf_exact(p):
    k = p["ka"] * p["C"] + p["kd"]
    return p["ka"] * p["C"] * p["Gm"] / k * (1 - math.exp(-k * 10.0))


_add("respiratory", "Surfactant adsorption dynamics", key="surfactant_film", title="Alveolar surfactant adsorption with surfactant deficiency",
     category="Integrative physiology", equations="dGamma = ka C' (Gm - Gamma) - kd Gamma; C' = C (1 - s def)",
     upgrade="surfactant deficiency (prematurity / injury)  [respiratory]",
     params={"ka": (0.1, 0.5), "C": (0.5, 2.0), "Gm": (2.0, 4.0), "kd": (0.05, 0.2), "def": (0.3, 0.8), "rds": U},
     upgrade_param="rds", rhs=_surf, y0=lambda p: [0.0], T=lambda p: 10.0, obs=0, exact=_surf_exact, states=["surface_conc"])  # fmt: skip
_register("surfactant_film", _lower_at(0))


def _pc(t, y, p, s):
    Ps, Pl, A = y
    return np.array(
        [-(p["ds"] + s * p["kc"]) * Ps, -p["dl"] * Pl + s * p["kc"] * Ps, p["pa"] * (Ps + Pl) - p["dA"] * A]
    )


def _pc_A(p):
    return [[-p["ds"], 0, 0], [0, -p["dl"], 0], [p["pa"], p["pa"], -p["dA"]]]


_add("vaccine response", "Antibody persistence and waning immunity", key="plasma_cell_memory", title="Antibody kinetics with long-lived plasma cells",
     category="Immunology & host-pathogen", equations="dPs = -(ds + s kc) Ps; dPl = -dl Pl + s kc Ps; dAb = pa (Ps + Pl) - dA Ab",
     upgrade="short-lived plasma cells convert to long-lived plasma cells  [vaccine immunology]",
     params={"ds": (0.1, 0.3), "dl": (0.0005, 0.002), "kc": (0.01, 0.05), "pa": (1.0, 3.0), "dA": (0.02, 0.05), "P0": (1.0, 2.0), "lls": U},
     upgrade_param="lls", rhs=_pc, y0=lambda p: [p["P0"], 0.0, 0.0], T=lambda p: 365.0, obs=2,
     exact=lambda p: _lin(_pc_A(p), [0, 0, 0], [p["P0"], 0.0, 0.0], 365.0, 2), states=["short_lived_PC", "long_lived_PC", "antibody"])  # fmt: skip
_register("plasma_cell_memory", _higher(2))


# Toxicology --------------------------------------------------------------------------------------------------
def _mix(t, y, p, s):
    C1, C2 = y
    return np.array([-p["Vm"] * C1 / (p["Km"] * (1 + s * C2 / p["Ki"]) + C1), -p["k2"] * C2])


_add("toxicology", "Chemical mixture toxicokinetics", key="mixture_tk", title="Saturable clearance with competitive inhibition by a co-exposure",
     category="PK/PD & PBPK", equations="dC1 = -Vm C1/(Km (1 + s C2/Ki) + C1); dC2 = -k2 C2", upgrade="co-exposure competes for the metabolising enzyme  [mixture toxicology]",
     params={"Vm": (1.0, 3.0), "Km": (1.0, 5.0), "Ki": (0.5, 2.0), "k2": (0.05, 0.2), "C10": (5.0, 10.0), "C20": (2.0, 5.0), "mix": U},
     upgrade_param="mix", rhs=_mix, y0=lambda p: [p["C10"], p["C20"]], T=lambda p: 6.0, obs=0, states=["chemical_1", "chemical_2"])  # fmt: skip
_register("mixture_tk", _higher(0))


def _aop(t, y, p, s):
    K1, K2, AO = y
    return np.array([p["k1"] * p["E"] - p["d1"] * (1 + s * p["a"]) * K1, p["k2"] * K1 - p["d2"] * K2, p["k3"] * K2])


_add("toxicology", "Adverse outcome pathway", key="aop_chain", title="Adverse outcome pathway with an adaptive stress response",
     category="Kinetic metabolic models", equations="dKE1 = k1 E - d1 (1 + s a) KE1; dKE2 = k2 KE1 - d2 KE2; dAO = k3 KE2",
     upgrade="adaptive (Nrf2-type) response clears the first key event  [adverse outcome pathways]",
     params={"k1": (0.5, 1.0), "E": (1.0, 5.0), "d1": (0.2, 0.5), "a": (0.5, 2.0), "k2": (0.2, 0.5), "d2": (0.1, 0.3), "k3": (0.05, 0.1), "adapt": U},
     upgrade_param="adapt", rhs=_aop, y0=lambda p: [0.0, 0.0, 0.0], T=lambda p: 48.0, obs=2,
     exact=lambda p: _lin([[-p["d1"], 0, 0], [p["k2"], -p["d2"], 0], [0, p["k3"], 0]], [p["k1"] * p["E"], 0, 0], [0, 0, 0], 48.0, 2), states=["KE1", "KE2", "adverse_outcome"])  # fmt: skip
_register("aop_chain", _lower_at(2))


# Oncology and delivery ---------------------------------------------------------------------------------------
def _gz(t, y, p, s):
    N = max(y[0], 1e-12)
    return np.array([p["a"] * N * math.log(p["K"] / N) - s * p["kd"] * N])


_add("oncology", "Tumour growth control", key="gompertz_logkill", title="Gompertz tumour growth with log-kill therapy",
     category="Tumor growth & oncology", equations="dN = a N ln(K/N) - s kd N", upgrade="log-kill chemotherapy (Norton-Simon)  [oncology]",
     params={"a": (0.05, 0.15), "K": (1000.0, 2000.0), "kd": (0.05, 0.2), "N0": (10.0, 50.0), "chemo": U},
     upgrade_param="chemo", rhs=_gz, y0=lambda p: [p["N0"]], T=lambda p: 30.0, obs=0,
     exact=lambda p: p["K"] * math.exp(math.log(p["N0"] / p["K"]) * math.exp(-p["a"] * 30.0)), states=["tumour_volume"])  # fmt: skip
_register("gompertz_logkill", _lower_at(0))


def _rel(t, y, p, s):
    return np.array([-p["kr"] * (1 + s * p["e"] * t) * y[0]])


_add("drug delivery", "Drug release from polymer matrices", key="polymer_release", title="First-order matrix release with polymer erosion",
     category="PK/PD & PBPK", equations="dM = -kr (1 + s e t) M  (released = M0 - M)", upgrade="polymer erosion accelerates release over time  [controlled release]",
     params={"kr": (0.02, 0.1), "e": (0.02, 0.1), "M0": (50.0, 100.0), "ero": U},
     upgrade_param="ero", rhs=_rel, y0=lambda p: [p["M0"]], T=lambda p: 48.0, obs=0,
     exact=lambda p: p["M0"] * math.exp(-p["kr"] * 48.0), states=["drug_in_matrix"])  # fmt: skip
_register("polymer_release", _lower_at(0))  # less drug left in the matrix = more released


# Gene-network motif --------------------------------------------------------------------------------------------
def _ffl(t, y, p, s):
    Y, Z = y
    X = p["X"]
    return np.array([p["by"] * X - p["ay"] * Y, p["bz"] * X / (1 + s * (Y / p["Ky"]) ** p["n"]) - p["az"] * Z])


_add("gene-network motifs", "Incoherent feed-forward loop", key="ffl_incoherent", title="Feed-forward regulation: direct activation to incoherent type-1 FFL",
     category="Gene regulatory networks (logical / kinetic)", equations="dY = by X - ay Y; dZ = bz X/(1 + s (Y/Ky)^n) - az Z",
     upgrade="the intermediate Y represses the target Z (incoherent type-1 feed-forward loop: pulse and adaptation)  [network motifs]",
     params={"X": (1.0, 2.0), "by": (0.5, 1.0), "ay": (0.2, 0.5), "bz": (1.0, 2.0), "az": (0.5, 1.0), "Ky": (0.5, 1.5), "n": (2.0, 3.0), "ffl": U},
     upgrade_param="ffl", rhs=_ffl, y0=lambda p: [0.0, 0.0], T=lambda p: 20.0, obs=1,
     exact=lambda p: _lin([[-p["ay"], 0], [0, -p["az"]]], [p["by"] * p["X"], p["bz"] * p["X"]], [0.0, 0.0], 20.0, 1), states=["Y", "Z"])  # fmt: skip
_register("ffl_incoherent", _lower_at(1))

PACK_KEYS = [a.key for a in PACK]
