"""Specialty pack: established models for clinical, veterinary, agricultural and basic-science specialties.

Same form as the other packs: base model at s = 0, the specialty mechanism as the upgrade, an exact or Radau
reference for the base and a property check (V6). Parameter ranges are generic, in each model's own units.

  key                     specialty                 base -> upgrade
  pk_paediatric           Paediatrics               allometric clearance -> + maturation of clearance (Anderson-Holford)
  neonatal_bilirubin      Paediatrics / neonatology bilirubin production and conjugation -> + phototherapy
  lh_surge                Gynaecology               estradiol negative feedback -> + positive feedback (LH surge)
  fetal_growth            Obstetrics / embryology   Gompertz fetal growth -> + placental insufficiency
  segmentation_clock      Embryology                Hes/Her delayed autorepression -> + Notch coupling of two cells
  thyroid_hpt             Endocrinology             TSH-T4 feedback -> + deiodinase T4 -> T3 conversion
  erythropoiesis_epo      Medicine (haematology)    red-cell production and senescence -> + EPO feedback
  ckd_progression         Medicine (nephrology)     linear nephron loss -> + hyperfiltration injury
  radiopharmaceutical     Nuclear medicine          physical decay + biological clearance -> + tumour uptake (dose)
  tmdd                    Pharmacology              linear antibody PK -> + target binding and internalisation
  fracture_healing        Orthopaedics              cartilage callus formation -> + mechanically driven ossification
  lung_mechanics          Chest medicine            single-compartment lung -> + bronchoconstriction (asthma)
  antivegf_eye            Ophthalmology             intravitreal drug decay -> + VEGF binding and neutralisation
  vet_withdrawal          Veterinary medicine       one-compartment residue depletion -> + deep tissue compartment
  crop_nitrogen           Agriculture               light-limited crop growth -> + nitrogen and water limitation
  pest_resistance         Agriculture               pest growth under pesticide -> + evolution of resistance
  fruit_ripening          Horticulture              system-1 ethylene -> + autocatalytic system-2 ethylene
  plant_epidemic          Plant pathology           Vanderplank epidemic -> + latent period and fungicide
  herb_drug_induction     Plant medicine            drug PK -> + CYP induction by a herbal product (St John's wort)
  breeding_response       Plant genetics            breeder's equation -> + loss of genetic variance (Bulmer effect)
  phage_therapy           Bacteriology              bacterial growth -> + lytic phage predation
  germinal_center         Immunobiology             plasma-cell antibody production -> + affinity maturation
  tissue_viscoelastic     Biophysics / orthopaedics elastic tissue creep -> + viscous relaxation (standard linear solid)
  glycolytic_oscillation  Biochemistry              substrate supply and consumption -> + PFK product activation (Sel'kov)
  food_chain              Ecology                   two-level consumer-resource -> + top predator (Hastings-Powell)
  hawk_dove               Evolutionary biology      neutral replicator -> + hawk-dove payoffs (evolutionary game)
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


def _add(prize: str, concept: str, **kw) -> BioArch:
    kw.setdefault("tol", 1e-5)
    kw.setdefault("n_ref", 4000)
    a = BioArch(**kw)
    PACK.append(a)
    SHOW_BY_KEY[a.key] = a
    META[a.key] = {"prize": prize, "concept": concept}
    return a


def _higher(idx):
    def chk(rec, a, p, s, yu):
        yb = _base_end(a, p)
        return bool(yu[idx] >= yb[idx] * (1 - 1e-9) - 1e-9), {"base": float(yb[idx]), "upgraded": float(yu[idx])}

    return chk


def _nonneg(rec, a, p, s, yu):
    return bool(min(yu) >= -1e-9), {"min_state": float(min(yu))}


# Paediatrics ---------------------------------------------------------------------------------------------------
def _ped(t, y, p, s):
    cl = p["CLad"] * (p["WT"] / 70.0) ** 0.75
    mat = p["PMA"] ** p["hill"] / (p["TM50"] ** p["hill"] + p["PMA"] ** p["hill"])
    cl = cl * (1 - s + s * mat)
    return np.array([-cl / (p["Vad"] * p["WT"] / 70.0) * y[0]])


def _ped_exact(p):
    k = p["CLad"] * (p["WT"] / 70.0) ** 0.75 / (p["Vad"] * p["WT"] / 70.0)
    return p["dose"] / (p["Vad"] * p["WT"] / 70.0) * math.exp(-k * 24.0)


_add("Specialty: paediatrics", "Size and maturation of drug clearance in children", key="pk_paediatric", title="Paediatric PK: allometry and clearance maturation",
     category="PK/PD & PBPK", equations="CL = CLadult (WT/70)^0.75 [(1 - s) + s PMA^h/(TM50^h + PMA^h)]; V = Vadult WT/70; dC = -CL/V C",
     upgrade="maturation of clearance with post-menstrual age (Anderson and Holford)  [paediatrics]", area="A1",
     params={"CLad": (5.0, 20.0), "Vad": (20.0, 60.0), "WT": (3.0, 30.0), "PMA": (36.0, 300.0), "TM50": (45.0, 60.0), "hill": (2.5, 4.0), "dose": (10.0, 100.0), "mat": (0.5, 1.0)},
     upgrade_param="mat", rhs=_ped, y0=lambda p: [p["dose"] / (p["Vad"] * p["WT"] / 70.0)], T=lambda p: 24.0, obs=0, exact=_ped_exact, states=["C"])  # fmt: skip
property_check(archetype="pk_paediatric")(_higher(0))  # immature clearance -> higher concentration


def _bili(t, y, p, s):
    return np.array([p["prod"] - p["kconj"] * y[0] - s * p["kphoto"] * p["irr"] * y[0]])


_add("Specialty: paediatrics (neonatology)", "Neonatal jaundice and phototherapy", key="neonatal_bilirubin", title="Neonatal unconjugated bilirubin with phototherapy",
     category="Integrative physiology", equations="dB = production - kconj B - s kphoto irradiance B",
     upgrade="phototherapy photo-isomerisation of bilirubin  [neonatology]", area="A2",
     params={"prod": (5.0, 15.0), "kconj": (0.02, 0.06), "kphoto": (0.005, 0.02), "irr": (10.0, 40.0), "B0": (150.0, 300.0), "photo": (0.5, 1.0)},
     upgrade_param="photo", rhs=_bili, y0=lambda p: [p["B0"]], T=lambda p: 48.0, obs=0,
     exact=lambda p: p["prod"] / p["kconj"] + (p["B0"] - p["prod"] / p["kconj"]) * math.exp(-p["kconj"] * 48.0), states=["bilirubin_umol_L"])  # fmt: skip
property_check(archetype="neonatal_bilirubin")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# Gynaecology ---------------------------------------------------------------------------------------------------
def _lh(t, y, p, s):
    E, L = y
    pos = s * p["kpos"] * E ** p["n"] / (p["Ep"] ** p["n"] + E ** p["n"])
    return np.array([p["kE"] * (1 + p["growth"] * t) - p["dE"] * E, p["kL"] / (1 + E / p["Ki"]) + pos - p["dL"] * L])


_add("Specialty: gynaecology", "Ovulatory LH surge", key="lh_surge", title="Estradiol feedback on LH: negative feedback and the pre-ovulatory surge",
     category="Insulin / glucose & metabolic signaling", equations="dE = kE (1 + g t) - dE E; dL = kL/(1 + E/Ki) + s kpos E^n/(Ep^n + E^n) - dL L",
     upgrade="switch to estradiol positive feedback at high estradiol (LH surge)  [gynaecology]", area="A2",
     params={"kE": (0.5, 1.0), "growth": (0.05, 0.15), "dE": (0.2, 0.5), "kL": (1.0, 3.0), "Ki": (1.0, 3.0), "kpos": (10.0, 30.0), "Ep": (4.0, 8.0), "n": (6.0, 10.0),
             "dL": (0.5, 1.5), "surge": (0.5, 1.0)},
     upgrade_param="surge", rhs=_lh, y0=lambda p: [1.0, 1.0], T=lambda p: 14.0, obs=1, n_ref=6000, states=["estradiol", "LH"])  # fmt: skip
property_check(archetype="lh_surge")(_higher(1))


# Obstetrics / embryology ---------------------------------------------------------------------------------------
def _fetal(t, y, p, s):
    W = max(y[0], 1e-12)
    return np.array([p["a"] * W * math.log(p["K"] * (1 - s * p["pi"]) / W)])


_add("Specialty: obstetrics / embryology", "Fetal growth and placental insufficiency", key="fetal_growth", title="Gompertz fetal growth with placental insufficiency",
     category="Developmental / spatial patterning", equations="dW = a W ln(K (1 - s pi)/W)",
     upgrade="placental insufficiency lowers the growth ceiling (growth restriction)  [obstetrics]", area="A2",
     params={"a": (0.02, 0.05), "K": (3000.0, 4000.0), "W0": (50.0, 150.0), "pi": (0.1, 0.4), "pl": (0.5, 1.0)},
     upgrade_param="pl", rhs=_fetal, y0=lambda p: [p["W0"]], T=lambda p: 140.0, obs=0,
     exact=lambda p: p["K"] * math.exp(math.log(p["W0"] / p["K"]) * math.exp(-p["a"] * 140.0)), states=["fetal_weight_g"])  # fmt: skip
property_check(archetype="fetal_growth")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# Embryology: segmentation clock --------------------------------------------------------------------------------
NST = 6  # delay chain stages per cell


def _clock_cell(m, chain, p, other_m, s):
    P = chain[-1]
    rep = 1 / (1 + (P / p["P0"]) ** p["n"])
    out = [
        p["km"] * rep - p["dm"] * m + s * p["c"] * (other_m - m)
    ]  # diffusive (Notch-Delta) coupling of the oscillators
    k = NST / p["delay"]
    prev = m
    for x in chain:
        out.append(k * (prev - x))
        prev = x
    return out


def _clock(t, y, p, s):
    a, b = y[: NST + 1], y[NST + 1 :]
    return np.array(_clock_cell(a[0], a[1:], p, b[0], s) + _clock_cell(b[0], b[1:], p, a[0], s))


_add("Specialty: embryology", "Somite segmentation clock", key="segmentation_clock", title="Two-cell Hes/Her segmentation clock with Notch coupling",
     category="Developmental / spatial patterning", equations="dm = km/(1 + (P/P0)^n) - dm m + s c (m_other - m); delayed protein P through an n-stage chain (delay tau)",
     upgrade="Notch-Delta coupling synchronises neighbouring oscillators  [embryology]", area="A2",
     params={"km": (1.0, 3.0), "dm": (0.2, 0.4), "P0": (1.0, 3.0), "n": (2.0, 4.0), "delay": (8.0, 12.0), "c": (0.1, 0.3), "phase": (0.5, 2.0), "coup": (0.5, 1.0)},
     upgrade_param="coup", rhs=_clock, y0=lambda p: [0.0] * (NST + 1) + [p["phase"]] * (NST + 1), T=lambda p: 200.0, obs=0,
     states=[f"cellA_{i}" for i in range(NST + 1)] + [f"cellB_{i}" for i in range(NST + 1)])  # fmt: skip


@property_check(archetype="segmentation_clock")
def _clock_check(rec, a, p, s, yu):
    from scipy.integrate import solve_ivp

    def desync(sv):
        r = solve_ivp(
            lambda t, y: a.rhs(t, y, p, sv),
            (0, 400.0),
            np.asarray(a.y0(p), float),
            t_eval=np.linspace(300, 400, 400),
            method="LSODA",
            rtol=1e-8,
            atol=1e-10,
        )
        return float(np.mean(np.abs(r.y[0] - r.y[NST + 1])))

    d0, d1 = desync(0.0), desync(s)
    return d1 <= d0 + 1e-6 and min(yu) >= -1e-9, {"desync_base": d0, "desync_coupled": d1}


# Endocrinology: thyroid ----------------------------------------------------------------------------------------
def _thy(t, y, p, s):
    TSH, T4, T3 = y
    return np.array(
        [
            p["kT"] / (1 + (T4 + p["w3"] * T3) / p["Kf"]) - p["dT"] * TSH,
            p["kt4"] * TSH - p["d4"] * T4 - s * p["kdeio"] * T4,
            s * p["kdeio"] * T4 - p["d3"] * T3,
        ]
    )


_add("Specialty: endocrinology", "Hypothalamic-pituitary-thyroid axis", key="thyroid_hpt", title="TSH-thyroid hormone feedback with peripheral deiodination",
     category="Insulin / glucose & metabolic signaling", equations="dTSH = kT/(1 + (T4 + w3 T3)/Kf) - dT TSH; dT4 = kt4 TSH - d4 T4 - s kdeio T4; dT3 = s kdeio T4 - d3 T3",
     upgrade="deiodinase conversion of T4 to the active hormone T3  [endocrinology]", area="A2",
     params={"kT": (1.0, 3.0), "Kf": (5.0, 15.0), "w3": (2.0, 4.0), "dT": (0.5, 1.5), "kt4": (2.0, 5.0), "d4": (0.1, 0.3), "kdeio": (0.05, 0.2), "d3": (0.5, 1.0), "deio": (0.5, 1.0)},
     upgrade_param="deio", rhs=_thy, y0=lambda p: [1.0, 5.0, 0.0], T=lambda p: 40.0, obs=1, states=["TSH", "T4", "T3"])  # fmt: skip
property_check(archetype="thyroid_hpt")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 1))


# Medicine: haematology -----------------------------------------------------------------------------------------
def _epo(t, y, p, s):
    R, E = y
    return np.array(
        [
            p["kR"] * (1 + s * p["gain"] * E / (p["Ke"] + E)) - R / p["life"],
            p["kE"] / (1 + (R / p["Rref"]) ** p["n"]) - p["dE"] * E,
        ]
    )


_add("Specialty: medicine (haematology)", "Erythropoiesis and erythropoietin feedback", key="erythropoiesis_epo", title="Red-cell mass under EPO feedback",
     category="Integrative physiology", equations="dR = kR (1 + s gain EPO/(Ke + EPO)) - R/lifespan; dEPO = kE/(1 + (R/Rref)^n) - dE EPO",
     upgrade="EPO-stimulated erythropoiesis (anaemia correction)  [haematology]", area="A2",
     params={"kR": (0.5, 1.5), "gain": (1.0, 3.0), "Ke": (0.5, 2.0), "life": (100.0, 120.0), "kE": (1.0, 3.0), "Rref": (80.0, 120.0), "n": (2.0, 4.0), "dE": (0.5, 1.5),
             "R0": (30.0, 60.0), "epo": (0.5, 1.0)},
     upgrade_param="epo", rhs=_epo, y0=lambda p: [p["R0"], 0.0], T=lambda p: 60.0, obs=0,
     exact=lambda p: p["kR"] * p["life"] + (p["R0"] - p["kR"] * p["life"]) * math.exp(-60.0 / p["life"]), states=["red_cell_mass", "EPO"])  # fmt: skip
property_check(archetype="erythropoiesis_epo")(_higher(0))


# Medicine: nephrology ------------------------------------------------------------------------------------------
_add("Specialty: medicine (nephrology)", "Chronic kidney disease progression", key="ckd_progression", title="Nephron loss with hyperfiltration injury",
     category="Integrative physiology", equations="dN = -k0 - s kh N (Nref/N - 1)+ (remaining nephrons hyperfilter and are injured faster)",
     upgrade="hyperfiltration-driven injury of remaining nephrons (Brenner hypothesis)  [nephrology]", area="A2",
     params={"k0": (0.5, 2.0), "kh": (0.01, 0.05), "Nref": (100.0, 100.0), "N0": (50.0, 90.0), "hyper": (0.5, 1.0)},
     upgrade_param="hyper", rhs=lambda t, y, p, s: np.array([-p["k0"] - s * p["kh"] * max(y[0], 0) * max(p["Nref"] / max(y[0], 1e-9) - 1, 0)]),
     y0=lambda p: [p["N0"]], T=lambda p: 10.0, obs=0, exact=lambda p: p["N0"] - p["k0"] * 10.0, states=["functioning_nephrons_pct"])  # fmt: skip
property_check(archetype="ckd_progression")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# Nuclear medicine ----------------------------------------------------------------------------------------------
def _rad(t, y, p, s):
    lam = math.log(2) / p["thalf"]
    B, Tu, D = y
    up = s * p["ku"] * B
    return np.array([-(lam + p["kb"]) * B - up + s * p["kr"] * Tu, up - (lam + s * p["kr"]) * Tu, p["S"] * Tu])


_add("Specialty: nuclear medicine", "Radiopharmaceutical biokinetics and dosimetry", key="radiopharmaceutical", title="Radionuclide therapy: decay, clearance, tumour uptake and absorbed dose",
     category="PK/PD & PBPK", equations="dA_blood = -(lam + kb) A - s ku A + s kr A_t; dA_t = s ku A - (lam + s kr) A_t; dDose = S A_t (MIRD S-value)",
     upgrade="tumour uptake and retention; cumulated activity gives the absorbed dose  [nuclear medicine]", area="A2",
     params={"thalf": (60.0, 200.0), "kb": (0.01, 0.05), "ku": (0.005, 0.02), "kr": (0.002, 0.01), "S": (0.001, 0.01), "A0": (1.0, 10.0), "upt": (0.5, 1.0)},
     upgrade_param="upt", rhs=_rad, y0=lambda p: [p["A0"], 0.0, 0.0], T=lambda p: 336.0, obs=0,
     exact=lambda p: p["A0"] * math.exp(-(math.log(2) / p["thalf"] + p["kb"]) * 336.0), states=["blood_activity", "tumour_activity", "tumour_dose"])  # fmt: skip


@property_check(archetype="radiopharmaceutical")
def _rad_check(rec, a, p, s, yu):
    yb = _base_end(a, p)
    return bool(yu[2] >= yb[2] - 1e-12 and min(yu) >= -1e-12), {
        "tumour_dose": float(yu[2]),
        "tumour_dose_base": float(yb[2]),
    }


# Pharmacology: TMDD --------------------------------------------------------------------------------------------
def _tmdd(t, y, p, s):
    C, R, RC = y
    bind = s * (p["kon"] * C * R - p["koff"] * RC)
    return np.array([-p["kel"] * C - bind, p["ksyn"] - p["kdeg"] * R - bind, bind - p["kint"] * RC])


_add("Specialty: pharmacology", "Target-mediated drug disposition", key="tmdd", title="Monoclonal antibody with target-mediated disposition",
     category="PK/PD & PBPK", equations="dC = -kel C - s (kon C R - koff RC); dR = ksyn - kdeg R - s (...); dRC = s (kon C R - koff RC) - kint RC",
     upgrade="target binding and internalisation (non-linear clearance at low dose)  [TMDD]", area="A2",
     params={"kel": (0.005, 0.02), "kon": (0.1, 1.0), "koff": (0.01, 0.1), "ksyn": (0.5, 2.0), "kdeg": (0.05, 0.2), "kint": (0.02, 0.2), "C0": (5.0, 50.0), "tmdd": (0.5, 1.0)},
     upgrade_param="tmdd", rhs=_tmdd, y0=lambda p: [p["C0"], p["ksyn"] / p["kdeg"], 0.0], T=lambda p: 200.0, obs=0,
     nsteps=lambda p: int(200.0 * (p["kon"] * (p["C0"] + p["ksyn"] / p["kdeg"]) + p["koff"]) * 1.5), exact=lambda p: p["C0"] * math.exp(-p["kel"] * 200.0),
     states=["drug", "target", "complex"])  # fmt: skip
property_check(archetype="tmdd")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# Orthopaedics: fracture healing --------------------------------------------------------------------------------
def _frac(t, y, p, s):
    Cart, Bone = y
    oss = (p["ko"] + s * p["kmech"] * p["strain"]) * Cart
    return np.array([p["kc"] * (1 - Cart - Bone) - oss, oss])


_add("Specialty: orthopaedics", "Fracture healing", key="fracture_healing", title="Callus cartilage formation and ossification",
     category="Integrative physiology", equations="dCart = kc (1 - Cart - Bone) - (ko + s kmech strain) Cart; dBone = (ko + s kmech strain) Cart",
     upgrade="mechanical stimulation (weight bearing) accelerates endochondral ossification  [orthopaedics]", area="A2",
     params={"kc": (0.05, 0.2), "ko": (0.01, 0.05), "kmech": (0.02, 0.1), "strain": (0.2, 1.0), "mech": (0.5, 1.0)},
     upgrade_param="mech", rhs=_frac, y0=lambda p: [0.0, 0.0], T=lambda p: 60.0, obs=1,
     exact=lambda p: _lin([[-(p["kc"] + p["ko"]), -p["kc"]], [p["ko"], 0]], [p["kc"], 0], [0, 0], 60.0, 1), states=["cartilage_fraction", "bone_fraction"])  # fmt: skip


@property_check(archetype="fracture_healing")
def _frac_check(rec, a, p, s, yu):
    ok, info = _higher(1)(rec, a, p, s, yu)
    return ok and 0 <= yu[0] + yu[1] <= 1 + 1e-9, info


# Chest medicine ------------------------------------------------------------------------------------------------
def _lung(t, y, p, s):
    V, B = y
    R = p["R0"] * (1 + s * p["bc"] * B)
    Pmus = p["Pm"] * max(math.sin(2 * math.pi * t / p["Tb"]), 0.0)
    return np.array([(Pmus - V / p["C"]) / R, -p["kB"] * B])


_add("Specialty: chest medicine", "Respiratory mechanics and bronchoconstriction", key="lung_mechanics", title="Single-compartment lung with bronchoconstriction",
     category="Integrative physiology", equations="R dV/dt = Pmus(t) - V/C; R = R0 (1 + s bc B); dB = -kB B (bronchoconstrictor stimulus decays, e.g. after a bronchodilator)",
     upgrade="airway-resistance increase from bronchoconstriction (asthma / COPD exacerbation)  [chest medicine]", area="A2",
     params={"R0": (1.5, 3.0), "C": (0.08, 0.15), "Pm": (5.0, 10.0), "Tb": (3.0, 5.0), "bc": (1.0, 4.0), "kB": (0.01, 0.05), "B0": (0.5, 1.0), "bronch": (0.5, 1.0)},
     upgrade_param="bronch", rhs=_lung, y0=lambda p: [0.0, p["B0"]], T=lambda p: 30.0, obs=0, n_ref=8000, tol=2e-4,  # kinked (half-sine) muscle pressure
     states=["lung_volume_L", "bronchoconstrictor"])  # fmt: skip


@property_check(archetype="lung_mechanics")
def _lung_check(rec, a, p, s, yu):
    from scipy.integrate import solve_ivp

    def tidal(sv):
        r = solve_ivp(
            lambda t, y: a.rhs(t, y, p, sv),
            (0, a.T(p)),
            np.asarray(a.y0(p), float),
            t_eval=np.linspace(0.5 * a.T(p), a.T(p), 2000),
            method="LSODA",
            rtol=1e-8,
            atol=1e-10,
            max_step=0.05,
        )
        return float(r.y[0].max() - r.y[0].min())

    tb, tu = tidal(0.0), tidal(s)
    return tu <= tb + 1e-6, {"tidal_volume_base": tb, "tidal_volume_constricted": tu}


# Ophthalmology -------------------------------------------------------------------------------------------------
def _vegf(t, y, p, s):
    D, V, Cx = y
    bind = s * p["kon"] * D * V
    return np.array([-p["kd"] * D - bind, p["kv"] - p["dv"] * V - bind, bind - p["kcx"] * Cx])


_add("Specialty: ophthalmology", "Intravitreal anti-VEGF therapy (neovascular AMD)", key="antivegf_eye", title="Intravitreal anti-VEGF drug neutralising free VEGF",
     category="PK/PD & PBPK", equations="dD = -kd D - s kon D V; dVEGF = kv - dv VEGF - s kon D V; dComplex = s kon D V - kcx Complex",
     upgrade="binding and neutralisation of free VEGF by the drug  [ophthalmology]", area="A2",
     params={"kd": (0.05, 0.12), "kon": (0.5, 2.0), "kv": (0.5, 2.0), "dv": (0.5, 1.5), "kcx": (0.05, 0.12), "D0": (50.0, 200.0), "neut": (0.5, 1.0)},
     upgrade_param="neut", rhs=_vegf, y0=lambda p: [p["D0"], p["kv"] / p["dv"], 0.0], T=lambda p: 30.0, obs=1,
     nsteps=lambda p: int(30.0 * p["kon"] * p["D0"] * 1.5), exact=lambda p: p["kv"] / p["dv"], states=["drug", "free_VEGF", "complex"])  # fmt: skip
property_check(archetype="antivegf_eye")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 1))


# Veterinary medicine -------------------------------------------------------------------------------------------
def _vet(t, y, p, s):
    C, Dp = y
    return np.array([-p["k"] * C - s * p["k12"] * C + s * p["k21"] * Dp, s * p["k12"] * C - s * p["k21"] * Dp])


_add("Specialty: veterinary medicine", "Drug residue depletion and withdrawal times", key="vet_withdrawal", title="Tissue residue depletion with a deep compartment",
     category="PK/PD & PBPK", equations="dC = -k C - s k12 C + s k21 D; dD = s k12 C - s k21 D (withdrawal time: C below the maximum residue limit)",
     upgrade="slow deep-tissue compartment lengthens the terminal phase and the withdrawal time  [veterinary]", area="A2",
     params={"k": (0.1, 0.4), "k12": (0.05, 0.2), "k21": (0.005, 0.02), "C0": (10.0, 100.0), "deep": (0.5, 1.0)},
     upgrade_param="deep", rhs=_vet, y0=lambda p: [p["C0"], 0.0], T=lambda p: 30.0, obs=0, exact=lambda p: p["C0"] * math.exp(-p["k"] * 30.0), states=["tissue_residue", "deep_compartment"])  # fmt: skip


@property_check(archetype="vet_withdrawal")
def _vet_check(rec, a, p, s, yu):
    yb = _base_end(
        a, p
    )  # elimination is only from the central tissue, so total residue is never lower with a deep pool
    return bool(yu[0] + yu[1] >= yb[0] + yb[1] - 1e-9 and min(yu) >= -1e-12), {
        "total_residue_base": float(yb.sum()),
        "total_residue_deep": float(yu.sum()),
    }


# Agriculture ---------------------------------------------------------------------------------------------------
def _crop(t, y, p, s):
    Bm, N = y
    fN = N / (p["KN"] + N)
    lim = (1 - s) + s * fN * p["water"]
    g = p["rue"] * p["par"] * (1 - math.exp(-p["kext"] * p["sla"] * Bm)) * lim
    return np.array([g, -s * p["nup"] * g])


_add("Specialty: agriculture", "Crop growth under nitrogen and water limitation", key="crop_nitrogen", title="Radiation-use crop growth with nitrogen and water stress",
     category="Plant biology & photosynthesis", equations="dB = RUE PAR (1 - exp(-k SLA B)) [(1 - s) + s N/(KN + N) water]; dN = -s n_up dB",
     upgrade="nitrogen and water limitation of radiation-use efficiency  [agriculture]", area="A2",
     params={"rue": (2.0, 3.5), "par": (8.0, 12.0), "kext": (0.5, 0.7), "sla": (0.002, 0.004), "KN": (20.0, 60.0), "N0": (50.0, 200.0), "nup": (0.01, 0.02),
             "water": (0.5, 1.0), "B0": (10.0, 30.0), "stress": (0.5, 1.0)},
     upgrade_param="stress", rhs=_crop, y0=lambda p: [p["B0"], p["N0"]], T=lambda p: 100.0, obs=0, states=["biomass_g_m2", "soil_N_kg_ha"])  # fmt: skip
property_check(archetype="crop_nitrogen")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


def _pest(t, y, p, s):
    S, R = y
    tot = S + R
    g = 1 - tot / p["K"]
    return np.array(
        [p["r"] * S * g - p["kill"] * S - s * p["mu"] * S, p["r"] * (1 - p["cost"]) * R * g + s * p["mu"] * S]
    )


_add("Specialty: agriculture", "Pesticide resistance evolution", key="pest_resistance", title="Insect pest population under pesticide with resistance",
     category="Antimicrobial resistance & evolution", equations="dS = r S (1 - N/K) - kill S - s mu S; dR = r (1 - cost) R (1 - N/K) + s mu S",
     upgrade="mutation to pesticide resistance with a fitness cost  [agriculture]", area="A5",
     params={"r": (0.1, 0.3), "K": (1e4, 1e5), "kill": (0.3, 0.6), "mu": (1e-4, 1e-3), "cost": (0.05, 0.2), "S0": (1e3, 5e3), "R0": (0.0, 0.0), "res": (0.5, 1.0)},
     upgrade_param="res", rhs=_pest, y0=lambda p: [p["S0"], 0.0], T=lambda p: 120.0, obs=1, positive=True, states=["susceptible", "resistant"])  # fmt: skip
property_check(archetype="pest_resistance")(_higher(1))


# Horticulture --------------------------------------------------------------------------------------------------
def _ripe(t, y, p, s):
    Et, A = y
    return np.array([p["e1"] + s * p["e2"] * Et**2 / (p["Ke"] ** 2 + Et**2) - p["dEt"] * Et, p["kA"] * Et * (1 - A)])


_add("Specialty: horticulture", "Climacteric fruit ripening", key="fruit_ripening", title="Ethylene and ripening: system 1 and autocatalytic system 2",
     category="Plant biology & photosynthesis", equations="dEth = e1 + s e2 Eth^2/(Ke^2 + Eth^2) - d Eth; dRipeness = kA Eth (1 - Ripeness)",
     upgrade="autocatalytic system-2 ethylene (climacteric burst)  [horticulture]", area="A2",
     params={"e1": (0.01, 0.05), "e2": (1.0, 3.0), "Ke": (0.5, 1.5), "dEt": (0.2, 0.5), "kA": (0.05, 0.2), "auto": (0.5, 1.0)},
     upgrade_param="auto", rhs=_ripe, y0=lambda p: [0.1, 0.0], T=lambda p: 30.0, obs=1, states=["ethylene", "ripeness"])  # fmt: skip
property_check(archetype="fruit_ripening")(_higher(1))


# Plant pathology -----------------------------------------------------------------------------------------------
def _epi_plant(t, y, p, s):
    L, I = y
    H = max(1 - L - I, 0.0)
    inf = p["rc"] * I * H * (1 - s * p["fung"])
    lat = s * p["lat"]
    return np.array([lat * inf - L / p["p"], (1 - lat) * inf + L / p["p"]])  # L stays 0 when s = 0 (no latent class)


def _vp_exact(p):
    return 1 / (1 + (1 / p["I0"] - 1) * math.exp(-p["rc"] * 60.0))


_add("Specialty: plant pathology", "Crop disease epidemics", key="plant_epidemic", title="Vanderplank plant-disease epidemic with latent period and fungicide",
     category="Population ecology & microbiome", equations="infection = rc I H (1 - s fungicide); a fraction s lat enters a latent class (period p) before becoming infectious",
     upgrade="latent period and fungicide protection slow the epidemic  [plant pathology]", area="A2",
     params={"rc": (0.1, 0.3), "I0": (0.001, 0.01), "fung": (0.3, 0.7), "lat": (0.5, 1.0), "p": (5.0, 10.0), "path": (0.5, 1.0)},
     upgrade_param="path", rhs=_epi_plant, y0=lambda p: [0.0, p["I0"]], T=lambda p: 60.0, obs=1, exact=_vp_exact, states=["latent", "infectious"])  # fmt: skip
property_check(archetype="plant_epidemic")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 1))


# Plant medicine ------------------------------------------------------------------------------------------------
def _herb(t, y, p, s):
    C, E, H = y
    return np.array(
        [
            p["dose_rate"] * (1 + math.sin(2 * math.pi * t / 24.0)) - p["k0"] * E * C,
            p["kenz"] * (1 + s * p["Emax"] * H / (p["EC50"] + H)) - p["kenz"] * E,
            p["kin"] - p["kh"] * H,
        ]
    )


def _herb_exact(p):
    T = 240.0
    k = p["k0"]  # E stays 1 without induction
    w = 2 * math.pi / 24.0
    A, B = p["dose_rate"], p["dose_rate"]
    # dC = A + B sin(w t) - k C, C(0) = 0
    part = A / k + B * (k * math.sin(w * T) - w * math.cos(w * T)) / (k * k + w * w)
    c0 = A / k + B * (-w) / (k * k + w * w)
    return part - c0 * math.exp(-k * T)


_add("Specialty: plant medicine (phytopharmacology)", "Herb-drug interaction by enzyme induction", key="herb_drug_induction", title="St John's wort-type CYP induction lowering drug exposure",
     category="PK/PD & PBPK", equations="dC = input(t) - k0 E C; dE = kenz (1 + s Emax H/(EC50 + H)) - kenz E; dH = kin - kh H (herbal inducer)",
     upgrade="induction of the clearing enzyme by a herbal constituent (hyperforin / PXR)  [plant medicine]", area="A2",
     params={"dose_rate": (1.0, 5.0), "k0": (0.1, 0.3), "kenz": (0.01, 0.03), "Emax": (1.0, 3.0), "EC50": (0.5, 2.0), "kin": (0.5, 2.0), "kh": (0.05, 0.2), "ind": (0.5, 1.0)},
     upgrade_param="ind", rhs=_herb, y0=lambda p: [0.0, 1.0, 0.0], T=lambda p: 240.0, obs=0, exact=_herb_exact, states=["drug", "enzyme_rel", "herbal_inducer"])  # fmt: skip
property_check(archetype="herb_drug_induction")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# Plant genetics ------------------------------------------------------------------------------------------------
def _breed(t, y, p, s):
    z, VA = y
    Vp = VA + p["VE"]
    return np.array([VA / Vp * p["i"] * math.sqrt(Vp), -s * p["kb"] * VA * VA / Vp])


_add("Specialty: plant genetics", "Response to selection in plant breeding", key="breeding_response", title="Breeder's equation with loss of additive variance",
     category="Antimicrobial resistance & evolution", equations="dz/dgen = h^2 i sigma_P (h^2 = VA/VP); dVA/dgen = -s kb VA^2/VP (Bulmer effect)",
     upgrade="selection-induced reduction of additive genetic variance (Bulmer effect)  [plant genetics]", area="A5",
     params={"VA": (10.0, 50.0), "VE": (20.0, 80.0), "i": (1.0, 2.0), "kb": (0.2, 0.6), "z0": (100.0, 100.0), "bul": (0.5, 1.0)},
     upgrade_param="bul", rhs=_breed, y0=lambda p: [p["z0"], p["VA"]], T=lambda p: 15.0, obs=0,
     exact=lambda p: p["z0"] + p["VA"] / math.sqrt(p["VA"] + p["VE"]) * p["i"] * 15.0, states=["trait_mean", "additive_variance"])  # fmt: skip
property_check(archetype="breeding_response")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# Bacteriology --------------------------------------------------------------------------------------------------
def _phage(t, y, p, s):
    B, P = y
    inf = s * p["adsorb"] * B * P
    return np.array([p["r"] * B * (1 - B / p["K"]) - inf, p["burst"] * inf - p["dP"] * P])


_add("Specialty: bacteriology", "Phage therapy", key="phage_therapy", title="Bacteria under lytic bacteriophage predation",
     category="Population ecology & microbiome", equations="dB = r B (1 - B/K) - s phi B P; dP = beta s phi B P - dP P",
     upgrade="lytic phage adsorption and burst  [bacteriology]", area="A2",
     params={"r": (0.5, 1.0), "K": (1e8, 1e9), "adsorb": (1e-9, 1e-8), "burst": (20.0, 100.0), "dP": (0.05, 0.2), "B0": (1e5, 1e6), "P0": (1e6, 1e7), "phage": (0.5, 1.0)},
     upgrade_param="phage", rhs=_phage, y0=lambda p: [p["B0"], p["P0"]], T=lambda p: 24.0, obs=0,
     exact=lambda p: p["K"] / (1 + (p["K"] / p["B0"] - 1) * math.exp(-p["r"] * 24.0)), abs_floor=1.0, states=["bacteria", "phage"])  # fmt: skip
property_check(archetype="phage_therapy")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# Immunobiology -------------------------------------------------------------------------------------------------
def _gc(t, y, p, s):
    Pc, Ab, Af = y
    return np.array(
        [p["kp"] - p["dp"] * Pc, p["ka"] * Pc * (1 + s * p["boost"] * Af) - p["dab"] * Ab, s * p["kaff"] * (1 - Af)]
    )


_add("Specialty: immunobiology", "Germinal-centre affinity maturation and antibody production", key="germinal_center", title="Antibody production with affinity maturation",
     category="Immunology & host-pathogen", equations="dPC = kp - dp PC; dAb = ka PC (1 + s boost Aff) - dAb Ab; dAff = s kaff (1 - Aff)",
     upgrade="affinity maturation increases the effective antibody output  [immunobiology]", area="A2",
     params={"kp": (1.0, 5.0), "dp": (0.1, 0.3), "ka": (1.0, 3.0), "dab": (0.03, 0.06), "boost": (1.0, 3.0), "kaff": (0.05, 0.15), "gc": (0.5, 1.0)},
     upgrade_param="gc", rhs=_gc, y0=lambda p: [0.0, 0.0, 0.0], T=lambda p: 60.0, obs=1,
     exact=lambda p: _lin([[-p["dp"], 0], [p["ka"], -p["dab"]]], [p["kp"], 0], [0, 0], 60.0, 1), states=["plasma_cells", "antibody", "affinity"])  # fmt: skip
property_check(archetype="germinal_center")(_higher(1))


# Biophysics: viscoelastic tissue -------------------------------------------------------------------------------
def _sls(t, y, p, s):
    e1 = y[0]  # strain of the Maxwell arm
    return np.array([s * (p["sigma"] - p["E1"] * e1) / p["eta"]])


_add("Specialty: biophysics / orthopaedics", "Viscoelastic tissue mechanics", key="tissue_viscoelastic", title="Creep of soft tissue or cartilage (standard linear solid)",
     category="Integrative physiology", equations="strain = sigma/E0 + e1; deta: eta de1/dt = s (sigma - E1 e1) (Kelvin-Voigt creep arm)",
     upgrade="viscous creep under constant load  [biomechanics]", area="A2",
     params={"sigma": (0.1, 1.0), "E0": (1.0, 5.0), "E1": (0.5, 2.0), "eta": (5.0, 20.0), "visc": (0.5, 1.0)},
     upgrade_param="visc", rhs=_sls, y0=lambda p: [0.0], T=lambda p: 5 * p["eta"] / p["E1"], obs=0, exact=lambda p: 0.0, abs_floor=1e-9, states=["creep_strain"])  # fmt: skip


@property_check(archetype="tissue_viscoelastic")
def _sls_check(rec, a, p, s, yu):
    lim = p["sigma"] / p["E1"]
    ex = lim * (1 - math.exp(-s * p["E1"] / p["eta"] * a.T(p)))
    return abs(yu[0] - ex) <= 1e-8 * max(1.0, lim) and 0 <= yu[0] <= lim, {"creep_exact": ex, "creep_limit": lim}


# Biochemistry: glycolytic oscillations -------------------------------------------------------------------------
def _sel(t, y, p, s):
    x, yy = y  # x: ADP (product), y: F6P (substrate)
    v = yy * (p["a"] + s * x * x)
    return np.array([-x + v, p["b"] - v])


_add("Specialty: biochemistry", "Glycolytic oscillations", key="glycolytic_oscillation", title="Sel'kov glycolysis model (PFK product activation)",
     category="Kinetic metabolic models", equations="dx = -x + y (a + s x^2); dy = b - y (a + s x^2)",
     upgrade="allosteric activation of phosphofructokinase by its product (oscillations)  [biochemistry]", area="A3",
     params={"a": (0.05, 0.1), "b": (0.4, 0.8), "pfk": (0.5, 1.0)},
     upgrade_param="pfk", rhs=_sel, y0=lambda p: [0.5, 0.5], T=lambda p: 60.0, obs=0, n_ref=6000,
     exact=lambda p: _lin([[-1, p["a"]], [0, -p["a"]]], [0, p["b"]], [0.5, 0.5], 60.0, 0), states=["ADP", "F6P"])  # fmt: skip
property_check(archetype="glycolytic_oscillation")(_nonneg)


# Ecology: food chain -------------------------------------------------------------------------------------------
def _hp(t, y, p, s):
    X, Y, Z = y
    f1 = p["a1"] * X / (1 + p["b1"] * X)
    f2 = s * p["a2"] * Y / (1 + p["b2"] * Y)
    return np.array([X * (1 - X) - f1 * Y, f1 * Y - f2 * Z - p["d1"] * Y, f2 * Z - p["d2"] * Z])


_add("Specialty: ecology", "Ecological food chains", key="food_chain", title="Three-species food chain (Hastings-Powell)",
     category="Population ecology & microbiome", equations="dX = X (1 - X) - f1(X) Y; dY = f1(X) Y - s f2(Y) Z - d1 Y; dZ = s f2(Y) Z - d2 Z",
     upgrade="top predator feeding on the consumer (trophic cascade)  [ecology]", area="A2",
     params={"a1": (4.0, 6.0), "b1": (2.5, 3.5), "a2": (0.08, 0.12), "b2": (1.8, 2.2), "d1": (0.38, 0.42), "d2": (0.008, 0.012), "top": (0.5, 1.0)},
     upgrade_param="top", rhs=_hp, y0=lambda p: [0.7, 0.2, 8.0], T=lambda p: 100.0, obs=1, n_ref=8000, states=["resource", "consumer", "predator"])  # fmt: skip
property_check(archetype="food_chain")(_nonneg)


# Evolutionary game theory --------------------------------------------------------------------------------------
def _hd(t, y, p, s):
    x = y[0]  # hawk frequency
    fh = s * (x * (p["V"] - p["C"]) / 2 + (1 - x) * p["V"])
    fd = s * ((1 - x) * p["V"] / 2)
    return np.array([x * (1 - x) * (fh - fd) + p["mut"] * (0.5 - x)])


_add("Specialty: evolutionary biology", "Evolutionary game theory", key="hawk_dove", title="Hawk-dove replicator dynamics",
     category="Antimicrobial resistance & evolution", equations="dx = x (1 - x) s (f_hawk - f_dove) + mut (1/2 - x)",
     upgrade="hawk-dove payoffs drive the population to the mixed ESS x* = V/C  [game theory]", area="A5",
     params={"V": (1.0, 2.0), "C": (3.0, 6.0), "mut": (0.001, 0.005), "x0": (0.05, 0.2), "game": (0.5, 1.0)},
     upgrade_param="game", rhs=_hd, y0=lambda p: [p["x0"]], T=lambda p: 60.0, obs=0, exact=lambda p: 0.5 + (p["x0"] - 0.5) * math.exp(-p["mut"] * 60.0), states=["hawk_frequency"])  # fmt: skip


@property_check(archetype="hawk_dove")
def _hd_check(rec, a, p, s, yu):
    from scipy.integrate import solve_ivp

    r = solve_ivp(
        lambda t, y: a.rhs(t, y, p, s), (0, 2000.0), np.asarray(a.y0(p), float), method="LSODA", rtol=1e-10, atol=1e-12
    )
    ess = p["V"] / p["C"]
    return abs(r.y[0, -1] - ess) < 0.05 and 0 <= yu[0] <= 1, {"long_run_hawks": float(r.y[0, -1]), "ess": ess}


PACK_KEYS = [a.key for a in PACK]
