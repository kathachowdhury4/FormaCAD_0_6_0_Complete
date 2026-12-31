"""Mechanism pack 2: Nobel Prizes 1980-2005 and Shanti Swarup Bhatnagar Prize (Biological / Medical Sciences, 1996-2025)
themes that the catalogue did not model.

Same form as nobel_pack: base model at s = 0, mechanism as the upgrade, exact or Radau reference for the base, and a
property check (V6). Generic parameter ranges in each model's own units, for testing the numerics.

  key                       recognition                                        mechanism added by the upgrade
  prostaglandin_cox         Nobel Medicine 1982                                 irreversible COX inactivation by aspirin
  transposon_copy           Nobel Medicine 1983                                 copy-number-dependent silencing of transposition
  ldl_receptor              Nobel Medicine 1985                                 SREBP feedback on LDL-receptor uptake
  rna_splicing              Nobel Medicine 1993                                 unspliced pre-mRNA intermediate (RNA velocity form)
  gprotein_cycle            Nobel Medicine 1994                                 RGS-accelerated GTP hydrolysis
  morphogen_gradient        Nobel Medicine 1995; Bhatnagar developmental biology self-enhanced morphogen degradation (robust gradient)
  prion_aggregation         Nobel Medicine 1997                                 templated conversion by fragmenting polymers
  nitric_oxide              Nobel Medicine 1998                                 NO activation of soluble guanylate cyclase
  camkii_memory             Nobel Medicine 2000                                 CaMKII autophosphorylation (bistable synaptic memory)
  tracer_kinetics           Nobel Medicine 2003 (MRI); Bhatnagar nuclear medicine specific binding (two-tissue compartment model)
  pcr_amplification         Nobel Chemistry 1993                                plateau from primer and enzyme limitation
  na_k_pump                 Nobel Chemistry 1997                                Na+/K+-ATPase extrusion
  aquaporin_osmosis         Nobel Chemistry 2003                                aquaporin water permeability
  ubiquitin_proteasome      Nobel Chemistry 2004                                E3 polyubiquitination, DUB editing, proteasome
  motor_tug_of_war          Bhatnagar 2014 (molecular motors)                   dynein engagement opposing kinesin
  protein_folding           Bhatnagar 2000/2002 (protein folding)               on-pathway folding intermediate
  sleep_two_process         Bhatnagar Medical 2001 (sleep neurobiology)         sleep gating by a circadian threshold (Borbely)
  aqueous_humor_iop         Bhatnagar Medical 2003 (glaucoma)                   drug-enhanced uveoscleral outflow (Goldmann)
  pth_calcium               Bhatnagar Medical 2008 (endocrinology)              calcium-sensing-receptor feedback on PTH
  epigenetic_memory         Bhatnagar 2005/2010 (chromatin)                     recruitment feedback of histone marks
  kinetic_proofreading      Bhatnagar 2001/2011 (translation fidelity)          Hopfield proofreading step
  arrestin_desensitisation  Bhatnagar 2021 (GPCR / beta-arrestin)               GRK phosphorylation, arrestin binding, internalisation
  alternating_access        VY-SSB 2024 (membrane transporters)                 four-state alternating-access transporter cycle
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


def _roots(f, lo, hi, n=20001):
    x = np.linspace(lo, hi, n)
    return int(np.sum(np.diff(np.sign(f(x))) != 0))


def _conserved(idx, total_key=None, total=None):
    def check(rec, a, p, s, yu):
        tot = float(sum(yu[i] for i in idx))
        want = p[total_key] if total_key else total
        return bool(abs(tot - want) <= 1e-8 * max(1.0, abs(want)) and min(yu[i] for i in idx) >= -1e-9), {
            "conserved_total": tot,
            "expected": want,
        }

    return check


def _closer_to(target_fn, idx):
    def check(rec, a, p, s, yu):
        yb = _base_end(a, p)
        tgt = target_fn(p)
        return bool(abs(yu[idx] - tgt) <= abs(yb[idx] - tgt) + 1e-9), {
            "target": tgt,
            "base_gap": float(abs(yb[idx] - tgt)),
            "upgraded_gap": float(abs(yu[idx] - tgt)),
        }

    return check


# Medicine 1982: prostaglandins ---------------------------------------------------------------------------------
def _cox(t, y, p, s):
    E, PG, A = y
    return np.array([p["ksyn"] * (p["E0"] - E) - s * p["kinact"] * A * E, p["kcat"] * E - p["dPG"] * PG, -p["ka"] * A])


_add("Nobel Medicine 1982", "Prostaglandins and related substances", key="prostaglandin_cox", title="Prostaglandin synthesis by COX with aspirin",
     category="PK/PD & PBPK", equations="dE = ksyn (E0 - E) - s kinact A E; dPG = kcat E - dPG PG; dA = -ka A",
     upgrade="irreversible acetylation of COX by aspirin  [prostaglandins]", area="A2",
     params={"E0": (0.5, 2.0), "ksyn": (0.01, 0.05), "kinact": (0.5, 2.0), "kcat": (1.0, 10.0), "dPG": (0.5, 2.0), "ka": (0.5, 2.0), "A0": (1.0, 5.0), "asp": (0.5, 1.0)},
     upgrade_param="asp", rhs=_cox, y0=lambda p: [p["E0"], 0.0, p["A0"]], T=lambda p: 24.0, obs=1,
     exact=lambda p: p["kcat"] * p["E0"] / p["dPG"] * (1 - math.exp(-p["dPG"] * 24.0)), states=["COX_active", "prostaglandin", "aspirin"])  # fmt: skip
property_check(archetype="prostaglandin_cox")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 1))


# Medicine 1983: mobile genetic elements ------------------------------------------------------------------------
_add("Nobel Medicine 1983", "Mobile genetic elements (transposons)", key="transposon_copy", title="Transposon copy number under piRNA-type silencing",
     category="Antimicrobial resistance & evolution", equations="dn = (u/(1 + s n/K) - v) n",
     upgrade="copy-number-dependent silencing of transposition  [transposons]", area="A2",
     params={"u": (0.05, 0.2), "v": (0.005, 0.02), "K": (5.0, 50.0), "n0": (1.0, 5.0), "sil": (0.5, 1.0)},
     upgrade_param="sil", rhs=lambda t, y, p, s: np.array([(p["u"] / (1 + s * y[0] / p["K"]) - p["v"]) * y[0]]), y0=lambda p: [p["n0"]], T=lambda p: 40.0, obs=0,
     exact=lambda p: p["n0"] * math.exp((p["u"] - p["v"]) * 40.0), states=["copies"])  # fmt: skip
property_check(archetype="transposon_copy")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# Medicine 1985: cholesterol metabolism -------------------------------------------------------------------------
def _ldl(t, y, p, s):
    L, C, R = y
    up = s * p["kupR"] * R * L
    return np.array(
        [p["pL"] - p["k0"] * L - up, p["kchol"] + up - p["dC"] * C, p["kR"] / (1 + (C / p["KC"]) ** 2) - p["dR"] * R]
    )


_add("Nobel Medicine 1985", "Regulation of cholesterol metabolism (LDL receptor)", key="ldl_receptor", title="Plasma LDL cleared by feedback-regulated LDL receptors",
     category="Kinetic metabolic models", equations="dL = pL - k0 L - s kupR R L; dC = kchol + s kupR R L - dC C; dR = kR/(1 + (C/KC)^2) - dR R",
     upgrade="receptor-mediated uptake with SREBP feedback by cellular cholesterol  [LDL receptor]", area="A2",
     params={"pL": (1.0, 5.0), "k0": (0.05, 0.2), "kupR": (0.05, 0.5), "kchol": (0.5, 2.0), "dC": (0.1, 0.5), "kR": (0.5, 2.0), "KC": (2.0, 10.0), "dR": (0.1, 0.5), "rec": (0.5, 1.0)},
     upgrade_param="rec", rhs=_ldl, y0=lambda p: [p["pL"] / p["k0"], 0.0, 0.0], T=lambda p: 50.0, obs=0,
     exact=lambda p: p["pL"] / p["k0"], states=["LDL", "cell_cholesterol", "LDL_receptor"])  # fmt: skip
property_check(archetype="ldl_receptor")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# Medicine 1993: split genes ------------------------------------------------------------------------------------
_add("Nobel Medicine 1993", "Split genes and RNA splicing", key="rna_splicing", title="Transcription through an unspliced pre-mRNA (RNA velocity form)",
     category="Gene regulatory networks (logical / kinetic)", equations="du = s alpha - beta u; dS = (1 - s) alpha + beta u - gamma S",
     upgrade="pre-mRNA splicing intermediate  [splicing]", area="A2",
     params={"alpha": (1.0, 10.0), "beta": (0.03, 0.3), "gamma": (0.05, 0.3), "spl": (0.5, 1.0)},
     upgrade_param="spl", rhs=lambda t, y, p, s: np.array([s * p["alpha"] - p["beta"] * y[0], (1 - s) * p["alpha"] + p["beta"] * y[0] - p["gamma"] * y[1]]),
     y0=lambda p: [0.0, 0.0], T=lambda p: 3 / p["gamma"], obs=1, exact=lambda p: p["alpha"] / p["gamma"] * (1 - math.exp(-3)), states=["unspliced", "spliced"])  # fmt: skip


@property_check(archetype="rna_splicing")
def _spl_check(rec, a, p, s, yu):
    ok, info = _lower(rec, a, p, s, yu, 1)
    return ok and yu[0] >= -1e-9, info


# Medicine 1994: G proteins -------------------------------------------------------------------------------------
_add("Nobel Medicine 1994", "G-proteins and signal transduction", key="gprotein_cycle", title="G-protein activation cycle with RGS",
     category="Other cell signaling (GPCR, cAMP, PI3K/Akt, mTOR, kinases)", equations="dGa = kact R (Gt - Ga) - (khyd + s kRGS) Ga",
     upgrade="RGS-accelerated GTP hydrolysis  [G proteins]", area="A2",
     params={"kact": (0.5, 2.0), "R": (0.5, 2.0), "Gt": (1.0, 5.0), "khyd": (0.02, 0.1), "kRGS": (0.5, 5.0), "rgs": (0.5, 1.0)},
     upgrade_param="rgs", rhs=lambda t, y, p, s: np.array([p["kact"] * p["R"] * (p["Gt"] - y[0]) - (p["khyd"] + s * p["kRGS"]) * y[0]]), y0=lambda p: [0.0],
     T=lambda p: 10.0, obs=0, exact=lambda p: (lambda k: p["kact"] * p["R"] * p["Gt"] / k * (1 - math.exp(-k * 10.0)))(p["kact"] * p["R"] + p["khyd"]), states=["Galpha_GTP"])  # fmt: skip
property_check(archetype="gprotein_cycle")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# Medicine 1995 + Bhatnagar developmental biology: morphogen gradient --------------------------------------------
NCELL = 20


def _morph_A(p):
    A = np.zeros((NCELL, NCELL))
    for i in range(NCELL):
        A[i, i] = -p["k"]
        for j in (i - 1, i + 1):
            if 0 <= j < NCELL:
                A[i, j] += p["D"]
                A[i, i] -= p["D"]
    return A


def _morph(t, y, p, s):
    b = np.zeros(NCELL)
    b[0] = p["j"]
    return _morph_A(p) @ y + b - s * p["kq"] * y * y


_add("Nobel Medicine 1995; Bhatnagar developmental biology", "Genetic control of early embryonic development (morphogen gradients)", key="morphogen_gradient",
     title="Morphogen gradient from a localised source with self-enhanced degradation", category="Developmental / spatial patterning",
     equations="dm_i = D (m_{i-1} - 2 m_i + m_{i+1}) - k m_i + j delta_i0 - s kq m_i^2 (no-flux ends)",
     upgrade="self-enhanced (receptor-mediated) degradation that makes the gradient robust  [morphogen]", area="A2",
     params={"D": (0.5, 2.0), "k": (0.05, 0.3), "j": (1.0, 10.0), "kq": (0.01, 0.1), "deg": (0.5, 1.0)},
     upgrade_param="deg", rhs=_morph, y0=lambda p: [0.0] * NCELL, T=lambda p: 5 / p["k"], obs=3,
     nsteps=lambda p: int(5 / p["k"] * (4 * p["D"] + p["k"] + p["kq"] * 50) * 1.5),
     exact=lambda p: _lin(_morph_A(p), np.eye(NCELL)[0] * p["j"], np.zeros(NCELL), 5 / p["k"], 3), states=[f"cell_{i}" for i in range(NCELL)])  # fmt: skip


@property_check(archetype="morphogen_gradient")
def _morph_check(rec, a, p, s, yu):
    ok, info = _lower(rec, a, p, s, yu, 3)
    mono = bool(np.all(np.diff(yu) <= 1e-9))
    return ok and mono, dict(info, monotone_profile=mono)


# Medicine 1997: prions -----------------------------------------------------------------------------------------
def _prion(t, y, p, s):
    m, P, M = y
    conv = s * p["beta"] * m * P
    return np.array([p["lam"] - p["d"] * m - conv, p["b"] * M - p["mu"] * P, conv - p["mu"] * M])


_add("Nobel Medicine 1997", "Prions", key="prion_aggregation", title="Prion propagation by templated conversion and fragmentation",
     category="Kinetic metabolic models", equations="dm = lam - d m - s beta m P; dP = b M - mu P; dM = s beta m P - mu M",
     upgrade="templated conversion of normal protein onto fragmenting polymers  [prions]", area="A2",
     params={"lam": (1.0, 5.0), "d": (0.1, 0.5), "beta": (0.005, 0.03), "b": (0.01, 0.05), "mu": (0.02, 0.1), "P0": (0.1, 1.0), "M0": (1.0, 10.0), "conv": (0.5, 1.0)},
     upgrade_param="conv", rhs=_prion, y0=lambda p: [p["lam"] / p["d"], p["P0"], p["M0"]], T=lambda p: 100.0, obs=0,
     exact=lambda p: p["lam"] / p["d"], states=["PrPC_monomer", "polymer_number", "polymer_mass"])  # fmt: skip


@property_check(archetype="prion_aggregation")
def _prion_check(rec, a, p, s, yu):
    ok, info = _lower(rec, a, p, s, yu, 0)
    return ok and min(yu) >= -1e-9, info


# Medicine 1998: nitric oxide -----------------------------------------------------------------------------------
def _no(t, y, p, s):
    N, G = y
    return np.array([p["kNO"] - p["dN"] * N, p["kb"] + s * p["Vs"] * N / (p["Ks"] + N) - p["kpde"] * G])


_add("Nobel Medicine 1998", "Nitric oxide as a signalling molecule", key="nitric_oxide", title="NO-sGC-cGMP signalling in vascular smooth muscle",
     category="Integrative physiology", equations="dNO = kNO - dN NO; dcGMP = kb + s Vs NO/(Ks + NO) - kpde cGMP",
     upgrade="NO activation of soluble guanylate cyclase  [nitric oxide]", area="A2",
     params={"kNO": (0.5, 5.0), "dN": (0.5, 2.0), "kb": (0.1, 0.5), "Vs": (1.0, 10.0), "Ks": (0.5, 5.0), "kpde": (0.2, 1.0), "sgc": (0.5, 1.0)},
     upgrade_param="sgc", rhs=_no, y0=lambda p: [0.0, p["kb"] / p["kpde"]], T=lambda p: 20.0, obs=1,
     exact=lambda p: p["kb"] / p["kpde"], states=["NO", "cGMP"])  # fmt: skip


@property_check(archetype="nitric_oxide")
def _no_check(rec, a, p, s, yu):
    yb = _base_end(a, p)
    return bool(yu[1] >= yb[1] - 1e-9), {"base": float(yb[1]), "upgraded": float(yu[1])}


# Medicine 2000: signal transduction in the nervous system (memory) ----------------------------------------------
def _camk(t, y, p, s):
    K = min(max(y[0], 0.0), 1.0)
    return np.array([p["kCa"] * p["Ca"] * (1 - K) - p["kp"] * K + s * p["kauto"] * K * K * (1 - K)])


_add("Nobel Medicine 2000", "Signal transduction in the nervous system (synaptic memory)", key="camkii_memory", title="CaMKII activation with autophosphorylation",
     category="Neuronal & neural-mass models", equations="dK = kCa Ca (1 - K) - kp K + s kauto K^2 (1 - K)",
     upgrade="intersubunit autophosphorylation (bistable synaptic memory)  [CaMKII]", area="A2",
     params={"kCa": (0.5, 2.0), "Ca": (0.05, 0.3), "kp": (0.5, 1.5), "kauto": (3.0, 8.0), "auto": (0.5, 1.0)},
     upgrade_param="auto", rhs=_camk, y0=lambda p: [0.0], T=lambda p: 20.0, obs=0,
     exact=lambda p: (lambda k: p["kCa"] * p["Ca"] / k * (1 - math.exp(-k * 20.0)))(p["kCa"] * p["Ca"] + p["kp"]), states=["CaMKII_active"])  # fmt: skip


@property_check(archetype="camkii_memory")
def _camk_check(rec, a, p, s, yu):
    yb = _base_end(a, p)
    n = _roots(lambda K: -p["kp"] * K + s * p["kauto"] * K * K * (1 - K), 1e-6, 1.0)
    return bool(yu[0] >= yb[0] - 1e-9 and 0 <= yu[0] <= 1), {
        "steady_states_after_stimulus": n + 1,
        "bistable_memory": n >= 2,
    }


# Medicine 2003 (MRI) + Bhatnagar nuclear medicine: tracer kinetics ----------------------------------------------
def _tracer(t, y, p, s):
    Cp, C1, C2 = y
    k3 = s * p["k3"]
    return np.array([-p["lam"] * Cp, p["K1"] * Cp - (p["k2"] + k3) * C1 + p["k4"] * C2, k3 * C1 - p["k4"] * C2])


_add("Nobel Medicine 2003; Bhatnagar nuclear medicine", "Imaging tracer kinetics (PET / DCE-MRI)", key="tracer_kinetics", title="Two-tissue compartment tracer model",
     category="PK/PD & PBPK", equations="dCp = -lam Cp; dC1 = K1 Cp - (k2 + s k3) C1 + k4 C2; dC2 = s k3 C1 - k4 C2",
     upgrade="specific binding / trapping compartment (two-tissue model)  [tracer kinetics]", area="A2",
     params={"lam": (0.05, 0.3), "K1": (0.05, 0.5), "k2": (0.05, 0.3), "k3": (0.02, 0.2), "k4": (0.001, 0.02), "A0": (10.0, 100.0), "bind": (0.5, 1.0)},
     upgrade_param="bind", rhs=_tracer, y0=lambda p: [p["A0"], 0.0, 0.0], T=lambda p: 60.0, obs=1,
     exact=lambda p: _lin([[-p["lam"], 0, 0], [p["K1"], -p["k2"], p["k4"]], [0, 0, -p["k4"]]], [0, 0, 0], [p["A0"], 0, 0], 60.0, 1),
     states=["plasma", "free_tissue", "bound_tissue"])  # fmt: skip


@property_check(archetype="tracer_kinetics")
def _tracer_check(rec, a, p, s, yu):
    yb = _base_end(a, p)
    return bool(yu[1] + yu[2] >= yb[1] + yb[2] - 1e-9), {
        "tissue_total_base": float(yb[1] + yb[2]),
        "tissue_total_upgraded": float(yu[1] + yu[2]),
    }


# Chemistry 1993: PCR -------------------------------------------------------------------------------------------
_add("Nobel Chemistry 1993", "Polymerase chain reaction", key="pcr_amplification", title="PCR / qPCR amplification with plateau",
     category="Bioprocess & fermentation", equations="dP = r P (1 - s P/Pmax)",
     upgrade="primer and polymerase limitation produce the amplification plateau  [PCR]", area="A2",
     params={"r": (0.5, 0.69), "P0": (1.0, 100.0), "Pmax": (1e9, 1e11), "lim": (0.5, 1.0)},
     upgrade_param="lim", rhs=lambda t, y, p, s: np.array([p["r"] * y[0] * (1 - s * y[0] / p["Pmax"])]), y0=lambda p: [p["P0"]], T=lambda p: 40.0, obs=0,
     exact=lambda p: p["P0"] * math.exp(p["r"] * 40.0), states=["amplicon"])  # fmt: skip
property_check(archetype="pcr_amplification")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# Chemistry 1997: ion-transporting enzyme -----------------------------------------------------------------------
_add("Nobel Chemistry 1997", "Na+/K+-ATPase and ATP synthase", key="na_k_pump", title="Intracellular sodium set by leak and the Na+/K+ pump",
     category="Calcium signaling", equations="dNa = gleak (Nao - Na) - s Imax Na^3/(Km^3 + Na^3)",
     upgrade="Na+/K+-ATPase extrusion (3 Na+ per cycle)  [ion pump]", area="A2",
     params={"gleak": (0.01, 0.05), "Nao": (130.0, 150.0), "Imax": (2.0, 10.0), "Km": (10.0, 20.0), "Na0": (10.0, 15.0), "pump": (0.5, 1.0)},
     upgrade_param="pump", rhs=lambda t, y, p, s: np.array([p["gleak"] * (p["Nao"] - y[0]) - s * p["Imax"] * y[0] ** 3 / (p["Km"] ** 3 + y[0] ** 3)]),
     y0=lambda p: [p["Na0"]], T=lambda p: 3 / p["gleak"], obs=0, exact=lambda p: p["Nao"] + (p["Na0"] - p["Nao"]) * math.exp(-3), states=["Na_in_mM"])  # fmt: skip
property_check(archetype="na_k_pump")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# Chemistry 2003: channels in cell membranes (aquaporins) -------------------------------------------------------
_add("Nobel Chemistry 2003", "Water channels (aquaporins) and ion channels", key="aquaporin_osmosis", title="Cell volume after an osmotic shock",
     category="Integrative physiology", equations="dV = (Lp0 + s Lp_aqp) (n/V - c_out)",
     upgrade="aquaporin water permeability  [aquaporins]", area="A2",
     params={"Lp0": (0.01, 0.05), "Lpa": (0.2, 1.0), "n": (1.0, 1.0), "cout": (0.6, 1.5), "V0": (1.0, 1.0), "aqp": (0.5, 1.0)},
     upgrade_param="aqp", rhs=lambda t, y, p, s: np.array([(p["Lp0"] + s * p["Lpa"]) * (p["n"] / y[0] - p["cout"])]), y0=lambda p: [p["V0"]], T=lambda p: 20.0, obs=0,
     states=["cell_volume"])  # fmt: skip
property_check(archetype="aquaporin_osmosis")(_closer_to(lambda p: p["n"] / p["cout"], 0))


# Chemistry 2004: ubiquitin-mediated degradation ----------------------------------------------------------------
def _ub(t, y, p, s):
    S, S1, S2 = y
    return np.array(
        [
            p["ks"] - p["kd0"] * S - s * p["ku"] * S + p["kdub"] * S1,
            s * p["ku"] * S - (p["ku2"] + p["kdub"]) * S1,
            p["ku2"] * S1 - p["kprot"] * S2,
        ]
    )


_add("Nobel Chemistry 2004", "Ubiquitin-mediated protein degradation", key="ubiquitin_proteasome", title="Polyubiquitination and proteasomal degradation",
     category="Kinetic metabolic models", equations="dS = ks - kd0 S - s ku S + kdub S1; dS1 = s ku S - (ku2 + kdub) S1; dS2 = ku2 S1 - kprot S2",
     upgrade="E3-ligase ubiquitination with DUB editing and proteasome  [ubiquitin]", area="A2",
     params={"ks": (1.0, 10.0), "kd0": (0.02, 0.1), "ku": (0.1, 1.0), "kdub": (0.05, 0.5), "ku2": (0.2, 2.0), "kprot": (0.5, 3.0), "ub": (0.5, 1.0)},
     upgrade_param="ub", rhs=_ub, y0=lambda p: [p["ks"] / p["kd0"], 0.0, 0.0], T=lambda p: 30.0, obs=0, exact=lambda p: p["ks"] / p["kd0"],
     states=["substrate", "mono_ub", "poly_ub"])  # fmt: skip
property_check(archetype="ubiquitin_proteasome")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# Bhatnagar 2014: molecular motors ------------------------------------------------------------------------------
def _motor(t, y, p, s):
    Pp, Pm, x = y
    return np.array([-s * p["kd"] * Pp + p["kk"] * Pm, s * p["kd"] * Pp - p["kk"] * Pm, p["vp"] * Pp - p["vm"] * Pm])


_add("Bhatnagar Biological Sciences 2014", "Molecular motors and intracellular transport", key="motor_tug_of_war", title="Cargo transport by opposing kinesin and dynein",
     category="Other cell signaling (GPCR, cAMP, PI3K/Akt, mTOR, kinases)", equations="dP+ = -s kd P+ + kk P-; dP- = s kd P+ - kk P-; dx = v+ P+ - v- P-",
     upgrade="dynein engagement reverses cargo direction (tug of war)  [motors]", area="A2",
     params={"kd": (0.2, 2.0), "kk": (0.2, 2.0), "vp": (0.5, 1.0), "vm": (0.5, 1.5), "dyn": (0.5, 1.0)},
     upgrade_param="dyn", rhs=_motor, y0=lambda p: [1.0, 0.0, 0.0], T=lambda p: 20.0, obs=2, exact=lambda p: p["vp"] * 20.0, positive=False,
     states=["plus_run", "minus_run", "displacement_um"])  # fmt: skip


@property_check(archetype="motor_tug_of_war")
def _motor_check(rec, a, p, s, yu):
    ok, info = _lower(rec, a, p, s, yu, 2)
    tot = yu[0] + yu[1]
    return ok and abs(tot - 1) < 1e-9 and min(yu[0], yu[1]) >= -1e-9, dict(info, state_total=float(tot))


# Bhatnagar 2000/2002: protein folding --------------------------------------------------------------------------
def _fold(t, y, p, s):
    U, I, N = y
    return np.array([-p["kun"] * U + p["knu"] * N - s * p["kui"] * U + p["kiu"] * I, s * p["kui"] * U - (p["kiu"] + p["kin"]) * I + s * p["kni"] * N,
                     p["kun"] * U - p["knu"] * N + p["kin"] * I - s * p["kni"] * N])  # fmt: skip


_add("Bhatnagar Biological Sciences 2000/2002; VY-SSB 2024", "Protein folding pathways", key="protein_folding", title="Protein folding with an on-pathway intermediate",
     category="Receptor / molecular biophysics", equations="U <-> N (kun, knu); U <-> I (s kui, kiu); I <-> N (kin, s kni)",
     upgrade="folding through an on-pathway intermediate  [protein folding]", area="A2",
     params={"kun": (0.01, 0.1), "knu": (0.001, 0.01), "kui": (0.5, 5.0), "kiu": (0.1, 1.0), "kin": (0.05, 0.5), "kni": (0.001, 0.01), "path": (0.5, 1.0)},
     upgrade_param="path", rhs=_fold, y0=lambda p: [1.0, 0.0, 0.0], T=lambda p: 50.0, obs=2,
     exact=lambda p: (lambda k: p["kun"] / k * (1 - math.exp(-k * 50.0)))(p["kun"] + p["knu"]), states=["unfolded", "intermediate", "native"])  # fmt: skip
property_check(archetype="protein_folding")(_conserved([0, 1, 2], total=1.0))


# Bhatnagar Medical 2001: sleep ---------------------------------------------------------------------------------
def _sleep(t, y, p, s):
    S = y[0]
    H = p["H0"] + p["a"] * math.cos(2 * math.pi * (t - p["phi"]) / 24.0)
    sl = 1 / (1 + math.exp(-(S - H) / p["eps"]))
    return np.array([(1 - S) / p["tw"] * (1 - s * sl) - s * sl * S / p["ts"]])


_add("Bhatnagar Medical Sciences 2001", "Neurobiology of sleep", key="sleep_two_process", title="Two-process model of sleep regulation (Borbely)",
     category="Circadian clocks", equations="H(t) = H0 + a cos(2 pi (t - phi)/24); sleep = sigmoid((S - H)/eps); dS = (1 - S)/tw (1 - s sleep) - s sleep S/ts",
     upgrade="sleep gated by a circadian threshold dissipates homeostatic pressure  [sleep]", area="A2",
     params={"tw": (15.0, 20.0), "ts": (3.0, 5.0), "H0": (0.5, 0.7), "a": (0.05, 0.15), "phi": (0.0, 24.0), "eps": (0.01, 0.03), "S0": (0.1, 0.3), "gate": (0.5, 1.0)},
     upgrade_param="gate", rhs=_sleep, y0=lambda p: [p["S0"]], T=lambda p: 72.0, obs=0, exact=lambda p: 1 - (1 - p["S0"]) * math.exp(-72.0 / p["tw"]),
     nsteps=lambda p: int(72.0 / p["eps"] * 2), states=["sleep_pressure"])  # fmt: skip


@property_check(archetype="sleep_two_process")
def _sleep_check(rec, a, p, s, yu):
    ok, info = _lower(rec, a, p, s, yu, 0)
    return ok and 0 <= yu[0] <= 1, info


# Bhatnagar Medical 2003: glaucoma ------------------------------------------------------------------------------
def _iop(t, y, p, s):
    P, D = y
    U = p["U0"] + s * p["Umax"] * D / (p["EC50"] + D)
    return np.array([(p["F"] - p["Cout"] * (P - p["Pv"]) - U) / p["Kc"], -p["kd"] * D])


def _iop_exact(p):
    Ps = p["Pv"] + (p["F"] - p["U0"]) / p["Cout"]
    return Ps + (p["P0"] - Ps) * math.exp(-p["Cout"] / p["Kc"] * 24.0)


_add("Bhatnagar Medical Sciences 2003", "Glaucoma (intraocular pressure)", key="aqueous_humor_iop", title="Intraocular pressure with an outflow-enhancing eye drop",
     category="Integrative physiology", equations="Kc dP = F - Cout (P - Pv) - U; U = U0 + s Umax D/(EC50 + D); dD = -kd D (Goldmann)",
     upgrade="drug-enhanced uveoscleral outflow  [glaucoma]", area="A2",
     params={"F": (2.0, 3.0), "Cout": (0.1, 0.3), "Pv": (8.0, 10.0), "U0": (0.3, 0.8), "Umax": (0.5, 1.0), "EC50": (0.5, 2.0), "kd": (0.05, 0.2), "D0": (1.0, 5.0),
             "Kc": (0.5, 2.0), "P0": (20.0, 30.0), "drug": (0.5, 1.0)},
     upgrade_param="drug", rhs=_iop, y0=lambda p: [p["P0"], p["D0"]], T=lambda p: 24.0, obs=0, exact=_iop_exact, states=["IOP_mmHg", "drug"])  # fmt: skip
property_check(archetype="aqueous_humor_iop")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# Bhatnagar Medical 2008: endocrinology (calcium-PTH) -----------------------------------------------------------
def _pth(t, y, p, s):
    Ca, P = y
    return np.array(
        [
            p["kin"] + p["kp"] * P - p["kout"] * Ca,
            s * p["kP"] * (p["Pmax"] / (1 + (max(Ca, 0) / p["Kca"]) ** p["nh"]) - P),
        ]
    )


_add("Bhatnagar Medical Sciences 2008", "Parathyroid and calcium endocrinology", key="pth_calcium", title="Serum calcium with calcium-sensing-receptor control of PTH",
     category="Insulin / glucose & metabolic signaling", equations="dCa = kin + kp PTH - kout Ca; dPTH = s kP (Pmax/(1 + (Ca/Kca)^n) - PTH)",
     upgrade="calcium-sensing receptor feedback on PTH secretion  [homeostasis]", area="A2",
     params={"kin": (0.5, 1.0), "kp": (0.2, 0.5), "kout": (0.3, 0.6), "kP": (0.5, 2.0), "Pmax": (2.0, 5.0), "Kca": (2.2, 2.6), "nh": (4.0, 8.0), "P0": (0.5, 2.0),
             "Ca0": (1.5, 3.5), "casr": (0.5, 1.0)},
     upgrade_param="casr", rhs=_pth, y0=lambda p: [p["Ca0"], p["P0"]], T=lambda p: 20.0, obs=0,
     exact=lambda p: (p["kin"] + p["kp"] * p["P0"]) / p["kout"] + (p["Ca0"] - (p["kin"] + p["kp"] * p["P0"]) / p["kout"]) * math.exp(-p["kout"] * 20.0),
     states=["calcium", "PTH"])  # fmt: skip


@property_check(archetype="pth_calcium")
def _pth_check(rec, a, p, s, yu):
    return bool(min(yu) >= -1e-9 and yu[1] <= max(p["P0"], p["Pmax"]) + 1e-9), {
        "calcium": float(yu[0]),
        "PTH": float(yu[1]),
    }


# Bhatnagar 2005/2010: chromatin --------------------------------------------------------------------------------
def _epi(t, y, p, s):
    M = min(max(y[0], 0.0), 1.0)
    return np.array([p["kn"] * (1 - M) - p["kr"] * M + s * p["kf"] * M * M * (1 - M)])


_add("Bhatnagar Biological Sciences 2005/2010", "Chromatin organisation and epigenetic regulation", key="epigenetic_memory", title="Histone-mark memory with recruitment feedback",
     category="Gene regulatory networks (logical / kinetic)", equations="dM = kn (1 - M) - kr M + s kf M^2 (1 - M)",
     upgrade="read-write recruitment feedback of histone marks (epigenetic memory)  [chromatin]", area="A2",
     params={"kn": (0.02, 0.1), "kr": (0.3, 1.0), "kf": (3.0, 8.0), "M0": (0.0, 0.2), "fb": (0.5, 1.0)},
     upgrade_param="fb", rhs=_epi, y0=lambda p: [p["M0"]], T=lambda p: 30.0, obs=0,
     exact=lambda p: (lambda k: p["kn"] / k + (p["M0"] - p["kn"] / k) * math.exp(-k * 30.0))(p["kn"] + p["kr"]), states=["modified_fraction"])  # fmt: skip


@property_check(archetype="epigenetic_memory")
def _epi_check(rec, a, p, s, yu):
    yb = _base_end(a, p)
    n = _roots(lambda M: p["kn"] * (1 - M) - p["kr"] * M + s * p["kf"] * M * M * (1 - M), 0.0, 1.0)
    return bool(yu[0] >= yb[0] - 1e-9 and 0 <= yu[0] <= 1), {"steady_states": n, "bistable_memory": n >= 3}


# Bhatnagar 2001/2011: translation fidelity (kinetic proofreading) ----------------------------------------------
def _kp(t, y, p, s):
    Cc, Cw, Ac, Aw, Pc, Pw = y
    w, m = p["w"], p["m"]
    return np.array([p["kon"] - p["koffc"] * Cc - (1 - s) * w * Cc - s * m * Cc, p["kon"] - p["koffw"] * Cw - (1 - s) * w * Cw - s * m * Cw,
                     s * m * Cc - (p["koffc"] + w) * Ac, s * m * Cw - (p["koffw"] + w) * Aw, (1 - s) * w * Cc + w * Ac, (1 - s) * w * Cw + w * Aw])  # fmt: skip


_add("Bhatnagar Biological Sciences 2001/2011", "Translation fidelity (tRNA proofreading)", key="kinetic_proofreading", title="Kinetic proofreading of correct vs incorrect substrates",
     category="Receptor / molecular biophysics", equations="C -> A (s m, energy-driven); products from C ((1 - s) w) and A (w); unbinding koff_c < koff_w at every step",
     upgrade="Hopfield proofreading step  [translation fidelity]", area="A2",
     params={"kon": (0.5, 2.0), "koffc": (0.1, 0.5), "koffw": (2.0, 10.0), "w": (0.1, 1.0), "m": (0.5, 2.0), "proof": (0.5, 1.0)},
     upgrade_param="proof", rhs=_kp, y0=lambda p: [0.0] * 6, T=lambda p: 30.0, obs=5, nsteps=lambda p: int(30.0 * (p["koffw"] + p["w"] + p["m"]) * 2),
     states=["C_correct", "C_wrong", "A_correct", "A_wrong", "product_correct", "product_wrong"])  # fmt: skip


@property_check(archetype="kinetic_proofreading")
def _kp_check(rec, a, p, s, yu):
    yb = _base_end(a, p)
    e_b, e_u = yb[5] / max(yb[4], 1e-300), yu[5] / max(yu[4], 1e-300)
    return bool(e_u <= e_b + 1e-12), {
        "error_ratio_base": float(e_b),
        "error_ratio_upgraded": float(e_u),
        "equilibrium_limit": p["koffc"] / p["koffw"],
    }


# Bhatnagar 2021: GPCR / beta-arrestin --------------------------------------------------------------------------
def _arr(t, y, p, s):
    Ra, RA, Ri = y
    Rf = p["Rt"] - Ra - RA - Ri
    return np.array(
        [
            p["kact"] * Rf - p["kdeact"] * Ra - s * p["kgrk"] * Ra,
            s * p["kgrk"] * Ra - p["kint"] * RA,
            p["kint"] * RA - p["krec"] * Ri,
        ]
    )


_add("Bhatnagar Biological Sciences 2021", "GPCR signalling and beta-arrestins", key="arrestin_desensitisation", title="GPCR desensitisation by GRK and beta-arrestin",
     category="Other cell signaling (GPCR, cAMP, PI3K/Akt, mTOR, kinases)", equations="R_free -> R* (kact); R* -> R_free (kdeact); R* -> R-arrestin (s kgrk) -> internalised (kint) -> recycled (krec)",
     upgrade="GRK phosphorylation, beta-arrestin binding and internalisation  [arrestin]", area="A2",
     params={"Rt": (1.0, 5.0), "kact": (0.5, 2.0), "kdeact": (0.1, 0.5), "kgrk": (0.2, 1.0), "kint": (0.1, 0.5), "krec": (0.02, 0.1), "arr": (0.5, 1.0)},
     upgrade_param="arr", rhs=_arr, y0=lambda p: [0.0, 0.0, 0.0], T=lambda p: 30.0, obs=0,
     exact=lambda p: (lambda k: p["kact"] * p["Rt"] / k * (1 - math.exp(-k * 30.0)))(p["kact"] + p["kdeact"]), states=["R_active", "R_arrestin", "R_internalised"])  # fmt: skip


@property_check(archetype="arrestin_desensitisation")
def _arr_check(rec, a, p, s, yu):
    ok, info = _lower(rec, a, p, s, yu, 0)
    free = p["Rt"] - yu.sum()
    return ok and free >= -1e-9 and min(yu) >= -1e-9, dict(info, free_receptor=float(free))


# VY-SSB 2024: membrane transporters ----------------------------------------------------------------------------
def _aa(t, y, p, s):
    Si, To, TSo, TSi, Ti = y
    J1 = p["kon"] * p["So"] * To - p["koff"] * TSo
    J2 = s * p["kc"] * (TSo - TSi)
    J3 = p["koff"] * TSi - p["kon"] * Si * Ti
    J4 = s * p["kr"] * (Ti - To)
    return np.array([p["kleak"] * (p["So"] - Si) + p["nT"] * J3, -J1 + J4, J1 - J2, J2 - J3, J3 - J4])


_add("Vigyan Yuva-SSB 2024", "Membrane transporter mechanisms", key="alternating_access", title="Alternating-access transporter cycle",
     category="Receptor / molecular biophysics", equations="To + So <-> TSo <-> TSi <-> Ti + Si; Ti <-> To; conformational steps scaled by s; dSi = kleak (So - Si) + nT J_release",
     upgrade="outward/inward conformational switching carries substrate across the membrane  [transporter]", area="A2",
     params={"So": (1.0, 5.0), "kon": (0.5, 2.0), "koff": (0.5, 2.0), "kc": (0.2, 2.0), "kr": (0.2, 2.0), "kleak": (0.005, 0.02), "nT": (0.5, 2.0), "T0": (1.0, 1.0), "conf": (0.5, 1.0)},
     upgrade_param="conf", rhs=_aa, y0=lambda p: [0.0, p["T0"], 0.0, 0.0, 0.0], T=lambda p: 20.0, obs=0,
     exact=lambda p: p["So"] * (1 - math.exp(-p["kleak"] * 20.0)), states=["S_inside", "T_out", "TS_out", "TS_in", "T_in"])  # fmt: skip


@property_check(archetype="alternating_access")
def _aa_check(rec, a, p, s, yu):
    tot = float(yu[1:].sum())
    gap_ok, info = _closer_to(lambda q: q["So"], 0)(rec, a, p, s, yu)
    return gap_ok and abs(tot - p["T0"]) < 1e-9 and min(yu) >= -1e-9, dict(info, transporter_total=tot)


PACK_KEYS = [a.key for a in PACK]
