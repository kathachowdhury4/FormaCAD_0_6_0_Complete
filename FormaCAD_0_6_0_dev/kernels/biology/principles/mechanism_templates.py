"""Dedicated mechanism models for the 16 mechanisms of the 701-2700 matrix that had only an analogue template.

Same form as the other packs: base model at s = 0, the mechanism as the upgrade, an exact (matrix exponential or
closed form) or Radau reference for the base, and a property check (V6). Generic parameter ranges.

  key                     mechanism                         base -> upgrade
  rna_editing             RNA editing                       pre-mRNA splicing and decay -> + ADAR A-to-I editing competing with splicing
  rna_localisation        RNA localisation                  diffusive exchange with a distal compartment -> + motor transport and anchoring
  pioneer_chromatin       Chromatin accessibility           spontaneous nucleosome opening -> + pioneer factor and remodeller recruitment
  dna_methylation_maint   DNA methylation dynamics          de novo methylation and replication dilution -> + DNMT1 maintenance of hemimethylated sites
  enhancer_contact        Enhancer-promoter coupling        basal promoter switching -> + enhancer contact-dependent activation
  loop_extrusion          3D genome organisation            diffusive locus contact -> + cohesin loop extrusion
  promoter_grammar        Regulatory-element grammar        two independent TF sites (Shea-Ackers) -> + spacing-dependent cooperativity
  allele_specific         Cis-regulatory variation          two equal alleles -> + cis variant lowering one allele's promoter rate
  trans_regulator         Trans-regulatory effects          unregulated target -> + diffusible trans-acting factor (Hill activation)
  trimer_assembly         Protein complex assembly          A + B dimerisation -> + ordered recruitment of C (trimer)
  channeling              Substrate channeling              bulk intermediate pool with side loss -> + direct transfer between enzymes
  glutathione_redox       Redox-state regulation            ROS scavenging by GSH with slow regeneration -> + glutathione reductase (NADPH)
  er_mito_calcium         Organelle cross-talk              cytosolic calcium buffering by mitochondria -> + ER-mitochondria contact transfer (MAM)
  secretory_pathway       Vesicle trafficking               ER -> vesicle -> Golgi -> membrane cargo flow -> + Rab/SNARE-enhanced fusion
  condensate_csat         Intracellular phase separation    well-mixed protein -> + condensate formation above the saturation concentration
  integrin_catch_bond     Cell-matrix adhesion              force-loaded slip bonds (Bell) -> + catch-slip bonds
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


def _add(mech: str, concept: str, **kw) -> BioArch:
    kw.setdefault("tol", 1e-5)
    kw.setdefault("n_ref", 4000)
    kw.setdefault("area", "A2")
    a = BioArch(**kw)
    PACK.append(a)
    SHOW_BY_KEY[a.key] = a
    META[a.key] = {"prize": f"Mechanism template: {mech}", "concept": concept}
    return a


def _higher(idx):
    def chk(rec, a, p, s, yu):
        yb = _base_end(a, p)
        return bool(yu[idx] >= yb[idx] * (1 - 1e-9) - 1e-9), {"base": float(yb[idx]), "upgraded": float(yu[idx])}

    return chk


def _reg(key, chk):
    property_check(archetype=key)(chk)


def _low(idx):
    return lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, idx)


# RNA editing ---------------------------------------------------------------------------------------------------
def _ed(t, y, p, s):
    P, M, E = y
    ke = s * p["kedit"]
    return np.array([p["tx"] - (p["ksp"] + ke + p["dp"]) * P, p["ksp"] * P - p["dm"] * M, ke * P - p["dm"] * E])


_add("RNA editing", "ADAR A-to-I editing", key="rna_editing", title="Pre-mRNA editing by ADAR competing with splicing",
     category="Gene regulatory networks (logical / kinetic)", equations="dPre = tx - (ksp + s kedit + dp) Pre; dM = ksp Pre - dm M; dE = s kedit Pre - dm E",
     upgrade="ADAR editing of the pre-mRNA (edited transcripts leave the unedited pool)  [RNA editing]",
     params={"tx": (5.0, 10.0), "ksp": (0.5, 1.5), "kedit": (0.2, 1.0), "dp": (0.05, 0.2), "dm": (0.05, 0.2), "adar": U},
     upgrade_param="adar", rhs=_ed, y0=lambda p: [0.0, 0.0, 0.0], T=lambda p: 30.0, obs=1,
     exact=lambda p: _lin([[-(p["ksp"] + p["dp"]), 0, 0], [p["ksp"], -p["dm"], 0], [0, 0, -p["dm"]]], [p["tx"], 0, 0], [0, 0, 0], 30.0, 1),
     states=["pre_mRNA", "unedited_mRNA", "edited_mRNA"])  # fmt: skip
_reg("rna_editing", _low(1))


def _loc(t, y, p, s):
    N, C, L = y
    return np.array(
        [
            p["tx"] - p["kex"] * N,
            p["kex"] * N - p["kd"] * C + p["kd"] * L * (1 - s * p["anc"]) - s * p["kt"] * C - p["deg"] * C,
            p["kd"] * C - p["kd"] * L * (1 - s * p["anc"]) + s * p["kt"] * C - p["deg"] * L,
        ]
    )


_add("RNA localisation", "Motor-driven mRNA localisation", key="rna_localisation", title="mRNA localisation by motor transport and anchoring",
     category="Gene regulatory networks (logical / kinetic)",
     equations="dN = tx - kex N; dC = kex N - kd C + kd (1 - s anc) L - s kt C - deg C; dL = kd C - kd (1 - s anc) L + s kt C - deg L",
     upgrade="directed motor transport to the distal site and local anchoring  [RNA localisation]",
     params={"tx": (2.0, 5.0), "kex": (0.5, 1.0), "kd": (0.1, 0.3), "kt": (0.2, 0.8), "anc": (0.5, 0.9), "deg": (0.05, 0.1), "loc": U},
     upgrade_param="loc", rhs=_loc, y0=lambda p: [0.0, 0.0, 0.0], T=lambda p: 20.0, obs=2,
     exact=lambda p: _lin([[-p["kex"], 0, 0], [p["kex"], -p["kd"] - p["deg"], p["kd"]], [0, p["kd"], -p["kd"] - p["deg"]]], [p["tx"], 0, 0], [0, 0, 0], 20.0, 2),
     states=["nuclear", "cytoplasmic", "localised"])  # fmt: skip
_reg("rna_localisation", _higher(2))


# Chromatin and genome regulation -------------------------------------------------------------------------------
def _pio(t, y, p, s):
    O, m = y
    kopen = p["k0"] + s * p["kp"] * p["F"] / (p["F"] + p["Kf"])
    return np.array([kopen * (1 - O) - p["kc"] * O, p["km"] * O - p["dm"] * m])


_add("Chromatin accessibility", "Pioneer-factor chromatin opening", key="pioneer_chromatin", title="Nucleosome opening by a pioneer factor and remodeller",
     category="Gene regulatory networks (logical / kinetic)", equations="dO = (k0 + s kp F/(F + Kf)) (1 - O) - kc O; dm = km O - dm m",
     upgrade="pioneer factor binds closed chromatin and recruits a remodeller  [chromatin accessibility]",
     params={"k0": (0.01, 0.05), "kp": (0.2, 1.0), "F": (0.5, 2.0), "Kf": (0.5, 1.0), "kc": (0.1, 0.3), "km": (2.0, 5.0), "dm": (0.1, 0.3), "pio": U},
     upgrade_param="pio", rhs=_pio, y0=lambda p: [0.0, 0.0], T=lambda p: 30.0, obs=0,
     exact=lambda p: p["k0"] / (p["k0"] + p["kc"]) * (1 - math.exp(-(p["k0"] + p["kc"]) * 30.0)), states=["open_fraction", "mRNA"])  # fmt: skip
_reg("pioneer_chromatin", _higher(0))


def _meth_A(p, s=0.0):
    r, km, kdn = p["r"], s * p["km"], p["kdn"]
    return [[-kdn, r, 0], [kdn, -(r + km), r], [0, km, -r]]


_add("DNA methylation dynamics", "Maintenance and de novo methylation", key="dna_methylation_maint", title="CpG methylation: de novo, maintenance (DNMT1) and replication",
     category="Gene regulatory networks (logical / kinetic)", equations="dU = -kdn U + r H; dH = kdn U - (r + s km) H + r M; dM = s km H - r M  (U + H + M = 1)",
     upgrade="DNMT1 maintenance methylation of hemimethylated sites after replication  [DNA methylation]",
     params={"r": (0.02, 0.05), "km": (0.5, 2.0), "kdn": (0.005, 0.02), "M0": (0.6, 0.9), "dnmt": U},
     upgrade_param="dnmt", rhs=lambda t, y, p, s: np.array(_meth_A(p, s)) @ y, y0=lambda p: [1 - p["M0"], 0.0, p["M0"]], T=lambda p: 100.0, obs=2,
     exact=lambda p: _lin(_meth_A(p), [0, 0, 0], [1 - p["M0"], 0.0, p["M0"]], 100.0, 2), states=["unmethylated", "hemimethylated", "methylated"])  # fmt: skip
_reg("dna_methylation_maint", _higher(2))


def _enh(t, y, p, s):
    c, P, m = y
    return np.array(
        [
            p["con"] * (1 - c) - p["coff"] * c,
            (p["k0"] + s * p["ke"] * c) * (1 - P) - p["koff"] * P,
            p["km"] * P - p["dm"] * m,
        ]
    )


def _enh_A(p):
    return [[-(p["con"] + p["coff"]), 0, 0], [0, -(p["k0"] + p["koff"]), 0], [0, p["km"], -p["dm"]]]


_add("Enhancer-promoter coupling", "Enhancer contact drives promoter activation", key="enhancer_contact", title="Enhancer-promoter contact and promoter activation",
     category="Gene regulatory networks (logical / kinetic)", equations="dc = con (1 - c) - coff c; dP = (k0 + s ke c)(1 - P) - koff P; dm = km P - dm m",
     upgrade="enhancer contact raises the promoter activation rate  [enhancer-promoter coupling]",
     params={"con": (0.1, 0.5), "coff": (0.1, 0.5), "k0": (0.02, 0.1), "ke": (0.5, 2.0), "koff": (0.2, 0.5), "km": (5.0, 10.0), "dm": (0.1, 0.3), "enh": U},
     upgrade_param="enh", rhs=_enh, y0=lambda p: [0.0, 0.0, 0.0], T=lambda p: 30.0, obs=2,
     exact=lambda p: _lin(_enh_A(p), [p["con"], p["k0"], 0], [0, 0, 0], 30.0, 2), states=["contact", "promoter_on", "mRNA"])  # fmt: skip
_reg("enhancer_contact", _higher(2))


def _lex(t, y, p, s):
    L, X = y
    return np.array([p["kload"] * (1 - L) - p["kul"] * L, (p["kbg"] + s * p["kex"] * L) * (1 - X) - p["kdis"] * X])


_add("3D genome organisation", "Cohesin loop extrusion", key="loop_extrusion", title="Locus contact by cohesin loop extrusion",
     category="Gene regulatory networks (logical / kinetic)", equations="dL = kload (1 - L) - kul L; dX = (kbg + s kex L)(1 - X) - kdis X",
     upgrade="cohesin loop extrusion (halted at CTCF) brings the two loci together  [3D genome]",
     params={"kload": (0.1, 0.5), "kul": (0.05, 0.2), "kbg": (0.01, 0.05), "kex": (0.2, 1.0), "kdis": (0.1, 0.4), "lex": U},
     upgrade_param="lex", rhs=_lex, y0=lambda p: [0.0, 0.0], T=lambda p: 30.0, obs=1,
     exact=lambda p: p["kbg"] / (p["kbg"] + p["kdis"]) * (1 - math.exp(-(p["kbg"] + p["kdis"]) * 30.0)), states=["cohesin_loaded", "contact_probability"])  # fmt: skip
_reg("loop_extrusion", _higher(1))


def _pon(p, s):
    x1, x2 = p["c1"] / p["K1"], p["c2"] / p["K2"]
    w = 1 + s * (p["w"] - 1)
    z = x1 + x2 + w * x1 * x2
    return z / (1 + z)


_add("Regulatory-element grammar", "Thermodynamic promoter model with site cooperativity", key="promoter_grammar", title="Two-site promoter occupancy (Shea-Ackers) with cooperativity",
     category="Gene regulatory networks (logical / kinetic)", equations="Pon = (x1 + x2 + w' x1 x2)/(1 + x1 + x2 + w' x1 x2); w' = 1 + s (w - 1); dm = km Pon - dm m",
     upgrade="favourable spacing/orientation of the two sites gives cooperative binding (w > 1)  [regulatory grammar]",
     params={"c1": (0.2, 1.0), "c2": (0.2, 1.0), "K1": (0.5, 2.0), "K2": (0.5, 2.0), "w": (5.0, 50.0), "km": (5.0, 10.0), "dm": (0.1, 0.3), "coop": U},
     upgrade_param="coop", rhs=lambda t, y, p, s: np.array([p["km"] * _pon(p, s) - p["dm"] * y[0]]), y0=lambda p: [0.0], T=lambda p: 20.0, obs=0,
     exact=lambda p: p["km"] * _pon(p, 0.0) / p["dm"] * (1 - math.exp(-p["dm"] * 20.0)), states=["mRNA"])  # fmt: skip
_reg("promoter_grammar", _higher(0))


def _ase(t, y, p, s):
    return np.array([p["k"] - p["d"] * y[0], p["k"] * (1 - s * p["beta"]) - p["d"] * y[1]])


_add("Cis-regulatory variation", "Allele-specific expression from a cis variant", key="allele_specific", title="Allele-specific expression with a cis-regulatory variant",
     category="Gene regulatory networks (logical / kinetic)", equations="dm_ref = k - d m_ref; dm_alt = k (1 - s beta) - d m_alt  (allelic ratio m_alt/m_ref)",
     upgrade="cis variant in the promoter/enhancer lowers transcription of its own allele only  [cis-regulatory variation]",
     params={"k": (2.0, 10.0), "d": (0.1, 0.5), "beta": (0.2, 0.8), "var": U},
     upgrade_param="var", rhs=_ase, y0=lambda p: [0.0, 0.0], T=lambda p: 20.0, obs=1,
     exact=lambda p: p["k"] / p["d"] * (1 - math.exp(-p["d"] * 20.0)), states=["ref_allele_mRNA", "alt_allele_mRNA"])  # fmt: skip


@property_check(archetype="allele_specific")
def _ase_check(rec, a, p, s, yu):
    ratio = yu[1] / max(yu[0], 1e-12)
    return bool(abs(ratio - (1 - s * p["beta"])) < 1e-6), {"allelic_ratio": float(ratio), "expected": 1 - s * p["beta"]}


def _trans(t, y, p, s):
    T, g = y
    Tp = max(T, 0.0) ** p["n"]  # guard: implicit solvers may probe tiny negative values
    act = Tp / (p["K"] ** p["n"] + Tp)
    return np.array([p["kT"] - p["dT"] * T, p["kg"] * (1 + s * p["a"] * act) - p["dg"] * g])


_add("Trans-regulatory effects", "Diffusible trans-acting factor", key="trans_regulator", title="Target gene under a trans-acting transcription factor",
     category="Gene regulatory networks (logical / kinetic)", equations="dT = kT - dT T; dg = kg (1 + s a T^n/(K^n + T^n)) - dg g",
     upgrade="trans-acting factor (from another locus) activates the target  [trans-regulatory effects]",
     params={"kT": (0.5, 2.0), "dT": (0.2, 0.5), "K": (0.5, 2.0), "n": (1.0, 3.0), "kg": (0.5, 2.0), "a": (2.0, 10.0), "dg": (0.1, 0.3), "tr": U},
     upgrade_param="tr", rhs=_trans, y0=lambda p: [0.0, 0.0], T=lambda p: 30.0, obs=1,
     exact=lambda p: p["kg"] / p["dg"] * (1 - math.exp(-p["dg"] * 30.0)), states=["trans_factor", "target_mRNA"])  # fmt: skip
_reg("trans_regulator", _higher(1))


# Proteins and metabolism ---------------------------------------------------------------------------------------
def _tri(t, y, p, s):
    A, B, C, AB, ABC = y
    v1 = p["k1"] * A * B - p["km1"] * AB
    v2 = s * (p["k2"] * AB * C - p["km2"] * ABC)
    return np.array([-v1, -v1, -v2, v1 - v2, v2])


_add("Protein complex assembly", "Ordered heterotrimer assembly", key="trimer_assembly", title="Ordered assembly: A + B -> AB, AB + C -> ABC",
     category="Receptor / molecular biophysics", equations="v1 = k1 A B - km1 AB; v2 = s (k2 AB C - km2 ABC); dA = dB = -v1; dC = -v2; dAB = v1 - v2; dABC = v2",
     upgrade="ordered recruitment of the third subunit onto the AB intermediate  [complex assembly]",
     params={"k1": (0.5, 2.0), "km1": (0.05, 0.2), "k2": (0.5, 2.0), "km2": (0.01, 0.1), "A0": (1.0, 2.0), "B0": (1.0, 2.0), "C0": (0.5, 1.5), "asm": U},
     upgrade_param="asm", rhs=_tri, y0=lambda p: [p["A0"], p["B0"], p["C0"], 0.0, 0.0], T=lambda p: 20.0, obs=2,
     exact=lambda p: p["C0"], states=["A", "B", "C", "AB", "ABC"])  # fmt: skip


@property_check(archetype="trimer_assembly")
def _tri_check(rec, a, p, s, yu):
    cons = abs(yu[0] + yu[3] + yu[4] - p["A0"]) + abs(yu[2] + yu[4] - p["C0"])
    return bool(cons < 1e-8 and yu[4] > 0), {"conservation_error": float(cons), "trimer": float(yu[4])}


def _ch_A(p, s=0.0):
    f = s * p["phi"]
    return [[-p["k1"], 0, 0], [p["k1"] * (1 - f), -(p["k2"] + p["kl"]), 0], [p["k1"] * f, p["k2"], 0]]


_add("Substrate channeling", "Direct intermediate transfer between enzymes", key="channeling", title="Two-enzyme pathway with substrate channeling",
     category="Kinetic metabolic models", equations="dS = vin - k1 S; dI = (1 - s phi) k1 S - (k2 + kl) I; dP = s phi k1 S + k2 I",
     upgrade="a fraction phi of the intermediate passes directly to enzyme 2, avoiding the bulk pool and its side loss  [substrate channeling]",
     params={"vin": (1.0, 3.0), "k1": (0.5, 2.0), "k2": (0.2, 1.0), "kl": (0.2, 1.0), "phi": (0.3, 0.9), "chan": U},
     upgrade_param="chan", rhs=lambda t, y, p, s: np.array(_ch_A(p, s)) @ y + np.array([p["vin"], 0.0, 0.0]), y0=lambda p: [0.0, 0.0, 0.0], T=lambda p: 20.0, obs=2,
     exact=lambda p: _lin(_ch_A(p), [p["vin"], 0, 0], [0, 0, 0], 20.0, 2), states=["substrate", "intermediate", "product"])  # fmt: skip
_reg("channeling", _higher(2))


def _gsh(t, y, p, s):
    R, G = y
    Gs = (p["Gt"] - G) / 2.0
    return np.array([p["prod"] - p["kox"] * R * G - p["kR"] * R, -p["kox"] * R * G + 2 * (p["k0"] + s * p["kgr"]) * Gs])


_add("Redox-state regulation", "Glutathione redox couple", key="glutathione_redox", title="ROS scavenging by glutathione with glutathione reductase",
     category="Kinetic metabolic models", equations="dROS = prod - kox ROS GSH - kR ROS; dGSH = -kox ROS GSH + 2 (k0 + s kgr) GSSG; GSSG = (Gt - GSH)/2",
     upgrade="NADPH-dependent glutathione reductase regenerates GSH  [redox regulation]",
     params={"prod": (0.5, 2.0), "kox": (0.5, 2.0), "kR": (0.05, 0.2), "Gt": (2.0, 5.0), "k0": (0.01, 0.05), "kgr": (0.5, 2.0), "gr": U},
     upgrade_param="gr", rhs=_gsh, y0=lambda p: [0.0, p["Gt"]], T=lambda p: 30.0, obs=0, states=["ROS", "GSH"])  # fmt: skip
_reg("glutathione_redox", _low(0))


# Organelles, trafficking, condensates, adhesion ----------------------------------------------------------------
def _mam_A(p, s=0.0):
    return [
        [-(p["krel"] + s * p["kmam"]), p["kserca"], 0],
        [p["krel"], -(p["kserca"] + p["kup"] + p["kpm"]), p["kout"]],
        [s * p["kmam"], p["kup"], -p["kout"]],
    ]


_add("Organelle cross-talk", "ER-mitochondria calcium transfer", key="er_mito_calcium", title="ER-mitochondria calcium transfer at contact sites (MAMs)",
     category="Calcium signaling", equations="dER = -(krel + s kmam) ER + kserca c; dc = krel ER - (kserca + kup + kpm) c + kout m; dm = s kmam ER + kup c - kout m",
     upgrade="direct ER-to-mitochondria calcium transfer through IP3R-VDAC-MCU at contact sites  [organelle cross-talk]",
     params={"krel": (0.1, 0.3), "kmam": (0.1, 0.5), "kserca": (0.5, 1.5), "kup": (0.05, 0.2), "kpm": (0.1, 0.3), "kout": (0.1, 0.3), "ER0": (50.0, 100.0), "mam": U},
     upgrade_param="mam", rhs=lambda t, y, p, s: np.array(_mam_A(p, s)) @ y, y0=lambda p: [p["ER0"], 0.1, 0.1], T=lambda p: 10.0, obs=2,
     exact=lambda p: _lin(_mam_A(p), [0, 0, 0], [p["ER0"], 0.1, 0.1], 10.0, 2), states=["ER_Ca", "cytosolic_Ca", "mito_Ca"])  # fmt: skip
_reg("er_mito_calcium", _higher(2))


def _sec_A(p, s=0.0):
    kf = p["kf"] * (1 + s * p["rab"])
    return [[-p["kb"], 0, 0, 0], [p["kb"], -(kf + p["kl"]), 0, 0], [0, kf, -p["kg"], 0], [0, 0, p["kg"], 0]]


_add("Vesicle trafficking", "Secretory pathway cargo flow", key="secretory_pathway", title="ER -> COPII vesicle -> Golgi -> plasma membrane cargo transport",
     category="Other cell signaling (GPCR, cAMP, PI3K/Akt, mTOR, kinases)", equations="dER = -kb ER; dV = kb ER - (kf' + kl) V; dG = kf' V - kg G; dPM = kg G; kf' = kf (1 + s rab)",
     upgrade="Rab GTPase tethering and SNARE pairing raise the vesicle fusion rate  [vesicle trafficking]",
     params={"kb": (0.1, 0.3), "kf": (0.2, 0.6), "kl": (0.05, 0.2), "kg": (0.05, 0.2), "rab": (0.5, 3.0), "C0": (50.0, 100.0), "tether": U},
     upgrade_param="tether", rhs=lambda t, y, p, s: np.array(_sec_A(p, s)) @ y, y0=lambda p: [p["C0"], 0.0, 0.0, 0.0], T=lambda p: 30.0, obs=3,
     exact=lambda p: _lin(_sec_A(p), [0, 0, 0, 0], [p["C0"], 0.0, 0.0, 0.0], 30.0, 3), states=["ER_cargo", "vesicles", "Golgi", "plasma_membrane"])  # fmt: skip
_reg("secretory_pathway", _higher(3))


def _cond(t, y, p, s):
    c, D = y
    flux = s * p["kin"] * max(c - p["csat"], 0.0)  # c relaxes to csat from above and never crosses it
    return np.array([-flux, flux])


_add("Intracellular phase separation", "Condensate formation above the saturation concentration", key="condensate_csat", title="Biomolecular condensate with saturation-concentration buffering",
     category="Receptor / molecular biophysics", equations="flux = s kin max(c - csat, 0); dc = -flux; dD = flux  (dilute phase buffered at csat)",
     upgrade="multivalent interactions drive phase separation above csat; the dilute phase is buffered at csat  [phase separation]",
     params={"kin": (0.5, 2.0), "csat": (1.0, 3.0), "c0": (4.0, 8.0), "llps": U},
     upgrade_param="llps", rhs=_cond, y0=lambda p: [p["c0"], 0.0], T=lambda p: 20.0, obs=0, n_ref=8000, tol=1e-4, exact=lambda p: p["c0"],
     states=["dilute_conc", "dense_phase_amount"])  # fmt: skip


@property_check(archetype="condensate_csat")
def _cond_check(rec, a, p, s, yu):
    ok = yu[0] < p["c0"] and yu[0] >= p["csat"] - 1e-6 and abs(yu[0] + yu[1] - p["c0"]) < 1e-8
    return bool(ok), {"dilute": float(yu[0]), "csat": p["csat"], "dense": float(yu[1])}


def _koff(p, B, s):
    x = p["F"] / max(B, 0.05)
    slip = math.exp(x / p["fb"])
    catch = p["A"] * math.exp(-x / p["fc"]) + (1 - p["A"]) * math.exp(x / p["fb2"])
    return p["k0"] * ((1 - s) * slip + s * catch)


_add("Cell-matrix adhesion", "Integrin catch bonds under force", key="integrin_catch_bond", title="Integrin-ligand adhesion under force: slip to catch-slip bonds",
     category="Receptor / molecular biophysics", equations="dB = kon (1 - B) - koff(f) B; f = F/B; slip koff = k0 e^(f/fb); catch-slip koff = k0 [A e^(-f/fc) + (1 - A) e^(f/fb2)], fb2 > fb",
     upgrade="catch-slip bonds: moderate force prolongs integrin bond lifetime  [cell-matrix adhesion]",
     params={"kon": (1.0, 3.0), "k0": (0.2, 0.5), "F": (0.05, 0.2), "fb": (0.5, 1.0), "fb2": (1.5, 3.0), "fc": (0.2, 0.5), "A": (0.6, 0.9), "catch": U},
     upgrade_param="catch", rhs=lambda t, y, p, s: np.array([p["kon"] * (1 - y[0]) - _koff(p, y[0], s) * y[0]]), y0=lambda p: [0.5], T=lambda p: 10.0, obs=0,
     states=["bound_fraction"])  # fmt: skip
_reg("integrin_catch_bond", _higher(0))

PACK_KEYS = [a.key for a in PACK]
