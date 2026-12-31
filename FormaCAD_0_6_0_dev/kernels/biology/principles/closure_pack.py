"""Closure pack: dedicated models for open concepts 1-700 of the capability catalogue.

Same form as the other packs (base at s = 0, mechanism as the upgrade, exact or Radau reference, property check V6).
Generic parameter ranges; calibrate before use.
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


def _add(area: str, concept: str, **kw) -> BioArch:
    kw.setdefault("tol", 1e-5)
    kw.setdefault("n_ref", 4000)
    kw.setdefault("area", "A2")
    a = BioArch(**kw)
    PACK.append(a)
    SHOW_BY_KEY[a.key] = a
    META[a.key] = {"prize": f"Closure pack: {area}", "concept": concept}
    return a


def _hi(idx):
    def chk(rec, a, p, s, yu):
        yb = _base_end(a, p)
        return bool(yu[idx] >= yb[idx] * (1 - 1e-9) - 1e-9), {"base": float(yb[idx]), "upgraded": float(yu[idx])}

    return chk


def _lo(idx):
    return lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, idx)


def _reg(key, chk):
    property_check(archetype=key)(chk)


def _linear(
    key,
    area,
    concept,
    title,
    category,
    equations,
    upgrade,
    params,
    up,
    A_of,
    b_of,
    y0_of,
    T,
    obs,
    states,
    chk,
    positive=True,
):
    """Linear model dy = A(p, s) y + b(p, s); exact base by matrix exponential."""
    _add(area, concept, key=key, title=title, category=category, equations=equations, upgrade=upgrade, params=params, upgrade_param=up,
         rhs=lambda t, y, p, s: np.asarray(A_of(p, s), float) @ y + np.asarray(b_of(p, s), float), y0=y0_of, T=lambda p: T, obs=obs,
         exact=lambda p: _lin(A_of(p, 0.0), b_of(p, 0.0), y0_of(p), T, obs), states=states, positive=positive)  # fmt: skip
    _reg(key, chk)


# RNA ------------------------------------------------------------------------------------------------------------
_linear(
    "isoform_choice",
    "RNA biology",
    "Alternative splice-site choice",
    "Alternative splicing: isoform choice by a splicing regulator",
    "Gene regulatory networks (logical / kinetic)",
    "dPre = tx - (k1' + k2 + dp) Pre; dI1 = k1' Pre - d I1; dI2 = k2 Pre - d I2; k1' = k1 (1 + s sr)",
    "SR-protein binding to an exonic enhancer favours isoform 1  [alternative splicing]",
    {
        "tx": (5.0, 10.0),
        "k1": (0.2, 0.6),
        "k2": (0.2, 0.6),
        "sr": (1.0, 4.0),
        "dp": (0.05, 0.1),
        "d": (0.05, 0.2),
        "srp": U,
    },
    "srp",
    lambda p, s: [
        [-(p["k1"] * (1 + s * p["sr"]) + p["k2"] + p["dp"]), 0, 0],
        [p["k1"] * (1 + s * p["sr"]), -p["d"], 0],
        [p["k2"], 0, -p["d"]],
    ],
    lambda p, s: [p["tx"], 0, 0],
    lambda p: [0.0, 0.0, 0.0],
    30.0,
    1,
    ["pre_mRNA", "isoform_1", "isoform_2"],
    _hi(1),
)

_linear(
    "nmd_decay",
    "RNA biology",
    "Nonsense-mediated decay",
    "mRNA with a premature termination codon under NMD",
    "Gene regulatory networks (logical / kinetic)",
    "dm = tx - (d + s knmd) m  (first pioneer round of translation triggers decay)",
    "NMD: UPF1-dependent decay of PTC-containing mRNA  [RNA surveillance]",
    {"tx": (2.0, 10.0), "d": (0.05, 0.2), "knmd": (0.2, 1.0), "nmd": U},
    "nmd",
    lambda p, s: [[-(p["d"] + s * p["knmd"])]],
    lambda p, s: [p["tx"]],
    lambda p: [0.0],
    20.0,
    0,
    ["mRNA"],
    _lo(0),
)

_linear(
    "circrna_backsplice",
    "RNA biology",
    "Circular RNA biogenesis",
    "Back-splicing to circular RNA competing with linear splicing",
    "Gene regulatory networks (logical / kinetic)",
    "dPre = tx - (kl + s kb + dp) Pre; dLin = kl Pre - dl Lin; dCirc = s kb Pre - dc Circ (dc << dl)",
    "back-splicing promoted by flanking inverted repeats; exonuclease-resistant circRNA  [circular RNA]",
    {
        "tx": (5.0, 10.0),
        "kl": (0.5, 1.0),
        "kb": (0.05, 0.2),
        "dp": (0.05, 0.1),
        "dl": (0.1, 0.3),
        "dc": (0.005, 0.02),
        "bs": U,
    },
    "bs",
    lambda p, s: [[-(p["kl"] + s * p["kb"] + p["dp"]), 0, 0], [p["kl"], -p["dl"], 0], [s * p["kb"], 0, -p["dc"]]],
    lambda p, s: [p["tx"], 0, 0],
    lambda p: [0.0, 0.0, 0.0],
    50.0,
    1,
    ["pre_mRNA", "linear_mRNA", "circRNA"],
    _lo(1),
)

_linear(
    "m6a_decay",
    "RNA biology",
    "N6-methyladenosine regulation",
    "m6A writer/eraser cycle and YTHDF2-mediated decay",
    "Gene regulatory networks (logical / kinetic)",
    "dU = tx - (kw + du) U + ke M; dM = kw U - (ke + du + s kyth) M",
    "YTHDF2 reader recruits decay machinery to methylated transcripts  [RNA methylation]",
    {"tx": (2.0, 8.0), "kw": (0.2, 0.8), "ke": (0.05, 0.3), "du": (0.05, 0.2), "kyth": (0.2, 1.0), "yth": U},
    "yth",
    lambda p, s: [[-(p["kw"] + p["du"]), p["ke"]], [p["kw"], -(p["ke"] + p["du"] + s * p["kyth"])]],
    lambda p, s: [p["tx"], 0],
    lambda p: [0.0, 0.0],
    30.0,
    1,
    ["unmethylated", "m6A_methylated"],
    _lo(1),
)


# Proteins -------------------------------------------------------------------------------------------------------
def _crowd(t, y, p, s):
    C = y[0]
    gam = math.exp(s * p["phi"] * p["g"])  # excluded-volume activity coefficient (scaled-particle form, lumped)
    A, B = p["A0"] - C, p["B0"] - C
    return np.array([p["kon"] * gam * A * B - p["koff"] * C])


_add("protein science", "Macromolecular crowding", key="crowding_binding", title="Association under macromolecular crowding (excluded volume)",
     category="Receptor / molecular biophysics", equations="dC = kon gamma (A0 - C)(B0 - C) - koff C; gamma = exp(s phi g)",
     upgrade="excluded volume of crowders raises the effective association (activity coefficient)  [crowding]",
     params={"kon": (0.5, 2.0), "koff": (0.2, 1.0), "A0": (1.0, 2.0), "B0": (1.0, 2.0), "phi": (0.2, 0.4), "g": (2.0, 5.0), "crowd": U},
     upgrade_param="crowd", rhs=_crowd, y0=lambda p: [0.0], T=lambda p: 10.0, obs=0, states=["complex"])  # fmt: skip
_reg("crowding_binding", _hi(0))

_linear(
    "chaperonin_cycle",
    "protein science",
    "Chaperonin reaction cycle",
    "GroEL/GroES encapsulation cycle",
    "Receptor / molecular biophysics",
    "dU = -(kf + s kb) U + kr E (1 - f); dE = s kb U - kr E; dN = kf U + kr f E  (E encapsulated)",
    "ATP-driven encapsulation in the GroEL-GroES cage (folding in isolation)  [chaperonin]",
    {"kf": (0.01, 0.05), "kb": (0.5, 2.0), "kr": (0.1, 0.3), "f": (0.3, 0.7), "cage": U},
    "cage",
    lambda p, s: [
        [-(p["kf"] + s * p["kb"]), p["kr"] * (1 - p["f"]), 0],
        [s * p["kb"], -p["kr"], 0],
        [p["kf"], p["kr"] * p["f"], 0],
    ],
    lambda p, s: [0, 0, 0],
    lambda p: [1.0, 0.0, 0.0],
    30.0,
    2,
    ["unfolded", "encapsulated", "native"],
    _hi(2),
)

_linear(
    "sumo_cycle",
    "protein science",
    "SUMOylation",
    "SUMO conjugation-deconjugation cycle",
    "Other cell signaling (GPCR, cAMP, PI3K/Akt, mTOR, kinases)",
    "dS0 = -(kc' ) S0 + kd S1; dS1 = kc' S0 - kd S1; kc' = kc (1 + s e3)",
    "SUMO E3 ligase raises conjugation of the target  [SUMOylation]",
    {"kc": (0.05, 0.2), "kd": (0.1, 0.5), "e3": (1.0, 5.0), "lig": U},
    "lig",
    lambda p, s: [[-p["kc"] * (1 + s * p["e3"]), p["kd"]], [p["kc"] * (1 + s * p["e3"]), -p["kd"]]],
    lambda p, s: [0, 0],
    lambda p: [1.0, 0.0],
    20.0,
    1,
    ["unmodified", "SUMOylated"],
    _hi(1),
)


# Genome ---------------------------------------------------------------------------------------------------------
def _dsb(t, y, p, s):
    D, H, N = y
    khr = p["khr"] * (p["fs"] + s * p["g2"])  # HR licensed in S/G2 (resection, sister template)
    return np.array([-(p["knhej"] + khr) * D, khr * D, p["knhej"] * D])


_add("genome regulation", "DNA double-strand break repair pathway choice", key="dsb_repair_choice", title="DSB repair: NHEJ vs homologous recombination by cell-cycle phase",
     category="Cell cycle", equations="dDSB = -(knhej + khr') DSB; dHR = khr' DSB; dNHEJ = knhej DSB; khr' = khr (fs + s g2)",
     upgrade="S/G2 phase: end resection and sister-chromatid template enable HR  [DNA repair]",
     params={"knhej": (0.2, 0.6), "khr": (0.2, 0.8), "fs": (0.05, 0.2), "g2": (0.5, 1.0), "D0": (10.0, 40.0), "phase": U},
     upgrade_param="phase", rhs=_dsb, y0=lambda p: [p["D0"], 0.0, 0.0], T=lambda p: 10.0, obs=1,
     exact=lambda p: p["D0"] * p["khr"] * p["fs"] / (p["knhej"] + p["khr"] * p["fs"]) * (1 - math.exp(-(p["knhej"] + p["khr"] * p["fs"]) * 10.0)),
     states=["DSB", "repaired_HR", "repaired_NHEJ"])  # fmt: skip
_reg("dsb_repair_choice", _hi(1))


def _telo(t, y, p, s):
    L = y[0]
    return np.array([-p["loss"] + s * p["ktel"] * p["Lc"] / (p["Lc"] + max(L, 0.0))])


_add("cell biology", "Telomerase activity", key="telomerase", title="Telomere length homeostasis by telomerase",
     category="Cell cycle", equations="dL = -loss + s ktel Lc/(Lc + L)  (telomerase preferentially extends short telomeres)",
     upgrade="telomerase extension, length-dependent (shelterin counting)  [telomere biology]",
     params={"loss": (0.05, 0.1), "ktel": (0.1, 0.3), "Lc": (2.0, 5.0), "L0": (8.0, 12.0), "tel": U},
     upgrade_param="tel", rhs=_telo, y0=lambda p: [p["L0"]], T=lambda p: 50.0, obs=0, exact=lambda p: p["L0"] - p["loss"] * 50.0, positive=False, states=["telomere_length_kb"])  # fmt: skip
_reg("telomerase", _hi(0))


# Oncology -------------------------------------------------------------------------------------------------------
def _lq(t, y, p, s):
    N = y[0]
    D = p["d"] * s
    kill = (p["alpha"] * D + p["beta"] * D * D) * p["frac"]  # per day, fractions delivered at rate frac/day
    return np.array([p["g"] * N * (1 - N / p["K"]) - kill * N])


_add("oncology", "Radiotherapy response (linear-quadratic)", key="lq_radiotherapy", title="Tumour growth with fractionated radiotherapy (linear-quadratic)",
     category="Tumor growth & oncology", equations="dN = g N (1 - N/K) - (alpha d + beta d^2) f N  (d = dose per fraction, f = fractions per day)",
     upgrade="linear-quadratic cell kill from fractionated irradiation  [radiation oncology]",
     params={"g": (0.05, 0.2), "K": (1e3, 1e4), "alpha": (0.1, 0.4), "beta": (0.01, 0.05), "d": (1.8, 2.2), "frac": (0.7, 1.0), "N0": (100.0, 500.0), "rt": U},
     upgrade_param="rt", rhs=_lq, y0=lambda p: [p["N0"]], T=lambda p: 30.0, obs=0,
     exact=lambda p: p["K"] / (1 + (p["K"] / p["N0"] - 1) * math.exp(-p["g"] * 30.0)), states=["tumour_cells"])  # fmt: skip
_reg("lq_radiotherapy", _lo(0))


def _adapt(t, y, p, s):
    S, R = y
    tot = S + R
    dose = (1 - s) + s * tot / (tot + p["Kd"])  # continuous MTD (s=0) vs burden-adaptive dosing (s=1)
    return np.array([p["rS"] * S * (1 - tot / p["K"]) - p["kd"] * dose * S, p["rR"] * R * (1 - tot / p["K"])])


_add("oncology", "Adaptive treatment scheduling", key="adaptive_therapy", title="Adaptive therapy: sensitive-resistant competition under burden-adaptive dosing",
     category="Tumor growth & oncology", equations="dS = rS S (1 - (S+R)/K) - kd u S; dR = rR R (1 - (S+R)/K); u = (1 - s) + s (S+R)/(S+R+Kd)",
     upgrade="dose reduced as burden falls, keeping sensitive cells to suppress resistant ones  [adaptive therapy]",
     params={"rS": (0.03, 0.06), "rR": (0.015, 0.03), "K": (1.0, 1.0), "kd": (0.08, 0.15), "Kd": (0.1, 0.3), "S0": (0.4, 0.6), "R0": (0.005, 0.02), "ada": U},
     upgrade_param="ada", rhs=_adapt, y0=lambda p: [p["S0"], p["R0"]], T=lambda p: 200.0, obs=1, n_ref=6000, states=["sensitive", "resistant"])  # fmt: skip
_reg("adaptive_therapy", _lo(1))


# Pharmacology ---------------------------------------------------------------------------------------------------
def _op_eff(p, s):
    tau = p["tau"] * (1 - s * p["part"])  # partial agonist: lower efficacy (transducer ratio)
    A = p["A"] / p["KA"]
    return p["Em"] * tau * A / (1 + A * (1 + tau))


_add("pharmacology", "Partial agonism (operational model)", key="partial_agonist", title="Black-Leff operational model: full to partial agonist",
     category="Receptor / molecular biophysics", equations="E* = Em tau' [A]/KA / (1 + [A]/KA (1 + tau')); dE = k (E* - E); tau' = tau (1 - s part)",
     upgrade="lower intrinsic efficacy (transducer ratio) of a partial agonist  [receptor pharmacology]",
     params={"Em": (80.0, 100.0), "tau": (5.0, 20.0), "part": (0.7, 0.95), "A": (0.5, 5.0), "KA": (0.5, 2.0), "k": (0.5, 2.0), "pa": U},
     upgrade_param="pa", rhs=lambda t, y, p, s: np.array([p["k"] * (_op_eff(p, s) - y[0])]), y0=lambda p: [0.0], T=lambda p: 10.0, obs=0,
     exact=lambda p: _op_eff(p, 0.0) * (1 - math.exp(-p["k"] * 10.0)), states=["response"])  # fmt: skip
_reg("partial_agonist", _lo(0))


def _biased(t, y, p, s):
    A = p["A"] / p["KA"]
    t1, t2 = p["tauG"], p["tauB"] * (1 - s * p["bias"])
    eG = t1 * A / (1 + A * (1 + t1))
    eB = t2 * A / (1 + A * (1 + t2))
    return np.array([p["k"] * (eG - y[0]), p["k"] * (eB - y[1])])


_add("pharmacology", "Biased agonism", key="biased_agonism", title="Biased agonism: G-protein vs beta-arrestin pathway efficacy",
     category="Other cell signaling (GPCR, cAMP, PI3K/Akt, mTOR, kinases)", equations="E_i* = tau_i [A]/KA / (1 + [A]/KA (1 + tau_i)); tauB' = tauB (1 - s bias); dE_i = k (E_i* - E_i)",
     upgrade="ligand bias lowers beta-arrestin efficacy while G-protein signalling is kept  [biased agonism]",
     params={"A": (0.5, 5.0), "KA": (0.5, 2.0), "tauG": (2.0, 10.0), "tauB": (2.0, 10.0), "bias": (0.6, 0.95), "k": (0.5, 2.0), "bi": U},
     upgrade_param="bi", rhs=_biased, y0=lambda p: [0.0, 0.0], T=lambda p: 10.0, obs=1, states=["G_protein_response", "arrestin_response"])  # fmt: skip


@property_check(archetype="biased_agonism")
def _biased_chk(rec, a, p, s, yu):
    yb = _base_end(a, p)
    return bool(yu[1] <= yb[1] + 1e-9 and abs(yu[0] - yb[0]) < 1e-9), {
        "G_base": float(yb[0]),
        "G_up": float(yu[0]),
        "arr_base": float(yb[1]),
        "arr_up": float(yu[1]),
    }


def _bbb(t, y, p, s):
    Cp, Cb = y
    return np.array([-p["kel"] * Cp, p["PS"] * (Cp - Cb / p["fu_b"]) / p["Vb"] - s * p["kpgp"] * Cb])


_add("pharmacology", "Blood-brain barrier efflux", key="bbb_efflux", title="Blood-brain barrier permeation with P-glycoprotein efflux",
     category="PK/PD & PBPK", equations="dCp = -kel Cp; dCb = PS (Cp - Cb/fu_b)/Vb - s kpgp Cb", upgrade="P-gp efflux at the BBB lowers brain exposure  [neuropharmacology]",
     params={"kel": (0.1, 0.3), "PS": (0.5, 2.0), "fu_b": (0.2, 0.8), "Vb": (1.0, 1.5), "kpgp": (0.5, 2.0), "C0": (5.0, 20.0), "pgp": U},
     upgrade_param="pgp", rhs=_bbb, y0=lambda p: [p["C0"], 0.0], T=lambda p: 12.0, obs=1,
     exact=lambda p: _lin([[-p["kel"], 0], [p["PS"] / p["Vb"], -p["PS"] / (p["fu_b"] * p["Vb"])]], [0, 0], [p["C0"], 0.0], 12.0, 1), states=["plasma", "brain"])  # fmt: skip
_reg("bbb_efflux", _lo(1))

_linear(
    "liposome_release",
    "pharmacology",
    "Liposomal drug release",
    "Liposomal drug release with triggered (thermosensitive) release",
    "PK/PD & PBPK",
    "dE = -(kr + s ktr + kcl) E; dF = (kr + s ktr) E - kf F  (E encapsulated, F free)",
    "triggered release (e.g. mild hyperthermia) raises the release rate  [liposomal delivery]",
    {"kr": (0.01, 0.05), "ktr": (0.2, 1.0), "kcl": (0.02, 0.08), "kf": (0.3, 1.0), "D": (50.0, 100.0), "trig": U},
    "trig",
    lambda p, s: [[-(p["kr"] + s * p["ktr"] + p["kcl"]), 0], [p["kr"] + s * p["ktr"], -p["kf"]]],
    lambda p, s: [0, 0],
    lambda p: [p["D"], 0.0],
    6.0,
    1,
    ["encapsulated", "free_drug"],
    _hi(1),
)


# Mitochondria and metabolism ------------------------------------------------------------------------------------
def _mito(t, y, p, s):
    psi, atp = y
    pump = p["jp"]
    leak = (p["kl"] + s * p["ucp"]) * psi
    syn = p["ks"] * psi * (1 - atp / p["Amax"])
    return np.array([(pump - leak - syn) / p["Cm"], p["ny"] * syn - p["kuse"] * atp])


_add("bioenergetics", "Mitochondrial membrane potential and proton gradient", key="mito_potential", title="Chemiosmotic membrane potential with proton leak (uncoupling)",
     category="Kinetic metabolic models", equations="Cm dpsi = Jpump - (kl + s ucp) psi - ks psi (1 - ATP/Amax); dATP = n ks psi (1 - ATP/Amax) - kuse ATP",
     upgrade="uncoupling protein (UCP1) proton leak dissipates the gradient  [bioenergetics]",
     params={"jp": (5.0, 10.0), "kl": (0.01, 0.03), "ucp": (0.02, 0.08), "ks": (0.02, 0.05), "Amax": (5.0, 10.0), "Cm": (1.0, 2.0), "ny": (0.5, 1.0), "kuse": (0.1, 0.3), "unc": U},
     upgrade_param="unc", rhs=_mito, y0=lambda p: [100.0, 1.0], T=lambda p: 50.0, obs=0, states=["membrane_potential_mV", "ATP"])  # fmt: skip
_reg("mito_potential", _lo(0))


def _nad(t, y, p, s):
    nadh = y[0]
    nad = p["T"] - nadh
    return np.array([p["kg"] * nad / (p["Kg"] + nad) - (p["kox"] + s * p["kldh"]) * nadh / (p["Ko"] + nadh)])


_add("bioenergetics", "NAD+/NADH balance", key="nad_redox", title="NAD+/NADH balance: glycolytic reduction vs respiratory and LDH reoxidation",
     category="Kinetic metabolic models", equations="dNADH = kg NAD/(Kg + NAD) - (kox + s kldh) NADH/(Ko + NADH); NAD = T - NADH",
     upgrade="lactate dehydrogenase regenerates NAD+ (fermentative reoxidation)  [redox metabolism]",
     params={"kg": (1.0, 3.0), "Kg": (0.2, 0.5), "kox": (0.5, 2.0), "kldh": (0.5, 2.0), "Ko": (0.1, 0.3), "T": (1.0, 2.0), "ldh": U},
     upgrade_param="ldh", rhs=_nad, y0=lambda p: [0.5 * p["T"]], T=lambda p: 20.0, obs=0, states=["NADH"])  # fmt: skip
_reg("nad_redox", _lo(0))


def _hetero(t, y, p, s):
    h = y[0]
    return np.array([s * p["sel"] * h * (1 - h) - p["mut"] * h])


_add("bioenergetics", "Mitochondrial heteroplasmy", key="heteroplasmy", title="Heteroplasmy dynamics with selection against mutant mtDNA",
     category="Kinetic metabolic models", equations="dh = s sel h (1 - h) - mut h  (sel < 0: purifying selection by mitophagy)",
     upgrade="selection on mutant mtDNA (e.g. mitophagy of depolarised mitochondria)  [mitochondrial genetics]",
     params={"sel": (-0.2, -0.05), "mut": (0.0, 0.001), "h0": (0.3, 0.7), "selon": U},
     upgrade_param="selon", rhs=_hetero, y0=lambda p: [p["h0"]], T=lambda p: 50.0, obs=0, exact=lambda p: p["h0"] * math.exp(-p["mut"] * 50.0), states=["heteroplasmy"])  # fmt: skip
_reg("heteroplasmy", _lo(0))


def _srebp(t, y, p, s):
    S, F = y
    return np.array(
        [p["ks"] / (1 + (F / p["Kf"]) ** p["n"]) * (1 + s * p["ins"]) - p["ds"] * S, p["kf"] * S - p["df"] * F]
    )


_add("lipid metabolism", "Lipogenesis regulation", key="srebp_lipogenesis", title="SREBP-1c lipogenesis with product feedback and insulin",
     category="Kinetic metabolic models", equations="dSREBP = ks/(1 + (FA/Kf)^n) (1 + s ins) - ds SREBP; dFA = kf SREBP - df FA",
     upgrade="insulin (mTORC1) activates SREBP-1c processing  [lipogenesis]",
     params={"ks": (1.0, 2.0), "Kf": (1.0, 3.0), "n": (1.0, 3.0), "ins": (1.0, 3.0), "ds": (0.2, 0.5), "kf": (0.5, 1.0), "df": (0.1, 0.3), "ins_on": U},
     upgrade_param="ins_on", rhs=_srebp, y0=lambda p: [0.0, 0.0], T=lambda p: 40.0, obs=1, states=["SREBP_1c", "fatty_acid"])  # fmt: skip
_reg("srebp_lipogenesis", _hi(1))

_linear(
    "lipid_droplet",
    "lipid metabolism",
    "Lipid-droplet dynamics",
    "Lipid-droplet triglyceride storage and lipolysis",
    "Kinetic metabolic models",
    "dFA = J - (kest + kox) FA + (kl' ) TG; dTG = kest FA - kl' TG; kl' = kl (1 + s atgl)",
    "ATGL/HSL lipolysis (beta-adrenergic stimulation) mobilises droplet triglyceride  [lipid droplets]",
    {
        "J": (1.0, 3.0),
        "kest": (0.5, 1.0),
        "kox": (0.2, 0.5),
        "kl": (0.05, 0.15),
        "atgl": (1.0, 5.0),
        "TG0": (10.0, 30.0),
        "lip": U,
    },
    "lip",
    lambda p, s: [
        [-(p["kest"] + p["kox"]), p["kl"] * (1 + s * p["atgl"])],
        [p["kest"], -p["kl"] * (1 + s * p["atgl"])],
    ],
    lambda p, s: [p["J"], 0],
    lambda p: [0.0, p["TG0"]],
    24.0,
    1,
    ["free_fatty_acid", "droplet_TG"],
    _lo(1),
)


# Physiology -----------------------------------------------------------------------------------------------------
def _thermo(t, y, p, s):
    T = y[0]
    sweat = s * p["ksw"] * max(T - p["Tset"], 0.0)
    return np.array([(p["M"] - p["h"] * (T - p["Ta"]) - sweat) / p["C"]])


_add("physiology", "Human thermoregulation", key="thermoregulation", title="Core temperature balance with sweating",
     category="Integrative physiology", equations="C dT = M - h (T - Ta) - s ksw max(T - Tset, 0)", upgrade="evaporative heat loss by sweating above the set point  [thermoregulation]",
     params={"M": (100.0, 400.0), "h": (5.0, 10.0), "Ta": (30.0, 38.0), "Tset": (36.8, 37.2), "ksw": (100.0, 300.0), "C": (200.0, 300.0), "T0": (37.0, 37.0), "sw": U},
     upgrade_param="sw", rhs=_thermo, y0=lambda p: [p["T0"]], T=lambda p: 120.0, obs=0, positive=True,
     exact=lambda p: (p["Ta"] + p["M"] / p["h"]) + (p["T0"] - p["Ta"] - p["M"] / p["h"]) * math.exp(-p["h"] / p["C"] * 120.0), states=["core_temperature_C"])  # fmt: skip
_reg("thermoregulation", _lo(0))


def _acid(t, y, p, s):
    pco2 = y[0]
    return np.array([p["vco2"] - p["kv"] * (1 + s * p["hv"]) * pco2])


def _ph(pco2, p):
    return 6.1 + math.log10(p["HCO3"] / (0.0307 * pco2))


_add("physiology", "Acid-base homeostasis", key="acid_base", title="Respiratory compensation of acid-base balance (Henderson-Hasselbalch)",
     category="Integrative physiology", equations="dPaCO2 = VCO2 - kv (1 + s hv) PaCO2; pH = 6.1 + log10(HCO3/(0.0307 PaCO2))",
     upgrade="chemoreceptor-driven hyperventilation lowers PaCO2 (respiratory compensation)  [acid-base]",
     params={"vco2": (8.0, 12.0), "kv": (0.2, 0.3), "hv": (0.2, 0.6), "HCO3": (12.0, 20.0), "P0": (40.0, 40.0), "comp": U},
     upgrade_param="comp", rhs=_acid, y0=lambda p: [p["P0"]], T=lambda p: 20.0, obs=0,
     exact=lambda p: p["vco2"] / p["kv"] + (p["P0"] - p["vco2"] / p["kv"]) * math.exp(-p["kv"] * 20.0), states=["PaCO2_mmHg"])  # fmt: skip


@property_check(archetype="acid_base")
def _acid_chk(rec, a, p, s, yu):
    yb = _base_end(a, p)
    return bool(_ph(yu[0], p) >= _ph(yb[0], p) - 1e-12), {"pH_base": _ph(yb[0], p), "pH_compensated": _ph(yu[0], p)}


def _liver(t, y, p, s):
    M = y[0]
    return np.array([p["r"] * (1 + s * p["gf"]) * M * (1 - M / p["Mt"])])


_add("physiology", "Liver regeneration", key="liver_regeneration", title="Liver mass recovery after partial hepatectomy",
     category="Integrative physiology", equations="dM = r (1 + s gf) M (1 - M/Mtarget)", upgrade="growth-factor (HGF/IL-6) priming accelerates regeneration  [hepatology]",
     params={"r": (0.1, 0.3), "gf": (0.3, 1.0), "Mt": (1.4, 1.6), "M0": (0.4, 0.6), "prime": U},
     upgrade_param="prime", rhs=_liver, y0=lambda p: [p["M0"]], T=lambda p: 14.0, obs=0,
     exact=lambda p: p["Mt"] / (1 + (p["Mt"] / p["M0"] - 1) * math.exp(-p["r"] * 14.0)), states=["liver_mass_kg"])  # fmt: skip
_reg("liver_regeneration", _hi(0))


# Plants ---------------------------------------------------------------------------------------------------------
def _farq(ci, p, s):
    gs = p["Gs"] * (1 - s * 0.8)  # CO2 compensation point: C4 concentrating mechanism lowers it
    wc = p["Vc"] * (ci - gs) / (ci + p["Kc"] * (1 + p["O"] / p["Ko"]))
    wj = p["J"] * (ci - gs) / (4 * ci + 8 * gs)
    return min(wc, wj) - p["Rd"]


def _ps(t, y, p, s):
    ci = p["Ci"] * (1 + s * (p["conc"] - 1))  # bundle-sheath CO2 concentration in C4
    return np.array([max(_farq(ci, p, s), -p["Rd"]) - p["kc"] * y[0]])


_add("plant biology", "C3 and C4 photosynthesis", key="farquhar_c3c4", title="Farquhar-von Caemmerer-Berry photosynthesis: C3 to C4",
     category="Plant biology & photosynthesis", equations="A = min(Wc, Wj) - Rd (FvCB); Wc = Vc (Ci - G*)/(Ci + Kc (1 + O/Ko)); Wj = J (Ci - G*)/(4 Ci + 8 G*); dCarb = A - kc Carb",
     upgrade="C4 CO2-concentrating mechanism raises bundle-sheath CO2 and suppresses photorespiration  [photosynthesis]",
     params={"Vc": (50.0, 100.0), "J": (100.0, 200.0), "Kc": (250.0, 300.0), "Ko": (150.0, 200.0), "O": (200.0, 210.0), "Gs": (40.0, 45.0), "Rd": (0.5, 1.5),
             "Ci": (150.0, 250.0), "conc": (3.0, 8.0), "kc": (0.05, 0.1), "c4": U},
     upgrade_param="c4", rhs=_ps, y0=lambda p: [0.0], T=lambda p: 10.0, obs=0,
     exact=lambda p: max(_farq(p["Ci"], p, 0.0), -p["Rd"]) / p["kc"] * (1 - math.exp(-p["kc"] * 10.0)), positive=False, states=["carbon_assimilated"])  # fmt: skip
_reg("farquhar_c3c4", _hi(0))


def _hydro(t, y, p, s):
    G = y[0]
    psi = p["psi"] - s * p["dpsi"]  # drought lowers water potential
    rate = max(psi - p["psib"], 0.0) / p["theta"]
    return np.array([rate * (1 - G)])


_add("plant biology", "Seed germination (hydrotime)", key="hydrotime_germination", title="Hydrotime germination model with water stress",
     category="Plant biology & photosynthesis", equations="dG = (psi' - psib)/theta_H (1 - G); psi' = psi - s dpsi", upgrade="soil water deficit lowers water potential and slows germination  [seed biology]",
     params={"psi": (0.0, 0.0), "psib": (-1.2, -0.8), "theta": (20.0, 60.0), "dpsi": (0.3, 0.6), "dry": U},
     upgrade_param="dry", rhs=_hydro, y0=lambda p: [0.0], T=lambda p: 48.0, obs=0,
     exact=lambda p: 1 - math.exp(-(p["psi"] - p["psib"]) / p["theta"] * 48.0), states=["germinated_fraction"])  # fmt: skip
_reg("hydrotime_germination", _lo(0))


def _nfix(t, y, p, s):
    O2, N = y
    return np.array(
        [
            p["kin"] * (p["O2ext"] - O2) - (p["kresp"] + s * p["klb"]) * O2,
            p["vn"] / (1 + (O2 / p["Ki"]) ** 2) - p["dn"] * N,
        ]
    )


_add("plant biology", "Nitrogen fixation", key="nitrogen_fixation", title="Nodule nitrogenase activity with leghaemoglobin oxygen buffering",
     category="Plant biology & photosynthesis", equations="dO2 = kin (O2ext - O2) - (kresp + s klb) O2; dNH3 = vn/(1 + (O2/Ki)^2) - dn NH3",
     upgrade="leghaemoglobin binds O2 and protects O2-sensitive nitrogenase  [symbiotic nitrogen fixation]",
     params={"kin": (0.5, 1.0), "O2ext": (200.0, 250.0), "kresp": (1.0, 3.0), "klb": (5.0, 20.0), "vn": (5.0, 10.0), "Ki": (10.0, 30.0), "dn": (0.1, 0.3), "lb": U},
     upgrade_param="lb", rhs=_nfix, y0=lambda p: [0.0, 0.0], T=lambda p: 20.0, obs=1, states=["nodule_O2", "fixed_N"])  # fmt: skip
_reg("nitrogen_fixation", _hi(1))


def _xylem(t, y, p, s):
    W = y[0]  # leaf water content
    psi_leaf = p["psi_s"] - (p["W0"] - W) / p["cap"]
    k = p["kx"] * (1 - s * p["emb"] * (1 - math.exp(-max(-psi_leaf, 0.0) / p["P50"])))  # embolism loss of conductance
    return np.array([k * (p["W0"] - W) / p["cap"] - p["E"]])


_add("plant biology", "Xylem transport and hydraulic failure", key="xylem_hydraulics", title="Xylem water supply with embolism-driven conductance loss",
     category="Plant biology & photosynthesis", equations="dW = k (W0 - W)/cap - E; k = kx (1 - s emb (1 - exp(-|psi_leaf|/P50)))",
     upgrade="cavitation embolism reduces xylem conductance under tension (hydraulic failure)  [plant hydraulics]",
     params={"kx": (0.5, 1.0), "W0": (10.0, 10.0), "cap": (5.0, 10.0), "E": (0.2, 0.5), "psi_s": (-0.5, -0.2), "emb": (0.3, 0.8), "P50": (1.0, 3.0), "embo": U},
     upgrade_param="embo", rhs=_xylem, y0=lambda p: [p["W0"]], T=lambda p: 20.0, obs=0,
     exact=lambda p: p["W0"] - p["E"] * p["cap"] / p["kx"] * (1 - math.exp(-p["kx"] / p["cap"] * 20.0)), states=["leaf_water"])  # fmt: skip
_reg("xylem_hydraulics", _lo(0))


# Bioprocess -----------------------------------------------------------------------------------------------------
def _kla(t, y, p, s):
    C, X = y
    kla = p["kla"] * (1 + s * p["up"])
    return np.array([kla * (p["Cs"] - C) - p["qo"] * X * C / (C + p["Ko"]), p["mu"] * X * C / (C + p["Ko"])])


_add("bioprocess", "Bioreactor oxygen transfer", key="kla_oxygen", title="Dissolved oxygen with kLa transfer and uptake",
     category="Bioprocess & fermentation", equations="dDO = kLa' (C* - DO) - qO2 X DO/(DO + Ko); dX = mu X DO/(DO + Ko); kLa' = kLa (1 + s up)",
     upgrade="higher agitation/aeration raises kLa (scale-up by kLa matching)  [bioprocess]",
     params={"kla": (20.0, 60.0), "up": (0.5, 2.0), "Cs": (0.2, 0.25), "qo": (5.0, 10.0), "Ko": (0.005, 0.02), "mu": (0.1, 0.3), "X0": (0.5, 1.0), "agit": U},
     upgrade_param="agit", rhs=_kla, y0=lambda p: [0.2, p["X0"]], T=lambda p: 10.0, obs=1, n_ref=20000, tol=1e-4, states=["dissolved_O2", "biomass"])  # fmt: skip
_reg("kla_oxygen", _hi(1))


def _perf(t, y, p, s):
    X, S = y
    mu = p["mumax"] * S / (p["Ks"] + S)
    return np.array([mu * X - p["D"] * (1 - s * p["ret"]) * X - p["kd"] * X, p["D"] * (p["Sf"] - S) - mu * X / p["Y"]])


_add("bioprocess", "Perfusion bioreactor", key="perfusion_culture", title="Continuous culture: chemostat to perfusion with cell retention",
     category="Bioprocess & fermentation", equations="dX = mu X - D (1 - s ret) X - kd X; dS = D (Sf - S) - mu X/Y", upgrade="cell-retention device (ATF/TFF) keeps cells in the reactor  [perfusion]",
     params={"mumax": (0.03, 0.05), "Ks": (0.5, 1.0), "D": (0.02, 0.03), "ret": (0.8, 0.98), "kd": (0.002, 0.005), "Sf": (20.0, 40.0), "Y": (0.5, 1.0), "X0": (0.5, 1.0), "perf": U},
     upgrade_param="perf", rhs=_perf, y0=lambda p: [p["X0"], 5.0], T=lambda p: 200.0, obs=0, n_ref=8000, states=["cells", "substrate"])  # fmt: skip
_reg("perfusion_culture", _hi(0))


def _burden(t, y, p, s):
    N, P = y
    mu = p["mu"] * (1 - s * p["b"] * P / (P + p["Kb"]))  # resource allocation to the heterologous protein slows growth
    return np.array([mu * N * (1 - N / p["K"]), s * p["kp"] - (mu + p["dp"]) * P])


_add("synthetic biology", "Metabolic burden", key="metabolic_burden", title="Growth burden of heterologous expression (resource allocation)",
     category="Synthetic gene circuits", equations="dN = mu' N (1 - N/K); dP = s kp - (mu' + dp) P; mu' = mu (1 - s b P/(P + Kb))",
     upgrade="heterologous protein expression diverts ribosomes and slows growth  [metabolic burden]",
     params={"mu": (0.5, 1.0), "K": (1.0, 1.0), "b": (0.3, 0.7), "Kb": (1.0, 3.0), "kp": (2.0, 5.0), "dp": (0.05, 0.1), "N0": (0.01, 0.05), "expr": U},
     upgrade_param="expr", rhs=_burden, y0=lambda p: [p["N0"], 0.0], T=lambda p: 6.0, obs=0,
     exact=lambda p: p["K"] / (1 + (p["K"] / p["N0"] - 1) * math.exp(-p["mu"] * 6.0)), states=["cells", "heterologous_protein"])  # fmt: skip
_reg("metabolic_burden", _lo(0))


# Neuroscience ---------------------------------------------------------------------------------------------------
_linear(
    "myelination",
    "neuroscience",
    "Myelination and remyelination",
    "Oligodendrocyte differentiation and myelin repair",
    "Neuronal & neural-mass models",
    "dOPC = kp - (kdiff' + d) OPC; dOL = kdiff' OPC - dol OL; dMy = km OL - dmy My; kdiff' = kdiff (1 + s pro)",
    "pro-remyelination signal (e.g. thyroid hormone / clemastine-type) speeds OPC differentiation  [myelin biology]",
    {
        "kp": (0.5, 1.0),
        "kdiff": (0.05, 0.15),
        "pro": (0.5, 2.0),
        "d": (0.05, 0.1),
        "dol": (0.02, 0.05),
        "km": (0.2, 0.5),
        "dmy": (0.02, 0.05),
        "remy": U,
    },
    "remy",
    lambda p, s: [
        [-(p["kdiff"] * (1 + s * p["pro"]) + p["d"]), 0, 0],
        [p["kdiff"] * (1 + s * p["pro"]), -p["dol"], 0],
        [0, p["km"], -p["dmy"]],
    ],
    lambda p, s: [p["kp"], 0, 0],
    lambda p: [5.0, 0.0, 0.0],
    30.0,
    2,
    ["OPC", "oligodendrocytes", "myelin"],
    _hi(2),
)


def _spine(t, y, p, s):
    S = y[0]
    return np.array([p["kf"] * (1 + s * p["ltp"]) * (p["Smax"] - S) - p["ke"] * S])


_add("neuroscience", "Dendritic spine formation and elimination", key="spine_turnover", title="Dendritic spine turnover with activity-dependent stabilisation",
     category="Neuronal & neural-mass models", equations="dS = kf (1 + s ltp)(Smax - S) - ke S", upgrade="activity (LTP) promotes spine formation and stabilisation  [synaptic plasticity]",
     params={"kf": (0.02, 0.05), "ltp": (0.5, 2.0), "Smax": (2.0, 3.0), "ke": (0.02, 0.05), "S0": (1.0, 1.0), "act": U},
     upgrade_param="act", rhs=_spine, y0=lambda p: [p["S0"]], T=lambda p: 30.0, obs=0,
     exact=lambda p: (lambda k, ss: ss + (p["S0"] - ss) * math.exp(-k * 30.0))(p["kf"] + p["ke"], p["kf"] * p["Smax"] / (p["kf"] + p["ke"])), states=["spine_density"])  # fmt: skip
_reg("spine_turnover", _hi(0))

_linear(
    "glymphatic",
    "neuroscience",
    "Glymphatic clearance",
    "Brain solute clearance through the glymphatic system",
    "Neuronal & neural-mass models",
    "dA = prod - (kg' + kd) A; kg' = kg (1 + s sleep)",
    "sleep expands interstitial space and raises glymphatic clearance  [neurophysiology]",
    {"prod": (0.5, 1.0), "kg": (0.05, 0.1), "kd": (0.01, 0.03), "sleep": (0.5, 1.5), "A0": (5.0, 10.0), "slp": U},
    "slp",
    lambda p, s: [[-(p["kg"] * (1 + s * p["sleep"]) + p["kd"])]],
    lambda p, s: [p["prod"]],
    lambda p: [p["A0"]],
    24.0,
    0,
    ["interstitial_solute"],
    _lo(0),
)

_linear(
    "neurovascular",
    "neuroscience",
    "Neurovascular coupling",
    "Neural activity to blood-flow response",
    "Neuronal & neural-mass models",
    "dN = -kn N; dS = a' N - ks S - kf (F - 1); dF = S  (balloon-type flow-inducing signal); a' = a (1 + s nvc)",
    "astrocyte/NO-mediated vasodilation strengthens the flow response  [neurovascular coupling]",
    {
        "kn": (0.5, 1.0),
        "a": (0.5, 1.0),
        "nvc": (0.5, 1.5),
        "ks": (0.6, 0.8),
        "kf": (0.3, 0.5),
        "N0": (1.0, 1.0),
        "nv": U,
    },
    "nv",
    lambda p, s: [[-p["kn"], 0, 0], [p["a"] * (1 + s * p["nvc"]), -p["ks"], -p["kf"]], [0, 1, 0]],
    lambda p, s: [0, p["kf"], 0],
    lambda p: [p["N0"], 0.0, 1.0],
    3.0,
    2,
    ["neural_activity", "vasoactive_signal", "blood_flow"],
    _hi(2),
    positive=False,
)  # the signal undershoots

PACK_KEYS = [a.key for a in PACK]
