"""Closure pack 2: cell death and stress, development, plants, microbiome and neural network models for concepts 1-700.

Same form as the other packs (base at s = 0, mechanism as the upgrade, exact or Radau reference, property check V6).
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


def _add(area: str, concept: str, chk, **kw) -> BioArch:
    kw.setdefault("tol", 1e-5)
    kw.setdefault("n_ref", 4000)
    kw.setdefault("area", "A2")
    a = BioArch(**kw)
    PACK.append(a)
    SHOW_BY_KEY[a.key] = a
    META[a.key] = {"prize": f"Closure pack 2: {area}", "concept": concept}
    property_check(archetype=a.key)(chk)
    return a


def _hi(idx):
    def chk(rec, a, p, s, yu):
        yb = _base_end(a, p)
        return bool(yu[idx] >= yb[idx] * (1 - 1e-9) - 1e-9), {"base": float(yb[idx]), "upgraded": float(yu[idx])}

    return chk


def _lo(idx):
    return lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, idx)


def _hill(x, k, n):
    x = max(x, 0.0)
    return x**n / (k**n + x**n)


# Cell death and stress ------------------------------------------------------------------------------------------
def _momp(t, y, p, s):
    B, C = y  # active BAX/BAK, released cytochrome c
    bh3 = p["bh3"] * (1 + s * p["stress"])
    return np.array(
        [bh3 * (1 + p["fb"] * _hill(B, p["K"], 4)) * (1 - B) - p["kbcl"] * B, p["kc"] * _hill(B, p["Kc"], 4) * (1 - C)]
    )


_add("cell death", "BCL-2 family switch and MOMP", _hi(1), key="bcl2_momp", title="BCL-2 family: BH3-driven BAX/BAK activation and cytochrome c release",
     category="Cell cycle", equations="dB = bh3' (1 + fb Hill(B)) (1 - B) - kbcl B; dCyt = kc Hill(B, Kc) (1 - Cyt); bh3' = bh3 (1 + s stress)",
     upgrade="stress raises BH3-only activators, tipping the bistable BAX/BAK switch (MOMP)  [apoptosis]",
     params={"bh3": (0.02, 0.05), "stress": (2.0, 6.0), "fb": (5.0, 15.0), "K": (0.2, 0.4), "kbcl": (0.3, 0.6), "kc": (0.5, 1.0), "Kc": (0.3, 0.5), "str": U},
     upgrade_param="str", rhs=_momp, y0=lambda p: [0.0, 0.0], T=lambda p: 20.0, obs=1, states=["active_BAX_BAK", "cytochrome_c_released"])  # fmt: skip


def _ferro(t, y, p, s):
    L = y[0]  # lipid peroxides
    return np.array([p["kox"] * (1 + p["auto"] * L) - (p["kgpx"] * (1 - s * p["inh"])) * L / (p["Km"] + L)])


_add("cell death", "Ferroptosis", _hi(0), key="ferroptosis", title="Ferroptosis: lipid peroxidation vs GPX4 detoxification",
     category="Kinetic metabolic models", equations="dLOOH = kox (1 + auto LOOH) - kgpx (1 - s inh) LOOH/(Km + LOOH)",
     upgrade="GPX4 inhibition (RSL3-type) or glutathione depletion lets lipid peroxides accumulate  [ferroptosis]",
     params={"kox": (0.05, 0.1), "auto": (0.2, 0.5), "kgpx": (1.0, 2.0), "inh": (0.6, 0.9), "Km": (0.5, 1.0), "gpx": U},
     upgrade_param="gpx", rhs=_ferro, y0=lambda p: [0.05], T=lambda p: 20.0, obs=0, states=["lipid_peroxides"])  # fmt: skip


def _necro(t, y, p, s):
    R1, R3, M = y
    casp8 = p["c8"] * (1 - s * p["blk"])  # caspase-8 cleaves RIPK1/RIPK3 and suppresses necroptosis
    return np.array(
        [
            p["ka"] - (p["k13"] + casp8) * R1,
            p["k13"] * R1 * (1 + p["amp"] * R3) - (casp8 + p["d3"]) * R3,
            p["km"] * R3 - p["dm"] * M,
        ]
    )


_add("cell death", "Necroptosis", _hi(2), key="necroptosis", title="Necroptosis: RIPK1-RIPK3 necrosome and MLKL activation",
     category="Other cell signaling (GPCR, cAMP, PI3K/Akt, mTOR, kinases)",
     equations="dR1 = ka - (k13 + c8') R1; dR3 = k13 R1 (1 + amp R3) - (c8' + d3) R3; dpMLKL = km R3 - dm pMLKL; c8' = c8 (1 - s blk)",
     upgrade="caspase-8 inhibition releases the RIPK3 amyloid necrosome  [necroptosis]",
     params={"ka": (0.5, 1.0), "k13": (0.1, 0.3), "c8": (0.5, 1.0), "blk": (0.7, 0.95), "amp": (0.1, 0.5), "d3": (0.2, 0.5), "km": (0.5, 1.0), "dm": (0.1, 0.3), "zvad": U},
     upgrade_param="zvad", rhs=_necro, y0=lambda p: [0.0, 0.0, 0.0], T=lambda p: 10.0, obs=2, states=["RIPK1", "RIPK3", "pMLKL"])  # fmt: skip


def _pyro(t, y, p, s):
    C1, G = y
    return np.array([p["kact"] * (1 + s * p["infl"]) * (1 - C1) - p["dc"] * C1, p["kg"] * C1 * (1 - G)])


_add("cell death", "Pyroptosis", _hi(1), key="pyroptosis", title="Pyroptosis: inflammasome caspase-1 and gasdermin-D pore formation",
     category="Immunology & host-pathogen", equations="dCasp1 = kact (1 + s infl)(1 - Casp1) - dc Casp1; dGSDMD = kg Casp1 (1 - GSDMD)",
     upgrade="NLRP3 inflammasome assembly (signal 2) activates caspase-1  [pyroptosis]",
     params={"kact": (0.05, 0.1), "infl": (2.0, 8.0), "dc": (0.2, 0.5), "kg": (0.5, 1.5), "nlrp3": U},
     upgrade_param="nlrp3", rhs=_pyro, y0=lambda p: [0.0, 0.0], T=lambda p: 10.0, obs=1, states=["caspase_1", "cleaved_GSDMD"])  # fmt: skip


def _isr(t, y, p, s):
    P, A = y  # phospho-eIF2alpha, ATF4
    return np.array(
        [p["kk"] * (1 + s * p["stress"]) * (1 - P) - p["kgadd"] * (1 + p["fb"] * A) * P, p["ka"] * P - p["da"] * A]
    )


_add("stress biology", "Integrated stress response", _hi(1), key="integrated_stress", title="Integrated stress response: eIF2alpha phosphorylation, ATF4 and GADD34 feedback",
     category="Other cell signaling (GPCR, cAMP, PI3K/Akt, mTOR, kinases)", equations="dP = kk (1 + s stress)(1 - P) - kgadd (1 + fb ATF4) P; dATF4 = ka P - da ATF4",
     upgrade="stress kinases (PERK, GCN2, PKR, HRI) phosphorylate eIF2alpha  [integrated stress response]",
     params={"kk": (0.05, 0.1), "stress": (2.0, 8.0), "kgadd": (0.2, 0.5), "fb": (0.5, 2.0), "ka": (0.5, 1.0), "da": (0.2, 0.5), "str": U},
     upgrade_param="str", rhs=_isr, y0=lambda p: [0.0, 0.0], T=lambda p: 20.0, obs=1, states=["p_eIF2a", "ATF4"])  # fmt: skip

_add("organelles", "Mitochondrial fusion and fission", _hi(0), key="mito_dynamics", title="Mitochondrial network: fusion-fission balance",
     category="Kinetic metabolic models", equations="dF = kfus' S - kfis F; S = 1 - F (fused vs fragmented fraction); kfus' = kfus (1 + s mfn)",
     upgrade="mitofusin/OPA1 activity raises fusion (network elongation)  [mitochondrial dynamics]",
     params={"kfus": (0.1, 0.3), "kfis": (0.1, 0.3), "mfn": (0.5, 2.0), "F0": (0.4, 0.6), "fus": U},
     upgrade_param="fus", rhs=lambda t, y, p, s: np.array([p["kfus"] * (1 + s * p["mfn"]) * (1 - y[0]) - p["kfis"] * y[0]]), y0=lambda p: [p["F0"]], T=lambda p: 20.0, obs=0,
     exact=lambda p: (lambda k, ss: ss + (p["F0"] - ss) * math.exp(-k * 20.0))(p["kfus"] + p["kfis"], p["kfus"] / (p["kfus"] + p["kfis"])), states=["fused_fraction"])  # fmt: skip


# Development ----------------------------------------------------------------------------------------------------
def _emt(t, y, p, s):
    Z, M = y  # ZEB, miR-200 (double-negative feedback)
    return np.array(
        [
            p["kz"] * (1 + s * p["tgf"]) / (1 + (M / p["Km"]) ** 2) - p["dz"] * Z,
            p["km"] / (1 + (Z / p["Kz"]) ** 2) - p["dm"] * M,
        ]
    )


_add("development", "Epithelial-mesenchymal and mesenchymal-epithelial transition", _hi(0), key="emt_switch", title="EMT/MET switch: ZEB-miR-200 double-negative feedback",
     category="Gene regulatory networks (logical / kinetic)", equations="dZEB = kz (1 + s tgf)/(1 + (miR/Km)^2) - dz ZEB; dmiR = km/(1 + (ZEB/Kz)^2) - dm miR",
     upgrade="TGF-beta drives ZEB (EMT); its withdrawal permits MET by hysteresis  [EMT]",
     params={"kz": (0.2, 0.5), "tgf": (2.0, 6.0), "Km": (0.5, 1.0), "dz": (0.2, 0.4), "km": (1.0, 2.0), "Kz": (0.5, 1.0), "dm": (0.2, 0.4), "tg": U},
     upgrade_param="tg", rhs=_emt, y0=lambda p: [0.0, p["km"] / p["dm"]], T=lambda p: 40.0, obs=0, states=["ZEB", "miR_200"])  # fmt: skip


def _niche(t, y, p, s):
    S, D = y
    pr = p["p0"] / (1 + s * p["g"] * D)  # differentiated cells feed back on stem self-renewal (Lander et al. 2009)
    return np.array([(2 * pr - 1) * p["v"] * S, 2 * (1 - pr) * p["v"] * S - p["dd"] * D])


_add("development", "Stem-cell niche feedback and organ size", _lo(1), key="niche_feedback", title="Stem-cell lineage with feedback control of self-renewal (organ size)",
     category="Developmental / spatial patterning", equations="dS = (2 p' - 1) v S; dD = 2 (1 - p') v S - dd D; p' = p0/(1 + s g D)",
     upgrade="secreted feedback (GDF11/activin-type) from differentiated cells lowers self-renewal and sets organ size  [niche control]",
     params={"p0": (0.55, 0.65), "v": (0.3, 0.6), "dd": (0.05, 0.1), "g": (0.01, 0.05), "S0": (1.0, 2.0), "fb": U},
     upgrade_param="fb", rhs=_niche, y0=lambda p: [p["S0"], 0.0], T=lambda p: 20.0, obs=1,
     exact=lambda p: _lin([[(2 * p["p0"] - 1) * p["v"], 0], [2 * (1 - p["p0"]) * p["v"], -p["dd"]]], [0, 0], [p["S0"], 0.0], 20.0, 1), states=["stem_cells", "differentiated"])  # fmt: skip


def _asym(t, y, p, s):
    S, D = y
    q = p["q0"] + s * (p["q1"] - p["q0"])  # probability of asymmetric division
    return np.array(
        [p["v"] * (1 - q) * (2 * p["r"] - 1) * S, p["v"] * (q + 2 * (1 - q) * (1 - p["r"])) * S - p["dd"] * D]
    )


_add("development", "Asymmetric cell division", _lo(0), key="asymmetric_division", title="Symmetric vs asymmetric stem-cell division",
     category="Developmental / spatial patterning", equations="dS = v (1 - q)(2 r - 1) S; dD = v (q + 2 (1 - q)(1 - r)) S - dd D; q = q0 + s (q1 - q0)",
     upgrade="polarity (PAR / Numb segregation) raises the share of asymmetric divisions  [stem-cell division]",
     params={"v": (0.3, 0.6), "q0": (0.1, 0.3), "q1": (0.7, 0.9), "r": (0.55, 0.7), "dd": (0.05, 0.1), "S0": (1.0, 2.0), "pol": U},
     upgrade_param="pol", rhs=_asym, y0=lambda p: [p["S0"], 0.0], T=lambda p: 20.0, obs=0,
     exact=lambda p: p["S0"] * math.exp(p["v"] * (1 - p["q0"]) * (2 * p["r"] - 1) * 20.0), states=["stem_cells", "differentiated"])  # fmt: skip


# Plants ---------------------------------------------------------------------------------------------------------
def _munch(t, y, p, s):
    Cs, Ck = y  # source and sink sugar concentration
    J = p["Lp"] * (1 + s * p["sieve"]) * (Cs - Ck)
    return np.array([p["load"] - J, J - p["unload"] * Ck])


_add("plant biology", "Phloem transport (Munch pressure flow)", _hi(1), key="phloem_munch", title="Munch pressure-flow phloem transport between source and sink",
     category="Plant biology & photosynthesis", equations="J = Lp' (Cs - Ck); dCs = load - J; dCk = J - unload Ck; Lp' = Lp (1 + s sieve)",
     upgrade="higher sieve-tube conductance (wider sieve pores, less callose) speeds source-to-sink flow  [phloem transport]",
     params={"Lp": (0.1, 0.3), "sieve": (0.5, 2.0), "load": (1.0, 2.0), "unload": (0.2, 0.5), "fl": U},
     upgrade_param="fl", rhs=_munch, y0=lambda p: [0.0, 0.0], T=lambda p: 10.0, obs=1,
     exact=lambda p: _lin([[-p["Lp"], p["Lp"]], [p["Lp"], -p["Lp"] - p["unload"]]], [p["load"], 0], [0.0, 0.0], 10.0, 1), states=["source_sugar", "sink_sugar"])  # fmt: skip


def _sar(t, y, p, s):
    SAl, SAd, PR = y  # local SA, distal SA, PR-1 expression
    return np.array(
        [
            p["ksa"] - (p["dsa"] + s * p["kt"]) * SAl,
            s * p["kt"] * SAl - p["dsa"] * SAd,
            p["kpr"] * _hill(SAd, p["K"], 2) - p["dpr"] * PR,
        ]
    )


_add("plant biology", "Systemic acquired resistance", _hi(2), key="systemic_acquired_resistance", title="Systemic acquired resistance: mobile signal and distal PR gene induction",
     category="Plant biology & photosynthesis", equations="dSA_l = ksa - (dsa + s kt) SA_l; dSA_d = s kt SA_l - dsa SA_d; dPR = kpr Hill(SA_d) - dpr PR",
     upgrade="mobile signal (MeSA / pipecolic acid) moves from the infected leaf to distal leaves  [plant immunity]",
     params={"ksa": (1.0, 2.0), "dsa": (0.1, 0.3), "kt": (0.1, 0.4), "kpr": (0.5, 1.0), "K": (0.5, 1.0), "dpr": (0.1, 0.3), "mob": U},
     upgrade_param="mob", rhs=_sar, y0=lambda p: [0.0, 0.0, 0.0], T=lambda p: 30.0, obs=2, states=["SA_local", "SA_distal", "PR1_distal"])  # fmt: skip


def _myc(t, y, p, s):
    Pl, F = y  # plant and fungal biomass; reciprocal C-for-P exchange
    ex = s * p["ex"] * Pl * F / (1 + Pl + F)
    return np.array([p["rp"] * Pl * (1 - Pl / p["Kp"]) + p["bp"] * ex, p["bf"] * ex - p["df"] * F])


_add("plant biology", "Mycorrhizal symbiosis", _hi(0), key="mycorrhiza", title="Arbuscular mycorrhizal mutualism: carbon-for-phosphorus exchange",
     category="Plant biology & photosynthesis", equations="dPl = rp Pl (1 - Pl/Kp) + bp X; dF = bf X - df F; X = s ex Pl F/(1 + Pl + F)",
     upgrade="reciprocal nutrient exchange at arbuscules (plant carbon for fungal phosphorus)  [mycorrhiza]",
     params={"rp": (0.1, 0.3), "Kp": (5.0, 10.0), "bp": (0.2, 0.5), "ex": (0.5, 1.0), "bf": (0.3, 0.6), "df": (0.05, 0.1), "P0": (0.5, 1.0), "F0": (0.2, 0.5), "sym": U},
     upgrade_param="sym", rhs=_myc, y0=lambda p: [p["P0"], p["F0"]], T=lambda p: 30.0, obs=0, states=["plant_biomass", "fungal_biomass"])  # fmt: skip


# Microbiome -----------------------------------------------------------------------------------------------------
def _xfeed(t, y, p, s):
    A, B, S, M = y  # primary degrader, cross-feeder, substrate, metabolite (e.g. lactate -> butyrate producers)
    uA = p["mA"] * S / (p["KA"] + S)
    uB = p["mB"] * M / (p["KB"] + M)
    return np.array(
        [
            uA * A - p["d"] * A,
            uB * B - p["d"] * B,
            p["D"] * (p["S0"] - S) - uA * A / p["Y"],
            s * p["f"] * uA * A / p["Y"] - uB * B / p["Y"] - p["D"] * M,
        ]
    )


_add("microbiome", "Microbial cross-feeding", _hi(1), key="cross_feeding", title="Cross-feeding: a primary degrader's by-product feeds a second species",
     category="Population ecology & microbiome", equations="dA = uA A - d A; dB = uB B - d B; dS = D (S0 - S) - uA A/Y; dM = s f uA A/Y - uB B/Y - D M",
     upgrade="the primary degrader excretes a metabolite (e.g. lactate, acetate) used by the cross-feeder  [microbial cross-feeding]",
     params={"mA": (0.5, 1.0), "KA": (0.5, 1.0), "mB": (0.4, 0.8), "KB": (0.2, 0.5), "d": (0.1, 0.2), "D": (0.1, 0.2), "S0": (5.0, 10.0), "Y": (0.3, 0.5), "f": (0.3, 0.6),
             "B0": (0.05, 0.1), "xf": U},
     upgrade_param="xf", rhs=_xfeed, y0=lambda p: [0.1, p["B0"], p["S0"], 0.0], T=lambda p: 50.0, obs=1, states=["degrader", "cross_feeder", "substrate", "metabolite"])  # fmt: skip


def _cr(t, y, p, s):
    N1, N2, R1, R2 = y  # consumer-resource niche partitioning (MacArthur)
    o = 1 - s * p["part"]  # niche overlap falls as species specialise
    return np.array(
        [
            N1 * (p["c"] * (R1 + o * R2) - p["m"]),
            N2 * (p["c"] * (o * R1 + R2) - p["m"] * p["m2"]),
            p["k"] * (p["K"] - R1) - p["c"] * R1 * (N1 + o * N2),
            p["k"] * (p["K"] - R2) - p["c"] * R2 * (o * N1 + N2),
        ]
    )


_add("microbiome", "Microbial niche partitioning", _hi(1), key="niche_partitioning", title="Consumer-resource competition with niche partitioning",
     category="Population ecology & microbiome", equations="dN1 = N1 (c (R1 + o R2) - m); dN2 = N2 (c (o R1 + R2) - m m2); dRi = k (K - Ri) - c Ri (consumption); o = 1 - s part",
     upgrade="resource specialisation lowers niche overlap and allows coexistence  [community ecology]",
     params={"c": (0.5, 1.0), "m": (0.3, 0.5), "m2": (1.05, 1.2), "k": (0.5, 1.0), "K": (2.0, 4.0), "part": (0.5, 0.9), "spec": U},
     upgrade_param="spec", rhs=_cr, y0=lambda p: [0.1, 0.1, p["K"], p["K"]], T=lambda p: 100.0, obs=1, n_ref=8000, states=["species_1", "species_2", "resource_1", "resource_2"])  # fmt: skip


def _scfa(t, y, p, s):
    F, B, Bu = y  # fibre, butyrate producers, butyrate
    u = p["mu"] * F / (p["Kf"] + F) * B
    return np.array(
        [p["fib"] * (1 + s * p["diet"]) - u - p["wash"] * F, p["y"] * u - p["d"] * B, p["yb"] * u - p["ab"] * Bu]
    )


_add("microbiome", "Short-chain fatty-acid production", _hi(2), key="scfa_butyrate", title="Fibre fermentation to butyrate by gut bacteria",
     category="Population ecology & microbiome", equations="dFibre = fib (1 + s diet) - u - wash Fibre; dB = y u - d B; dBut = yb u - ab But; u = mu Fibre/(Kf + Fibre) B",
     upgrade="dietary fibre supplementation  [gut microbiome]",
     params={"fib": (1.0, 2.0), "diet": (0.5, 2.0), "mu": (0.5, 1.0), "Kf": (1.0, 2.0), "wash": (0.1, 0.2), "y": (0.2, 0.4), "d": (0.1, 0.2), "yb": (1.0, 2.0), "ab": (0.3, 0.6), "fibre": U},
     upgrade_param="fibre", rhs=_scfa, y0=lambda p: [1.0, 0.1, 0.0], T=lambda p: 40.0, obs=2, states=["fibre", "butyrate_producers", "butyrate"])  # fmt: skip


def _bile2(t, y, p, s):
    P, Sec = y  # primary and secondary bile acids in the colon
    return np.array(
        [
            p["inflow"] - (p["k7"] * (1 + s * p["bai"]) + p["abs"]) * P,
            p["k7"] * (1 + s * p["bai"]) * P - p["abs2"] * Sec,
        ]
    )


_add("microbiome", "Bile-acid transformation by gut bacteria", _hi(1), key="bile_7a_dehydroxylation", title="Microbial 7alpha-dehydroxylation of primary to secondary bile acids",
     category="Population ecology & microbiome", equations="dPrimary = inflow - (k7' + abs) Primary; dSecondary = k7' Primary - abs2 Secondary; k7' = k7 (1 + s bai)",
     upgrade="bai-operon bacteria (Clostridium scindens-type) expand  [bile-acid metabolism]",
     params={"inflow": (1.0, 2.0), "k7": (0.05, 0.2), "bai": (1.0, 4.0), "abs": (0.2, 0.5), "abs2": (0.1, 0.3), "bai_on": U},
     upgrade_param="bai_on", rhs=_bile2, y0=lambda p: [0.0, 0.0], T=lambda p: 30.0, obs=1,
     exact=lambda p: _lin([[-(p["k7"] + p["abs"]), 0], [p["k7"], -p["abs2"]]], [p["inflow"], 0], [0.0, 0.0], 30.0, 1), states=["primary_BA", "secondary_BA"])  # fmt: skip


# Neural networks ------------------------------------------------------------------------------------------------
NK = 6


def _kura(t, y, p, s):
    th = y
    K = s * p["K"]
    w = p["w0"] + p["dw"] * np.linspace(-1, 1, NK)
    return w + K / NK * np.array([np.sum(np.sin(th - th[i])) for i in range(NK)])


def _order(y):
    return float(abs(np.mean(np.exp(1j * np.asarray(y)))))


_add("neuroscience", "Neural oscillation synchronisation", lambda rec, a, p, s, yu: (bool(_order(yu) >= _order(_base_end(a, p)) - 1e-9), {"r_base": _order(_base_end(a, p)), "r_coupled": _order(yu)}),
     key="kuramoto_sync", title="Kuramoto synchronisation of neural oscillators",
     category="Neuronal & neural-mass models", equations="dtheta_i = w_i + (s K/N) sum_j sin(theta_j - theta_i)", upgrade="synaptic coupling synchronises oscillators (order parameter r -> 1)  [neural oscillations]",
     params={"w0": (1.0, 2.0), "dw": (0.05, 0.2), "K": (1.0, 3.0), "cpl": U},
     upgrade_param="cpl", rhs=_kura, y0=lambda p: list(np.linspace(0, 2 * np.pi, NK, endpoint=False)), T=lambda p: 30.0, obs=0, positive=False,
     exact=lambda p: 0.0 + (p["w0"] + p["dw"] * -1.0) * 30.0, states=[f"phase_{i}" for i in range(NK)])  # fmt: skip

LAP = np.array(
    [[1, -1, 0, 0, 0], [-1, 2, -1, 0, 0], [0, -1, 2, -1, 0], [0, 0, -1, 2, -1], [0, 0, 0, -1, 1]], float
)  # chain connectome


def _spread(t, y, p, s):
    return -s * p["beta"] * LAP @ y + p["r"] * y * (1 - y)


_add("neuroscience", "Neural degeneration propagation (network diffusion)", lambda rec, a, p, s, yu: (bool(yu[-1] >= _base_end(a, p)[-1] - 1e-12), {"distal_base": float(_base_end(a, p)[-1]), "distal_spread": float(yu[-1])}),
     key="network_spread", title="Network spread of misfolded protein along a connectome",
     category="Neuronal & neural-mass models", equations="dx = -s beta L x + r x (1 - x)  (L: graph Laplacian of the connectome)",
     upgrade="trans-synaptic spread along connections (network diffusion, Raj et al. 2012)  [neurodegeneration]",
     params={"beta": (0.2, 0.6), "r": (0.05, 0.2), "x0": (0.2, 0.5), "spr": U},
     upgrade_param="spr", rhs=_spread, y0=lambda p: [p["x0"], 0.0, 0.0, 0.0, 0.0], T=lambda p: 20.0, obs=4, positive=True,
     exact=lambda p: 0.0, states=["region_1", "region_2", "region_3", "region_4", "region_5"])  # fmt: skip

PACK_KEYS = [a.key for a in PACK]
