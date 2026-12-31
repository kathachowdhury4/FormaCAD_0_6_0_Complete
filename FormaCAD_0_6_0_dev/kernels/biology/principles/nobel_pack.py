"""Mechanism pack: biology recognised by Nobel Prizes 2006-2026 that the catalogue did not yet model.

Each entry is an archetype in the platform's standard form (base model at strength s = 0, the mechanism as the
upgrade at s > 0), with an exact or high-accuracy reference for the base and a property check (V6) that tests the
biology the mechanism must show. All are registered into showcase.SHOW_BY_KEY so the RK4 solver, the fitter, the
validator and ExtBioModel work unchanged.

  key               prize                          mechanism added by the upgrade
  treg_tolerance    Medicine 2025                  regulatory T cells: IL-2 consumption and suppression of effectors
  mirna_titration   Medicine 2024                  microRNA binding, complex decay with miRNA recycling
  mrna_lnp          Medicine 2023                  innate sensing of the mRNA (PKR/interferon) inhibiting translation
  piezo_channel     Medicine 2021                  stimulus-gated channel with inactivation (Piezo / TRPV)
  hif_oxygen        Medicine 2019                  oxygen-dependent PHD hydroxylation of HIF
  autophagy_flux    Medicine 2016                  cargo sequestration, lysosome fusion and degradation
  malaria_stage     Medicine 2015                  stage-specific artemisinin killing of the 48 h blood-stage cycle
  ring_attractor    Medicine 2014                  recurrent ring connectivity (head-direction / grid-cell attractor)
  synapse_tm        Medicine 2013                  vesicle release facilitation (Tsodyks-Markram)
  ips_switch        Medicine 2012                  positive auto-regulation of the pluripotency network
  ivf_follicle      Medicine 2010                  FSH-dependent follicle atresia
  telomere_limit    Medicine 2009                  telomere-length-dependent senescence (Hayflick limit)
  hpv_clearance     Medicine 2008                  adaptive immune clearance of HPV-infected cells
  rnai_knockdown    Medicine 2006                  catalytic RISC cleavage of the target mRNA
  chr2_optogenetics Medicine 2026                  channelrhodopsin photocycle current (closed/open/desensitised)
  frank_homochirality Chemistry 2026               autocatalysis and mutual inhibition of enantiomers (Frank / Soai)
  crispr_editing    Chemistry 2020                 Cas9 cutting, HDR vs NHEJ repair
  dna_repair        Chemistry 2015                 pairwise misrepair (Lea-Catcheside) alongside first-order repair
  quasispecies      Chemistry 2018                 mutation between variants (Eigen quasispecies; directed evolution)
  gfp_maturation    Chemistry 2008                 fluorophore maturation delay of a GFP reporter

Parameters are generic ranges in each model's own units for testing the numerics; they are not calibrated to a
specific system. Sources for the mechanisms are listed in docs/MECHANISM_PACK.md.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm

from kernels.biology.models.archetypes import BioArch
from kernels.biology.models.validate import rk4
from kernels.biology.principles.showcase import SHOW_BY_KEY
from kernels.biology.principles.validation import property_check

PACK: list[BioArch] = []
META: dict[str, dict] = {}


def _add(prize: str, concept: str, **kw) -> BioArch:
    a = BioArch(**kw)
    PACK.append(a)
    SHOW_BY_KEY[a.key] = a
    META[a.key] = {"prize": prize, "concept": concept}
    return a


def _lin(A, b, y0, T, obs):
    """Exact y(T) of y' = A y + b (augmented matrix exponential)."""
    A = np.asarray(A, float)
    n = len(A)
    M = np.zeros((n + 1, n + 1))
    M[:n, :n], M[:n, n] = A, b
    return float((expm(M * T) @ np.append(np.asarray(y0, float), 1.0))[obs])


def _base_end(a: BioArch, p: dict) -> np.ndarray:
    return rk4(a, p, 0.0, a.steps(p))


def _lower(rec, a, p, s, yu, idx=None, tol=1e-9):
    """Upgraded value at T is not above the base (suppression, clearance, repression)."""
    i = a.obs if idx is None else idx
    yb = _base_end(a, p)
    return bool(yu[i] <= yb[i] * (1 + tol) + tol), {"base": float(yb[i]), "upgraded": float(yu[i])}


# 2025 ---------------------------------------------------------------------------------------- immune tolerance
def _treg(t, y, p, s):
    E, R, I = y
    return np.array([p["r"] * I / (p["K"] + I) * E * (1 - E / p["Emax"]) - p["dE"] * E - s * p["ks"] * R * E,
                     p["rR"] * I / (p["KR"] + I) * R * (1 - R / p["Rmax"]) - p["dR"] * R,
                     p["pI"] * E - p["c"] * I - s * p["kc"] * R * I])  # fmt: skip


_add("Medicine 2025", "Peripheral immune tolerance (regulatory T cells)", key="treg_tolerance", title="Effector and regulatory T cells competing for IL-2",
     category="Immunology & host-pathogen", equations="dE = r I/(K+I) E (1-E/Emax) - dE E - s ks R E; dR = rR I/(KR+I) R (1-R/Rmax) - dR R; dI = p E - c I - s kc R I",
     upgrade="Treg IL-2 consumption and suppression of effectors  [immune tolerance]", area="A2",
     params={"r": (0.5, 1.5), "K": (0.5, 2.0), "dE": (0.1, 0.3), "Emax": (100.0, 1000.0), "rR": (0.3, 1.0), "KR": (0.2, 1.0), "dR": (0.1, 0.3), "Rmax": (50.0, 500.0),
             "pI": (0.5, 2.0), "c": (1.0, 3.0), "kc": (0.05, 0.5), "ks": (0.01, 0.1), "tol": (0.5, 1.0)},
     upgrade_param="tol", rhs=_treg, y0=lambda p: [1.0, 0.5, 0.0], T=lambda p: 30.0, obs=0, n_ref=4000, tol=1e-5, states=["T_effector", "T_regulatory", "IL2"])  # fmt: skip
property_check(archetype="treg_tolerance")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# 2024 ------------------------------------------------------------------------------------------------ microRNA
def _mirna(t, y, p, s):
    m, mu, C = y
    J = s * p["kon"] * m * mu - p["koff"] * C
    return np.array([p["km"] - p["dm"] * m - J, p["kmu"] - p["dmu"] * mu - J + p["dc"] * C, J - p["dc"] * C])


_add("Medicine 2024", "microRNA and post-transcriptional gene regulation", key="mirna_titration", title="Target mRNA repressed by a recycling microRNA",
     category="Gene regulatory networks (logical / kinetic)", equations="J = s kon m mu - koff C; dm = km - dm m - J; dmu = kmu - dmu mu - J + dc C; dC = J - dc C",
     upgrade="microRNA binding, complex decay, miRNA recycling  [microRNA]", area="A2",
     params={"km": (1.0, 10.0), "dm": (0.1, 0.5), "kmu": (1.0, 10.0), "dmu": (0.05, 0.2), "kon": (0.005, 0.05), "koff": (0.01, 0.1), "dc": (0.5, 2.0), "rep": (0.5, 1.0)},
     upgrade_param="rep", rhs=_mirna, y0=lambda p: [0.0, 0.0, 0.0], T=lambda p: 3 / min(p["dm"], p["dmu"]), obs=0, n_ref=4000,
     nsteps=lambda p: int(3 / min(p["dm"], p["dmu"]) * (p["kon"] * (p["kmu"] / p["dmu"] + p["km"] / p["dm"]) + p["dc"] + p["dm"]) * 2),
     exact=lambda p: p["km"] / p["dm"] * (1 - math.exp(-p["dm"] * 3 / min(p["dm"], p["dmu"]))), states=["mRNA", "miRNA", "complex"])  # fmt: skip
property_check(archetype="mirna_titration")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# 2023 ---------------------------------------------------------------------------------------- mRNA therapeutics
def _lnp(t, y, p, s):
    M, P, I = y
    return np.array([-p["dM"] * M, p["kt"] * M / (1 + I / p["Ki"]) - p["dP"] * P, s * p["ki"] * M - p["dI"] * I])


_add("Medicine 2023", "Nucleoside-modified mRNA (innate sensing and translation)", key="mrna_lnp", title="mRNA therapeutic: translation limited by innate immune sensing",
     category="PK/PD & PBPK", equations="dM = -dM M; dP = kt M/(1 + I/Ki) - dP P; dI = s ki M - dI I",
     upgrade="innate sensing of unmodified mRNA inhibits translation (s -> 0: nucleoside-modified)  [mRNA]", area="A2",
     params={"dM": (0.05, 0.3), "kt": (5.0, 50.0), "dP": (0.02, 0.2), "M0": (1.0, 10.0), "ki": (0.5, 5.0), "dI": (0.1, 0.5), "Ki": (0.5, 5.0), "imm": (0.5, 1.0)},
     upgrade_param="imm", rhs=_lnp, y0=lambda p: [p["M0"], 0.0, 0.0], T=lambda p: 5 / min(p["dM"], p["dP"]), obs=1, n_ref=4000,
     exact=lambda p: _lin([[-p["dM"], 0], [p["kt"], -p["dP"]]], [0, 0], [p["M0"], 0], 5 / min(p["dM"], p["dP"]), 1), states=["mRNA", "protein", "innate_signal"])  # fmt: skip
property_check(archetype="mrna_lnp")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 1))


# 2021 ------------------------------------------------------------------------------------- Piezo / TRPV channel
def _piezo(t, y, p, s):
    O, In = y
    C = 1 - O - In
    return np.array([p["a"] * C - p["b"] * O - s * p["kin"] * O + p["krec"] * In, s * p["kin"] * O - p["krec"] * In])


def _piezo_exact(p):
    T = 3 / min(p["a"] + p["b"], p["krec"])
    k = p["a"] + p["b"]
    return p["a"] / k * (1 - math.exp(-k * T))


_add("Medicine 2021", "Receptors for temperature and touch (Piezo, TRPV)", key="piezo_channel", title="Stimulus-gated ion channel with inactivation",
     category="Other cell signaling (GPCR, cAMP, PI3K/Akt, mTOR, kinases)", equations="C = 1 - O - I; dO = a C - b O - s kin O + krec I; dI = s kin O - krec I",
     upgrade="channel inactivation under sustained stimulus  [Piezo / TRPV]", area="A2",
     params={"a": (1.0, 10.0), "b": (1.0, 10.0), "kin": (1.0, 10.0), "krec": (0.1, 1.0), "mech": (0.5, 1.0)},
     upgrade_param="mech", rhs=_piezo, y0=lambda p: [0.0, 0.0], T=lambda p: 3 / min(p["a"] + p["b"], p["krec"]), obs=0, n_ref=4000, exact=_piezo_exact,
     states=["open", "inactivated"])  # fmt: skip


@property_check(archetype="piezo_channel")
def _piezo_check(rec, a, p, s, yu):
    C = 1 - yu[0] - yu[1]
    return bool(min(yu[0], yu[1], C) >= -1e-9), {"closed": float(C)}


# 2019 ----------------------------------------------------------------------------------------- oxygen sensing
def _hif(t, y, p, s):
    H, V = y
    return np.array(
        [p["kH"] - p["dH"] * H - s * p["kphd"] * p["O2"] / (p["KO2"] + p["O2"]) * H, p["kv"] * H - p["dv"] * V]
    )


_add("Medicine 2019", "How cells sense and adapt to oxygen (HIF)", key="hif_oxygen", title="HIF and its target gene under oxygen-dependent hydroxylation",
     category="Other cell signaling (GPCR, cAMP, PI3K/Akt, mTOR, kinases)", equations="dH = kH - dH H - s kphd O2/(KO2 + O2) H; dV = kv H - dv V",
     upgrade="PHD hydroxylation and VHL degradation of HIF in normoxia  [oxygen sensing]", area="A2",
     params={"kH": (1.0, 10.0), "dH": (0.05, 0.3), "kv": (0.5, 5.0), "dv": (0.1, 0.5), "kphd": (1.0, 10.0), "O2": (1.0, 20.0), "KO2": (2.0, 10.0), "oxy": (0.5, 1.0)},
     upgrade_param="oxy", rhs=_hif, y0=lambda p: [0.0, 0.0], T=lambda p: 5 / min(p["dH"], p["dv"]), obs=1, n_ref=4000,
     exact=lambda p: _lin([[-p["dH"], 0], [p["kv"], -p["dv"]]], [p["kH"], 0], [0, 0], 5 / min(p["dH"], p["dv"]), 1), states=["HIF", "target_mRNA"])  # fmt: skip
property_check(archetype="hif_oxygen")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# 2016 ------------------------------------------------------------------------------------------------ autophagy
def _auto(t, y, p, s):
    C, A, L = y
    return np.array(
        [p["kc"] - p["d0"] * C - s * p["kseq"] * C, s * p["kseq"] * C - p["kf"] * A, p["kf"] * A - p["kdeg"] * L]
    )


_add("Medicine 2016", "Mechanisms of autophagy", key="autophagy_flux", title="Autophagic flux of damaged cargo",
     category="Kinetic metabolic models", equations="dC = kc - d0 C - s kseq C; dA = s kseq C - kf A; dL = kf A - kdeg L",
     upgrade="sequestration into autophagosomes, lysosome fusion, degradation  [autophagy]", area="A2",
     params={"kc": (1.0, 10.0), "d0": (0.01, 0.05), "kseq": (0.1, 1.0), "kf": (0.2, 2.0), "kdeg": (0.5, 3.0), "flux": (0.5, 1.0)},
     upgrade_param="flux", rhs=_auto, y0=lambda p: [0.0, 0.0, 0.0], T=lambda p: 3 / p["d0"], obs=0, n_ref=4000,
     exact=lambda p: p["kc"] / p["d0"] * (1 - math.exp(-3)), states=["cargo", "autophagosome", "autolysosome"])  # fmt: skip


@property_check(archetype="autophagy_flux")
def _auto_check(rec, a, p, s, yu):
    d = a.rhs(0.0, yu, p, s)
    resid = d.sum() - (p["kc"] - p["d0"] * yu[0] - p["kdeg"] * yu[2])
    ok, info = _lower(rec, a, p, s, yu, 0)
    return ok and abs(resid) < 1e-9 * max(1.0, p["kc"]), dict(info, mass_balance_residual=float(resid))


# 2015 -------------------------------------------------------------------------------------------- antimalarials
def _mal_A(p):
    return [
        [-p["kr"], 0, p["m"] * p["e"] * p["ks"], 0],
        [p["kr"], -p["kt"], 0, 0],
        [0, p["kt"], -p["ks"], 0],
        [0, 0, 0, -p["kd"]],
    ]


def _malaria(t, y, p, s):
    R, Tr, S, D = y
    kill = s * p["kmax"] * D / (p["EC50"] + D)
    return np.array(
        [
            p["m"] * p["e"] * p["ks"] * S - p["kr"] * R - kill * R,
            p["kr"] * R - p["kt"] * Tr - kill * Tr,
            p["kt"] * Tr - p["ks"] * S,
            -p["kd"] * D,
        ]
    )


_add("Medicine 2015", "Therapies against malaria (artemisinin)", key="malaria_stage", title="Stage-structured blood-stage malaria under artemisinin",
     category="Immunology & host-pathogen", equations="rings -> trophozoites -> schizonts -> m e merozoite invasions; kill = s kmax D/(EC50 + D) on rings and trophozoites",
     upgrade="stage-specific artemisinin killing  [antimalarial]", area="A2",
     params={"kr": (1 / 20, 1 / 12), "kt": (1 / 20, 1 / 12), "ks": (1 / 20, 1 / 12), "m": (8.0, 16.0), "e": (0.05, 0.15), "kd": (0.2, 0.7), "D0": (1.0, 10.0),
             "kmax": (0.1, 0.5), "EC50": (0.5, 5.0), "R0": (1e3, 1e5), "drug": (0.5, 1.0)},
     upgrade_param="drug", rhs=_malaria, y0=lambda p: [p["R0"], 0.0, 0.0, p["D0"]], T=lambda p: 96.0, obs=0, n_ref=4000,
     exact=lambda p: _lin(_mal_A(p), [0, 0, 0, 0], [p["R0"], 0, 0, p["D0"]], 96.0, 0), states=["rings", "trophozoites", "schizonts", "drug"])  # fmt: skip
property_check(archetype="malaria_stage")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# 2014 ---------------------------------------------------------------------------------------- spatial navigation
NRING = 16
_TH = 2 * np.pi * np.arange(NRING) / NRING


def _f(x, rmax):
    return rmax * np.maximum(np.tanh(x / rmax), 0.0)


def _ring_input(p):
    return p["I0"] * np.exp((np.cos(_TH) - 1) / p["w"] ** 2)


def _ring(t, y, p, s):
    W = (p["J0"] + p["J1"] * np.cos(_TH[:, None] - _TH[None, :])) / NRING
    return -y + _f(_ring_input(p) + s * W @ y, p["rmax"])


_add("Medicine 2014", "Cells that constitute a positioning system in the brain", key="ring_attractor", title="Ring attractor network (head-direction / grid-cell module)",
     category="Neuronal & neural-mass models", equations="dr_i = -r_i + f(I_i + s sum_j W_ij r_j), W_ij = (J0 + J1 cos(theta_i - theta_j))/N, f = rmax tanh(x/rmax)+",
     upgrade="recurrent excitation with global inhibition sharpens and sustains the activity bump  [attractor]", area="A2",
     params={"I0": (0.5, 2.0), "w": (0.6, 1.2), "J0": (-2.0, -1.0), "J1": (2.0, 6.0), "rmax": (5.0, 10.0), "rec": (0.5, 1.0)},
     upgrade_param="rec", rhs=_ring, y0=lambda p: [0.0] * NRING, T=lambda p: 10.0, obs=0, n_ref=3000,
     exact=lambda p: float(_f(_ring_input(p), p["rmax"])[0] * (1 - math.exp(-10.0))), states=[f"r{i}" for i in range(NRING)])  # fmt: skip


@property_check(archetype="ring_attractor")
def _ring_check(rec, a, p, s, yu):
    yb = _base_end(a, p)

    def sharp(r):
        return float((r[0] - r.mean()) / max(r.mean(), 1e-12))

    return sharp(yu) >= sharp(yb) - 1e-9 and bool((yu >= 0).all()), {
        "sharpness_base": sharp(yb),
        "sharpness_upgraded": sharp(yu),
    }


# 2013 ------------------------------------------------------------------------------------------ vesicle traffic
def _tm(t, y, p, s):
    x, u = y
    return np.array([(1 - x) / p["trec"] - u * p["rho"] * x, (p["U"] - u) / p["tf"] + s * p["U"] * (1 - u) * p["rho"]])


def _tm_exact(p):
    k = 1 / p["trec"] + p["U"] * p["rho"]
    xs = (1 / p["trec"]) / k
    return xs + (1 - xs) * math.exp(-k * 3.0)


_add("Medicine 2013", "Machinery regulating vesicle traffic", key="synapse_tm", title="Synaptic vesicle depletion and release facilitation (Tsodyks-Markram)",
     category="Neuronal & neural-mass models", equations="dx = (1 - x)/trec - u rho x; du = (U - u)/tf + s U (1 - u) rho",
     upgrade="activity-dependent facilitation of vesicle release probability  [vesicle traffic]", area="A2",
     params={"U": (0.1, 0.5), "trec": (0.2, 1.0), "tf": (0.5, 2.0), "rho": (5.0, 30.0), "fac": (0.5, 1.0)},
     upgrade_param="fac", rhs=_tm, y0=lambda p: [1.0, p["U"]], T=lambda p: 3.0, obs=0, n_ref=4000, exact=_tm_exact, states=["available_vesicles", "release_prob"])  # fmt: skip


@property_check(archetype="synapse_tm")
def _tm_check(rec, a, p, s, yu):
    return bool(-1e-9 <= yu[0] <= 1 + 1e-9 and p["U"] - 1e-9 <= yu[1] <= 1 + 1e-9), {
        "x": float(yu[0]),
        "u": float(yu[1]),
    }


# 2012 --------------------------------------------------------------------------------------- iPS reprogramming
def _ips(t, y, p, s):
    P = max(y[0], 0.0)
    return np.array([p["a0"] + p["kO"] - p["dP"] * P + s * p["a"] * P ** p["n"] / (p["K"] ** p["n"] + P ** p["n"])])


_add("Medicine 2012", "Reprogramming mature cells to pluripotency", key="ips_switch", title="Pluripotency factor driven by OSKM with positive auto-regulation",
     category="Gene regulatory networks (logical / kinetic)", equations="dP = a0 + kO - dP P + s a P^n/(K^n + P^n)",
     upgrade="positive auto-regulation of the pluripotency network (bistable switch)  [reprogramming]", area="A2",
     params={"a0": (0.01, 0.1), "kO": (0.1, 1.0), "dP": (0.1, 0.5), "a": (1.0, 4.0), "K": (0.5, 2.0), "n": (2.0, 4.0), "fb": (0.5, 1.0)},
     upgrade_param="fb", rhs=_ips, y0=lambda p: [0.0], T=lambda p: 10 / p["dP"], obs=0, n_ref=3000,
     exact=lambda p: (p["a0"] + p["kO"]) / p["dP"] * (1 - math.exp(-10)), states=["pluripotency_factor"])  # fmt: skip


@property_check(archetype="ips_switch")
def _ips_check(rec, a, p, s, yu):
    yb = _base_end(a, p)
    P = np.linspace(0, 20 * (p["a"] + p["a0"] + p["kO"]) / p["dP"], 20001)
    f = p["a0"] - p["dP"] * P + s * p["a"] * P ** p["n"] / (p["K"] ** p["n"] + P ** p["n"])  # OSKM withdrawn (kO = 0)
    roots = int(np.sum(np.diff(np.sign(f)) != 0))
    return bool(yu[0] >= yb[0] - 1e-9), {"steady_states_without_OSKM": roots, "bistable_memory": roots >= 3}


# 2010 ------------------------------------------------------------------------------------------------------ IVF
def _ivf(t, y, p, s):
    F, G = y
    return np.array([-p["ke"] * F, p["kg"] * F - s * p["ka"] * G * p["Fth"] / (F + p["Fth"])])


_add("Medicine 2010", "In vitro fertilisation (ovarian stimulation)", key="ivf_follicle", title="FSH stimulation and follicle growth with atresia",
     category="Integrative physiology", equations="dF = -ke F; dG = kg F - s ka G Fth/(F + Fth)",
     upgrade="follicle atresia when FSH falls below threshold  [IVF]", area="A2",
     params={"F0": (5.0, 20.0), "ke": (0.02, 0.1), "kg": (0.005, 0.02), "G0": (4.0, 8.0), "ka": (0.002, 0.01), "Fth": (2.0, 8.0), "atr": (0.5, 1.0)},
     upgrade_param="atr", rhs=_ivf, y0=lambda p: [p["F0"], p["G0"]], T=lambda p: 5 / p["ke"], obs=1, n_ref=3000,
     exact=lambda p: p["G0"] + p["kg"] * p["F0"] / p["ke"] * (1 - math.exp(-5)), states=["FSH", "follicle_mm"])  # fmt: skip
property_check(archetype="ivf_follicle")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 1))


# 2009 ----------------------------------------------------------------------------------------------- telomeres
def _tel(t, y, p, s):
    N, L = y
    h = 1 / (1 + s * (p["Lc"] / max(L, 1e-6)) ** p["mh"])
    return np.array([p["r"] * N * h, -p["delta"] * p["r"] * h])


_add("Medicine 2009", "How telomeres and telomerase protect chromosomes", key="telomere_limit", title="Cell proliferation limited by telomere shortening",
     category="Tumor growth & oncology", equations="h = 1/(1 + s (Lc/L)^m); dN = r N h; dL = -delta r h",
     upgrade="replicative senescence as telomeres approach the critical length  [telomeres]", area="A2",
     params={"r": (0.3, 1.0), "N0": (1e3, 1e4), "L0": (8.0, 12.0), "delta": (0.05, 0.2), "Lc": (3.0, 5.0), "mh": (4.0, 8.0), "sen": (0.5, 1.0)},
     upgrade_param="sen", rhs=_tel, y0=lambda p: [p["N0"], p["L0"]], T=lambda p: 20.0, obs=0, n_ref=4000,
     exact=lambda p: p["N0"] * math.exp(p["r"] * 20.0), states=["cells", "telomere_kb"])  # fmt: skip
property_check(archetype="telomere_limit")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# 2008 ---------------------------------------------------------------------------------------------------- HPV
def _hpv(t, y, p, s):
    I, E = y
    return np.array(
        [p["beta"] * I * (1 - I / p["Imax"]) - p["kE"] * E * I, s * p["aE"] * I / (1 + I / p["Imax"]) - p["dE"] * E]
    )


_add("Medicine 2008", "Human papilloma virus and cervical cancer", key="hpv_clearance", title="HPV-infected epithelium with adaptive immune clearance",
     category="Immunology & host-pathogen", equations="dI = beta I (1 - I/Imax) - kE E I; dE = s aE I/(1 + I/Imax) - dE E",
     upgrade="effector response that clears infected keratinocytes  [HPV]", area="A2",
     params={"beta": (0.2, 0.6), "I0": (1.0, 10.0), "Imax": (1e4, 1e5), "aE": (0.001, 0.01), "dE": (0.05, 0.2), "kE": (0.01, 0.05), "imm": (0.5, 1.0)},
     upgrade_param="imm", rhs=_hpv, y0=lambda p: [p["I0"], 0.0], T=lambda p: 60.0, obs=0, n_ref=4000,
     exact=lambda p: p["Imax"] / (1 + (p["Imax"] / p["I0"] - 1) * math.exp(-p["beta"] * 60.0)), states=["infected_cells", "effectors"])  # fmt: skip
property_check(archetype="hpv_clearance")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


# 2006 ----------------------------------------------------------------------------------------------------- RNAi
def _rnai(t, y, p, s):
    m, R = y
    return np.array([p["km"] - p["dm"] * m - s * p["kcat"] * R * m / (p["Km"] + m), -p["dR"] * R])


_add("Medicine 2006", "RNA interference", key="rnai_knockdown", title="siRNA knockdown by catalytic RISC",
     category="Gene regulatory networks (logical / kinetic)", equations="dm = km - dm m - s kcat R m/(Km + m); dR = -dR R",
     upgrade="RISC-guided catalytic cleavage of the target mRNA  [RNAi]", area="A2",
     params={"km": (1.0, 10.0), "dm": (0.1, 0.5), "R0": (0.5, 5.0), "dR": (0.01, 0.05), "kcat": (0.5, 5.0), "Km": (5.0, 50.0), "kd": (0.5, 1.0)},
     upgrade_param="kd", rhs=_rnai, y0=lambda p: [p["km"] / p["dm"], p["R0"]], T=lambda p: 3 / p["dm"], obs=0, n_ref=3000,
     exact=lambda p: p["km"] / p["dm"], states=["target_mRNA", "RISC"])  # fmt: skip


@property_check(archetype="rnai_knockdown")
def _rnai_check(rec, a, p, s, yu):
    R_ex = p["R0"] * math.exp(-p["dR"] * a.T(p))
    ok, info = _lower(rec, a, p, s, yu, 0)
    return ok and abs(yu[1] - R_ex) / R_ex < 1e-9, dict(info, risc_not_consumed=float(abs(yu[1] - R_ex) / R_ex))


# 2026 ----------------------------------------------------------------------------------------------- optogenetics
def _chr2(t, y, p, s):
    V, C, O, D = y
    return np.array([(-p["gL"] * (V - p["EL"]) - s * p["g"] * O * (V - p["Ec"]) + p["Iinj"]) / p["Cm"],
                     -p["ka"] * p["light"] * C + p["kr"] * D, p["ka"] * p["light"] * C - p["kd"] * O, p["kd"] * O - p["kr"] * D])  # fmt: skip


def _chr2_exact(p):
    Vinf = p["EL"] + p["Iinj"] / p["gL"]
    return Vinf + (p["EL"] - Vinf) * math.exp(-p["gL"] / p["Cm"] * 50.0)


_add("Medicine 2026", "Light-gated ion channels and optogenetics", key="chr2_optogenetics", title="Neuron with channelrhodopsin-2 under a light pulse",
     category="Neuronal & neural-mass models", equations="Cm dV = -gL (V - EL) - s g O (V - Ec) + Iinj; C -> O (ka light), O -> D (kd), D -> C (kr)",
     upgrade="light-gated channelrhodopsin current (three-state photocycle)  [optogenetics]", area="A2",
     params={"Cm": (1.0, 1.0), "gL": (0.05, 0.1), "EL": (-70.0, -65.0), "Ec": (0.0, 0.0), "Iinj": (0.0, 0.5), "g": (0.5, 2.0), "light": (1.0, 10.0),
             "ka": (0.5, 2.0), "kd": (0.1, 0.3), "kr": (0.01, 0.05), "opto": (0.5, 1.0)},
     upgrade_param="opto", rhs=_chr2, y0=lambda p: [p["EL"], 1.0, 0.0, 0.0], T=lambda p: 50.0, obs=0, n_ref=4000, positive=False, exact=_chr2_exact,
     nsteps=lambda p: int(50.0 * (p["ka"] * p["light"] + p["kd"] + p["g"] / p["Cm"]) * 2),
     states=["V_mV", "ChR2_closed", "ChR2_open", "ChR2_desensitised"])  # fmt: skip


@property_check(archetype="chr2_optogenetics")
def _chr2_check(rec, a, p, s, yu):
    yb = _base_end(a, p)
    tot = yu[1] + yu[2] + yu[3]
    return bool(abs(tot - 1) < 1e-9 and min(yu[1:]) >= -1e-9 and yu[0] >= yb[0] - 1e-9), {
        "photocycle_total": float(tot),
        "depolarisation_mV": float(yu[0] - yb[0]),
    }


# Chemistry 2026 ---------------------------------------------------------------------------------- homochirality
def _frank(t, y, p, s):
    L, D = y
    sat = 1 - (L + D) / p["Cmax"]
    return np.array(
        [
            p["k"] - p["d"] * L + s * (p["ka"] * L * sat - p["kin"] * L * D),
            p["k"] - p["d"] * D + s * (p["ka"] * D * sat - p["kin"] * L * D),
        ]
    )


def _frank_exact(p):
    c0 = 0.01
    return p["k"] / p["d"] + (c0 * (1 + p["ee0"]) - p["k"] / p["d"]) * math.exp(-p["d"] * 30.0)


_add("Chemistry 2026", "Non-linear effects and autocatalysis in asymmetric synthesis", key="frank_homochirality", title="Emergence of homochirality (Frank / Soai autocatalysis)",
     category="Kinetic metabolic models", equations="dL = k - d L + s (ka L (1 - (L + D)/Cmax) - kin L D); dD likewise",
     upgrade="asymmetric autocatalysis with mutual inhibition amplifies a small enantiomeric excess  [homochirality]", area="A2",
     params={"k": (0.001, 0.01), "d": (0.05, 0.2), "ka": (0.5, 2.0), "kin": (1.0, 5.0), "Cmax": (1.0, 1.0), "ee0": (0.001, 0.01), "auto": (0.5, 1.0)},
     upgrade_param="auto", rhs=_frank, y0=lambda p: [0.01 * (1 + p["ee0"]), 0.01 * (1 - p["ee0"])], T=lambda p: 30.0, obs=0, n_ref=4000, exact=_frank_exact,
     states=["L_enantiomer", "D_enantiomer"])  # fmt: skip


@property_check(archetype="frank_homochirality")
def _frank_check(rec, a, p, s, yu):
    yb = _base_end(a, p)

    def ee(y):
        return float((y[0] - y[1]) / (y[0] + y[1]))

    return ee(yu) > ee(yb), {"ee_base": ee(yb), "ee_upgraded": ee(yu), "ee_initial": p["ee0"]}


# Chemistry 2020 ----------------------------------------------------------------------------------------- CRISPR
def _crispr(t, y, p, s):
    R, U, C, H, N = y
    cut = p["kc"] * R * U
    return np.array([-p["kdeg"] * R, -cut, cut - (s * p["khdr"] + p["knhej"]) * C, s * p["khdr"] * C, p["knhej"] * C])


_add("Chemistry 2020", "CRISPR/Cas9 genome editing", key="crispr_editing", title="Cas9 cutting and repair by NHEJ or HDR",
     category="Synthetic gene circuits", equations="dR = -kdeg R; dU = -kc R U; dC = kc R U - (s khdr + knhej) C; dH = s khdr C; dN = knhej C",
     upgrade="homology-directed repair competes with NHEJ when a donor template is present  [CRISPR]", area="A2",
     params={"kdeg": (0.05, 0.2), "R0": (1.0, 3.0), "kc": (0.2, 1.0), "knhej": (0.2, 1.0), "khdr": (0.05, 0.5), "hdr": (0.5, 1.0)},
     upgrade_param="hdr", rhs=_crispr, y0=lambda p: [p["R0"], 1.0, 0.0, 0.0, 0.0], T=lambda p: 48.0, obs=4, n_ref=4000,
     states=["Cas9_RNP", "uncut", "cut", "HDR_edited", "indel"])  # fmt: skip


@property_check(archetype="crispr_editing")
def _crispr_check(rec, a, p, s, yu):
    tot = yu[1] + yu[2] + yu[3] + yu[4]
    ok, info = _lower(rec, a, p, s, yu, 4)
    return ok and abs(tot - 1) < 1e-9, dict(info, alleles_total=float(tot))


# Chemistry 2015 ------------------------------------------------------------------------------------- DNA repair
def _dna(t, y, p, s):
    D, Rp, M = y
    mis = s * p["kmis"] * D * D
    return np.array([-p["kr"] * D - mis, p["kr"] * D, mis])


_add("Chemistry 2015", "Mechanistic studies of DNA repair", key="dna_repair", title="DNA damage repair with pairwise misrepair",
     category="Tumor growth & oncology", equations="dD = -kr D - s kmis D^2; dRepaired = kr D; dMisrepaired = s kmis D^2",
     upgrade="pairwise misrepair of lesions (Lea-Catcheside) alongside first-order repair  [DNA repair]", area="A2",
     params={"D0": (10.0, 100.0), "kr": (0.1, 1.0), "kmis": (0.001, 0.01), "mis": (0.5, 1.0)},
     upgrade_param="mis", rhs=_dna, y0=lambda p: [p["D0"], 0.0, 0.0], T=lambda p: 5 / p["kr"], obs=1, n_ref=3000,
     exact=lambda p: p["D0"] * (1 - math.exp(-5)), states=["lesions", "repaired", "misrepaired"])  # fmt: skip


@property_check(archetype="dna_repair")
def _dna_check(rec, a, p, s, yu):
    tot = float(yu.sum())
    ok, info = _lower(rec, a, p, s, yu, 1)
    return ok and abs(tot - p["D0"]) / p["D0"] < 1e-9, dict(info, lesion_balance=tot)


# Chemistry 2018 ----------------------------------------------------------------------------- directed evolution
NV = 5


def _fit(p):
    return p["f0"] * (1 + p["df"] * np.arange(NV))


def _Q(mu):
    Q = np.eye(NV) * (1 - mu)
    for j in range(NV):
        nb = [i for i in (j - 1, j + 1) if 0 <= i < NV]
        for i in nb:
            Q[i, j] = mu / len(nb)
    return Q


def _qs(t, y, p, s):
    f = _fit(p)
    phi = float(f @ y)
    return _Q(s * p["mu0"]) @ (f * y) - phi * y


def _qs_exact(p):
    x0 = np.array([0.96] + [0.01] * (NV - 1))
    w = x0 * np.exp(_fit(p) * 20.0)
    return float(w[-1] / w.sum())


_add("Chemistry 2018", "Directed evolution of enzymes", key="quasispecies", title="Mutation-selection dynamics of enzyme variants (quasispecies)",
     category="Antimicrobial resistance & evolution", equations="dx_i = sum_j Q_ij f_j x_j - phi x_i, phi = sum f x, Q = nearest-neighbour mutation at rate s mu0",
     upgrade="mutation between variants (Eigen quasispecies) during selection  [directed evolution]", area="A5",
     params={"f0": (0.5, 1.5), "df": (0.05, 0.3), "mu0": (0.01, 0.1), "evo": (0.5, 1.0)},
     upgrade_param="evo", rhs=_qs, y0=lambda p: [0.96] + [0.01] * (NV - 1), T=lambda p: 20.0, obs=NV - 1, n_ref=3000, exact=_qs_exact,
     states=[f"variant_{i}" for i in range(NV)])  # fmt: skip


@property_check(archetype="quasispecies")
def _qs_check(rec, a, p, s, yu):
    yb = _base_end(a, p)
    f = _fit(p)
    return bool(abs(yu.sum() - 1) < 1e-9 and f @ yu <= f @ yb + 1e-9), {
        "total": float(yu.sum()),
        "mean_fitness_base": float(f @ yb),
        "mean_fitness_upgraded": float(f @ yu),
    }


# Chemistry 2008 -------------------------------------------------------------------------------------------- GFP
def _gfp(t, y, p, s):
    I, F = y
    return np.array([s * p["kp"] - (p["km"] + p["d"]) * I, (1 - s) * p["kp"] + p["km"] * I - p["d"] * F])


_add("Chemistry 2008", "Green fluorescent protein", key="gfp_maturation", title="GFP reporter with fluorophore maturation",
     category="Synthetic gene circuits", equations="dI = s kp - (km + d) I; dF = (1 - s) kp + km I - d F",
     upgrade="newly made GFP passes through a dark immature state  [GFP]", area="A2",
     params={"kp": (1.0, 10.0), "km": (0.05, 1.0), "d": (0.01, 0.1), "mat": (0.5, 1.0)},
     upgrade_param="mat", rhs=_gfp, y0=lambda p: [0.0, 0.0], T=lambda p: 3 / p["d"], obs=1, n_ref=3000,
     exact=lambda p: p["kp"] / p["d"] * (1 - math.exp(-3)), states=["immature", "fluorescent"])  # fmt: skip


@property_check(archetype="gfp_maturation")
def _gfp_check(rec, a, p, s, yu):
    tot_ex = p["kp"] / p["d"] * (1 - math.exp(-p["d"] * a.T(p)))
    tot = float(yu.sum())
    ok, info = _lower(rec, a, p, s, yu, 1)
    return ok and abs(tot - tot_ex) / tot_ex < 1e-6, dict(info, total_protein=tot, total_exact=tot_ex)


PACK_KEYS = [a.key for a in PACK]
