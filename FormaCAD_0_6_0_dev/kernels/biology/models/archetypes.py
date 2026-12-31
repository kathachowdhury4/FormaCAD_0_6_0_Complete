"""Biological model archetypes behind the 20,000 extension models (BIO-03001 ... BIO-23000).

Each archetype is an ODE system written out here (where a published specification is not available, the platform's
own canonical formulation is used) with:
  rhs(t, y, p, s)  right-hand side; s is the strength of the designated upgrade (s = 0 -> base model)
  y0(p), T(p)      initial state and horizon; obs is the observable state index
  exact(p)         closed-form value of the observable at T for the base model, or None -> a high-accuracy reference
                   (Radau, rtol 1e-11) is used instead
  area             the designated upgrade area (A1 hierarchical, A2 hybrid / missing term, A3 cooperativity /
                   uncertainty, A4 emulator-style smooth surrogate term, A5 representation / mixture)
Numerical solver: fixed-step RK4 with n steps (convergence is checked by halving n).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import special
from scipy.linalg import expm


@dataclass
class BioArch:
    key: str
    title: str
    category: str
    equations: str
    upgrade: str
    area: str
    params: dict
    upgrade_param: str
    rhs: Callable
    y0: Callable
    T: Callable
    obs: int = 0
    exact: Callable | None = None
    n_ref: int = 2000
    tol: float = 1e-6
    positive: bool = True
    nsteps: Callable | None = None  # stiffness-aware step count n(p); the RK4 step stays inside its stability region
    abs_floor: float = (
        0.0  # absolute floor for relative errors (e.g. one bacterium) when the observable can approach zero
    )
    states: list = field(default_factory=list)

    def steps(self, p) -> int:
        n = self.n_ref if self.nsteps is None else max(self.n_ref, int(self.nsteps(p)))
        return n + n % 2


B: list[BioArch] = []


def arch(**kw):
    B.append(BioArch(**kw))


def _lin_exact(A, y0, T, obs):
    return float((expm(np.asarray(A, float) * T) @ np.asarray(y0, float))[obs])


# ------------------------------------------------------------------------------------------------ pharmacokinetics
arch(key="pk1_iv", title="One-compartment IV bolus pharmacokinetics", category="PK/PD & PBPK", equations="dC/dt = -k C",
     upgrade="cohort-specific clearance k (1 + s)  [A1 hierarchical]", area="A1", params={"k": (0.05, 1.0), "C0": (1, 100), "cohort": (0.1, 0.5)}, upgrade_param="cohort",
     rhs=lambda t, y, p, s: np.array([-p["k"] * (1 + s) * y[0]]), y0=lambda p: [p["C0"]], T=lambda p: 2 / p["k"], exact=lambda p: p["C0"] * math.exp(-2), states=["C"])  # fmt: skip
arch(key="pk1_oral", title="One-compartment oral absorption", category="PK/PD & PBPK", equations="dA/dt = -ka A; dC/dt = ka A/V - k C",
     upgrade="saturable (second-order) elimination s C^2  [A2 missing term]", area="A2", params={"ka": (0.5, 3.0), "k": (0.05, 0.4), "D": (10, 500), "V": (5, 80), "sat": (1e-3, 2e-2)}, upgrade_param="sat",
     rhs=lambda t, y, p, s: np.array([-p["ka"] * y[0], p["ka"] * y[0] / p["V"] - p["k"] * y[1] - s * y[1] ** 2]), y0=lambda p: [p["D"], 0.0], T=lambda p: 3 / p["k"], obs=1,
     exact=lambda p: p["D"] / p["V"] * p["ka"] / (p["ka"] - p["k"]) * (math.exp(-p["k"] * 3 / p["k"]) - math.exp(-p["ka"] * 3 / p["k"])), states=["A_gut", "C"])  # fmt: skip
arch(key="pk2", title="Two-compartment pharmacokinetics", category="PK/PD & PBPK", equations="dC1/dt = -(k10 + k12) C1 + k21 C2; dC2/dt = k12 C1 - k21 C2",
     upgrade="patient-group scaling of k10: (1 + s)  [A1 hierarchical]", area="A1", params={"k10": (0.05, 0.5), "k12": (0.1, 1.0), "k21": (0.05, 0.8), "C0": (1, 100), "cohort": (0.1, 0.5)}, upgrade_param="cohort",
     rhs=lambda t, y, p, s: np.array([-(p["k10"] * (1 + s) + p["k12"]) * y[0] + p["k21"] * y[1], p["k12"] * y[0] - p["k21"] * y[1]]), y0=lambda p: [p["C0"], 0.0], T=lambda p: 3 / p["k10"],
     exact=lambda p: _lin_exact([[-(p["k10"] + p["k12"]), p["k21"]], [p["k12"], -p["k21"]]], [p["C0"], 0], 3 / p["k10"], 0), states=["C_central", "C_peripheral"])  # fmt: skip
arch(key="mm_elim", title="Michaelis-Menten drug elimination", category="PK/PD & PBPK", equations="dC/dt = -Vmax C / (Km + C)",
     upgrade="parallel linear clearance s C  [A2 missing term]", area="A2", params={"Vmax": (0.5, 20), "Km": (0.5, 20), "C0": (1, 100), "lin": (0.01, 0.2)}, upgrade_param="lin",
     rhs=lambda t, y, p, s: np.array([-p["Vmax"] * y[0] / (p["Km"] + y[0]) - s * y[0]]), y0=lambda p: [p["C0"]], T=lambda p: 0.5 * p["C0"] / p["Vmax"],
     exact=lambda p: float(p["Km"] * special.lambertw(p["C0"] / p["Km"] * math.exp((p["C0"] - p["Vmax"] * 0.5 * p["C0"] / p["Vmax"]) / p["Km"])).real), states=["C"])  # fmt: skip
arch(key="effect_cpt", title="Effect-compartment pharmacodynamics", category="PK/PD & PBPK", equations="dC/dt = -k C; dCe/dt = ke0 (C - Ce)",
     upgrade="tolerance: effect-site loss s Ce^2  [A2 missing term]", area="A2", params={"k": (0.05, 0.5), "ke0": (0.2, 3.0), "C0": (1, 50), "tol_": (1e-3, 2e-2)}, upgrade_param="tol_",
     rhs=lambda t, y, p, s: np.array([-p["k"] * y[0], p["ke0"] * (y[0] - y[1]) - s * y[1] ** 2]), y0=lambda p: [p["C0"], 0.0], T=lambda p: 2 / p["k"], obs=1,
     exact=lambda p: _lin_exact([[-p["k"], 0], [p["ke0"], -p["ke0"]]], [p["C0"], 0], 2 / p["k"], 1), states=["C", "Ce"])  # fmt: skip

# ------------------------------------------------------------------------------------------------ growth / oncology
arch(key="logistic", title="Logistic population or tumour growth", category="Tumor growth & oncology", equations="dN/dt = r N (1 - N/K)",
     upgrade="treatment kill s N  [A2 missing term]", area="A2", params={"r": (0.05, 1.0), "K": (1e3, 1e9), "N0f": (0.001, 0.2), "kill": (0.01, 0.3)}, upgrade_param="kill",
     rhs=lambda t, y, p, s: np.array([p["r"] * y[0] * (1 - y[0] / p["K"]) - s * p["r"] * y[0]]), y0=lambda p: [p["N0f"] * p["K"]], T=lambda p: 5 / p["r"],
     exact=lambda p: p["K"] / (1 + (1 / p["N0f"] - 1) * math.exp(-5)), states=["N"])  # fmt: skip
arch(key="gompertz", title="Gompertz tumour growth", category="Tumor growth & oncology", equations="dV/dt = a V ln(K/V)",
     upgrade="patient-specific growth rate a (1 + s)  [A1 hierarchical]", area="A1", params={"a": (0.02, 0.5), "K": (100, 1e4), "V0f": (0.001, 0.1), "cohort": (0.1, 0.5)}, upgrade_param="cohort",
     rhs=lambda t, y, p, s: np.array([p["a"] * (1 + s) * y[0] * math.log(p["K"] / max(y[0], 1e-300))]), y0=lambda p: [p["V0f"] * p["K"]], T=lambda p: 3 / p["a"],
     exact=lambda p: p["K"] * math.exp(math.log(p["V0f"]) * math.exp(-3)), states=["V"])  # fmt: skip
arch(key="resistance", title="Sensitive and resistant tumour populations under therapy", category="Tumor growth & oncology", equations="dS/dt = (g - d) S; dR/dt = g R",
     upgrade="mutation from S to R at rate s g  [A5 mixture representation]", area="A5", params={"g": (0.05, 0.5), "d": (0.1, 1.0), "S0": (1e5, 1e8), "R0f": (1e-6, 1e-3), "mut": (1e-6, 1e-4)}, upgrade_param="mut",
     rhs=lambda t, y, p, s: np.array([(p["g"] - p["d"]) * y[0] - s * p["g"] * y[0], p["g"] * y[1] + s * p["g"] * y[0]]), y0=lambda p: [p["S0"], p["R0f"] * p["S0"]], T=lambda p: 2 / p["g"], obs=1,
     exact=lambda p: p["R0f"] * p["S0"] * math.exp(2), states=["S", "R"])  # fmt: skip


# ------------------------------------------------------------------------------------------------ epidemiology / infection
def _sir(t, y, p, s):
    S, I, R = y
    b, g = p["beta"], p["gamma"]
    return np.array([-b * S * I + s * p["gamma"] * R, b * S * I - g * I, g * I - s * p["gamma"] * R])


arch(key="sir", title="SIR epidemic", category="Epidemiology", equations="dS/dt = -b S I; dI/dt = b S I - g I; dR/dt = g I",
     upgrade="waning immunity s g R -> S  [A2 missing term]", area="A2", params={"beta": (0.2, 1.0), "gamma": (0.05, 0.3), "I0": (1e-4, 1e-2), "wane": (0.01, 0.1)}, upgrade_param="wane",
     rhs=_sir, y0=lambda p: [1 - p["I0"], p["I0"], 0.0], T=lambda p: 20 / p["gamma"], obs=2, states=["S", "I", "R"])  # fmt: skip


def _seir(t, y, p, s):
    S, E, I, R = y
    b = p["beta"] * (1 + s)
    return np.array(
        [
            -b * S * I,
            b * S * I - p["sigma"] * E,
            p["sigma"] * E - p["gamma"] * I,
            p["gamma"] * I,
        ]
    )


arch(key="seir", title="SEIR epidemic with latency", category="Epidemiology", equations="SEIR compartments with latency rate sigma",
     upgrade="age-group contact factor b (1 + s)  [A1 hierarchical]", area="A1", params={"beta": (0.2, 1.0), "sigma": (0.1, 0.5), "gamma": (0.05, 0.3), "I0": (1e-4, 1e-2), "cohort": (0.05, 0.3)},
     upgrade_param="cohort", rhs=_seir, y0=lambda p: [1 - p["I0"], 0, p["I0"], 0.0], T=lambda p: 20 / p["gamma"], obs=3, states=["S", "E", "I", "R"])  # fmt: skip


def _viral(t, y, p, s):
    T_, I, V = y
    return np.array(
        [
            p["lam"] - p["dT"] * T_ - p["b"] * T_ * V * (1 - s),
            p["b"] * T_ * V * (1 - s) - p["delta"] * I,
            p["pv"] * I - p["c"] * V,
        ]
    )


arch(key="viral", title="Target-cell-limited viral dynamics", category="Immunology & host-pathogen", equations="dT/dt = lam - dT T - b T V; dI/dt = b T V - delta I; dV/dt = p I - c V",
     upgrade="antiviral efficacy s on infection  [A1 treatment arm]", area="A1", params={"lam": (1e3, 1e4), "dT": (0.01, 0.1), "b": (1e-8, 1e-7), "delta": (0.5, 1.5), "pv": (100, 2000), "c": (3, 20), "eff": (0.1, 0.6)},
     upgrade_param="eff", rhs=_viral, y0=lambda p: [p["lam"] / p["dT"], 0.0, 1e-3], T=lambda p: 60.0, obs=2, n_ref=6000, tol=1e-5, states=["T", "I", "V"])  # fmt: skip


def _tcell(t, y, p, s):
    A, T_ = y
    return np.array(
        [
            -p["ca"] * A,
            p["rho"] * A / (A + p["K"]) * T_ - p["d"] * T_ - s * T_ * T_ / p["Tmax"],
        ]
    )


arch(key="tcell", title="Antigen-driven T-cell expansion and contraction", category="Immunology & host-pathogen", equations="dA/dt = -ca A; dT/dt = rho A/(A + K) T - d T",
     upgrade="niche competition s T^2/Tmax  [A2 missing term]", area="A2", params={"ca": (0.5, 2.0), "rho": (0.5, 1.5), "K": (1.0, 10), "d": (0.05, 0.3), "Tmax": (1e4, 1e6), "comp": (0.1, 1.0)},
     upgrade_param="comp", rhs=_tcell, y0=lambda p: [10.0, 100.0], T=lambda p: 30.0, obs=1, n_ref=3000, states=["Antigen", "T"])  # fmt: skip


# ------------------------------------------------------------------------------------------------ ecology / microbiome
def _lv(t, y, p, s):
    x, z = y
    return np.array(
        [
            p["a"] * x * (1 - s * x / p["Kx"]) - p["b"] * x * z,
            p["dl"] * p["b"] * x * z - p["g"] * z,
        ]
    )


arch(key="lotka", title="Predator-prey (Lotka-Volterra)", category="Population ecology & microbiome", equations="dx/dt = a x - b x z; dz/dt = e b x z - g z",
     upgrade="prey carrying capacity s x/K  [A2 missing term]", area="A2", params={"a": (0.5, 1.5), "b": (0.01, 0.05), "dl": (0.2, 0.8), "g": (0.3, 1.0), "Kx": (200, 2000), "cap": (0.5, 1.0)},
     upgrade_param="cap", rhs=_lv, y0=lambda p: [p["g"] / (p["dl"] * p["b"]) * 1.3, p["a"] / p["b"] * 0.8], T=lambda p: 20.0, obs=0, n_ref=6000, tol=1e-5, states=["prey", "predator"])  # fmt: skip


def _comp(t, y, p, s):
    x1, x2 = y
    return np.array(
        [
            p["r1"] * x1 * (1 - (x1 + p["a12"] * x2) / p["K1"]),
            p["r2"] * x2 * (1 - (x2 + p["a21"] * x1) / p["K2"]) - s * p["r2"] * x2,
        ]
    )


arch(key="competition", title="Two-species competition in a microbial community", category="Population ecology & microbiome", equations="competitive Lotka-Volterra",
     upgrade="antibiotic or phage pressure on species 2: s r2 x2  [A2 missing term]", area="A2", params={"r1": (0.2, 1.0), "r2": (0.2, 1.0), "K1": (100, 1e4), "K2": (100, 1e4), "a12": (0.2, 0.9), "a21": (0.2, 0.9), "press": (0.05, 0.4)},
     upgrade_param="press", rhs=_comp, y0=lambda p: [0.05 * p["K1"], 0.05 * p["K2"]], T=lambda p: 30.0, obs=0, n_ref=3000, states=["species1", "species2"])  # fmt: skip


def _dil(p):
    """Dilution rate as a fraction Df of the washout limit mumax S0 / (Ks + S0): a steady state with biomass always exists."""
    return p["Df"] * p["mumax"] * p["S0"] / (p["Ks"] + p["S0"])


def _chemo(t, y, p, s):
    S, X = y
    p = dict(p, D=_dil(p))
    mu = p["mumax"] * S / (p["Ks"] + S)
    return np.array([p["D"] * (p["S0"] - S) - mu * X / p["Y"] - s * p["m"] * X, (mu - p["D"]) * X])


arch(key="chemostat", title="Monod chemostat", category="Bioprocess & fermentation", equations="dS/dt = D (S0 - S) - mu(S) X / Y; dX/dt = (mu(S) - D) X",
     upgrade="maintenance consumption s m X  [A2 missing term]", area="A2", params={"mumax": (0.3, 1.0), "Ks": (0.5, 5.0), "Df": (0.2, 0.7), "S0": (5, 30), "Y": (0.3, 0.6), "m": (0.01, 0.05), "maint": (0.5, 1.0)},
     upgrade_param="maint", rhs=_chemo, y0=lambda p: [p["S0"], 0.1], T=lambda p: 30 / _dil(p), obs=1, n_ref=6000, tol=1e-5, states=["S", "X"],
     nsteps=lambda p: int(30 / _dil(p) * p["mumax"] * p["S0"] / p["Ks"] / 1.5))  # fmt: skip

# ------------------------------------------------------------------------------------------------ gene regulation / synthetic biology
arch(key="gene_expr", title="mRNA-protein gene expression", category="Gene regulatory networks (logical / kinetic)", equations="dm/dt = km - dm m; dp/dt = kp m - dp p",
     upgrade="negative autoregulation km / (1 + s p/Kr)  [A2 missing term]", area="A2", params={"km": (0.5, 10), "dm": (0.1, 1.0), "kp": (1, 20), "dp": (0.02, 0.3), "Kr": (10, 500), "auto": (0.2, 1.0)}, upgrade_param="auto",
     rhs=lambda t, y, p, s: np.array([p["km"] / (1 + s * y[1] / p["Kr"]) - p["dm"] * y[0], p["kp"] * y[0] - p["dp"] * y[1]]), y0=lambda p: [0.0, 0.0], T=lambda p: 3 / p["dp"], obs=1,
     exact=lambda p: _lin_exact([[-p["dm"], 0, p["km"]], [p["kp"], -p["dp"], 0], [0, 0, 0]], [0, 0, 1], 3 / p["dp"], 1), states=["mRNA", "protein"])  # fmt: skip


def _toggle(t, y, p, s):
    u, v = y
    n = p["n"] * (1 + s)
    return np.array([p["a1"] / (1 + v**n) - u, p["a2"] / (1 + u**n) - v])


arch(key="toggle", title="Genetic toggle switch", category="Synthetic gene circuits", equations="du/dt = a1/(1 + v^n) - u; dv/dt = a2/(1 + u^n) - v",
     upgrade="cooperativity n (1 + s)  [A3 cooperativity]", area="A3", params={"a1": (2, 10), "a2": (2, 10), "n": (1.5, 3.0), "coop": (0.1, 0.4)}, upgrade_param="coop",
     rhs=_toggle, y0=lambda p: [1.0, 0.2], T=lambda p: 20.0, obs=0, n_ref=4000, states=["u", "v"])  # fmt: skip


def _goodwin(t, y, p, s):
    x, yy, z = y
    return np.array(
        [
            p["a"] / (1 + z ** p["n"]) - p["b"] * x,
            x - p["b"] * (1 + s) * yy,
            yy - p["b"] * z,
        ]
    )


arch(key="goodwin", title="Goodwin negative-feedback oscillator", category="Circadian clocks", equations="Goodwin three-stage loop with Hill repression",
     upgrade="tissue-specific degradation of stage 2: b (1 + s)  [A1 hierarchical]", area="A1", params={"a": (5, 50), "b": (0.1, 0.5), "n": (8, 12), "cohort": (0.05, 0.3)}, upgrade_param="cohort",
     rhs=_goodwin, y0=lambda p: [0.1, 0.2, 0.3], T=lambda p: 50.0, obs=0, n_ref=6000, tol=1e-5, states=["mRNA", "protein", "repressor"])  # fmt: skip


def _cellcycle(t, y, p, s):
    u, v = y  # Tyson-type two-variable CDK / APC model
    return np.array(
        [
            p["k1"] - p["k2"] * u - p["k3"] * u * v * (1 + s),
            p["k4"] * (1 - v) / (p["J"] + 1 - v) - p["k5"] * u * v / (p["J"] + v),
        ]
    )


arch(key="cellcycle", title="Two-variable cell-cycle oscillator", category="Cell cycle", equations="CDK1 synthesis-degradation with APC switch",
     upgrade="enhanced APC-mediated degradation k3 (1 + s)  [A2 missing term]", area="A2", params={"k1": (0.02, 0.06), "k2": (0.01, 0.05), "k3": (0.5, 1.5), "k4": (0.5, 2.0), "k5": (2, 6), "J": (0.02, 0.08), "deg": (0.05, 0.3)},
     upgrade_param="deg", rhs=_cellcycle, y0=lambda p: [0.05, 0.5], T=lambda p: 60.0, obs=0, n_ref=8000, tol=1e-5, states=["CDK1", "APC"])  # fmt: skip


def _nfkb(t, y, p, s):
    N, I_ = y
    return np.array(
        [
            p["kin"] * (1 - N) / (1 + p["kinh"] * I_) - p["kout"] * N,
            p["ks"] * N**2 - p["kd"] * (1 + s) * I_,
        ]
    )


arch(key="nfkb", title="NF-kB / IkB negative feedback", category="NF-kB signaling", equations="nuclear NF-kB import inhibited by IkB; IkB induced by NF-kB",
     upgrade="IKK-dependent IkB degradation kd (1 + s)  [A1 cell-line hierarchy]", area="A1", params={"kin": (0.5, 2.0), "kinh": (1, 10), "kout": (0.1, 0.5), "ks": (0.5, 2.0), "kd": (0.1, 0.5), "cohort": (0.05, 0.3)},
     upgrade_param="cohort", rhs=_nfkb, y0=lambda p: [0.0, 0.0], T=lambda p: 40.0, obs=0, n_ref=4000, states=["NFkB_nuclear", "IkB"])  # fmt: skip


def _cascade(t, y, p, s):
    a, b, c = y
    return np.array(
        [
            p["k1"] * (1 - a) - p["k2"] * a,
            p["k3"] * a * (1 - b) - p["k4"] * b,
            p["k5"] * b * (1 - c) - p["k6"] * c - s * c**2,
        ]
    )


arch(key="cascade", title="Three-tier kinase signalling cascade", category="MAPK / growth-factor signaling", equations="MAPKKK -> MAPKK -> MAPK activation-deactivation",
     upgrade="phosphatase saturation s c^2  [A2 missing term]", area="A2", params={"k1": (0.1, 1.0), "k2": (0.1, 1.0), "k3": (0.5, 3.0), "k4": (0.1, 1.0), "k5": (0.5, 3.0), "k6": (0.1, 1.0), "phos": (0.05, 0.5)},
     upgrade_param="phos", rhs=_cascade, y0=lambda p: [0.0, 0.0, 0.0], T=lambda p: 30.0, obs=2, n_ref=3000, states=["KKK_p", "KK_p", "K_p"])  # fmt: skip

# ------------------------------------------------------------------------------------------------ metabolism / enzymes / receptors
arch(key="enzyme_inhib", title="Enzyme kinetics with competitive inhibitor", category="Kinetic metabolic models", equations="dS/dt = -Vmax S / (Km (1 + I/Ki) + S)",
     upgrade="isoform-specific Vmax (1 + s)  [A1 hierarchical]", area="A1", params={"Vmax": (0.1, 10), "Km": (0.1, 10), "I": (0.1, 10), "Ki": (0.1, 10), "S0": (1, 50), "cohort": (0.1, 0.5)}, upgrade_param="cohort",
     rhs=lambda t, y, p, s: np.array([-p["Vmax"] * (1 + s) * y[0] / (p["Km"] * (1 + p["I"] / p["Ki"]) + y[0])]), y0=lambda p: [p["S0"]], T=lambda p: 0.5 * p["S0"] / p["Vmax"],
     exact=lambda p: float((p["Km"] * (1 + p["I"] / p["Ki"])) * special.lambertw(p["S0"] / (p["Km"] * (1 + p["I"] / p["Ki"])) * math.exp((p["S0"] - 0.5 * p["S0"]) / (p["Km"] * (1 + p["I"] / p["Ki"])))).real), states=["S"])  # fmt: skip
arch(key="chain", title="Linear metabolic pathway A -> B -> C", category="Kinetic metabolic models", equations="dA/dt = -k1 A; dB/dt = k1 A - k2 B; dC/dt = k2 B",
     upgrade="product inhibition of step 2: k2 / (1 + s C)  [A2 missing term]", area="A2", params={"k1": (0.1, 2.0), "k2": (0.1, 2.0), "A0": (1, 20), "inh": (0.05, 0.5)}, upgrade_param="inh",
     rhs=lambda t, y, p, s: np.array([-p["k1"] * y[0], p["k1"] * y[0] - p["k2"] / (1 + s * y[2]) * y[1], p["k2"] / (1 + s * y[2]) * y[1]]), y0=lambda p: [p["A0"], 0, 0],
     T=lambda p: 3 / min(p["k1"], p["k2"]), obs=1, exact=lambda p: _lin_exact([[-p["k1"], 0, 0], [p["k1"], -p["k2"], 0], [0, p["k2"], 0]], [p["A0"], 0, 0], 3 / min(p["k1"], p["k2"]), 1),
     states=["A", "B", "C"])  # fmt: skip
arch(key="binding", title="Receptor-ligand binding kinetics", category="Other cell signaling (GPCR, cAMP, PI3K/Akt, mTOR, kinases)", equations="dC/dt = kon L (R0 - C) - koff C (ligand in excess)",
     upgrade="ligand depletion: L -> L - s C  [A2 missing term]", area="A2", params={"kon": (0.1, 5), "koff": (0.01, 1.0), "L": (1, 20), "R0": (0.1, 1.0), "depl": (0.2, 1.0)}, upgrade_param="depl",
     rhs=lambda t, y, p, s: np.array([p["kon"] * (p["L"] - s * y[0]) * (p["R0"] - y[0]) - p["koff"] * y[0]]), y0=lambda p: [0.0], T=lambda p: 2 / (p["kon"] * p["L"] + p["koff"]),
     exact=lambda p: p["kon"] * p["L"] * p["R0"] / (p["kon"] * p["L"] + p["koff"]) * (1 - math.exp(-2)), states=["Complex"])  # fmt: skip


def _glucose(t, y, p, s):
    G, X, I_ = y
    return np.array(
        [
            -(p["Sg"] + X) * G + p["Sg"] * p["Gb"],
            -p["p2"] * X + p["p3"] * (I_ - p["Ib"]),
            -p["n"] * (I_ - p["Ib"]) + s * p["gam"] * max(G - p["h"], 0),
        ]
    )


arch(key="glucose", title="Glucose-insulin minimal model (IVGTT)", category="Insulin / glucose & metabolic signaling", equations="Bergman minimal model: glucose, remote insulin action, plasma insulin",
     upgrade="glucose-stimulated insulin secretion s gamma (G - h)+  [A2 missing term]", area="A2", params={"Sg": (0.01, 0.04), "Gb": (80, 100), "p2": (0.01, 0.05), "p3": (1e-5, 5e-5), "Ib": (5, 15), "n": (0.1, 0.3), "gam": (0.002, 0.01), "h": (80, 100), "secr": (0.5, 1.0)},
     upgrade_param="secr", rhs=_glucose, y0=lambda p: [300.0, 0.0, 80.0], T=lambda p: 180.0, obs=0, n_ref=6000, positive=False, states=["G", "X", "I"])  # fmt: skip


def _calcium(t, y, p, s):
    c, cs = y
    rel = p["v1"] * c**2 / (p["K1"] ** 2 + c**2) * cs
    upt = p["v2"] * c**2 / (p["K2"] ** 2 + c**2)
    return np.array([p["v0"] + rel - upt - p["k"] * c * (1 + s), upt - rel])


arch(key="calcium", title="Two-pool calcium dynamics", category="Calcium signaling", equations="CICR release from stores, SERCA uptake, plasma-membrane efflux",
     upgrade="cell-type-specific efflux k (1 + s)  [A1 hierarchical]", area="A1", params={"v0": (0.5, 2.0), "v1": (2, 8), "K1": (0.5, 1.5), "v2": (5, 20), "K2": (0.1, 0.5), "k": (1, 5), "cohort": (0.05, 0.3)},
     upgrade_param="cohort", rhs=_calcium, y0=lambda p: [0.1, 1.0], T=lambda p: 20.0, obs=0, n_ref=8000, tol=1e-5, states=["Ca_cyt", "Ca_store"])  # fmt: skip


def _fhn(t, y, p, s):
    v, w = y[0], y[1]
    return np.array(
        [
            v - v**3 / 3 - w + p["I"],
            p["eps"] * (v + p["a"] - p["b"] * w) - s * p["eps"] * w,
        ]
    )


arch(key="fhn", title="FitzHugh-Nagumo excitable neuron", category="Neuronal & neural-mass models", equations="dv/dt = v - v^3/3 - w + I; dw/dt = eps (v + a - b w)",
     upgrade="slow adaptation current s eps w  [A2 missing term]", area="A2", params={"I": (0.3, 1.0), "eps": (0.05, 0.12), "a": (0.6, 0.8), "b": (0.6, 0.9), "adapt": (0.05, 0.3)}, upgrade_param="adapt",
     rhs=_fhn, y0=lambda p: [-1.0, 1.0], T=lambda p: 50.0, obs=0, n_ref=8000, tol=1e-5, positive=False, states=["v", "w"])  # fmt: skip


def _ml(t, y, p, s):
    V, w = y
    minf = 0.5 * (1 + math.tanh((V + 1.2) / 18))
    winf = 0.5 * (1 + math.tanh((V - 2) / 30))
    tau = 1 / math.cosh((V - 2) / 60)
    gca = p["gca"] * (1 + s)
    return np.array(
        [
            (p["I"] - gca * minf * (V - 120) - 8 * w * (V + 84) - 2 * (V + 60)) / 20,
            0.04 * (winf - w) / tau,
        ]
    )


arch(key="morris_lecar", title="Morris-Lecar membrane excitability", category="Neuronal & neural-mass models", equations="Morris-Lecar voltage and K-gating variable",
     upgrade="neuron-specific Ca conductance gca (1 + s)  [A1 hierarchical]", area="A1", params={"I": (60, 120), "gca": (3.8, 4.6), "cohort": (0.02, 0.15)}, upgrade_param="cohort",
     rhs=_ml, y0=lambda p: [-60.0, 0.0], T=lambda p: 200.0, obs=0, n_ref=8000, tol=1e-5, positive=False, states=["V", "w"])  # fmt: skip


def _windkessel(t, y, p, s):
    P_ = y[0]
    Q = p["Q0"] * max(math.sin(2 * math.pi * t / p["Tc"]), 0)
    return np.array([(Q - P_ / p["R"]) / p["C"] - s * P_ / (p["R"] * p["C"])])


arch(key="windkessel", title="Two-element Windkessel arterial pressure", category="Integrative physiology", equations="C dP/dt = Q(t) - P/R",
     upgrade="additional peripheral run-off s P/R  [A2 missing term]", area="A2", params={"R": (0.8, 1.5), "C": (1.0, 2.0), "Q0": (300, 500), "Tc": (0.7, 1.0), "runoff": (0.05, 0.3)}, upgrade_param="runoff",
     rhs=_windkessel, y0=lambda p: [80.0], T=lambda p: 10 * p["Tc"], obs=0, n_ref=8000, tol=1e-5, states=["P"])  # fmt: skip


arch(key="carbon_pool", title="Leaf carbon pool under light-driven photosynthesis", category="Plant biology & photosynthesis", equations="dC/dt = Pmax I/(I + Ik) - r C",
     upgrade="cultivar-specific Pmax (1 + s)  [A1 hierarchical]", area="A1", params={"Pmax": (5, 30), "I": (100, 1500), "Ik": (100, 500), "r": (0.05, 0.3), "cohort": (0.05, 0.3)}, upgrade_param="cohort",
     rhs=lambda t, y, p, s: np.array([p["Pmax"] * (1 + s) * p["I"] / (p["I"] + p["Ik"]) - p["r"] * y[0]]), y0=lambda p: [0.0], T=lambda p: 3 / p["r"],
     exact=lambda p: p["Pmax"] * p["I"] / (p["I"] + p["Ik"]) / p["r"] * (1 - math.exp(-3)), states=["C"])  # fmt: skip


def _kill(t, y, p, s):
    B_, P_ = y
    k = p["Emax"] * p["Cab"] / (p["EC50"] + p["Cab"])
    return np.array(
        [
            p["g"] * B_ * (1 - (B_ + P_) / p["K"]) - k * B_ - s * B_ + 0.001 * P_,
            s * B_ - 0.001 * P_,
        ]
    )


arch(key="antibiotic", title="Bacterial killing by an antibiotic with persister formation", category="Immunology & host-pathogen", equations="logistic growth with Emax killing",
     upgrade="persister switching s B -> P  [A5 mixture representation]", area="A5", params={"g": (0.5, 1.5), "K": (1e8, 1e10), "Emax": (1.0, 4.0), "EC50": (0.5, 4.0), "Cab": (0.5, 10), "pers": (1e-4, 1e-2)}, upgrade_param="pers",
     rhs=_kill, y0=lambda p: [1e6, 0.0], T=lambda p: 12.0, obs=0, n_ref=4000, tol=1e-5, abs_floor=1.0, states=["Bacteria", "Persisters"])  # fmt: skip


BY_KEY = {a.key: a for a in B}
