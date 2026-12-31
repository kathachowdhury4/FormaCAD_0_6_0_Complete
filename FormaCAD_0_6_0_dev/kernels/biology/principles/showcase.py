"""Six reference archetypes, one per principle, each with a closed-form base solution.

  homeostat_aif     antithetic integral feedback (Briat, Gupta and Khammash 2016; Aoki et al. 2019) on a protein
                    with a disturbance; at s > 0 the steady state is mu / theta whatever the disturbance
  ppi_titration     kinase activation with a binding partner that sequesters the active form (A + B <-> C)
  compartment_tf    transcription factor made in the cytoplasm that shuttles into the nucleus and mitochondria
  allosteric_mwc    substrate consumption by an MWC allosteric enzyme (L = 0 is Michaelis-Menten)
  circadian_pk      chronopharmacology: clearance follows an entrained 24 h clock; exact for base and upgrade
  telegraph_gene    promoter switching (bursting) + mRNA + protein; mean ODE exact, noise from stochastic.py

They live in SHOW_BY_KEY; ARCH looks up reference and extension archetypes together.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import special

from collections import ChainMap

from kernels.biology.models.archetypes import BY_KEY, BioArch
from kernels.biology.principles.operators import mwc_saturation

SHOW: list[BioArch] = []
SHOW_BY_KEY: dict[str, BioArch] = {}
ARCH = ChainMap(SHOW_BY_KEY, BY_KEY)  # extension archetypes + reference archetypes (BY_KEY itself is left unchanged)


def _add(**kw):
    a = BioArch(**kw)
    SHOW.append(a)
    SHOW_BY_KEY[a.key] = a
    return a


# 1 homeostasis ---------------------------------------------------------------------------------------------------
def _aif(t, y, p, s):
    X, Z1, Z2 = y
    ann = p["eta"] * Z1 * Z2
    return np.array([p["kb"] + s * p["kc"] * Z1 - (p["g"] + p["dist"]) * X, p["mu"] - ann, p["theta"] * X - ann])


def _aif_exact(p):
    lam = p["g"] + p["dist"]
    T = 10 / lam
    return p["kb"] / lam * (1 - math.exp(-lam * T))


_add(key="homeostat_aif", title="Protein under antithetic integral feedback (robust perfect adaptation)", category="Integrative physiology",
     equations="dX/dt = kb + s kc Z1 - (g + dist) X; dZ1/dt = mu - eta Z1 Z2; dZ2/dt = theta X - eta Z1 Z2",
     upgrade="antithetic integral controller drives X to mu/theta  [homeostasis]", area="A2",
     params={"kb": (0.1, 1.0), "kc": (0.5, 2.0), "g": (0.05, 0.2), "dist": (0.0, 0.1), "mu": (2.0, 5.0), "theta": (0.1, 0.3), "eta": (0.5, 2.0), "ctrl": (0.5, 1.0)},
     upgrade_param="ctrl", rhs=_aif, y0=lambda p: [0.0, 0.0, 0.0], T=lambda p: 10 / (p["g"] + p["dist"]), obs=0, exact=_aif_exact, n_ref=4000,
     nsteps=lambda p: int((10 / (p["g"] + p["dist"])) ** 2 * p["eta"] * p["mu"] / 1.5),  # annihilation rate eta Z1 grows ~ eta mu t
     states=["X", "Z1", "Z2"])  # fmt: skip


# 2 protein-protein interaction -------------------------------------------------------------------------------------
def _ppi(t, y, p, s):
    A, B, C = y
    J = s * p["kon"] * A * B - p["koff"] * C
    return np.array([p["ka"] * (p["Atot"] - A - C) - p["kd"] * A - J, -J, J])


_add(key="ppi_titration", title="Kinase activation with partner sequestration", category="MAPK / growth-factor signaling",
     equations="dA/dt = ka (Atot - A - C) - kd A - J; dB/dt = -J; dC/dt = J; J = s kon A B - koff C",
     upgrade="partner B binds active A into complex C  [protein-protein interaction]", area="A2",
     params={"ka": (0.2, 2.0), "kd": (0.1, 1.0), "Atot": (0.5, 5.0), "Btot": (0.2, 3.0), "kon": (0.2, 2.0), "koff": (0.05, 0.5), "bind": (0.5, 1.0)},
     upgrade_param="bind", rhs=_ppi, y0=lambda p: [0.0, p["Btot"], 0.0], T=lambda p: 3 / (p["ka"] + p["kd"]), obs=0, n_ref=3000,
     exact=lambda p: p["ka"] * p["Atot"] / (p["ka"] + p["kd"]) * (1 - math.exp(-3)), states=["A_active", "B_free", "AB_complex"])  # fmt: skip


# 3 compartmentalisation -------------------------------------------------------------------------------------------
def _ctf(t, y, p, s):
    c, nuc, mit = y
    Jn = s * p["kimp"] * c - p["kexp"] * p["rn"] * nuc
    Jm = s * p["kmi"] * c - p["kmo"] * p["rm"] * mit
    return np.array([p["k"] - p["d"] * c - Jn - Jm, Jn / p["rn"] - p["dn"] * nuc, Jm / p["rm"]])


_add(key="compartment_tf", title="Transcription factor shuttling between cytoplasm, nucleus and mitochondria", category="Gene regulatory networks (logical / kinetic)",
     equations="dc/dt = k - d c - Jn - Jm; dn/dt = Jn/rn - dn n; dm/dt = Jm/rm; Jn = s kimp c - kexp rn n; Jm = s kmi c - kmo rm m",
     upgrade="nuclear and mitochondrial import with volume ratios rn, rm  [compartmentalisation]", area="A2",
     params={"k": (1.0, 10.0), "d": (0.05, 0.3), "kimp": (0.1, 1.0), "kexp": (0.1, 1.0), "kmi": (0.02, 0.3), "kmo": (0.05, 0.5), "rn": (0.1, 0.3), "rm": (0.05, 0.2),
             "dn": (0.0, 0.1), "shuttle": (0.5, 1.0)},
     upgrade_param="shuttle", rhs=_ctf, y0=lambda p: [0.0, 0.0, 0.0], T=lambda p: 3 / p["d"], obs=0, n_ref=4000,
     exact=lambda p: p["k"] / p["d"] * (1 - math.exp(-3)), states=["TF_cytoplasm", "TF_nucleus", "TF_mitochondria"])  # fmt: skip


# 4 allosteric regulation ------------------------------------------------------------------------------------------
def _mwc(t, y, p, s):
    S = max(y[0], 0.0)
    L = s * p["L0"] * (1 + p["I"] / p["KI"]) ** p["n"]
    return np.array([-p["Vmax"] * mwc_saturation(S / p["KR"], L, p["c"], p["n"])])


def _mm_exact(p):
    T = 0.5 * p["S0"] / p["Vmax"]
    K = p["KR"]
    return float(K * special.lambertw(p["S0"] / K * math.exp((p["S0"] - p["Vmax"] * T) / K)).real)


_add(key="allosteric_mwc", title="Substrate consumption by an allosteric (MWC) enzyme", category="Kinetic metabolic models",
     equations="dS/dt = -Vmax Ybar(S/KR; L, c, n); L = s L0 (1 + I/KI)^n (heterotropic inhibitor I)",
     upgrade="concerted R/T transition with n subunits; L = 0 is Michaelis-Menten  [allosteric regulation]", area="A3",
     params={"Vmax": (0.5, 5.0), "KR": (0.5, 5.0), "c": (0.01, 0.1), "n": (2.0, 6.0), "L0": (10.0, 1000.0), "I": (0.0, 2.0), "KI": (0.5, 5.0), "S0": (2.0, 50.0), "allo": (0.5, 1.0)},
     upgrade_param="allo", rhs=_mwc, y0=lambda p: [p["S0"]], T=lambda p: 0.5 * p["S0"] / p["Vmax"], obs=0, exact=_mm_exact, n_ref=3000, states=["S"])  # fmt: skip


# 5 circadian rhythm -----------------------------------------------------------------------------------------------
def _cpk(t, y, p, s):
    C, th = y
    return np.array(
        [
            -p["k"] * (1 + s * p["A"] * math.cos(th - p["phi"])) * C,
            2 * math.pi / p["tau"] + p["Kz"] * math.sin(2 * math.pi * t / 24.0 - th),
        ]
    )


def circadian_pk_exact(p, s):
    """Exact C(T) when tau = 24 h and theta(0) = 0 (theta = 2 pi t / 24)."""
    T, w = 72.0, 2 * math.pi / 24.0
    return p["C0"] * math.exp(-p["k"] * T - p["k"] * s * p["A"] / w * (math.sin(w * T - p["phi"]) + math.sin(p["phi"])))


_add(key="circadian_pk", title="Chronopharmacology: drug clearance under a 24 h clock", category="Circadian clocks",
     equations="dC/dt = -k (1 + s A cos(theta - phi)) C; dtheta/dt = 2 pi/tau + Kz sin(2 pi t/24 - theta)",
     upgrade="clearance follows an entrained circadian phase  [circadian rhythm]", area="A2",
     params={"k": (0.02, 0.08), "C0": (1.0, 100.0), "A": (0.2, 0.6), "phi": (0.0, 2 * math.pi), "tau": (24.0, 24.0), "Kz": (0.05, 0.3), "clock": (0.5, 1.0)},
     upgrade_param="clock", rhs=_cpk, y0=lambda p: [p["C0"], 0.0], T=lambda p: 72.0, obs=0, exact=lambda p: circadian_pk_exact(p, 0.0), n_ref=4000,
     states=["C", "clock_phase"])  # fmt: skip


# 6 stochastic variation (mean dynamics; noise in stochastic.telegraph_*) ------------------------------------------
def _tel(t, y, p, s):
    g, m, pr = y
    return np.array([p["kon"] * (1 - g) - p["koff"] * g, p["km"] * g - p["dm"] * m, p["kp"] * m - p["dp"] * pr])


def _tel_exact(p):
    A = [[-(p["kon"] + p["koff"]), 0, 0, p["kon"]], [p["km"], -p["dm"], 0, 0], [0, p["kp"], -p["dp"], 0], [0, 0, 0, 0]]
    from scipy.linalg import expm

    return float((expm(np.array(A, float) * (8 / p["dp"])) @ np.array([0, 0, 0, 1.0]))[2])


_add(key="telegraph_gene", title="Bursty gene expression with promoter switching (telegraph model)", category="Gene regulatory networks (logical / kinetic)",
     equations="dg/dt = kon (1 - g) - koff g; dm/dt = km g - dm m; dp/dt = kp m - dp p (means); molecule noise by SSA",
     upgrade="intrinsic noise at system size Omega (strength 1/sqrt(Omega))  [stochastic variation]", area="A3",
     params={"kon": (0.05, 0.5), "koff": (0.2, 2.0), "km": (5.0, 30.0), "dm": (0.5, 2.0), "kp": (2.0, 10.0), "dp": (0.05, 0.3), "noise": (0.0, 0.0)},
     upgrade_param="noise", rhs=_tel, y0=lambda p: [0.0, 0.0, 0.0], T=lambda p: 8 / p["dp"], obs=2, exact=_tel_exact, n_ref=4000,
     states=["promoter_on", "mRNA", "protein"])  # fmt: skip

SHOW_KEYS = [a.key for a in SHOW]
SHOW_PRINCIPLE = dict(
    zip(SHOW_KEYS, ["homeostasis", "ppi", "compartment", "allosteric", "circadian", "stochastic_intrinsic"])
)
