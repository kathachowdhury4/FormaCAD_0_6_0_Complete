"""Roadmap priority models (cancer): angiogenesis and cancer stem-cell hierarchy. Same form as the mechanism packs.

angiogenesis       Hahnfeldt et al. (1999): tumour volume with a dynamic, vessel-supported carrying capacity;
                   the upgrade adds an anti-angiogenic drug acting on the carrying capacity
cancer_stem_cells  stem / differentiated hierarchy; the upgrade adds feedback inhibition of stem-cell
                   self-renewal by differentiated cells (Lander et al. 2009; Rodriguez-Brenes et al. 2011)
"""

from __future__ import annotations

import math

import numpy as np

from kernels.biology.models.archetypes import BioArch
from kernels.biology.principles.nobel_pack import _lower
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


def _hahn(t, y, p, s):
    V, K, D = y
    V, K = max(V, 1e-12), max(K, 1e-12)
    return np.array(
        [-p["lam"] * V * math.log(V / K), p["b"] * V - p["d"] * K * V ** (2 / 3) - s * p["e"] * D * K, -p["kD"] * D]
    )


_add("Roadmap priority 55", "Angiogenesis", key="angiogenesis", title="Tumour growth supported by angiogenesis (Hahnfeldt)",
     category="Tumor growth & oncology", equations="dV = -lam V ln(V/K); dK = b V - d K V^(2/3) - s e D K; dD = -kD D",
     upgrade="anti-angiogenic therapy acting on the vascular carrying capacity  [angiogenesis]", area="A2",
     params={"lam": (0.1, 0.2), "b": (4.0, 6.0), "d": (0.005, 0.01), "e": (0.5, 2.0), "kD": (0.1, 0.5), "V0": (100.0, 300.0), "K0": (500.0, 1000.0), "D0": (1.0, 5.0),
             "aa": (0.5, 1.0)},
     upgrade_param="aa", rhs=_hahn, y0=lambda p: [p["V0"], p["K0"], p["D0"]], T=lambda p: 30.0, obs=0, states=["tumour_volume", "carrying_capacity", "drug"])  # fmt: skip
property_check(archetype="angiogenesis")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))


def _csc(t, y, p, s):
    S, Dc = y
    pr = p["p0"] / (1 + s * p["g"] * Dc / p["Dref"])
    return np.array([(2 * pr - 1) * p["v"] * S, 2 * (1 - pr) * p["v"] * S - p["dD"] * Dc])


def _csc_exact(p):
    """Stem cells without feedback grow exponentially at (2 p0 - 1) v."""
    return p["S0"] * math.exp((2 * p["p0"] - 1) * p["v"] * 30.0)


_add("Roadmap priority 57", "Cancer stem-cell dynamics", key="cancer_stem_cells", title="Cancer stem-cell hierarchy with feedback on self-renewal",
     category="Tumor growth & oncology", equations="p = p0/(1 + s g D/Dref); dS = (2p - 1) v S; dD = 2 (1 - p) v S - dD D",
     upgrade="differentiated cells inhibit stem-cell self-renewal (feedback control of the hierarchy)  [cancer stem cells]", area="A2",
     params={"p0": (0.55, 0.7), "v": (0.2, 0.5), "dD": (0.05, 0.2), "g": (1.0, 5.0), "Dref": (100.0, 1000.0), "S0": (10.0, 100.0), "fb": (0.5, 1.0)},
     upgrade_param="fb", rhs=_csc, y0=lambda p: [p["S0"], 0.0], T=lambda p: 30.0, obs=0, exact=_csc_exact, states=["stem_cells", "differentiated_cells"])  # fmt: skip
property_check(archetype="cancer_stem_cells")(lambda rec, a, p, s, yu: _lower(rec, a, p, s, yu, 0))

PACK_KEYS = [a.key for a in PACK]
