"""Catalogue of the 20,000 Biology extension models, BIO-03001 ... BIO-23000 (the 3,000 existing models keep BIO-00001 ... BIO-03000).

18 biological domains; each model = one archetype (archetypes.py) + one application context + its own parameter set
(drawn deterministically from the archetype's physiological ranges, seeded by the model number).

    python -m kernels.biology.models.catalog      writes registry_ext.json and the stubs in models_ext_generated/
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kernels.biology.models.archetypes import BY_KEY
from kernels.biology.errors import ConfigurationError, ensure

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "registry_ext.json"
STUBS = ROOT / "models_ext_generated"
FIRST = 3001

# (domain, count, archetypes, application contexts)
DOMAINS = [
    ("PK/PD & PBPK", 2000, ["pk1_iv", "pk1_oral", "pk2", "mm_elim", "effect_cpt"],
     ["small-molecule oncology drug", "antibiotic", "anticoagulant", "antiepileptic", "monoclonal antibody", "opioid analgesic", "paediatric dosing", "renal impairment cohort",
      "hepatic impairment cohort", "elderly cohort", "antiviral", "immunosuppressant", "anaesthetic", "antidepressant", "biologic in obesity"]),
    ("Tumor growth & oncology", 1800, ["logistic", "gompertz", "resistance"],
     ["breast cancer", "non-small-cell lung cancer", "glioblastoma", "colorectal cancer", "prostate cancer", "melanoma", "leukaemia", "pancreatic cancer", "ovarian cancer",
      "xenograft study", "organoid culture", "metastatic lesion"]),
    ("Immunology & host-pathogen", 1800, ["viral", "tcell", "antibiotic", "binding"],
     ["HIV", "hepatitis B", "hepatitis C", "influenza", "SARS-CoV-2", "CMV", "tuberculosis", "Staphylococcus aureus", "E. coli sepsis", "vaccine response", "CAR-T expansion",
      "checkpoint inhibitor response"]),
    ("Epidemiology", 1400, ["sir", "seir"],
     ["influenza season", "measles outbreak", "COVID-19 wave", "dengue", "cholera", "norovirus in care homes", "school outbreak", "hospital ward", "regional rollout", "metapopulation patch"]),
    ("MAPK / growth-factor signaling", 1400, ["cascade", "nfkb", "binding"],
     ["EGFR-MAPK", "TNF-NF-kB", "IL-1 signalling", "insulin receptor", "TGF-beta", "Wnt", "JAK-STAT", "PI3K-Akt", "GPCR-cAMP", "TLR4"]),
    ("Gene regulatory networks (logical / kinetic)", 1400, ["gene_expr", "toggle"],
     ["lac operon", "synthetic toggle in E. coli", "yeast GAL switch", "stem-cell fate switch", "quorum-sensing circuit", "CRISPRi repression", "inducible promoter", "repressilator stage",
      "riboswitch", "plasmid copy control"]),
    ("Kinetic metabolic models", 1400, ["enzyme_inhib", "chain", "mm_elim"],
     ["glycolysis step", "TCA cycle step", "drug metabolism CYP3A4", "folate pathway", "purine salvage", "fatty-acid oxidation", "amino-acid catabolism", "urea cycle", "pentose phosphate",
      "cholesterol synthesis"]),
    ("Neuronal & neural-mass models", 1200, ["fhn", "morris_lecar"],
     ["cortical pyramidal neuron", "barnacle muscle fibre", "thalamic relay", "hippocampal interneuron", "spinal motor neuron", "cardiac pacemaker analogue", "Purkinje cell", "retinal ganglion"]),
    ("Integrative physiology", 1000, ["windkessel", "fhn"],
     ["aortic pressure", "hypertensive patient", "athlete", "paediatric circulation", "heart-failure cohort", "pulmonary circulation", "cardiac excitation", "vascular ageing"]),
    ("Population ecology & microbiome", 1000, ["lotka", "competition"],
     ["gut microbiome pair", "plankton bloom", "lynx-hare", "biofilm consortium", "soil bacteria", "oral microbiome", "probiotic colonisation", "fishery stock"]),
    ("Bioprocess & fermentation", 1000, ["chemostat", "chain", "logistic"],
     ["E. coli recombinant protein", "yeast ethanol", "CHO cell culture", "lactic-acid bacteria", "algal biofuel", "penicillin fermentation", "wastewater treatment", "biogas digester"]),
    ("Insulin / glucose & metabolic signaling", 800, ["glucose", "effect_cpt"],
     ["type 2 diabetes", "type 1 diabetes", "obesity cohort", "gestational diabetes", "IVGTT study", "GLP-1 therapy", "insulin pump", "pre-diabetes"]),
    ("Circadian clocks", 800, ["goodwin", "cellcycle"],
     ["mammalian clock", "Neurospora frq", "Drosophila per", "plant clock", "embryonic cell cycle", "yeast cell cycle", "Xenopus oocyte", "shift-work study"]),
    ("Developmental / spatial patterning", 700, ["gene_expr", "toggle", "chain"],
     ["Drosophila bicoid", "somite clock stage", "limb-bud signalling", "zebrafish fin", "neural tube patterning", "planarian regeneration", "root development"]),
    ("Plant biology & photosynthesis", 600, ["carbon_pool", "logistic"],
     ["wheat canopy", "rice paddy", "maize", "Arabidopsis", "tomato greenhouse", "soybean", "poplar plantation"]),
    ("Antimicrobial resistance & evolution", 700, ["resistance", "antibiotic", "competition"],
     ["MRSA", "carbapenem-resistant Enterobacterales", "Pseudomonas in CF lung", "drug-resistant TB", "hospital AMR", "livestock AMR", "phage therapy"]),
    ("Receptor / molecular biophysics", 600, ["binding", "enzyme_inhib"],
     ["antibody-antigen", "beta-adrenergic receptor", "opioid receptor", "kinase inhibitor", "protease inhibitor", "nuclear receptor"]),
    ("Calcium signaling", 400, ["calcium"],
     ["hepatocyte", "cardiomyocyte", "pancreatic beta cell", "astrocyte", "oocyte fertilisation"]),
]  # fmt: skip
ensure(sum(d[1] for d in DOMAINS) == 20000, ConfigurationError, "check failed: sum(d[1] for d in DOMAINS) == 20000")


def _params(arch, seed):
    rng = np.random.default_rng(seed)
    p = {}
    for k, (lo, hi) in arch.params.items():
        u = rng.random()
        p[k] = (
            float(lo * (hi / lo) ** u) if lo > 0 and hi / lo > 50 else float(lo + (hi - lo) * u)
        )  # log-uniform for wide ranges
    return p


def build() -> list[dict]:
    out, n = [], FIRST
    for dom, count, keys, ctx in DOMAINS:
        for i in range(count):
            a = BY_KEY[keys[i % len(keys)]]
            c = ctx[(i // len(keys)) % len(ctx)]
            rep = i // (len(keys) * len(ctx)) + 1
            out.append({"model_id": f"BIO-{n:05d}", "source": "extension", "domain": dom, "category": a.category, "archetype": a.key,
                        "title": f"{a.title} - {c} (parameter set {rep})", "application": c, "equations": a.equations, "states": a.states,
                        "observable": a.states[a.obs] if a.states else str(a.obs), "upgrade": a.upgrade, "upgrade_area": a.area, "upgrade_param": a.upgrade_param,
                        "inputs": _params(a, n), "reference_kind": "closed form" if a.exact else "Radau rtol 1e-11", "solver": "RK4 fixed step",
                        "n_steps": a.n_ref, "tolerance": a.tol, "kind": "ode"})  # fmt: skip
            n += 1
    return out


STUB = '''"""{model_id}: {title}

Domain: {domain}. Archetype: {archetype}. Equations: {equations}.
Upgrade ({upgrade_area}): {upgrade}.
"""

from kernels.biology.models.model import ExtBioModel

MODEL = ExtBioModel.from_registry("{model_id}")


def solve(strength=None):
    return MODEL.solve(strength)


def verify():
    return MODEL.verify()
'''


def load() -> list[dict]:
    from kernels.repository import repository

    return [r.payload for r in repository().iterate("biology", "extension")]
