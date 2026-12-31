"""Concepts 701-2700 (Biology_Concepts_0701_2700.xlsx): 50 biological mechanisms x 40 biological domains.

Every concept gets
  * a mechanism template: the executable archetype(s) and engine modules that implement the mechanism,
  * the domain's related models (archetypes of that field already in the platform),
  * a concept model in the principle registry (principle "concept_model"): the template archetype instantiated with
    its own parameter set and the concept as its application, validated V1-V6 like every other ODE model,
  * the ten structured fields of a capability record and a computed status.

Status: "implemented" when the template implements the mechanism directly (all 50 mechanisms have a dedicated model;
the 16 added in release 1.8.0 are in principles/mechanism_templates.py); "partial" would mark an analogue template. Parameters of a concept model come
from the template's generic ranges, so a concept model is a starting model for the domain, not a calibrated one.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

from kernels.biology.errors import ConfigurationError, NotFoundError

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "capabilities" / "Biology_Concepts_0701_2700.csv"
I, P = "implemented", "partial"

# mechanism -> (templates, modules, model class, solver, required data, constraints, validation, status, note)
MECH: dict[str, tuple] = {
    "Single-Cell State Transitions": (["toggle", "ips_switch"], ["omics.pseudotime", "omics.rna_velocity"], "bistable ODE; diffusion pseudotime", "RK4/Radau; diffusion maps", "scRNA-seq or time-lapse states", "states non-negative", "V1-V6; pseudotime recovery", I, ""),
    "Cell-To-Cell Communication": (["segmentation_clock"], ["omics.cell_communication"], "coupled-cell ODE; ligand-receptor scoring", "RK4/Radau", "ligand and receptor expression per cell type", "non-negative signals", "V1-V6; planted interaction recovery", I, ""),
    "Spatial Heterogeneity": (["morphogen_gradient"], ["abm.TissueABM", "omics.spatial_genes"], "method-of-lines PDE; lattice ABM; spatial statistics", "RK4; lattice update; Moran's I", "imaging or spatial transcriptomics", "no-flux boundaries", "V1-V6; exact linear gradient", I, ""),
    "Temporal Dynamics": (["gene_expr"], ["systems_analysis.timescales"], "kinetic ODE", "RK4/Radau; Jacobian eigenvalues", "time courses", "non-negative states", "V1-V6", I, ""),
    "Stochastic Fluctuations": (["telegraph_gene"], ["stochastic.ssa_direct", "stochastic.tau_leap", "stochastic.cle"], "chemical master equation", "SSA / tau-leaping / CLE", "single-cell distributions", "integer copy numbers", "S1-S4; exact telegraph moments", I, ""),
    "Feedback Control": (["homeostat_aif"], [], "integral-feedback ODE", "RK4/Radau", "perturbation-response time courses", "set point; anti-windup", "V1-V6; perfect adaptation", I, ""),
    "Feed-Forward Regulation": (["ffl_incoherent"], [], "feed-forward loop ODE", "RK4/Radau", "input-output time courses", "non-negative states", "V1-V6; exact base", I, ""),
    "Positive-Feedback Bistability": (["toggle", "camkii_memory"], ["systems_analysis.steady_states", "systems_analysis.continuation"], "bistable ODE; bifurcation", "RK4; root finding + continuation", "dose-response with hysteresis", "two stable states", "V1-V6; fold detection", I, ""),
    "Negative-Feedback Adaptation": (["arrestin_desensitisation", "homeostat_aif"], [], "adaptation ODE", "RK4/Radau", "step-response time courses", "non-negative states", "V1-V6", I, ""),
    "Oscillatory Behaviour": (["goodwin", "glycolytic_oscillation"], ["systems_analysis.steady_states"], "oscillator ODE (Hopf)", "RK4/Radau; eigenvalues", "periodic time courses", "limit cycle", "V1-V6", I, ""),
    "Threshold Responses": (["allosteric_mwc", "toggle"], ["systems_analysis.continuation"], "ultrasensitive / bistable ODE", "RK4; continuation", "dose-response curves", "monotone input-output", "V1-V6", I, ""),
    "Switch-Like Responses": (["camkii_memory", "ips_switch"], [], "switch ODE", "RK4/Radau", "dose-response, hysteresis", "two stable states", "V1-V6", I, ""),
    "Dose-Response Nonlinearity": (["effect_cpt"], ["pharmacology.optimise_regimen"], "Emax / Hill PD", "RK4; superposition", "dose-response data", "Emax bound", "V1-V6", I, ""),
    "Cooperative Interactions": (["allosteric_mwc"], [], "MWC / Hill binding", "RK4; closed form", "binding curves", "fractions in [0, 1]", "V1-V6; analytic MWC", I, ""),
    "Allosteric Modulation": (["allosteric_mwc"], [], "MWC allosteric model", "closed form + RK4", "activity vs effector curves", "fractions in [0, 1]", "V1-V6; analytic MWC", I, ""),
    "Post-Translational Regulation": (["cascade"], [], "phosphorylation cascade ODE", "RK4/Radau", "phospho-proteomic time courses", "conserved totals", "V1-V6", I, ""),
    "Rna-Mediated Regulation": (["mirna_titration", "rnai_knockdown"], [], "titration / knockdown ODE", "RK4/Radau", "RNA and protein time courses", "non-negative RNA", "V1-V6", I, ""),
    "Alternative Splicing": (["rna_splicing"], ["omics.rna_velocity"], "unspliced-spliced kinetics", "RK4; closed form", "spliced / unspliced counts", "non-negative RNA", "V1-V6", I, ""),
    "Rna Editing": (["rna_editing", "chain"], [], "pre-mRNA editing vs splicing ODE", "RK4; matrix exponential", "edited fraction over time", "fractions in [0, 1]", "V1-V6", I, ""),
    "Rna Localisation": (["rna_localisation", "compartment_tf"], [], "transport and anchoring ODE", "RK4/Radau", "localised RNA fractions", "volume-weighted conservation", "V1-V6", I, ""),
    "Chromatin Accessibility": (["pioneer_chromatin", "epigenetic_memory"], [], "nucleosome opening ODE", "RK4/Radau", "ATAC-seq time courses", "fractions in [0, 1]", "V1-V6", I, ""),
    "Histone-Mark Dynamics": (["epigenetic_memory"], [], "histone-mark ODE with recruitment", "RK4/Radau", "ChIP-seq time courses", "fractions in [0, 1]", "V1-V6", I, ""),
    "Dna Methylation Dynamics": (["dna_methylation_maint", "epigenetic_memory"], [], "U/H/M methylation-state ODE with replication", "RK4/Radau", "bisulfite sequencing time courses", "fractions in [0, 1]", "V1-V6", I, ""),
    "Enhancer–Promoter Coupling": (["enhancer_contact", "telegraph_gene"], ["stochastic.telegraph_ssa"], "contact-promoter-mRNA ODE", "SSA; exact moments", "burst statistics", "integer copy numbers", "S1-S4", I, ""),
    "3D Genome Organisation": (["loop_extrusion", "binding"], [], "loop-extrusion contact ODE", "RK4", "Hi-C contact frequencies", "fractions in [0, 1]", "V1-V6", I, ""),
    "Transcription-Factor Occupancy": (["binding", "gene_expr"], [], "binding + expression ODE", "RK4; closed form", "ChIP occupancy, expression", "occupancy in [0, 1]", "V1-V6", I, ""),
    "Gene-Network Motifs": (["toggle", "goodwin", "ffl_incoherent"], [], "motif ODEs", "RK4/Radau", "network time courses", "non-negative states", "V1-V6", I, ""),
    "Regulatory-Element Grammar": (["promoter_grammar", "allosteric_mwc"], [], "Shea-Ackers thermodynamic promoter model", "closed form", "reporter assays", "fractions in [0, 1]", "V1-V6", I, ""),
    "Cis-Regulatory Variation": (["allele_specific", "gene_expr"], ["genomics.gwas"], "allele-specific expression ODE", "RK4; regression", "genotypes and expression", "additive genetic model", "V1-V6; planted-effect recovery", I, ""),
    "Trans-Regulatory Effects": (["trans_regulator", "gene_expr"], ["causal.pc_skeleton"], "trans-factor Hill activation ODE", "RK4; PC algorithm", "expression panels", "acyclic skeleton", "V1-V6; planted-graph recovery", I, ""),
    "Protein–Protein Interaction Networks": (["ppi_titration"], [], "PPI binding ODE", "RK4; quadratic closed form", "binding / co-IP data", "conserved totals", "V1-V6; exact complex", I, ""),
    "Protein Complex Assembly": (["trimer_assembly", "ppi_titration"], [], "ordered assembly mass-action ODE", "RK4; closed form", "complex abundances", "conserved totals", "V1-V6", I, ""),
    "Protein Turnover": (["ubiquitin_proteasome"], [], "synthesis-degradation ODE", "RK4/Radau", "pulse-chase or proteomic turnover", "non-negative protein", "V1-V6", I, ""),
    "Ubiquitin-Mediated Control": (["ubiquitin_proteasome"], [], "ubiquitination ODE", "RK4/Radau", "ubiquitination time courses", "species conservation", "V1-V6", I, ""),
    "Autophagy-Mediated Turnover": (["autophagy_flux"], [], "autophagic flux ODE", "RK4/Radau", "LC3 flux assays", "non-negative pools", "V1-V6", I, ""),
    "Proteostasis Stress Responses": (["protein_folding", "lumry_eyring"], [], "folding / aggregation ODE", "RK4; matrix exponential", "folding and aggregation assays", "species conservation", "V1-V6", I, ""),
    "Metabolic Flux Redistribution": (["chain"], ["metabolic.MetabolicModel", "metabolic.dfba"], "flux balance; kinetic chain", "HiGHS LP; RK4", "uptake rates, fluxes", "S v = 0; bounds", "FBA optimum checks; V1-V6", I, ""),
    "Substrate Channeling": (["channeling", "chain"], [], "channelled pathway ODE", "RK4; matrix exponential", "intermediate concentrations", "mass balance", "V1-V6", I, ""),
    "Nutrient Sensing": (["glucose"], [], "nutrient-hormone feedback ODE", "RK4/Radau", "nutrient and hormone time courses", "physiological ranges", "V1-V6", I, ""),
    "Redox-State Regulation": (["glutathione_redox", "hif_oxygen"], [], "glutathione redox ODE", "RK4/Radau", "oxygen / reporter time courses", "non-negative states", "V1-V6", I, ""),
    "Ion-Gradient Maintenance": (["na_k_pump"], [], "pump-leak ODE", "RK4/Radau", "ion concentrations", "electroneutrality ignored", "V1-V6", I, ""),
    "Membrane Transport Kinetics": (["alternating_access", "aquaporin_osmosis"], [], "transporter cycle ODE", "RK4/Radau", "uptake assays", "probability conservation", "V1-V6", I, ""),
    "Organelle Cross-Talk": (["er_mito_calcium", "compartment_tf"], [], "ER-cytosol-mitochondria calcium ODE", "RK4/Radau", "organelle-resolved measurements", "volume-weighted conservation", "V1-V6", I, ""),
    "Vesicle Trafficking": (["secretory_pathway", "synapse_tm"], [], "secretory compartment ODE", "RK4/Radau", "release / recycling assays", "pool in [0, 1]", "V1-V6", I, ""),
    "Intracellular Phase Separation": (["condensate_csat", "prion_aggregation"], [], "saturation-concentration condensate model", "RK4/Radau", "condensate fraction over time", "mass conservation", "V1-V6", I, ""),
    "Mechanical-Force Sensing": (["piezo_channel", "tissue_viscoelastic"], [], "mechanosensitive channel / viscoelastic ODE", "RK4/Radau", "force-response data", "open probability in [0, 1]", "V1-V6", I, ""),
    "Extracellular-Matrix Remodelling": (["mmp_timp"], [], "matrix turnover ODE", "RK4/Radau", "collagen and MMP measurements", "non-negative pools", "V1-V6", I, ""),
    "Cell-Matrix Adhesion": (["integrin_catch_bond", "binding"], [], "force-dependent bond ODE (Bell / catch-slip)", "RK4; closed form", "adhesion assays", "bond fraction in [0, 1]", "V1-V6", I, ""),
    "Cell Migration Dynamics": (["morphogen_gradient"], ["abm.TissueABM"], "lattice ABM with chemotaxis; gradient PDE", "lattice update; RK4", "cell tracks", "lattice exclusion", "ABM mean-field checks; V1-V6", I, "chemotactic migration on the lattice ABM"),
    "Collective Cell Behaviour": (["competition", "logistic"], ["abm.TissueABM"], "population ODE; lattice ABM", "RK4; lattice update", "population counts, imaging", "non-negative populations", "V1-V6", I, ""),
}  # fmt: skip

# domain -> related models already in the platform (archetypes) and engine
DOMAIN_MODELS: dict[str, tuple[list[str], str]] = {
    "Molecular Genetics": (["gene_expr", "allele_specific", "trans_regulator", "crispr_editing", "breeding_response"], "Molecular and genetic intelligence"),
    "Epigenetics": (["epigenetic_memory", "dna_methylation_maint", "pioneer_chromatin", "loop_extrusion"], "Molecular and genetic intelligence"),
    "Transcriptional Regulation": (["gene_expr", "telegraph_gene", "toggle", "ffl_incoherent", "enhancer_contact", "promoter_grammar"], "Molecular and genetic intelligence"),
    "Rna Biology": (["rna_splicing", "rna_editing", "rna_localisation", "mirna_titration", "rnai_knockdown", "mrna_lnp"], "Advanced RNA biology"),
    "Protein Homeostasis": (["ubiquitin_proteasome", "autophagy_flux", "protein_folding", "trimer_assembly", "condensate_csat"], "Advanced protein science"),
    "Protein Structure And Folding": (["protein_folding", "lumry_eyring", "prion_aggregation"], "Advanced protein science"),
    "Enzyme Biochemistry": (["enzyme_inhib", "channeling", "glycolytic_oscillation", "kinetic_proofreading", "mm_elim"], "Systems and metabolic biology"),
    "Cell Signalling": (["cascade", "gprotein_cycle", "arrestin_desensitisation", "nfkb", "calcium"], "Advanced cell signalling"),
    "Membrane Biology": (["alternating_access", "na_k_pump", "aquaporin_osmosis", "piezo_channel"], "Biophysics and engineering biology"),
    "Organelle Biology": (["compartment_tf", "er_mito_calcium", "secretory_pathway", "autophagy_flux"], "Biophysics and engineering biology"),
    "Mitochondrial Biology": (["hif_oxygen", "glutathione_redox", "er_mito_calcium", "lactate_overflow"], "Advanced metabolism and bioenergetics"),
    "Cell-Cycle Control": (["cellcycle", "goodwin"], "Cellular and disease modelling"),
    "Cellular Senescence": (["telomere_limit", "dna_repair"], "Advanced cell death and stress biology"),
    "Programmed Cell Death": (["toggle", "dna_repair"], "Advanced cell death and stress biology"),
    "Stem-Cell Biology": (["cancer_stem_cells", "ips_switch"], "Developmental biology"),
    "Developmental Biology": (["morphogen_gradient", "segmentation_clock", "fetal_growth"], "Developmental biology"),
    "Regenerative Medicine": (["fracture_healing", "wound_phases", "polymer_release"], "Advanced precision and translational medicine"),
    "Immunology": (["tcell", "treg_tolerance", "germinal_center", "plasma_cell_memory"], "Immunology and neuroscience"),
    "Host–Pathogen Interactions": (["viral", "tcell", "phage_therapy", "hpv_clearance"], "Microbiology and epidemiology"),
    "Viral Biology": (["viral", "hpv_clearance"], "Microbiology and epidemiology"),
    "Bacterial Physiology": (["chemostat", "antibiotic", "logistic"], "Microbiology and epidemiology"),
    "Microbial Ecology": (["competition", "lotka", "phage_therapy"], "Advanced microbiome and microbial ecology"),
    "Fungal Biology": (["logistic", "plant_epidemic"], "Microbiology and epidemiology"),
    "Parasitology": (["malaria_stage"], "Microbiology and epidemiology"),
    "Cancer Biology": (["gompertz", "gompertz_logkill", "resistance", "angiogenesis", "cancer_stem_cells"], "Advanced cancer and precision oncology"),
    "Neuroscience": (["fhn", "morris_lecar", "synapse_tm", "ring_attractor", "rod_phototransduction"], "Advanced neuroscience"),
    "Neurodegeneration": (["prion_aggregation", "autophagy_flux"], "Advanced neuroscience"),
    "Neurodevelopment": (["morphogen_gradient", "segmentation_clock"], "Advanced developmental biology"),
    "Cardiovascular Biology": (["windkessel", "thrombin_feedback", "raas_ace", "ldl_receptor"], "Reproductive and physiological biology"),
    "Vascular Biology": (["angiogenesis", "nitric_oxide", "fibrinolysis_pai"], "Reproductive and physiological biology"),
    "Renal Biology": (["ckd_progression", "dialysis_urea", "raas_ace"], "Advanced clinical and human biology"),
    "Respiratory Biology": (["lung_mechanics", "surfactant_film", "hb_bohr"], "Advanced clinical and human biology"),
    "Gastrointestinal Biology": (["gastric_emptying", "enterohepatic_bile"], "Advanced clinical and human biology"),
    "Liver Biology": (["ammonia_scavenger", "enterohepatic_bile", "herb_drug_induction", "neonatal_bilirubin"], "Advanced clinical and human biology"),
    "Endocrine Biology": (["thyroid_hpt", "glucose", "glucose_closed_loop", "pth_calcium", "lh_surge"], "Reproductive and physiological biology"),
    "Reproductive Biology": (["lh_surge", "ivf_follicle", "fetal_growth"], "Reproductive and physiological biology"),
    "Musculoskeletal Biology": (["crossbridge", "muscle_fatigue", "tissue_viscoelastic", "fracture_healing", "integrin_catch_bond"], "Advanced clinical and human biology"),
    "Bone Biology": (["bone_rankl", "pth_calcium", "fracture_healing"], "Advanced clinical and human biology"),
    "Skin Biology": (["wound_phases", "mmp_timp", "integrin_catch_bond"], "Advanced clinical and human biology"),
    "Plant Molecular Biology": (["fruit_ripening", "crop_nitrogen", "carbon_pool", "breeding_response"], "Plant and microbiome biology"),
}  # fmt: skip

UPGRADES = "A1 context-specific parameters; A2 mechanistic-plus-residual dynamics; A3 uncertainty-aware calibration; A4 validated surrogate; A5 measured covariates"


@lru_cache(maxsize=1)
def source() -> list[dict]:
    if not DATA.exists():
        raise ConfigurationError(f"concept table missing: {DATA}")
    with DATA.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if [int(r["Sequence"]) for r in rows] != list(range(701, 2701)):
        raise ConfigurationError("concept table must list sequences 701..2700 in order")
    return rows


def mechanism_of(concept: str, domain: str) -> str:
    for m in MECH:
        if concept.lower().startswith(m.lower()):
            return m
    raise NotFoundError(f"no mechanism template for concept {concept!r} ({domain})")


@lru_cache(maxsize=1)
def records() -> list[dict]:
    out = []
    for r in source():
        cid, dom, concept = int(r["Sequence"]), r["Biological_Domain"].strip(), r["Concept"].strip()
        mech = mechanism_of(concept, dom)
        if dom not in DOMAIN_MODELS:
            raise ConfigurationError(f"no related models for domain {dom!r}")
        tpl, mods, cls, solver, data, cons, val, status, note = MECH[mech]
        related, engine = DOMAIN_MODELS[dom]
        out.append({"id": cid, "concept_id": r["Concept_ID"], "concept": concept, "domain": dom, "engine": engine, "mechanism": mech,
                    "status": status, "archetypes": tpl, "modules": mods, "related_models": related,
                    "concept_model": concept_model_id(cid),
                    "fields": {"domain_and_mechanism": f"{dom}: {mech}", "principle_and_equation": f"{cls} (template {', '.join(tpl)})",
                               "required_data": data, "model_classes": r["Potential_Model_Link"], "upgrade_variants": UPGRADES,
                               "solver": solver, "constraints": cons, "validation": val,
                               "limitations": (note + "; " if note else "") + "generic parameter ranges; calibrate to domain data before use",
                               "evidence": f"concept model {concept_model_id(cid)} on template {tpl[0]}, validated V1-V6 "
                                           f"(output/principles/validation.json); source note: {r['Evidence_Status']}"},
                    "note": note})  # fmt: skip
    return out


def concept_model_id(cid: int) -> str:
    return f"BIO-C{cid:04d}"


def get(cid: int) -> dict:
    for r in records():
        if r["id"] == cid:
            return r
    raise NotFoundError(f"no concept {cid}; ids are 701-2700")
