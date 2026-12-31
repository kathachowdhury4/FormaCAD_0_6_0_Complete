"""Structural jurisdiction selection, 26 country profiles.
No pharma rules are imported. Candidate code families are research targets,
not legal applicability determinations. All routes require project provenance."""

import typing as _sl_typing

from kernels.structures.schema import require, obj, string, num, index_hash
from kernels.structures.international_clauses import _finish
from kernels.structures.member_code_review import CLAUSES, member_code_review
from kernels.structures.rule_engine import execute_rules
from kernels.structures.design_workflow import batch_member_rules

# The country keys/names are the 26 country profiles.
# UK is the original key, not an ISO GB substitution.
ROWS = [
    ("US", "United States", "AISC 360 / ACI 318; applicable local building code", "US"),
    ("UK", "United Kingdom", "BS EN 1993 / BS EN 1992 + verified UK National Annex", "EU"),
    ("DE", "Germany", "DIN EN 1993 / DIN EN 1992 + verified German National Annex", "EU"),
    ("CA", "Canada", "CSA S16 / CSA A23.3; applicable provincial code", "CUSTOM"),
    ("BR", "Brazil", "ABNT NBR 8800 / NBR 6118", "CUSTOM"),
    ("MX", "Mexico", "Applicable state/municipal standards; Mexico City NTC only where applicable", "CUSTOM"),
    ("ZA", "South Africa", "SANS structural standards; local applicability review", "CUSTOM"),
    ("IN", "India", "IS 800 / IS 456; applicable Indian loading and seismic standards", "IN"),
    ("CN", "China", "GB steel and concrete design standards; applicable mandatory rules", "CUSTOM"),
    ("JP", "Japan", "Building Standard Law and applicable structural design standards", "CUSTOM"),
    (
        "AE",
        "United Arab Emirates",
        "Applicable emirate building regulations and adopted design standards",
        "CUSTOM",
    ),
    ("KR", "South Korea", "KDS steel and concrete design standards", "CUSTOM"),
    ("AU", "Australia", "AS 4100 / AS 3600; applicable NCC provisions", "AU"),
    ("NZ", "New Zealand", "NZS 3404 / NZS 3101; applicable Building Code provisions", "NZ"),
    ("SG", "Singapore", "SS EN 1993 / SS EN 1992 + Singapore National Annex", "EU"),
    ("MY", "Malaysia", "MS EN 1993 / MS EN 1992 + Malaysia National Annex", "EU"),
    ("ID", "Indonesia", "SNI steel and concrete design standards", "CUSTOM"),
    ("PK", "Pakistan", "Applicable Building Code of Pakistan and adopted local standards", "CUSTOM"),
    ("IR", "Iran", "Applicable Iranian National Building Regulations, steel and concrete", "CUSTOM"),
    ("FR", "France", "NF EN 1993 / NF EN 1992 + verified French National Annex", "EU"),
    ("IT", "Italy", "Applicable Italian NTC, relevant Eurocode clauses and National Annex", "EU"),
    ("ES", "Spain", "Applicable Spanish structural code and relevant Eurocode clauses", "EU"),
    ("PT", "Portugal", "NP EN 1993 / NP EN 1992 + verified Portuguese National Annex", "EU"),
    ("RU", "Russia", "Applicable SP steel and concrete structural standards", "CUSTOM"),
    ("TW", "Taiwan", "Applicable building technical regulations and structural design standards", "CUSTOM"),
    ("IL", "Israel", "Applicable Israeli steel and concrete structural standards", "CUSTOM"),
]
BUILTIN = {
    "US": {"aisc360_16_axial": "ANSI/AISC 360-16", "aci318_19_rectangular_flexure": "ACI 318-19"},
    "IN": {
        "is800_2007_compression": "IS 800:2007",
        "is800_2007_plate_tension": "IS 800:2007",
        "is456_2000_flexure": "IS 456:2000",
    },
    "EU": {"ec3_2005_compression": "EN 1993-1-1:2005", "ec2_2004_flexure": "EN 1992-1-1:2004"},
    "AU": {"as4100_2020_tension": "AS 4100:2020"},
    "NZ": {"nzs3404_1997_tension": "NZS 3404:1997"},
    "CUSTOM": {},
}
COUNTRIES = {
    c: {"country": c, "name": n, "candidate_standard_families": s, "family": f, "builtin_clauses": BUILTIN[f]}
    for c, n, s, f in ROWS
}


def _anz_tension(
    edition: "_sl_typing.Any",
    Ag: "float | int",
    An: "float | int",
    Fy: "float | int",
    Fu: "float | int",
    distribution_factor: "float | int",
    capacity_factor: "float | int",
    tension_force: "float | int",
) -> "_sl_typing.Any":
    A = num(Ag, "gross area", 1e-10, 1e3)
    a = num(An, "net area", 1e-10, A)
    fy = num(Fy, "Fy", 1e6, 1e9)
    fu = num(Fu, "Fu", fy, 2e9)
    k = num(distribution_factor, "verified connection distribution factor", 0.01, 1)
    phi = num(capacity_factor, "verified capacity factor", 0.01, 1)
    N = num(tension_force, "tension force", 0, 1e15)
    nominal = min(A * fy, 0.85 * k * a * fu)
    return _finish(
        edition,
        "7.1–7.2",
        phi * nominal,
        N,
        {
            "unit": "N",
            "nominal_resistance_N": nominal,
            "yielding_N": A * fy,
            "net_fracture_N": 0.85 * k * a * fu,
            "capacity_factor": phi,
        },
        [
            "Strength of connections",
            "Distribution factor determination",
            "Block shear",
            "Other member actions and load combinations",
        ],
    )


def as4100_2020_tension(
    Ag: "_sl_typing.Any",
    An: "_sl_typing.Any",
    Fy: "_sl_typing.Any",
    Fu: "_sl_typing.Any",
    distribution_factor: "_sl_typing.Any",
    capacity_factor: "_sl_typing.Any",
    tension_force: "_sl_typing.Any",
) -> "_sl_typing.Any":
    return _anz_tension("AS 4100:2020", Ag, An, Fy, Fu, distribution_factor, capacity_factor, tension_force)


def nzs3404_1997_tension(
    Ag: "_sl_typing.Any",
    An: "_sl_typing.Any",
    Fy: "_sl_typing.Any",
    Fu: "_sl_typing.Any",
    distribution_factor: "_sl_typing.Any",
    capacity_factor: "_sl_typing.Any",
    tension_force: "_sl_typing.Any",
) -> "_sl_typing.Any":
    return _anz_tension("NZS 3404:1997", Ag, An, Fy, Fu, distribution_factor, capacity_factor, tension_force)


CLAUSES["as4100_2020_tension"] = (as4100_2020_tension, "tension_force", "tension")
CLAUSES["nzs3404_1997_tension"] = (nzs3404_1997_tension, "tension_force", "tension")


def jurisdiction_catalogue() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    """Return supported jurisdictions and partial clause coverage; this is not a compliance certification."""
    rows = []
    for v in COUNTRIES.values():
        rows.append(
            {
                **v,
                "status": (
                    "selected_base_clauses_available" if v["builtin_clauses"] else "external_rule_pack_required"
                ),
                "local_annex_implemented": False,
                "complete_code_coverage": False,
                "country_rule_execution_available": True,
            }
        )
    return {
        "country_count": len(rows),
        "builtin_clause_country_count": sum(bool(v["builtin_clauses"]) for v in rows),
        "external_pack_only_count": sum(not v["builtin_clauses"] for v in rows),
        "countries": rows,
        "source_country_set": "jurisdiction profile keys and names",
        "scope": "Candidate family routing and partial base clauses only. No national annex, local law, edition adoption or complete-code certification inferred.",
    }


def _context(
    country: "_sl_typing.Any", context: "dict[str, _sl_typing.Any]", edition: "_sl_typing.Any" = None
) -> "_sl_typing.Any":
    require(country in COUNTRIES, "Unsupported jurisdiction")
    obj(
        context,
        (
            "project",
            "locality",
            "design_date",
            "edition",
            "source",
            "reviewer_reference",
            "local_parameters_reference",
            "applicability_confirmed",
        ),
        (
            "project",
            "locality",
            "design_date",
            "edition",
            "source",
            "reviewer_reference",
            "local_parameters_reference",
            "applicability_confirmed",
        ),
        "jurisdiction context",
    )
    for k in (
        "project",
        "locality",
        "design_date",
        "edition",
        "source",
        "reviewer_reference",
        "local_parameters_reference",
    ):
        string(context[k], k, 300)
    require(
        context["applicability_confirmed"] is True,
        "Locally applicable edition and parameters must be explicitly confirmed",
    )
    if edition is not None:
        require(context["edition"] == edition, "Edition mismatch: no automatic substitution")
    return COUNTRIES[country]


def country_clause_run(
    country: "_sl_typing.Any",
    clause: "_sl_typing.Any",
    parameters: "_sl_typing.Any",
    context: "_sl_typing.Any",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    row = _context(country, context)
    require(
        clause in row["builtin_clauses"],
        "Built-in clause not available for the selected jurisdiction; supply a local rule pack",
    )
    _context(country, context, row["builtin_clauses"][clause])
    require(isinstance(parameters, dict), "Parameters required")
    try:
        r = CLAUSES[clause][0](**parameters)
    except TypeError as ex:
        raise ValueError("Invalid clause parameters") from ex
    return {
        "country": country,
        "context_sha256": index_hash(context),
        "context": context,
        "clause_operation": clause,
        "calculation": r,
        "qualification": "selected_base_clause_only; local applicability assertion unverified",
    }


def _pack(country: "_sl_typing.Any", pack: "_sl_typing.Any", context: "_sl_typing.Any") -> "_sl_typing.Any":
    _context(country, context)
    require(isinstance(pack, dict) and pack.get("country") == country, "Pack country mismatch")
    require(pack.get("edition") == context["edition"], "Pack edition mismatch")
    require(pack.get("source") == context["source"], "Pack source mismatch")
    return pack


def country_rule_run(
    country: "_sl_typing.Any", pack: "_sl_typing.Any", inputs: "_sl_typing.Any", context: "_sl_typing.Any"
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    p = _pack(country, pack, context)
    r = execute_rules(p, inputs)
    return {
        "country": country,
        "context": context,
        "context_sha256": index_hash(context),
        "result": r,
        "qualification": "external_pack_calculation_only; local provenance not authenticated",
    }


def country_member_rule_review(
    country: "_sl_typing.Any",
    model: "_sl_typing.Any",
    pack: "_sl_typing.Any",
    parameters: "_sl_typing.Any",
    context: "_sl_typing.Any",
    cases: "_sl_typing.Any" = None,
    members: "_sl_typing.Any" = None,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    p = _pack(country, pack, context)
    r = batch_member_rules(model, p, parameters, cases, members)
    return {
        "country": country,
        "context": context,
        "context_sha256": index_hash(context),
        "result": r,
        "qualification": "external_pack_member_end_checks_only; no complete code approval",
    }


def country_member_clause_review(
    country: "_sl_typing.Any",
    model: "_sl_typing.Any",
    assignments: "_sl_typing.Any",
    context: "_sl_typing.Any",
    cases: "_sl_typing.Any" = None,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    row = _context(country, context)
    require(isinstance(assignments, dict) and assignments, "Member assignments needed")
    for vals in assignments.values():
        require(isinstance(vals, list) and vals, "Check assignment list required")
        for p in vals:
            require(
                isinstance(p, dict) and p.get("clause") in row["builtin_clauses"],
                "Country clause not available",
            )
            require(
                row["builtin_clauses"][p["clause"]] == context["edition"],
                "Mixed or mismatched code editions; run separately",
            )
    r = member_code_review(model, assignments, cases)
    return {
        "country": country,
        "context": context,
        "context_sha256": index_hash(context),
        "result": r,
        "qualification": "selected_base_member_clauses_only; national annex and reviewer assertions not authenticated",
    }
