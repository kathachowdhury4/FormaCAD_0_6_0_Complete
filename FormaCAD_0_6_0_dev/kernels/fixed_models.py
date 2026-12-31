"""Models that never have an upgrade: mathematics, statistics, operations research and pure physics.

Their equations are exact statements. Only applied models of engineering and biology may have an upgrade,
because there an upgrade adds an effect that the simple model leaves out.
"""

from __future__ import annotations

REASON = "{kind} model: the equation is exact and stays as it is; no upgrade is offered"

DISCIPLINES = {"quantitative": "mathematics, statistics or operations research"}
FAMILIES = {
    "Quantum mechanics": "pure physics",
    "Acoustics": "pure physics",
    "Constrained optimization": "operations research",
    "Statistical learning": "statistics",
}
METHODS = {
    "sdof": "pure physics",
    **dict.fromkeys(("rel_hazard", "avail", "mttf_parallel", "weibull_mean", "rare_event"), "statistics"),
}
FIELD_DOMAINS = dict.fromkeys(("quantum", "solid_state", "particle"), "pure physics")
EQUATION_FAMILIES = {"Reliability modeling": "statistics"}  # records without a method of their own


def fixed_reason(discipline: str, family: str = "", method: str | None = None) -> str | None:
    """Why this model has no upgrade, or None when an upgrade is possible."""
    kind = DISCIPLINES.get(discipline)
    if kind is None and discipline == "engineering":
        kind = FAMILIES.get(family) or METHODS.get(method or "")
        if kind is None and not method:
            kind = EQUATION_FAMILIES.get(family)
    if kind is None and discipline == "field":
        kind = FIELD_DOMAINS.get(family)
    return REASON.format(kind=kind) if kind else None
