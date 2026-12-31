"""Release 17 command registration. Keep IDs and payload schemas stable;
solver implementations live in their domain modules and are invoked by the command service.
"""

import typing as _sl_typing

from kernels.structures.registration_03 import op
from kernels.structures.country_codes import (
    as4100_2020_tension,
    country_clause_run,
    country_member_clause_review,
    country_member_rule_review,
    country_rule_run,
    jurisdiction_catalogue,
    nzs3404_1997_tension,
)

from kernels.structures.registration_16 import OPS16
from kernels.structures.examples import cantilever


def context(edition: "_sl_typing.Any", source: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return {
        "project": "Synthetic demonstration",
        "locality": "Demonstration only",
        "design_date": "2026-12-22",
        "edition": edition,
        "source": source,
        "reviewer_reference": "Illustrative inputs only, no external reviewer",
        "local_parameters_reference": "Synthetic demonstration, not approved design",
        "applicability_confirmed": True,
    }


aus = {
    "Ag": 0.01,
    "An": 0.008,
    "Fy": 250e6,
    "Fu": 410e6,
    "distribution_factor": 0.9,
    "capacity_factor": 0.9,
    "tension_force": 100000,
}
example_pack = {
    "country": "CA",
    "standard": "Illustrative project resistance equation (not CSA)",
    "edition": "DEMO-1",
    "revision": "1",
    "source": "Synthetic example only",
    "inputs": [{"id": "N", "unit": "N"}, {"id": "limit", "unit": "N", "min": 1}],
    "rules": [{"id": "ratio", "clause": "User example", "expression": "abs(N)/limit", "acceptance": "ratio <= 1"}],
}
p = OPS16["member_code_review"][4]
OPS17 = {
    "jurisdiction_catalogue": op(jurisdiction_catalogue, "26-country structural code capability catalogue", {}),
    "as4100_2020_tension": op(as4100_2020_tension, "AS 4100:2020 selected axial tension", aus),
    "nzs3404_1997_tension": op(nzs3404_1997_tension, "NZS 3404:1997 selected axial tension", aus),
    "country_clause_run": op(
        country_clause_run,
        "Country and edition checked built-in design calculation",
        {
            "country": "AU",
            "clause": "as4100_2020_tension",
            "parameters": aus,
            "context": context("AS 4100:2020", "Illustrative selected clause"),
        },
    ),
    "country_rule_run": op(
        country_rule_run,
        "Jurisdiction-specific external numerical rule pack",
        {
            "country": "CA",
            "pack": example_pack,
            "inputs": {"N": 10000, "limit": 20000},
            "context": context("DEMO-1", "Synthetic example only"),
        },
    ),
    "country_member_rule_review": op(
        country_member_rule_review,
        "Country-specific external rule-pack member review",
        {
            "country": "CA",
            "model": cantilever(),
            "pack": example_pack,
            "parameters": {"M1": {"limit": 20000}},
            "context": context("DEMO-1", "Synthetic example only"),
        },
    ),
    "country_member_clause_review": op(
        country_member_clause_review,
        "Country checked member-to-code clause review",
        {
            "country": "IN",
            "model": p["model"],
            "assignments": p["assignments"],
            "context": context("IS 456:2000", "Illustrative selected clause"),
        },
    ),
}
