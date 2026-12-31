"""Release 16 command registration. Keep IDs and payload schemas stable;
solver implementations live in their domain modules and are invoked by the command service.
"""

from kernels.structures.registration_03 import op
from kernels.structures.international_clauses import (
    ec2_2004_flexure,
    ec3_2005_compression,
    is456_2000_flexure,
    is800_2007_compression,
    is800_2007_plate_tension,
)

from kernels.structures.member_code_review import member_code_review
from kernels.structures.qualification_campaign import qualification_campaign
from kernels.structures.examples import cantilever, rectangle
from copy import deepcopy

m = cantilever()
steel = {
    "area": 0.01,
    "Fy": 250e6,
    "E": 200e9,
    "r_y": 0.03,
    "r_z": 0.06,
    "L_y": 3.0,
    "L_z": 3.0,
    "curve_y": "b",
    "curve_z": "a",
    "compression_force": 250000.0,
}
concrete = {
    "width": 0.3,
    "effective_depth": 0.45,
    "steel_area": 0.0012,
    "fck": 30e6,
    "factored_moment": 120000.0,
}
indian_rc = {**concrete, "Fy": 415e6}
euro_rc = {
    **concrete,
    "Fyk": 500e6,
    "Es": 200e9,
    "alpha_cc": 1.0,
    "gamma_c": 1.5,
    "gamma_s": 1.15,
    "neutral_axis_ratio_limit": 0.45,
}
profile = {k: v for k, v in indian_rc.items() if k != "factored_moment"}
rc = deepcopy(m)
rc["name"] = "Synthetic rectangular concrete section benchmark"
rc["sections"] = [rectangle("S1", 0.3, 0.5)]
rc["materials"][0].update(E=30e9, G=12.5e9, rho=2500.0, label="Illustrative concrete")
OPS16 = {
    "is800_2007_compression": op(
        is800_2007_compression,
        "IS 800:2007 selected flexural compression clauses",
        {**steel, "non_slender_confirmed": True, "torsional_buckling_excluded": True},
    ),
    "is800_2007_plate_tension": op(
        is800_2007_plate_tension,
        "IS 800:2007 plate yielding and rupture",
        {
            "gross_area": 0.01,
            "net_area": 0.008,
            "Fy": 250e6,
            "Fu": 410e6,
            "tension_force": 100000,
            "plate_confirmed": True,
        },
    ),
    "ec3_2005_compression": op(
        ec3_2005_compression,
        "EN 1993-1-1:2005 selected flexural buckling",
        {**steel, "gamma_M1": 1.0, "section_class": 1, "torsional_buckling_excluded": True},
    ),
    "is456_2000_flexure": op(is456_2000_flexure, "IS 456:2000 selected rectangular flexure", indian_rc),
    "ec2_2004_flexure": op(ec2_2004_flexure, "EN 1992-1-1:2004 selected rectangular flexure", euro_rc),
    "member_code_review": op(
        member_code_review,
        "Member demand-to-versioned-code clause workflow",
        {
            "model": rc,
            "assignments": {
                "M1": [
                    {
                        "clause": "is456_2000_flexure",
                        "parameters": profile,
                        "axis": "My",
                        "moment_sign": "positive",
                    },
                    {
                        "clause": "is456_2000_flexure",
                        "parameters": profile,
                        "axis": "My",
                        "moment_sign": "negative",
                    },
                ]
            },
        },
    ),
    "qualification_campaign": op(
        qualification_campaign,
        "Reference-provider numerical qualification campaign",
        {
            "reference_provider": "Synthetic analytical benchmark, not independent reviewer",
            "suite": [
                {
                    "id": "CANTILEVER",
                    "category": "statics",
                    "model": m,
                    "references": [
                        {"case": "TIP", "kind": "reaction", "id": "N1", "component": 2, "expected": 10000.0}
                    ],
                    "source": "Analytic global equilibrium",
                }
            ],
        },
    ),
}
from kernels.structures.qualification_campaign import analytical_qualification_suite

OPS16["analytical_qualification_suite"] = op(
    analytical_qualification_suite,
    "Eight-category analytical verification campaign",
    {"relative_tolerance": 1e-6, "absolute_tolerance": 1e-8},
)
