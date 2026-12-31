"""Release 15 command registration. Keep IDs and payload schemas stable;
solver implementations live in their domain modules and are invoked by the command service.
"""

from kernels.structures.registration_03 import op
from kernels.structures.examples import cantilever, truss
from kernels.structures.capacity_interaction import capacity_interaction
from kernels.structures.model_nonlinear import nonlinear_truss_model
from kernels.structures.exact_foundation import exact_footing_contact
from kernels.structures.seismic_review import seismic_review
from kernels.structures.verified_exchange import exchange_bundle, import_exchange_bundle, reference_comparison
from kernels.structures.scale_benchmark import sparse_cantilever_benchmark, connected_grid_benchmark

m = cantilever()
profile = {
    "tension": 1e5,
    "compression": 1e5,
    "shear_y": 5e4,
    "shear_z": 5e4,
    "torsion": 2e4,
    "moment_y": 6e4,
    "moment_z": 6e4,
}
bundle = exchange_bundle(m, "Synthetic local structural exchange fixture")
OPS15 = {
    "capacity_interaction": op(
        capacity_interaction,
        "Simultaneous signed six-action resistance-envelope review",
        {
            "model": m,
            "profiles": {"P1": profile},
            "assignments": {"M1": "P1"},
            "source": "Illustrative user-defined resistance envelope",
        },
    ),
    "nonlinear_truss_model": op(
        nonlinear_truss_model,
        "Standard-model nonlinear truss continuation",
        {"model": truss(), "case": "TIP", "targets": [0.1, 0.25, 0.5, 1.0]},
    ),
    "exact_footing_contact": op(
        exact_footing_contact,
        "Exact biaxial unilateral footing contact integration",
        {
            "width": 2.0,
            "length": 3.0,
            "vertical_force": 300000.0,
            "moment_x": 100000.0,
            "moment_y": 90000.0,
            "subgrade": 2e7,
        },
    ),
    "seismic_review": op(
        seismic_review,
        "Modal seismic relative drift and member action recovery",
        {
            "model": m,
            "direction": [0, 0, 1],
            "periods": [0, 100],
            "acceleration": [2, 2],
            "drift_pairs": [{"lower": "N1", "upper": "N2", "height_m": 4, "limit": 0.005}],
            "mode_count": 6,
        },
    ),
    "exchange_bundle": op(
        exchange_bundle,
        "Integrity-checked neutral exchange bundle export",
        {"model": m, "source": "Synthetic model"},
    ),
    "import_exchange_bundle": op(
        import_exchange_bundle,
        "Integrity-checked neutral exchange bundle import",
        {"bundle": bundle["bundle"], "bundle_sha256": bundle["bundle_sha256"]},
    ),
    "reference_comparison": op(
        reference_comparison,
        "Traceable external reference comparison",
        {
            "model": m,
            "source": "Analytical cantilever support reaction",
            "references": [{"case": "TIP", "kind": "reaction", "id": "N1", "component": 2, "expected": 10000.0}],
        },
    ),
    "sparse_cantilever_benchmark": op(
        sparse_cantilever_benchmark,
        "Large sparse closed-form verification campaign",
        {"columns": 500, "segments": 2},
    ),
}
OPS15["connected_grid_benchmark"] = op(
    connected_grid_benchmark, "Connected large 3D frame verification", {"nx": 8, "ny": 8, "stories": 10}
)
from kernels.structures.code_clauses import aisc360_16_axial, aci318_19_rectangular_flexure

OPS15.update(
    {
        "aisc360_16_axial": op(
            aisc360_16_axial,
            "AISC 360-16 selected axial resistance clauses",
            {
                "area_gross": 0.01,
                "area_effective_net": 0.009,
                "Fy": 250e6,
                "Fu": 400e6,
                "E": 200e9,
                "r_y": 0.03,
                "r_z": 0.06,
                "Lc_y": 3.0,
                "Lc_z": 3.0,
                "axial_force": -250000.0,
                "method": "LRFD",
                "non_slender_confirmed": True,
                "torsional_buckling_excluded": True,
            },
        ),
        "aci318_19_rectangular_flexure": op(
            aci318_19_rectangular_flexure,
            "ACI 318-19 selected tension-controlled beam flexure clause",
            {
                "width": 0.3,
                "effective_depth": 0.45,
                "steel_area": 0.0012,
                "fc": 30e6,
                "Fy": 420e6,
                "Es": 200e9,
                "factored_moment": 120000.0,
            },
        ),
    }
)
