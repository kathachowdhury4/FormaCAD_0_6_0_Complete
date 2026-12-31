"""Release 25 native spatial dynamics and external static comparison operations."""

from kernels.structures.commercial_exchange import (
    analytical_reference_fixture,
    commercial_handoff,
    commercial_suite,
    compare_commercial_static,
)
from kernels.structures.examples import cantilever
from kernels.structures.registration_03 import op
from kernels.structures.spatial_dynamics import frame_to_spatial, spatial_frame_history

MODEL, REFERENCE = analytical_reference_fixture()
PROJECT = {
    "nodes": [
        {"id": "A", "xyz": [0, 0, 0], "fix": [True] * 6, "mass_kg": 0, "inertia_kg_m2": [0, 0, 0]},
        {"id": "B", "xyz": [1, 0, 0], "fix": [False] * 6, "mass_kg": 2, "inertia_kg_m2": [0.1, 0.1, 0.1]},
    ],
    "members": [
        {
            "id": "R1",
            "i": "A",
            "j": "B",
            "section": {"EA": 2000, "GAy": 1000, "GAz": 1000, "GJ": 100, "EIy": 100, "EIz": 100},
        }
    ],
    "loads": [{"node": "B", "f": [0, 5, 2, 1, 0, 0]}],
}
OPS25 = {
    "spatial_frame_history": op(
        spatial_frame_history,
        "Finite-rotation 3D frame nonlinear dynamics",
        {"project": PROJECT, "dt": 0.01, "load_factors": [0, 0.5, 1, 0.5, 0]},
    ),
    "frame_to_spatial": op(
        frame_to_spatial,
        "Convert compatible structural model to spatial dynamic project",
        {"model": cantilever(), "case": "TIP"},
    ),
    "commercial_handoff": op(
        commercial_handoff, "Hash-bound static reference deck and result request", {"model": MODEL}
    ),
    "commercial_suite": op(commercial_suite, "Prepare three external static reference specimens", {}),
    "compare_commercial_static": op(
        compare_commercial_static,
        "Full signed external static result comparison",
        {"model": MODEL, "reference": REFERENCE},
    ),
}
