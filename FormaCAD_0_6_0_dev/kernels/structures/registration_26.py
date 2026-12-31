"""Release 26 explicit solver operation registration."""

from kernels.structures.dynamic_depth import harmonic_frame, generalized_alpha_frame, modal_mesh_refinement
from kernels.structures.examples import cantilever
from kernels.structures.registration_03 import op

LOAD = [{"node": "N2", "f": [0, 0, -1000, 0, 0, 0]}]
PROBES = [{"node": "N2", "dof": 2}]
OPS26 = {
    "modal_mesh_refinement": op(
        modal_mesh_refinement,
        "Sparse vibration-mode mesh convergence and MAC matching",
        {"model": cantilever(), "count": 3, "subdivisions": [1, 2, 4]},
    ),
    "harmonic_frame": op(
        harmonic_frame,
        "Sparse direct harmonic frame frequency response",
        {
            "model": cantilever(),
            "loads": LOAD,
            "probes": PROBES,
            "frequencies_hz": [0, 2, 4, 6, 8, 10],
            "mass_damping": 1.0,
        },
    ),
    "generalized_alpha_frame": op(
        generalized_alpha_frame,
        "Generalized-alpha transient and half-step comparison",
        {
            "model": cantilever(),
            "loads": LOAD,
            "probes": PROBES,
            "dt": 0.002,
            "load_factors": [0, 0.5, 1, 0.5, 0, 0],
        },
    ),
}
