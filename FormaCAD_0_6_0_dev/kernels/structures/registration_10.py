"""Release 10 command registration. Keep IDs and payload schemas stable;
solver implementations live in their domain modules and are invoked by the command service.
"""

from kernels.structures.registration_03 import op
from kernels.structures.examples import cantilever
from kernels.structures.coupled_hinge_frame import coupled_hinge_frame

m = cantilever()
m["cases"][0]["nodal"][0]["f"] = [20000, 3000, -10000, 0, 0, 0]
h = [
    {
        "member": "M1",
        "end": 0,
        "dofs": [0, 4, 5],
        "stiffness": [4e8, 4e7, 4e7],
        "capacity": [100000, 24000, 16000],
        "hardening_per_joule": 0.0002,
    }
]
OPS10 = {
    "coupled_hinge_frame": op(
        coupled_hinge_frame,
        "Global frame with coupled axial biaxial plastic hinges",
        {"model": m, "case": "TIP", "hinges": h, "targets": [0, 0.3, 0.6, 1, 1.2, 0.5, 0, -0.5, 0]},
    ),
    "displacement_control_frame": op(
        coupled_hinge_frame,
        "Displacement controlled nonlinear frame with cutbacks",
        {
            "model": m,
            "case": "TIP",
            "hinges": h,
            "targets": [0, -0.005, -0.01, -0.02, -0.03, -0.01, 0],
            "control": "displacement",
            "monitor_node": "N2",
            "monitor_dof": 2,
        },
    ),
    "unilateral_frame_support": op(
        coupled_hinge_frame,
        "Unilateral spring support frame response",
        {
            "model": m,
            "case": "TIP",
            "hinges": [],
            "targets": [0, 1, -1, 0],
            "ground_links": [{"node": "N2", "dof": 2, "kind": "compression", "stiffness": 2e7, "gap": 0.001}],
        },
    ),
}
from kernels.structures.composite_slip import composite_slip_beam
from kernels.structures.wetted_surface import wetted_surface_load

OPS10.update(
    {
        "composite_slip_beam": op(
            composite_slip_beam,
            "Partial composite interaction with distributed shear connectors",
            {
                "length": 6,
                "layers": [
                    {"E": 200e9, "A": 0.012, "I": 0.00004, "z": 0},
                    {"E": 30e9, "A": 0.12, "I": 0.0004, "z": 0.25},
                ],
                "connector_stiffness": 2e8,
                "uniform_load": 10000,
                "elements": 32,
            },
        ),
        "wetted_surface_load": op(
            wetted_surface_load,
            "Partially submerged arbitrary triangulated surface pressure",
            {
                "nodes": [[0, 0, 0], [2, 0, 0], [2, 0, 3], [0, 0, 3]],
                "triangles": [[0, 1, 2], [0, 2, 3]],
                "water_elevation": 2,
            },
        ),
    }
)
