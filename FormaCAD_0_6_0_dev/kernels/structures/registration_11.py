"""Release 11 command registration. Keep IDs and payload schemas stable;
solver implementations live in their domain modules and are invoked by the command service.
"""

from kernels.structures.registration_03 import op
from kernels.structures.examples import cantilever
from kernels.structures.staged_frame import staged_frame
from kernels.structures.concrete_service import rc_service_deflection, rc_slender_column
from copy import deepcopy

m = cantilever()
other = deepcopy(m["members"][0])
other["id"] = "M2"
m["members"].append(other)
OPS11 = {
    "staged_frame": op(
        staged_frame,
        "3D time-dependent construction stage frame",
        {
            "model": m,
            "creep_models": {"M1": [{"ratio": 0.4, "tau_s": 100}]},
            "stages": [
                {
                    "time_s": 0,
                    "activate": [{"member": "M1"}],
                    "load_increment": [{"node": "N2", "f": [0, 0, -10000, 0, 0, 0]}],
                },
                {"time_s": 100, "activate": [{"member": "M2"}]},
                {"time_s": 200, "load_increment": [{"node": "N2", "f": [0, 0, -10000, 0, 0, 0]}]},
                {"time_s": 300, "remove": ["M1"]},
            ],
        },
    ),
    "rc_service_deflection": op(
        rc_service_deflection,
        "Cracked RC section curvature and service deflection",
        {
            "length": 6,
            "stations": [i * 0.1 for i in range(61)],
            "moments": [10000 * (i * 0.1) * (6 - i * 0.1) / 2 for i in range(61)],
            "width": 0.3,
            "depth": 0.5,
            "bars": [{"depth_from_top": 0.45, "area": 0.0018}, {"depth_from_top": 0.05, "area": 0.0006}],
            "concrete_E": 30e9,
            "steel_E": 200e9,
            "tensile_strength": 3e6,
            "creep_coefficient": 1,
        },
    ),
    "rc_slender_column": op(
        rc_slender_column,
        "Imperfection-sensitive slender column second-order solver",
        {"length": 4, "EI": 5e6, "axial_force": 1e6, "imperfection": 0.005, "transverse_load": 500},
    ),
}
from kernels.structures.bridge_fatigue import bridge_fatigue, rainflow_ranges
from kernels.structures.building_diagnostics import building_irregularity
from kernels.structures.retaining_wall import retaining_wall
from kernels.structures.examples import space

OPS11.update(
    {
        "bridge_fatigue": op(
            bridge_fatigue,
            "Moving axle stress history with rainflow fatigue damage",
            {
                "model": cantilever(),
                "path": ["M1"],
                "axles": [{"offset_m": 0, "f": [0, 0, -10000, 0, 0, 0]}],
                "positions": [-1 + i * 0.1 for i in range(61)],
                "monitor_member": "M1",
                "monitor_end": 0,
                "stress_coefficients": [0, 0, 0, 0, 1000, 0],
                "reference_stress": 100e6,
                "reference_cycles": 2e6,
                "slope": 3,
                "passes": 100000,
            },
        ),
        "rainflow_ranges": op(
            rainflow_ranges,
            "Turning point rainflow stress range counting",
            {"series": [0, 30e6, -30e6, 30e6, -30e6, 0]},
        ),
        "building_irregularity": op(
            building_irregularity,
            "Paired edge drift and apparent storey stiffness",
            {
                "model": space(),
                "case": "LATERAL",
                "storeys": [{"edge_pairs": [["N1", "N5"], ["N2", "N6"], ["N3", "N7"], ["N4", "N8"]]}],
                "direction": [1, 0, 0],
                "torsion_ratio_limit": 1.2,
            },
        ),
        "retaining_wall": op(
            retaining_wall,
            "Retaining wall earth pressure and compression contact",
            {
                "height": 4,
                "base_width": 3,
                "wall_weight": 180000,
                "weight_x": 1.6,
                "soil_unit_weight": 18000,
                "earth_pressure_coefficient": 0.33,
                "surcharge": 10000,
                "water_height": 1,
                "base_friction": 0.5,
            },
        ),
    }
)
from kernels.structures.parallel_assembly import parallel_sparse_frame
from kernels.structures.project_tools import grid_frame

OPS11["parallel_sparse_frame"] = op(
    parallel_sparse_frame,
    "Chunked parallel member stiffness assembly with disk buffers",
    {
        "model": grid_frame(2, 2, 3, 4, 4, 3),
        "case": "DEAD",
        "workers": 3,
        "chunk_size": 12,
        "disk_buffer": True,
    },
)
