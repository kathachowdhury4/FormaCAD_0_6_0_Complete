"""Release 20 command registration. Keep IDs and payload schemas stable;
solver implementations live in their domain modules and are invoked by the command service.
"""

from kernels.structures.registration_03 import op
from kernels.structures.flow_service import (
    coupled_structure_flow,
    flow_cavity,
    flow_channel3d,
    flow_cht,
    flow_compressible,
    flow_multiphase,
    flow_native_fsi,
    flow_nonnewtonian,
    flow_partitioned_cht,
    flow_turbulence,
    column_interaction_screen,
    load_combination_screen,
)


OPS20 = {
    "flow_cavity": op(flow_cavity, "Native CFD transient cavity", {"n": 16, "Re": 100, "duration": 0.5}),
    "flow_channel3d": op(
        flow_channel3d,
        "Native CFD 3D periodic channel",
        {"n": [8, 8, 8], "lengths": [1, 1, 1], "nu": 0.05, "force": 0.1, "duration": 0.1},
    ),
    "flow_compressible": op(
        flow_compressible,
        "Native compressible Riemann benchmark",
        {"cells": 50, "flux": "hllc", "duration": 0.1},
    ),
    "flow_turbulence": op(
        flow_turbulence,
        "Native turbulent wall-channel closure",
        {"model": "sst", "Re_tau": 180, "cells": 61, "iterations": 2000},
    ),
    "flow_nonnewtonian": op(flow_nonnewtonian, "Native non-Newtonian pipe flow", {}),
    "flow_cht": op(flow_cht, "Native nonconformal conjugate heat transfer", {"h_ratio": 1, "fluid_velocity": 0.1}),
    "flow_partitioned_cht": op(flow_partitioned_cht, "Native partitioned CHT, explicit long run", {"execute": False}),
    "flow_native_fsi": op(flow_native_fsi, "Native partitioned fluid-structure interaction", {}),
    "flow_multiphase": op(flow_multiphase, "Native VOF free-surface benchmark", {}),
    "coupled_structure_flow": op(coupled_structure_flow, "Two-way CFD pressure / Forma frame displacement", {}),
    "load_combination_screen": op(
        load_combination_screen,
        "Source load-combination family screening",
        {"family": "IS456", "effects": {"D": 100, "L": 50, "W": 20, "E": 10}},
    ),
    "column_interaction_screen": op(
        column_interaction_screen,
        "Source rectangular column P-M research screening",
        {"b_mm": 300, "D_mm": 400, "fck_MPa": 30, "fy_MPa": 500, "bars": [[600, 40], [600, 360]]},
    ),
}
