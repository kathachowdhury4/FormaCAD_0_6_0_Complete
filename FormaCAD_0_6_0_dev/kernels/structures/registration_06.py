"""Mathematical-depth extension operation allowlist."""

from kernels.structures.registration_03 import op
from kernels.structures.examples import cantilever
from kernels.structures.variational_frame import direct_frame, transient_direct_frame
from kernels.structures.beam_depth import warping_torsion, shear_beam
from kernels.structures.moving_path import moving_path
from kernels.structures.foundation_depth import beam_soil, tendon_profile

OPS6 = {
    "direct_frame": op(
        direct_frame,
        "Energy-consistent nonlinear elastic frame equilibrium",
        {"model": cantilever(), "case": "TIP", "steps": 12},
    ),
    "transient_direct_frame": op(
        transient_direct_frame,
        "Nonlinear implicit frame dynamics",
        {
            "model": cantilever(),
            "case": "TIP",
            "dt": 0.01,
            "load_factors": [0, 0.2, 0.5, 1, 0.5, 0, 0, 0],
            "rayleigh_alpha": 0.2,
        },
    ),
    "warping_torsion": op(
        warping_torsion,
        "Vlasov non-uniform torsion and warping",
        {"length": 4, "GJ": 1e5, "ECw": 2e4, "torque": 1000, "elements": 30},
    ),
    "shear_beam": op(
        shear_beam,
        "Shear-flexible beam mass, static and modal solver",
        {"length": 3, "E": 2e11, "G": 8e10, "A": 0.02, "I": 2e-5, "rho": 7850},
    ),
    "moving_path": op(
        moving_path,
        "Connected multi-span moving loads",
        {
            "model": cantilever(),
            "path": ["M1"],
            "axles": [
                {"offset_m": 0, "f": [0, 0, -1000, 0, 0, 0]},
                {"offset_m": 1, "f": [0, 0, -1000, 0, 0, 0]},
            ],
            "positions": [0, 1, 2, 3, 4],
            "node": "N2",
        },
    ),
    "beam_soil": op(
        beam_soil,
        "Nonlinear beam-soil interaction and Pasternak foundation",
        {
            "length": 8,
            "EI": 1e7,
            "loads": [{"node": 20, "force": 10000}],
            "subgrade": 1e6,
            "ultimate": 2e5,
            "elements": 40,
            "shear_layer": 20000,
        },
    ),
    "tendon_profile": op(
        tendon_profile,
        "Prestressing tendon profile and losses",
        {
            "length": 10,
            "stations": [0, 2, 5, 8, 10],
            "eccentricity": [0, -0.1, -0.3, -0.1, 0],
            "jacking_force": 1000000,
            "friction": 0.2,
            "wobble": 0.001,
            "area": 0.005,
            "E": 1.95e11,
            "anchor_slip": 0.002,
        },
    ),
}
from kernels.structures.engineering_kernels import engineering_kernels, engineering_kernel

OPS6.update(
    {
        "engineering_kernels": op(engineering_kernels, "List engineering kernels", {}),
        "engineering_kernel": op(
            engineering_kernel,
            "Run engineering science kernel",
            {"kernel": "fatigue.basquin_life", "inputs": {"sa": 200e6, "sf": 1e9, "b": -0.1}},
        ),
    }
)
