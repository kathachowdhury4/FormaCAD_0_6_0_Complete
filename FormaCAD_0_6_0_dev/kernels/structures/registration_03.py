"""Explicit allowlist for release 0.3 implementation candidates.
The examples are inputs, not executed validation evidence."""

import typing as _sl_typing

import inspect
from kernels.structures.examples import cantilever, column
from kernels.structures.isoparametric import solve_iso, box_iso, diffusion
from kernels.structures.nonlinear import solve_truss, truss_example, material_path, catenary
from kernels.structures.constraints import joint_frame
from kernels.structures.sparse_plus import modes, buckling, diagnostic, condense
from kernels.structures.plate import plate
from kernels.structures.materials_plus import (
    open_section,
    orthotropic,
    temperature_props,
    curve_material,
    prony,
    laminate,
    composite_beam,
    section_loss,
    calibrate_elastic,
    fatigue_damage,
)
from kernels.structures.dynamics_plus import (
    record_import,
    modal_history,
    missing_mass,
    vibration_psd,
    floor_spectrum,
    support_motion,
)
from kernels.structures.science_plus import (
    gaussian_calibration,
    polynomial_sensitivity,
    normal_reliability,
    measurement_discrepancy,
    compare_predictive,
    discrete_selection,
    beam_shape,
    guarded_beam_surrogate,
)
from kernels.structures.geometry3 import crossing_split, snap_preview, arc_polyline, workplane, selection_metadata
from kernels.structures.specialist_plus import (
    storey_report,
    removal_study,
    hydrostatic_float,
    paris_growth,
    projected_line_load,
)


def op(fn: "_sl_typing.Any", title: "_sl_typing.Any", example: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
    sig = inspect.signature(fn)
    return (
        fn,
        tuple(sig.parameters),
        tuple(k for k, p in sig.parameters.items() if p.default is inspect.Parameter.empty),
        title,
        example,
    )


def diffuser() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return {
        "nodes": [
            {"id": "A", "xyz": [0, 0]},
            {"id": "B", "xyz": [1, 0]},
            {"id": "C", "xyz": [1, 1]},
            {"id": "D", "xyz": [0, 1]},
        ],
        "elements": [{"id": "E1", "type": "Q4", "nodes": ["A", "B", "C", "D"]}],
        "conductivity": 2.0,
        "dirichlet": {"A": 0, "B": 100, "C": 100, "D": 0},
    }


def axial() -> "_sl_typing.Any":
    m = cantilever()
    m["nodes"][1]["fix"] = [False, True, True, True, True, True]
    m["nodes"][1]["mass_kg"] = 100
    m["materials"][0]["rho"] = 0
    m["cases"] = [{"id": "AX", "nodal": [{"node": "N2", "f": [1000, 0, 0, 0, 0, 0]}]}]
    m["combinations"] = []
    return m


def crossing_example() -> "_sl_typing.Any":
    m = cantilever()
    m["nodes"] += [{"id": "N3", "xyz": [2, -1, 0]}, {"id": "N4", "xyz": [2, 1, 0]}]
    m["members"].append({**m["members"][0], "id": "M2", "i": "N3", "j": "N4"})
    return m


def removal_example() -> "_sl_typing.Any":
    from kernels.structures.examples import space

    return space()


OPS3 = {
    "isoparametric": op(solve_iso, "Higher-order continuum statics", {"project": box_iso("plane_stress", "Q8", 0.1)}),
    "isoparametric_example": op(
        box_iso, "Continuum affine patch generator", {"mode": "solid", "kind": "T10", "distort": 0.02}
    ),
    "diffusion": op(diffusion, "Steady and transient scalar diffusion", {"project": diffuser()}),
    "nonlinear_truss": op(
        solve_truss,
        "Incremental nonlinear bars and contact",
        {"project": truss_example(), "targets": [0.25, 0.5, 1]},
    ),
    "plastic_history": op(
        material_path,
        "Uniaxial cyclic plasticity",
        {
            "strains": [0, 0.001, 0.003, -0.002, 0],
            "E": 2e11,
            "yield_stress": 250e6,
            "isotropic_hardening": 1e9,
            "kinematic_hardening": 2e9,
        },
    ),
    "catenary": op(
        catenary, "Self-weight catenary", {"span": 20, "weight_per_length": 500, "horizontal_tension": 20000}
    ),
    "joint_frame": op(
        joint_frame,
        "Joint releases, offsets and constraints",
        {"model": cantilever(), "connections": {"M1": {"end_stiffness": {"4": 1e7}}}, "penalty": 100000},
    ),
    "sparse_modes": op(modes, "Sparse modal extraction", {"model": column(), "count": 4}),
    "sparse_buckling": op(
        buckling, "Sparse bifurcation factors", {"model": column(), "case": "COMPRESSION", "count": 3}
    ),
    "sparse_diagnostics": op(diagnostic, "Condition, ordering and CG diagnostics", {"model": column(), "rhs_cases": 4}),
    "static_condensation": op(
        condense,
        "Static substructure condensation",
        {"model": column(), "retain": [{"node": "N6", "dof": 0}, {"node": "N6", "dof": 1}]},
    ),
    "mindlin_plate": op(
        plate,
        "Rectangular Mindlin plate analysis",
        {"a": 2, "b": 2, "nx": 8, "ny": 8, "E": 2e11, "nu": 0.3, "thickness": 0.05, "pressure": 1000},
    ),
    "open_section": op(
        open_section,
        "Angle and tee properties",
        {"kind": "angle", "b": 0.15, "h": 0.2, "tw": 0.01, "tf": 0.01},
    ),
    "orthotropic": op(
        orthotropic,
        "Orthotropic material compliance",
        {"E": [1e11, 5e10, 5e10], "nu": [0.25, 0.25, 0.1], "G": [3e10, 2e10, 3e10]},
    ),
    "temperature_material": op(
        temperature_props,
        "Temperature dependent properties",
        {
            "temperatures": [20, 100],
            "E": [2e11, 1.8e11],
            "G": [8e10, 7e10],
            "alpha": [1e-5, 1.1e-5],
            "query": 60,
        },
    ),
    "curve_material": op(
        curve_material,
        "Sourced constitutive curve interpolation",
        {
            "strains": [0, 0.001, 0.003],
            "stresses": [0, 2e8, 2.5e8],
            "query": 0.002,
            "source": "Synthetic example, not material certification",
        },
    ),
    "prony": op(
        prony,
        "Prony stress relaxation",
        {"E_inf": 1e9, "terms": [{"E": 2e9, "tau": 10}], "times": [0, 10, 20, 50], "strain": 0.001},
    ),
    "laminate": op(
        laminate,
        "Classical laminate ABD",
        {
            "plies": [
                {"E1": 1e11, "E2": 2e10, "G12": 5e9, "nu12": 0.25, "angle_deg": theta, "thickness": 0.001}
                for theta in [0, 90, 90, 0]
            ]
        },
    ),
    "composite_beam": op(
        composite_beam,
        "Perfect-bond layered beam stiffness",
        {"layers": [{"b": 0.2, "h": 0.1, "z": 0, "E": 3e10}, {"b": 0.2, "h": 0.02, "z": 0.06, "E": 2e11}]},
    ),
    "section_loss": op(
        section_loss,
        "Uniform external corrosion section loss",
        {"diameter": 0.2, "wall": 0.01, "loss": 0.001},
    ),
    "elastic_calibration": op(
        calibrate_elastic,
        "Elastic parameter fit with holdout",
        {
            "strain": [0.0001, 0.0002, 0.0003],
            "stress": [2e7, 4e7, 6e7],
            "validation_strain": [0.00015, 0.00025],
            "validation_stress": [3e7, 5e7],
        },
    ),
    "fatigue_damage": op(
        fatigue_damage,
        "User-law variable amplitude fatigue",
        {"stress_ranges": [1e8, 2e8], "cycles": [10000, 5000], "S0": 1e8, "N0": 1e6, "slope": 3},
    ),
    "record_import": op(
        record_import,
        "Ground-motion record ingestion",
        {"csv_text": "time_s,acceleration\n0,0\n0.01,1\n0.02,0", "acceleration_unit": "g"},
    ),
    "modal_history": op(
        modal_history,
        "Mode-specific damping history",
        {
            "model": cantilever(),
            "case": "TIP",
            "dt": 0.001,
            "samples": [0, 1, 1, 0, 0],
            "damping": [0.02, 0.05, 0.03],
            "mode_count": 3,
        },
    ),
    "missing_mass": op(
        missing_mass,
        "Residual static modal correction",
        {"model": cantilever(), "direction": [0, 0, 1], "mode_count": 2},
    ),
    "vibration_psd": op(
        vibration_psd,
        "Linear random vibration PSD",
        {
            "model": cantilever(),
            "case": "TIP",
            "frequency_hz": [0, 1, 2, 3, 4],
            "input_psd": [1, 1, 1, 1, 1],
            "node": "N2",
            "rayleigh_alpha": 0.2,
        },
    ),
    "floor_spectrum": op(
        floor_spectrum,
        "Floor oscillator response spectrum",
        {"acceleration": [0, 1, 0, -1, 0, 0], "dt": 0.01, "frequencies_hz": [1, 2, 3]},
    ),
    "support_motion": op(
        support_motion,
        "Multiple support prescribed motion",
        {
            "model": axial(),
            "times": [0, 0.0001, 0.0002, 0.0003],
            "supports": [
                {
                    "node": "N1",
                    "dof": 0,
                    "displacement": [0, 5e-9, 2e-8, 4.5e-8],
                    "velocity": [0, 0.0001, 0.0002, 0.0003],
                    "acceleration": [1, 1, 1, 1],
                }
            ],
            "node": "N2",
        },
    ),
    "bayesian_calibration": op(
        gaussian_calibration,
        "Gaussian posterior calibration",
        {"prior_mean": 10, "prior_std": 2, "observations": [9, 11, 12], "noise_std": 1},
    ),
    "polynomial_sensitivity": op(
        polynomial_sensitivity,
        "Sobol and local sensitivities",
        {
            "terms": [{"coefficient": 1, "powers": [1, 0]}, {"coefficient": 2, "powers": [0, 1]}],
            "bounds": [[0, 1], [0, 1]],
        },
    ),
    "normal_reliability": op(
        normal_reliability,
        "Linear FORM and importance sampling",
        {
            "intercept": 3,
            "coefficients": [1, -1],
            "means": [0, 0],
            "std": [1, 1],
            "correlation": [[1, 0], [0, 1]],
        },
    ),
    "measurement_discrepancy": op(
        measurement_discrepancy,
        "Replicate noise and model discrepancy",
        {
            "replicates": [[1, 1.1], [2, 2.1], [3, 3.1]],
            "predictions": [1, 2, 3],
            "validation_replicates": [[4, 4.1], [5, 5.1], [6, 6.1]],
            "validation_predictions": [4, 5, 6],
        },
    ),
    "predictive_comparison": op(
        compare_predictive,
        "Held-out probabilistic model comparison",
        {
            "observed": [1, 2, 3],
            "candidates": [
                {"id": "A", "mean": [1, 2, 3], "std": [0.2, 0.2, 0.2]},
                {"id": "B", "mean": [1.2, 2.2, 3.2], "std": [0.4, 0.4, 0.4]},
            ],
        },
    ),
    "discrete_selection": op(
        discrete_selection,
        "Mixed integer coupled selection",
        {
            "groups": [
                [{"id": "A", "cost": 10, "metrics": [2]}, {"id": "B", "cost": 20, "metrics": [4]}],
                [{"id": "C", "cost": 5, "metrics": [1]}, {"id": "D", "cost": 15, "metrics": [3]}],
            ],
            "constraints": [{"min": 5}],
        },
    ),
    "beam_shape": op(
        beam_shape,
        "Continuous elastic shape optimization",
        {
            "length": 4,
            "E": 2e11,
            "force": 10000,
            "stress_limit": 1e8,
            "deflection_limit": 0.02,
            "bounds": [[0.05, 0.5], [0.05, 0.5]],
        },
    ),
    "guarded_surrogate": op(
        guarded_beam_surrogate,
        "Guarded physics-basis surrogate",
        {
            "training": [
                {"P": p, "L": 2, "E": 2e11, "I": 0.0001, "deflection": p * 8 / (3 * 2e11 * 0.0001)}
                for p in [100, 200, 300, 400]
            ],
            "query": {"P": 250, "L": 2, "E": 2e11, "I": 0.0001},
        },
    ),
    "crossing_split": op(
        crossing_split, "Preview and split crossing members", {"model": crossing_example(), "apply": True}
    ),
    "snap_preview": op(snap_preview, "Preview node-to-member snaps", {"model": crossing_example(), "tolerance": 0.001}),
    "arc_polyline": op(
        arc_polyline,
        "Circular curve tessellation",
        {
            "center": [0, 0, 0],
            "axis_x": [1, 0, 0],
            "axis_y": [0, 1, 0],
            "radius": 4,
            "start_deg": 0,
            "end_deg": 90,
            "chord_error": 0.001,
        },
    ),
    "workplane": op(
        workplane,
        "Local and global coordinate mapping",
        {"origin": [10, 0, 0], "axis_x": [0, 1, 0], "axis_y": [0, 0, 1], "points": [[1, 2, 3]]},
    ),
    "selection_metadata": op(
        selection_metadata,
        "Selection, storey, grid and notes metadata",
        {
            "model": cantilever(),
            "groups": {"TIP": {"nodes": ["N2"], "members": ["M1"]}},
            "levels": {"BASE": 0},
            "grids": {"x": {"A": 0, "B": 4}},
            "notes": "Synthetic example",
        },
    ),
    "storey_report": op(
        storey_report,
        "Storey mean drift and nodal mass centre",
        {"model": column(), "levels": [0, 1, 2, 3], "case": "COMPRESSION", "drift_limit": 0.005},
    ),
    "removal_study": op(
        removal_study,
        "Static member removal scenario",
        {"model": removal_example(), "removed": ["M8"], "case": "GRAVITY"},
    ),
    "hydrostatic_float": op(
        hydrostatic_float,
        "Floating structure hydrostatic diagnostics",
        {
            "displacement_volume": 10,
            "water_density": 1000,
            "weight": 98066.5,
            "waterplane_area": 5,
            "waterplane_I": 6,
            "KG": 1,
            "KB": 0.5,
        },
    ),
    "paris_growth": op(
        paris_growth,
        "Paris-law crack growth study",
        {"a0": 0.001, "af": 0.01, "stress_range": 1e8, "Y": 1.1, "C": 1e-40, "m": 3},
    ),
    "projected_line_load": op(
        projected_line_load,
        "Projected distributed force",
        {"model": cantilever(), "member": "M1", "case": "TIP", "direction": [0, 0, 1], "q": [0, 0, -1000]},
    ),
}
