"""Executable benchmarks with mathematical reference and external comparison gates.

Reference state propagation is independent of Newmark and return mapping;
external reference authenticity is deliberately not inferred from a digest.
"""

from __future__ import annotations

from typing import Any
import math

import numpy as np
from scipy.linalg import expm

from kernels.structures import __version__
from kernels.structures.engine import plain
from kernels.structures.link_dynamics import link_history
from kernels.structures.qualification_campaign import analytical_qualification_suite
from kernels.structures.schema import index_hash, num, obj, require, string


def exact_two_mass(dt: float, ag: list[float]) -> np.ndarray:
    """Two unit masses, two unit springs; exact response to linear-in-time forcing."""
    # Equations independently derived: x1'' = -2*x1+x2-ag;
    # x2'' = x1-x2-ag. Augmented states include ag and its slope.
    A = np.array(
        [
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [-2, 1, 0, 0, -1, 0],
            [1, -1, 0, 0, -1, 0],
            [0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=float,
    )
    transition = expm(dt * A)
    z = np.zeros(6)
    out = [z[:2].copy()]
    for p, q in zip(ag, ag[1:], strict=False):
        z[4:] = [p, (q - p) / dt]
        z = transition @ z
        out.append(z[:2].copy())
    return np.array(out)


def benchmark_campaign() -> dict[str, Any]:
    """A repeatable local campaign, never a commercial certification."""
    rows = []

    def check(name: str, measured: float, target: float, tolerance: float, reference: str) -> None:
        error = abs(measured - target)
        rows.append(
            {
                "id": name,
                "actual": measured,
                "reference": target,
                "absolute_error": error,
                "absolute_tolerance": tolerance,
                "passed": error <= tolerance,
                "reference_method": reference,
            }
        )

    base = analytical_qualification_suite()
    rows.append(
        {
            "id": "STATIC_CLOSED_FORM",
            "passed": base["all_specimens_within_tolerance"],
            "reference_method": "Eight analytical static categories",
            "detail": base,
        }
    )
    dt = 0.005
    t = np.arange(401) * dt
    # Constant excitation: 1kg mass, 4N/m spring, exact u=(cos(2t)-1)/4.
    r = link_history([1], [{"i": -1, "j": 0, "stiffness": 4}], [1.0] * len(t), dt)
    actual = np.array([row["displacement_m"][0] for row in r["history"]])
    check(
        "SDOF_STEP",
        float(np.max(abs(actual - (np.cos(2 * t) - 1) / 4))),
        0,
        2e-5,
        "Closed-form constant base acceleration response",
    )
    ag = np.sin(3 * t).tolist()
    links = [{"i": -1, "j": 0, "stiffness": 1}, {"i": 0, "j": 1, "stiffness": 1}]
    result = link_history([1, 1], links, ag, dt)
    x = np.array([row["displacement_m"] for row in result["history"]])
    check(
        "MDOF_BASE_EXCITATION",
        float(np.max(abs(x - exact_two_mass(dt, ag)))),
        0,
        2e-5,
        "Independent augmented state-space matrix exponential; linear interpolated forcing",
    )
    # Modal frequencies from roots of lambda² - 3 lambda + 1.
    from kernels.structures.link_dynamics import parse_network

    net = parse_network([1, 1], links)
    values = np.linalg.eigvalsh(net.incidence.T @ (net.stiffness[:, None] * net.incidence))
    for i, target in enumerate(((3 - math.sqrt(5)) / 2, (3 + math.sqrt(5)) / 2)):
        check(
            f"TWO_MASS_EIGEN_{i + 1}",
            float(values[i]),
            target,
            1e-12,
            "Analytical roots of characteristic polynomial",
        )
    # Energy conservation in unforced oscillator after smooth excitation ceases.
    ag = [math.sin(math.pi * j / 100) if j <= 100 else 0.0 for j in range(401)]
    r = link_history([1], [{"i": -1, "j": 0, "stiffness": 4}], ag, dt)
    energy = [row["kinetic_energy_J"] + row["stored_energy_J"] for row in r["history"][100:]]
    check(
        "FREE_VIBRATION_ENERGY",
        max(energy) - min(energy),
        0,
        1e-10,
        "Conservation of mechanical energy after excitation ends",
    )
    # Nonlinear comparison uses refinement, not an independent commercial solution.
    plastic = [{"i": -1, "j": 0, "stiffness": 10, "yield_force": 0.1, "hardening": 1}]
    coarse_t = np.arange(401) * 0.01
    fine_t = np.arange(1601) * 0.0025
    p = link_history([1], plastic, np.sin(4 * coarse_t).tolist(), 0.01)
    q = link_history([1], plastic, np.sin(4 * fine_t).tolist(), 0.0025)
    check(
        "NONLINEAR_TIMESTEP_REFINEMENT",
        p["peak_displacement_m"][0],
        q["peak_displacement_m"][0],
        0.003,
        "Finer same-method computation; convergence evidence only",
    )
    check("NONLINEAR_EQUILIBRIUM", p["max_equilibrium_residual"], 0, 1e-9, "Normalized dynamic force balance")
    rows.append(
        {
            "id": "CYCLIC_PLASTIC_DISSIPATION",
            "passed": p["plastic_dissipation_J"] > 0,
            "actual_J": p["plastic_dissipation_J"],
            "reference_method": "Nonnegative dissipation and yielding",
        }
    )
    # Native 3D frame modal and eigen-buckling comparisons.
    from kernels.structures.engine import solve_model
    from kernels.structures.examples import cantilever, column, node, beam, model
    from kernels.structures.geometry import refine_member
    from kernels.structures.advanced_dynamics import spectrum
    from kernels.structures.corotational import element_response

    col = column()
    buckling = solve_model(col, buckling_case="COMPRESSION")["buckling"]["factors"][0]["factor"] * 20000
    expected = (
        math.pi**2 * col["materials"][0]["E"] * min(col["sections"][0]["Iy"], col["sections"][0]["Iz"]) / (4 * 3**2)
    )
    check("FRAME_EULER_BUCKLING", buckling, expected, 2e-5 * expected, "Fixed-free Euler column closed form")
    cant = refine_member(cantilever(), "M1", 8)["model"]
    modal = solve_model(cant, modal_count=2)["modal"]["modes"][0]["frequency_hz"]
    a, section = cant["materials"][0], cant["sections"][0]
    expected = (
        1.875104068711961**2
        / (2 * math.pi * 4**2)
        * math.sqrt(a["E"] * min(section["Iy"], section["Iz"]) / (a["rho"] * section["A"]))
    )
    check(
        "FRAME_FUNDAMENTAL_MODE",
        modal,
        expected,
        2e-5 * expected,
        "Euler–Bernoulli cantilever first frequency",
    )

    fixed = [True] * 6
    axial = [False, True, True, True, True, True]
    chain = model(
        "Two-mass axial benchmark",
        [node("A", 0, 0, 0, fixed), node("B", 4, 0, 0, axial, 100), node("C", 8, 0, 0, axial, 100)],
        [beam("AB", "A", "B"), beam("BC", "B", "C")],
        [{"id": "ZERO", "nodal": []}],
    )
    chain["materials"][0]["rho"] = 0
    stiffness = chain["materials"][0]["E"] * chain["sections"][0]["A"] / 4
    lambdas = np.array([(3 - math.sqrt(5)) / 2, (3 + math.sqrt(5)) / 2])
    omega = np.sqrt(lambdas * stiffness / 100)
    phi = np.array([[1, 1], [2 - lambdas[0], 2 - lambdas[1]]])
    phi /= np.linalg.norm(phi, axis=0)
    amplitudes = phi[1, :] * np.sum(phi, axis=0) * 2 / omega**2
    z = 0.05
    ratio = omega[1] / omega[0]
    rho = 8 * z * z * (1 + ratio) * ratio**1.5 / ((1 - ratio**2) ** 2 + 4 * z * z * ratio * (1 + ratio) ** 2)
    for method, target in (
        ("SRSS", np.linalg.norm(amplitudes)),
        ("CQC", math.sqrt(amplitudes @ amplitudes + 2 * rho * amplitudes[0] * amplitudes[1])),
    ):
        spec = spectrum(chain, [1, 0, 0], [0, 10], [2, 2], 2, z, method)
        measured = spec["nodes"][2]["component_amplitude"][0]
        check(
            "AXIAL_SPECTRUM_" + method,
            measured,
            float(target),
            1e-10,
            "Independent two-mass analytic eigenvectors and modal combination",
        )

    # Rigid-body finite rotation must induce no strain or internal force.
    theta = 0.7
    points = np.array([[0.0, 0.0], [2.0, 0.0]])
    rigid = np.array([0, 0, theta, 2 * (math.cos(theta) - 1), 2 * math.sin(theta), theta])
    force, _, _, _, energy = element_response(points, rigid, 1e6, 1e4)
    check(
        "COROTATIONAL_RIGID_ROTATION",
        float(np.linalg.norm(force)),
        0,
        1e-8,
        "Objectivity: strain-free finite rigid rotation",
    )
    check("COROTATIONAL_RIGID_ENERGY", float(energy), 0, 1e-12, "Zero elastic strain energy for rigid motion")
    out = {
        "version": __version__,
        "checks": rows,
        "all_passed": all(row["passed"] for row in rows),
        "external_commercial_solver_executed": False,
        "independent_industrial_qualification": False,
    }
    return {**out, "sha256": index_hash(out)}


def external_link_comparison(
    specification: dict[str, Any],
    reference: dict[str, Any],
    relative_tolerance: float = 0.001,
    absolute_tolerance_m: float = 1e-6,
) -> dict[str, Any]:
    """Compare supplied commercial/reference time series, fail closed on mismatches."""
    allowed = ("masses", "links", "acceleration", "dt", "alpha", "beta", "max_iterations", "tolerance")
    obj(specification, allowed, allowed[:4], "link solver input")
    obj(
        reference,
        ("provider", "solver_version", "run_id", "input_sha256", "time_s", "displacement_m"),
        ("provider", "solver_version", "run_id", "input_sha256", "time_s", "displacement_m"),
        "reference",
    )
    for key in ("provider", "solver_version", "run_id"):
        string(reference[key], key, 300)
    rt = num(relative_tolerance, "relative tolerance", 0, 1)
    at = num(absolute_tolerance_m, "absolute tolerance m", 0, 1)
    result = link_history(**specification)
    require(reference["input_sha256"] == result["input_sha256"], "Reference input digest mismatch")
    actual = np.array([r["displacement_m"] for r in result["history"]])
    times = np.array([r["time_s"] for r in result["history"]])
    ref_times = reference["time_s"]
    data = reference["displacement_m"]
    require(isinstance(ref_times, list) and len(ref_times) == len(times), "Reference time count mismatch")
    require(isinstance(data, list) and len(data) == len(times), "Reference sample count mismatch")
    expect = []
    for i, (time, row) in enumerate(zip(ref_times, data, strict=True)):
        require(abs(num(time, "reference time", 0, 1e8) - times[i]) <= 1e-9, "Reference time mismatch")
        require(isinstance(row, list) and len(row) == actual.shape[1], "Reference DOF mismatch")
        expect.append([num(value, "reference displacement m", -1e8, 1e8) for value in row])
    expect_array = np.array(expect)
    error = abs(actual - expect_array)
    allowed_error = at + rt * abs(expect_array)
    return plain(
        {
            "reference_provider": reference["provider"],
            "reference_solver_version": reference["solver_version"],
            "reference_run_id": reference["run_id"],
            "reference_sha256": index_hash(reference),
            "input_sha256": result["input_sha256"],
            "samples_compared": actual.size,
            "all_within_tolerance": bool(np.all(error <= allowed_error)),
            "max_absolute_error_per_dof_m": np.max(error, axis=0),
            "mismatch_count": int(np.count_nonzero(error > allowed_error)),
            "independent_provenance_verified": False,
            "industrial_qualification": False,
        }
    )
