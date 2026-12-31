"""Bounded host API for the bundled flow solvers.
No user-supplied module names, Python, paths, environment or timeout.
"""

import typing as _sl_typing

from pathlib import Path
from kernels.structures.schema import require, num, integer, vector
from kernels.structures.platform_runtime import PlatformError
from kernels.structures.process_adapter import ProcessAdapter

_WORKER = Path(__file__).with_name("flow_worker.py")
_adapter = ProcessAdapter(_WORKER)


def _call(route: "_sl_typing.Any", **params: "_sl_typing.Any") -> "_sl_typing.Any":
    try:
        response = _adapter.run({"route": route, "params": params})
    except PlatformError as exc:
        return {
            "status": "blocked_" + exc.code,
            "route": route,
            "executed": False,
            "adoption_allowed": False,
            "error": str(exc),
            "retryable": exc.retryable,
        }
    if not response["ok"]:
        return {
            "status": "blocked_solver_error",
            "executed": False,
            "adoption_allowed": False,
            "route": route,
            "error": response["error"],
        }
    return response["result"]


def flow_cavity(n: "int" = 16, Re: "float | int" = 100, duration: "float | int" = 0.5) -> "_sl_typing.Any":
    integer(n, "n", 8, 80)
    num(Re, "Re", 1, 1000)
    num(duration, "duration", 0.001, 20)
    return _call("cavity", n=n, Re=Re, duration=duration)


def flow_channel3d(
    n: "_sl_typing.Any",
    lengths: "_sl_typing.Any",
    nu: "float | int",
    force: "float | int",
    duration: "float | int",
) -> "_sl_typing.Any":
    vector(lengths, 3, "lengths", 0.01, 100)
    require(isinstance(n, list) and len(n) == 3, "Grid dimensions")
    [integer(v, "grid", 4, 40) for v in n]
    require(n[0] * n[1] * n[2] <= 16000, "Cell budget")
    num(nu, "nu", 1e-5, 10)
    num(force, "force", -100, 100)
    num(duration, "duration", 0.0001, 10)
    return _call("channel3d", n=n, lengths=lengths, nu=nu, force=force, duration=duration)


def flow_compressible(
    cells: "int" = 50, axis: "int" = 0, flux: "str" = "hllc", duration: "float | int" = 0.1
) -> "_sl_typing.Any":
    integer(cells, "cells", 20, 500)
    integer(axis, "axis", 0, 2)
    require(flux in ("roe", "hllc", "ausm+"), "Flux family")
    num(duration, "duration", 0.001, 0.2)
    return _call("shock", cells=cells, axis=axis, flux=flux, duration=duration)


def flow_turbulence(
    model: "str" = "sst", Re_tau: "float | int" = 180, cells: "int" = 61, iterations: "int" = 2000
) -> "_sl_typing.Any":
    require(model in ("sst", "ke", "kw"), "Turbulence closure")
    num(Re_tau, "Re_tau", 100, 2000)
    integer(cells, "cells", 30, 200)
    integer(iterations, "iterations", 100, 20000)
    return _call("turbulence", model=model, Re_tau=Re_tau, cells=cells, iterations=iterations)


def flow_nonnewtonian(
    radius: "float | int" = 1.0,
    gradient: "float | int" = 1.0,
    K: "float | int" = 1.0,
    index: "float | int" = 0.7,
    cells: "int" = 100,
) -> "_sl_typing.Any":
    num(radius, "radius", 0.001, 10)
    num(gradient, "gradient", 0.001, 1e5)
    num(K, "K", 0.001, 1e4)
    num(index, "index", 0.3, 1.5)
    integer(cells, "cells", 20, 500)
    return _call("nonnewtonian", radius=radius, gradient=gradient, K=K, index=index, cells=cells)


def flow_cht(h_ratio: "float | int" = 1.0, fluid_velocity: "float | int" = 0.1) -> "_sl_typing.Any":
    num(h_ratio, "ratio", 0.1, 10)
    num(fluid_velocity, "fluid velocity", 0, 2)
    return _call("cht", h_ratio=h_ratio, fluid_velocity=fluid_velocity)


def flow_partitioned_cht(execute: "bool" = False) -> "_sl_typing.Any":
    require(type(execute) is bool, "Explicit execution option")
    if not execute:
        return {
            "status": "ready_for_explicit_execution",
            "executed": False,
            "scope": "Native longer-running CFD partitioned fluid-solid CHT",
        }
    return _call("partitioned_cht")


def flow_native_fsi(
    velocity: "float | int" = 0.1,
    nu: "float | int" = 0.05,
    EI: "float | int" = 10.0,
    method: "str" = "aitken",
) -> "_sl_typing.Any":
    num(velocity, "velocity", 0.01, 2)
    num(nu, "nu", 0.01, 1)
    num(EI, "EI", 0.1, 1e5)
    require(method in ("aitken", "fixed", "iqn-ils"), "Coupling method")
    return _call("native_fsi", velocity=velocity, nu=nu, EI=EI, method=method)


def flow_multiphase(
    height: "float | int" = 0.05715, cells: "int" = 8, duration: "float | int" = 0.6
) -> "_sl_typing.Any":
    num(height, "height", 0.01, 1)
    integer(cells, "cells", 6, 24)
    num(duration, "nondimensional duration", 0.42, 1)
    return _call("multiphase", height=height, cells=cells, duration=duration)


def coupled_structure_flow(
    velocity: "float | int" = 0.1,
    nu: "float | int" = 0.05,
    density: "float | int" = 1.0,
    width: "float | int" = 0.1,
    thickness: "float | int" = 0.02,
    E: "float | int" = 2e8,
) -> "_sl_typing.Any":
    num(velocity, "velocity", 0.01, 1)
    num(nu, "nu", 0.02, 1)
    num(density, "density", 0.1, 1000)
    num(width, "width", 0.01, 0.5)
    num(thickness, "thickness", 0.002, 0.1)
    num(E, "E", 1e6, 2e11)
    return _call(
        "structural_feedback",
        velocity=velocity,
        nu=nu,
        density=density,
        width=width,
        thickness=thickness,
        E=E,
    )


def load_combination_screen(family: "_sl_typing.Any", effects: "_sl_typing.Any") -> "_sl_typing.Any":
    require(family in ("IS456", "EN1990", "ASCE7"), "Source combination family")
    require(isinstance(effects, dict) and effects and set(effects) <= set("DLWE"), "Effects D,L,W,E")
    for k, v in effects.items():
        num(v, k, -1e15, 1e15)
    return _call("code_combos", family=family, effects=effects)


def column_interaction_screen(
    b_mm: "float | int",
    D_mm: "float | int",
    fck_MPa: "float | int",
    fy_MPa: "float | int",
    bars: "_sl_typing.Any",
    family: "str" = "IS456",
    samples: "int" = 100,
) -> "_sl_typing.Any":
    b = num(b_mm, "width", 50, 5000)
    D = num(D_mm, "depth", 50, 5000)
    num(fck_MPa, "fck", 10, 100)
    num(fy_MPa, "fy", 200, 1000)
    require(family in ("IS456", "ACI318", "EC2"), "Source stress block family")
    integer(samples, "samples", 20, 400)
    require(isinstance(bars, list) and 2 <= len(bars) <= 100, "Bar groups")
    for row in bars:
        vector(row, 2, "bar group", 0.001, b * D)
        require(row[1] < D, "Bar depth")
    require(sum(row[0] for row in bars) < 0.08 * b * D, "Steel area scope")
    return _call(
        "column_pm",
        b_mm=b_mm,
        D_mm=D_mm,
        fck_MPa=fck_MPa,
        fy_MPa=fy_MPa,
        bars=bars,
        family=family,
        samples=samples,
    )
