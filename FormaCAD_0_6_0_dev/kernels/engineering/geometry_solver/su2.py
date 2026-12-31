"""SU2 configuration + native mesh writer and runner (incompressible RANS, structured hex mesh with body cut-out)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from kernels.engineering.flow_core.errors import SolverError

from kernels.engineering.geometry_solver.case_spec import CaseSpec
from kernels.engineering.geometry_solver.mapping import su2_settings
from kernels.engineering.geometry_solver.fvcase import is_external, operating_point

QUAD = {
    "xmin": (0, 3, 7, 4),
    "xmax": (1, 2, 6, 5),
    "ymin": (0, 1, 5, 4),
    "ymax": (3, 2, 6, 7),
    "zmin": (0, 1, 2, 3),
    "zmax": (4, 5, 6, 7),
}


def su2_mesh(spec: CaseSpec, n: int = 16) -> tuple[np.ndarray, np.ndarray, dict[str, list[tuple]]]:
    L = spec.length_scale()
    W, H = spec.cross_section()
    if is_external(spec):
        x = np.linspace(-5 * L, 15 * L, 2 * n + 1)
        y = np.linspace(-5 * max(W, L), 5 * max(W, L), n + 1)
        z = np.linspace(-5 * max(H, L), 5 * max(H, L), n + 1)
    else:
        x, y, z = np.linspace(0, L, 2 * n + 1), np.linspace(0, W, n // 2 + 1), np.linspace(0, H, n // 2 + 1)
    nx, ny, nz = len(x), len(y), len(z)
    pts = np.array([[x[i], y[j], z[k]] for k in range(nz) for j in range(ny) for i in range(nx)])
    pid = lambda i, j, k: i + nx * (j + ny * k)  # noqa: E731
    keep = np.ones((nx - 1, ny - 1, nz - 1), bool)
    if is_external(spec):
        xc, yc, zc = (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2, (z[:-1] + z[1:]) / 2
        body = (
            (xc[:, None, None] > 0)
            & (xc[:, None, None] < L)
            & (np.abs(yc[None, :, None]) < max(W / 2, y[1] - y[0]))
            & (np.abs(zc[None, None, :]) < max(H / 2, z[1] - z[0]))
        )
        keep &= ~body
    cells = []
    for k in range(nz - 1):
        for j in range(ny - 1):
            for i in range(nx - 1):
                if keep[i, j, k]:
                    cells.append(
                        (
                            pid(i, j, k),
                            pid(i + 1, j, k),
                            pid(i + 1, j + 1, k),
                            pid(i, j + 1, k),
                            pid(i, j, k + 1),
                            pid(i + 1, j, k + 1),
                            pid(i + 1, j + 1, k + 1),
                            pid(i, j + 1, k + 1),
                        )
                    )
    cells = np.array(cells)
    count: dict[tuple, list] = {}
    for c in cells:
        for q in QUAD.values():
            f = tuple(int(c[v]) for v in q)
            count.setdefault(tuple(sorted(f)), []).append(f)
    markers: dict[str, list[tuple]] = {"inlet": [], "outlet": [], "wall": [], "farfield": []}
    for fl in count.values():
        if len(fl) != 1:
            continue
        f = fl[0]
        c = pts[list(f)].mean(0)
        if abs(c[0] - x[0]) < 1e-12:
            markers["inlet"].append(f)
        elif abs(c[0] - x[-1]) < 1e-12:
            markers["outlet"].append(f)
        elif is_external(spec) and not (
            min(abs(c[1] - y[0]), abs(c[1] - y[-1]), abs(c[2] - z[0]), abs(c[2] - z[-1])) < 1e-12
        ):
            markers["wall"].append(f)
        elif is_external(spec):
            markers["farfield"].append(f)
        else:
            markers["wall"].append(f)
    return pts, cells, {k: v for k, v in markers.items() if v}


def mesh_check(pts: np.ndarray, cells: np.ndarray, markers: dict) -> dict[str, float]:
    from kernels.engineering.geometry_solver.fvcase import hex_volume

    vols = [hex_volume(pts[c]) for c in cells[:: max(1, len(cells) // 2000)]]
    count: dict[tuple, int] = {}
    for c in cells:
        for q in QUAD.values():
            key = tuple(sorted(int(c[v]) for v in q))
            count[key] = count.get(key, 0) + 1
    boundary = {k for k, v in count.items() if v == 1}
    marked = {tuple(sorted(f)) for fl in markers.values() for f in fl}
    return {
        "min_cell_volume": float(min(vols)),
        "unmarked_boundary_faces": float(len(boundary - marked)),
        "cells": float(len(cells)),
    }


def write_su2(spec: CaseSpec, out_dir: Path, n: int = 16) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pts, cells, markers = su2_mesh(spec, n)
    with (out / "mesh.su2").open("w") as f:
        f.write(f"NDIME= 3\nNELEM= {len(cells)}\n")
        for e, c in enumerate(cells):
            f.write("12 " + " ".join(map(str, c)) + f" {e}\n")
        f.write(f"NPOIN= {len(pts)}\n")
        for p_, (a, b, c) in enumerate(pts):
            f.write(f"{a:.8g} {b:.8g} {c:.8g} {p_}\n")
        f.write(f"NMARK= {len(markers)}\n")
        for name, fl in markers.items():
            f.write(f"MARKER_TAG= {name}\nMARKER_ELEMS= {len(fl)}\n")
            for q in fl:
                f.write("9 " + " ".join(map(str, q)) + "\n")
    s = su2_settings(spec.chain)
    op = operating_point(spec)
    rho = spec.properties.get("Density", 1.2)
    mu = spec.properties.get("Dynamic_Viscosity", 1.8e-5)
    lines = {
        "SOLVER": "INC_RANS",
        "KIND_TURB_MODEL": s["KIND_TURB_MODEL"],
        "SA_OPTIONS": s["SA_OPTIONS"],
        "HYBRID_RANSLES": s["HYBRID_RANSLES"],
        "INC_DENSITY_INIT": rho if isinstance(rho, float) else 1.2,
        "INC_VELOCITY_INIT": f"( {op['U']:g}, 0.0, 0.0 )",
        "VISCOSITY_MODEL": "CONSTANT_VISCOSITY",
        "MU_CONSTANT": mu if isinstance(mu, float) else 1.8e-5,
        "FREESTREAM_TURBULENCEINTENSITY": op["I"],
        "MESH_FILENAME": "mesh.su2",
        "MESH_FORMAT": "SU2",
        "MARKER_HEATFLUX": "( wall, 0.0 )" if "wall" in markers else "NONE",
        "INC_INLET_TYPE": "VELOCITY_INLET",
        "MARKER_INLET": f"( inlet, 300.0, {op['U']:g}, 1.0, 0.0, 0.0 )",
        "INC_OUTLET_TYPE": "PRESSURE_OUTLET",
        "MARKER_OUTLET": "( outlet, 0.0 )",
        "MARKER_FAR": "( farfield )" if "farfield" in markers else "NONE",
        "MARKER_MONITORING": "( wall )" if "wall" in markers else "NONE",
        "CONV_NUM_METHOD_FLOW": s["CONV_NUM_METHOD_FLOW"],
        "MUSCL_FLOW": "YES",
        "NUM_METHOD_GRAD": s["NUM_METHOD_GRAD"],
        "LINEAR_SOLVER": s["LINEAR_SOLVER"],
        "LINEAR_SOLVER_PREC": "ILU",
        "TIME_MARCHING": s["TIME_MARCHING"],
        "ITER": 3000,
        "CONV_RESIDUAL_MINVAL": -8,
        "OUTPUT_FILES": "( RESTART, PARAVIEW, SURFACE_CSV )",
        "REF_LENGTH": spec.length_scale(),
        "REF_AREA": float(np.prod(spec.cross_section())),
    }
    (out / "case.cfg").write_text(
        f"% Generated for {spec.case_id} ({spec.problem_type}); {s['note']}\n"
        + "\n".join(f"{k}= {v}" for k, v in lines.items())
        + "\n"
    )
    return {"settings": s, "mesh_check": mesh_check(pts, cells, markers)}


def run_su2(case_dir: Path, timeout_s: int = 3600) -> dict:
    if not shutil.which("SU2_CFD"):
        return {"status": "PREPARED", "reason": "SU2 not installed on this machine; run SU2_CFD case.cfg where it is"}
    try:
        subprocess.run(["SU2_CFD", "case.cfg"], cwd=case_dir, check=True, capture_output=True, timeout=timeout_s)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        raise SolverError(f"SU2 run failed in {case_dir}", context={"error": repr(e)}) from e
    hist = Path(case_dir) / "history.csv"
    return {"status": "SOLVED" if hist.exists() else "RUN_NO_OUTPUT", "file": str(hist)}
