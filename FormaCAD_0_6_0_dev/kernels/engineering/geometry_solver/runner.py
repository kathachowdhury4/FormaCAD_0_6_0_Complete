"""Dispatch a client case to the right 3D solver and compare predictions with the client's measured data."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kernels.engineering.flow_core.errors import CFDError, InputDataError
from kernels.engineering.flow_core.logging_setup import get_logger

from kernels.engineering.geometry_solver.builtin_cht import ColdPlate, solve_plate
from kernels.engineering.geometry_solver.case_spec import CaseSpec, find_input
from kernels.engineering.geometry_solver.fvcase import run_fvcase, write_fvcase
from kernels.engineering.geometry_solver.qoi3d import solve_qoi
from kernels.engineering.geometry_solver.su2 import run_su2, write_su2

log = get_logger(__name__)
BUILTIN_TYPES = ("hotspot temperature",)


@dataclass
class GeometryResult:
    case_id: str
    solver: str = ""  # BUILTIN_CHT / FVCASE / SU2
    status: str = ""  # SOLVED / PREPARED / NOT_SUPPORTED / FAILED
    qoi_name: str = ""
    runs_compared: int = 0
    qoi_mape_pct: float | None = None
    qoi_bias_pct: float | None = None
    secondary_name: str = ""
    secondary_mae: float | None = None
    fvcase_status: str = ""
    su2_status: str = ""
    mesh_ok: bool = False
    case_dir: str = ""
    assumptions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _cold_plate_from_spec(spec: CaseSpec) -> tuple[ColdPlate, list[str]]:
    g, pr = spec.geometry, spec.properties
    need = (
        "Overall_Length",
        "Overall_Width",
        "Base_Thickness",
        "Fin_or_Channel_Count",
        "Channel_Gap",
        "Fin_or_Wall_Thickness",
    )
    missing = [k for k in need if k not in g]
    if missing:
        raise InputDataError(f"{spec.case_id}: cold-plate geometry incomplete", context={"missing": missing})
    k_s = pr.get("Solid_Thermal_Conductivity") or pr.get("Second_Phase_Density_or_Conductivity")
    assumptions = []
    if not isinstance(k_s, float):
        k_s = 167.0
        assumptions.append("solid conductivity not supplied: aluminium 6061 (167 W/m K) assumed")
    fin_h = 10 * g["Channel_Gap"]
    assumptions.append(f"fin height not supplied: 10 x channel gap = {fin_h * 1000:.0f} mm assumed")
    assumptions.append("component footprint not supplied: centred 40% x 60% of the plate assumed")
    fluid = str(pr.get("Working_Fluid", "")).lower()
    gas = "air" in fluid or "gas" in fluid or float(pr.get("Density", 998.0)) < 10
    cp = pr.get("Specific_Heat")
    if not isinstance(cp, float):
        cp = 1005.0 if gas else (3800.0 if "glycol" in fluid else 4180.0)
        assumptions.append(
            f"coolant specific heat not supplied: {cp:.0f} J/kg K assumed ({'air' if gas else 'liquid'})"
        )
    k_f = 0.026 if gas else 0.6
    plate = ColdPlate(
        Lx=g["Overall_Length"],
        Ly=g["Overall_Width"],
        t=g["Base_Thickness"],
        k_solid=float(k_s),
        n_channels=int(round(g["Fin_or_Channel_Count"])),
        gap=g["Channel_Gap"],
        fin_t=g["Fin_or_Wall_Thickness"],
        fin_h=fin_h,
        rho_f=float(pr.get("Density", 998.0)),
        mu_f=float(pr.get("Dynamic_Viscosity", 1e-3)),
        cp_f=cp,
        k_f=k_f,
    )
    return plate, assumptions


def _builtin_cht(spec: CaseSpec, res: GeometryResult) -> None:
    plate, res.assumptions = _cold_plate_from_spec(spec)
    pred, meas, out_pred, out_meas = [], [], [], []
    for r in spec.runs:
        Q = find_input(r, r"heat_load")
        Tin = find_input(r, r"coolant_inlet")
        lpm = find_input(r, r"coolant_flow|flow_l_per_min")
        if None in (Q, Tin, lpm):
            continue
        sol = solve_plate(plate, Q, Tin, lpm / 60000.0, n=(24, 12, 6))
        pred.append(sol["T_hot"])
        meas.append(r["_qoi"])
        t_out = next((v for k, v in r.items() if "outlet_temp" in k.lower()), None)
        if t_out is not None:
            out_pred.append(sol["T_out"])
            out_meas.append(t_out)
    if not pred:
        raise InputDataError(f"{spec.case_id}: no run has heat load, coolant inlet temperature and flow")
    p, m = np.array(pred), np.array(meas)
    res.runs_compared = len(p)
    res.qoi_mape_pct = float(np.mean(np.abs(p - m) / np.maximum(np.abs(m), 1e-9)) * 100)
    res.qoi_bias_pct = float(np.mean((p - m) / np.maximum(np.abs(m), 1e-9)) * 100)
    if out_pred:
        res.secondary_name = "Coolant outlet temperature (°C)"
        res.secondary_mae = float(np.mean(np.abs(np.array(out_pred) - np.array(out_meas))))
    res.solver, res.status = "BUILTIN_CHT", "SOLVED"
    res.notes.append("3D conjugate conduction in the plate with channel-flow cooling (built-in, verified)")
    flags = data_consistency(spec, plate)
    if flags:
        res.status = "SOLVED_DATA_INCONSISTENT"
        res.notes.extend(flags)


def data_consistency(spec: CaseSpec, plate: ColdPlate) -> list[str]:
    """Physical checks on the client's own data: first law on the coolant, and channels fitting the plate."""
    flags = []
    ratios = []
    for r in spec.runs:
        Q, Tin, lpm = find_input(r, r"heat_load"), find_input(r, r"coolant_inlet"), find_input(r, r"coolant_flow")
        t_out = next((v for k, v in r.items() if "outlet_temp" in k.lower()), None)
        if None in (Q, Tin, lpm, t_out) or t_out - Tin <= 0:
            continue
        implied = Q / (plate.rho_f * lpm / 60000.0 * plate.cp_f)
        ratios.append(implied / (t_out - Tin))
    if ratios:
        med = float(np.median(ratios))
        if not 0.7 <= med <= 1.3:
            flags.append(
                f"DATA_INCONSISTENT: first law - heat load and coolant flow imply a coolant temperature rise "
                f"{med:.3g}x the measured rise"
            )
    need = plate.n_channels * (plate.gap + plate.fin_t)
    if need > 1.05 * plate.Ly:
        flags.append(
            f"GEOMETRY_INCONSISTENT: {plate.n_channels} channels at {1000 * (plate.gap + plate.fin_t):.1f} mm "
            f"pitch need {1000 * need:.0f} mm, plate is {1000 * plate.Ly:.0f} mm wide"
        )
    return flags


def solve_case(
    spec: CaseSpec, out_dir: Path, run_external: bool = True, su2_cells: int = 16, builtin_res: int = 20
) -> GeometryResult:
    """Built-in solve when the problem type is supported; always write open-source finite-volume CFD + SU2 cases (run if installed)."""
    res = GeometryResult(spec.case_id, qoi_name=spec.qoi_name)
    case_dir = Path(out_dir) / spec.case_id
    res.case_dir = str(case_dir)
    if spec.cad is not None:
        from kernels.engineering.geometry_solver.cad import write_stl

        case_dir.mkdir(parents=True, exist_ok=True)
        write_stl(
            spec.cad, case_dir / "geometry.stl"
        )  # picked up by the open-source finite-volume CFD writer (snappyHexMeshDict)
        res.notes.append(spec.cad_note)
    try:
        of = write_fvcase(spec, case_dir / "fvcase")
        su = write_su2(spec, case_dir / "su2", su2_cells)
        res.mesh_ok = (
            of["mesh_check"]["min_block_volume"] > 0
            and of["mesh_check"]["unpatched_faces"] == 0
            and su["mesh_check"]["min_cell_volume"] > 0
            and su["mesh_check"]["unmarked_boundary_faces"] == 0
        )
        if run_external:
            res.fvcase_status = run_fvcase(case_dir / "fvcase", of["settings"]["application"])["status"]
            res.su2_status = run_su2(case_dir / "su2")["status"]
        else:
            res.fvcase_status = res.su2_status = "PREPARED"
        res.notes.append(
            f"open-source finite-volume CFD {of['settings']['application']} / {of['settings']['turbulence_model']}; "
            f"SU2 {su['settings']['KIND_TURB_MODEL']}"
        )
    except (CFDError, OSError, ValueError) as e:
        log.error("%s: external case preparation failed: %r", spec.case_id, e)
        res.fvcase_status = res.su2_status = "FAILED"
        res.notes.append(f"external case preparation failed: {e!r}")
    if any(t in spec.problem_type.lower() for t in BUILTIN_TYPES):
        try:
            _builtin_cht(spec, res)
        except (CFDError, ValueError, ZeroDivisionError) as e:
            res.solver, res.status = "BUILTIN_CHT", "FAILED"
            res.notes.append(f"built-in solve failed: {e!r}")
    elif "SOLVED" in (res.fvcase_status, res.su2_status):
        res.solver, res.status = ("FVCASE" if res.fvcase_status == "SOLVED" else "SU2"), "SOLVED"
    else:
        q = solve_qoi(spec, res=builtin_res)
        if q.status == "SOLVED":
            res.solver, res.status = "BUILTIN_3D", "SOLVED"
            res.runs_compared, res.qoi_mape_pct = len(q.predictions), q.mape_pct
            res.qoi_bias_pct = float(
                np.mean([(p - m) / max(abs(m), 1e-9) for p, m in zip(q.predictions, q.measured)]) * 100
            )
            res.assumptions = q.assumptions
            res.notes.append(
                "built-in 3D screening solve (coarse grid); open-source finite-volume CFD/SU2 cases also prepared"
            )
        else:
            res.solver = "FVCASE/SU2"
            res.status = "PREPARED" if res.mesh_ok else "FAILED"
            if q.reason:
                res.notes.append(f"built-in 3D: {q.status.lower()} ({q.reason})")
    return res
