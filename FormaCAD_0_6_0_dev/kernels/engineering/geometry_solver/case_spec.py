"""Case specification for the geometry solvers, read from the client's data workbook."""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from kernels.engineering.flow_core.errors import InputDataError

MM = 1e-3


@dataclass
class CaseSpec:
    case_id: str
    problem_type: str
    qoi_name: str
    chain: dict[str, str]
    geometry: dict[str, float] = field(default_factory=dict)  # SI units
    properties: dict[str, float | str] = field(default_factory=dict)
    inputs: list[str] = field(default_factory=list)  # operating-input column names
    runs: list[dict[str, float | None]] = field(default_factory=list)  # one dict per valid test run
    group: str = ""
    cad: object | None = None  # geometry_solver.cad.CadMesh when the client supplied CAD
    cad_note: str = ""

    def length_scale(self) -> float:
        for k in (
            "Characteristic_Length",
            "Overall_Length",
            "Length_or_Height",
            "Combustor_Length",
            "Overall_Height_or_Length",
            "Chamber_Length",
            "Overall_Height",
        ):
            if k in self.geometry:
                return float(self.geometry[k])
        for k in ("Vessel_or_Pipe_Diameter", "Body_or_Pipe_Diameter", "Combustor_Diameter", "Body_Diameter"):
            if k in self.geometry:
                return 5.0 * float(self.geometry[k])
        return 1.0

    def cross_section(self) -> tuple[float, float]:
        L = self.length_scale()
        w = self.geometry.get("Width") or self.geometry.get("Overall_Width")
        h = self.geometry.get("Height") or self.geometry.get("Base_Thickness")
        d = (
            self.geometry.get("Vessel_or_Pipe_Diameter")
            or self.geometry.get("Body_or_Pipe_Diameter")
            or self.geometry.get("Combustor_Diameter")
            or self.geometry.get("Body_Diameter")
        )
        if d:
            return float(d), float(d)
        return float(w or 0.2 * L), float(h or 0.2 * L)


def _si(value: float, unit: str) -> float:
    u = (unit or "").strip().lower()
    return value * MM if u == "mm" else value * 1e-6 if u in ("µm", "um") else value


def spec_from_workbook(
    case_id: str, folder: Path, problem_type: str, qoi_name: str, chain: dict[str, str], group: str = ""
) -> CaseSpec:
    import openpyxl
    from openpyxl.utils.exceptions import InvalidFileException

    wb_path = next(Path(folder).glob("*_Data_Workbook.xlsx"), None)
    if wb_path is None:
        raise InputDataError(f"{case_id}: data workbook missing", context={"folder": str(folder)})
    try:
        wb = openpyxl.load_workbook(wb_path, read_only=True, data_only=True)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, InvalidFileException) as e:
        raise InputDataError(f"{case_id}: workbook unreadable", context={"error": repr(e)}) from e
    spec = CaseSpec(case_id, problem_type, qoi_name, dict(chain), group=group)
    if "Geometry" in wb.sheetnames:
        for r in list(wb["Geometry"].iter_rows(values_only=True))[1:]:
            if r and r[0] and isinstance(r[1], (int, float)):
                spec.geometry[str(r[0])] = _si(float(r[1]), str(r[2] or ""))
    if "Material_Fluid_Props" in wb.sheetnames:
        for r in list(wb["Material_Fluid_Props"].iter_rows(values_only=True))[1:]:
            if r and r[0] and r[1] not in (None, "-", ""):
                spec.properties[str(r[0])] = r[1] if not isinstance(r[1], (int, float)) else float(r[1])
    _attach_cad(spec, Path(folder))
    rows = list(wb["Test_Matrix_Results"].iter_rows(values_only=True))
    head = [str(h) for h in rows[0]]
    spec.inputs = head[2:6]
    for r in rows[1:]:
        remark = str(r[-1] or "").lower()
        if r[6] is None or "suspect" in remark or "not recorded" in remark:
            continue
        try:
            run = {h: float(v) for h, v in zip(head[2:9], r[2:9]) if v is not None}
        except (TypeError, ValueError):
            continue
        run["_qoi"] = float(r[6])
        spec.runs.append(run)
    return spec


def _attach_cad(spec: CaseSpec, folder: Path) -> None:
    """Load the first CAD file in the case folder (STL, OBJ, DXF or DWG); problems are recorded, not fatal."""
    from kernels.engineering.geometry_solver.cad import CAD_SUFFIXES, load_cad, mesh_report

    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in CAD_SUFFIXES)
    if not files:
        return
    try:
        spec.cad = load_cad(files[0])
        rep = mesh_report(spec.cad)
        spec.cad_note = (
            f"CAD {files[0].name}: {rep['triangles']} triangles, "
            f"{'watertight' if rep['watertight'] else str(rep['open_edges']) + ' open edges'}"
        )
    except InputDataError as e:
        spec.cad_note = f"CAD {files[0].name} not usable: {e}"


def find_input(run: dict, *patterns: str) -> float | None:
    """First operating input whose column name matches one of the regex patterns."""
    for k, v in run.items():
        if k.startswith("_"):
            continue
        if any(re.search(p, k, re.I) for p in patterns):
            return float(v)
    return None
