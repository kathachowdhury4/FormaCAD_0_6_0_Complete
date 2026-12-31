"""Scripting interface: build, load, analyse and design a structure from Python.

Example::

    from kernels.structures.pro_api import Structure
    s = Structure.building([6, 6], [5], [4, 3.5], "HEB240", "ISMB350")
    s.floor_load("DL", 4.0, 4000).floor_load("DL", 7.5, 3000)
    s.combine("U1", SELF=1.5, DL=1.5)
    print(s.design_steel("IS800")["max_utilization"])
"""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path

from kernels.structures.pro_concrete import concrete_design
from kernels.structures.pro_dynamics import model_footings
from kernels.structures.pro_loads import code_combinations, floor_load, grid_building, seismic_forces, wind_forces
from kernels.structures.pro_report import design_report
from kernels.structures.pro_solver import G0, ProModel, professional_analysis
from kernels.structures.pro_staad import staad_export, staad_import
from kernels.structures.pro_steel import select_sections, steel_design


class Structure:
    """Mutable wrapper around a production model dictionary."""

    def __init__(self, name: str = "Structure", up: str = "Z", model: dict | None = None) -> None:
        self.model = (
            copy.deepcopy(model)
            if model
            else {
                "name": name,
                "units": "SI",
                "up": up,
                "nodes": [],
                "materials": [],
                "sections": [],
                "members": [],
                "cases": [],
                "combinations": [],
            }
        )

    @classmethod
    def building(cls, bays_x: list, bays_y: list, storeys: list, column: str, beam: str, **kw: object) -> "Structure":
        return cls(model=grid_building(bays_x, bays_y, storeys, column, beam, **kw)["model"])

    @classmethod
    def open(cls, path: str) -> "Structure":
        t = Path(path).read_text(encoding="utf-8", errors="replace")
        if path.lower().endswith(".std"):
            r = staad_import(t)
            s = cls(model=r["model"])
            s.unsupported = r["unsupported"]
            return s
        return cls(model=json.loads(t))

    def save(self, path: str) -> None:
        t = staad_export(self.model)["std_text"] if path.lower().endswith(".std") else json.dumps(self.model)
        Path(path).write_text(t, encoding="utf-8")

    def node(self, ident: str, x: float, y: float, z: float, support: str = "") -> "Structure":
        fix = {"": [False] * 6, "pinned": [True] * 3 + [False] * 3, "fixed": [True] * 6}[support]
        self.model["nodes"].append({"id": ident, "xyz": [float(x), float(y), float(z)], "fix": fix})
        return self

    def material(self, ident: str, E: float = 2.0e11, **kw: object) -> "Structure":
        self.model["materials"].append({"id": ident, "E": E, "nu": 0.3, "rho": 7850, "alpha": 1.2e-5, **kw})
        return self

    def section(self, ident: str, profile: str) -> "Structure":
        self.model["sections"].append({"id": ident, "profile": profile})
        return self

    def member(
        self, ident: str, i: str, j: str, section: str, material: str | None = None, **kw: object
    ) -> "Structure":
        self.model["members"].append(
            {
                "id": ident,
                "i": i,
                "j": j,
                "section": section,
                "material": material or self.model["materials"][0]["id"],
                **kw,
            }
        )
        return self

    def _case(self, name: str) -> dict:
        c = next((c for c in self.model["cases"] if c["id"] == name), None)
        if c is None:
            c = {"id": name}
            self.model["cases"].append(c)
        return c

    def self_weight(self, case: str, factor: float = 1.0) -> "Structure":
        g = [0.0, 0.0, 0.0]
        g["XYZ".index(self.model.get("up", "Z"))] = -factor * G0
        self._case(case)["gravity"] = g
        return self

    def nodal_load(self, case: str, node: str, *f: float) -> "Structure":
        self._case(case).setdefault("nodal", []).append(
            {"node": node, "f": [float(v) for v in f] + [0.0] * (6 - len(f))}
        )
        return self

    def member_load(self, case: str, member: str, qx: float, qy: float, qz: float) -> "Structure":
        self._case(case).setdefault("uniform", []).append({"member": member, "q": [float(qx), float(qy), float(qz)]})
        return self

    def floor_load(self, case: str, level: float, downward_Pa: float, one_way: str | None = None) -> "Structure":
        self.model = floor_load(
            self.model, {"case": case, "level_m": level, "pressure_Pa": -abs(downward_Pa), "one_way": one_way}
        )["model"]
        return self

    def wind(self, **data: object) -> dict:
        r = wind_forces(self.model, data)
        self.model = r.pop("model")
        return r

    def seismic(self, **data: object) -> dict:
        r = seismic_forces(self.model, data)
        self.model = r.pop("model")
        return r

    def combine(self, name: str, **factors: float) -> "Structure":
        self.model.setdefault("combinations", []).append({"id": name, "factors": factors})
        return self

    def auto_combinations(
        self, code: str, dead: list, live: list, wind: list | None = None, seismic: list | None = None
    ) -> dict:
        have = {c["id"] for c in self.model["cases"]}
        both = [q for k in seismic or [] for q in (k, k + "N") if q in have or q == k]  # both eccentricity signs
        r = code_combinations(code, dead, live, wind, list(dict.fromkeys(both)))
        self.model["combinations"] = r["combinations"]
        self.model.setdefault("design", {}).update(strength=r["strength"], service=r["service"])
        return r

    def validate(self) -> "Structure":
        ProModel(self.model)
        return self

    def analyse(self, **options: object) -> dict:
        return professional_analysis(self.model, options)

    def _with(self, **d: object) -> dict:
        return {**self.model, "design": {**self.model.get("design", {}), **d}}

    def design_steel(self, code: str = "IS800", **d: object) -> dict:
        return steel_design(self._with(code=code, **d))

    def optimise_steel(self, code: str, groups: list, **d: object) -> dict:
        r = select_sections(self._with(code=code, groups=groups, **d))
        self.model = r["model"]
        return r

    def design_concrete(self, code: str = "IS456", **d: object) -> dict:
        base = {k: v for k, v in self.model.get("design", {}).items() if k == "strength"}
        return concrete_design({**self.model, "design": {**base, "code": code, **d}})

    def footings(self, **d: object) -> dict:
        return model_footings(self.model, d)

    def report(self, path: str, kind: str = "steel", project: dict | None = None) -> int:
        r = design_report(self.model, kind, project)
        Path(path).write_bytes(base64.b64decode(r["pdf_base64"]))
        return r["pages"]
