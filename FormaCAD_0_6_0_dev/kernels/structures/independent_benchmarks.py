"""Cross-checks against independently developed solvers.

Decks are written in the Abaqus/CalculiX keyword language and in OpenSeesPy.
CalculiX and OpenSees are executed when installed. Commercial codes are never
invoked or imitated: their decks are exported, and results the licensed user
obtains are imported and compared with an audit hash.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from kernels.structures.coupled_solver import coupled_static
from kernels.structures.engine import plain
from kernels.structures.schema import items, num, obj, require

# Published targets: Sze, Liu and Lo (2004), Finite Elem. Anal. Des. 40, 1551-1569; curved beam as
# tabulated by several authors after Bathe and Bolourchi (1979), IJNME 14, 961-986.
SHELL_REFERENCE = {"u": -3.286, "w": 6.698}
BEND_REFERENCE = [47.23, 15.79, 53.37]


def block_mesh(nx: int, ny: int, nz: int, size: tuple) -> tuple:
    """Six-tetrahedra-per-cell block with outward-consistent ordering."""
    import itertools

    nodes = [
        [size[0] * i / nx, size[1] * j / ny, size[2] * k / nz]
        for i in range(nx + 1)
        for j in range(ny + 1)
        for k in range(nz + 1)
    ]
    tets = []
    for i, j, k in itertools.product(range(nx), range(ny), range(nz)):
        for pm in itertools.permutations(range(3)):
            p = [i, j, k]
            c = [tuple(p)]
            for a in pm:
                p[a] += 1
                c.append(tuple(p))
            if np.linalg.det(np.eye(3)[list(pm)]) < 0:
                c[1], c[2] = c[2], c[1]
            tets.append([(q[0] * (ny + 1) + q[1]) * (nz + 1) + q[2] for q in c])
    return np.array(nodes, float), np.array(tets)


def _solid_case(plastic: bool) -> dict:
    """Large rotation at small strain (elastic) or 5 percent stretch (plastic).

    The elastic laws of the codes only coincide at small strain, so the elastic
    comparison isolates geometric nonlinearity instead of mixing materials.
    """
    if plastic:
        X, T = block_mesh(4, 2, 2, (2.0, 1.0, 1.0))
        X = X + 0.04 * np.sin(3.1 * X[:, [1, 2, 0]] + 0.4) * ((X[:, :1] > 0) & (X[:, :1] < 2))
        return {
            "X": X,
            "T": T,
            "L": 2.0,
            "u": [0.1, 0.05, 0.0],
            "mat": {"E": 210e3, "nu": 0.3, "yield_stress": 250.0, "hardening": 1000.0},
        }
    X, T = block_mesh(40, 1, 1, (100.0, 1.0, 1.0))
    return {"X": X, "T": T, "L": 100.0, "u": [-12.0, 40.0, 0.0], "mat": {"E": 210e3, "nu": 0.3}}


def _solid_project(c: dict) -> dict:
    nd = []
    for i, x in enumerate(c["X"]):
        r = {"id": f"N{i + 1}", "xyz": x.tolist()}
        if x[0] in (0.0, c["L"]):
            r["fix"] = [True] * 3
            r["prescribed"] = c["u"] if x[0] == c["L"] else [0.0] * 3
        nd.append(r)
    return {
        "nodes": nd,
        "materials": [{"id": "M", **c["mat"]}],
        "solid_pressure": "element",
        "solids": [
            {"id": f"E{i + 1}", "nodes": [f"N{k + 1}" for k in e], "material": "M"} for i, e in enumerate(c["T"])
        ],
    }


def solid_deck(c: dict, steps: int) -> str:
    """Abaqus-dialect input for the same C3D4 mesh and material."""
    out = ["*NODE, NSET=NALL"]
    out += [f"{i + 1}, " + ", ".join(f"{v:.12g}" for v in x) for i, x in enumerate(c["X"])]
    out.append("*ELEMENT, TYPE=C3D4, ELSET=EALL")
    out += [f"{i + 1}, " + ", ".join(str(k + 1) for k in e) for i, e in enumerate(c["T"])]
    for name, val in (("LEFT", 0.0), ("RIGHT", c["L"])):
        out.append(f"*NSET, NSET={name}")
        out += [f"{i + 1}," for i, x in enumerate(c["X"]) if x[0] == val]
    out.append("*MATERIAL, NAME=M")
    out += ["*ELASTIC", f"{c['mat']['E']}, {c['mat']['nu']}"]
    if "yield_stress" in c["mat"]:
        sy, h = c["mat"]["yield_stress"], c["mat"]["hardening"]
        out += ["*PLASTIC", f"{sy}, 0.", f"{sy + 5 * h}, 5."]
    out += [
        "*SOLID SECTION, ELSET=EALL, MATERIAL=M",
        "*STEP, NLGEOM, INC=2000",
        "*STATIC, DIRECT",
        f"{1 / steps:.6g}, 1.",
        "*BOUNDARY",
        "LEFT, 1, 3, 0.",
    ]
    out += [f"RIGHT, {k + 1}, {k + 1}, {v}" for k, v in enumerate(c["u"])]
    out += [
        "*NODE PRINT, NSET=NALL, FREQUENCY=100000",
        "U",
        "*NODE PRINT, NSET=RIGHT, FREQUENCY=100000",
        "RF",
        "*END STEP",
    ]
    return "\n".join(out) + "\n"


def _read_dat(text: str) -> tuple:
    """Last displacement and reaction tables in a CalculiX .dat file."""
    tables: dict = {}
    name = None
    for line in text.splitlines():
        if "displacements" in line:
            name, tables["U"] = "U", {}
        elif "forces" in line:
            name, tables["RF"] = "RF", {}
        elif name and (m := re.findall(r"[-+]?\d\.\d+E[-+]\d+", line)) and len(m) == 3:
            tables[name][int(line.split()[0])] = [float(v) for v in m]
    require("U" in tables and "RF" in tables, "CalculiX output is incomplete")
    return tables["U"], tables["RF"]


def run_calculix(deck: str, timeout: int = 150) -> tuple:
    """Execute ccx on one deck; returns displacement and reaction tables."""
    exe = shutil.which("ccx")
    require(exe is not None, "CalculiX (ccx) is not installed")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "job.inp").write_text(deck, encoding="ascii")
        done = subprocess.run([exe, "job"], cwd=tmp, capture_output=True, text=True, timeout=timeout, check=False)
        f = Path(tmp) / "job.dat"
        require(f.is_file() and "*ERROR" not in done.stdout, "CalculiX failed: " + done.stdout[-300:])
        return _read_dat(f.read_text())


def _version(exe: str) -> str:
    done = subprocess.run([exe, "-v"], capture_output=True, text=True, timeout=20, check=False)
    return " ".join(done.stdout.split()).replace("This is Version", "").strip() or "unknown"


BEAM_SCRIPT = r"""
import json, sys, math
import openseespy.opensees as ops
p = json.load(open(sys.argv[1]))
ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6)
for i, x in enumerate(p["x"]): ops.node(i + 1, *x)
ops.fix(1, 1, 1, 1, 1, 1, 1)
ops.geomTransf("Corotational", 1, *p["vec"])
s = p["s"]
n = len(p["x"])
for i in range(n - 1):
    ops.element("elasticBeamColumn", i + 1, i + 1, i + 2, s["A"], p["E"], p["G"], s["J"], s["Iy"], s["Iz"], 1)
ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1); ops.load(n, *p["load"])
ops.constraints("Plain"); ops.numberer("RCM"); ops.system("UmfPack")
ops.test("NormDispIncr", 1e-10, 100); ops.algorithm("Newton")
ops.integrator("LoadControl", 1 / p["steps"]); ops.analysis("Static")
ok = ops.analyze(p["steps"])
json.dump({"ok": ok, "u": ops.nodeDisp(n), "version": ops.version()}, open(sys.argv[2], "w"))
"""


def _bend(n: int) -> dict:
    a = np.linspace(0, np.pi / 4, n + 1)
    x = np.stack([100 * np.sin(a), 100 * (1 - np.cos(a)), 0 * a], 1)
    s = {"A": 1.0, "Iy": 1 / 12, "Iz": 1 / 12, "J": 1 / 6}
    return {
        "x": x.tolist(),
        "E": 1e7,
        "G": 5e6,
        "s": s,
        "vec": [0.0, 0.0, 1.0],
        "load": [0, 0, 600.0, 0, 0, 0],
        "steps": 60,
    }


def run_opensees(case: dict) -> dict:
    """Execute OpenSeesPy in a separate process."""
    require(importlib.util.find_spec("openseespy") is not None, "OpenSeesPy is not installed")
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "p.json").write_text(json.dumps(case))
        (t / "run.py").write_text(BEAM_SCRIPT)
        done = subprocess.run(
            [sys.executable, str(t / "run.py"), str(t / "p.json"), str(t / "o.json")],
            capture_output=True,
            text=True,
            timeout=150,
            check=False,
        )
        require((t / "o.json").is_file(), "OpenSees failed: " + done.stderr[-300:])
        return json.loads((t / "o.json").read_text())


def _beam_project(c: dict) -> dict:
    nd = [{"id": f"N{i}", "xyz": x} for i, x in enumerate(c["x"])]
    nd[0]["fix"] = [True] * 6
    nd[-1]["force"] = c["load"][:3]
    return {
        "nodes": nd,
        "materials": [{"id": "M", "E": c["E"], "nu": 0.0}],
        "beams": [
            {"id": f"B{i}", "nodes": [f"N{i}", f"N{i + 1}"], "material": "M", "section": c["s"]}
            for i in range(len(nd) - 1)
        ],
    }


def shell_strip(nx: int = 16, ny: int = 2) -> dict:
    """Cantilever plate under end shear, Sze et al. section 3.1."""
    nd = []
    for i in range(nx + 1):
        for j in range(ny + 1):
            r = {"id": f"N{i}_{j}", "xyz": [10 * i / nx, j / ny, 0.0]}
            if i == 0:
                r["fix"] = [True] * 6
            if i == nx:
                r["force"] = [0, 0, 4 / ny * (0.5 if j in (0, ny) else 1.0)]
            nd.append(r)
    return {
        "nodes": nd,
        "materials": [{"id": "M", "E": 1.2e6, "nu": 0.0}],
        "shells": [
            {
                "id": f"S{i}_{j}",
                "nodes": [f"N{i}_{j}", f"N{i + 1}_{j}", f"N{i + 1}_{j + 1}", f"N{i}_{j + 1}"],
                "material": "M",
                "thickness": 0.1,
            }
            for i in range(nx)
            for j in range(ny)
        ],
    }


def _row(case: str, solver: str, version: str, quantity: str, ours: float, theirs: float, tol: float) -> dict:
    e = abs(ours - theirs) / max(abs(theirs), 1e-300)
    return {
        "case": case,
        "reference": solver,
        "reference_version": version,
        "quantity": quantity,
        "forma": ours,
        "reference_value": theirs,
        "relative_difference": e,
        "tolerance": tol,
        "within_tolerance": bool(e <= tol),
    }


def independent_solver_benchmark(run_external: bool = True, plastic_steps: int = 40) -> dict:
    """Compare the coupled solver with published values, CalculiX and OpenSees."""
    require(type(run_external) is bool, "Boolean run_external required")
    rows, status = [], {}
    p = np.array(coupled_static(shell_strip(), [0.25, 0.5, 0.75, 1])["history"][-1]["positions_m"])[-2]
    for k, v in (("u", p[0] - 10), ("w", p[2])):
        rows.append(
            _row(
                "thin shell cantilever",
                "published: Sze et al. 2004",
                "S4R table",
                k + " tip",
                float(v),
                SHELL_REFERENCE[k],
                0.01,
            )
        )
    c = _bend(32)
    q = coupled_static(_beam_project(c), [0.25, 0.5, 0.75, 1])["history"][-1]["positions_m"][-1]
    for k in range(3):
        rows.append(
            _row(
                "45 degree bend",
                "published: Simo and Vu-Quoc 1986",
                "table",
                "xyz"[k] + " tip",
                q[k],
                BEND_REFERENCE[k],
                0.01,
            )
        )
    if run_external and importlib.util.find_spec("openseespy") is not None:
        o = run_opensees(c)
        status["OpenSees"] = "executed" if o["ok"] == 0 else "did not converge"
        if o["ok"] == 0:
            for k in range(3):
                rows.append(
                    _row(
                        "45 degree bend",
                        "OpenSees",
                        o["version"],
                        "u" + "xyz"[k] + " tip",
                        q[k] - c["x"][-1][k],
                        o["u"][k],
                        0.01,
                    )
                )
    else:
        status["OpenSees"] = "not run"
    exe = shutil.which("ccx")
    if run_external and exe:
        ver = _version(exe)
        for plastic, name, steps, tol in (
            (False, "large-rotation elastic bar (C3D4)", 20, 0.02),
            (True, "finite-strain J2 block (C3D4)", plastic_steps, 0.02),
        ):
            case = _solid_case(plastic)
            U, RF = run_calculix(solid_deck(case, steps))
            r = coupled_static(_solid_project(case), [(i + 1) / 10 for i in range(10)])
            h = r["history"][-1]
            ours = np.array(h["positions_m"]) - case["X"]
            theirs = np.array([U[i + 1] for i in range(len(ours))])
            F = np.sum([v[:3] for k, v in h["reactions"].items() if int(k[1:]) in RF], axis=0)
            G = np.sum(list(RF.values()), axis=0)
            ef = float(np.linalg.norm(F - G) / np.linalg.norm(G))
            rows.append(
                {
                    "case": name,
                    "reference": "CalculiX",
                    "reference_version": ver,
                    "quantity": "total reaction vector",
                    "forma": F,
                    "reference_value": G,
                    "relative_difference": ef,
                    "tolerance": tol,
                    "within_tolerance": ef <= tol,
                }
            )
            free = (case["X"][:, 0] > 0) & (case["X"][:, 0] < case["L"])
            e = np.linalg.norm((ours - theirs)[free]) / np.linalg.norm(theirs[free])
            rows.append(
                {
                    "case": name,
                    "reference": "CalculiX",
                    "reference_version": ver,
                    "quantity": "interior displacement field (L2)",
                    "relative_difference": float(e),
                    "tolerance": tol,
                    "within_tolerance": bool(e <= tol),
                }
            )
        status["CalculiX"] = "executed"
    else:
        status["CalculiX"] = "not run"
    return plain(
        {
            "comparisons": rows,
            "external_status": status,
            "all_within_tolerance": all(r["within_tolerance"] for r in rows),
            "commercial_status": "No commercial solver was executed. Use commercial_benchmark_package and "
            "compare_external_results with output from a licensed installation.",
            "scope": "Published reference tables and independently developed open-source solvers on identical models",
        }
    )


def commercial_benchmark_package() -> dict:
    """Input files for a licensed Abaqus (or compatible) user to run."""
    out = {}
    for name, plastic in (("elastic_block", False), ("plastic_block", True)):
        deck = solid_deck(_solid_case(plastic), 40)
        out[name] = {
            "deck": deck,
            "sha256": hashlib.sha256(deck.encode()).hexdigest(),
            "format": "Abaqus keyword input; also runs in CalculiX",
            "requested": ["sum of RF1, RF2 over node set RIGHT", "U1, U2, U3 at node 23"],
        }
    return plain({"cases": out, "status": "Exported only; no commercial result is claimed"})


def compare_external_results(
    case: str, provider: str, version: str, deck_sha256: str, results: dict, tolerance: float = 0.05
) -> dict:
    """Compare results obtained by the user from an external solver run."""
    pack = commercial_benchmark_package()["cases"]
    require(case in pack, "Unknown benchmark case")
    require(all(isinstance(v, str) and v.strip() for v in (provider, version)), "Provider and version required")
    require(deck_sha256 == pack[case]["sha256"], "Deck hash does not match: the run used a different model")
    obj(results, ("RF1", "RF2", "U23"), ("RF1", "RF2"), "external results")
    tol = num(tolerance, "tolerance", 1e-9, 1)
    c = _solid_case(case == "plastic_block")
    h = coupled_static(_solid_project(c), [(i + 1) / 10 for i in range(10)])["history"][-1]
    F = np.sum([v[:3] for k, v in h["reactions"].items() if c["X"][int(k[1:]) - 1, 0] == c["L"]], axis=0)
    rows = [
        _row(case, provider, version, f"RF{k + 1}", float(F[k]), num(results[f"RF{k + 1}"], "RF"), tol)
        for k in range(2)
    ]
    if "U23" in results:
        u = np.array(h["positions_m"][22]) - c["X"][22]
        for k, v in enumerate(items(results["U23"], "U23", 3, 3)):
            rows.append(_row(case, provider, version, f"U{k + 1} node 23", float(u[k]), num(v, "U"), tol))
    return plain(
        {
            "comparisons": rows,
            "all_within_tolerance": all(r["within_tolerance"] for r in rows),
            "provenance": "Values entered by the user; Forma did not run the external solver",
        }
    )
