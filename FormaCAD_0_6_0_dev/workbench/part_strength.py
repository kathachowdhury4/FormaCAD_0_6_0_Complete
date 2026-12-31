"""Strength and heat of a part: supports, loads and temperatures on named faces, solved on a mesh of the true shape.

Linear elastic, small movements, steady heat. Input and output use mm, N, MPa, °C and W. The result carries its own
checks: balance of forces and heat, an estimate of the error from the stress jumps, and a second run on a finer mesh.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from . import quadratic_solid as qs
from .core import InputError, number, require, vector
from .heavy import CACHE
from .part_mesh import ARC, mesh_part, suggested_size
from .part_store import STORE, BuiltPart
from .scene import _pack

GRAVITY = 9.80665
FINER = 1.45  # the second mesh is finer by this factor
# typical values of handbooks; the user can change every one
MATERIALS = {
    "steel_s235": ("Steel S235", 210, 0.30, 7850, 235, 12.0, 50),
    "steel_s355": ("Steel S355", 210, 0.30, 7850, 355, 12.0, 50),
    "steel_1_4301": ("Stainless steel 1.4301", 200, 0.30, 7900, 210, 16.0, 15),
    "aluminium_6061": ("Aluminium 6061-T6", 69, 0.33, 2700, 275, 23.6, 167),
    "titanium_6al4v": ("Titanium Ti-6Al-4V", 114, 0.34, 4430, 880, 8.6, 6.7),
    "brass": ("Brass CuZn39Pb3", 97, 0.34, 8500, 200, 20.0, 115),
    "grey_iron_250": ("Grey iron GJL-250", 110, 0.26, 7200, 165, 11.0, 48),
    "pla": ("PLA, printed", 3.0, 0.35, 1240, 45, 68.0, 0.13),
}
FIELDS = ("name", "e_gpa", "poisson", "density", "yield_mpa", "expansion", "conductivity")


@dataclass(frozen=True)
class Material:
    """Stiffness in MPa, density in kg/m³, yield stress in MPa, expansion in 1/K, conductivity in W/(m K)."""

    name: str
    e_mpa: float
    poisson: float
    density: float
    yield_mpa: float
    expansion: float
    conductivity: float

    @classmethod
    def from_row(cls, row: dict | str | None) -> Material:
        if row is None or isinstance(row, str):
            key = row or "steel_s235"
            require(key in MATERIALS, f"Unknown material {key}")
            row = dict(zip(FIELDS, MATERIALS[key], strict=True))
        require(isinstance(row, dict), "The material must have its values")
        value = lambda k, lo, hi, label: number(row.get(k), label, lo, hi)
        return cls(
            str(row.get("name", "Material"))[:80],
            1000 * value("e_gpa", 1e-4, 2000, "Young's modulus in GPa"),
            value("poisson", 0, 0.49, "Poisson's ratio"),
            value("density", 1, 30000, "density in kg/m³"),
            value("yield_mpa", 1e-3, 1e5, "yield stress in MPa"),
            1e-6 * value("expansion", 0, 1000, "thermal expansion in 10⁻⁶/K"),
            value("conductivity", 1e-4, 5000, "conductivity in W/(m K)"),
        )


def material_list() -> dict[str, Any]:
    """Materials with typical values."""
    rows = [{"id": k, **dict(zip(FIELDS, v, strict=True))} for k, v in MATERIALS.items()]
    return {
        "materials": rows,
        "note": "typical handbook values; use the certificate of the real material for a release",
    }


# -- supports ------------------------------------------------------------------------------------
class Supports:
    """Directions in which single nodes are held, and the free directions that remain."""

    def __init__(self, grid: qs.SolidGrid, rows: list[dict]) -> None:
        require(isinstance(rows, list) and 1 <= len(rows) <= 100, "Add at least one support")
        self.grid = grid
        self.held: dict[int, list[np.ndarray]] = {}
        self.owner: dict[int, int] = {}
        for i, row in enumerate(rows):
            self._add(i, row)

    def _add(self, i: int, row: dict) -> None:
        kind = row.get("kind")
        facets = self.grid.facet_nodes(_faces(row, "support"))
        if kind == "slide":
            n, area, _ = qs.surface_terms(self.grid, facets)
            total = np.zeros((len(self.grid.nodes), 3))
            np.add.at(total, facets, np.einsum("qn,fqi->fni", np.abs(n), area))
            for k in np.unique(facets):
                self._hold(k, i, [total[k] / np.linalg.norm(total[k])])
            return
        axes = {"fixed": "xyz", "held": "".join(row.get("axes") or [])}.get(kind)
        require(axes is not None, f"Unknown support {kind}")
        require(bool(axes) and set(axes) <= set("xyz"), "Choose the directions X, Y or Z in which the face is held")
        for k in np.unique(facets):
            self._hold(k, i, [np.eye(3)["xyz".index(a)] for a in axes])

    def _hold(self, node: int, support: int, directions: list[np.ndarray]) -> None:
        basis = self.held.setdefault(int(node), [])
        self.owner.setdefault(int(node), support)
        for d in directions:
            rest = d - sum((b * (b @ d) for b in basis), np.zeros(3))
            length = np.linalg.norm(rest)
            if length > 0.05:
                basis.append(rest / length)

    def check(self) -> None:
        """A part that can still move as a whole has no solution; say which motion is open."""
        x = self.grid.nodes
        middle, size = x.mean(axis=0), np.ptp(x, axis=0).max()
        rows = [np.r_[d, np.cross((x[k] - middle) / size, d)] for k, ds in self.held.items() for d in ds]
        rows = np.array(rows)
        value, vectors = np.linalg.eigh(rows.T @ rows)
        if value[0] < 1e-9 * value[-1]:
            way = vectors[:, 0]
            move, turn = way[:3], way[3:]
            word, v = ("slide along", move) if np.linalg.norm(move) > np.linalg.norm(turn) else ("turn about", turn)
            raise InputError(f"The part can still {word} {'XYZ'[int(np.argmax(np.abs(v)))]}. Add a support.")

    def free_space(self) -> sparse.csr_matrix:
        """Columns span all movements that the supports allow."""
        n = len(self.grid.nodes)
        rows, columns, values = [], [], []
        count = 0
        plain = np.ones(n, bool)
        plain[list(self.held)] = False
        first = np.empty(n, int)
        for k in range(n):
            first[k] = count
            count += 3 if plain[k] else 3 - len(self.held[k])
        free = np.flatnonzero(plain)
        for a in range(3):
            rows.append(3 * free + a)
            columns.append(first[free] + a)
            values.append(np.ones(len(free)))
        for k, basis in self.held.items():
            if len(basis) < 3:
                _, _, vt = np.linalg.svd(np.array(basis), full_matrices=True)
                for j, d in enumerate(vt[len(basis) :]):
                    rows.append(3 * k + np.arange(3))
                    columns.append(np.full(3, first[k] + j))
                    values.append(d)
        self.corner_columns = int(first[self.grid.corner_count]) if n > self.grid.corner_count else count
        matrix = (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns)))
        return sparse.csr_matrix(matrix, shape=(3 * n, count))


def _faces(row: dict, label: str) -> list[str]:
    require(
        isinstance(row, dict) and isinstance(row.get("faces"), list) and row["faces"],
        f"Choose the faces of the {label}",
    )
    return row["faces"]


# -- loads ---------------------------------------------------------------------------------------
def load_vector(grid: qs.SolidGrid, rows: list[dict], material: Material, part: BuiltPart) -> np.ndarray:
    """Forces on the nodes in N."""
    f = np.zeros((len(grid.nodes), 3))
    for row in rows:
        kind = row.get("kind")
        if kind == "gravity":
            g = GRAVITY * np.array(vector(row.get("g", (0, 0, -1)), 3, "acceleration in g", -1e5, 1e5))
            f += qs.volume_vector(grid)[:, None] * material.density * 1e-9 * g
            continue
        names = _faces(row, "load")
        facets = grid.facet_nodes(names)
        n, area, place = qs.surface_terms(grid, facets)
        size = np.linalg.norm(area, axis=2)
        if kind == "force":
            force = np.array(vector(row.get("force_n"), 3, "force in N", -1e9, 1e9))
            traction = np.broadcast_to(force / size.sum(), place.shape) * size[:, :, None]
        elif kind == "pressure":
            traction = -number(row.get("mpa"), "pressure in MPa", -1e5, 1e5) * area
        elif kind == "torque":
            traction = _torque(part, names, row, place, size)
        else:
            raise InputError(f"Unknown load {kind}")
        np.add.at(f, facets, np.einsum("qn,fqi->fni", n, traction))
    return f


def _torque(part: BuiltPart, names: list[str], row: dict, place: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Forces around the axis of the first round face; they grow with the radius."""
    face = next((q for q in part.scene["faces"] if q["name"] in names and "axis" in q), None)
    require(face is not None, "A torque needs a round face, whose axis it turns about")
    axis, at = np.array(face["axis"]), np.array(face["axis_at"])
    torque = 1000 * number(row.get("nm"), "torque in Nm", -1e7, 1e7)
    lever = place - at
    way = np.cross(axis, lever)
    share = float(np.sum(np.sum(way**2, axis=2) * size))
    require(share > 0, "The torque acts on the axis itself")
    return torque / share * way * size[:, :, None]


# -- heat ----------------------------------------------------------------------------------------
def temperatures(grid: qs.SolidGrid, rows: list[dict], material: Material) -> dict[str, Any]:
    """Steady temperature in °C at the nodes with the heat that enters at each place."""
    require(isinstance(rows, list) and len(rows) <= 100, "Too many temperature rows")
    n = len(grid.nodes)
    k = qs.conduction(grid, material.conductivity)
    f = np.zeros(n)
    fixed: dict[int, float] = {}
    owner: dict[int, int] = {}
    films = []
    for i, row in enumerate(rows):
        kind = row.get("kind")
        if kind == "volume":
            one = qs.volume_vector(grid)
            f += number(row.get("watts"), "heat in W", -1e9, 1e9) * one / one.sum()
            continue
        facets = grid.facet_nodes(_faces(row, "temperature"))
        shape, area, _ = qs._fine_surface(grid, facets)
        if kind == "temperature":
            value = number(row.get("celsius"), "temperature in °C", -273.15, 5000)
            for q in np.unique(facets):
                fixed.setdefault(int(q), value)
                owner.setdefault(int(q), i)
        elif kind == "heat":
            np.add.at(
                f,
                facets,
                number(row.get("watts"), "heat in W", -1e9, 1e9) / area.sum() * np.einsum("qn,fq->fn", shape, area),
            )
        elif kind == "convection":
            film = number(row.get("w_m2k"), "heat transfer in W/(m² K)", 1e-3, 1e7) / 1e6
            air = number(row.get("celsius"), "air temperature in °C", -273.15, 5000)
            matrix = qs.surface_matrix(grid, facets, film)
            k = k + matrix
            load = np.zeros(n)
            np.add.at(load, facets, film * air * np.einsum("qn,fq->fn", shape, area))
            f += load
            films.append((i, matrix, load))
        else:
            raise InputError(f"Unknown temperature row {kind}")
    require(bool(fixed or films), "Heat needs one face with a fixed temperature or with cooling by air")
    t = np.zeros(n)
    t[list(fixed)] = list(fixed.values())
    free = np.setdiff1d(np.arange(n), list(fixed))
    coarse = qs.linear_part(grid, 1)[free][:, free[free < grid.corner_count]]
    t[free] = qs.solve(k[free][:, free], f[free] - (k @ t)[free], coarse)
    into = k @ t - f
    flows = [{"row": i, "watts": float(load.sum() - (matrix @ t).sum())} for i, matrix, load in films]
    for i in sorted(set(owner.values())):
        flows.append({"row": i, "watts": float(sum(into[q] for q, o in owner.items() if o == i))})
    given = sum(number(r["watts"], "heat in W") for r in rows if r.get("kind") in ("heat", "volume"))
    gap = given + sum(q["watts"] for q in flows)
    largest = max([abs(given), *(abs(q["watts"]) for q in flows), 1e-12])
    return {"field": t, "flows": flows, "balance_error": abs(gap) / largest}


# -- one run -------------------------------------------------------------------------------------
@dataclass
class Run:
    """Result of one mesh."""

    grid: qs.SolidGrid
    size: float
    arc: float
    seconds: float
    temperature: np.ndarray | None = None
    heat: dict | None = None
    movement: np.ndarray | None = None
    stress: np.ndarray | None = None
    mises: np.ndarray | None = None
    facts: dict | None = None


def _run(part: BuiltPart, case: dict, material: Material, size: float, seconds: float, arc: float = ARC) -> Run:
    started = time.monotonic()
    grid = CACHE.get(
        ("grid", part.sha256, round(size, 9), arc), lambda: qs.quadratic(mesh_part(part, size, seconds, arc))
    )
    run = Run(grid, size, arc, 0.0)
    if case["heat"]:
        run.heat = temperatures(grid, case["heat"], material)
        run.temperature = run.heat["field"]
    if case["supports"]:
        _strength(run, part, case, material)
    run.seconds = time.monotonic() - started
    return run


def _strength(run: Run, part: BuiltPart, case: dict, material: Material) -> None:
    grid = run.grid
    supports = Supports(grid, case["supports"])
    supports.check()
    k = CACHE.get(
        ("stiffness", part.sha256, round(run.size, 9), run.arc, material.e_mpa, material.poisson),
        lambda: qs.stiffness(grid, material.e_mpa, material.poisson),
    )
    load = load_vector(grid, case["loads"], material, part).ravel()
    strain = None
    if run.temperature is not None:
        strain = material.expansion * (run.temperature - case["reference"])
        load = load + _thermal_load(grid, material, strain)
    z = supports.free_space()
    c = supports.corner_columns
    coarse = (z.T @ qs.linear_part(grid, 3) @ z[: 3 * grid.corner_count, :c]).tocsr()
    u = z @ qs.solve(z.T @ k @ z, z.T @ load, coarse)
    raw = qs.stresses(grid, material.e_mpa, material.poisson, u, strain)
    smooth = qs.at_nodes(grid, raw)
    run.movement, run.stress, run.mises = u.reshape(-1, 3), smooth, qs.von_mises(smooth)
    run.facts = _facts(run, supports, k, load, u, raw, smooth, material, case)


def _thermal_load(grid: qs.SolidGrid, material: Material, strain: np.ndarray) -> np.ndarray:
    bulk = material.e_mpa / (1 - 2 * material.poisson)
    f = np.zeros((len(grid.nodes), 3))
    for rows in qs._blocks(len(grid.elements)):
        g, w = qs.gradients(grid, rows)
        inner = np.einsum("gn,en->eg", qs.N_GAUSS, strain[grid.elements[rows]])
        np.add.at(f, grid.elements[rows], bulk * np.einsum("egna,eg->ena", g, w * inner))
    return f.ravel()


def _facts(run, supports, k, load, u, raw, smooth, material, case) -> dict[str, Any]:
    grid = run.grid
    force = (k @ u - load).reshape(-1, 3)
    reactions = []
    for i, row in enumerate(case["supports"]):
        mine = [n for n, o in supports.owner.items() if o == i]
        reactions.append({"faces": row["faces"], "force_n": force[mine].sum(axis=0).tolist()})
    applied = load.reshape(-1, 3).sum(axis=0)
    rest = np.abs(applied + sum(np.array(r["force_n"]) for r in reactions)).max()
    peak = int(np.argmax(run.mises))
    surface = np.unique(grid.facets)
    clamps = [grid.facet_nodes(r["faces"]).ravel() for r in case["supports"] if r["kind"] != "slide"]
    away = surface
    if clamps:
        near = cKDTree(grid.nodes[np.unique(np.concatenate(clamps))])
        away = surface[near.query(grid.nodes[surface])[0] > case["guard"]]
    far = int(away[np.argmax(run.mises[away])]) if len(away) else peak
    travel = np.linalg.norm(run.movement, axis=1)
    top = int(np.argmax(travel))
    scale = max(np.abs(applied).max(), np.abs(force[list(supports.owner)]).max(), 1e-12)
    return {
        "peak_stress_mpa": float(run.mises[peak]),
        "peak_at_mm": grid.nodes[peak].tolist(),
        "peak_is_sharp": _is_sharp(grid, peak, clamps),
        "peak_away_mpa": float(run.mises[far]),
        "peak_away_at_mm": grid.nodes[far].tolist(),
        "largest_movement_mm": float(travel[top]),
        "largest_movement_at_mm": grid.nodes[top].tolist(),
        "safety_factor": float(material.yield_mpa / max(run.mises[peak], 1e-12)),
        "strain_energy_mj": float(0.5 * u @ (k @ u)) if run.temperature is None else None,
        "applied_n": applied.tolist(),
        "reactions": reactions,
        "balance_error": float(rest / scale),
        "stress_jump_error": _stress_error(grid, raw, smooth, material),
    }


def _is_sharp(grid: qs.SolidGrid, node: int, clamps: list[np.ndarray]) -> bool:
    """True at the edge of a clamped face or in an inner corner, where linear theory gives no finite stress."""
    if any(node in c for c in clamps):
        return True
    around = grid.facets[(grid.facets == node).any(axis=1)][:, :3]
    if not len(around):
        return False
    x = grid.nodes[around]
    normal = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    middle = x.mean(axis=1) - grid.nodes[node]
    height = middle @ normal.T / np.linalg.norm(middle, axis=1)[:, None]
    return bool(height.max() > 0.35)


def _stress_error(grid, raw: np.ndarray, smooth: np.ndarray, material: Material) -> float:
    """Share of the energy that lies in the difference between raw and smoothed stress (Zienkiewicz and Zhu)."""
    from .fea import _material

    inverse = np.linalg.inv(_material(material.e_mpa, material.poisson)[0])
    error = total = 0.0
    for rows in qs._blocks(len(grid.elements)):
        _, w = qs.gradients(grid, rows)
        fine = np.einsum("gn,enk->egk", qs.N_GAUSS, smooth[grid.elements[rows]])
        d = fine - raw[rows]
        error += float(np.einsum("egi,ij,egj,eg->", d, inverse, d, w, optimize=True))
        total += float(np.einsum("egi,ij,egj,eg->", raw[rows], inverse, raw[rows], w, optimize=True))
    return math.sqrt(error / max(total + error, 1e-300))


# -- workflow ------------------------------------------------------------------------------------
def part_strength(
    document: dict,
    material: dict | str | None = None,
    supports: list | None = None,
    loads: list | None = None,
    heat: list | None = None,
    reference_celsius: float = 20,
    mesh: str | float = "medium",
    check: bool = True,
    fields: bool = True,
    seconds: float = 240,
) -> dict[str, Any]:
    """Stress, movement, safety factor and temperature of a part, with a second run on a finer mesh."""
    end = time.monotonic() + number(seconds, "time limit", 5, 600)
    require(type(check) is bool and type(fields) is bool, "check and fields must be true or false")
    part, law = STORE.of_document(document), Material.from_row(material)
    case = {
        "supports": supports or [],
        "loads": loads or [],
        "heat": heat or [],
        "reference": number(reference_celsius, "stress-free temperature", -273, 5000),
    }
    for key in ("supports", "loads", "heat"):
        require(isinstance(case[key], list) and len(case[key]) <= 100, f"Too many {key}")
    require(bool(case["supports"] or case["heat"]), "Add a support for strength, or a temperature for heat")
    require(not case["supports"] or bool(case["loads"] or case["heat"]), "Add a load")
    require(not case["loads"] or bool(case["supports"]), "Add a support: loads alone would push the part away")
    size = suggested_size(part, mesh) if isinstance(mesh, str) else number(mesh, "element size in mm", 1e-3, 1e4)
    case["guard"] = 1.5 * size  # stress nearer than this to a clamped face is not judged
    arc = {"coarse": FINER * ARC, "fine": ARC / FINER}.get(mesh, ARC) if isinstance(mesh, str) else ARC
    first = _run(part, case, law, size, max(end - time.monotonic(), 5), arc)
    second, note = None, ""
    if check:
        left = end - time.monotonic()
        if first.seconds * 6 < left:
            try:
                second = _run(part, case, law, size / FINER, left, arc / FINER)
            except InputError as exc:
                note = f"The finer mesh was not possible: {exc}"
        else:
            note = "The finer mesh was left out, because it would take too long"
    best = second or first
    return {
        "material": law.name,
        "yield_mpa": law.yield_mpa,
        "mass_kg": part.facts["volume_mm3"] * 1e-9 * law.density,
        "strength": best.facts,
        "heat": None if best.heat is None else {"lowest_c": float(best.temperature.min()), "highest_c": float(best.temperature.max()), "flows": best.heat["flows"], "balance_error": best.heat["balance_error"]},
        "mesh": {"size_mm": best.size, "elements": len(best.grid.elements), "nodes": len(best.grid.nodes), "worst_quality": best.grid.mesh.worst_quality, "volume_error": best.grid.mesh.volume_error, "seconds": first.seconds + (second.seconds if second else 0)},
        "mesh_check": _compare(first, second) if second else None,
        "mesh_note": note,
        "field": _surface(best) if fields else None,
        "scope": "linear elastic material, small movements, steady heat; no contact, plastic flow, buckling or fatigue",
    }  # fmt: skip


def _compare(a: Run, b: Run) -> dict[str, Any]:
    """Change between two meshes, and the error that is left when it falls with the square of the element size."""
    limit = lambda p, q: q + (q - p) / (FINER**2 - 1)
    change = lambda p, q: abs(q - p) / max(abs(q), 1e-12)
    pair = lambda p, q: {
        "coarse": p,
        "fine": q,
        "change": change(p, q),
        "expected": limit(p, q),
        "error": change(q, limit(p, q)),
    }
    row = {
        "coarse_size_mm": a.size,
        "fine_size_mm": b.size,
        "coarse_elements": len(a.grid.elements),
        "fine_elements": len(b.grid.elements),
    }
    if a.facts:
        for key in ("peak_stress_mpa", "peak_away_mpa", "largest_movement_mm"):
            row[key] = pair(a.facts[key], b.facts[key])
        grows = b.facts["peak_stress_mpa"] > 1.04 * a.facts["peak_stress_mpa"]
        row["peak_still_grows"] = bool(grows and b.facts["peak_is_sharp"])
        row["advice"] = _advice(row)
    if a.temperature is not None:
        span = max(float(np.ptp(b.temperature)), 1e-9)
        row["highest_c"] = {
            "coarse": float(a.temperature.max()),
            "fine": float(b.temperature.max()),
            "change": float(abs(b.temperature.max() - a.temperature.max()) / span),
        }
    return row


def _advice(row: dict[str, Any]) -> str:
    if row["peak_still_grows"]:
        return (
            "The highest stress grows with a finer mesh. It sits in a sharp inner corner or at the edge of a support, where "
            "the theory has no limit. Judge the stress a little beside it, or round the corner."
        )
    if max(row[k]["error"] for k in ("peak_away_mpa", "largest_movement_mm")) < 0.05:
        return "The numbers hardly change with a finer mesh."
    return "The numbers still change. Choose a finer mesh."


def _surface(run: Run) -> dict[str, Any]:
    """Outer surface with its values, packed for the screen."""
    f = run.grid.facets
    small = np.vstack([f[:, [0, 3, 5]], f[:, [3, 1, 4]], f[:, [5, 4, 2]], f[:, [3, 4, 5]]])
    face = np.tile(run.grid.mesh.facet_face, 4)
    # a node on the edge of two faces is sent once for each face, so edges stay sharp on the screen
    count = len(run.grid.mesh.face_names)
    used, index = np.unique(small * count + face[:, None], return_inverse=True)
    used = used // count
    out = {
        "vertices": _pack(run.grid.nodes[used], "<f4"),
        "triangles": _pack(index.reshape(-1, 3), "<u4"),
    }
    if run.movement is not None:
        out["movement"] = _pack(run.movement[used], "<f4")
        out["stress"] = _pack(run.mises[used], "<f4")
    if run.temperature is not None:
        out["temperature"] = _pack(run.temperature[used], "<f4")
    return out
