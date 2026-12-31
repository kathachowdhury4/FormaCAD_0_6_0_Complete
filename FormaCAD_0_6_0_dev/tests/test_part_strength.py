"""Strength and heat on real part shapes, compared with formulas from textbooks and with the older solver."""

import math

import numpy as np
import pytest

from workbench import quadratic_solid as qs
from workbench.core import InputError
from workbench.fea import linear, thermal
from workbench.operations import execute
from workbench.part_mesh import mesh_part, suggested_size
from workbench.part_strength import part_strength
from workbench.part_store import STORE

STEEL = {
    "name": "Test",
    "e_gpa": 210,
    "poisson": 0.3,
    "density": 7850,
    "yield_mpa": 235,
    "expansion": 12,
    "conductivity": 50,
}


def box(w, d, h, *more):
    base = {"id": "B", "op": "base", "shape": {"type": "box", "width": w, "depth": d, "height": h}}
    return {"name": "Part", "features": [base, *more]}


def cylinder(key, r, h, at=(0, 0, 0), op="cut"):
    return {"id": key, "op": op, "shape": {"type": "cylinder", "radius": r, "height": h, "at": list(at)}}


def tube(outer, inner, height):
    shape = {"type": "tube", "outer_radius": outer, "inner_radius": inner, "height": height}
    return {"name": "Tube", "features": [{"id": "T", "op": "base", "shape": shape}]}


SLIDES = [{"kind": "slide", "faces": [f"B/{a}-"]} for a in "xyz"]


@pytest.mark.parametrize(
    "document",
    [
        box(60, 40, 20, cylinder("H", 1.2, 20, (30, 20, 0))),
        box(
            60,
            40,
            20,
            {"id": "F", "op": "fillet", "radius": 4, "edges": [["B/x+", "B/z+"], ["B/y+", "B/z+"], ["B/x+", "B/y+"]]},
        ),
        box(60, 40, 20, {"id": "S", "op": "shell", "thickness": 2.5, "open_faces": ["B/z+"]}),
        {"features": [{"id": "S", "op": "base", "shape": {"type": "sphere", "radius": 12}}]},
        tube(20, 17, 40),
    ],
)
def test_mesh_covers_every_face_and_the_volume(document):
    part = STORE.of_document(document)
    mesh = mesh_part(part, suggested_size(part, "coarse"))
    corners = mesh.nodes[mesh.tets]
    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6
    assert volume.min() > 0 and volume.sum() == pytest.approx(part.facts["volume_mm3"], rel=0.03)
    assert mesh.worst_quality > 0.02
    assert set(mesh.facet_face) == set(range(len(mesh.faces)))
    # every edge of the outer surface is shared by exactly two triangles: the surface is closed
    edges = np.sort(mesh.facets[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2), axis=1)
    assert set(np.unique(edges, axis=0, return_counts=True)[1]) == {2}
    grid = qs.quadratic(mesh)
    curved = qs.volume_vector(grid).sum()
    assert curved == pytest.approx(part.facts["volume_mm3"], rel=2e-3)


def test_constant_stress_is_exact():
    r = part_strength(
        box(30, 20, 10),
        STEEL,
        SLIDES,
        [{"kind": "force", "faces": ["B/x+"], "force_n": [20000, 0, 0]}],
        mesh="coarse",
        check=False,
    )
    s = r["strength"]
    assert s["peak_stress_mpa"] == pytest.approx(100, rel=1e-6)
    move = 100 / 210000 * np.array([30, 0.3 * 20, 0.3 * 10])
    assert s["largest_movement_mm"] == pytest.approx(np.linalg.norm(move), rel=1e-6)
    assert s["safety_factor"] == pytest.approx(2.35, rel=1e-6)
    assert s["strain_energy_mj"] == pytest.approx(100**2 / (2 * 210000) * 6000, rel=1e-6)
    assert s["stress_jump_error"] < 1e-6


def test_cantilever_against_the_beam_formula():
    material = {**STEEL, "poisson": 0.0}
    r = part_strength(
        box(100, 10, 10),
        material,
        [{"kind": "fixed", "faces": ["B/x-"]}],
        [{"kind": "force", "faces": ["B/x+"], "force_n": [0, 0, -1000]}],
    )
    inertia, shear = 10**4 / 12, 5 / 6 * 100 * 105000
    down = 1000 * 100**3 / (3 * 210000 * inertia) + 1000 * 100 / shear
    back = 5 * 1000 * 100**2 / (2 * 210000 * inertia)  # the end turns, so its corners also move along the beam
    assert r["strength"]["largest_movement_mm"] == pytest.approx(math.hypot(down, back), rel=2e-3)
    assert r["strength"]["reactions"][0]["force_n"] == pytest.approx([0, 0, 1000], abs=1e-3)
    assert r["mesh_check"]["largest_movement_mm"]["change"] < 1e-3


def test_plate_with_a_hole_gives_the_known_stress_rise():
    """Finite width, d/w = 0.2: factor on the full section by Heywood, 2 + (1 - d/w)^3 on the net section."""
    document = box(120, 50, 4, cylinder("H", 5, 4, (60, 25, 0)))
    load = [{"kind": "force", "faces": ["B/x+"], "force_n": [20000, 0, 0]}]
    r = part_strength(document, {**STEEL, "yield_mpa": 900}, SLIDES, load, mesh=3.0)
    known = (2 + 0.8**3) / 0.8 * 100
    assert r["strength"]["peak_stress_mpa"] == pytest.approx(known, rel=0.03)
    assert r["mesh_check"]["peak_stress_mpa"]["expected"] == pytest.approx(known, rel=0.03)
    assert r["mesh_check"]["peak_stress_mpa"]["expected"] == pytest.approx(known, rel=0.03)
    assert math.dist(r["strength"]["peak_at_mm"][:2], [60, 25]) == pytest.approx(5, abs=0.05)
    assert not r["mesh_check"]["peak_still_grows"]


def test_pressure_in_a_thick_tube_against_lame():
    supports = [
        {"kind": "slide", "faces": ["T/z-"]},
        {"kind": "slide", "faces": ["T/z+"]},
        {"kind": "held", "faces": ["T/z-"], "axes": []},
    ]
    with pytest.raises(InputError, match="Choose the directions"):
        part_strength(tube(20, 10, 12), STEEL, supports, [{"kind": "pressure", "faces": ["T/cylinder2"], "mpa": 50}])
    with pytest.raises(InputError, match="can still (slide|turn)"):
        part_strength(
            tube(20, 10, 12), STEEL, supports[:2], [{"kind": "pressure", "faces": ["T/cylinder2"], "mpa": 50}]
        )
    # a quarter of the tube with its planes of symmetry
    quarter = tube(20, 10, 12)
    quarter["features"].append(
        {"id": "Q", "op": "intersect", "shape": {"type": "box", "width": 30, "depth": 30, "height": 12}}
    )
    faces = STORE.of_document(quarter).scene["faces"]
    slides = [{"kind": "slide", "faces": [f["name"]]} for f in faces if f["type"] == "PLANE"]
    inner = next(f["name"] for f in faces if f.get("inside"))
    r = part_strength(
        quarter, STEEL, slides, [{"kind": "pressure", "faces": [inner], "mpa": 50}], mesh=2.5, check=False
    )
    a, b, p = 10.0, 20.0, 50.0
    hoop, radial = p * (b * b + a * a) / (b * b - a * a), -p
    axial = 0.3 * (hoop + radial)  # plane strain
    known = math.sqrt(((hoop - radial) ** 2 + (radial - axial) ** 2 + (axial - hoop) ** 2) / 2)
    assert r["strength"]["peak_stress_mpa"] == pytest.approx(known, rel=0.03)
    free = 1.3 / 210000 * p * a / (b * b - a * a) * ((1 - 0.6) * a * a + b * b)
    assert r["strength"]["largest_movement_mm"] == pytest.approx(free, rel=5e-3)


def test_torque_on_a_shaft():
    shaft = {"features": [{"id": "S", "op": "base", "shape": {"type": "cylinder", "radius": 8, "height": 60}}]}
    r = part_strength(
        shaft,
        STEEL,
        [{"kind": "fixed", "faces": ["S/z-"]}],
        [{"kind": "torque", "faces": ["S/cylinder"], "nm": 40}],
        mesh=3.5,
        check=False,
    )
    # the torque enters evenly along the length, so the angle is half of that of a torque at the end
    polar = math.pi * 8**4 / 2
    angle = 40000 * 60 / (2 * 210000 / 2.6 * polar)
    assert r["strength"]["largest_movement_mm"] == pytest.approx(8 * angle, rel=0.01)
    assert r["strength"]["peak_stress_mpa"] == pytest.approx(math.sqrt(3) * 40000 * 8 / polar, rel=0.05)


def test_own_weight():
    r = part_strength(
        box(20, 20, 100),
        STEEL,
        [{"kind": "slide", "faces": [f]} for f in ("B/z+", "B/x-", "B/y-")],
        [{"kind": "gravity"}],
        mesh=8,
        check=False,
    )
    weight = 20 * 20 * 100 * 7850e-9 * 9.80665
    assert r["strength"]["reactions"][0]["force_n"][2] == pytest.approx(weight, rel=1e-6)
    assert r["strength"]["largest_movement_mm"] == pytest.approx(7850e-9 * 9.80665 * 100**2 / (2 * 210000), rel=0.01)


def test_heat_through_a_wall_with_air_on_one_side():
    heat = [
        {"kind": "temperature", "faces": ["B/x-"], "celsius": 100},
        {"kind": "convection", "faces": ["B/x+"], "w_m2k": 500, "celsius": 20},
    ]
    r = part_strength(box(20, 30, 30), STEEL, heat=heat, mesh="coarse", check=False)["heat"]
    flow = 80 / (0.02 / 50 + 1 / 500) * 0.0009
    assert r["flows"][0]["watts"] == pytest.approx(-flow, rel=1e-6)
    assert r["lowest_c"] == pytest.approx(20 + flow / (500 * 0.0009), rel=1e-6)
    assert r["balance_error"] < 1e-6


def test_heat_source_inside_a_wall():
    r = part_strength(
        box(20, 30, 30),
        STEEL,
        heat=[{"kind": "temperature", "faces": ["B/x-", "B/x+"], "celsius": 0}, {"kind": "volume", "watts": 90}],
        mesh="coarse",
        check=False,
    )["heat"]
    q = 90 / (20 * 30 * 30 * 1e-9)
    assert r["highest_c"] == pytest.approx(q * 0.02**2 / (8 * 50), rel=1e-3)


def test_blocked_expansion():
    supports = [{"kind": "slide", "faces": [f"B/{f}"]} for f in ("x-", "x+", "y-", "z-")]
    r = part_strength(
        box(30, 10, 10),
        STEEL,
        supports,
        heat=[{"kind": "temperature", "faces": ["B/z-", "B/z+"], "celsius": 120}],
        mesh="coarse",
        check=False,
    )
    assert r["strength"]["peak_stress_mpa"] == pytest.approx(210000 * 12e-6 * 100, rel=1e-6)


def test_same_equations_as_the_older_solver():
    """On linear elements both assemblies give the same movement and the same temperature."""
    part = STORE.of_document(box(20, 10, 10))
    mesh = mesh_part(part, 5)
    grid = qs.quadratic(mesh)
    coarse = qs.linear_part(grid, 3)
    k = (coarse.T @ qs.stiffness(grid, 210000, 0.3) @ coarse).toarray()
    nodes, tets = (mesh.nodes / 1000).tolist(), mesh.tets.tolist()
    fixed = mesh.nodes_of(["B/x-"])
    tip = int(np.argmax(mesh.nodes.sum(axis=1)))
    old = linear(
        nodes,
        tets,
        210e9,
        0.3,
        [{"node": int(i), "component": c} for i in fixed for c in range(3)],
        [{"node": tip, "force_N": [0, 0, 100]}],
    )
    free = np.setdiff1d(np.arange(len(k)), (3 * fixed[:, None] + np.arange(3)).ravel())
    f = np.zeros(len(k))
    f[3 * tip + 2] = 100
    u = np.zeros(len(k))
    u[free] = np.linalg.solve(k[np.ix_(free, free)], f[free])
    assert u.reshape(-1, 3) / 1000 == pytest.approx(np.array(old["displacement_m"]), abs=1e-12)
    small = qs.linear_part(grid, 1)
    c = (small.T @ qs.conduction(grid, 50) @ small).toarray()
    t = np.array(
        thermal(nodes, tets, 50, [{"node": int(i), "value": 300.0} for i in fixed], [{"node": tip, "watts": 2.0}])[
            "temperature_K"
        ]
    )
    rest = np.setdiff1d(np.arange(len(c)), fixed)
    assert (c @ t)[rest] == pytest.approx(np.where(rest == tip, 2.0, 0.0), abs=1e-6)


def test_faults_are_explained():
    with pytest.raises(InputError, match="Add a load"):
        part_strength(box(10, 10, 10), supports=SLIDES)
    with pytest.raises(InputError, match="is not on the part"):
        part_strength(box(10, 10, 10), supports=[{"kind": "fixed", "faces": ["B/gone"]}], loads=[{"kind": "gravity"}])
    with pytest.raises(InputError, match="fixed temperature or with cooling"):
        part_strength(box(10, 10, 10), heat=[{"kind": "heat", "faces": ["B/x+"], "watts": 3}])


def test_search_finds_the_thin_beam():
    from workbench.studio_operations import _search

    case = _search()
    assert execute("cad", "ai.part_search", case)["selected"] == "start"
    r = execute("cad", "ai.part_search", {**case, "consent": True, "runs": 10})
    assert r["selected"] == "ai design"
    h = r["document"]["parameters"]["h"]
    # bending stress by hand: 6 F l / (b h²) = 120 MPa at h = 9.13 mm; the judged place lies a little beside the support
    assert 7.5 < h < 9.6
    assert r["checked"]["strength"]["peak_away_mpa"] <= 122.5
