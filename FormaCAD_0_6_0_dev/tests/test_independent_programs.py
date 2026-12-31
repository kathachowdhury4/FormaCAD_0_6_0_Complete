"""Results compared with independent open-source programs.

These programs are not part of the product. They are installed only for this comparison:
``pip install -r requirements-compare.txt``. Without them the tests are skipped.
"""

import math

import numpy as np
import pytest

from workbench.science import invoke

G = 9.80665


def solve(route, params):
    return invoke(route, params)["result"]


def frame_model(rng, bays, storeys):
    """Regular space frame with random sizes, stiffness and loads."""
    steps = [rng.uniform(3, 7), rng.uniform(3, 6), rng.uniform(2.8, 4.5)]
    nodes, members = [], []
    name = lambda i, j, k: f"N{i}{j}{k}"
    for k in range(storeys + 1):
        for j in range(2):
            for i in range(bays + 1):
                nodes.append(
                    {"id": name(i, j, k), "xyz": [i * steps[0], j * steps[1], k * steps[2]], "fix": [k == 0] * 6}
                )
    sections = [
        {
            "id": f"S{q}",
            "A": rng.uniform(4e-3, 2e-2),
            "Iy": rng.uniform(2e-5, 3e-4),
            "Iz": rng.uniform(1e-5, 1e-4),
            "J": rng.uniform(1e-6, 1e-4),
            "cy": 0.1,
            "cz": 0.15,
        }
        for q in range(3)
    ]

    def link(a, b, q):
        members.append(
            {"id": f"M{len(members)}", "i": a, "j": b, "material": "ST", "section": f"S{q}", "kind": "frame"}
        )

    for k in range(storeys):
        for j in range(2):
            for i in range(bays + 1):
                link(name(i, j, k), name(i, j, k + 1), 0)
        for j in range(2):
            for i in range(bays):
                link(name(i, j, k + 1), name(i + 1, j, k + 1), 1)
        for i in range(bays + 1):
            link(name(i, 0, k + 1), name(i, 1, k + 1), 2)
    loads = [
        {
            "node": n["id"],
            "f": [float(v) for v in rng.uniform(-2e4, 2e4, 3)] + [float(v) for v in rng.uniform(-5e3, 5e3, 3)],
        }
        for n in nodes
        if not n["fix"][0]
    ]
    return {
        "name": "comparison",
        "units": "SI",
        "nodes": nodes,
        "materials": [{"id": "ST", "label": "steel", "E": 2.0e11, "G": 7.7e10, "rho": 7850, "alpha": 1.2e-5}],
        "sections": sections,
        "members": members,
        "cases": [{"id": "L", "nodal": loads}],
        "combinations": [],
    }


@pytest.mark.parametrize("seed,bays,storeys", [(1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 5)])
def test_space_frames_against_opensees(seed, bays, storeys):
    ops = pytest.importorskip("openseespy.opensees")
    model = frame_model(np.random.default_rng(seed), bays, storeys)
    own = solve("structures.advanced_frame", {"model": model})["results"]["L"]["nodal"]
    own = {n["id"]: np.array(n["displacement"]) for n in own}

    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    tag = {n["id"]: i + 1 for i, n in enumerate(model["nodes"])}
    for n in model["nodes"]:
        ops.node(tag[n["id"]], *n["xyz"])
        ops.fix(tag[n["id"]], *(int(v) for v in n["fix"]))
    # local axes: z is as near as possible to the global z; for columns the own rule is read from a cantilever below
    ops.geomTransf("Linear", 1, 0, 0, 1)
    ops.geomTransf("Linear", 2, *column_z_axis())
    sections, material = {s["id"]: s for s in model["sections"]}, model["materials"][0]
    place = {n["id"]: np.array(n["xyz"]) for n in model["nodes"]}
    for i, m in enumerate(model["members"]):
        s = sections[m["section"]]
        upright = abs((place[m["j"]] - place[m["i"]])[2]) > 1e-9
        ops.element(
            "elasticBeamColumn",
            i + 1,
            tag[m["i"]],
            tag[m["j"]],
            s["A"],
            material["E"],
            material["G"],
            s["J"],
            s["Iy"],
            s["Iz"],
            2 if upright else 1,
        )
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for load in model["cases"][0]["nodal"]:
        ops.load(tag[load["node"]], *load["f"])
    for command in (
        ("constraints", "Plain"),
        ("numberer", "RCM"),
        ("system", "BandGeneral"),
        ("test", "NormUnbalance", 1e-6, 10),
        ("algorithm", "Linear"),
        ("integrator", "LoadControl", 1.0),
        ("analysis", "Static"),
    ):
        getattr(ops, command[0])(*command[1:])
    assert ops.analyze(1) == 0
    other = {n: np.array(ops.nodeDisp(t)) for n, t in tag.items()}
    top = max(np.abs(v).max() for v in other.values())
    assert max(np.abs(own[n] - other[n]).max() for n in own) < 1e-6 * top


def column_z_axis():
    """Direction of the local z axis of an upright member, found by bending a cantilever with Iy far above Iz."""
    model = {
        "name": "axis",
        "units": "SI",
        "nodes": [{"id": "A", "xyz": [0, 0, 0], "fix": [True] * 6}, {"id": "B", "xyz": [0, 0, 3], "fix": [False] * 6}],
        "materials": [{"id": "ST", "label": "steel", "E": 2e11, "G": 7.7e10, "rho": 0, "alpha": 0}],
        "sections": [{"id": "S", "A": 1e-2, "Iy": 1e-3, "Iz": 1e-6, "J": 1e-5, "cy": 0.1, "cz": 0.1}],
        "members": [{"id": "M", "i": "A", "j": "B", "material": "ST", "section": "S", "kind": "frame"}],
        "cases": [
            {"id": "X", "nodal": [{"node": "B", "f": [1e3, 0, 0, 0, 0, 0]}]},
            {"id": "Y", "nodal": [{"node": "B", "f": [0, 1e3, 0, 0, 0, 0]}]},
        ],
        "combinations": [],
    }
    r = solve("structures.advanced_frame", {"model": model})["results"]
    stiff_x = abs(r["X"]["nodal"][1]["displacement"][0]) < abs(r["Y"]["nodal"][1]["displacement"][1])
    return (1, 0, 0) if stiff_x else (0, 1, 0)  # Iy resists bending in the local x-z plane


@pytest.mark.parametrize(
    "points,thickness",
    [
        ([[0.1, 0], [0, 0], [0, 0.2], [0.1, 0.2]], 0.005),
        ([[0.08, 0], [0, 0], [0, 0.3], [0.08, 0.3]], 0.006),
        ([[0.12, 0], [0, 0], [0, 0.15]], 0.004),
    ],
)
def test_thin_sections_against_sectionproperties(points, thickness):
    pytest.importorskip("sectionproperties")
    import shapely
    from sectionproperties.analysis import Section
    from sectionproperties.pre import Geometry

    own = solve("structures.open_thinwall", {"points": points, "thickness": [thickness] * (len(points) - 1)})
    shape = shapely.LineString(points).buffer(thickness / 2, cap_style="flat", join_style="mitre")
    geometry = Geometry(shape)
    geometry.create_mesh(mesh_sizes=[thickness**2 / 6])
    section = Section(geometry)
    section.calculate_geometric_properties()
    section.calculate_warping_properties()
    ixx, iyy, _ = section.get_ic()
    assert own["area_m2"] == pytest.approx(section.get_area(), rel=0.02)
    assert own["Iy_midline_m4"] == pytest.approx(ixx, rel=0.03)
    assert own["Iz_midline_m4"] == pytest.approx(iyy, rel=0.05)
    assert own["J_open_approx_m4"] == pytest.approx(section.get_j(), rel=0.06)
    if len(points) == 4:
        assert own["warping_constant_m6"] == pytest.approx(section.get_gamma(), rel=0.05)


def test_solid_torsion_against_sectionproperties():
    pytest.importorskip("sectionproperties")
    from sectionproperties.analysis import Section
    from sectionproperties.pre.library import rectangular_section

    own = solve(
        "structures.torsion_prandtl",
        {"width": 0.2, "height": 0.3, "nx": 60, "ny": 80, "G": 8e10, "twist_per_length": 0.001},
    )
    geometry = rectangular_section(d=0.3, b=0.2)
    geometry.create_mesh(mesh_sizes=[1e-4])
    section = Section(geometry)
    section.calculate_geometric_properties()
    section.calculate_warping_properties()
    assert own["torsion_constant_m4"] == pytest.approx(section.get_j(), rel=0.003)


@pytest.mark.parametrize("seed", range(8))
def test_solids_against_manifold(seed):
    """Random unions and cuts of the CAD kernel against a separate mesh Boolean program."""
    manifold = pytest.importorskip("manifold3d").Manifold
    from workbench.cad import build

    rng = np.random.default_rng(seed)
    size = [float(v) for v in rng.uniform(30, 60, 3)]
    features = [
        {"id": "B", "op": "base", "shape": {"type": "box", "width": size[0], "depth": size[1], "height": size[2]}}
    ]
    other = manifold.cube(size)
    for k in range(6):
        at, op = [float(v) for v in rng.uniform(0, 30, 3)], str(rng.choice(["add", "cut"]))
        if rng.random() < 0.5:
            r, h = float(rng.uniform(3, 9)), float(rng.uniform(10, 40))
            shape, tool = (
                {"type": "cylinder", "radius": r, "height": h, "at": at},
                manifold.cylinder(h, r, r, 720).translate(at),
            )
        else:
            w = [float(v) for v in rng.uniform(5, 25, 3)]
            shape, tool = (
                {"type": "box", "width": w[0], "depth": w[1], "height": w[2], "at": at},
                manifold.cube(w).translate(at),
            )
        features.append({"id": f"F{k}", "op": op, "shape": shape})
        other = other + tool if op == "add" else other - tool
    solid, _ = build(features)
    assert solid.Volume() == pytest.approx(other.volume(), rel=3e-4)
    assert solid.Area() == pytest.approx(other.surface_area(), rel=3e-3)


def test_machine_program_against_a_separate_reader():
    """The posted text read by pygcode must give the planned path length and the same limits."""
    gcode = pytest.importorskip("pygcode")
    from workbench.industry import example
    from workbench.program import plan_program, propose_job

    plan = plan_program(propose_job(example(1)["cad"]), "linuxcnc")
    assert plan["program"], plan["program_note"]
    position, mode, cut, points = dict(X=None, Y=None, Z=None), None, 0.0, []
    for text in plan["program"].split("\n"):
        if text.strip() in ("", "%"):
            continue
        words = list(gcode.Line(text).block.words)
        for w in words:
            if w.letter == "G" and float(w.value) in (0, 1):
                mode = int(float(w.value))
        if any(w.letter in "XYZ" for w in words):
            old = dict(position)
            position.update({w.letter: float(w.value) for w in words if w.letter in "XYZ"})
            if None not in old.values() and mode == 1:
                cut += math.dist(old.values(), position.values())
            if None not in position.values():
                points.append(list(position.values()))
    assert cut == pytest.approx(plan["cut_mm"], rel=1e-3)
    ends = np.array([m["end"] for m in plan["moves"]])
    assert np.allclose(np.min(points, 0), ends.min(0), atol=2e-3) and np.allclose(
        np.max(points, 0), ends.max(0), atol=2e-3
    )
