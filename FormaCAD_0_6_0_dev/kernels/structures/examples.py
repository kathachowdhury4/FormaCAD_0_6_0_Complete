"""Dimensioned synthetic example models. Values are not design advice."""

import typing as _sl_typing

from kernels.structures.schema import rectangle


def material() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return dict(id="STEEL", label="Illustrative isotropic steel", E=200e9, G=200e9 / 2.6, rho=7850, alpha=12e-6)


def node(
    i: "_sl_typing.Any",
    x: "_sl_typing.Any",
    y: "_sl_typing.Any",
    z: "_sl_typing.Any",
    fix: "_sl_typing.Any" = None,
    mass: "int | float" = 0,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return dict(id=i, xyz=[x, y, z], fix=fix or [False] * 6, mass_kg=mass)


def beam(
    i: "_sl_typing.Any", a: "_sl_typing.Any", b: "_sl_typing.Any", sec: "str" = "S1", kind: "str" = "frame"
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return dict(id=i, i=a, j=b, material="STEEL", section=sec, kind=kind)


def load(n: "_sl_typing.Any", f: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return dict(node=n, f=f)


def model(
    name: "_sl_typing.Any",
    nodes: "_sl_typing.Any",
    members: "_sl_typing.Any",
    cases: "_sl_typing.Any",
    sections: "_sl_typing.Any" = None,
    combos: "_sl_typing.Any" = None,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return dict(
        name=name,
        units="SI",
        nodes=nodes,
        materials=[material()],
        sections=sections or [rectangle("S1", 0.15, 0.25)],
        members=members,
        cases=cases,
        combinations=combos or [],
    )


FIX = [True] * 6
PLANAR = [False, True, False, True, False, True]


def cantilever() -> "_sl_typing.Any":
    return model(
        "Cantilever benchmark",
        [node("N1", 0, 0, 0, FIX), node("N2", 4, 0, 0)],
        [beam("M1", "N1", "N2")],
        [
            dict(id="TIP", nodal=[load("N2", [0, 0, -10000, 0, 0, 0])]),
            dict(id="SELF", gravity=[0, 0, -9.80665]),
        ],
        combos=[dict(id="TIP_SELF", factors={"TIP": 1, "SELF": 1})],
    )


def simple_beam() -> "_sl_typing.Any":
    return model(
        "Simply supported beam",
        [
            node("N1", 0, 0, 0, [True, True, True, True, False, True]),
            node("N2", 6, 0, 0, [False, True, True, True, False, True]),
        ],
        [beam("M1", "N1", "N2")],
        [dict(id="UDL", uniform=[dict(member="M1", q=[0, 0, -12000], system="global")])],
    )


def portal() -> "_sl_typing.Any":
    nodes = [
        node("N1", 0, 0, 0, FIX),
        node("N2", 0, 0, 3, PLANAR),
        node("N3", 5, 0, 3, PLANAR),
        node("N4", 5, 0, 0, FIX),
    ]
    return model(
        "Single bay portal",
        nodes,
        [beam("C1", "N1", "N2"), beam("B1", "N2", "N3"), beam("C2", "N4", "N3")],
        [
            dict(id="GRAVITY", gravity=[0, 0, -9.80665], uniform=[dict(member="B1", q=[0, 0, -8000])]),
            dict(id="LATERAL", nodal=[load("N2", [12000, 0, 0, 0, 0, 0]), load("N3", [12000, 0, 0, 0, 0, 0])]),
        ],
        combos=[
            dict(id="G_PLUS_W", factors={"GRAVITY": 1, "LATERAL": 1}),
            dict(id="G_MINUS_W", factors={"GRAVITY": 1, "LATERAL": -1}),
        ],
    )


def truss() -> "_sl_typing.Any":
    n = [
        node("A", 0, 0, 0, [True, True, True, False, False, False]),
        node("B", 4, 0, 0, [False, True, True, False, False, False]),
        node("C", 2, 0, 3, [False, True, False, False, False, False]),
    ]
    return model(
        "Pin-jointed triangular truss",
        n,
        [
            beam("AB", "A", "B", kind="truss"),
            beam("AC", "A", "C", kind="truss"),
            beam("BC", "B", "C", kind="truss"),
        ],
        [dict(id="TIP", nodal=[load("C", [0, 0, -20000, 0, 0, 0])])],
    )


def space() -> "_sl_typing.Any":
    coords = [(0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0), (0, 0, 3), (4, 0, 3), (4, 3, 3), (0, 3, 3)]
    n = [node(f"N{i + 1}", *p, FIX if i < 4 else None) for i, p in enumerate(coords)]
    pairs = [(0, 4), (1, 5), (2, 6), (3, 7), (4, 5), (5, 6), (6, 7), (7, 4)]
    return model(
        "Three-dimensional space frame",
        n,
        [beam(f"M{i + 1}", f"N{a + 1}", f"N{b + 1}") for i, (a, b) in enumerate(pairs)],
        [
            dict(
                id="GRAVITY",
                gravity=[0, 0, -9.80665],
                nodal=[load(f"N{i + 1}", [0, 0, -40000, 0, 0, 0]) for i in range(4, 8)],
            ),
            dict(id="LATERAL", nodal=[load(f"N{i + 1}", [8000, 3000, 0, 0, 0, 0]) for i in range(4, 8)]),
        ],
        combos=[dict(id="COMBINED", factors={"GRAVITY": 1, "LATERAL": 1})],
    )


def column() -> "_sl_typing.Any":
    n = [node("N0", 0, 0, 0, FIX)] + [node(f"N{i}", 0, 0, i * 0.5) for i in range(1, 7)]
    return model(
        "Axially loaded cantilever column",
        n,
        [beam(f"M{i}", f"N{i - 1}", f"N{i}") for i in range(1, 7)],
        [dict(id="COMPRESSION", nodal=[load("N6", [0, 0, -20000, 0, 0, 0])])],
    )


TEMPLATES = {
    "portal": portal,
    "cantilever": cantilever,
    "simple_beam": simple_beam,
    "truss": truss,
    "space_frame": space,
    "column": column,
}
