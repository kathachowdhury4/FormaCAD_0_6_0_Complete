"""Workflows behind the design screens: identifier, title, products, group, function, example."""

from __future__ import annotations

from . import (
    assembly_studio,
    drawing_studio,
    learned_shapes,
    part_search,
    part_strength,
    part_words,
    quick_estimate,
    sheet_metal,
)
from .heavy import in_helper

CAD = ("cad",)


def plate(name: str = "Plate", hole: float = 5.0) -> dict:
    """Plate with one hole in the middle of its left half."""
    return {
        "name": name,
        "density": 7850,
        "features": [
            {"id": "Base1", "op": "base", "shape": {"type": "box", "width": 60, "depth": 40, "height": 10}},
            {
                "id": "Hole1",
                "op": "cut",
                "shape": {"type": "cylinder", "radius": hole, "height": 10, "at": [20, 20, 0]},
            },
        ],
    }


def pin(name: str = "Pin", radius: float = 5.0) -> dict:
    """Round pin with a head."""
    return {
        "name": name,
        "density": 7850,
        "features": [
            {"id": "Shank1", "op": "base", "shape": {"type": "cylinder", "radius": radius, "height": 20}},
            {
                "id": "Head1",
                "op": "add",
                "shape": {"type": "cylinder", "radius": radius * 1.6, "height": 4, "at": [0, 0, 20]},
            },
        ],
    }


def _pinned() -> dict:
    return {
        "parts": {"plate": {"document": plate()}, "pin": {"document": pin()}},
        "components": [
            {"id": "plate-1", "part": "plate", "fixed": True},
            {"id": "pin-1", "part": "pin", "at": [70, 5, 30], "turn": [20, 0, 0]},
        ],
        "mates": [
            {
                "id": "Concentric1",
                "kind": "concentric",
                "a": {"component": "plate-1", "face": "Hole1/cylinder"},
                "b": {"component": "pin-1", "face": "Shank1/cylinder"},
            },
            {
                "id": "Coincident1",
                "kind": "coincident",
                "a": {"component": "plate-1", "face": "Base1/z+"},
                "b": {"component": "pin-1", "face": "Head1/z-"},
            },
        ],
    }


def _drag() -> dict:
    row = _pinned()
    row["mates"] = row["mates"][:1]
    row["components"][1] = {"id": "pin-1", "part": "pin", "at": [20, 20, 30]}
    return {**row, "component": "pin-1", "grip": [0, 0, 0], "target": [26, 20, 12]}


def _sheet() -> dict:
    return {
        "document": plate(),
        "drawing": {
            "size": "A4",
            "views": [
                {"id": "front", "kind": "front"},
                {"id": "top", "kind": "top"},
                {"id": "a", "kind": "section", "axis": "y", "at": 20, "letter": "A"},
            ],
        },
    }


def tray() -> dict:
    """Folded tray with two flanges, a lip and a hole."""
    return {
        "type": "sheet_metal",
        "thickness": 2,
        "radius": 3,
        "k_factor": 0.44,
        "base": {"width": 100, "depth": 60},
        "flanges": [
            {"id": "F1", "on": "base", "edge": 1, "height": 30, "angle": 90},
            {"id": "F2", "on": "base", "edge": 3, "height": 30, "angle": 90},
            {"id": "F3", "on": "F1", "edge": 2, "height": 12, "angle": 90},
        ],
        "cutouts": [{"id": "C1", "on": "base", "center": [50, 30], "radius": 8}],
    }


def _bracket() -> dict:
    """Short beam, fixed at one end and pulled down at the other."""
    shape = {"type": "box", "width": 40, "depth": 12, "height": {"$expr": "h"}}
    return {
        "document": {"name": "Beam", "parameters": {"h": 10}, "features": [{"id": "B", "op": "base", "shape": shape}]},
        "material": "steel_s235",
        "supports": [{"kind": "fixed", "faces": ["B/x-"]}],
        "loads": [{"kind": "force", "faces": ["B/x+"], "force_n": [0, 0, -500]}],
        "mesh": "coarse",
    }


def _search() -> dict:
    row = {"name": "h", "path": "parameters.h", "low": 5, "high": 14}
    return {"case": _bracket(), "variables": [row], "goal": "mass", "most_stress_mpa": 120, "runs": 8, "consent": False}


def _learn() -> dict:
    row = {"name": "h", "path": "parameters.h", "low": 6, "high": 14}
    return {"case": _bracket(), "variables": [row], "runs": 12, "consent": False}


ROWS = [
    ("cad.assembly_solve", "Assembly by mates", CAD, "Geometry", assembly_studio.solve_assembly, _pinned),
    ("cad.assembly_drag", "Drag a part inside its freedom", CAD, "Geometry", assembly_studio.drag_component, _drag),
    (
        "cad.assembly_repeat",
        "Repeat a placed part",
        CAD,
        "Geometry",
        assembly_studio.repeat_component,
        lambda: {"component": {"part": "pin"}, "layout": "linear", "count": 3, "step": [20, 0, 0]},
    ),
    (
        "cad.part_scene",
        "Selectable scene of a part",
        CAD,
        "Geometry",
        assembly_studio.part_scene,
        lambda: {"document": plate()},
    ),
    (
        "cad.drawing_sheet_live",
        "Drawing sheet of a part",
        CAD,
        "Drafting",
        in_helper(drawing_studio.make_drawing, 60),
        _sheet,
    ),
    (
        "cad.drawing_file",
        "Drawing as PDF or DXF at true scale",
        CAD,
        "Drafting",
        in_helper(drawing_studio.export_drawing, 90),
        lambda: {**_sheet(), "format": "DXF"},
    ),
    (
        "cad.sheet_metal_part",
        "Sheet metal: flat pattern and bend table",
        CAD,
        "Geometry",
        sheet_metal.sheet_metal_part,
        lambda: {"shape": tray(), "density": 7850},
    ),
    (
        "cad.flat_pattern_file",
        "Flat pattern as DXF",
        CAD,
        "Geometry",
        sheet_metal.flat_pattern_file,
        lambda: {"shape": tray()},
    ),
    (
        "cad.part_strength",
        "Strength and heat on the part",
        CAD,
        "Simulation",
        in_helper(part_strength.part_strength, 300),
        lambda: {**_bracket(), "check": False, "fields": False},
    ),
    (
        "cad.part_numbers",
        "Strength numbers of one design",
        CAD,
        "Simulation",
        in_helper(part_search.part_numbers, 120),
        _bracket,
    ),
    ("cad.material_list", "Materials for strength and heat", CAD, "Data", part_strength.material_list, dict),
    (
        "ai.part_search",
        "Design search on the strength of a part",
        CAD,
        "Intelligence",
        in_helper(part_search.search_part, 900),
        _search,
    ),
    (
        "cad.part_from_words",
        "Part from a description by fixed rules",
        CAD,
        "Geometry",
        part_words.describe_part,
        lambda: {"text": part_words.EXAMPLES[0]},
    ),
    (
        "ai.learn_estimate",
        "Learn a quick estimate from strength runs",
        CAD,
        "Intelligence",
        in_helper(quick_estimate.learn_estimate, 900),
        _learn,
    ),
    (
        "ai.quick_estimate",
        "Quick estimate of stress and movement",
        CAD,
        "Intelligence",
        quick_estimate.estimate,
        quick_estimate.example_model,
    ),
    (
        "ai.find_features",
        "Find holes, pockets and ribs on a part",
        CAD,
        "Intelligence",
        in_helper(learned_shapes.recognise, 60),
        lambda: {"document": plate()},
    ),
    (
        "ai.similar_parts",
        "Similar parts among the stored ones",
        CAD,
        "Intelligence",
        in_helper(learned_shapes.similar_parts, 120),
        lambda: {
            "document": plate(),
            "others": [{"id": "a", "document": pin()}, {"id": "b", "document": plate("Other", 7)}],
        },
    ),
    (
        "ai.propose_mates",
        "Mates that two parts most likely need",
        CAD,
        "Intelligence",
        learned_shapes.propose_mates,
        lambda: {"a": {"document": plate()}, "b": {"document": pin()}},
    ),
]
