"""51 explicitly mapped sector demonstrators; not certified production designs."""

from pathlib import Path
from .core import digest, integer

# Shape archetypes, dimensional fixtures and machining feature patterns, one per declared BRD sector.
# Dimensions are synthetic test inputs (mm), not industry standards.
DESIGNS = [
    ("rib", 90, 45, 8),
    ("rail", 120, 25, 10),
    ("housing", 70, 60, 18),
    ("housing", 85, 65, 24),
    ("tray", 110, 75, 12),
    ("bracket", 110, 45, 15),
    ("plate", 150, 90, 10),
    ("flange", 90, 90, 18),
    ("rail", 150, 34, 14),
    ("flange", 70, 70, 15),
    ("shaft", 70, 40, 22),
    ("plate", 95, 55, 12),
    ("jaw", 60, 30, 14),
    ("mould", 85, 70, 24),
    ("mould", 90, 60, 22),
    ("housing", 80, 60, 20),
    ("bracket", 85, 42, 24),
    ("tray", 95, 70, 5),
    ("shaft", 50, 35, 18),
    ("plate", 48, 40, 8),
    ("bracket", 140, 80, 24),
    ("rib", 90, 80, 14),
    ("flange", 95, 95, 24),
    ("plate", 120, 85, 18),
    ("housing", 110, 80, 28),
    ("bracket", 90, 60, 14),
    ("flange", 110, 110, 20),
    ("rail", 105, 35, 8),
    ("flange", 100, 100, 22),
    ("tray", 70, 50, 8),
    ("plate", 125, 65, 20),
    ("flange", 80, 80, 15),
    ("bracket", 115, 60, 12),
    ("tray", 90, 55, 8),
    ("jaw", 55, 25, 7),
    ("shaft", 36, 30, 12),
    ("plate", 44, 32, 7),
    ("shaft", 44, 30, 12),
    ("flange", 60, 60, 12),
    ("plate", 65, 65, 8),
    ("housing", 80, 55, 12),
    ("housing", 88, 50, 14),
    ("shaft", 46, 35, 14),
    ("plate", 60, 50, 8),
    ("tray", 100, 60, 9),
    ("plate", 115, 55, 10),
    ("shaft", 35, 28, 6),
    ("rib", 80, 40, 9),
    ("shaft", 65, 32, 12),
    ("flange", 75, 75, 12),
    ("bracket", 110, 50, 15),
]


def profiles():
    rows = [line.split("|") for line in Path(__file__).with_name("sectors51.txt").read_text().splitlines()]
    return [
        dict(
            zip(
                (
                    "industry",
                    "asset",
                    "geometry",
                    "assembly",
                    "material",
                    "conditions",
                    "tolerance",
                    "physics",
                    "route",
                    "fixture",
                    "toolpath",
                    "special",
                    "inspection",
                    "operations",
                    "risk",
                ),
                row,
            ),
            id=i,
        )
        for i, row in enumerate(rows, 1)
    ]


def example(industry_id):
    i = integer(industry_id, "industry", 1, 51)
    p = profiles()[i - 1]
    kind, w, d, h = DESIGNS[i - 1]
    # Each fixture keeps a planar machining feature. Real sector-specific products require real CAD and specs.
    features = [{"id": "base", "op": "base", "shape": {"type": "box", "width": w, "depth": d, "height": h}}]
    r = min(d, w) * 0.055
    holes = [[w * 0.22, d * 0.25], [w * 0.78, d * 0.75]]
    cut_depth = h * 0.4
    if kind in ("housing", "tray", "mould"):
        pw, pd = w * 0.54, d * 0.48
        px, py = w * 0.23, d * 0.26
        features.append(
            {
                "id": "recess",
                "op": "cut",
                "shape": {"type": "box", "width": pw, "depth": pd, "height": cut_depth, "at": [px, py, h - cut_depth]},
            }
        )
        op = {
            "strategy": "zigzag",
            "boundary": [[px, py], [px + pw, py], [px + pw, py + pd], [px, py + pd]],
            "depth": h - cut_depth,
            "stepdown": max(0.1, cut_depth / 2),
            "stepover": r * 0.8,
        }
    elif kind in ("flange", "shaft"):
        # circular central through-hole on a rectangular machining coupon
        holes = [[w / 2, d / 2]]
        r = min(d, w) * 0.10
        op = {"strategy": "drill", "holes": holes, "depth": 0, "stepdown": max(0.2, h / 2)}
        features.append(
            {"id": "bore", "op": "cut", "shape": {"type": "cylinder", "radius": r, "height": h, "at": [*holes[0], 0]}}
        )
    else:
        if kind in ("rib", "bracket"):
            vertices = [[w * 0.35, d * 0.35], [w * 0.65, d * 0.35], [w * 0.5, d * 0.7]]
            features.append(
                {"id": "lightening", "op": "cut", "shape": {"type": "extrude", "points": vertices, "height": h}}
            )
        for j, xy in enumerate(holes):
            features.append(
                {
                    "id": f"hole{j + 1}",
                    "op": "cut",
                    "shape": {"type": "cylinder", "radius": r, "height": h, "at": [*xy, 0]},
                }
            )
        op = {"strategy": "drill", "holes": holes, "depth": 0, "stepdown": max(0.2, h / 2)}
    model = {
        "name": p["asset"] + " synthetic fixture",
        "industry": i,
        "features": features,
        "pmi": [{"id": "width", "nominal_mm": w, "lower_mm": w - 0.1, "upper_mm": w + 0.1, "datum": "A"}],
        "mesh_tolerance": 0.25,
    }
    job = {
        "name": model["name"],
        "industry": i,
        "source_model_sha256": digest(model),
        "stock": [[0, 0, 0], [w, d, h]],
        "machine": [[-50, -50, -30], [w + 50, d + 50, h + 120]],
        "safe_z": h + 10,
        "tool_diameter": 2 * r,
        "tool_length": h + 20,
        "holder_length": 30,
        "holder_radius": r * 1.8,
        "feed": 250,
        "rapid": 1500,
        "rpm": 3000,
        "operations": [op],
        "fixtures": [],
    }
    return {
        "profile": p,
        "cad": model,
        "cam": job,
        "scope": "synthetic geometry and manufacturing demonstrator, not actual qualified component",
        "coverage": {
            "CAD": "representative fixture",
            "CAM": "one representative planar operation",
            "special_process": "requirements context only",
        },
    }
