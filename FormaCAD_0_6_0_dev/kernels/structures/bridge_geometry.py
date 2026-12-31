"""Bridge grillage model generator and conservative rectangular deck loading."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, integer, vector, index_hash
from kernels.structures.advanced_frame import extended_model
from kernels.structures.engine import plain


def bridge_grillage(
    span_lengths: "_sl_typing.Any",
    beam_offsets: "_sl_typing.Any",
    subdivisions: "int",
    material: "_sl_typing.Any",
    longitudinal_section: "_sl_typing.Any",
    cross_section: "_sl_typing.Any",
    pressure: "float | int" = 0.0,
) -> "_sl_typing.Any":
    require(isinstance(span_lengths, list) and 1 <= len(span_lengths) <= 30, "Span count")
    spans = vector(span_lengths, len(span_lengths), "spans", 0.1, 1e4)
    require(isinstance(beam_offsets, list) and 2 <= len(beam_offsets) <= 60, "Beam line count")
    y = np.array(vector(beam_offsets, len(beam_offsets), "beam offsets", -1e4, 1e4))
    require(np.all(np.diff(y) > 0), "Offsets must increase")
    n = integer(subdivisions, "subdivisions per span", 1, 30)
    x = np.r_[
        0,
        np.concatenate([np.linspace(sum(spans[:i]), sum(spans[: i + 1]), n + 1)[1:] for i in range(len(spans))]),
    ]
    require(len(x) * len(y) <= 1800, "Grillage node limit")
    p = num(pressure, "downward pressure", 0, 1e9)
    nodes = []
    members = []
    nodal = []
    ID = lambda i, j: f"N{i}.{j}"
    support = set(range(0, len(x), n))
    w = np.zeros((len(x), len(y)))
    for i in range(len(x) - 1):
        for j in range(len(y) - 1):
            w[i : i + 2, j : j + 2] += p * (x[i + 1] - x[i]) * (y[j + 1] - y[j]) / 4
    for i, a in enumerate(x):
        for j, b in enumerate(y):
            # Vertical bearing at each girder support; only one longitudinal end fixes x.
            f = [i == 0 and j == 0, i in support and j == 0, i in support, False, False, False]
            nodes.append({"id": ID(i, j), "xyz": [float(a), float(b), 0.0], "fix": f})
            if w[i, j]:
                nodal.append({"node": ID(i, j), "f": [0, 0, -float(w[i, j]), 0, 0, 0]})
            if i + 1 < len(x):
                members.append(
                    {
                        "id": f"L{i}.{j}",
                        "i": ID(i, j),
                        "j": ID(i + 1, j),
                        "material": material["id"],
                        "section": longitudinal_section["id"],
                        "ref": [0, 0, 1],
                    }
                )
            if j + 1 < len(y):
                members.append(
                    {
                        "id": f"T{i}.{j}",
                        "i": ID(i, j),
                        "j": ID(i, j + 1),
                        "material": material["id"],
                        "section": cross_section["id"],
                        "ref": [0, 0, 1],
                    }
                )
    require(longitudinal_section["id"] != cross_section["id"], "Separate section IDs required")
    model = extended_model(
        {
            "name": "Bridge grillage",
            "units": "SI",
            "nodes": nodes,
            "members": members,
            "materials": [material],
            "sections": [longitudinal_section, cross_section],
            "cases": [{"id": "DECK", "nodal": nodal}],
        }
    )
    return plain(
        {
            "model": model,
            "deck_x_m": x,
            "deck_y_m": y,
            "support_stations_m": x[sorted(support)],
            "total_deck_load_N": w.sum(),
            "model_sha256": index_hash(model),
            "scope": "Orthogonal continuous beam grillage, tributary deck pressure with explicit point-bearing boundary approximation. No deck shell or vehicle dynamic interaction.",
        }
    )


def bridge_lane_load(grid: "_sl_typing.Any", positions: "_sl_typing.Any", axles: "_sl_typing.Any") -> "_sl_typing.Any":
    # Each axle defined by longitudinal offset, transverse offset relative to lane
    # centre, and vertical load. Bilinear distribution preserves force and first moments.
    x = np.array(grid["deck_x_m"], float)
    y = np.array(grid["deck_y_m"], float)
    require(
        x.ndim == y.ndim == 1
        and 2 <= len(x) <= 1000
        and 2 <= len(y) <= 1000
        and np.isfinite(x).all()
        and np.isfinite(y).all()
        and np.all(np.diff(x) > 0)
        and np.all(np.diff(y) > 0),
        "Invalid grid",
    )
    require(
        isinstance(positions, list)
        and 1 <= len(positions) <= 300
        and isinstance(axles, list)
        and 1 <= len(axles) <= 100,
        "Position/axle limit",
    )
    axle = [
        (
            num(a["offset_m"], "longitudinal offset", 0, 1e4),
            num(a["lateral_offset_m"], "lateral offset", -1e4, 1e4),
            num(a["force_N"], "downward axle", 0, 1e12),
        )
        for a in axles
    ]
    out = []
    for pos in positions:
        px, py = vector(pos, 2, "lane origin")
        forces = {}
        expected = np.zeros(3)
        for off, lat, P in axle:
            a = px - off
            b = py + lat
            if not (x[0] <= a <= x[-1] and y[0] <= b <= y[-1]):
                continue
            i = min(len(x) - 2, np.searchsorted(x, a, side="right") - 1)
            j = min(len(y) - 2, np.searchsorted(y, b, side="right") - 1)
            u = (a - x[i]) / (x[i + 1] - x[i])
            v = (b - y[j]) / (y[j + 1] - y[j])
            expected += P * np.array([1, a, b])
            for ii, jj, w in (
                (i, j, (1 - u) * (1 - v)),
                (i + 1, j, u * (1 - v)),
                (i, j + 1, (1 - u) * v),
                (i + 1, j + 1, u * v),
            ):
                key = (ii, jj)
                forces[key] = forces.get(key, 0) + P * w
        obtained = sum((P * np.array([1, x[i], y[j]]) for (i, j), P in forces.items()), np.zeros(3))
        out.append(
            {
                "position_m": pos,
                "nodal": [{"node": f"N{i}.{j}", "f": [0, 0, -P, 0, 0, 0]} for (i, j), P in forces.items()],
                "force_first_moment_residual": obtained - expected,
            }
        )
    return plain(
        {
            "load_cases": out,
            "scope": "Bilinear static lane force transfer to orthogonal grillage node coordinates; no wheel contact pressure or code vehicle defaults.",
        }
    )
