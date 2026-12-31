"""Registry entries for the 0.3 workflows. Every entry has a small runnable example."""

from __future__ import annotations
import math
from .core import clean
from . import (
    identity,
    dependency_graph as dg,
    sketch_solver as sk,
    collaboration as co,
    associative_cam as ac,
    surface_fill as sfl,
    trajectory_filter as tf,
    machine_twin as mw,
    five_axis as fa,
    controller_posts as cp,
    tool_library as tl,
)
from . import (
    residual_stock as rs,
    adaptive_clearing as acl,
    force_calibration as fc,
    inspection_depth as ins,
    routing_networks as rn,
    design_rules as dr,
    product_structure as ps,
    scan_global as sg,
    surface_fairing as sf,
    sheet_network as sn,
)
from . import (
    model_service as msv,
    principles as prin,
    model_selector as ms,
    national_codes as nc,
    frame_detailing as fd,
    neutral_exchange as ne,
    multibody as mb,
    scallop_paths as sp,
    turning_tools as tt,
    thin_cutting as tc,
    robot_cell as rc,
    powder_bed as pb,
    shop_workflow as sw,
    coupled_physics as cx,
    engineering_bridge as eb,
    assurance as av,
)

CAD, CAM, BOTH = ("cad",), ("cam",), ("cad", "cam")


def _part(x=20, w=60):
    return {
        "features": [
            {"id": "B", "op": "base", "shape": {"type": "box", "width": w, "depth": 40, "height": 20}},
            {"id": "H", "op": "cut", "shape": {"type": "cylinder", "radius": 4, "height": 20, "at": [x, 20, 0]}},
        ]
    }


def _selector():
    """Twist of a tapered drive shaft: the upgrade adds the softer steel at working temperature."""
    return {
        "operation": "science.stored_model",
        "payload": {"model_id": "UC10000", "discipline": "engineering", "inputs": {"L": 2.0}},
        "reference": 0.0042,
        "opt_in": True,
    }


def _plan_selector():
    from .industry import example as sector

    e = sector(11)
    return {"payload": {"document": e["cad"], "job": e["cam"]}, "limits": {"max_stepdown_mm": 22}, "opt_in": True}


def _rounded():
    return {
        "features": [
            {"id": "B", "op": "base", "shape": {"type": "box", "width": 40, "depth": 30, "height": 20}},
            {"id": "R", "op": "fillet", "radius": 6, "edges": [["B/x+", "B/z+"]]},
        ]
    }


def _cube(k, c, v=(0, 0, 0)):
    return {
        "id": k,
        "mass_kg": 1,
        "inertia_kg_mm2": [[66.7, 0, 0], [0, 66.7, 0], [0, 0, 66.7]],
        "center": c,
        "velocity_mm_s": list(v),
        "hull": _boxv([-10, -10, -10], [10, 10, 10]),
    }


def _boxv(lo, hi):
    return [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]


def _box(k, w, d, h):
    return {
        "id": k,
        "op": "base",
        "shape": {"type": "box", "width": {"$expr": w}, "depth": {"$expr": d}, "height": {"$expr": h}},
    }


def _graph():
    return {
        "parts": [
            {
                "id": "plate",
                "dimensions": {"w": {"value": 50, "unit": "mm"}, "t": {"value": 5, "unit": "mm"}},
                "features": [_box("B", "w", "w", "t")],
            },
            {
                "id": "lid",
                "dimensions": {
                    "size": {"measure": {"part": "plate", "property": "x_size"}},
                    "play": {"value": 0.5, "unit": "mm"},
                    "W": {"expr": "lid.size-2*lid.play", "unit": "mm"},
                },
                "features": [_box("B", "W", "W", "play")],
            },
        ]
    }


def _sketch():
    return {
        "entities": [
            {"id": "a", "kind": "line", "start": [0, 0], "end": [9, 1]},
            {"id": "b", "kind": "line", "start": [10, 0], "end": [10, 8]},
            {"id": "s", "kind": "spline", "controls": [[10, 8], [10, 11], [8, 15], [3, 15]]},
        ],
        "constraints": [
            {"kind": "fix", "a": {"entity": "a", "point": "start"}, "value": [0, 0]},
            {"kind": "horizontal", "entity": "a"},
            {"kind": "length", "entity": "a", "value": 10},
            {"kind": "join_g0", "a": ["a", "end"], "b": ["b", "start"]},
            {"kind": "perpendicular", "a": "a", "b": "b"},
            {"kind": "length", "entity": "b", "value": 8},
            {"kind": "join_g2", "a": ["b", "end"], "b": ["s", "start"]},
        ],
    }


def _twin():
    q = [{"X": 0, "C": 0, "Z": 20}, {"X": 0, "C": 180, "Z": 20}, {"X": 60, "C": 180, "Z": 20}]
    return {
        "axes": [
            {"id": "X", "kind": "linear", "axis": [1, 0, 0], "limits": [-500, 500]},
            {"id": "C", "parent": "X", "kind": "rotary", "axis": [0, 0, 1], "limits": [-360, 360]},
            {"id": "Z", "kind": "linear", "axis": [0, 0, 1], "limits": [-500, 500]},
        ],
        "bodies": [
            {"id": "part", "on": "C", "vertices": _boxv([-50, -5, 0], [50, 5, 20])},
            {"id": "tool", "on": "Z", "vertices": [[0, 30, 10], [0, 30, 100]], "radius_mm": 5},
        ],
        "positions": q,
        "required_clearance_mm": 1,
        "expected_bodies": ["part", "tool"],
    }


_TOOLS = {"d8": {"diameter_mm": 8}, "e10": {"diameter_mm": 10}}
_OPSET = [
    {"id": "face", "strategy": "face", "faces": ["B/z+"], "tool": "e10"},
    {"id": "hole", "strategy": "drill", "faces": ["H/cylinder"], "tool": "d8", "after": ["face"]},
    {"id": "side", "strategy": "contour", "faces": ["B/y-"], "tool": "e10"},
]


def _assoc():
    s = [[0, 0, 0], [60, 40, 20]]
    return {
        "before": _part(),
        "after": _part(25),
        "binding": ac.bind_operations(_part(), _OPSET, _TOOLS, [], s),
        "tools": _TOOLS,
        "fixtures": [],
        "stock": s,
    }


def _nc(k):
    return {
        "controller": k,
        "operations": [
            {"op": "wcs", "index": 1},
            {"op": "tool", "number": 1, "radius_mm": 4, "length_mm": 60},
            {"op": "spindle", "rpm": 3000},
            {"op": "coolant", "on": True},
            {"op": "rapid", "to": [0, 0, 20]},
            {"op": "cycle", "kind": "peck", "points": [[10, 10], [30, 10]], "r": 2, "z": -12, "q": 4, "f": 150},
            {"op": "cycle", "kind": "tap", "points": [[50, 10]], "r": 4, "z": -8, "pitch": 1.25},
            {"op": "rapid", "to": [0, 0, 2]},
            {"op": "feed", "to": [0, 0, -1], "f": 200},
            {"op": "feed", "to": [50, 0, -1], "f": 600},
            {"op": "arc", "to": [60, 10, -1], "center": [50, 10], "cw": False, "f": 500},
            {"op": "rapid", "to": [60, 10, 20]},
            {"op": "end"},
        ],
    }


def _lib():
    return [
        {
            "id": "E10",
            "revision": 1,
            "type": "tool",
            "source": "example values, not vendor data",
            "data": {
                "kind": "flat",
                "diameter_mm": 10,
                "flute_length_mm": 25,
                "overall_length_mm": 80,
                "shank_diameter_mm": 10,
                "flutes": 4,
                "max_rpm": 20000,
            },
            "materials": [{"material": "AW-6061", "vc_m_min": [200, 500], "fz_mm": [0.03, 0.1]}],
        },
        {
            "id": "ER32",
            "revision": 1,
            "type": "holder",
            "data": {"interface": "BT40", "bore_mm": 10, "gauge_length_mm": 70, "diameter_mm": 50, "max_rpm": 15000},
        },
    ]


def _pocket():
    P = [[10.0 if i < 4 or j < 4 or i > 25 or j > 25 else 0.0 for j in range(30)] for i in range(30)]
    return {
        "part": P,
        "stock": 10.0,
        "tools": [{"id": "D12", "radius_mm": 6}, {"id": "D4", "radius_mm": 2}],
        "step_down_mm": 5,
        "cell_mm": 1,
    }


_FC = dict(ktc=1800.0, krc=700.0, kac=300.0, kte=25.0, kre=30.0, kae=5.0)


def _force_tests():
    out = []
    for k, fz in enumerate((0.04, 0.07, 0.1, 0.14)):
        for e in ([0, 180], [90, 180], [120, 180]):
            c = {
                "flutes": 4,
                "axial_depth_mm": 2.0 + k % 3,
                "feed_per_tooth_mm": fz,
                "engagement_deg": e,
                "cutting_speed_m_min": 150.0,
            }
            out.append(
                {
                    **c,
                    "mean_force_N": [
                        float(v) + (0.5 if i % 2 else -0.5) for i, v in enumerate(fc._basis(c) @ list(_FC.values()))
                    ],
                }
            )
    return {"tests": out}


def _feeds():
    return {
        "calibration": clean(fc.calibrate_forces(**_force_tests())),
        "segments": [
            {"length_mm": 50, "axial_depth_mm": 3.0, "engagement_deg": [120, 180]},
            {"length_mm": 50, "axial_depth_mm": 3.0, "engagement_deg": [0, 180]},
        ],
        "tool": {
            "flutes": 4,
            "diameter_mm": 10,
            "sections": [{"length_mm": 25, "diameter_mm": 8}, {"length_mm": 10, "diameter_mm": 10}],
        },
        "rpm": 4775,
        "limits": {"deflection_mm": 0.06, "power_kW": 5},
    }


_DAT = {
    "primary": [[0, 0, 0], [100, 0, 0], [0, 80, 0], [100, 80, 0]],
    "secondary": [[10, 0, 5], [90, 0, 5]],
    "tertiary": [[0, 40, 5]],
}


def _harness():
    return {
        "nodes": [
            {"id": "A", "at": [0, 0, 0]},
            {"id": "J", "at": [300, 0, 0]},
            {"id": "B", "at": [300, 400, 0]},
            {"id": "C", "at": [600, 0, 100]},
        ],
        "branches": [
            {"id": "b1", "a": "A", "b": "J"},
            {"id": "b2", "a": "J", "b": "B"},
            {"id": "b3", "a": "J", "b": "C"},
        ],
        "connectors": [
            {"id": "X1", "node": "A", "pins": [{"id": 1, "max_A": 20}, {"id": 2, "max_A": 20}]},
            {"id": "X2", "node": "B", "pins": [{"id": 1}]},
            {"id": "X3", "node": "C", "pins": [{"id": 1, "required": True}]},
        ],
        "wires": [
            {
                "id": "w1",
                "net": "P",
                "from": ["X1", 1],
                "to": ["X2", 1],
                "type": "1.5",
                "current_A": 8,
                "max_drop_V": 0.5,
            },
            {"id": "w2", "net": "G", "from": ["X1", 2], "to": ["X3", 1], "type": "1.5", "current_A": 6},
        ],
        "limits": {"ambient_C": 40, "bundle_derating": {"1": 1, "2": 0.8, "4": 0.65}},
        "wire_types": {
            "1.5": {
                "area_mm2": 1.5,
                "ampacity_A": 18,
                "max_C": 105,
                "rated_ambient_C": 30,
                "resistance_ohm_km": 13.3,
                "outer_diameter_mm": 2.4,
            }
        },
    }


def _flanges():
    return [
        {"id": "a", "parent": "base", "edge": "x+", "length_mm": 30, "radius_mm": 2, "angle_deg": 90},
        {"id": "b", "parent": "base", "edge": "x-", "length_mm": 30, "radius_mm": 2, "angle_deg": 90},
        {"id": "c", "parent": "a", "edge": "y+", "length_mm": 15, "radius_mm": 2, "angle_deg": 90},
        {
            "id": "d",
            "parent": "base",
            "edge": "y+",
            "offset_mm": 20,
            "width_mm": 40,
            "length_mm": 20,
            "radius_mm": 2,
            "angle_deg": -90,
        },
    ]


def _items():
    return [
        {
            "id": "unit",
            "children": [
                {"id": "engine", "quantity": 1, "when": "drive=='petrol'"},
                {"id": "motor", "quantity": 2, "when": "drive=='electric'"},
                {"id": "kit", "quantity": 1},
            ],
        },
        {"id": "engine", "mass_kg": 100},
        {"id": "motor", "mass_kg": 40, "lead_days": 5, "children": [{"id": "bolt", "quantity": 4}]},
        {"id": "kit", "source": "phantom", "children": [{"id": "bolt", "quantity": 3}]},
        {
            "id": "bolt",
            "source": "buy",
            "supplier": "Example supplier",
            "supplier_part": "M8x20",
            "pack": 50,
            "mass_kg": 0.01,
        },
    ]


def _cloud(n, seed, shift=False):
    import numpy as np

    r = np.random.default_rng(seed)
    out = []

    def face(o, a, b, k):
        q = r.random((k, 2))
        out.append(np.array(o) + q[:, :1] * np.array(a) + q[:, 1:] * np.array(b))

    for lo, s in (([0, 0, 0], [60, 40, 20]), ([5, 5, 20], [20, 12, 15]), ([40, 20, 20], [10, 15, 8])):
        for i in range(3):
            a = [0] * 3
            b = [0] * 3
            j, k = [q for q in range(3) if q != i]
            a[j] = s[j]
            b[k] = s[k]
            for t in (0, s[i]):
                if lo[2] and i == 2 and t == 0:
                    continue
                o = list(lo)
                o[i] += t
                face(o, a, b, max(4, int(n * s[j] * s[k] / 9000)))
    P = np.vstack(out)
    if shift:
        P = P @ mw._rot(np.array([0.36, 0.48, 0.8]), 1.1).T + [15, -7, 30]
    return P.round(4).tolist()


def _grid():
    return {
        "points": [
            [[4.0 * i, 3.0 * j, 2 * math.sin(0.3 * i) * math.cos(0.25 * j)] for j in range(13)] for i in range(16)
        ],
        "patches_u": 3,
        "patches_v": 2,
    }


def _dome():
    V = [
        [10 * math.sin(a) * math.cos(b), 10 * math.sin(a) * math.sin(b), 10 * math.cos(a)]
        for a in [math.pi * i / 8 for i in range(1, 8)]
        for b in [math.pi * j / 6 for j in range(12)]
    ] + [[0, 0, 10.0], [0, 0, -10.0]]
    F = []
    for i in range(6):
        for j in range(12):
            a, b, c, d = i * 12 + j, i * 12 + (j + 1) % 12, (i + 1) * 12 + j, (i + 1) * 12 + (j + 1) % 12
            F += [[a, c, b], [b, c, d]]
    for j in range(12):
        F += [[84, j, (j + 1) % 12], [85, 72 + (j + 1) % 12, 72 + j]]
    return {"vertices": V, "faces": F}


_FR = [
    {"id": 1, "at": [0, 0, 0]},
    {"id": 2, "at": [0, 0, 3000]},
    {"id": 3, "at": [4000, 0, 3000]},
    {"id": 4, "at": [4000, 0, 0]},
]
_ME = [
    {"id": "c1", "a": 1, "b": 2, "section": "HEA200"},
    {"id": "b1", "a": 2, "b": 3, "section": "HEA200"},
    {"id": "c2", "a": 4, "b": 3, "section": "HEA200"},
]
_ASM = {
    "parts": {
        "plate": {"document": _part(), "colour": [1, 0, 0]},
        "pin": {
            "document": {
                "features": [{"id": "P", "op": "base", "shape": {"type": "cylinder", "radius": 3, "height": 30}}]
            },
            "colour": [0, 0.5, 1],
        },
    },
    "assembly": {
        "id": "top",
        "children": [
            {"part": "plate", "name": "base"},
            {
                "assembly": {"id": "sub", "children": [{"part": "pin", "name": "pin1", "translation": [5, 0, 0]}]},
                "name": "group1",
                "translation": [100, 0, 0],
                "angle_deg": 90,
            },
        ],
    },
}
_PMI = {
    "document": _part(),
    "datums": {"A": "B/z-", "B": "B/x-"},
    "tolerances": [
        {"id": "t1", "kind": "position", "face": "H/cylinder", "value_mm": 0.1, "datums": ["A", "B"], "modifier": "M"},
        {"id": "t2", "kind": "flatness", "face": "B/z-", "value_mm": 0.02},
    ],
    "dimensions": [{"face": "H/cylinder", "value_mm": 8.0, "upper_mm": 0.05, "lower_mm": 0.0}],
}
_I = [[100, 0, 0], [0, 100, 0], [0, 0, 100]]


def _gears():
    return {
        "bodies": [
            {"id": "g1", "mass_kg": 1, "inertia_kg_mm2": _I, "center": [0, 0, 0]},
            {"id": "g2", "mass_kg": 1, "inertia_kg_mm2": [[400, 0, 0], [0, 400, 0], [0, 0, 400]], "center": [60, 0, 0]},
        ],
        "joints": [
            {"id": "a", "kind": "revolute", "a": None, "b": "g1", "point": [0, 0, 0], "axis": [0, 0, 1], "force": 10},
            {"id": "b", "kind": "revolute", "a": None, "b": "g2", "point": [60, 0, 0], "axis": [0, 0, 1]},
        ],
        "duration_s": 0.05,
        "step_s": 0.001,
        "gears": [{"a": "a", "b": "b", "ratio": -2}],
        "stops": [{"joint": "a", "range": [-1, 0.05]}],
    }


_LATHE = [
    {"op": "tool", "number": 2},
    {"op": "speed", "vc_m_min": 200},
    {"op": "coolant", "on": True},
    {"op": "rapid", "to": [20, 2]},
    {"op": "feed", "to": [18, 2], "f": 0.2},
    {"op": "feed", "to": [18, -10], "f": 0.2},
    {"op": "arc", "to": [20, -12], "center": [20, -10], "cw": True, "f": 0.1},
    {"op": "wait", "mark": 101, "channels": [1, 2]},
    {"op": "speed", "rpm": 800},
    {"op": "rapid", "to": [19, 5]},
    {"op": "thread", "to": [19, -8], "lead": 1.5},
    {"op": "end"},
]


def _kerf():
    return [
        {"speed_mm_min": s, "thickness_mm": h, "kerf_mm": 0.3 - 0.0002 * s + 0.002 * h, "lag_mm": 0.0005 * s}
        for s in (100.0, 150.0, 200.0, 250.0)
        for h in (5.0, 10.0, 15.0, 20.0)
    ]


_RL = [
    {
        "a_mm": a,
        "alpha_deg": al,
        "d_mm": d,
        "offset_deg": o,
        "limits_deg": l,
        "max_speed_deg_s": 200,
        "max_torque_Nm": 600,
        "mass_kg": m,
        "com_mm": [-a / 2, 0, 0],
    }
    for a, al, d, o, l, m in (
        (25, -90, 400, 0, [-170, 170], 30),
        (560, 0, 0, -90, [-120, 120], 25),
        (35, -90, 0, 0, [-120, 155], 15),
        (0, 90, 515, 0, [-185, 185], 6),
        (0, -90, 0, 0, [-119, 119], 4),
        (0, 0, 80, 0, [-350, 350], 1),
    )
]


def _robot():
    return {
        "links": _RL,
        "poses": [{"position": [600, -60 + 20 * i, 300], "axis": [0, 0, -1]} for i in range(7)],
        "speed_mm_s": 100,
        "bodies": [
            {"id": "base", "link": 0, "vertices": [[0, 0, 0], [0, 0, 200]], "radius_mm": 90},
            {"id": "arm", "link": 2, "vertices": [[-420, 0, 0], [0, 0, 0]], "radius_mm": 50},
            {"id": "forearm", "link": 4, "vertices": [[0, -60, 0], [0, -400, 0]], "radius_mm": 45},
            {"id": "tool", "link": "tool", "vertices": [[0, 0, -30], [0, 0, 0]], "radius_mm": 8},
        ],
        "scene": [{"id": "table", "vertices": _boxv([400, -300, 150], [900, 300, 250])}],
        "rotation_samples": 12,
    }


def _calrobot():
    import numpy as np

    r = np.random.default_rng(1)
    T = [{**l, "a_mm": l["a_mm"] + float(r.normal(0, 0.4)), "d_mm": l["d_mm"] + float(r.normal(0, 0.4))} for l in _RL]
    R = rc.Robot(T)
    M = []
    for _ in range(32):
        q = [float(r.uniform(l["limits_deg"][0] * 0.6, l["limits_deg"][1] * 0.6)) for l in _RL]
        M.append({"joints_deg": q, "position_mm": (R.tcp(np.radians(q))[:3, 3] + r.normal(0, 0.02, 3)).tolist()})
    return {"links": _RL, "measurements": M}


def _cubes():
    return [
        {
            "power_W": p,
            "speed_mm_s": v,
            "hatch_mm": 0.1,
            "layer_mm": 0.04,
            "relative_density": 1 - math.exp(-7.2 + 6 * (math.log(p / v / 0.1 / 0.04 / 60)) ** 2),
        }
        for p in (180.0, 220.0, 260.0, 300.0)
        for v in (800.0, 1000.0, 1200.0, 1400.0)
    ]


def _tshape():
    return {
        "features": [
            {"id": "B", "op": "base", "shape": {"type": "box", "width": 10, "depth": 10, "height": 20}},
            {"id": "T", "op": "add", "shape": {"type": "box", "width": 30, "depth": 10, "height": 5, "at": [0, 0, 20]}},
        ]
    }


_WF = {
    "id": "mill",
    "revision": 1,
    "inputs": {"material": {}},
    "steps": [
        {"id": "cut", "kind": "machine", "role": "operator", "program_sha256": "a" * 64},
        {
            "id": "check",
            "kind": "inspect",
            "role": "inspector",
            "after": ["cut"],
            "measure": [{"name": "dia", "unit": "mm", "min": 9.98, "max": 10.02}],
        },
        {"id": "deburr", "kind": "manual", "role": "operator", "after": ["check"], "when": "dia>10.01"},
        {"id": "release", "kind": "approve", "role": "quality", "after": ["deburr"]},
    ],
}


def _heat():
    g = clean(cx.box_mesh([0.05, 0.01, 0.01], [5, 1, 1]))
    n = g["nodes"]
    return {
        **g,
        "material": {
            "conductivity": 50.0,
            "young_Pa": 2e11,
            "poisson": 0.3,
            "expansion": 1.2e-5,
            "density": 7800.0,
            "heat_capacity": 500.0,
        },
        "time_s": 20.0,
        "steps": 5,
        "initial_K": 300.0,
        "fixed_temperature": [[i, 400.0] for i, p in enumerate(n) if p[0] < 1e-9],
        "fixed_displacement": [[i, a, 0.0] for i, p in enumerate(n) if p[0] < 1e-9 for a in (0, 1, 2)],
    }


def _spin():
    g = clean(cx.box_mesh([0.4, 0.1, 0.1], [3, 1, 1]))
    return {
        **g,
        "young_Pa": 1e7,
        "poisson": 0.3,
        "density": 1000.0,
        "time_s": 0.02,
        "steps": 10,
        "velocity": [[-20 * (p[1] - 0.05), 20 * (p[0] - 0.2), 0.0] for p in g["nodes"]],
    }


def _portal():
    return {
        "nodes": [{**n, "at": [v * 1.0 for v in n["at"]]} for n in _FR],
        "members": _ME,
        "supports": [{"node": 1}, {"node": 4}],
        "cases": [
            {"id": "G", "gravity": True, "line": [{"member": "b1", "load_N_mm": [0, 0, -20]}]},
            {"id": "W", "point": [{"node": 2, "force_N": [8000, 0, 0]}]},
        ],
        "combinations": [{"id": "U1", "factors": {"G": 1.35, "W": 1.5}}],
        "material": {"young_MPa": 200000, "grade": "S275"},
        "country": "DE",
    }


def _learn():
    import numpy as np

    r = np.random.default_rng(0)
    g = np.repeat(np.arange(10), 8)
    X = r.uniform(-1, 1, (80, 2))
    y = 2 * X[:, 0] + X[:, 1] ** 2 + r.normal(0, 0.03, 80)
    return {
        "features": X.round(5).tolist(),
        "target": y.round(5).tolist(),
        "groups": g.tolist(),
        "feature_names": ["speed", "feed"],
        "source": {"owner": "example", "sha256": "a" * 64, "consent": True},
        "queries": [[0.2, 0.3], [5, 0]],
    }


def _drift():
    q = _learn()["features"]
    return {"reference": q, "current": [[a, b + 0.8] for a, b in q], "feature_names": ["speed", "feed"]}


def _probe():
    return {"kind": "bore", "nominal": {"center": [10, 20, -5], "diameter_mm": 30, "points": 4}, "ball_radius_mm": 2}


def _probed():
    q = ins.probing_cycle(**_probe())["touches"]
    return {
        "kind": "bore",
        "ball_centers": [[float(v) + s for v, s in zip(t["expected_ball_center"], (0.1, -0.2, 0))] for t in q],
        "directions": clean([t["direction"] for t in q]),
        "ball_radius_mm": 2,
        "uncertainty_mm": 0.002,
    }


def _seg():
    return clean(sg.segment_and_flatten(**_dome()))


ROWS = [
    (
        "cad.persistent_names",
        "Permanent face and feature names",
        BOTH,
        "Geometry",
        lambda document: {"faces": identity.face_names(document)},
        lambda: {"document": _part()},
    ),
    (
        "cad.resolve_references",
        "Follow named faces into a changed model",
        BOTH,
        "Geometry",
        identity.resolve_references,
        lambda: {"before": _part(), "after": _part(25)},
    ),
    (
        "cad.dependency_graph",
        "Unit-checked dimension graph with minimal rebuild",
        BOTH,
        "Geometry",
        dg.evaluate_graph,
        _graph,
    ),
    (
        "cad.sketch_solver",
        "Sketch solver with splines, curvature joins, diagnosis and drag",
        CAD,
        "Geometry",
        sk.solve_sketch,
        _sketch,
    ),
    (
        "cad.three_way_merge",
        "Three-way merge of design documents",
        BOTH,
        "Data",
        co.merge_documents,
        lambda: {"base": _part(), "ours": _part(20, 70), "theirs": _part(25)},
    ),
    (
        "cad.pipe_network",
        "Branched pipe network with fittings, pressure and flow loss",
        CAD,
        "Geometry",
        rn.pipe_network,
        lambda: {
            "source": [0, 0, 0],
            "terminals": [
                {"id": "T1", "at": [1000, 0, 0], "flow_m3_h": 2},
                {"id": "T2", "at": [600, 500, 200], "flow_m3_h": 1},
            ],
            "outer_diameter_mm": 50,
            "wall_mm": 3,
            "bend_radius_mm": 75,
            "obstacles": [[[400, -200, -200], [500, 200, 200]]],
            "clearance_mm": 20,
            "bounds": [[-300, -800, -800], [1300, 800, 800]],
            "grid_mm": 100,
            "design": {"pressure_MPa": 2, "allowable_MPa": 138},
            "fluid": {"density_kg_m3": 1000, "viscosity_Pa_s": 0.001},
        },
    ),
    (
        "cad.harness_engineering",
        "Harness netlist, ampacity, voltage drop and board layout",
        CAD,
        "Geometry",
        rn.harness,
        _harness,
    ),
    (
        "cad.design_rules",
        "Company design rules with measured witnesses",
        BOTH,
        "Quality",
        dr.run_rules,
        lambda: {
            "document": _part(),
            "rule_set": {
                "owner": "example",
                "version": "1",
                "rules": [
                    {"id": "wall", "require": "min_wall_mm>=2.5"},
                    {"id": "hole", "require": "max_hole_depth_ratio<=5", "severity": "warning"},
                    {"id": "cast", "when": "process=='casting'", "require": "min_draft_deg>=1"},
                ],
            },
            "properties": {"process": "milling"},
        },
    ),
    (
        "cad.gdt_check",
        "Semantic check of datums and tolerances",
        BOTH,
        "Quality",
        dr.check_gdt,
        lambda: {k: _PMI[k] for k in ("document", "datums", "tolerances")},
    ),
    (
        "cad.variant_bom",
        "Variant bill of materials with purchased parts",
        BOTH,
        "Data",
        ps.explode,
        lambda: {"items": _items(), "root": "unit", "options": {"drive": "electric"}, "quantity": 10},
    ),
    (
        "cad.bom_reconcile",
        "Engineering against manufacturing bill of materials",
        BOTH,
        "Data",
        ps.reconcile,
        lambda: {
            "engineering": clean(ps.explode(_items(), "unit", {"drive": "electric"})),
            "manufacturing": clean(ps.explode(_items(), "unit", {"drive": "petrol"})),
        },
    ),
    (
        "cad.where_used",
        "Where an item is used",
        BOTH,
        "Data",
        ps.where_used,
        lambda: {"items": _items(), "item": "bolt"},
    ),
    (
        "cad.erp_export",
        "Material master and BOM tables for ERP",
        BOTH,
        "Data",
        ps.erp_export,
        lambda: {
            "bom": clean(ps.explode(_items(), "unit", {"drive": "electric"})),
            "items": _items(),
            "plant": "P1",
            "revision": "A",
        },
    ),
    (
        "cad.global_registration",
        "Scan alignment without a start position",
        BOTH,
        "Reverse engineering",
        sg.register_global,
        lambda: {"observed": _cloud(700, 1), "reference": _cloud(1800, 2, True), "noise_mm": 0.02, "trials": 2500},
    ),
    (
        "cad.mesh_charts",
        "Automatic charts and flattening of curved meshes",
        CAD,
        "Reverse engineering",
        sg.segment_and_flatten,
        _dome,
    ),
    (
        "cad.chart_surfaces",
        "B-spline surface for every chart with seam report",
        CAD,
        "Reverse engineering",
        sg.fit_charts,
        lambda: {"vertices": _dome()["vertices"], "segmentation": _seg(), "controls": 5},
    ),
    (
        "cad.fair_surface",
        "Fair multi-patch surface with exact curvature joins",
        CAD,
        "Geometry",
        sf.fair_patches,
        _grid,
    ),
    (
        "cad.surface_quality",
        "Curvature combs and highlight check",
        CAD,
        "Quality",
        sf.surface_quality,
        lambda: {"patches": clean(sf.fair_patches(**_grid())["patches"])},
    ),
    (
        "cad.fill_region",
        "Smooth closing surface between trimmed faces",
        CAD,
        "Geometry",
        sfl.fill_region,
        lambda: {"document": _rounded(), "remove_faces": ["R/fillet(B/x+|B/z+)"], "continuity": "G1"},
    ),
    (
        "cad.sheet_network",
        "Branched sheet metal: flat pattern, reliefs, bend table",
        BOTH,
        "Geometry",
        sn.sheet_network,
        lambda: {"base_mm": [80, 60], "thickness_mm": 1.5, "flanges": _flanges()},
    ),
    (
        "cad.bend_sequence",
        "Bend order without tool contact",
        BOTH,
        "Manufacturing",
        sn.bend_sequence,
        lambda: {"base_mm": [80, 60], "thickness_mm": 1.5, "flanges": _flanges()},
    ),
    (
        "cad.section_library",
        "Search of 1,506 structural sections",
        CAD,
        "Data",
        fd.section_search,
        lambda: {"family": "IPE", "min_modulus_mm3": 190000, "limit": 3},
    ),
    (
        "cad.frame_detailing",
        "Frame members with mitres, copes and cut lengths",
        CAD,
        "Geometry",
        fd.detail_frame,
        lambda: {
            "nodes": _FR,
            "members": _ME,
            "joints": [
                {"node": 2, "kind": "mitre", "members": ["c1", "b1"]},
                {"node": 3, "kind": "cope", "main": "c2", "members": ["b1"]},
            ],
        },
    ),
    (
        "cad.cut_stock",
        "Stock bars for a cut list",
        BOTH,
        "Manufacturing",
        fd.cut_stock,
        lambda: {
            "pieces": [
                {"id": "a", "section": "HEA200", "cut_length_mm": 3000, "quantity": 3},
                {"id": "b", "section": "HEA200", "cut_length_mm": 2000, "quantity": 4},
            ],
            "bar_length_mm": 6010,
        },
    ),
    (
        "cad.weld_size",
        "Fillet weld size",
        CAD,
        "Simulation",
        fd.weld_size,
        lambda: {
            "length_mm": 200,
            "force_N": [100000, 0, 150000],
            "yield_or_ultimate_MPa": 360,
            "connected_thickness_mm": 12,
        },
    ),
    (
        "cad.frame_code_check",
        "Frame analysis and member design by national equations",
        CAD,
        "Simulation",
        eb.check_frame,
        _portal,
    ),
    (
        "cad.steel_member_code_check",
        "Steel member by the national equations of 26 countries",
        CAD,
        "Simulation",
        nc.steel_member,
        lambda: {
            "profile": "HEB240",
            "country": "BR",
            "yield_MPa": 345,
            "length_mm": 4000,
            "force_N": -500000,
            "moment_Nmm": [0, 60000000, 5000000],
            "shear_N": [0, 40000],
        },
    ),
    (
        "cad.concrete_beam_code_check",
        "Concrete beam reinforcement by national equations",
        CAD,
        "Simulation",
        nc.concrete_beam,
        lambda: {
            "country": "BR",
            "width_mm": 300,
            "depth_mm": 550,
            "cover_mm": 30,
            "moment_Nmm": 2e8,
            "shear_N": 150000,
            "concrete_MPa": 30,
            "steel_MPa": 500,
        },
    ),
    (
        "quality.country_basis",
        "Source and open points of every national equation set",
        BOTH,
        "Quality",
        nc.country_table,
        lambda: {},
    ),
    (
        "ai.model_selector",
        "Core model unless an upgrader is measurably better",
        BOTH,
        "Intelligence",
        ms.select_model,
        _selector,
    ),
    (
        "cam.plan_selector",
        "Core machining plan unless a verified faster plan exists",
        CAM,
        "Manufacturing",
        ms.select_plan,
        _plan_selector,
    ),
    (
        "science.flow_case",
        "Native flow and flow-structure cases",
        BOTH,
        "Simulation",
        eb.run_flow_case,
        lambda: {"case": "power_law_pipe"},
    ),
    (
        "cad.step_assembly",
        "STEP AP242 assembly with read-back comparison",
        BOTH,
        "Data",
        ne.export_assembly,
        lambda: _ASM,
    ),
    (
        "cad.step_assembly_read",
        "Read names, colours and positions from STEP",
        BOTH,
        "Data",
        ne.import_assembly,
        lambda: {"step_base64": ne.export_assembly(**_ASM)["step_base64"]},
    ),
    ("cad.semantic_pmi", "Machine-readable tolerances in STEP AP242", BOTH, "Data", ne.export_pmi, lambda: _PMI),
    (
        "cad.format_matrix",
        "Supported and refused exchange formats",
        BOTH,
        "Data",
        ne.format_matrix,
        lambda: {"name": "JT"},
    ),
    (
        "cad.multibody_dynamics",
        "Mechanism dynamics with gears, stops and contact",
        BOTH,
        "Simulation",
        mb.simulate_multibody,
        _gears,
    ),
    (
        "cad.contact_dynamics",
        "Bodies in contact with friction",
        BOTH,
        "Simulation",
        mb.simulate_multibody,
        lambda: {
            "bodies": [_cube("a", [0, 0, 10], [300, 0, 0])],
            "joints": [],
            "duration_s": 0.12,
            "step_s": 0.001,
            "contact_pairs": [{"a": "a", "b": None, "friction": 0.3}],
            "record_every": 10,
        },
    ),
    (
        "cad.gear_pair",
        "Involute gear pair check",
        BOTH,
        "Simulation",
        mb.gear_pair,
        lambda: {"module_mm": 2, "teeth_1": 20, "teeth_2": 40},
    ),
    (
        "science.thermomechanics",
        "Transient heat with thermal stress and contact",
        BOTH,
        "Simulation",
        cx.thermomechanical_transient,
        _heat,
    ),
    (
        "science.large_motion",
        "Large-motion elastic dynamics with energy balance",
        BOTH,
        "Simulation",
        cx.large_motion_dynamics,
        _spin,
    ),
    (
        "science.convergence_study",
        "Solver order against a manufactured solution",
        BOTH,
        "Verification",
        cx.convergence_study,
        lambda: {"divisions": [2, 4, 8]},
    ),
    (
        "cam.trajectory_planner",
        "Speed plan with acceleration, jerk and corner limits",
        CAM,
        "Manufacturing",
        tf.plan_trajectory,
        lambda: {
            "waypoints": [[0, 0], [50, 0], [50, 50], [52, 50], [52, 0]],
            "feed_mm_min": 6000,
            "acceleration_mm_s2": 2000,
            "jerk_mm_s3": 40000,
            "corner_tolerance_mm": 0.02,
            "lookahead_blocks": 3,
        },
    ),
    ("cam.machine_twin", "Continuous collision check of a whole machine", CAM, "Verification", mw.check_motion, _twin),
    (
        "cam.mesh_to_bodies",
        "Convex machine bodies from a mesh",
        CAM,
        "Verification",
        mw.convex_bodies_from_mesh,
        lambda: {**_dome(), "cell_mm": 8},
    ),
    (
        "cam.five_axis_surface",
        "Five-axis finishing of a CAD face",
        CAM,
        "Manufacturing",
        fa.plan_surface,
        lambda: {
            "document": _part(),
            "face": "B/z+",
            "ball_radius_mm": 3,
            "tool_length_mm": 60,
            "shank_radius_mm": 3,
            "step_mm": 15,
            "stepover_mm": 15,
            "tilts_deg": [10, 20],
            "max_rotary_step_deg": 180,
        },
    ),
    (
        "cam.feature_binding",
        "Link operations to named faces",
        CAM,
        "Manufacturing",
        ac.bind_operations,
        lambda: {
            "document": _part(),
            "operations": _OPSET,
            "tools": _TOOLS,
            "fixtures": [],
            "stock": [[0, 0, 0], [60, 40, 20]],
        },
    ),
    (
        "cam.associative_update",
        "Reuse, regenerate or block operations after a change",
        CAM,
        "Manufacturing",
        ac.update_operations,
        _assoc,
    ),
    (
        "cam.controller_post",
        "Controller program with independent decoding",
        CAM,
        "Verification",
        cp.post_and_check,
        lambda: _nc("siemens_840d"),
    ),
    (
        "cam.controller_decode",
        "Decode a controller program to motions",
        CAM,
        "Verification",
        lambda program, controller: {"events": cp.decode(program, controller)},
        lambda: {"program": cp.post_and_check(**_nc("fanuc_31i"))["program"], "controller": "fanuc_31i"},
    ),
    (
        "cam.tool_library",
        "Revisioned tool and holder library",
        CAM,
        "Data",
        tl.build_library,
        lambda: {"items": _lib()},
    ),
    (
        "cam.tool_assembly",
        "Tool, holder and spindle compatibility",
        CAM,
        "Verification",
        tl.tool_assembly,
        lambda: {
            "library": clean(tl.build_library(_lib())),
            "tool": {"id": "E10", "revision": 1},
            "holder": {"id": "ER32", "revision": 1},
            "stickout_mm": 40,
            "machine": {"interface": "BT40", "max_rpm": 12000},
            "material": "AW-6061",
            "depth_mm": 20,
            "rpm": 10000,
            "feed_mm_min": 2000,
        },
    ),
    (
        "cam.setup_robustness",
        "Fixture holding under worst-case clamp and friction",
        CAM,
        "Verification",
        tl.setup_robustness,
        lambda: {
            "contacts": [
                {"point": [0, 0, 0], "normal": [1, 0, 0], "friction": 0.2},
                {"point": [100, 0, 0], "normal": [-1, 0, 0], "friction": 0.2, "clamp_force_N": 1000},
            ],
            "loads": [{"force": [0, 0, -100], "at": [50, 0, 0]}],
            "position_uncertainty_mm": 0.1,
        },
    ),
    ("cam.rest_machining", "Rest machining from remaining stock", CAM, "Manufacturing", rs.rest_machining, _pocket),
    (
        "cam.adaptive_clearing",
        "Pocket clearing with bounded tool engagement",
        CAM,
        "Manufacturing",
        acl.adaptive_clearing,
        lambda: {
            "boundary": [[0, 0], [40, 0], [40, 30], [0, 30]],
            "islands": [[[17, 12], [23, 12], [23, 18], [17, 18]]],
            "tool_radius_mm": 4,
            "engagement_deg": 60,
        },
    ),
    (
        "cam.adaptive_levels",
        "Adaptive roughing of a 3D part from any stock solid",
        CAM,
        "Manufacturing",
        acl.adaptive_levels,
        lambda: {
            "document": {
                "features": [
                    {"id": "B", "op": "base", "shape": {"type": "box", "width": 40, "depth": 30, "height": 10}}
                ]
            },
            "stock_document": {
                "features": [
                    {
                        "id": "S",
                        "op": "base",
                        "shape": {"type": "box", "width": 44, "depth": 34, "height": 12, "at": [-2, -2, 0]},
                    }
                ]
            },
            "tool_radius_mm": 5,
            "step_down_mm": 6,
        },
    ),
    (
        "cam.force_calibration",
        "Force coefficients from measured cuts",
        CAM,
        "Verification",
        fc.calibrate_forces,
        _force_tests,
    ),
    (
        "cam.feed_schedule",
        "Feed limits by force, deflection, power and heat",
        CAM,
        "Manufacturing",
        fc.feed_schedule,
        _feeds,
    ),
    ("cam.probing_cycle", "Touch probing routine with obstacle check", CAM, "Quality", ins.probing_cycle, _probe),
    ("cam.probing_result", "Feature size and position from probing", CAM, "Quality", ins.evaluate_probing, _probed),
    (
        "cam.datum_alignment",
        "3-2-1 alignment with uncertainty",
        CAM,
        "Quality",
        ins.align_datums,
        lambda: {
            "nominal": _DAT,
            "measured": {k: [[a + 5, b + 6, c + 7] for a, b, c in v] for k, v in _DAT.items()},
            "uncertainty_mm": 0.003,
            "samples": 500,
        },
    ),
    (
        "cam.deviation_map",
        "Measured points against named CAD faces",
        BOTH,
        "Quality",
        ins.deviation_map,
        lambda: {
            "document": _part(),
            "points": [[50, 30, 20.05], [60.2, 20, 10], [10, 10, 19.98]],
            "uncertainty_mm": 0.002,
            "tolerance_mm": 0.1,
        },
    ),
    (
        "quality.position_tolerance",
        "Position tolerance with material bonus",
        BOTH,
        "Quality",
        ins.position_tolerance,
        lambda: {
            "nominal_xy": [10, 10],
            "measured_axis": [[10.05, 10, 0], [10.08, 10.06, 20]],
            "tolerance_mm": 0.1,
            "size_mm": 10.15,
            "size_limits": [10, 10.2],
            "modifier": "M",
        },
    ),
    (
        "cam.iso_scallop",
        "Constant cusp height on a CAD face",
        CAM,
        "Manufacturing",
        sp.iso_scallop,
        lambda: {
            "document": _part(),
            "face": "B/x+",
            "tool": {"kind": "ball", "radius_mm": 5},
            "scallop_mm": 0.02,
            "step_mm": 5,
        },
    ),
    (
        "cam.turn_profile",
        "Turning with real insert shape and nose compensation",
        CAM,
        "Manufacturing",
        tt.turn_profile,
        lambda: {
            "profile": [[0, 10], [-20, 10], [-25, 15], [-40, 15]],
            "stock_radius_mm": 20,
            "tool": {"shape": "D", "nose_radius_mm": 0.8, "cutting_edge_angle_deg": 93},
            "depth_of_cut_mm": 2,
            "feed_mm_rev": 0.2,
        },
    ),
    (
        "cam.bore_profile",
        "Inside turning with bar clearance",
        CAM,
        "Manufacturing",
        tt.bore_profile,
        lambda: {
            "profile": [[0, 20], [-20, 20], [-25, 15], [-40, 15]],
            "bore_radius_mm": 10,
            "tool": {"shape": "D", "nose_radius_mm": 0.4, "cutting_edge_angle_deg": 93},
            "bar_diameter_mm": 12,
            "depth_of_cut_mm": 1.5,
            "feed_mm_rev": 0.15,
        },
    ),
    (
        "cam.turning_post",
        "Lathe program with independent decoding",
        CAM,
        "Verification",
        tt.turning_post,
        lambda: {"operations": _LATHE, "controller": "siemens_t"},
    ),
    (
        "cam.thread_program",
        "Multi-pass thread with synchronisation distance",
        CAM,
        "Manufacturing",
        tt.thread_program,
        lambda: {"major_radius_mm": 10, "pitch_mm": 1.5, "length_mm": 20, "rpm": 1000, "first_depth_mm": 0.25},
    ),
    (
        "cam.spindle_transfer",
        "Speed and phase match of two spindles",
        CAM,
        "Manufacturing",
        tt.spindle_transfer,
        lambda: {
            "rpm_main": 1500,
            "rpm_sub": 0,
            "phase_main_deg": 10,
            "phase_sub_deg": 200,
            "acceleration_rad_s2": 300,
            "approach_mm": 50,
            "feed_mm_min": 2000,
        },
    ),
    (
        "cam.kerf_calibration",
        "Kerf and lag from test cuts",
        CAM,
        "Verification",
        tc.calibrate_kerf,
        lambda: {"tests": _kerf()},
    ),
    (
        "cam.kerf_prediction",
        "Kerf inside the calibrated range",
        CAM,
        "Verification",
        tc.predict_kerf,
        lambda: {"cal": clean(tc.calibrate_kerf(_kerf())), "setting": {"speed_mm_min": 180.0, "thickness_mm": 12.0}},
    ),
    (
        "cam.cutting_program",
        "Wire or beam cutting with skims, leads and lag",
        CAM,
        "Manufacturing",
        tc.cutting_program,
        lambda: {
            "parts": [
                {
                    "id": "a",
                    "outline": [[0, 0], [40, 0], [40, 20], [0, 20]],
                    "holes": [[[10, 5], [20, 5], [20, 15], [10, 15]]],
                }
            ],
            "cut": {"kerf_mm": 0.3, "lag_mm": 0.05, "speed_mm_min": 180},
            "skims": [0.05, 0.01, 0],
        },
    ),
    (
        "cam.true_shape_nesting",
        "True-shape nesting with grain, holes and common lines",
        CAM,
        "Manufacturing",
        tc.nest_parts,
        lambda: {
            "parts": [
                {"id": "L", "outline": [[0, 0], [60, 0], [60, 20], [20, 20], [20, 60], [0, 60]], "quantity": 4},
                {"id": "T", "outline": [[0, 0], [30, 0], [15, 25]], "quantity": 4},
            ],
            "sheet": {"width_mm": 200, "height_mm": 120},
            "kerf_mm": 1,
            "iterations": 5,
        },
    ),
    (
        "cam.robot_program",
        "Robot path with torque, limits and self-collision",
        CAM,
        "Manufacturing",
        rc.robot_program,
        _robot,
    ),
    (
        "cam.robot_calibration",
        "Robot link calibration with held-out poses",
        CAM,
        "Verification",
        rc.calibrate_robot,
        _calrobot,
    ),
    (
        "cam.deposition_plan",
        "Bead layout, wire feed and layer timing",
        CAM,
        "Fabrication",
        rc.deposition_plan,
        lambda: {
            "layer_polygon": [[0, 0], [100, 0], [100, 50], [0, 50]],
            "layers": 10,
            "bead_width_mm": 6,
            "bead_height_mm": 2.4,
            "wire_diameter_mm": 1.2,
            "travel_speed_mm_s": 8,
            "arc_power_W": 3000,
        },
    ),
    (
        "cam.build_orientation",
        "Build direction study",
        CAM,
        "Fabrication",
        pb.orientation_study,
        lambda: {"document": _tshape(), "directions": 14},
    ),
    (
        "cam.support_plan",
        "Support columns and floating islands",
        CAM,
        "Fabrication",
        pb.support_plan,
        lambda: {"document": _tshape(), "cell_mm": 1.0, "layer_mm": 1.0},
    ),
    (
        "cam.scan_vectors",
        "Powder-bed scan vectors for one layer",
        CAM,
        "Fabrication",
        pb.scan_layer,
        lambda: {
            "outline": [[0, 0], [10, 0], [10, 6], [0, 6]],
            "holes": [],
            "layer_index": 3,
            "hatch_mm": 0.5,
            "strategy": "stripes",
        },
    ),
    (
        "cam.powder_window",
        "Process window from density cubes",
        CAM,
        "Fabrication",
        pb.process_window,
        lambda: {
            "tests": _cubes(),
            "setting": {"power_W": 240.0, "speed_mm_s": 1000.0, "hatch_mm": 0.1, "layer_mm": 0.04},
        },
    ),
    (
        "cam.layer_distortion",
        "Layer-by-layer stress and distortion",
        CAM,
        "Fabrication",
        pb.layer_distortion,
        lambda: {
            "length_mm": 80,
            "thickness_mm": 10,
            "plate_thickness_mm": 20,
            "layer_mm": 0.5,
            "inherent_strain": -0.003,
            "young_part_MPa": 120000,
            "young_plate_MPa": 200000,
        },
    ),
    (
        "cam.workflow_template",
        "Check a shop workflow template",
        CAM,
        "Data",
        sw.check_template,
        lambda: {"template": _WF},
    ),
    (
        "cam.machine_observations",
        "Read machine state from MTConnect",
        CAM,
        "Data",
        sw.machine_observations,
        lambda: {
            "xml": '<MTConnectStreams><Streams><DeviceStream name="M1"><E><Execution sequence="5" timestamp="t">ACTIVE</Execution></E></DeviceStream></Streams></MTConnectStreams>'
        },
    ),
    (
        "quality.verification_plan",
        "Evidence still needed for a claim",
        BOTH,
        "Quality",
        av.verification_plan,
        lambda: {
            "risk": "medium",
            "claims": [{"id": "M04", "metric": "missed collisions", "acceptance": "0 of 59 seeded cases"}],
            "available_evidence": [{"claim": "M04", "kind": "analytical", "sha256": "a" * 64}],
        },
    ),
    (
        "quality.test_cut_plan",
        "Physical test-cut plan for a machine",
        BOTH,
        "Quality",
        av.test_cut_plan,
        lambda: {"tolerance_mm": 0.02},
    ),
    (
        "quality.trial_result",
        "Statistical judgement of measured trial parts",
        BOTH,
        "Quality",
        av.judge_trial,
        lambda: {"measurements_mm": [0.001, 0.002, -0.001, 0.003, 0.002], "limit_mm": 0.02, "uncertainty_mm": 0.002},
    ),
    (
        "quality.country_applicability",
        "Which national equations can be run",
        BOTH,
        "Quality",
        av.applicability,
        lambda: {"countries": ["US", "DE", "IN", "BR"]},
    ),
    (
        "quality.iso_fit_limits",
        "Limits of size from ISO 286 formulas",
        BOTH,
        "Quality",
        av.iso286,
        lambda: {"nominal_mm": 25, "zone": "H7"},
    ),
    (
        "ai.governed_model",
        "Model with grouped tests, intervals and refusal",
        BOTH,
        "Intelligence",
        av.governed_model,
        _learn,
    ),
    ("ai.drift_check", "Change of input data since training", BOTH, "Intelligence", av.drift_check, _drift),
    (
        "models.search",
        "Find a stored model by words",
        BOTH,
        "Models",
        msv.search,
        lambda: {"words": "straight fin heat", "limit": 3},
    ),
    (
        "models.describe",
        "Equation, inputs and tested range of a model",
        BOTH,
        "Models",
        msv.describe,
        lambda: {"model_id": "UC10000"},
    ),
    (
        "models.run",
        "Run a stored model, core first",
        BOTH,
        "Models",
        msv.run,
        lambda: {"model_id": "UC10000", "inputs": {"L": 2.0}, "try_upgrade": True, "measured_value": 0.0042},
    ),
    (
        "models.principles",
        "Which science does a task need",
        BOTH,
        "Models",
        prin.guide,
        lambda: {"task": "size_a_part", "facts": {"load_cycles": 2e6, "temperature_rise_K": 10, "free_dimensions": 3}},
    ),
]
from .ai_workflows import rows as _ai_rows

ROWS += [(key, title, BOTH, "Intelligence", function, example) for key, title, function, example in _ai_rows()]
