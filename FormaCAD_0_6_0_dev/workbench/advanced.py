"""Additional CAD/CAM engineering workflows with explicit preview boundaries."""

from __future__ import annotations
import math
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from .core import require, number, integer, vector
from .cad import build


def recognize_features(document):
    s, _ = build(document["features"], document.get("parameters"))
    rows = []
    for i, face in enumerate(s.Faces()):
        b = face.BoundingBox()
        rows.append(
            {
                "face_index": i,
                "geometry": face.geomType(),
                "area_mm2": face.Area(),
                "center": list(face.Center().toTuple()),
                "bounds": [[b.xmin, b.ymin, b.zmin], [b.xmax, b.ymax, b.zmax]],
                "candidate_operation": {
                    "PLANE": "face milling",
                    "CYLINDER": "boring or turning",
                    "CONE": "taper machining",
                    "BSPLINE": "surface finishing",
                }.get(face.geomType(), "engineering review"),
            }
        )
    return {"faces": rows, "scope": "geometric recognition candidates, not automatic manufacturing feature identity"}


def section(document, z):
    import cadquery as cq

    z = number(z, "section plane")
    solid, _ = build(document["features"], document.get("parameters"))
    cut = cq.Workplane("XY").newObject([solid]).section(z)
    # Section uses a global XY workplane at the requested Z.
    wires = cut.val().Wires()
    return {
        "z": z,
        "lengths_mm": [w.Length() for w in wires],
        "edges": [
            [list(v.toTuple()) for v in e.discretize(20)]
            if hasattr(e, "discretize")
            else [list(e.startPoint().toTuple()), list(e.endPoint().toTuple())]
            for w in wires
            for e in w.Edges()
        ],
    }


def surface_raster(document, spacing=2, tool_radius=2, clearance=5, max_axis_tilt=45):
    """Sample exact B-rep upper envelope, estimate ball centers and A/C angles.
    Geometry preview only; no certified continuous gouge, post or full machine check.
    """
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.gp import gp_Lin, gp_Pnt, gp_Dir

    s, _ = build(document["features"], document.get("parameters"))
    b = s.BoundingBox()
    spacing = number(spacing, "spacing", 0.1, 100)
    r = number(tool_radius, "tool radius", 0.1, 100)
    clearance = number(clearance, "clearance", 0.1, 1000)
    tilt = number(max_axis_tilt, "axis tilt", 0, 90)
    nx = max(2, math.ceil(b.xlen / spacing) + 1)
    ny = max(2, math.ceil(b.ylen / spacing) + 1)
    require(nx * ny <= 15000, "Raster sample budget")
    inter = IntCurvesFace_ShapeIntersector()
    inter.Load(s.wrapped, 1e-6)
    origin = b.zmax + clearance + r
    length = origin - b.zmin + clearance
    rows = []
    fail = 0
    for j, y in enumerate(np.linspace(b.ymin, b.ymax, ny)):
        xs = np.linspace(b.xmin, b.xmax, nx)
        xs = xs[::-1] if j % 2 else xs
        line = []
        for x in xs:
            inter.Perform(gp_Lin(gp_Pnt(float(x), float(y), origin), gp_Dir(0, 0, -1)), 0, length)
            if not inter.NbPnt():
                continue
            k = max(range(1, inter.NbPnt() + 1), key=lambda i: inter.Pnt(i).Z())
            p = inter.Pnt(k)
            from OCP.BRepLProp import BRepLProp_SLProps
            from OCP.BRepAdaptor import BRepAdaptor_Surface
            from OCP.TopAbs import TopAbs_REVERSED

            face = inter.Face(k)
            local = BRepLProp_SLProps(BRepAdaptor_Surface(face), inter.UParameter(k), inter.VParameter(k), 1, 1e-6)
            if not local.IsNormalDefined():
                fail += 1
                continue
            normal = local.Normal()
            n = np.array([normal.X(), normal.Y(), normal.Z()])
            if face.Orientation() == TopAbs_REVERSED:
                n = -n
            if n[2] < 0:
                n = -n
            a = math.degrees(math.acos(float(np.clip(n[2], -1, 1))))
            c = math.degrees(math.atan2(n[1], n[0]))
            if a > tilt + 1e-6:
                fail += 1
            point = np.array([p.X(), p.Y(), p.Z()])
            line.append(
                {
                    "contact_mm": point.tolist(),
                    "ball_center_mm": (point + r * n).tolist(),
                    "tool_axis": n.tolist(),
                    "A_deg": a,
                    "C_deg": c,
                    "axis_limit_ok": a <= tilt + 1e-6,
                }
            )
        if line:
            rows.append(line)
    return {
        "passes": rows,
        "sample_count": sum(map(len, rows)),
        "invalid_or_tilt_samples": fail,
        "qualified_for_machine": False,
        "scope": "sampled upper-surface and tool-axis proposal, no continuous collision or gouge certification",
    }


def turning(profile, stock_radius, stepdown, feed):
    """Axisymmetric OD roughing geometric path: radius/Z moves, preview only."""
    pts = [vector(p, 2, "profile z,r", 0, 1e5) for p in profile]
    require(2 <= len(pts) <= 500 and all(a[0] < b[0] for a, b in zip(pts, pts[1:])), "Ordered axial profile")
    stock = number(stock_radius, "stock radius", 0.01, 1e5)
    step = number(stepdown, "radial step", 0.01, stock)
    number(feed, "feed", 0.001, 1e5)
    require(all(r <= stock for z, r in pts), "Profile exceeds stock")
    minr = min(r for z, r in pts)
    count = math.ceil((stock - minr) / step)
    require(count <= 150, "Pass budget")
    z = np.array([p[0] for p in pts])
    r = np.array([p[1] for p in pts])
    passes = []
    for j in range(count):
        radial = max(minr, stock - (j + 1) * step)
        passes.append([[float(zz), float(max(radial, rr))] for zz, rr in zip(z, r)])
    return {
        "roughing": passes,
        "finishing": pts,
        "estimated_cut_length_mm": sum(sum(math.dist(a, b) for a, b in zip(row, row[1:])) for row in passes),
        "qualified_for_machine": False,
        "scope": "ideal OD profile, insert geometry, clearance, workholding and post validation pending",
    }


def metrology(reference, measured, tolerance):
    ref = np.asarray([vector(p, 3, "reference point") for p in reference])
    obs = np.asarray([vector(p, 3, "measurement") for p in measured])
    require(3 <= len(ref) <= 50000 and 3 <= len(obs) <= 50000, "Point budget")
    tol = number(tolerance, "deviation tolerance", 1e-6, 1e5)
    d, idx = cKDTree(ref).query(obs)
    return {
        "rms_mm": float(np.sqrt(np.mean(d * d))),
        "max_mm": float(d.max()),
        "above_tolerance": int((d > tol).sum()),
        "distances_mm": d.tolist(),
        "nearest_reference": idx.tolist(),
        "scope": "nearest-neighbor comparison in supplied registered frame, not metrology certification",
    }


def nest_rectangles(parts, sheet_width, sheet_height, gap=0):
    """First-fit decreasing shelf nesting with 90 degree rotation and exact no-overlap placement."""
    w = number(sheet_width, "sheet width", 1e-3, 1e6)
    h = number(sheet_height, "sheet height", 1e-3, 1e6)
    g = number(gap, "gap", 0, 1000)
    require(isinstance(parts, list) and 1 <= len(parts) <= 2000, "Part count")
    items = []
    for p in parts:
        count = integer(p.get("count", 1), "count", 1, 100)
        a = number(p["width"], "part width", 0.01, w)
        b = number(p["height"], "part height", 0.01, h)
        items.extend((p["id"], a, b) for _ in range(count))
    require(len(items) <= 10000, "Total nesting budget")
    sheets = []
    placements = []
    for ident, a, b in sorted(items, key=lambda q: max(q[1:]), reverse=True):
        found = False
        for si, shelves in enumerate(sheets):
            for row in shelves:
                for x, y in [(a, b), (b, a)]:
                    if x + row["x"] <= w and y <= row["height"]:
                        placements.append(
                            {"part": ident, "sheet": si, "x": row["x"], "y": row["y"], "width": x, "height": y}
                        )
                        row["x"] += x + g
                        found = True
                        break
                if found:
                    break
            if found:
                break
            ypos = sum(r["height"] + g for r in shelves)
            for x, y in sorted([(a, b), (b, a)], key=lambda q: q[1]):
                if x <= w and ypos + y <= h:
                    shelves.append({"x": x + g, "y": ypos, "height": y})
                    placements.append({"part": ident, "sheet": si, "x": 0, "y": ypos, "width": x, "height": y})
                    found = True
                    break
            if found:
                break
        if not found:
            candidates = [p for p in [(a, b), (b, a)] if p[0] <= w and p[1] <= h]
            require(bool(candidates), "Part exceeds sheet")
            x, y = min(candidates, key=lambda q: q[1])
            sheets.append([{"x": x + g, "y": 0, "height": y}])
            placements.append({"part": ident, "sheet": len(sheets) - 1, "x": 0, "y": 0, "width": x, "height": y})
    return {
        "placements": placements,
        "sheets": len(sheets),
        "utilization": sum(p["width"] * p["height"] for p in placements) / (w * h * len(sheets)),
        "algorithm": "first fit decreasing shelf heuristic; not proven optimal",
    }


def machine_assignment(costs):
    mat = np.asarray(costs, float)
    require(
        mat.ndim == 2 and 1 <= mat.shape[0] <= mat.shape[1] <= 200 and np.isfinite(mat).all(), "Assignment dimensions"
    )
    r, c = linear_sum_assignment(mat)
    return {
        "jobs": [{"job": int(a), "machine": int(b), "cost": float(mat[a, b])} for a, b in zip(r, c)],
        "total_cost": float(mat[r, c].sum()),
    }


def surrogate_fit(x, y, query):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    q = np.asarray(query, float)
    require(
        x.ndim == 2
        and q.ndim == 2
        and y.shape == (len(x),)
        and x.shape[1] == q.shape[1]
        and 6 <= len(x) <= 500
        and len(q) <= 1000,
        "Training dimensions",
    )
    require(np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(q).all(), "Finite ML inputs required")
    rng = np.random.default_rng(7)
    ids = rng.permutation(len(x))
    n = max(2, len(x) // 5)
    test, train = ids[:n], ids[n:]
    scale = np.maximum(x[train].std(axis=0), 1e-12)
    mean = x[train].mean(axis=0)
    model = GaussianProcessRegressor(
        kernel=RBF() + WhiteKernel(), normalize_y=True, random_state=7, n_restarts_optimizer=0
    ).fit((x[train] - mean) / scale, y[train])
    p, std = model.predict((q - mean) / scale, return_std=True)
    t = model.predict((x[test] - mean) / scale)
    outside = np.any((q < x[train].min(axis=0)) | (q > x[train].max(axis=0)), axis=1)
    return {
        "mean": p.tolist(),
        "std": std.tolist(),
        "holdout_rmse": float(np.sqrt(np.mean((t - y[test]) ** 2))),
        "outside_training_box": outside.tolist(),
        "qualification": "exploratory only; no automatic adoption",
    }
