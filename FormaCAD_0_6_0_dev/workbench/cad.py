"""Transactional parametric B-rep, exchange, sketch solving and assembly."""

from __future__ import annotations
from pathlib import Path
import tempfile
import math
import cadquery as cq
import numpy as np
from scipy.optimize import least_squares
from .core import InputError, require, number, integer, vector, digest, clean

LIMIT = 200


def dim(p, k, default=None):
    return number(p.get(k, default), k, 1e-5, 1e5)


def point(p, k="at", default=(0, 0, 0)):
    return vector(p.get(k, default), 3, k)


def polygon(raw):
    require(isinstance(raw, list) and 3 <= len(raw) <= 500, "Polygon vertex count")
    pts = [vector(v, 2, "polygon point") for v in raw]
    require(len(set(pts)) == len(pts), "Repeated polygon point")
    area = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(pts, pts[1:] + pts[:1])) / 2
    require(abs(area) > 1e-8, "Degenerate polygon")
    # OCP face validity below also catches invalid/self crossing geometry.
    return pts


def shape_of(w):
    s = w.val() if isinstance(w, cq.Workplane) else w
    require(isinstance(s, cq.Shape) and s.isValid(), "Invalid B-rep")
    require(len(s.Solids()) > 0 and s.Volume() > 1e-10, "Operation did not produce a positive volume solid")
    return s


PLAIN_FACES = {"PLANE", "CYLINDER", "CONE", "SPHERE", "TORUS"}


def measured_volume(s):
    """Volume; free-form faces need a finer integration than the kernel uses on its own."""
    if all(f.geomType() in PLAIN_FACES for f in s.Faces()):
        return s.Volume()
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    facts = GProp_GProps()
    error = BRepGProp.VolumeProperties_s(s.wrapped, facts, 1e-7)
    return facts.Mass() if 0 <= error < 1e-4 else s.Volume()


def checked_boolean(a, b, mode):
    """Boolean with a volume balance: V(result) must follow from V(a), V(b) and V(a and b).

    Touching or nearly coincident faces can make a kernel drop material without
    an error. Such a result is repeated with a small tolerance or refused.
    """
    require(mode in ("add", "cut", "intersect"), "Boolean mode")
    if mode == "intersect":
        return a.intersect(b)
    va, vb, vc = measured_volume(a), measured_volume(b), measured_volume(a.intersect(b))
    want = va - vc if mode == "cut" else va + vb - vc
    for tol in (None, 1e-6, 1e-5):
        r = (a.cut if mode == "cut" else a.fuse)(b, **({} if tol is None else {"tol": tol}))
        if abs(measured_volume(r) - want) <= 1e-6 * max(va, vb):
            return r
    raise InputError("Boolean result has the wrong volume; move the touching faces slightly")


def plane_frame(row):
    """Local sketch plane as (origin, x direction, normal). The y direction follows from both."""
    require(isinstance(row, dict) and "normal" in row, "Sketch plane needs a normal")
    n = np.array(vector(row["normal"], 3, "plane normal"))
    length = np.linalg.norm(n)
    require(length > 1e-9, "Zero plane normal")
    n = n / length
    x = np.array(vector(row["x"], 3, "plane x direction")) if "x" in row else default_x(n)
    x = x - n * (x @ n)
    length = np.linalg.norm(x)
    require(length > 1e-6, "Plane x direction is parallel to the normal")
    return np.array(vector(row.get("origin", (0, 0, 0)), 3, "plane origin")), x / length, n


def default_x(normal):
    """Horizontal x direction of a plane; world x for horizontal planes."""
    n = np.asarray(normal, float)
    if abs(n[2]) > 1 - 1e-6:
        return np.array([1.0, 0.0, 0.0])
    return np.cross([0.0, 0.0, 1.0], n) / np.linalg.norm(np.cross([0.0, 0.0, 1.0], n))


def plane_transform(row):
    """Rigid motion that carries the local XY plane to the given plane."""
    from OCP.gp import gp_Trsf, gp_Ax3, gp_Pnt, gp_Dir

    origin, x, n = plane_frame(row)
    t = gp_Trsf()
    t.SetTransformation(gp_Ax3(gp_Pnt(*map(float, origin)), gp_Dir(*map(float, n)), gp_Dir(*map(float, x))), gp_Ax3())
    return t


def profile_wire(loop):
    """One closed loop of a sketch profile in the local plane."""
    require(isinstance(loop, dict), "Profile loop must be an object")
    if "points" in loop:
        return cq.Wire.makePolygon([cq.Vector(x, y, 0) for x, y in polygon(loop["points"])], close=True)
    if "center" in loop:
        return cq.Wire.makeCircle(
            dim(loop, "radius"), cq.Vector(*vector(loop["center"], 2, "circle center"), 0), cq.Vector(0, 0, 1)
        )
    raise InputError("Profile loop needs points or a circle")


def profile_regions(loops):
    """Outlines with their holes: a loop inside an odd number of other loops is a hole."""
    import shapely

    flat = [
        shapely.Polygon(q["points"])
        if "points" in q
        else shapely.Point(q["center"]).buffer(number(q["radius"], "radius", 1e-5, 1e5), quad_segs=64)
        for q in loops
    ]
    wires = [profile_wire(q) for q in loops]
    require(all(f.is_valid for f in flat), "A profile loop crosses itself")
    for i, a in enumerate(flat):
        for b in flat[:i]:
            require(not a.boundary.intersects(b.boundary), "Profile loops touch or cross each other")
    around = [[j for j, b in enumerate(flat) if j != i and b.contains(a)] for i, a in enumerate(flat)]
    regions = []
    for i, wire in enumerate(wires):
        if len(around[i]) % 2 == 0:
            regions.append(
                (wire, [wires[j] for j in range(len(wires)) if len(around[j]) == len(around[i]) + 1 and i in around[j]])
            )
    return regions


def needs_names(feature):
    """True when a feature refers to a named face or edge and must be built by the naming engine."""
    plane = feature["shape"].get("plane") if isinstance(feature.get("shape"), dict) else None
    return (
        feature.get("op") == "push_pull"
        or (feature.get("op") == "feature_pattern" and feature.get("layout") == "mirror")
        or (feature.get("op") in ("fillet", "chamfer") and "edges" in feature)
        or (feature.get("op") == "shell" and "open_faces" in feature)
        or (isinstance(plane, dict) and "face" in plane)
    )


def primitive(p):
    """Solid of one shape row. A plane places the local XY plane anywhere in space."""
    if "plane" in p:
        require("face" not in p["plane"], "A face plane must be resolved by the naming engine")
        local = primitive({k: v for k, v in p.items() if k != "plane"})
        return shape_of(cq.Shape.cast(local.wrapped.Moved(cq.Location(plane_transform(p["plane"])).wrapped)))
    kind = p["type"]
    at = point(p)
    w = cq.Workplane("XY")
    if kind == "native":
        from .industrial_geometry import decode_native

        w = decode_native(p["encoded"], p["sha256"], p["format"])
    elif kind in ("turned", "swept", "lofted"):
        from .surface_shapes import surface_solid

        w = surface_solid(p)
    elif kind == "sheet_metal":
        from .sheet_metal import sheet_solid

        w = sheet_solid(p)
    elif kind == "box":
        w = w.box(dim(p, "width"), dim(p, "depth"), dim(p, "height"), centered=(False, False, False))
    elif kind == "cylinder":
        w = w.circle(dim(p, "radius")).extrude(dim(p, "height"))
    elif kind == "tube":
        outer, inner = dim(p, "outer_radius"), dim(p, "inner_radius")
        require(outer > inner, "Tube inner radius exceeds outer")
        w = w.circle(outer).circle(inner).extrude(dim(p, "height"))
    elif kind == "sphere":
        w = w.sphere(dim(p, "radius"))
    elif kind == "cone":
        w = (
            cq.Workplane("XY")
            .circle(dim(p, "radius"))
            .workplane(offset=dim(p, "height"))
            .circle(dim(p, "top_radius"))
            .loft()
        )
    elif kind == "extrude":
        w = w.polyline(polygon(p["points"])).close().extrude(dim(p, "height"))
    elif kind == "profile":
        loops = p["loops"]
        require(isinstance(loops, list) and 1 <= len(loops) <= 60, "Profile loop count")
        w = cq.Compound.makeCompound(
            [
                cq.Solid.extrudeLinear(outer, holes, cq.Vector(0, 0, dim(p, "height")))
                for outer, holes in profile_regions(loops)
            ]
        )
        w = w.Solids()[0] if len(w.Solids()) == 1 else w
        if p.get("reverse", False):
            w = w.translate(cq.Vector(0, 0, -dim(p, "height")))
    elif kind == "revolve":
        pts = polygon(p["points"])
        require(all(x >= 0 for x, y in pts), "Revolve profile must have nonnegative radius")
        w = (
            cq.Workplane("XZ")
            .polyline(pts)
            .close()
            .revolve(number(p.get("angle", 360), "angle", 1, 360), (0, 0, 0), (0, 1, 0))
        )
    elif kind == "sweep":
        points = [vector(q, 3, "sweep path") for q in p["path"]]
        require(
            2 <= len(points) <= 100 and all(math.dist(a, b) > 1e-6 for a, b in zip(points, points[1:])),
            "Invalid sweep path",
        )
        tangent = np.array(points[1]) - np.array(points[0])
        tangent = tangent / np.linalg.norm(tangent)
        if len(points) == 2:
            w = cq.Solid.makeCylinder(dim(p, "radius"), math.dist(*points), cq.Vector(*points[0]), cq.Vector(*tangent))
        else:
            path = cq.Workplane("XY").spline([cq.Vector(*q) for q in points], includeCurrent=False)
            plane = cq.Plane(origin=points[0], normal=tuple(tangent))
            w = cq.Workplane(plane).circle(dim(p, "radius")).sweep(path, isFrenet=True)
    elif kind == "polygon_loft":
        sections = p["sections"]
        require(isinstance(sections, list) and 2 <= len(sections) <= 30, "Loft section count")
        wires = []
        last = None
        count = None
        for section in sections:
            z = number(section["z"], "section height", -1e5, 1e5)
            require(last is None or z > last, "Ordered loft elevations required")
            last = z
            points = polygon(section["points"])
            require(
                len(points) <= 100 and (count is None or len(points) == count),
                "Corresponding polygon vertices required",
            )
            count = len(points)
            wire = cq.Wire.makePolygon([cq.Vector(x, y, z) for x, y in points], close=True)
            require(
                wire.isValid() and wire.IsClosed() and cq.Face.makeFromWires(wire).isValid(), "Invalid section wire"
            )
            wires.append(wire)
        ruled = p.get("ruled", False)
        require(type(ruled) is bool, "Ruled option must be boolean")
        try:
            w = cq.Solid.makeLoft(wires, ruled=ruled)
        except Exception as exc:
            raise InputError("Polygon loft construction failed") from exc
    elif kind == "loft":
        sizes = p["sections"]
        require(isinstance(sizes, list) and 2 <= len(sizes) <= 20, "Loft sections")
        last = 0
        for i, row in enumerate(sizes):
            z = number(row["z"], "section z", 0, 1e5)
            require((i == 0 and z == 0) or (i > 0 and z > last), "Ordered loft levels")
            if i:
                w = w.workplane(offset=z - last)
            w = w.rect(dim(row, "width"), dim(row, "depth"))
            last = z
        w = w.loft(combine=True)
    else:
        raise InputError(f"Unsupported primitive {kind}")
    return shape_of(w).translate(at)


def parameter_values(parameters=None):
    from .models import expression

    pars = parameters or {}
    require(
        isinstance(pars, dict) and len(pars) <= 100 and all(isinstance(k, str) and k.isidentifier() for k in pars),
        "Parameter table",
    )
    # Resolve bounded expression dependencies deterministically, rejecting cycles.
    import ast
    from .models import FUNCTIONS

    env = {}
    visiting = set()

    def parameter(key):
        if key in env:
            return env[key]
        require(key in pars and key not in visiting, "Unknown or cyclic parameter dependency")
        visiting.add(key)
        raw = pars[key]
        if isinstance(raw, dict):
            require(
                set(raw) == {"$expr"} and isinstance(raw["$expr"], str) and len(raw["$expr"]) <= 500,
                "Parameter expression",
            )
            try:
                tree = ast.parse(raw["$expr"], mode="eval")
            except SyntaxError as exc:
                raise InputError("Invalid parameter expression") from exc
            dependencies = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - set(FUNCTIONS)
            for dep in sorted(dependencies):
                parameter(dep)
            value = expression(raw["$expr"], set(env))(env)
        else:
            value = raw
        env[key] = number(value, key, -1e7, 1e7)
        visiting.remove(key)
        return env[key]

    require(not (set(pars) & set(FUNCTIONS)), "Reserved parameter name")
    for key in sorted(pars):
        parameter(key)
    return env


def resolve_parameters(features, parameters=None):
    from .models import expression

    env = parameter_values(parameters)

    def resolve(x):
        if isinstance(x, dict):
            if set(x) == {"$expr"}:
                return expression(x["$expr"], set(env))(env)
            return {k: resolve(v) for k, v in x.items()}
        if isinstance(x, list):
            return [resolve(v) for v in x]
        return x

    return resolve(features)


def build(features: list[dict], parameters=None):
    """Complete regeneration; failure leaves previous immutable revision untouched."""
    require(isinstance(features, list) and 1 <= len(features) <= LIMIT, "Feature count")
    features = resolve_parameters(features, parameters)
    if any(isinstance(f, dict) and not f.get("suppressed") and needs_names(f) for f in features):
        # Named faces and edges need the name history, so the whole model is built by the naming engine.
        from .identity import named_build

        named = named_build({"features": features})
        return named.shape, named.history
    s = None
    history = []
    ids = set()
    tool_definitions = {}
    for i, f in enumerate(features):
        require(isinstance(f, dict), "Feature must be object")
        key = f.get("id", f"F{i + 1}")
        require(isinstance(key, str) and len(key) <= 80 and key not in ids, "Feature ID conflict")
        ids.add(key)
        op = f.get("op")
        suppressed = f.get("suppressed", False)
        require(type(suppressed) is bool, "Boolean suppression required")
        if suppressed:
            require(s is not None and op != "base", "Cannot suppress base")
            history.append(
                {"id": key, "op": op, "suppressed": True, "volume_mm3": s.Volume(), "solid_count": len(s.Solids())}
            )
            continue
        if op in ("base", "add", "cut", "intersect"):
            candidate = primitive(f["shape"])
            require((s is None) == (op == "base"), "Base must be first and only base")
            s = candidate if op == "base" else checked_boolean(s, candidate, op)
            if op in ("add", "cut"):
                tool_definitions[key] = (candidate, op)
        else:
            require(s is not None, "Base required")
            if op == "translate":
                delta = vector(f["delta"], 3, "translation")
                s = s.translate(delta)
                tool_definitions = {
                    key: (tool.translate(delta), mode) for key, (tool, mode) in tool_definitions.items()
                }
            elif op == "rotate":
                axis = vector(f["axis"], 3, "axis")
                require(np.linalg.norm(axis) > 1e-9, "Zero rotation axis")
                angle = number(f["angle"], "angle", -360, 360)
                s = s.rotate((0, 0, 0), axis, angle)
                tool_definitions = {
                    key: (tool.rotate((0, 0, 0), axis, angle), mode) for key, (tool, mode) in tool_definitions.items()
                }
            elif op in ("fillet", "chamfer"):
                w = cq.Workplane(obj=s).edges(f.get("selector", "|Z"))
                s = (w.fillet(dim(f, "radius")) if op == "fillet" else w.chamfer(dim(f, "distance"))).val()
            elif op == "shell":
                s = cq.Workplane(obj=s).faces(f.get("selector", ">Z")).shell(-dim(f, "thickness")).val()
            elif op == "feature_pattern":
                # Pattern a tool solid, rather than copying the entire workpiece.
                require(("shape" in f) != ("source_feature" in f), "Supply a tool shape or earlier feature reference")
                if "source_feature" in f:
                    require(f["source_feature"] in tool_definitions, "Source must be an active earlier add/cut feature")
                    tool, source_mode = tool_definitions[f["source_feature"]]
                    mode = f.get("combine", source_mode)
                else:
                    tool = primitive(f["shape"])
                    mode = f.get("combine", "cut")
                require(mode in ("cut", "add"), "Pattern Boolean mode")
                from .patterns import placements
                from .identity import feature_axis

                copies = []
                for _, trsf in placements(f, tools_axis=lambda k: feature_axis(tool_definitions, k)):
                    copy = cq.Shape.cast(tool.wrapped.Moved(cq.Location(trsf).wrapped))
                    copies.append(copy)
                    s = shape_of(checked_boolean(s, copy, mode))
                # The whole pattern is itself a reusable tool, so patterns may be nested.
                if copies:
                    tool_definitions[key] = (
                        copies[0]
                        if len(copies) == 1
                        else cq.Compound.makeCompound([q for c in copies for q in c.Solids()]),
                        mode,
                    )
            elif op == "pattern":
                count = integer(f["count"], "pattern count", 2, 40)
                delta = np.array(vector(f["delta"], 3, "pitch"))
                original = s
                for n in range(1, count):
                    s = s.fuse(original.translate(tuple(delta * n)))
                # A whole-body pattern creates multiple possible source copies.
                tool_definitions.clear()
            elif op == "mirror":
                plane = f.get("plane", "YZ")
                require(plane in ("XY", "YZ", "XZ"), "Mirror plane")
                at = number(f.get("at", 0), "mirror position", -1e6, 1e6)
                reflected = s.mirror(plane, tuple(at if k not in plane else 0 for k in "XYZ"))
                s = s.fuse(reflected) if f.get("combine", True) else reflected
                # Reflected/combined topology has no unique earlier tool identity.
                tool_definitions.clear()
            else:
                raise InputError(f"Unsupported feature {op}")
        s = shape_of(s)
        history.append({"id": key, "op": op, "volume_mm3": s.Volume(), "solid_count": len(s.Solids())})
    return s, history


def properties(s, density: float | None = None):
    b = s.BoundingBox()
    center = s.Center()
    volume = measured_volume(s)
    inertia = s.matrixOfInertia(s)
    r = {
        "volume_mm3": volume,
        "area_mm2": s.Area(),
        "centroid_mm": list(center.toTuple()),
        "bounds_mm": [[b.xmin, b.ymin, b.zmin], [b.xmax, b.ymax, b.zmax]],
        "dimensions_mm": [b.xlen, b.ylen, b.zlen],
        "solids": len(s.Solids()),
        "faces": len(s.Faces()),
        "edges": len(s.Edges()),
        "volume_inertia_mm5": inertia.tolist() if hasattr(inertia, "tolist") else inertia,
    }
    if density is not None:
        r["mass_kg"] = volume * 1e-9 * number(density, "density kg/m3", 1e-5, 1e6)
    return clean(r)


def mesh(s, tolerance=0.3):
    tolerance = number(tolerance, "mesh tolerance", 0.01, 20)
    vertices, tris = s.tessellate(tolerance, 0.1)
    require(len(tris) <= 160000, "Display mesh exceeds budget; increase chord tolerance")
    return {
        "vertices": [list(v.toTuple()) for v in vertices],
        "triangles": [list(t) for t in tris],
        "chord_mm": tolerance,
    }


def evaluate(data):
    s, h = build(data["features"], data.get("parameters"))
    return {
        "properties": properties(s, data.get("density")),
        "history": h,
        "mesh": mesh(s, data.get("mesh_tolerance", 0.3)),
        "revision_sha256": digest(data),
        "pmi": validate_pmi(data.get("pmi", [])),
    }


def validate_pmi(rows):
    require(isinstance(rows, list) and len(rows) <= 500, "PMI list")
    ids = set()
    for r in rows:
        i = r["id"]
        require(isinstance(i, str) and i not in ids, "PMI duplicate ID")
        ids.add(i)
        nominal = number(r["nominal_mm"], "PMI nominal")
        lower = number(r["lower_mm"], "PMI lower")
        upper = number(r["upper_mm"], "PMI upper")
        require(lower <= nominal <= upper, "PMI nominal outside tolerance")
        require(isinstance(r["datum"], str) and r["datum"].strip(), "Datum required")
    return rows


def exchange_export(data, format):
    s, _ = build(data["features"], data.get("parameters"))
    return export_shape(s, format)


def export_shape(s, format):
    formats = {"STEP": ".step", "STL": ".stl", "BREP": ".brep", "IGES": ".iges"}
    require(format in formats, "Unsupported export format")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / ("part" + formats[format])
        if format == "BREP":
            s.exportBrep(str(p))
        elif format == "IGES":
            from OCP.IGESControl import IGESControl_Writer

            writer = IGESControl_Writer()
            writer.AddShape(s.wrapped)
            require(writer.Write(str(p)), "IGES export failed")
        else:
            cq.exporters.export(s, str(p), exportType=format)
        return p.read_bytes()


def exchange_import(raw: bytes, format):
    require(0 < len(raw) <= 15_000_000, "Exchange file size")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "part"
        p.write_bytes(raw)
        if format == "STEP":
            s = cq.importers.importStep(str(p)).val()
        elif format == "BREP":
            s = cq.Shape.importBrep(str(p))
        elif format == "IGES":
            from OCP.IGESControl import IGESControl_Reader
            from OCP.IFSelect import IFSelect_RetDone

            reader = IGESControl_Reader()
            require(reader.ReadFile(str(p)) == IFSelect_RetDone, "Invalid IGES")
            reader.TransferRoots()
            s = cq.Shape.cast(reader.OneShape())
        else:
            raise InputError("Only STEP, BREP, IGES native solid imports; STL not reconstructed automatically")
        return {"properties": properties(shape_of(s)), "mesh": mesh(s), "feature_history": "not reconstructed"}


def assembly(parts):
    require(isinstance(parts, list) and 1 <= len(parts) <= 30, "Assembly count")
    placed = []
    records = []
    for i, p in enumerate(parts):
        s, _ = build(p["features"], p.get("parameters"))
        t = vector(p.get("translation", [0, 0, 0]), 3, "translation")
        axis = vector(p.get("axis", [0, 0, 1]), 3, "axis")
        angle = number(p.get("angle", 0), "angle", -360, 360)
        require(np.linalg.norm(axis) > 1e-9, "Zero assembly axis")
        s = s.rotate((0, 0, 0), axis, angle).translate(t)
        placed.append(s)
        records.append({"name": p.get("name", f"part {i + 1}"), "properties": properties(s), "mesh": mesh(s)})
    overlaps = []
    for i, a in enumerate(placed):
        for j, b in enumerate(placed[:i]):
            common = a.intersect(b)
            v = common.Volume()
            if v > 1e-6:
                overlaps.append({"a": j, "b": i, "volume_mm3": v})
    return {"parts": records, "interferences": overlaps, "clearance_pass": not overlaps}


def solve_sketch(points, constraints):
    pts = np.array([vector(p, 2, "point") for p in points], float)
    n = len(pts)
    require(2 <= n <= 80 and 1 <= len(constraints) <= 200, "Sketch size")

    def residual(x):
        x = x.reshape(n, 2)
        out = []
        for c in constraints:
            i = integer(c["i"], "index", 0, n - 1)
            k = c["kind"]
            if k == "fixed":
                out.extend(x[i] - vector(c["at"], 2, "fixed point"))
            else:
                j = integer(c["j"], "index", 0, n - 1)
                diff = x[j] - x[i]
                if k == "distance":
                    out.append(np.linalg.norm(diff) - number(c["value"], "distance", 0, 1e5))
                elif k == "horizontal":
                    out.append(diff[1])
                elif k == "vertical":
                    out.append(diff[0])
                elif k == "coincident":
                    out.extend(diff)
                elif k in ("parallel", "perpendicular", "angle"):
                    a = integer(c["a"], "index", 0, n - 1)
                    b = integer(c["b"], "index", 0, n - 1)
                    u = x[b] - x[a]
                    norm = np.linalg.norm(u) * np.linalg.norm(diff)
                    require(norm > 1e-12, "Degenerate constraint segment")
                    cosine = np.dot(u, diff) / norm
                    if k == "parallel":
                        out.append((u[0] * diff[1] - u[1] * diff[0]) / norm)
                    elif k == "perpendicular":
                        out.append(cosine)
                    else:
                        out.append(cosine - math.cos(math.radians(number(c["value"], "angle", 0, 180))))
                else:
                    raise InputError("Unknown constraint")
        return np.array(out)

    r = least_squares(residual, pts.ravel(), max_nfev=500)
    rank = int(np.linalg.matrix_rank(r.jac))
    return {
        "points": r.x.reshape(n, 2).tolist(),
        "max_residual": float(np.max(np.abs(r.fun))),
        "dof": 2 * n - rank,
        "status": "solved" if np.max(np.abs(r.fun)) < 1e-6 else "conflicting",
    }
