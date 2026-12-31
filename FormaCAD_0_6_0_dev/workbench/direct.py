"""Direct B-rep editing, imported solid recovery, and geometry-based manufacturing recognition."""

from __future__ import annotations
import base64, tempfile, math
from pathlib import Path
import numpy as np
import cadquery as cq
from .core import require, number, digest, InputError
from .cad import shape_of, properties, mesh, export_shape, build


def load_solid(raw: bytes, fmt: str):
    require(isinstance(raw, bytes) and 0 < len(raw) <= 15_000_000, "Exchange file size")
    fmt = fmt.upper()
    require(fmt in ("STEP", "BREP", "IGES"), "Unsupported exact solid format")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "part"
        path.write_bytes(raw)
        if fmt == "STEP":
            solid = cq.importers.importStep(str(path)).val()
        elif fmt == "BREP":
            solid = cq.Shape.importBrep(str(path))
        else:
            from OCP.IGESControl import IGESControl_Reader
            from OCP.IFSelect import IFSelect_RetDone

            reader = IGESControl_Reader()
            require(reader.ReadFile(str(path)) == IFSelect_RetDone, "Invalid IGES")
            reader.TransferRoots()
            solid = cq.Shape.cast(reader.OneShape())
        return shape_of(solid)


def _shape(document=None, encoded=None, fmt="BREP"):
    require((document is None) != (encoded is None), "Supply exactly one parametric document or encoded solid")
    if document is not None:
        return build(document["features"], document.get("parameters"))[0]
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise InputError("Invalid encoded geometry") from exc
    return load_solid(raw, fmt)


def face_signatures(document=None, encoded=None, fmt="BREP"):
    solid = _shape(document, encoded, fmt)
    result = []
    for i, f in enumerate(solid.Faces()):
        b = f.BoundingBox()
        data = {
            "surface": f.geomType(),
            "center_mm": list(f.Center().toTuple()),
            "area_mm2": f.Area(),
            "box": [b.xmin, b.ymin, b.zmin, b.xmax, b.ymax, b.zmax],
        }
        if f.geomType() == "PLANE":
            data["normal"] = list(f.normalAt().toTuple())
        result.append({"index": i, "signature": digest(data), **data})
    return {"faces": result, "properties": properties(solid)}


def move_planar_face(signature, offset_mm, document=None, encoded=None, fmt="BREP"):
    """Direct planar push/pull implemented by exact extrusion and Boolean.
    Supports faces whose swept prism is valid; adjacent-face propagation, fillet
    reconstruction and general synchronous edits need additional algorithms.
    """
    solid = _shape(document, encoded, fmt)
    signs = face_signatures(document, encoded, fmt)["faces"]
    matches = [r for r in signs if r["signature"] == signature]
    require(len(matches) == 1 and matches[0]["surface"] == "PLANE", "Face identity missing, ambiguous or not planar")
    face = solid.Faces()[matches[0]["index"]]
    d = number(offset_mm, "offset", -5000, 5000)
    require(abs(d) > 1e-7, "Zero face offset")
    n = face.normalAt()
    direction = n.multiply(d)
    prism = cq.Solid.extrudeLinear(face.outerWire(), face.innerWires(), direction)
    before = solid.Volume()
    changed = solid.fuse(prism) if d > 0 else solid.cut(prism)
    changed = shape_of(changed)
    after = changed.Volume()
    require((after - before) * d > 1e-8, "Face move had no intended volume effect")
    # Report exact volume and a checked model. No claim of preservation of unrelated design intent.
    return {
        "original_volume_mm3": before,
        "edited_volume_mm3": after,
        "delta_mm": d,
        "properties": properties(changed),
        "mesh": mesh(changed),
        "brep_base64": base64.b64encode(export_shape(changed, "BREP")).decode(),
        "scope": "direct planar prism edit; imported feature history not reconstructed",
    }


def recognize_holes(document=None, encoded=None, fmt="BREP", axis_tolerance=0.001):
    """Find inward cylindrical faces aligned with global Z, and classify open ends.
    Faces with partial cylindrical arcs or complex intersecting bores remain advisory.
    """
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    solid = _shape(document, encoded, fmt)
    tol = number(axis_tolerance, "axis tolerance", 1e-6, 0.05)
    holes = []
    for i, f in enumerate(solid.Faces()):
        if f.geomType() != "CYLINDER":
            continue
        surf = BRepAdaptor_Surface(f.wrapped)
        cyl = surf.Cylinder()
        axis = cyl.Axis().Direction()
        center = cyl.Location()
        r = cyl.Radius()
        if abs(axis.Z()) < 1 - tol:
            continue
        b = f.BoundingBox()
        h = b.zlen
        if h < 1e-5:
            continue
        expected = 2 * math.pi * r * h
        full = abs(f.Area() - expected) <= max(0.001, expected * 0.015)
        # Cylindrical inner faces have normals pointing radially toward the bore.
        sample = f.positionAt(
            (surf.FirstUParameter() + surf.LastUParameter()) / 2, (surf.FirstVParameter() + surf.LastVParameter()) / 2
        )
        n = f.normalAt(sample)
        radial = np.array([sample.x - center.X(), sample.y - center.Y(), 0])
        if np.dot(radial, [n.x, n.y, n.z]) >= -1e-8:
            continue
        z0, z1 = b.zmin, b.zmax
        x, y = center.X(), center.Y()
        eps = max(1e-4, h * 0.0001)
        lower_open = not solid.isInside(cq.Vector(x, y, z0 - eps), 1e-7)
        upper_open = not solid.isInside(cq.Vector(x, y, z1 + eps), 1e-7)
        holes.append(
            {
                "face_index": i,
                "center_xy_mm": [x, y],
                "diameter_mm": 2 * r,
                "z_bottom_mm": z0,
                "z_top_mm": z1,
                "full_cylinder": full,
                "type": "through"
                if lower_open and upper_open
                else ("blind_from_top" if upper_open else "complex_or_side_entry"),
                "candidate": bool(full and upper_open),
            }
        )
    return {
        "holes": holes,
        "scope": "Z-aligned cylindrical feature recognition; verify intersections, PMI and setup geometry",
    }


def hole_plan(document=None, encoded=None, fmt="BREP", tool_library=None):
    from .manufacturing import select_tool

    r = recognize_holes(document, encoded, fmt)
    ops = []
    blocked = []
    for h in r["holes"]:
        if not h["candidate"]:
            blocked.append({"hole": h, "reason": "nonqualified geometric feature"})
            continue
        if tool_library is None:
            blocked.append({"hole": h, "reason": "no tool library"})
            continue
        try:
            t = select_tool(
                {"strategy": "drill", "depth_mm": h["z_top_mm"] - h["z_bottom_mm"], "width_mm": h["diameter_mm"]},
                tool_library,
            )
        except InputError as exc:
            blocked.append({"hole": h, "reason": str(exc)})
            continue
        ops.append(
            {
                "strategy": "drill",
                "holes": [h["center_xy_mm"]],
                "depth": h["z_bottom_mm"],
                "stepdown": min(h["z_top_mm"] - h["z_bottom_mm"], t["flute_mm"]),
                "tool": t["id"],
            }
        )
    return {
        "operations": ops,
        "unplanned": blocked,
        "scope": "feature-based proposal; determine actual stock/setup, probing, controller and release separately",
    }
