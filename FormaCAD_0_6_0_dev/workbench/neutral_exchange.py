"""STEP AP242 assemblies and semantic tolerances with read-back comparison; honest format matrix."""

from __future__ import annotations
import base64, hashlib, math, tempfile
from pathlib import Path
import numpy as np
from .core import require, number, vector, digest
from .cad import build
from .identity import named_build
from .design_rules import check_gdt

FORMATS = {
    "STEP AP242": ("read", "write", "assembly", "names", "colours", "tolerances"),
    "STEP AP214": ("read", "assembly", "names", "colours"),
    "IGES 5.3": ("read", "write"),
    "STL": ("read", "write"),
    "glTF": ("write",),
    "BREP": ("read", "write"),
}
REFUSED = {
    "CATIA": "licensed vendor library needed",
    "NX": "licensed vendor library needed",
    "SolidWorks": "licensed vendor library needed",
    "Creo": "licensed vendor library needed",
    "Inventor": "licensed vendor library needed",
    "Parasolid XT": "licensed kernel needed",
    "ACIS SAT": "licensed kernel needed",
    "JT": "licensed toolkit needed (ISO 14306 reader is not included)",
}


def format_matrix(name=None):
    """What can be exchanged here, and which formats need a licensed library."""
    if name in REFUSED:
        return {
            "format": name,
            "supported": False,
            "reason": REFUSED[name],
            "route": "export STEP AP242 in the source system",
        }
    require(name is None or name in FORMATS, "Unknown format")
    return {"supported": FORMATS if name is None else {name: FORMATS[name]}, "not_supported": REFUSED}


def _doc():
    from OCP.TDocStd import TDocStd_Document
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.XCAFApp import XCAFApp_Application

    a = XCAFApp_Application.GetApplication_s()
    d = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    a.NewDocument(TCollection_ExtendedString("BinXCAF"), d)
    return d


def _name(label, text=None):
    from OCP.TDataStd import TDataStd_Name
    from OCP.TCollection import TCollection_ExtendedString

    if text is not None:
        TDataStd_Name.Set_s(label, TCollection_ExtendedString(text))
        return text
    n = TDataStd_Name()
    return n.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(), n) else ""


def _write(doc, gdt):
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_AsIs
    from OCP.Interface import Interface_Static
    from OCP.IFSelect import IFSelect_RetDone

    STEPCAFControl_Writer()
    Interface_Static.SetCVal_s("write.step.schema", "AP242DIS")
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    try:
        # the header is taken from the setting that is active when the writer is made
        w = STEPCAFControl_Writer()
        w.SetColorMode(True)
        w.SetNameMode(True)
        w.SetDimTolMode(gdt)
        require(w.Transfer(doc, STEPControl_AsIs), "STEP transfer failed")
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "m.step"
            require(w.Write(str(p)) == IFSelect_RetDone, "STEP file could not be written")
            return p.read_bytes()
    finally:
        Interface_Static.SetCVal_s("write.step.schema", "AP214IS")


def _read(raw, gdt):
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.IFSelect import IFSelect_RetDone

    d = _doc()
    r = STEPCAFControl_Reader()
    r.SetColorMode(True)
    r.SetNameMode(True)
    r.SetGDTMode(gdt)
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "m.step"
        p.write_bytes(raw)
        require(r.ReadFile(str(p)) == IFSelect_RetDone, "STEP file could not be read")
        require(r.Transfer(d), "STEP contents could not be transferred")
    return d


def _trsf(row):
    """placement: translation and axis/angle"""
    from .machine_twin import _rot
    from .motion_depth import _unit

    R = _rot(_unit(row.get("axis", [0, 0, 1])), math.radians(number(row.get("angle_deg", 0), "angle", -3600, 3600)))
    return R, np.array(vector(row.get("translation", [0, 0, 0]), 3, "translation", -1e6, 1e6))


def _location(R, t):
    from OCP.gp import gp_Trsf
    from OCP.TopLoc import TopLoc_Location

    g = gp_Trsf()
    g.SetValues(*R[0], t[0], *R[1], t[1], *R[2], t[2])
    return TopLoc_Location(g)


def export_assembly(parts, assembly):
    """parts: id -> {document, colour}; assembly: id, children [{part|assembly, name, translation, axis, angle_deg}]."""
    from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ColorGen
    from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB

    d = _doc()
    S = XCAFDoc_DocumentTool.ShapeTool_s(d.Main())
    C = XCAFDoc_DocumentTool.ColorTool_s(d.Main())
    L = {}
    want = {}
    shapes = {}
    for k, p in parts.items():
        s, _ = build(p["document"]["features"], p["document"].get("parameters"))
        shapes[k] = s
        L[k] = S.AddShape(s.wrapped, False)
        _name(L[k], k)
        c = vector(p.get("colour", [0.7, 0.7, 0.7]), 3, "colour", 0, 1)
        C.SetColor(L[k], Quantity_Color(*c, Quantity_TOC_RGB), XCAFDoc_ColorGen)
        want[k] = {"volume": s.Volume(), "colour": c}
    made = {}

    def make(a, path):
        require(a["id"] not in path, "Assembly loop")
        if a["id"] in made:
            return made[a["id"]]
        require(a["id"] not in parts, "Assembly and part have the same name")
        l = S.NewShape()
        _name(l, a["id"])
        seen = set()
        for c in a["children"]:
            child = L.get(c.get("part")) if "part" in c else make(c["assembly"], path | {a["id"]})
            require(child is not None, f"Unknown part {c.get('part')}")
            n = c.get("name") or c.get("part") or c["assembly"]["id"]
            require(n not in seen, f"Instance name {n} used twice")
            seen.add(n)
            q = S.AddComponent(l, child, _location(*_trsf(c)))
            _name(q, n)
        made[a["id"]] = l
        return l

    make(assembly, frozenset())
    S.UpdateAssemblies()
    raw = _write(d, False)
    back = import_assembly(base64.b64encode(raw).decode())
    exp = []

    def walk(a, R, t, path):
        for c in a["children"]:
            r, q = _trsf(c)
            A, b = R @ r, R @ q + t
            n = c.get("name") or c.get("part") or c["assembly"]["id"]
            if "part" in c:
                p = c["part"]
                bb = shapes[p].Center()
                exp.append((path + [n], p, A @ np.array([bb.x, bb.y, bb.z]) + b, want[p]))
            else:
                walk(c["assembly"], A, b, path + [n])

    walk(assembly, np.eye(3), np.zeros(3), [])
    bad = []
    got = {tuple(r["path"]): r for r in back["instances"]}
    for path, p, c, w in exp:
        r = got.get(tuple(path))
        if r is None:
            bad.append({"path": path, "issue": "instance missing"})
            continue
        if r["part"] != p:
            bad.append({"path": path, "issue": "part name differs"})
        if np.linalg.norm(np.array(r["center"]) - c) > 1e-4:
            bad.append({"path": path, "issue": "position differs"})
        if abs(r["volume_mm3"] - w["volume"]) > 1e-6 * w["volume"]:
            bad.append({"path": path, "issue": "volume differs"})
        if r["colour"] is None or max(abs(a - b) for a, b in zip(r["colour"], w["colour"])) > 0.01:
            bad.append({"path": path, "issue": "colour differs"})
    if len(got) != len(exp):
        bad.append({"issue": "number of instances differs"})
    return {
        "step_base64": base64.b64encode(raw).decode() if not bad else None,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "round_trip_ok": not bad,
        "differences": bad,
        "instance_count": len(exp),
        "schema": "AP242",
    }


def import_assembly(step_base64):
    """Instances with names, part names, colours, positions and volumes from a STEP file."""
    import cadquery as cq
    from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_ShapeTool
    from OCP.TDF import TDF_LabelSequence, TDF_Label
    from OCP.Quantity import Quantity_Color

    raw = base64.b64decode(step_base64, validate=True)
    require(len(raw) <= 100_000_000, "File too large")
    d = _read(raw, False)
    S = XCAFDoc_DocumentTool.ShapeTool_s(d.Main())
    C = XCAFDoc_DocumentTool.ColorTool_s(d.Main())
    free = TDF_LabelSequence()
    S.GetFreeShapes(free)
    out = []

    def colour(l, shape):
        c = Quantity_Color()
        for k in (XCAFDoc_ColorGen, XCAFDoc_ColorSurf):
            if C.GetColor_s(l, k, c):
                return [c.Red(), c.Green(), c.Blue()]
        return None

    def visit(l, loc, path):
        ref = TDF_Label()
        n = _name(l)
        if XCAFDoc_ShapeTool.IsReference_s(l):
            XCAFDoc_ShapeTool.GetReferredShape_s(l, ref)
            loc = loc.Multiplied(XCAFDoc_ShapeTool.GetLocation_s(l))
            path = path + [n]
            l2 = ref
        else:
            l2 = l
        if XCAFDoc_ShapeTool.IsAssembly_s(l2):
            q = TDF_LabelSequence()
            XCAFDoc_ShapeTool.GetComponents_s(l2, q)
            for i in range(1, q.Length() + 1):
                visit(q.Value(i), loc, path)
        else:
            s = cq.Shape.cast(XCAFDoc_ShapeTool.GetShape_s(l2).Moved(loc))
            c = s.Center()
            out.append(
                {
                    "path": path or [_name(l2)],
                    "part": _name(l2),
                    "colour": colour(l2, s),
                    "volume_mm3": s.Volume(),
                    "center": [c.x, c.y, c.z],
                    "valid": s.isValid(),
                }
            )

    from OCP.TopLoc import TopLoc_Location

    for i in range(1, free.Length() + 1):
        visit(free.Value(i), TopLoc_Location(), [])
    return {"instances": out, "sha256": hashlib.sha256(raw).hexdigest()}


_KIND = {
    "flatness": "Flatness",
    "straightness": "Straightness",
    "cylindricity": "Cylindricity",
    "roundness": "CircularityOrRoundness",
    "perpendicularity": "Perpendicularity",
    "parallelism": "Parallelism",
    "angularity": "Angularity",
    "position": "Position",
    "profile_surface": "ProfileOfSurface",
    "runout": "CircularRunout",
    "total_runout": "TotalRunout",
}


def export_pmi(document, datums, tolerances, dimensions=()):
    """Write tolerances and datums as machine readable AP242 data and read them back to the same faces."""
    import OCP.XCAFDimTolObjects as X
    from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_GeomTolerance, XCAFDoc_Datum, XCAFDoc_Dimension
    from OCP.TCollection import TCollection_HAsciiString
    from OCP.TDF import TDF_LabelSequence

    chk = check_gdt(document, datums, tolerances)
    require(chk["valid"], "Tolerances are not valid: " + "; ".join(q["issue"] for q in chk["issues"][:5]))
    s = named_build(document)
    d = _doc()
    S = XCAFDoc_DocumentTool.ShapeTool_s(d.Main())
    T = XCAFDoc_DocumentTool.DimTolTool_s(d.Main())
    root = S.AddShape(s.shape.wrapped, False)
    _name(root, "part")
    lab = {}

    def face(n):
        if n not in lab:
            require(n in s.names and len(s.names[n]) == 1, f"Face {n} is split or missing")
            l = S.AddSubShape(root, s.names[n][0].wrapped)
            _name(l, n)
            lab[n] = l
        return lab[n]

    seq = lambda l: (q := TDF_LabelSequence(), q.Append(l), q)[2]

    for t in tolerances:
        l = T.AddGeomTolerance()
        T.SetGeomTolerance(seq(face(t["face"])), l)
        g = XCAFDoc_GeomTolerance.Set_s(l)
        o = X.XCAFDimTolObjects_GeomToleranceObject()
        o.SetType(getattr(X, "XCAFDimTolObjects_GeomToleranceType_" + _KIND[t["kind"]]))
        o.SetValue(float(t["value_mm"]))
        if t["kind"] == "position":
            o.SetTypeOfValue(X.XCAFDimTolObjects_GeomToleranceTypeValue_Diameter)
        if t.get("modifier"):
            o.SetMaterialRequirementModifier(getattr(X, "XCAFDimTolObjects_GeomToleranceMatReqModif_" + t["modifier"]))
        o.SetSemanticName(TCollection_HAsciiString(t["id"]))
        g.SetObject(o)
        for i, r in enumerate(t.get("datums", [])):
            m = T.AddDatum()
            T.SetDatum(seq(face(datums[r])), m)
            a = XCAFDoc_Datum.Set_s(m)
            b = X.XCAFDimTolObjects_DatumObject()
            b.SetName(TCollection_HAsciiString(r))
            b.SetPosition(i + 1)
            a.SetObject(b)
            T.SetDatumToGeomTol(m, l)
    for q in dimensions:
        l = T.AddDimension()
        T.SetDimension(face(q["face"]), l)
        g = XCAFDoc_Dimension.Set_s(l)
        o = X.XCAFDimTolObjects_DimensionObject()
        o.SetType(X.XCAFDimTolObjects_DimensionType_Size_Diameter)
        o.SetValue(float(q["value_mm"]))
        o.SetUpperTolValue(float(q["upper_mm"]))
        o.SetLowerTolValue(float(q["lower_mm"]))
        g.SetObject(o)
    raw = _write(d, True)
    back = import_pmi(base64.b64encode(raw).decode(), document)
    bad = []
    sig = lambda t: (t["kind"], t["face"], round(t["value_mm"], 9), tuple(t.get("datums", [])), t.get("modifier"))
    A = sorted(map(repr, map(sig, tolerances)))
    B = sorted(map(repr, map(sig, back["tolerances"])))
    if A != B:
        bad.append({"written": A, "read": B})
    if {r: datums[r] for t in tolerances for r in t.get("datums", [])} != back["datums"]:
        bad.append({"issue": "datum faces differ", "read": back["datums"]})
    if sorted((q["face"], round(q["value_mm"], 6)) for q in dimensions) != sorted(
        (q["face"], round(q["value_mm"], 6)) for q in back["dimensions"]
    ):
        bad.append({"issue": "dimensions differ", "read": back["dimensions"]})
    return {
        "step_base64": base64.b64encode(raw).decode() if not bad else None,
        "round_trip_ok": not bad,
        "differences": bad,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "entities": {k: raw.count(k.encode()) for k in ("GEOMETRIC_TOLERANCE", "DATUM(", "DIMENSIONAL_SIZE")},
        "schema": "AP242",
        "model_sha256": digest(document),
    }


def import_pmi(step_base64, document):
    """Read tolerances and connect them to the named faces of the given model by geometry."""
    import cadquery as cq
    import OCP.XCAFDimTolObjects as X
    from OCP.XCAFDoc import (
        XCAFDoc_DocumentTool,
        XCAFDoc_GeomTolerance,
        XCAFDoc_Datum,
        XCAFDoc_Dimension,
        XCAFDoc_DimTolTool,
        XCAFDoc_ShapeTool,
    )
    from OCP.TDF import TDF_LabelSequence

    raw = base64.b64decode(step_base64, validate=True)
    require(len(raw) <= 100_000_000, "File too large")
    s = named_build(document)
    d = _read(raw, True)
    T = XCAFDoc_DocumentTool.DimTolTool_s(d.Main())
    key = lambda f: (f.geomType(), *np.round([*f.Center().toTuple(), f.Area()], 4))
    idx = {}
    for n, fs in s.names.items():
        for f in fs:
            idx[key(f)] = n

    def faces(l):
        a, b = TDF_LabelSequence(), TDF_LabelSequence()
        XCAFDoc_DimTolTool.GetRefShapeLabel_s(l, a, b)
        out = []
        for i in range(1, a.Length() + 1):
            for f in cq.Shape.cast(XCAFDoc_ShapeTool.GetShape_s(a.Value(i))).Faces():
                k = key(f)
                n = idx.get(k)
                if n is None:
                    n = next(
                        (
                            m
                            for q, m in idx.items()
                            if q[0] == k[0] and max(abs(x - y) for x, y in zip(q[1:], k[1:])) < 1e-3
                        ),
                        "not found",
                    )
                out.append(n)
        return out

    kinds = {int(getattr(X, "XCAFDimTolObjects_GeomToleranceType_" + v)): k for k, v in _KIND.items()}
    tol = []
    D = {}
    dim = []
    L = TDF_LabelSequence()
    T.GetGeomToleranceLabels(L)
    for i in range(1, L.Length() + 1):
        l = L.Value(i)
        g = XCAFDoc_GeomTolerance.Set_s(l)
        o = g.GetObject()
        q = TDF_LabelSequence()
        ds = []
        XCAFDoc_DimTolTool.GetDatumWithObjectOfTolerLabels_s(l, q)
        for j in range(1, q.Length() + 1):
            a = XCAFDoc_Datum.Set_s(q.Value(j))
            b = a.GetObject()
            n = b.GetName().ToCString()
            ds.append((b.GetPosition(), n))
            f = faces(q.Value(j))
            if f:
                D[n] = f[0]
        f = faces(l)
        m = int(o.GetMaterialRequirementModifier())
        tol.append(
            {
                "id": o.GetSemanticName().ToCString() if o.GetSemanticName() else "",
                "kind": kinds.get(int(o.GetType()), "other"),
                "face": f[0] if f else "not found",
                "value_mm": o.GetValue(),
                "datums": [n for _, n in sorted(ds)],
                "modifier": {
                    int(X.XCAFDimTolObjects_GeomToleranceMatReqModif_M): "M",
                    int(X.XCAFDimTolObjects_GeomToleranceMatReqModif_L): "L",
                }.get(m),
            }
        )
    L = TDF_LabelSequence()
    T.GetDimensionLabels(L)
    for i in range(1, L.Length() + 1):
        l = L.Value(i)
        g = XCAFDoc_Dimension.Set_s(l)
        o = g.GetObject()
        f = faces(l)
        dim.append(
            {
                "face": f[0] if f else "not found",
                "value_mm": o.GetValue(),
                "upper_mm": o.GetUpperTolValue(),
                "lower_mm": o.GetLowerTolValue(),
            }
        )
    return {"tolerances": tol, "datums": D, "dimensions": dim}
