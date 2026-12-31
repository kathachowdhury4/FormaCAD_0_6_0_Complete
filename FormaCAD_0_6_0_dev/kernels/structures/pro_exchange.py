"""IFC4 exchange and connector scripts for Revit and Tekla Structures.

The IFC writer creates physical beams, columns, braces, slabs and walls with
extruded profiles in metres, plus the design section name as a property.
"""

from __future__ import annotations

import datetime
import math
import re
import uuid

import numpy as np

from kernels.structures.engine import plain
from kernels.structures.pro_sections import section
from kernels.structures.pro_solver import ProModel
from kernels.structures.schema import ModelError, num, require

CH = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$"


def _guid(name: str) -> str:
    """Stable IFC GlobalId, so that repeated exports update the same objects."""
    n = uuid.uuid5(uuid.UUID("6ba7b811-9dad-11d1-80b4-00c04fd430c8"), "forma:" + name).int
    out = ""
    for _ in range(22):
        n, r = divmod(n, 64)
        out = CH[r] + out
    return out


def _s(t: object) -> str:
    return "'" + "".join(c if 32 <= ord(c) < 127 and c not in "'\\" else "_" for c in str(t)) + "'"


class _Ifc:
    def __init__(self) -> None:
        self.rows: list = []
        self.cache: dict = {}

    def add(self, text: str) -> str:
        self.rows.append(text)
        return f"#{len(self.rows)}"

    def one(self, text: str) -> str:
        if text not in self.cache:
            self.cache[text] = self.add(text)
        return self.cache[text]

    def pt(self, v: object) -> str:
        return self.one("IFCCARTESIANPOINT((" + ",".join(f"{float(q):.6f}" for q in v) + "))")

    def dr(self, v: object) -> str:
        return self.one("IFCDIRECTION((" + ",".join(f"{float(q):.9f}" for q in v) + "))")


def _profile(f: _Ifc, s: dict, name: str) -> str:
    ax = f"IFCAXIS2PLACEMENT2D({f.pt((0, 0))},{f.dr((1, 0))})"
    p = f.one(ax)
    r = lambda v: f"{v:.6f}"
    k = s.get("shape")
    if k == "I":
        return f.one(
            f"IFCISHAPEPROFILEDEF(.AREA.,{_s(name)},{p},{r(s['b'])},{r(s['h'])},{r(s['tw'])},{r(s['tf'])},{r(s['r']) if s['r'] > 0 else '$'},$,$)"
        )
    if k == "C":
        return f.one(
            f"IFCUSHAPEPROFILEDEF(.AREA.,{_s(name)},{p},{r(s['h'])},{r(s['b'])},{r(s['tw'])},{r(s['tf'])},$,$,$)"
        )
    if k == "L":
        return f.one(f"IFCLSHAPEPROFILEDEF(.AREA.,{_s(name)},{p},{r(s['h'])},{r(s['b'])},{r(s['tw'])},$,$,$)")
    if k == "T":
        return f.one(
            f"IFCTSHAPEPROFILEDEF(.AREA.,{_s(name)},{p},{r(s['h'])},{r(s['b'])},{r(s['tw'])},{r(s['tf'])},$,$,$,$,$)"
        )
    if k == "BOX":
        return f.one(f"IFCRECTANGLEHOLLOWPROFILEDEF(.AREA.,{_s(name)},{p},{r(s['b'])},{r(s['h'])},{r(s['tw'])},$,$)")
    if k == "PIPE":
        return f.one(f"IFCCIRCLEHOLLOWPROFILEDEF(.AREA.,{_s(name)},{p},{r(s['h'] / 2)},{r(s['tw'])})")
    if k == "CIRC":
        return f.one(f"IFCCIRCLEPROFILEDEF(.AREA.,{_s(name)},{p},{r(s['h'] / 2)})")
    if k == "RECT":
        return f.one(f"IFCRECTANGLEPROFILEDEF(.AREA.,{_s(name)},{p},{r(s['b'])},{r(s['h'])})")
    # Built-up or user section: rectangle with the same area and depth keeps quantities right.
    h = 2 * s.get("cz", math.sqrt(s["A"]) / 2)
    return f.one(f"IFCRECTANGLEPROFILEDEF(.AREA.,{_s(name)},{p},{r(s['A'] / h)},{r(h)})")


def ifc_export(model: dict, project: str | None = None) -> dict:
    """Write a model as an IFC4 coordination file."""
    m = ProModel(model)
    f = _Ifc()
    up = m.up
    rot = (lambda v: np.array(v, float)) if up == 2 else (lambda v: np.array([v[0], -v[2], v[1]], float))
    name = project or m.name
    org = f.add("IFCORGANIZATION($,'Forma',$,$,$)")
    per = f.add("IFCPERSON($,'User',$,$,$,$,$,$)")
    po = f.add(f"IFCPERSONANDORGANIZATION({per},{org},$)")
    app = f.add(f"IFCAPPLICATION({org},'0.4','Forma','FORMA')")
    own = f.add(
        f"IFCOWNERHISTORY({po},{app},$,.NOCHANGE.,$,$,$,{int(datetime.datetime.now(datetime.UTC).timestamp())})"
    )
    un = [
        f.add(f"IFCSIUNIT(*,.{a}.,$,.{b}.)")
        for a, b in (
            ("LENGTHUNIT", "METRE"),
            ("AREAUNIT", "SQUARE_METRE"),
            ("VOLUMEUNIT", "CUBIC_METRE"),
            ("PLANEANGLEUNIT", "RADIAN"),
        )
    ]
    ua = f.add(f"IFCUNITASSIGNMENT(({','.join(un)}))")
    wcs = f.add(f"IFCAXIS2PLACEMENT3D({f.pt((0, 0, 0))},{f.dr((0, 0, 1))},{f.dr((1, 0, 0))})")
    ctx = f.add(f"IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,{wcs},$)")
    body = f.add(f"IFCGEOMETRICREPRESENTATIONSUBCONTEXT('Body','Model',*,*,*,*,{ctx},$,.MODEL_VIEW.,$)")
    pj = f.add(f"IFCPROJECT({_s(_guid(name + 'project'))},{own},{_s(name)},$,$,$,$,({ctx}),{ua})")
    lp = f.add(f"IFCLOCALPLACEMENT($,{wcs})")
    site = f.add(f"IFCSITE({_s(_guid(name + 'site'))},{own},'Site',$,$,{lp},$,$,.ELEMENT.,$,$,$,$,$)")
    bld = f.add(f"IFCBUILDING({_s(_guid(name + 'building'))},{own},{_s(name)},$,$,{lp},$,$,.ELEMENT.,$,$,$)")
    X = np.array([rot(x) for x in m.X])
    from kernels.structures.pro_loads import storeys

    beams = [e for e in range(len(m.mids)) if abs(m.E[e, 0, up]) < 0.3]
    lev = {round(float(X[m.conn[e], 2].mean()), 2) for e in beams} | {
        round(float(X[p, 2].mean()), 2) for p in m.pnodes if np.ptp(X[p, 2]) < 0.01
    }
    lev = sorted(lev | {round(float(X[:, 2].min()), 2)})
    lev = lev if len(lev) <= 200 else [round(float(X[g[0], 2]), 2) for g in storeys(m)][:200]
    st = [
        f.add(
            f"IFCBUILDINGSTOREY({_s(_guid(name + f'storey{z}'))},{own},{_s(f'Level {z:.2f}')},$,$,{lp},$,$,.ELEMENT.,{z:.4f})"
        )
        for z in lev
    ]
    f.add(f"IFCRELAGGREGATES({_s(_guid(name + 'r1'))},{own},$,$,{pj},({site}))")
    f.add(f"IFCRELAGGREGATES({_s(_guid(name + 'r2'))},{own},$,$,{site},({bld}))")
    f.add(f"IFCRELAGGREGATES({_s(_guid(name + 'r3'))},{own},$,$,{bld},({','.join(st)}))")
    inside: dict = {}
    mats: dict = {}
    level = lambda z: st[max(0, int(np.searchsorted(lev, z + 0.05)) - 1)]
    count = {"IfcBeam": 0, "IfcColumn": 0, "IfcMember": 0, "IfcSlab": 0, "IfcWall": 0}
    phys = {s: k for k, v in m.raw.get("physical", {}).items() for s in v}
    done = set()
    psets: dict = {}

    def element(kind: str, ident: str, solid: str, typ: str, z: float, tag: str, mat: str, sec: str) -> None:
        sh = f.add(f"IFCSHAPEREPRESENTATION({body},'Body','SweptSolid',({solid}))")
        ps = f.add(f"IFCPRODUCTDEFINITIONSHAPE($,$,({sh}))")
        e = f.add(
            f"{kind.upper()}({_s(_guid(name + kind + ident))},{own},{_s(ident)},$,{_s(tag)},{lp},{ps},{_s(ident)},{typ})"
        )
        count[kind] += 1
        inside.setdefault(level(z), []).append(e)
        mats.setdefault(mat, []).append(e)
        psets.setdefault((sec, mat), []).append(e)

    for e, k in enumerate(m.mids):
        idn, P = k, X[m.conn[e]] + np.array([rot(o) for o in m.off[e]])
        if k in phys:  # export split members once, as the original physical member
            idn = phys[k]
            if idn in done:
                continue
            seg = [m.mix[q] for q in m.raw["physical"][idn] if q in m.mix]
            if len({m.msec[q] for q in seg}) == 1:
                done.add(idn)
                P = np.array([X[m.conn[seg[0], 0]], X[m.conn[seg[-1], 1]]])
            else:
                idn = k
        s = m.secs[m.msec[e]]
        nm = s.get("name", m.msec[e])
        x, ydir = P[1] - P[0], rot(m.E[e, 1])
        L = float(np.linalg.norm(x))
        x = x / L
        # Profile x axis is the width (local y), profile y axis the depth (local z).
        pos = f.add(f"IFCAXIS2PLACEMENT3D({f.pt(P[0])},{f.dr(x)},{f.dr(ydir)})")
        sol = f.add(f"IFCEXTRUDEDAREASOLID({_profile(f, s, nm)},{pos},{f.dr((0, 0, 1))},{L:.6f})")
        v = abs(x[2])
        kind, typ = (
            ("IfcColumn", ".COLUMN.")
            if v > 0.95
            else ("IfcBeam", ".BEAM.")
            if v < 0.3 and m.kind[e] == 0
            else ("IfcMember", ".BRACE.")
        )
        element(
            kind,
            idn,
            sol,
            typ,
            float(P[:, 2].min() if kind != "IfcBeam" else P[:, 2].mean()),
            nm,
            m.mmat[e],
            nm,
        )
    panels = m.raw.get("mesh", {})
    drawn = set()
    for e, k in enumerate(m.pids):
        g = k.rsplit("-", 2)
        pan = g[0] if len(g) == 3 and g[0] in panels else None
        idn, Q = k, X[m.pnodes[e]]
        if pan:
            nu, nv = panels[pan]["divisions"]
            whole = all(f"{pan}-{i}-{j}" in m.pix for i in range(nu) for j in range(nv))
            if whole:  # one object per panel; panels with openings keep their mesh cells
                if pan in drawn:
                    continue
                drawn.add(pan)
                cell = lambda i, j, c, pan=pan: X[m.pnodes[m.pix[f"{pan}-{i}-{j}"]][c]]
                idn, Q = pan, np.array([cell(0, 0, 0), cell(nu - 1, 0, 1), cell(nu - 1, nv - 1, 2), cell(0, nv - 1, 3)])
        n = np.cross(Q[1] - Q[0], Q[2] - Q[0])
        n /= np.linalg.norm(n)
        u = (Q[1] - Q[0]) / np.linalg.norm(Q[1] - Q[0])
        w = np.cross(n, u)
        c = [(float((q - Q[0]) @ u), float((q - Q[0]) @ w)) for q in Q]
        pl = f.add("IFCPOLYLINE((" + ",".join(f.pt(q) for q in [*c, c[0]]) + "))")
        t = float(m.pthk[e])
        pr = f.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,{_s(f'T{t * 1000:.0f}')},{pl})")
        pos = f.add(f"IFCAXIS2PLACEMENT3D({f.pt(Q[0] - n * t / 2)},{f.dr(n)},{f.dr(u)})")
        sol = f.add(f"IFCEXTRUDEDAREASOLID({pr},{pos},{f.dr((0, 0, 1))},{t:.6f})")
        wall = abs(n[2]) < 0.5
        element(
            "IfcWall" if wall else "IfcSlab",
            idn,
            sol,
            ".SOLIDWALL." if wall else ".FLOOR.",
            float(Q[:, 2].min()),
            f"T{t * 1000:.0f}",
            m.pmat[e],
            f"T{t * 1000:.0f}",
        )
    for i, (a, es) in enumerate(inside.items()):
        f.add(f"IFCRELCONTAINEDINSPATIALSTRUCTURE({_s(_guid(name + f'c{i}'))},{own},$,$,({','.join(es)}),{a})")
    for k, es in mats.items():
        g = m.mats[k].get("grade") or m.mats[k].get("label") or k
        q = f.add(f"IFCMATERIAL({_s(g)},$,$)")
        f.add(f"IFCRELASSOCIATESMATERIAL({_s(_guid(name + 'm' + k))},{own},$,$,({','.join(es)}),{q})")
    for (sec, mat), es in psets.items():
        v = [
            f.add(f"IFCPROPERTYSINGLEVALUE({_s(a)},$,IFCLABEL({_s(b)}),$)")
            for a, b in (("Section", sec), ("Material", mat))
        ]
        q = f.add(f"IFCPROPERTYSET({_s(_guid(name + 'p' + sec + mat))},{own},'Forma_Design',$,({','.join(v)}))")
        f.add(f"IFCRELDEFINESBYPROPERTIES({_s(_guid(name + 'd' + sec + mat))},{own},$,$,({','.join(es)}),{q})")
    now = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S")
    head = (
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('ViewDefinition [ReferenceView_V1.2]'),'2;1');\n"
        f"FILE_NAME({_s(name + '.ifc')},'{now}',('User'),('Forma'),'Forma','Forma','');\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
    )
    text = head + "\n".join(f"#{i + 1}={r};" for i, r in enumerate(f.rows)) + "\nENDSEC;\nEND-ISO-10303-21;\n"
    return {
        "ifc_text": text,
        "objects": count,
        "storeys": len(lev),
        "note": "Coordination model: physical members and sections, no loads or supports",
    }


def ifc_import(text: str, material: dict | None = None, join_mm: float = 50.0) -> dict:
    """Read straight extruded beams, columns and braces from an IFC4 or IFC2x3 file into an analysis model.

    Needs the optional ``ifcopenshell`` package. Member ends closer than ``join_mm`` are joined.
    """
    try:
        import ifcopenshell
        import ifcopenshell.util.placement as up_
        import ifcopenshell.util.unit as uu
    except ImportError as exc:
        raise ModelError("Install the optional package ifcopenshell to read IFC files") from exc
    require(isinstance(text, str) and text.lstrip().startswith("ISO-10303-21"), "Provide IFC file text")
    try:
        f = ifcopenshell.file.from_string(text)
    except Exception as exc:
        raise ModelError("The IFC file could not be read") from exc
    k = uu.calculate_unit_scale(f)
    tol = num(join_mm, "join distance", 0, 1000) / 1000
    ends, secs, mem, skipped = [], {}, [], []
    for e in [*f.by_type("IfcBeam"), *f.by_type("IfcColumn"), *f.by_type("IfcMember")]:
        solid = None
        for r in e.Representation.Representations if e.Representation else ():
            if r.RepresentationIdentifier in ("Body", None):
                for it in r.Items:
                    T = np.eye(4)
                    if it.is_a("IfcMappedItem"):
                        T = up_.get_mappeditem_transformation(it)
                        it = it.MappingSource.MappedRepresentation.Items[0]
                    while it.is_a("IfcBooleanResult"):
                        it = it.FirstOperand
                    if it.is_a("IfcExtrudedAreaSolid"):
                        solid = it, T
        tag = e.Name or e.GlobalId
        if solid is None:
            skipped.append({"element": tag, "reason": "no straight extrusion"})
            continue
        it, T = solid
        M = up_.get_local_placement(e.ObjectPlacement) @ T @ up_.get_axis2placement(it.Position)
        d = np.array(it.ExtrudedDirection.DirectionRatios, float)
        a = M[:3, 3] * k
        b = a + M[:3, :3] @ d / np.linalg.norm(d) * it.Depth * k
        p = it.SweptArea
        try:
            spec = _read_profile(p, k)
        except ModelError as ex:
            skipped.append({"element": tag, "reason": str(ex)})
            continue
        key = repr(sorted(spec.items()))
        secs.setdefault(key, {"id": f"SEC{len(secs) + 1}", **spec})
        if np.linalg.norm(b - a) < 1e-3:
            skipped.append({"element": tag, "reason": "zero length"})
            continue
        ends.append((a, b))
        mem.append({"tag": tag, "section": secs[key]["id"], "ref": (M[:3, :3] @ np.array([0.0, 1, 0])).tolist()})
    require(mem, "No straight beams, columns or braces were found")
    pts = np.array([q for e in ends for q in e])
    own = -np.ones(len(pts), int)
    keep: list = []
    from scipy.spatial import cKDTree

    tree = cKDTree(pts)
    for i in range(len(pts)):
        if own[i] < 0:
            near = [j for j in tree.query_ball_point(pts[i], max(tol, 1e-6)) if own[j] < 0]
            own[near] = len(keep)
            keep.append(pts[i])
    z0 = min(q[2] for q in keep)
    nodes = [
        {"id": f"N{i + 1}", "xyz": [float(v) for v in q], "fix": [bool(q[2] < z0 + 0.05)] * 6}
        for i, q in enumerate(keep)
    ]
    rows, seen = [], set()
    for i, r in enumerate(mem):
        a, b = int(own[2 * i]), int(own[2 * i + 1])
        if a == b:
            skipped.append({"element": r["tag"], "reason": "shorter than the join distance"})
            continue
        n = re.sub(r"[^A-Za-z0-9_.-]", "_", str(r["tag"]))[:34].lstrip("_.-") or f"E{i + 1}"
        while n in seen:
            n = f"{n[:32]}-{i + 1}"
        seen.add(n)
        rows.append(
            {
                "id": n,
                "i": f"N{a + 1}",
                "j": f"N{b + 1}",
                "material": "M",
                "section": r["section"],
                "ref": r["ref"],
            }
        )
    used = {q for r in rows for q in (r["i"], r["j"])}
    model = {
        "name": "IFC import",
        "units": "SI",
        "up": "Z",
        "nodes": [n for n in nodes if n["id"] in used],
        "materials": [
            {
                "id": "M",
                **(material or {"E": 2.0e11, "G": 7.7e10, "rho": 7850, "alpha": 1.2e-5, "grade": "E250"}),
            }
        ],
        "sections": list(secs.values()),
        "members": rows,
        "cases": [{"id": "SELF", "gravity": [0, 0, -9.80665]}],
    }
    from kernels.structures.pro_mesh import _Editor

    ed = _Editor(model)  # beams framing into the side of a member need a node there
    split = ed.split_members([n["id"] for n in model["nodes"]])
    ProModel(ed.m)
    return plain(
        {
            "model": ed.m,
            "members": len(rows),
            "members_split": split,
            "skipped": skipped,
            "note": "Lowest nodes were fixed as supports. Physical models have offsets: check that all members meet, then set releases and loads",
        }
    )


def _read_profile(p: object, k: float) -> dict:
    n = str(p.ProfileName or "").upper().replace(" ", "")
    if n:
        try:
            section(n)
            return {"profile": n}
        except ModelError:
            pass
    mm = lambda v: f"{v * k * 1e3:.6g}"
    t = p.is_a()
    if t == "IfcIShapeProfileDef":
        return {"profile": f"PG{mm(p.OverallDepth)}X{mm(p.OverallWidth)}X{mm(p.WebThickness)}X{mm(p.FlangeThickness)}"}
    if t == "IfcRectangleHollowProfileDef":
        return {"profile": f"RHS{mm(p.YDim)}X{mm(p.XDim)}X{mm(p.WallThickness)}"}
    if t == "IfcRectangleProfileDef":
        return {"profile": f"RECT{mm(p.XDim)}X{mm(p.YDim)}"}
    if t == "IfcCircleHollowProfileDef":
        return {"profile": f"CHS{mm(2 * p.Radius)}X{mm(p.WallThickness)}"}
    if t == "IfcCircleProfileDef":
        return {"profile": f"CIRC{mm(2 * p.Radius)}"}
    if t == "IfcLShapeProfileDef":
        return {"profile": f"ISA{mm(p.Depth)}X{mm(p.Width or p.Depth)}X{mm(p.Thickness)}"}
    if t == "IfcTShapeProfileDef":
        return {"profile": f"TEE{mm(p.Depth)}X{mm(p.FlangeWidth)}X{mm(p.WebThickness)}X{mm(p.FlangeThickness)}"}
    raise ModelError(f"profile {t} {n or 'without a name'} is not supported")


REVIT = '''# -*- coding: utf-8 -*-
"""Forma link for Revit (run with pyRevit or RevitPythonShell).

NOT TESTED inside Revit by Forma: try it on a copy of your project first.
It reads the model saved by Forma as JSON, creates structural framing and
columns, and updates them on later runs by the id kept in the Comments parameter.
"""
import json, math
from Autodesk.Revit.DB import *
from Autodesk.Revit.DB.Structure import StructuralType
from pyrevit import forms, revit

doc = revit.doc
path = forms.pick_file(file_ext="json", title="Forma model")
data = json.load(open(path))
FT = 1.0 / 0.3048
up = data.get("up", "Z")
def xyz(p):
    if up == "Y":
        p = [p[0], -p[2], p[1]]
    return XYZ(p[0] * FT, p[1] * FT, p[2] * FT)
nodes = dict((n["id"], n["xyz"]) for n in data["nodes"])
sections = dict((s["id"], s.get("profile", s["id"])) for s in data["sections"])
levels = sorted(FilteredElementCollector(doc).OfClass(Level), key=lambda l: l.Elevation)
symbols = {}
for cat in (BuiltInCategory.OST_StructuralFraming, BuiltInCategory.OST_StructuralColumns):
    for s in FilteredElementCollector(doc).OfCategory(cat).OfClass(FamilySymbol):
        name = Element.Name.GetValue(s).upper().replace(" ", "").replace("-", "")
        symbols[(cat, name)] = s
existing = {}
for cat in (BuiltInCategory.OST_StructuralFraming, BuiltInCategory.OST_StructuralColumns):
    for e in FilteredElementCollector(doc).OfCategory(cat).WhereElementIsNotElementType():
        c = e.get_Parameter(BuiltInParameter.ALL_MODEL_INSTANCE_COMMENTS)
        if c and (c.AsString() or "").startswith("SL:"):
            existing[c.AsString()] = e
missing, made, changed = set(), 0, 0
with revit.Transaction("Forma update"):
    for m in data["members"]:
        a, b = xyz(nodes[m["i"]]), xyz(nodes[m["j"]])
        if a.Z > b.Z:
            a, b = b, a
        vertical = abs(b.Z - a.Z) > 0.95 * a.DistanceTo(b)
        cat = BuiltInCategory.OST_StructuralColumns if vertical else BuiltInCategory.OST_StructuralFraming
        name = sections[m["section"]].upper().replace(" ", "").replace("-", "")
        sym = symbols.get((cat, name))
        if sym is None:
            missing.add(name)
            continue
        if not sym.IsActive:
            sym.Activate()
        key, line = "SL:" + m["id"], Line.CreateBound(a, b)
        e = existing.get(key)
        if e is not None:
            if e.Location and isinstance(e.Location, LocationCurve):
                e.Location.Curve = line
            if e.Symbol.Id != sym.Id:
                e.Symbol = sym
            changed += 1
        else:
            lv = [l for l in levels if l.Elevation <= a.Z + 0.1] or levels
            kind = StructuralType.Column if vertical else StructuralType.Beam
            e = doc.Create.NewFamilyInstance(line, sym, lv[-1] if len(lv) else levels[0], kind)
            e.get_Parameter(BuiltInParameter.ALL_MODEL_INSTANCE_COMMENTS).Set(key)
            made += 1
text = "Created {}, updated {}.".format(made, changed)
if missing:
    text += "\\nLoad these section types into the project first:\\n" + "\\n".join(sorted(missing))
forms.alert(text)
'''

TEKLA = """// Forma link for Tekla Structures (Open API, C#).
// NOT TESTED inside Tekla by Forma: try it on a copy of your model first.
// Build as a console application with references to Tekla.Structures, Tekla.Structures.Model
// and Newtonsoft.Json, open the Tekla model, then run: link.exe model.json
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using Tekla.Structures.Geometry3d;
using Tekla.Structures.Model;

class FormaLink
{
    static string Profile(string p)
    {
        if (p.StartsWith("RECT")) return p.Substring(4).Replace("X", "*");
        if (p.StartsWith("PG")) return "HI" + p.Substring(2).Replace("X", "-");
        if (p.StartsWith("ISA")) return "L" + p.Substring(3).Replace("X", "*");
        if (p.StartsWith("RHS") || p.StartsWith("CHS") || p.StartsWith("SHS")) return p.Replace("X", "*");
        return p;
    }

    static int Main(string[] args)
    {
        var data = JObject.Parse(File.ReadAllText(args[0]));
        var model = new Model();
        if (!model.GetConnectionStatus()) { Console.WriteLine("Open a Tekla model first."); return 1; }
        bool yUp = (string)data["up"] == "Y";
        Func<JToken, Point> pt = t => yUp
            ? new Point(1000 * (double)t[0], -1000 * (double)t[2], 1000 * (double)t[1])
            : new Point(1000 * (double)t[0], 1000 * (double)t[1], 1000 * (double)t[2]);
        var nodes = data["nodes"].ToDictionary(n => (string)n["id"], n => pt(n["xyz"]));
        var sections = data["sections"].ToDictionary(s => (string)s["id"], s => (string)(s["profile"] ?? s["id"]));
        var old = new Dictionary<string, Beam>();
        var parts = model.GetModelObjectSelector().GetAllObjectsWithType(ModelObject.ModelObjectEnum.BEAM);
        while (parts.MoveNext())
        {
            var b = parts.Current as Beam; string id = "";
            if (b != null && b.GetUserProperty("SL_ID", ref id) && id != "") old[id] = b;
        }
        int made = 0, changed = 0, failed = 0;
        foreach (var m in data["members"])
        {
            string id = (string)m["id"];
            Beam b; bool isNew = !old.TryGetValue(id, out b);
            if (isNew) b = new Beam();
            b.StartPoint = nodes[(string)m["i"]];
            b.EndPoint = nodes[(string)m["j"]];
            b.Profile.ProfileString = Profile(sections[(string)m["section"]]);
            if (isNew)
            {
                b.Material.MaterialString = "E250";
                bool vertical = Math.Abs(b.EndPoint.Z - b.StartPoint.Z) > 0.95 * Distance.PointToPoint(b.StartPoint, b.EndPoint);
                b.Name = vertical ? "COLUMN" : "BEAM";
                b.Position.Depth = Position.DepthEnum.MIDDLE;
                b.Position.Plane = Position.PlaneEnum.MIDDLE;
                b.Position.Rotation = Position.RotationEnum.TOP;
                if (b.Insert()) { b.SetUserProperty("SL_ID", id); made++; } else { failed++; Console.WriteLine("Check profile for " + id); }
            }
            else if (b.Modify()) changed++; else failed++;
        }
        model.CommitChanges();
        Console.WriteLine("Created {0}, updated {1}, failed {2}", made, changed, failed);
        return failed == 0 ? 0 : 2;
    }
}
"""


def bim_connectors() -> dict:
    """Source of the Revit and Tekla link scripts."""
    return {
        "files": {"forma_revit_link.py": REVIT, "FormaTeklaLink.cs": TEKLA},
        "status": "Not tested inside Revit or Tekla, which were not available. The IFC route is tested with an independent reader",
        "use": "Save the model as JSON in Forma, then run the script inside the other program. Repeated runs update the same members",
    }
