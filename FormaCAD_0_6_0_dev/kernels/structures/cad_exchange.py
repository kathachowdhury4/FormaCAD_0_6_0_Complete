"""Optional OpenCascade-backed STEP and IGES analytical wire exchange."""

import typing as _sl_typing

import threading
import tempfile
import itertools
from pathlib import Path
import numpy as np
from kernels.structures.schema import require, num
from kernels.structures.advanced_frame import extended_model
from kernels.structures.engine import plain

_LOCK = threading.RLock()


def backend() -> "tuple[_sl_typing.Any, ...]":
    try:
        from OCP import (
            STEPControl,
            IGESControl,
            IFSelect,
            TopAbs,
            TopExp,
            TopoDS,
            BRepAdaptor,
            GeomAbs,
            GCPnts,
            BRepBuilderAPI,
            gp,
            BRep,
            Interface,
            TopTools,
        )
    except ImportError as exc:
        raise ValueError("CAD exchange requires optional requirements-cad.txt") from exc
    return (
        STEPControl,
        IGESControl,
        IFSelect,
        TopAbs,
        TopExp,
        TopoDS,
        BRepAdaptor,
        GeomAbs,
        GCPnts,
        BRepBuilderAPI,
        gp,
        BRep,
        Interface,
        TopTools,
    )


def cad_wire_export(model: "_sl_typing.Any", format: "str" = "STEP") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    require(format in ("STEP", "IGES"), "Choose STEP or IGES")
    STEP, IGES, IF, TA, TE, TD, BA, GA, GC, BB, gp, BRep, Interface, TT = backend()
    X = {r["id"]: np.array(r["xyz"]) * 1000 for r in m["nodes"]}
    with _LOCK, tempfile.TemporaryDirectory(prefix="forma-cad-") as directory:
        path = Path(directory) / ("wire.step" if format == "STEP" else "wire.iges")
        shape = TD.TopoDS_Compound()
        builder = BRep.BRep_Builder()
        builder.MakeCompound(shape)
        for e in m["members"]:
            edge = BB.BRepBuilderAPI_MakeEdge(gp.gp_Pnt(*X[e["i"]]), gp.gp_Pnt(*X[e["j"]])).Edge()
            builder.Add(shape, edge)
        if format == "STEP":
            writer = STEP.STEPControl_Writer()
            Interface.Interface_Static.SetCVal_s("write.step.unit", "MM")
            Interface.Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
            require(
                writer.Transfer(shape, STEP.STEPControl_GeometricCurveSet) == IF.IFSelect_RetDone
                and writer.Write(str(path)) == IF.IFSelect_RetDone,
                "STEP export failed",
            )
        else:
            writer = IGES.IGESControl_Writer("MM", 0)
            require(writer.AddShape(shape) and writer.Write(str(path)), "IGES export failed")
        require(path.stat().st_size <= 5_000_000, "CAD output size limit")
        data = path.read_text(encoding="ascii")
    return {
        "format": format,
        "cad_text": data,
        "members": len(m["members"]),
        "scope": "Analytical straight member centerlines as CAD geometry, millimetres. Material, section, restraints, connectivity identifiers, loads and design results are not encoded.",
    }


def cad_wire_import(
    cad_text: "_sl_typing.Any",
    format: "_sl_typing.Any",
    material: "_sl_typing.Any",
    section: "_sl_typing.Any",
    chord_error_m: "float | int" = 0.001,
    merge_tolerance_m: "float | int" = 1e-6,
    allow_solid_edges: "bool" = False,
) -> "_sl_typing.Any":
    require(
        format in ("STEP", "IGES") and isinstance(cad_text, str) and 1 <= len(cad_text) <= 5_000_000,
        "CAD format or size limit",
    )
    tol = num(merge_tolerance_m, "merge tolerance", 1e-9, 0.01)
    chord = num(chord_error_m, "curve chord tolerance", 1e-7, 10.0)
    require(type(allow_solid_edges) is bool, "Solid extraction boolean")
    STEP, IGES, IF, TA, TE, TD, BA, GA, GC, BB, gp, BRep, Interface, TT = backend()
    points = []
    cells = {}
    members = []
    pairs = set()
    trace = []
    ignored = 0

    def point(v: "_sl_typing.Any") -> "_sl_typing.Any":
        v = np.array([v.X(), v.Y(), v.Z()]) / 1000
        require(np.all(np.isfinite(v)) and np.max(abs(v)) <= 1e5, "CAD coordinate bound")
        bin = tuple(np.floor(v / tol).astype(np.int64))
        for off in itertools.product((-1, 0, 1), repeat=3):
            for i in cells.get(tuple(a + b for a, b in zip(bin, off, strict=False)), []):
                if np.linalg.norm(points[i] - v) <= tol:
                    return i
        require(len(points) < 2000, "Imported node budget")
        i = len(points)
        points.append(v)
        cells.setdefault(bin, []).append(i)
        return i

    with _LOCK, tempfile.TemporaryDirectory(prefix="forma-cad-") as directory:
        path = Path(directory) / ("input.step" if format == "STEP" else "input.iges")
        path.write_text(cad_text, encoding="ascii")
        reader = STEP.STEPControl_Reader() if format == "STEP" else IGES.IGESControl_Reader()
        Interface.Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
        require(reader.ReadFile(str(path)) == IF.IFSelect_RetDone, "CAD reader rejected input")
        if format == "STEP":
            reader.SetSystemLengthUnit(1.0)
        require(reader.TransferRoots() > 0, "No translatable CAD roots")
        shape = reader.OneShape()
        faces = TE.TopExp_Explorer(shape, TA.TopAbs_FACE)
        has_faces = faces.More()
        require(
            not has_faces or allow_solid_edges,
            "Surface/solid model detected; explicitly enable edge extraction. Edges are not member centerlines.",
        )
        ex = TE.TopExp_Explorer(shape, TA.TopAbs_EDGE)
        edge_no = 0
        seen = TT.TopTools_IndexedMapOfShape()
        while ex.More():
            edge = TD.TopoDS.Edge_s(ex.Current())
            ex.Next()
            if seen.Contains(edge):
                continue
            seen.Add(edge)
            edge_no += 1
            require(edge_no <= 4000, "Imported CAD edge budget")
            if BRep.BRep_Tool.Degenerated_s(edge):
                ignored += 1
                continue
            curve = BA.BRepAdaptor_Curve(edge)
            a, b = curve.FirstParameter(), curve.LastParameter()
            require(np.isfinite(a) and np.isfinite(b) and b > a, "Unbounded edge")
            if curve.GetType() == GA.GeomAbs_Line:
                pars = [a, b]
            else:
                sampling = GC.GCPnts_QuasiUniformDeflection(curve, chord * 1000)
                require(
                    sampling.IsDone() and 2 <= sampling.NbPoints() <= 2000,
                    "Curve tessellation failed or exceeded budget",
                )
                pars = [sampling.Parameter(i) for i in range(1, sampling.NbPoints() + 1)]
            indices = [point(curve.Value(t)) for t in pars]
            edges = []
            for i, j in zip(indices, indices[1:], strict=False):
                key = tuple(sorted((i, j)))
                if i == j or key in pairs:
                    ignored += 1
                    continue
                require(len(members) < 4000, "Imported member budget")
                pairs.add(key)
                ident = "M" + str(len(members) + 1)
                members.append(
                    {
                        "id": ident,
                        "i": "N" + str(i + 1),
                        "j": "N" + str(j + 1),
                        "material": material["id"],
                        "section": section["id"],
                        "kind": "frame",
                    }
                )
                edges.append(ident)
            trace.append({"edge": edge_no, "curve_type": str(curve.GetType()), "segments": edges})
    require(members, "No supported nonzero wire segments")
    used = {a for e in members for a in (e["i"], e["j"])}
    model = {
        "name": "Imported " + format + " wire geometry",
        "units": "SI",
        "nodes": [
            {"id": "N" + str(i + 1), "xyz": v.tolist(), "fix": [False] * 6}
            for i, v in enumerate(points)
            if "N" + str(i + 1) in used
        ],
        "members": members,
        "materials": [material],
        "sections": [section],
        "cases": [{"id": "UNLOADED"}],
    }
    return plain(
        {
            "model": extended_model(model),
            "format": format,
            "edge_trace": trace,
            "ignored_duplicate_or_degenerate_segments": ignored,
            "surface_edges_extracted": bool(has_faces),
            "scope": "CAD edges approximated by straight analytical segments. Reader converts CAD geometry to millimetres then metres; merged endpoints by tolerance. Imported members use caller-selected properties and no restraints/loads; review centerlines, connectivity, and units before solving. Trusted local geometry only.",
        }
    )
