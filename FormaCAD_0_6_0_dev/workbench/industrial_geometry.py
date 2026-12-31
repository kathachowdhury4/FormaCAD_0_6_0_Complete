"""Rational tensor-product surface evaluation and native B-rep exchange.

Units are millimetres. Imported solids retain exact B-rep topology, not an
invented parametric feature history. Surface analysis is local to the supplied
untrimmed patch and does not certify a watertight multi-patch skin.
"""

from __future__ import annotations
import base64
import hashlib
import tempfile
from pathlib import Path
import numpy as np
import cadquery as cq
from scipy.interpolate import BSpline
from .core import require, number, integer, vector, InputError
from .cad import shape_of, properties, mesh, build, export_shape


def native_solid(raw, format):
    require(isinstance(raw, bytes) and 0 < len(raw) <= 15_000_000, "Native file size")
    require(format in ("STEP", "BREP", "IGES"), "Native solid exchange format")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "solid"
        path.write_bytes(raw)
        try:
            if format == "STEP":
                s = cq.importers.importStep(str(path)).val()
            elif format == "BREP":
                s = cq.Shape.importBrep(str(path))
            else:
                from OCP.IGESControl import IGESControl_Reader
                from OCP.IFSelect import IFSelect_RetDone

                reader = IGESControl_Reader()
                require(reader.ReadFile(str(path)) == IFSelect_RetDone, "Invalid IGES file")
                reader.TransferRoots()
                s = cq.Shape.cast(reader.OneShape())
            return shape_of(s)
        except InputError:
            raise
        except Exception as exc:
            raise InputError("Native geometry failed to import as valid solid") from exc


def decode_native(encoded, sha256, format):
    require(isinstance(encoded, str) and 0 < len(encoded) <= 20_000_000, "Native encoded file size")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except Exception as exc:
        raise InputError("Malformed native base64") from exc
    require(hashlib.sha256(raw).hexdigest() == sha256, "Native file digest mismatch")
    return native_solid(raw, format)


def native_document(encoded, sha256, format):
    s = decode_native(encoded, sha256, format)
    return {
        "document": {
            "features": [
                {
                    "id": "native",
                    "op": "base",
                    "shape": {"type": "native", "format": format, "encoded": encoded, "sha256": sha256},
                }
            ]
        },
        "properties": properties(s),
        "mesh": mesh(s),
        "feature_history": "imported native base; subsequent features editable",
    }


def roundtrip(document, format="STEP", relative_volume_tolerance=1e-6, geometry_tolerance_mm=0.001):
    require(format in ("STEP", "BREP", "IGES"), "Native solid exchange format")
    vol_tol = number(relative_volume_tolerance, "relative volume tolerance", 1e-12, 0.01)
    geom_tol = number(geometry_tolerance_mm, "geometry tolerance", 1e-8, 10)
    s, _ = build(document["features"], document.get("parameters"))
    raw = export_shape(s, format)
    t = native_solid(raw, format)
    p = properties(s)
    q = properties(t)
    relative = abs(q["volume_mm3"] - p["volume_mm3"]) / p["volume_mm3"]
    symmetric = float(s.cut(t).Volume() + t.cut(s).Volume()) / p["volume_mm3"]
    bounds = float(np.max(np.abs(np.array(p["bounds_mm"]) - q["bounds_mm"])))
    return {
        "format": format,
        "source": p,
        "roundtrip": q,
        "relative_volume_error": relative,
        "relative_symmetric_difference": symmetric,
        "bounds_error_mm": bounds,
        "pass": relative <= vol_tol and symmetric <= vol_tol and bounds <= geom_tol and p["solids"] == q["solids"],
        "scope": "kernel native solid roundtrip diagnostic; no proprietary format certification",
    }


def _spline(knots, n, degree, label):
    degree = integer(degree, label + " degree", 1, 5)
    require(isinstance(knots, list) and len(knots) == n + degree + 1 and n > degree, "Spline knot count")
    k = np.array([number(q, label + " knot", -1e6, 1e6) for q in knots])
    require(np.all(np.diff(k) >= 0) and k[degree] < k[n], "Invalid knot sequence")
    require(np.all(k[: degree + 1] == k[degree]) and np.all(k[n:] == k[n]), "Open clamped spline required")
    _, mult = np.unique(k, return_counts=True)
    require(np.all(mult <= degree + 1), "Excess knot multiplicity")
    return BSpline(k, np.eye(n), degree, extrapolate=False), k[degree], k[n], degree


def nurbs_surface(control_points, weights, u_knots, v_knots, u_degree, v_degree, parameters):
    """Evaluate a rational B-spline and first/second partial derivatives.

    Gaussian and mean curvature are returned for regular C2 sample points;
    one-sided knot derivatives are explicitly marked at internal repeated knots.
    """
    require(isinstance(control_points, list) and 2 <= len(control_points) <= 50, "Control net U count")
    nv = len(control_points[0])
    require(2 <= nv <= 50 and all(len(row) == nv for row in control_points), "Rectangular control net")
    P = np.array([[vector(p, 3, "control point") for p in row] for row in control_points])
    require(isinstance(weights, list) and len(weights) == len(P) and all(len(r) == nv for r in weights), "Weight grid")
    W = np.array([[number(w, "positive rational weight", 1e-8, 1e8) for w in row] for row in weights])
    U, ulo, uhi, du = _spline(u_knots, len(P), u_degree, "U")
    V, vlo, vhi, dv = _spline(v_knots, nv, v_degree, "V")
    H = np.concatenate((P * W[:, :, None], W[:, :, None]), axis=2)
    require(isinstance(parameters, list) and 1 <= len(parameters) <= 10000, "Surface evaluation sample count")
    rows = []
    for uv in parameters:
        u, v = vector(uv, 2, "parameter", -1e6, 1e6)
        require(ulo <= u <= uhi and vlo <= v <= vhi, "Parameter outside surface")
        bu = [U(u, nu=i) if i <= du else np.zeros(len(P)) for i in range(3)]
        bv = [V(v, nu=i) if i <= dv else np.zeros(nv) for i in range(3)]

        def h(i, j):
            return np.einsum("a,b,abk->k", bu[i], bv[j], H)

        h00 = h(0, 0)
        w = h00[3]
        require(w > 1e-12, "Zero rational denominator")
        p = h00[:3] / w
        h10, h01 = h(1, 0), h(0, 1)
        pu = (h10[:3] - h10[3] * p) / w
        pv = (h01[:3] - h01[3] * p) / w
        h20, h11, h02 = h(2, 0), h(1, 1), h(0, 2)
        puu = (h20[:3] - 2 * h10[3] * pu - h20[3] * p) / w
        puv = (h11[:3] - h10[3] * pv - h01[3] * pu - h11[3] * p) / w
        pvv = (h02[:3] - 2 * h01[3] * pv - h02[3] * p) / w
        cross = np.cross(pu, pv)
        norm = float(np.linalg.norm(cross))
        E = float(pu @ pu)
        F = float(pu @ pv)
        G = float(pv @ pv)
        regular = norm > 1e-12 * max(1.0, np.sqrt(E * G))
        # Degree minus internal knot multiplicity gives continuity order.
        ku = sum(float(x) == u for x in u_knots) if ulo < u < uhi else 0
        kv = sum(float(x) == v for x in v_knots) if vlo < v < vhi else 0
        c2 = (not ku or du - ku >= 2) and (not kv or dv - kv >= 2)
        row = {
            "uv": [u, v],
            "point_mm": p,
            "du": pu,
            "dv": pv,
            "duu": puu,
            "duv": puv,
            "dvv": pvv,
            "regular": regular,
            "two_sided_c2_at_knot": c2,
        }
        if regular:
            n = cross / norm
            row["normal"] = n
            if c2:
                l = float(n @ puu)
                m = float(n @ puv)
                r = float(n @ pvv)
                det = norm**2
                row.update(
                    gaussian_curvature_per_mm2=(l * r - m * m) / det,
                    mean_curvature_per_mm=(E * r - 2 * F * m + G * l) / (2 * det),
                )
        rows.append(row)
    return {
        "samples": rows,
        "u_domain": [ulo, uhi],
        "v_domain": [vlo, vhi],
        "scope": "exact rational tensor spline differential evaluation; no trim or global surface validity claim",
    }
