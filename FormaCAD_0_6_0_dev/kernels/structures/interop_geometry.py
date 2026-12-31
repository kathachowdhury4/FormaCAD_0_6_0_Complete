"""Coordinate mapping, raw point cloud fitting and LandXML planar alignment subset.
Does not claim IFC/STEP semantic conformance."""

import typing as _sl_typing

import xml.etree.ElementTree as ET
import numpy as np
from kernels.structures.schema import require, num, vector, items
from kernels.structures.engine import plain


def georeference(
    points: "_sl_typing.Any",
    origin: "_sl_typing.Any",
    rotation_degrees: "float | int",
    inverse: "bool" = False,
) -> "_sl_typing.Any":
    O = np.array(vector(origin, 3, "shared origin", -1e9, 1e9))
    th = num(rotation_degrees, "rotation", -3600, 3600) * np.pi / 180
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    P = np.array([vector(v, 3, "point", -1e9, 1e9) for v in items(points, "points", 100000, 1)])
    return plain(
        {
            "points": (P - O) @ R if inverse else P @ R.T + O,
            "origin": O,
            "rotation": R,
            "scope": "Planar local/shared coordinate transform, double precision; no CRS or datum transformation",
        }
    )


def pointcloud_line(points: "_sl_typing.Any", trim_fraction: "float | int" = 0.1) -> "_sl_typing.Any":
    P = np.array([vector(p, 3, "point", -1e9, 1e9) for p in items(points, "cloud", 100000, 5)])
    trim = num(trim_fraction, "trim", 0, 0.4)
    keep = np.arange(len(P))
    for _ in range(5):
        Q = P[keep]
        c = Q.mean(0)
        _, s, V = np.linalg.svd(Q - c, full_matrices=False)
        require(s[0] > 1e-10, "Degenerate cloud")
        axis = V[0]
        d = np.linalg.norm((P - c) - np.outer((P - c) @ axis, axis), axis=1)
        n = max(3, int((1 - trim) * len(P)))
        keep = np.argsort(d)[:n]
    Q = P[keep]
    c = Q.mean(0)
    _, s, V = np.linalg.svd(Q - c, full_matrices=False)
    axis = V[0]
    z = (Q - c) @ axis
    err = np.linalg.norm((Q - c) - np.outer(z, axis), axis=1)
    return plain(
        {
            "candidate_endpoints_m": [c + z.min() * axis, c + z.max() * axis],
            "axis": axis,
            "inliers": len(keep),
            "rms_residual_m": np.sqrt(np.mean(err**2)),
            "max_inlier_residual_m": err.max(),
            "principal_spread": s,
            "scope": "Single candidate line fitted via trimmed PCA; not object recognition or automatic topology creation",
        }
    )


def landxml_lines(xml_text: "_sl_typing.Any", scale_to_m: "float | int") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    require(isinstance(xml_text, str) and len(xml_text) <= 2_000_000, "XML bound")
    require(
        "<!DOCTYPE" not in xml_text.upper() and "<!ENTITY" not in xml_text.upper(),
        "External entities/DTD forbidden",
    )
    scale = num(scale_to_m, "metres per source unit", 1e-10, 1e9)
    root = ET.fromstring(xml_text)
    tag = lambda e: e.tag.split("}")[-1]

    def point(e: "_sl_typing.Any") -> "list[_sl_typing.Any]":
        if e is None or not e.text:
            raise ValueError("Missing coordinate")
        v = [float(a) for a in e.text.split()]
        require(len(v) in (2, 3) and np.isfinite(v).all(), "Malformed coordinate")
        # LandXML coordinate tuples are northing, easting, optionally elevation.
        return [scale * v[1], scale * v[0], scale * (v[2] if len(v) == 3 else 0.0)]

    aligns = []
    unsupported = []
    for a in root.iter():
        if tag(a) != "Alignment":
            continue
        rows = []
        for g in a:
            if tag(g) != "CoordGeom":
                continue
            for e in g:
                k = tag(e)
                if k != "Line":
                    unsupported.append({"alignment": a.attrib.get("name", ""), "entity": k})
                    continue
                x = next((p for p in e if tag(p) == "Start"), None)
                y = next((p for p in e if tag(p) == "End"), None)
                P, Q = point(x), point(y)
                rows.append({"start_xyz_m": P, "end_xyz_m": Q, "length_m": float(np.linalg.norm(np.array(Q) - P))})
        aligns.append({"name": a.attrib.get("name", ""), "lines": rows})
    require(len(aligns) <= 1000 and sum(len(r["lines"]) for r in aligns) <= 20000, "Alignment bound")
    return {
        "alignments": aligns,
        "unsupported": unsupported,
        "scope": "LandXML CoordGeom straight lines only, explicit unit scale, N/E coordinate order. Curves, spirals, vertical profiles and schema conformance not implemented",
    }
