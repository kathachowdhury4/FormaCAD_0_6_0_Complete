"""Bounded ASCII DXF curve extraction and chord-controlled discretization.
Supports model-space LINE, ARC, CIRCLE and LWPOLYLINE (including bulges) in
default extrusion plane; explicitly reports non-implemented entities."""

import typing as _sl_typing

import math
import numpy as np
from kernels.structures.schema import require, num
from kernels.structures.engine import plain


def arc_points(
    center: "_sl_typing.Any",
    r: "_sl_typing.Any",
    a: "_sl_typing.Any",
    b: "_sl_typing.Any",
    tol: "_sl_typing.Any",
) -> "_sl_typing.Any":
    require(r > 0 and b > a, "Invalid arc")
    theta = 2 * math.acos(max(-1, min(1, 1 - tol / r))) if tol < 2 * r else math.pi
    n = max(1, math.ceil((b - a) / max(theta, 1e-8)))
    require(n <= 10000, "Arc tessellation bound")
    t = np.linspace(a, b, n + 1)
    C = np.array(center)
    return np.column_stack((C[0] + r * np.cos(t), C[1] + r * np.sin(t), np.full(len(t), C[2])))


def dxf_curves(dxf: "_sl_typing.Any", chord_error: "float | int", scale_to_m: "float | int" = None) -> "_sl_typing.Any":
    require(isinstance(dxf, str) and len(dxf) <= 3_000_000, "DXF text bound")
    lines = dxf.splitlines()
    require(len(lines) % 2 == 0, "Malformed DXF pair count")
    pairs = []
    for i in range(0, len(lines), 2):
        try:
            k = int(lines[i].strip())
        except ValueError as exc:
            raise ValueError("Malformed DXF group code") from exc
        pairs.append((k, lines[i + 1].strip()))
    _sections = {}
    section = None
    name = None
    ent = []
    unit = None
    for i, (k, v) in enumerate(pairs):
        if k == 0 and v == "SECTION":
            section = None
            name = None
        elif k == 2 and section is None:
            section = v
        elif k == 0 and v == "ENDSEC":
            section = "ENDED"
        elif section == "HEADER" and k == 9 and v == "$INSUNITS":
            if i + 1 < len(pairs):
                try:
                    unit = int(pairs[i + 1][1])
                except ValueError:
                    pass
        elif section == "ENTITIES":
            if k == 0:
                if name is not None:
                    ent.append((name, []))
                name = v
                ent.append((name, []))
                name = None
            else:
                if ent:
                    ent[-1][1].append((k, v))
    factors = {1: 0.0254, 2: 0.3048, 4: 0.001, 5: 0.01, 6: 1.0, 7: 1000.0, 10: 0.9144, 13: 1e-6, 14: 0.1}
    scale = num(scale_to_m, "explicit scale to metres", 1e-12, 1e9) if scale_to_m is not None else factors.get(unit)
    require(scale is not None, "Unitless or unsupported DXF INSUNITS requires explicit scale_to_m")
    tol = num(chord_error, "chord error metres", 1e-9, 100) / scale
    out = []
    unsupported = []

    def val(g: "_sl_typing.Any", key: "_sl_typing.Any", default: "_sl_typing.Any" = None) -> "_sl_typing.Any":
        a = next((v for k, v in g if k == key), default)
        if a is None:
            raise ValueError("DXF missing group " + str(key))
        x = float(a)
        require(np.isfinite(x), "Nonfinite DXF value")
        return x

    for name, g in ent:
        layer = next((v for k, v in g if k == 8), "0")
        handle = next((v for k, v in g if k == 5), str(len(out) + len(unsupported) + 1))
        xyz = lambda c, *, g=g: [val(g, c), val(g, c + 10), val(g, c + 20, 0)]
        if any(k == 210 and float(v) != 0 or k == 220 and float(v) != 0 or k == 230 and float(v) != 1 for k, v in g):
            unsupported.append({"type": name, "handle": handle, "reason": "nondefault OCS extrusion"})
            continue
        if name == "LINE":
            P = np.array([xyz(10), xyz(11)])
        elif name in ("ARC", "CIRCLE"):
            C = xyz(10)
            r = val(g, 40)
            a = 0 if name == "CIRCLE" else math.radians(val(g, 50))
            b = 2 * math.pi if name == "CIRCLE" else math.radians(val(g, 51))
            while b <= a:
                b += 2 * math.pi
            require(b - a <= 2 * math.pi + 1e-9, "Arc sweep bound")
            P = arc_points(C, r, a, b, tol)
        elif name == "LWPOLYLINE":
            verts = []
            bulges = []
            elev = val(g, 38, 0)
            closed = int(val(g, 70, 0)) & 1
            for k, v in g:
                if k == 10:
                    verts.append([float(v), 0.0, elev])
                    bulges.append(0.0)
                elif k == 20 and verts:
                    verts[-1][1] = float(v)
                elif k == 42 and verts:
                    bulges[-1] = float(v)
            require(2 <= len(verts) <= 10000, "Polyline vertex count")
            P0 = np.array(verts)
            require(np.isfinite(P0).all(), "Nonfinite polyline")
            pol = []
            for j in range(len(verts) if closed else len(verts) - 1):
                a = P0[j]
                b = P0[(j + 1) % len(verts)]
                bulge = bulges[j]
                v = b[:2] - a[:2]
                L = np.linalg.norm(v)
                require(L > 1e-10, "Repeated polyline vertex")
                if abs(bulge) < 1e-12:
                    Q = np.array([a, b])
                else:
                    delta = 4 * math.atan(bulge)
                    center = (a[:2] + b[:2]) / 2 + np.array([-v[1], v[0]]) * (1 - bulge**2) / (4 * bulge)
                    rad = np.linalg.norm(a[:2] - center)
                    start = math.atan2(a[1] - center[1], a[0] - center[0])
                    if delta > 0:
                        Q = arc_points(np.r_[center, elev], rad, start, start + delta, tol)
                    else:
                        Q = arc_points(np.r_[center, elev], rad, start + delta, start, tol)[::-1]
                    Q[0] = a
                    Q[-1] = b
                pol.extend(Q[:-1])
            pol.append(P0[0] if closed else P0[-1])
            P = np.array(pol)
        else:
            unsupported.append({"type": name, "handle": handle, "reason": "entity not implemented"})
            continue
        require(np.isfinite(P).all() and len(P) <= 100000, "Invalid curve points")
        out.append({"type": name, "handle": handle, "layer": layer, "points_m": P * scale})
    require(sum(len(r["points_m"]) for r in out) <= 200000, "Total point bound")
    return plain(
        {
            "curves": out,
            "unsupported": unsupported,
            "scale_to_m": scale,
            "maximum_chord_error_m": chord_error,
            "scope": "ASCII DXF model-space curve subset, no blocks or nondefault OCS; unsupported entities explicit",
        }
    )
