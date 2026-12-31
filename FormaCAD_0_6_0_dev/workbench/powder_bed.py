"""Additive manufacturing: orientation, supports, scan vectors, energy window and distortion."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, integer, vector
from .cad import build


def _mesh(document, tol=0.1):
    s, _ = build(document["features"], document.get("parameters"))
    v, f = s.tessellate(tol, 0.2)
    return s, np.array([p.toTuple() for p in v]), np.array(f)


def orientation_study(document, critical_angle_deg=45, directions=26, layer_mm=0.05, weights=None, tolerance_mm=0.1):
    """Compare build directions by supported area, support volume, height and stair-step error."""
    s, V, F = _mesh(document, tolerance_mm)
    T = V[F]
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    A = np.linalg.norm(N, axis=1)
    k = A > 1e-12
    T, N, A = T[k], N[k] / A[k][:, None], A[k] / 2
    w = {"support_volume": 1.0, "height": 0.3, "stairs": 0.3, "contact": 1.0, **(weights or {})}
    c = math.cos(math.radians(number(critical_angle_deg, "critical angle", 10, 80)))
    D = []
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                if (x, y, z) != (0, 0, 0):
                    D.append(np.array([x, y, z]) / math.sqrt(x * x + y * y + z * z))
    D = sorted(D, key=lambda d: np.abs(d).min() > 0)[: integer(directions, "directions", 1, 26)]
    rows = []
    for d in D:
        h = V @ d
        lo = h.min()
        ct = N @ d
        zc = T.mean(1) @ d - lo
        top = T @ d - lo
        base = (ct < -1 + 1e-6) & (top.max(1) < 1e-6)
        down = (ct < -c) & ~base
        rows.append(
            {
                "direction": d,
                "height_mm": float(np.ptp(h)),
                "supported_area_mm2": float(A[down].sum()),
                "support_volume_mm3": float((A[down] * -ct[down] * zc[down]).sum()),
                "base_area_mm2": float(A[base].sum()),
                "stair_volume_mm3": float((A * np.abs(ct) * (np.abs(ct) < 1 - 1e-9)).sum() * layer_mm / 2),
            }
        )
    g = lambda k: np.array([r[k] for r in rows])
    n = lambda x: x / max(x.max(), 1e-12)
    sc = (
        w["support_volume"] * n(g("support_volume_mm3"))
        + w["contact"] * n(g("supported_area_mm2"))
        + w["height"] * n(g("height_mm"))
        + w["stairs"] * n(g("stair_volume_mm3"))
        + 0.5 * (g("base_area_mm2") <= 0)
    )
    for r, x in zip(rows, sc):
        r["score"] = float(x)
    rows.sort(key=lambda r: r["score"])
    return {
        "best": rows[0],
        "ranking": rows,
        "scope": "support volume is an upper value: shadowing by the part itself is resolved in the support plan",
    }


def support_plan(document, critical_angle_deg=45, cell_mm=1.0, layer_mm=0.5, tooth_mm=0.6, support_density=0.2):
    """Support columns below overhangs, layer by layer, ending on the plate or on the part."""
    s, _ = build(document["features"], document.get("parameters"))
    import shapely
    from shapely.ops import unary_union

    b = s.BoundingBox()
    h = number(layer_mm, "layer", 0.005, 10)
    c = number(cell_mm, "cell", 0.05, 20)
    n = math.ceil(b.zlen / h - 1e-9)
    nx, ny = math.ceil(b.xlen / c) + 2, math.ceil(b.ylen / c) + 2
    require(n * nx * ny <= 20_000_000 and n <= 4000, "Support grid is too fine")
    X, Y = np.meshgrid(b.xmin - c / 2 + np.arange(nx) * c, b.ymin - c / 2 + np.arange(ny) * c, indexing="ij")
    S = np.zeros((n, nx, ny), bool)

    for i in range(n):
        z = b.zmin + min((i + 0.5) * h, b.zlen - 1e-6)
        P = section_polygons(s, z, c)
        if P:
            u = unary_union(P)
            S[i] = shapely.contains_xy(u, X, Y)
    reach = h * math.tan(math.radians(90 - number(critical_angle_deg, "critical angle", 10, 80)))
    m = max(0, reach / c)
    from scipy import ndimage as nd

    need = np.zeros_like(S)
    for i in range(1, n):
        if not S[i].any():
            continue
        ok = nd.distance_transform_edt(~S[i - 1]) * c <= reach + 1e-9 if S[i - 1].any() else np.zeros_like(S[i])
        # overhang builds up over layers when one layer step is under a cell
        if m < 1 - 1e-9:
            j = max(0, i - max(1, math.ceil(1 / m - 1e-9)))
            ok = (
                nd.distance_transform_edt(~S[j]) * c <= reach * (i - j) + c * 0.5 if S[j].any() else np.zeros_like(S[i])
            ) | (S[i - 1] & ~need[i - 1])
        need[i] = S[i] & ~ok
    sup = np.zeros_like(S)
    on = np.zeros((nx, ny), bool)
    islands = []
    for i in range(n - 1, -1, -1):
        on = on & ~S[i]
        sup[i] = on
        on = on | (need[i] if i else False)
    for i in range(1, n):
        lab, k = nd.label(S[i], np.ones((3, 3)))
        for q in range(1, k + 1):
            if not (S[i - 1] & (lab == q)).any():
                islands.append(
                    {"layer": i, "z_mm": b.zmin + i * h, "at": [float(X[lab == q].mean()), float(Y[lab == q].mean())]}
                )
    foot_part = int(sum((sup[i] & S[i - 1]).sum() for i in range(1, n)))
    vol = float(sup.sum() * c * c * h)
    lab, k = nd.label(sup)
    return {
        "layers": n,
        "support_envelope_mm3": vol,
        "support_material_mm3": vol * number(support_density, "density", 0.01, 1),
        "supported_area_mm2": float(need.sum() * c * c)
        if m >= 1 - 1e-9
        else float(sum((need[i] & ~need[i - 1]).sum() if i else 0 for i in range(n)) * c * c),
        "supports": k,
        "cells_resting_on_part": foot_part,
        "needs_plate": bool(sup[0].any()),
        "islands": islands[:200],
        "tooth_mm": tooth_mm,
        "grid": {"origin": [b.xmin - c / 2, b.ymin - c / 2], "cell_mm": c, "layer_mm": h},
        "scope": "a strip of up to one cell next to a wall can stay without support",
        "columns": [
            {
                "box": [
                    [float(X[a.start, 0] - c / 2), float(Y[0, d.start] - c / 2), b.zmin + z.start * h],
                    [float(X[a.stop - 1, 0] + c / 2), float(Y[0, d.stop - 1] + c / 2), b.zmin + z.stop * h],
                ]
            }
            for z, a, d in nd.find_objects(lab)
        ][:500],
    }


def section_polygons(solid, z, chord):
    """outlines of a solid at height z as polygons"""
    import cadquery as cq

    b = solid.BoundingBox()
    f = solid.intersect(
        cq.Face.makePlane(
            *[2 * max(b.xlen, b.ylen) + 10] * 2,
            cq.Vector((b.xmin + b.xmax) / 2, (b.ymin + b.ymax) / 2, z),
            cq.Vector(0, 0, 1),
        )
    )
    return [_poly(q.outerWire(), q.innerWires(), chord) for q in f.Faces()]


def _poly(outer, inner, c):
    from shapely.geometry import Polygon

    def pts(w):
        o = []
        for e in _ordered(w):
            n = 2 if e.geomType() == "LINE" else max(6, math.ceil(e.Length() / c * 3))
            p = [(q.x, q.y) for q in e.positions(np.linspace(0, 1, n).tolist())]
            if o and math.dist(o[-1], p[0]) > math.dist(o[-1], p[-1]):
                p = p[::-1]
            elif not o:
                o = [p[0]]
            o += p[1:] if math.dist(o[-1], p[0]) < 1e-6 else p
        return o

    return Polygon(pts(outer), [pts(w) for w in inner]).buffer(0)


def _ordered(w):
    E = list(w.Edges())
    if len(E) == 1:
        return E
    out = [E.pop(0)]
    a, b = out[0].startPoint(), out[0].endPoint()
    d = lambda p, q: (p - q).Length
    # first edge must end where the second starts
    if min(d(b, q) for e in E for q in (e.startPoint(), e.endPoint())) > 1e-6:
        a, b = b, a
    cur = b
    while E:
        j = min(range(len(E)), key=lambda j: min(d(cur, E[j].startPoint()), d(cur, E[j].endPoint())))
        e = E.pop(j)
        cur = e.endPoint() if d(cur, e.startPoint()) <= d(cur, e.endPoint()) else e.startPoint()
        out.append(e)
    return [out[0]] + out[1:] if d(b, out[0].endPoint()) < 1e-9 else out


def scan_layer(
    outline,
    holes,
    layer_index,
    hatch_mm,
    beam_offset_mm=0.05,
    strategy="stripes",
    size_mm=5,
    rotation_deg=66.7,
    overlap_mm=0.05,
    contours=1,
    speed_mm_s=1000,
    jump_mm_s=5000,
    seed=0,
):
    """Scan vectors of one layer: contours, stripes, checkerboard or meander; angle turns every layer."""
    from shapely.geometry import Polygon, LineString, box
    from shapely.affinity import rotate

    P = Polygon([vector(p, 2, "outline") for p in outline], [[vector(p, 2, "hole") for p in h] for h in holes])
    require(P.is_valid, "Outline")
    h = number(hatch_mm, "hatch", 0.005, 5)
    b = number(beam_offset_mm, "beam offset", 0, 2)
    sz = number(size_mm, "island size", h * 2, 200)
    a = (number(rotation_deg, "rotation", 0, 180) * integer(layer_index, "layer", 0, 10**6)) % 360
    require(strategy in ("stripes", "checkerboard", "meander"), "Strategy")
    C = []
    Q = P.buffer(-b)
    for i in range(integer(contours, "contours", 0, 10)):
        for g in Q.geoms if hasattr(Q, "geoms") else [Q]:
            if not g.is_empty:
                C += [list(r.coords) for r in (g.exterior, *g.interiors)]
        Q = Q.buffer(-h)
    R = rotate(Q, -a, origin=(0, 0))
    V = []
    if not R.is_empty:
        x0, y0, x1, y1 = R.bounds
        cells = [(R, 0)]
        if strategy != "meander":
            cells = []
            for i in range(math.floor(x0 / sz), math.ceil(x1 / sz)):
                for j in range(math.floor(y0 / sz), math.ceil(y1 / sz)) if strategy == "checkerboard" else [None]:
                    q = R.intersection(
                        box(
                            i * sz - overlap_mm / 2,
                            (j * sz - overlap_mm / 2 if j is not None else y0),
                            (i + 1) * sz + overlap_mm / 2,
                            ((j + 1) * sz + overlap_mm / 2 if j is not None else y1),
                        )
                    )
                    if q.area > 1e-9:
                        cells.append((q, (i + j) % 2 if j is not None else 0))
            if strategy == "checkerboard":
                cells = [cells[k] for k in np.random.default_rng([seed, layer_index]).permutation(len(cells))]
        for q, o in cells:
            t = q if not o else rotate(q, 90, origin=(0, 0))
            u0, v0, u1, v1 = t.bounds
            k0, k1 = math.ceil(v0 / h - 1e-9), math.floor(v1 / h + 1e-9)
            for n, k in enumerate(range(k0, k1 + 1)):
                z = t.intersection(LineString([(u0 - 1, k * h), (u1 + 1, k * h)]))
                S = [g for g in (z.geoms if hasattr(z, "geoms") else [z]) if g.length > 1e-9]
                for g in S if n % 2 == 0 else S[::-1]:
                    g = g if not o else rotate(g, -90, origin=(0, 0))
                    p = list(rotate(g, a, origin=(0, 0)).coords)
                    V.append([p[0], p[-1]] if n % 2 == 0 else [p[-1], p[0]])
    L = sum(math.dist(*v) for v in V)
    J = sum(math.dist(x[1], y[0]) for x, y in zip(V, V[1:]))
    K = sum(math.dist(x, y) for c in C for x, y in zip(c, c[1:]))
    cover = Q.area / (L * h) if L else None
    return {
        "contours": C,
        "hatches": V,
        "angle_deg": a,
        "hatch_length_mm": L,
        "contour_length_mm": K,
        "exposure_time_s": (L + K) / speed_mm_s + J / jump_mm_s,
        "area_per_hatch_ratio": cover,
        "all_vectors_inside": all(P.buffer(1e-6).covers(LineString(v)) for v in V[:: max(1, len(V) // 200)]),
    }


def process_window(tests, setting, density_target=0.995, neighbours=5):
    """Volumetric energy density plus measured porosity: refuses settings outside the tested area."""
    K = ("power_W", "speed_mm_s", "hatch_mm", "layer_mm")
    X = np.log([[number(t[k], k, 1e-6, 1e6) for k in K] for t in tests])
    d = np.array([number(t["relative_density"], "density", 0.3, 1) for t in tests])
    require(len(tests) >= 10, "Ten test cubes are needed")
    x = np.log([number(setting[k], k, 1e-6, 1e6) for k in K])
    ved = lambda q: float(np.exp(q[0] - q[1] - q[2] - q[3]))
    sc = X.std(0)
    act = sc > 1e-9
    fixed_ok = np.all(np.abs(x[~act] - X[0][~act]) < 1e-6)
    lo, hi = X.min(0), X.max(0)
    inside = bool(fixed_ok and np.all(x >= lo - 1e-9) and np.all(x <= hi + 1e-9))
    f = lambda X: np.column_stack(
        [
            np.ones(len(X)),
            *((X[:, i] - lo[i]) / max(sc[i], 1e-9) for i in np.where(act)[0]),
            *(
                ((X[:, i] - lo[i]) / max(sc[i], 1e-9)) * ((X[:, j] - lo[j]) / max(sc[j], 1e-9))
                for i in np.where(act)[0]
                for j in np.where(act)[0]
                if j >= i
            ),
        ]
    )
    A = f(X)
    require(A.shape[0] > A.shape[1] and np.linalg.matrix_rank(A) == A.shape[1], "Tests do not support the model")
    y = np.log(1 - d + 1e-5)
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    H = A @ np.linalg.pinv(A)
    loo = (y - A @ c) / (1 - np.diag(H))
    s = float(np.sqrt((loo**2).mean()))
    z = f(x[None])[0]
    lev = float(z @ np.linalg.pinv(A.T @ A) @ z)
    p = float(z @ c)
    up = math.exp(p + 2 * s * math.sqrt(1 + lev))
    return {
        "energy_density_J_mm3": ved(x),
        "tested_range_J_mm3": [min(map(ved, X)), max(map(ved, X))],
        "inside_tests": inside,
        "predicted_density": 1 - math.exp(p),
        "lower_density_95": 1 - up,
        "accepted": inside and 1 - up >= density_target,
        "leave_one_out_log_error": s,
        "reason": None if inside else "setting is outside the tested area",
    }


def layer_distortion(
    length_mm,
    thickness_mm,
    plate_thickness_mm,
    layer_mm,
    inherent_strain,
    young_part_MPa,
    young_plate_MPa,
    poisson=0.3,
    yield_MPa=None,
    after_removal=True,
):
    """Layer-by-layer elastic lamination: stress, plate bending and curl after cutting the part free."""
    H = number(thickness_mm, "build height", 0.001, 1e4)
    h = number(layer_mm, "layer", 0.001, 50)
    n = math.ceil(H / h - 1e-9)
    require(1 <= n <= 5000, "Layer count")
    P = number(plate_thickness_mm, "plate", 0.1, 1e3)
    E1, E0 = young_part_MPa / (1 - poisson), young_plate_MPa / (1 - poisson)
    e = number(inherent_strain, "inherent strain", -0.1, 0)
    m = max(10, min(200, n))
    zp = (np.arange(m) + 0.5) * P / m - P
    zl = (np.arange(n) + 0.5) * h
    z = np.concatenate([zp, zl])
    t = np.concatenate([np.full(m, P / m), np.full(n, h)])
    E = np.concatenate([np.full(m, E0), np.full(n, E1)])
    s = np.zeros(m + n)
    kap = 0.0
    I = t**3 / 12
    for k in range(n):
        a = slice(0, m + k + 1)
        w = E[a] * t[a]
        S0, S1, S2 = w.sum(), (w * z[a]).sum(), (w * z[a] ** 2 + E[a] * I[a]).sum()
        ds = np.zeros(m + k + 1)
        ds[-1] = -E1 * e
        N, M = (ds * t[a]).sum(), (ds * t[a] * z[a]).sum()
        x = np.linalg.solve([[S0, S1], [S1, S2]], [-N, -M])
        s[a] += ds + E[a] * (x[0] + x[1] * z[a])
        kap += x[1]
        if yield_MPa:
            s[m:] = np.clip(s[m:], -yield_MPa, yield_MPa)
    if yield_MPa:
        N, M = (s * t).sum(), (s * t * z).sum()
        w = E * t
        x = np.linalg.solve([[w.sum(), (w * z).sum()], [(w * z).sum(), (w * z * z + E * I).sum()]], [-N, -M])
        s += E * (x[0] + x[1] * z)
        kap += x[1]
    q = s[m:].copy()
    cut = None
    if after_removal:
        w = E1 * h
        zz = zl
        M = np.array([[w * n, w * zz.sum()], [w * zz.sum(), w * (zz**2).sum() + n * E1 * h**3 / 12]])
        x = np.linalg.solve(M, [-(q * h).sum(), -(q * h * zz).sum()])
        cut = kap + x[1]
        q = q + E1 * (x[0] + x[1] * zz)
    L = number(length_mm, "length", 0.1, 1e5)
    return {
        "plate_deflection_mm": kap * L * L / 8,
        "curvature_with_plate_per_mm": kap,
        "free_part_deflection_mm": None if cut is None else cut * L * L / 8,
        "stress_top_MPa": float(s[-1]),
        "stress_first_layer_MPa": float(s[m]),
        "max_stress_MPa": float(np.abs(s[m:]).max()),
        "force_residual_N_mm": float((s * t).sum()),
        "scope": "long strip; inherent strain has to be calibrated with a printed cantilever",
    }
