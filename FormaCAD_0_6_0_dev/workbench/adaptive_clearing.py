"""Pocket clearing with a bounded tool engagement angle, for free outlines with islands."""

from __future__ import annotations
import math
import numpy as np
from scipy import ndimage as nd
from .core import require, number, vector


def adaptive_clearing(
    boundary,
    islands,
    tool_radius_mm,
    engagement_deg=60,
    max_engagement_deg=None,
    step_mm=None,
    cell_mm=None,
    wall_allowance_mm=0,
    climb_only=False,
    time_steps=60000,
    stock=None,
):
    """Follow the material so that the engaged arc stays at the target and never exceeds the maximum."""
    import shapely
    from shapely.geometry import Polygon, Point

    r = number(tool_radius_mm, "tool radius", 0.1, 200)
    aim = math.radians(number(engagement_deg, "engagement", 10, 170))
    top = math.radians(
        number(max_engagement_deg or min(engagement_deg * 1.3, 178), "maximum engagement", engagement_deg, 179)
    )
    ds = number(step_mm or r / 8, "step", r / 50, r / 2)
    h = number(cell_mm or r / 14, "cell", r / 60, r / 5)
    al = number(wall_allowance_mm, "allowance", 0, 100)
    pocket = Polygon(
        [vector(p, 2, "boundary") for p in boundary], [[vector(p, 2, "island") for p in q] for q in islands]
    )
    require(pocket.is_valid and pocket.area > 0, "Pocket outline or islands overlap")
    free = pocket.buffer(-(r + al), quad_segs=32)
    require(not free.is_empty, "Tool does not fit")
    x0, y0, x1, y1 = pocket.bounds
    pad = 2 * r
    nx, ny = (math.ceil((q + 2 * pad) / h) for q in (x1 - x0, y1 - y0))
    require(nx * ny <= 4_000_000, "Grid is too fine")
    ox, oy = x0 - pad, y0 - pad
    X, Y = np.meshgrid(ox + (np.arange(nx) + 0.5) * h, oy + (np.arange(ny) + 0.5) * h, indexing="ij")
    shapely.prepare(pocket)
    shapely.prepare(free)
    inside = shapely.contains_xy(pocket, X, Y)
    mat = (
        np.ones_like(inside)
        if stock is None
        else shapely.contains_xy(
            shapely.union_all(
                [
                    Polygon(
                        [vector(p, 2, "stock") for p in q["outline"]],
                        [[vector(p, 2, "stock hole") for p in h] for h in q.get("holes", [])],
                    )
                    for q in stock
                ]
            ),
            X,
            Y,
        )
        & inside
    )
    first = mat.copy()
    centre = shapely.contains_xy(free, X, Y)
    reach = nd.distance_transform_edt(~centre) * h <= r - 0.75 * h
    dist_free = nd.distance_transform_edt(centre) * h - h
    n = math.ceil(r / h) + 1
    np.arange(-n, n + 1) * h
    ang = np.linspace(0, 2 * math.pi, 180, endpoint=False)
    arc = r * np.stack([np.cos(ang), np.sin(ang)], 1)
    dth = 2 * math.pi / 180
    idx = lambda p: (((p[..., 0] - ox) / h).astype(int), ((p[..., 1] - oy) / h).astype(int))

    def clear(p):
        i, j = int((p[0] - ox) / h), int((p[1] - oy) / h)
        a, b, c, d = i - n, i + n + 1, j - n, j + n + 1
        q = np.hypot(X[a:b, c:d] - p[0], Y[a:b, c:d] - p[1]) <= r
        gone = int((mat[a:b, c:d] & q).sum())
        mat[a:b, c:d][q] = False
        return gone

    def engaged(P):
        """engaged arc on the tool circle and its direction, at candidate centres"""
        i, j = idx(P[:, None, :] + arc[None] * (1 - 0.5 * h / r))
        m = mat[i, j]
        return m.sum(1) * dth, m @ arc

    climbing = lambda t, w: np.cos(t) * w[:, 1] - np.sin(t) * w[:, 0] <= 0 if climb_only else np.ones(len(w), bool)
    paths = []
    entries = []
    log = []
    turns = np.radians(np.concatenate([[0], *[[a, -a] for a in range(5, 181, 5)]]))
    steps = 0
    comp, nc = nd.label(centre)
    for part in range(1, nc + 1):
        zone = comp == part
        near_zone = nd.distance_transform_edt(~zone) * h <= r
        D = np.where(zone, dist_free, -1)
        i, j = np.unravel_index(D.argmax(), D.shape)
        p = np.array([X[i, j], Y[i, j]])
        R = min(max(D.max() - h, 0), 0.8 * r)
        away = (
            zone & (nd.distance_transform_edt(~mat) * h > r + h)
            if stock is not None and mat.any()
            else np.zeros_like(zone)
        )
        if away.any():
            # open side: come in from outside the stock without a plunge
            d = nd.distance_transform_edt(~mat) * h
            ii, jj = np.where(away)
            k = int(d[ii, jj].argmin())
            cur = np.array([X[ii[k], jj[k]], Y[ii[k], jj[k]]])
            head = 0.0
            entries.append({"center": cur, "radius_mm": 0.0, "from_outside": True})
        # helical entry: small circle around the widest point
        else:
            ring = [p + R * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 24)]
            for q in ring:
                clear(q)
            entries.append({"center": p, "radius_mm": R})
            cur = ring[-1]
            head = 0.0
        while steps < time_steps:
            path = [cur.copy()]
            while steps < time_steps:
                C = cur + ds * np.stack([np.cos(head + turns), np.sin(head + turns)], 1)
                ok = shapely.contains_xy(free, C[:, 0], C[:, 1])
                e, w = engaged(C)
                good = ok & (e > 0) & (e <= top) & climbing(head + turns, w)
                if not good.any():
                    break
                # a cut below target is only useful when it removes something; prefer target, then small turns
                cost = np.abs(e - aim) + 0.12 * np.abs(turns)
                cost[~good] = 1e9
                k = int(cost.argmin())
                steps += 1
                log.append(float(e[k]))
                cur = C[k]
                head += turns[k]
                path.append(cur.copy())
                if clear(cur) == 0 and len(path) > 3 and e[k] < 2 * dth:
                    break
            if len(path) > 1:
                paths.append(path)
            rest = nd.binary_opening(mat & reach & near_zone, np.ones((3, 3)))
            if not rest.any():
                break
            # next start: a free centre whose tool only just touches remaining material
            d = nd.distance_transform_edt(~(rest)) * h
            swept = nd.distance_transform_edt(~mat) * h > r - 0.5 * h
            cand = zone & (d < r + ds) & swept
            if not cand.any():
                break
            ii, jj = np.where(cand)
            q = np.stack([X[ii, jj], Y[ii, jj]], 1)
            near = np.hypot(*(q - cur).T)
            found = False
            for m in np.argsort(near)[: 4000 : 7 if len(near) > 700 else 1]:
                C = q[m] + ds * np.stack([np.cos(turns), np.sin(turns)], 1)
                ok = shapely.contains_xy(free, C[:, 0], C[:, 1])
                e, w = engaged(C)
                ok &= (e > 2 * dth) & (e <= top) & climbing(turns, w)
                if ok.any():
                    cur = q[m]
                    head = float(turns[int(np.where(ok, np.abs(e - aim), 9).argmin())])
                    found = True
                    break
            if not found:
                break
    # wall pass along the exact offset outline removes the thin remainder
    skipped = 0
    for poly in free.geoms if hasattr(free, "geoms") else [free]:
        for ring in [poly.exterior, *poly.interiors]:
            m = max(8, math.ceil(ring.length / ds))
            Q = np.array([ring.interpolate(k / m, normalized=True).coords[0] for k in range(m + 1)])
            path = []
            for a in Q:
                e = float(engaged(a[None])[0][0])
                if e <= top:
                    log.append(e)
                    path.append(a)
                    clear(a)
                else:
                    skipped += 1
                    if len(path) > 1:
                        paths.append(path)
                    path = []
            if len(path) > 1:
                paths.append(path)
    left = mat & reach
    big = nd.binary_opening(left, np.ones((3, 3)))
    length = sum(math.dist(a, b) for p in paths for a, b in zip(p, p[1:]))
    e = np.degrees(log) if log else np.zeros(1)
    return {
        "entries": entries,
        "paths": paths,
        "path_count": len(paths),
        "cutting_length_mm": length,
        "engagement_max_deg": float(e.max()),
        "engagement_median_deg": float(np.median(e)),
        "engagement_limit_deg": math.degrees(top),
        "within_limit": bool(e.max() <= math.degrees(top) + 1e-9),
        "reachable_area_mm2": float((reach & inside & first).sum() * h * h),
        "left_area_mm2": float(left.sum() * h * h),
        "wall_points_over_limit": skipped,
        "complete": not big.any(),
        "corner_area_for_smaller_tool_mm2": float((inside & ~reach & first).sum() * h * h),
        "centres_inside_safe_region": all(free.buffer(1e-9).covers(Point(*q)) for p in paths for q in p[::25]),
        "step_mm": ds,
        "cell_mm": h,
        "links": "lift between paths; helical entry at the listed points",
        "qualified_for_machine": False,
    }


def adaptive_levels(
    document,
    stock_document,
    tool_radius_mm,
    step_down_mm,
    engagement_deg=60,
    wall_allowance_mm=0,
    floor_allowance_mm=0,
    climb_only=False,
    bottom_z=None,
):
    """Adaptive roughing of any solid from any stock solid, level by level, seen from above.

    At each level the tool avoids the shadow of all part sections at and above that level.
    """
    import shapely
    from shapely.ops import unary_union
    from .cad import build
    from .powder_bed import section_polygons

    P, _ = build(document["features"], document.get("parameters"))
    S, _ = build(stock_document["features"], stock_document.get("parameters"))
    a, b = P.BoundingBox(), S.BoundingBox()
    r = number(tool_radius_mm, "tool radius", 0.1, 200)
    dz = number(step_down_mm, "step down", 0.05, 500)
    fl = number(floor_allowance_mm, "floor allowance", 0, 50)
    low = number(bottom_z if bottom_z is not None else max(a.zmin, b.zmin), "bottom", -1e6, 1e6)
    top = b.zmax
    require(top > low, "Nothing to cut")
    flats = sorted(
        {
            round(f.Center().z + fl, 9)
            for f in P.Faces()
            if f.geomType() == "PLANE" and abs(f.normalAt().z) > 1 - 1e-9 and low < f.Center().z + fl < top
        }
        | {low},
        reverse=True,
    )
    Z = []
    cur = top
    # every flat of the part is a level of its own, so no step is left on it
    for q in flats:
        m = math.ceil((cur - q) / dz - 1e-9)
        Z += [cur + (q - cur) * (i + 1) / m for i in range(m)]
        cur = q
    n = len(Z)
    require(n <= 200, "Too many levels")
    require(P.cut(S).Volume() <= 1e-6 * P.Volume(), "The part is not inside the stock")
    out = []
    shadow = shapely.Polygon()
    below = top
    m = 2.6 * r
    box = [[b.xmin - m, b.ymin - m], [b.xmax + m, b.ymin - m], [b.xmax + m, b.ymax + m], [b.xmin - m, b.ymax + m]]
    sub = max(2, math.ceil(dz / 1.0))
    for k in range(n):
        z = Z[k]
        for q in np.linspace(z + 1e-4, below - 1e-4, sub + 1):
            if a.zmin < q - fl < a.zmax:
                shadow = shadow.union(unary_union(section_polygons(P, float(q - fl), r / 8)))
        st = unary_union(section_polygons(S, (z + below) / 2, r / 8)).difference(shadow)
        below = z
        if st.area < 1e-6:
            continue
        # simplification may only add material: grow first by the same tolerance
        safe = shadow.buffer(0.003 * r, join_style="mitre") if not shadow.is_empty else shadow
        isl = [g for g in (safe.geoms if hasattr(safe, "geoms") else [safe]) if g.area > 1e-9]
        if any(g.interiors for g in isl):
            # closed pockets inside the part are separate regions
            regions = [
                (box, [list(shapely.Polygon(g.exterior).simplify(r * 0.002).exterior.coords)[:-1] for g in isl])
            ] + [(list(h.coords)[:-1], []) for g in isl for h in g.interiors]
        else:
            regions = [(box, [list(g.simplify(r * 0.002).exterior.coords)[:-1] for g in isl])]
        poly = [
            {"outline": list(g.exterior.coords)[:-1], "holes": [list(h.coords)[:-1] for h in g.interiors]}
            for g in (st.geoms if hasattr(st, "geoms") else [st])
            if g.area > 1e-6
        ]
        for outline, islands in regions:
            if shapely.Polygon(outline).intersection(st).area < 1e-6:
                continue
            if shapely.Polygon(outline, islands).buffer(-(r + wall_allowance_mm)).is_empty:
                out.append({"z_mm": z, "status": "tool_does_not_fit"})
                continue
            q = adaptive_clearing(
                [list(map(float, p)) for p in outline],
                [[list(map(float, p)) for p in i] for i in islands],
                r,
                engagement_deg,
                wall_allowance_mm=wall_allowance_mm,
                climb_only=climb_only,
                stock=[
                    {
                        "outline": [list(map(float, p)) for p in g["outline"]],
                        "holes": [[list(map(float, p)) for p in h] for h in g["holes"]],
                    }
                    for g in poly
                ],
            )
            out.append(
                {
                    "z_mm": z,
                    "status": "complete" if q["complete"] else "partial",
                    **{
                        k: q[k]
                        for k in (
                            "entries",
                            "paths",
                            "engagement_max_deg",
                            "engagement_limit_deg",
                            "reachable_area_mm2",
                            "left_area_mm2",
                            "corner_area_for_smaller_tool_mm2",
                            "cutting_length_mm",
                        )
                    },
                }
            )
    return {
        "levels": out,
        "complete": all(q["status"] == "complete" for q in out),
        "engagement_max_deg": max((q.get("engagement_max_deg", 0) for q in out), default=0),
        "cutting_length_mm": sum(q.get("cutting_length_mm", 0) for q in out),
        "safe_height_mm": top + 5,
        "qualified_for_machine": False,
        "scope": "flat end mill, three axes; sections are taken at most 1 mm apart inside a level",
    }
