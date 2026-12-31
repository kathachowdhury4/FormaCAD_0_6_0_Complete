"""Wire, laser and water-jet cutting: calibrated kerf, lag, skim cuts, lead-in and true-shape nesting."""

from __future__ import annotations
import itertools, math
import numpy as np
from .core import require, number, integer, vector


def calibrate_kerf(tests, variables=("speed_mm_min", "thickness_mm"), holdout=0.25, seed=0, max_holdout_mm=0.02):
    """Kerf width and wire/jet lag as a function of the settings, checked on tests that were left out."""
    require(len(tests) >= 8, "At least eight test cuts are needed")
    X = np.array([[number(t[v], v, 1e-9, 1e9) for v in variables] for t in tests])
    Y = np.array([[number(t["kerf_mm"], "kerf", 1e-4, 50), number(t.get("lag_mm", 0), "lag", 0, 50)] for t in tests])
    lo, hi = X.min(0), X.max(0)
    require(np.all(hi > lo), "Every setting must vary in the tests")
    Z = 2 * (X - lo) / (hi - lo) - 1

    def B(Z):
        return (
            np.column_stack(
                [np.ones(len(Z)), Z, *(Z[:, i] * Z[:, j] for i in range(Z.shape[1]) for j in range(i, Z.shape[1]))]
            )
            if len(tests) >= 14
            else np.column_stack([np.ones(len(Z)), Z])
        )

    o = np.random.default_rng(seed).permutation(len(X))
    k = max(2, round(len(X) * holdout))
    h, t = o[:k], o[k:]
    A = B(Z)
    require(np.linalg.matrix_rank(A[t]) == A.shape[1], "Settings do not vary independently")
    c = np.linalg.lstsq(A[t], Y[t], rcond=None)[0]
    e = np.abs(A[h] @ c - Y[h]).max(0)
    c = np.linalg.lstsq(A, Y, rcond=None)[0]
    return {
        "status": "calibrated" if e.max() <= max_holdout_mm else "not_accurate_enough",
        "coefficients": c,
        "variables": list(variables),
        "low": lo,
        "high": hi,
        "quadratic": len(tests) >= 14,
        "holdout_error_mm": {"kerf": e[0], "lag": e[1]},
    }


def predict_kerf(cal, setting):
    require(cal["status"] == "calibrated", "Calibration is not usable")
    lo, hi = np.array(cal["low"]), np.array(cal["high"])
    x = np.array([number(setting[v], v, 1e-9, 1e9) for v in cal["variables"]])
    require(np.all(x >= lo - 1e-9) and np.all(x <= hi + 1e-9), "Setting is outside the calibrated range")
    z = 2 * (x - lo) / (hi - lo) - 1
    r = (
        np.concatenate([[1], z, [z[i] * z[j] for i in range(len(z)) for j in range(i, len(z))]])
        if cal["quadratic"]
        else np.concatenate([[1], z])
    )
    y = r @ np.array(cal["coefficients"])
    return {"kerf_mm": float(y[0]), "lag_mm": max(0.0, float(y[1]))}


def _lead(ring, outside, kerf, length, forbidden, poly):
    """straight lead with a start on scrap; tries points along the contour"""
    from shapely.geometry import LineString

    L = ring.length
    order = np.linspace(0, 1, 73)[:-1]
    for s in order:
        p = np.array(ring.interpolate(s * L).coords[0])
        q = np.array(ring.interpolate((s * L + 1e-4 * L) % L).coords[0])
        t = (q - p) / np.linalg.norm(q - p)
        for a in (90, 60, 120):
            for sg in (1, -1):
                r = math.radians(a * sg)
                d = np.array([t[0] * math.cos(r) - t[1] * math.sin(r), t[0] * math.sin(r) + t[1] * math.cos(r)])
                e = p + d * length
                l = LineString([p + d * 1e-6 * length, e])
                b = l.buffer(kerf / 2 * 0.999)
                if not b.intersects(poly) and (forbidden is None or not b.intersects(forbidden)):
                    return e, p, s
    return None


def cutting_program(parts, cut, lead_mm=3, skims=(), tabs=0, tab_mm=0.5, neighbours=True):
    """Contours in safe order (holes first), kerf and skim offsets, leads on scrap, slow corners against wire lag.

    skims: remaining stock offsets after every pass, falling to zero, e.g. [0.05,0.01,0].
    """
    from shapely.geometry import Polygon, LineString, Point
    from shapely.geometry.polygon import orient

    k = number(cut["kerf_mm"], "kerf", 1e-4, 50)
    lag = number(cut.get("lag_mm", 0), "lag", 0, 20)
    v = number(cut["speed_mm_min"], "speed", 0.01, 1e6)
    LL = number(lead_mm, "lead", k, 1000)
    off = list(skims) or [0.0]
    require(all(a > b for a, b in zip(off, off[1:])) and off[-1] == 0, "Skim offsets must fall to zero")
    tl = number(cut.get("corner_tolerance_mm", 0.005), "corner tolerance", 1e-5, 5)
    polys = []
    for p in parts:
        q = orient(
            Polygon(
                [vector(x, 2, "outline") for x in p["outline"]],
                [[vector(x, 2, "hole") for x in h] for h in p.get("holes", [])],
            )
        )
        require(q.is_valid, f"{p['id']}: invalid outline")
        polys.append((p["id"], q))
    for (a, p), (b, q) in itertools.combinations(polys, 2):
        require(p.distance(q) >= k * 0.999, f"{a} and {b} are closer than the kerf")
    out = []
    bad = []
    allp = [q for _, q in polys]
    from shapely.ops import unary_union

    for n, (i, q) in enumerate(polys):
        others = unary_union([o for m, o in enumerate(allp) if m != n]) if len(allp) > 1 else None
        R = [(Polygon(h), "hole") for h in q.interiors] + [(Polygon(q.exterior), "outside")]
        for f, kind in R:
            seq = []
            for o in off:
                g = (
                    f.buffer(-(k / 2 + o), join_style="mitre", mitre_limit=5)
                    if kind == "hole"
                    else f.buffer(k / 2 + o, quad_segs=32)
                )
                if g.is_empty or g.geom_type != "Polygon":
                    bad.append({"part": i, "contour": kind, "issue": "cutter does not fit"})
                    seq = None
                    break
                seq.append(g.exterior)
            if seq is None:
                continue
            l = _lead(seq[0], kind == "outside", k, LL, others, q) or _lead(
                seq[0], kind == "outside", k, k * 0.6, others, q
            )
            if l is None:
                bad.append({"part": i, "contour": kind, "issue": "no room for a lead-in"})
                continue
            e, p, s = l
            rows = []
            for w, (r, o) in enumerate(zip(seq, off)):
                c = list(r.coords)[:-1]
                j = (
                    int(np.argmin([math.dist(x, p) for x in c]))
                    if w or min(math.dist(x, p) for x in c) < 1e-6
                    else None
                )
                if j is not None:
                    c = c[j:] + c[:j] + [c[j]]
                else:
                    a = r.project(Point(p))
                    d = [r.project(Point(x)) for x in c]
                    m = [x for z, x in sorted(((z - a) % r.length, x) for z, x in zip(d, c))]
                    c = [tuple(p), *m, tuple(p)]
                sp = []
                for x, y, z in zip(c, c[1:], c[2:] + c[1:2]):
                    a1, a2 = math.atan2(y[1] - x[1], y[0] - x[0]), math.atan2(z[1] - y[1], z[0] - y[0])
                    t = abs((a2 - a1 + math.pi) % (2 * math.pi) - math.pi)
                    err = lag * (1 - math.cos(min(t, math.pi / 2))) if lag else 0.0
                    sp.append(
                        {
                            "to": y,
                            "feed_mm_min": v * (2 if w else 1),
                            "corner_feed_mm_min": v * (2 if w else 1) * min(1, max(0.1, tl / err if err > tl else 1)),
                            "corner_error_mm": min(err, tl) if err > tl else err,
                        }
                    )
                rows.append({"pass": w + 1, "offset_mm": o, "start": c[0], "moves": sp, "length_mm": r.length})
            out.append(
                {
                    "part": i,
                    "contour": kind,
                    "pierce": e,
                    "lead": [e, p],
                    "passes": rows,
                    "tabs": [
                        list(seq[0].interpolate((s + (m + 0.5) / tabs) % 1, normalized=True).coords[0])
                        for m in range(tabs)
                    ]
                    if tabs and kind == "outside"
                    else [],
                }
            )
    # check: material removed by the last pass may not enter any part
    hit = max(
        (
            LineString([c["passes"][-1]["start"], *[m["to"] for m in c["passes"][-1]["moves"]]])
            .buffer(k / 2 * 0.9999)
            .intersection(q)
            .area
            for c in out
            for i, q in polys
            if i == c["part"]
        ),
        default=0,
    )
    T = sum(m["length_mm"] / (v * (2 if m["pass"] > 1 else 1)) * 60 for c in out for m in c["passes"])
    return {
        "contours": out,
        "issues": bad,
        "complete": not bad,
        "part_overlap_mm2": hit,
        "cutting_time_s": T,
        "pierces": len(out),
        "qualified_for_machine": False,
        "scope": "kerf and lag must come from a calibration on the same machine and material",
    }


# ---- nesting
def _nfp(A, B):
    """region of reference positions of B where it overlaps A (A fixed, both shapely polygons, B relative to origin)"""
    from shapely import constrained_delaunay_triangles as cdt, MultiPoint
    from shapely.ops import unary_union

    cv = lambda P: [P] if P.convex_hull.area - P.area < 1e-9 * P.area and not P.interiors else list(cdt(P).geoms)
    b = [np.array(q.exterior.coords[:-1]) for q in cv(B)]
    return unary_union(
        [
            MultiPoint((np.array(a.exterior.coords[:-1])[:, None] - q[None]).reshape(-1, 2)).convex_hull
            for a in cv(A)
            for q in b
        ]
    )


def nest_parts(
    parts, sheet, kerf_mm=0, gap_mm=0, common_line=False, iterations=30, seed=0, use_holes=True, time_limit_s=60
):
    """True-shape nesting by no-fit polygons with grain limits, parts in holes and order search.

    part: id, outline, holes, quantity, rotations (deg). sheet: width_mm, height_mm, quantity, margin_mm, defects.
    """
    import time as tm
    from shapely.geometry import Polygon, box
    from shapely.affinity import rotate, translate
    from shapely.ops import unary_union

    W, H = number(sheet["width_mm"], "sheet width", 1, 1e5), number(sheet["height_mm"], "sheet height", 1, 1e5)
    mg = number(sheet.get("margin_mm", 0), "margin", 0, 1e4)
    k = number(kerf_mm, "kerf", 0, 50)
    g = k if common_line else number(gap_mm, "gap", 0, 1000) + k
    items = []
    shape = {}
    rng = np.random.default_rng(seed)
    defects = [Polygon(d) for d in sheet.get("defects", [])]
    for p in parts:
        q = Polygon(
            [vector(x, 2, "outline") for x in p["outline"]],
            [[vector(x, 2, "hole") for x in h] for h in p.get("holes", [])],
        )
        require(q.is_valid and q.area > 0, f"{p['id']}: invalid outline")
        rot = [number(a, "rotation", -360, 360) for a in p.get("rotations", [0, 90, 180, 270])]
        for a in rot:
            r = rotate(q, a, origin=(0, 0))
            r = translate(r, -r.bounds[0], -r.bounds[1]).simplify(1e-6)
            gr = r.buffer(g / 2, join_style="mitre", mitre_limit=1.5, quad_segs=4) if g else r
            fast = gr if use_holes else Polygon(gr.exterior)
            shape[p["id"], a] = (r, fast)
        items += [(p["id"], tuple(rot))] * integer(p.get("quantity", 1), "quantity", 1, 2000)
    require(len(items) <= 400, "Up to 400 parts per run")
    area = {i: shape[i, a][0].area for i, a in shape}
    size = {i: max(shape[i, a][0].bounds[2:]) for i, a in shape}
    cache = {}
    nsheet = integer(sheet.get("quantity", 50), "sheets", 1, 1000)
    t0 = tm.monotonic()

    def nf(a, b):
        if (a, b) not in cache:
            cache[a, b] = _nfp(shape[a][1], shape[b][1])
        return cache[a, b]

    def pack(order, cut=math.inf):
        S = []
        lost = []
        for i, rot in order:
            best = None
            for n in range(min(len(S) + 1, nsheet)):
                if n == len(S):
                    S.append([])
                for a in rot:
                    s = shape[i, a]
                    w, h = s[0].bounds[2:]
                    if mg + w > W - mg + 1e-9 or mg + h > H - mg + 1e-9:
                        continue
                    f = box(mg, mg, max(W - mg - w, mg + 1e-9), max(H - mg - h, mg + 1e-9))
                    bl = [translate(nf((j, b), (i, a)), x, y) for j, b, x, y in S[n]] + [_nfp(d, s[0]) for d in defects]
                    free = f.difference(unary_union([q.buffer(-1e-7) for q in bl])) if bl else f
                    if free.is_empty:
                        continue
                    c = []
                    stack = [free]
                    while stack:
                        q = stack.pop()
                        if hasattr(q, "geoms"):
                            stack += list(q.geoms)
                        elif q.geom_type == "Polygon":
                            c += [*q.exterior.coords] + [z for r in q.interiors for z in r.coords]
                        else:
                            c += list(q.coords)
                    x, y = min(c, key=lambda z: (round(z[0] + w, 6), round(z[1], 6)))
                    v = (n, x + w, y, a, x)
                    if best is None or v < best:
                        best = v
                if best is not None:
                    break
            if best is None:
                if S and not S[-1]:
                    S.pop()
                lost.append(i)
                continue
            S[best[0]].append((i, best[3], best[4], best[2]))
        S = [s for s in S if s]
        used = max((x + shape[i, a][0].bounds[2] for i, a, x, y in S[-1]), default=0) if S else 0
        return (len(lost), len(S), used), S, lost

    base = sorted(items, key=lambda q: (-area[q[0]], -size[q[0]], q[0]))
    best = pack(base)
    cur = (best[0], base)
    tried = 1
    for _ in range(integer(iterations, "iterations", 0, 5000)):
        if tm.monotonic() - t0 > time_limit_s:
            break
        o = list(cur[1])
        i, j = rng.integers(0, len(o), 2)
        if rng.random() < 0.5:
            o[i], o[j] = o[j], o[i]
        else:
            o.insert(j, o.pop(i))
        r = pack(o)
        tried += 1
        if r[0] <= cur[0]:
            cur = (r[0], o)
        if r[0] < best[0]:
            best = r
    _, S, lost = best
    out = []
    worst = math.inf
    common = 0.0
    for s in S:
        P = [translate(shape[i, a][0], x, y) for i, a, x, y in s]
        for p, q in itertools.combinations(P, 2):
            worst = min(worst, p.distance(q)) if not p.intersects(q) or p.intersection(q).area < 1e-6 else -1
        cl = []
        if common_line and k:
            for (a, p), (b, q) in itertools.combinations(enumerate(P), 2):
                z = p.exterior.buffer(k * 1.01, cap_style="flat").intersection(q.exterior)
                if z.length > k * 4:
                    cl.append({"parts": [a, b], "length_mm": z.length})
                    common += z.length
        out.append(
            {
                "placements": [
                    {
                        "part": i,
                        "rotation_deg": a,
                        "x": x,
                        "y": y,
                        "outline": list(p.exterior.coords)[:-1],
                        "holes": [list(h.coords)[:-1] for h in p.interiors],
                    }
                    for (i, a, x, y), p in zip(s, P)
                ],
                "used_length_mm": max(p.bounds[2] for p in P),
                "utilisation": sum(p.area for p in P) / (W * H),
                "common_lines": cl,
            }
        )
    sum(area[i] for i, _ in items if i not in lost)
    low = math.ceil(sum(area[i] for i, _ in items) / ((W - 2 * mg) * (H - 2 * mg)) - 1e-9)
    return {
        "sheets": out,
        "sheet_count": len(out),
        "not_placed": lost,
        "smallest_gap_mm": None if worst == math.inf else worst,
        "valid": worst >= g - 1e-3 if worst != math.inf else True,
        "area_lower_bound_sheets": low,
        "proved_best_sheet_count": len(out) == low and not lost,
        "common_line_length_mm": common,
        "orders_tried": tried,
        "scope": "heuristic search; the sheet count is proved only when it equals the area bound",
    }
