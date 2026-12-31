"""Branched sheet metal: folded bodies, flat pattern with reliefs, bend table and feasible bend order."""

from __future__ import annotations
import itertools, math
import numpy as np
from .core import require, number, integer, vector
from .machine_twin import convex_distance


def _tree(base, flanges, t):
    """flat 2D frames and folded 3D frames for all flanges"""
    B = {"base": {"w": base[0], "h": base[1]}}
    kids = {"base": []}
    E = {
        "y-": ((0, 0), (1, 0), (0, -1)),
        "x+": ((1, 0), (0, 1), (1, 0)),
        "y+": ((1, 1), (-1, 0), (0, 1)),
        "x-": ((0, 1), (0, -1), (-1, 0)),
    }
    order = []
    for f in flanges:
        k, p, e = f["id"], f["parent"], f["edge"]
        require(k not in B and p in B, "Flange id or parent")
        require(e in E, "Flange edge")
        size = B[p]
        L = size["w"] if e[0] == "y" else size["h"]
        require(p == "base" or e != "y-", "Edge y- of a flange is its own bend")
        a = number(f.get("offset_mm", 0), "offset", 0, 1e5)
        w = number(f.get("width_mm", L - a), "flange width", t, 1e5)
        require(a + w <= L + 1e-9, f"{k}: wider than its edge")
        h = number(f["length_mm"], "flange length", 0, 1e5)
        R = number(f["radius_mm"], "inner radius", 0, 1e4)
        ang = number(f["angle_deg"], "bend angle", -179, 179)
        require(abs(ang) >= 1, "Bend angle")
        B[k] = {
            "w": w,
            "h": h,
            "parent": p,
            "edge": e,
            "off": a,
            "L": L,
            "R": R,
            "ang": ang,
            "k": number(f.get("k_factor", 0.44), "K factor", 0, 0.6),
        }
        kids[k] = []
        kids[p].append(k)
        order.append(k)
    return B, kids, order, E


def sheet_network(base_mm, thickness_mm, flanges, min_flange_factor=4, relief_width_mm=None, min_radius_mm=None):
    """Unfold a tree of flanges. Bend allowance from the K factor; overlapping flat parts are rejected."""
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union

    t = number(thickness_mm, "thickness", 0.05, 50)
    base = vector(base_mm, 2, "base", t, 1e5)
    B, kids, order, E = _tree(base, flanges, t)
    rw = number(relief_width_mm if relief_width_mm is not None else t, "relief width", 0, 100)
    issues = []
    table = []
    rmin = number(min_radius_mm if min_radius_mm is not None else 0, "minimum radius", 0, 1000)
    # frames: origin and x,y axes in the flat plane; 3D frame uses the neutral side at the bottom surface
    F = {"base": (np.zeros(2), np.eye(2))}
    G = {"base": (np.zeros(3), np.eye(3))}
    flat = {"base": box(0, 0, *base)}
    zones = {}
    reliefs = []
    for k in order:
        q = B[k]
        p = B[q["parent"]]
        o, A = F[q["parent"]]
        c, x, y = (np.array(v, float) for v in E[q["edge"]])
        corner = c * [p["w"], p["h"]]
        st = corner + x * q["off"]
        a = abs(math.radians(q["ang"]))
        ba = a * (q["R"] + q["k"] * t)
        T = np.stack([x, y], 1)
        F[k] = (o + A @ (st + y * ba), A @ T)
        poly = lambda P: Polygon([o + A @ v for v in P])
        zones[k] = poly([st, st + x * q["w"], st + x * q["w"] + y * ba, st + y * ba])
        oo, AA = F[k]
        flat[k] = (
            Polygon([oo + AA @ np.array(v) for v in ((0, 0), (q["w"], 0), (q["w"], q["h"]), (0, q["h"]))])
            if q["h"] > 0
            else None
        )
        # folded: up bend (positive) about an axis on the inner side
        O, Q = G[q["parent"]]
        X = np.array([x[0], x[1], 0])
        Y = np.array([y[0], y[1], 0])
        Z = np.array([0, 0, 1.0])
        s = 1 if q["ang"] > 0 else -1
        r = q["R"] + (0 if s > 0 else 0)
        S = np.array([st[0], st[1], 0])
        z0 = t if s > 0 else 0
        C = S + Z * (z0 + s * r)
        r + t if s > 0 else r + t
        # bottom surface point after the bend: rotates about the centre
        -(Z * (z0 + s * r))
        u = math.cos(a)
        v = math.sin(a)
        Yn = u * Y + s * v * Z
        Zn = -s * v * Y + u * Z
        bot = C + (-Zn * (z0 + s * r))
        G[k] = (O + Q @ bot, Q @ np.stack([X, Yn, Zn], 1))
        if q["h"] < min_flange_factor * t + q["R"] and q["h"] > 0:
            issues.append(
                {"flange": k, "issue": f"flange shorter than {min_flange_factor * t + q['R']:g} mm for the die"}
            )
        if q["R"] < rmin:
            issues.append({"flange": k, "issue": "radius below the material minimum"})
        for side, free in (("start", q["off"] > 1e-9), ("end", q["off"] + q["w"] < q["L"] - 1e-9)):
            if free:
                m = st if side == "start" else st + x * q["w"]
                g = -1 if side == "start" else 1
                dp = q["R"] + t
                rel = poly([m, m + x * g * rw, m + x * g * rw - y * dp, m - y * dp])
                reliefs.append(
                    {
                        "flange": k,
                        "side": side,
                        "polygon": list(rel.exterior.coords)[:-1],
                        "width_mm": rw,
                        "depth_mm": dp,
                        "_p": rel,
                    }
                )
        line = [o + A @ (st + y * ba / 2), o + A @ (st + x * q["w"] + y * ba / 2)]
        sb = (q["R"] + t) * math.tan(a / 2) if a < math.pi * 0.99 else math.inf
        table.append(
            {
                "flange": k,
                "line": line,
                "angle_deg": q["ang"],
                "direction": "up" if s > 0 else "down",
                "inner_radius_mm": q["R"],
                "allowance_mm": ba,
                "deduction_mm": 2 * sb - ba,
                "length_mm": q["w"],
            }
        )
    pieces = [(k, p) for k, p in flat.items() if p is not None] + [("bend " + k, p) for k, p in zones.items()]
    over = []
    for (a, p), (b, q) in itertools.combinations(pieces, 2):
        s = p.intersection(q).area
        if s > 1e-6:
            over.append({"between": [a, b], "area_mm2": s})
    out = unary_union([p.buffer(0) for _, p in pieces])
    for r in reliefs:
        out = out.difference(r.pop("_p"))
    single = out.geom_type == "Polygon"
    solids = {}
    for k, (o, Q) in G.items():
        q = B[k]
        if q["h"] > 0:
            solids[k] = np.array([o + Q @ np.array(v) for v in itertools.product((0, q["w"]), (0, q["h"]), (0, t))])
    hit = []
    for a, b in itertools.combinations(solids, 2):
        if B.get(b, {}).get("parent") == a or B.get(a, {}).get("parent") == b:
            continue
        if convex_distance(solids[a], solids[b])[1] <= 1e-6:
            hit.append([a, b])
    return {
        "valid": not over and single and not hit and not issues,
        "flat_outline": list(out.exterior.coords) if single else None,
        "flat_holes": [list(r.coords) for r in out.interiors] if single else None,
        "flat_area_mm2": out.area,
        "flat_size_mm": [out.bounds[2] - out.bounds[0], out.bounds[3] - out.bounds[1]],
        "bend_table": table,
        "reliefs": reliefs,
        "flat_overlaps": over,
        "folded_collisions": hit,
        "issues": issues,
        "folded_bodies": solids,
        "scope": "K factor supplied per bend; confirm with a test bend",
    }


def bend_sequence(
    base_mm,
    thickness_mm,
    flanges,
    punch_height_mm=120,
    punch_width_mm=12,
    die_width_mm=40,
    die_height_mm=80,
    max_orders=5000,
):
    """Search an order in which no already bent flange touches punch or die, with the fewest part flips."""
    t = number(thickness_mm, "thickness", 0.05, 50)
    ids = [f["id"] for f in flanges]
    require(1 <= len(ids) <= 9, "Up to nine bends")
    n = integer(max_orders, "orders", 1, 10**6)
    memo = {}

    def place(done, k):
        """positions of all bodies when bend k is on the die, before and after its stroke"""
        out = []
        for now in (done, done | {k}):
            fl = [
                {**f, "angle_deg": f["angle_deg"] if f["id"] in now else math.copysign(1e-3, f["angle_deg"])}
                for f in flanges
            ]
            B = {"base": (np.zeros(3), np.eye(3), base_mm[0], base_mm[1])}
            E = _tree(
                tuple(base_mm),
                [{**f, "angle_deg": math.copysign(max(abs(f["angle_deg"]), 1), f["angle_deg"])} for f in fl],
                t,
            )
            D, _, order, ed = E
            ang = {f["id"]: f["angle_deg"] for f in fl}
            for q in order:
                d = D[q]
                O, Q, w, h = B[d["parent"]]
                c, x, y = (np.array(v, float) for v in ed[d["edge"]])
                a = abs(math.radians(ang[q]))
                s = 1 if ang[q] > 0 else -1
                abs(math.radians(d["ang"]))
                a * (d["R"] + d["k"] * t)
                X, Y, Z = np.array([*x, 0]), np.array([*y, 0]), np.array([0, 0, 1.0])
                S = np.array([*(c * [w, h] + x * d["off"]), 0])
                z0 = t if s > 0 else 0
                C = S + Z * (z0 + s * d["R"])
                Yn = math.cos(a) * Y + s * math.sin(a) * Z
                Zn = -s * math.sin(a) * Y + math.cos(a) * Z
                B[q] = (O + Q @ (C - Zn * (z0 + s * d["R"])), Q @ np.stack([X, Yn, Zn], 1), d["w"], d["h"])
            # tool frame: bend line along X, tool bisects the bend
            d = D[k]
            O, Q, w, h = B[d["parent"]]
            c, x, y = (np.array(v, float) for v in ed[d["edge"]])
            s = 1 if d["ang"] > 0 else -1
            a = abs(math.radians(ang[k])) / 2
            X, Y, Z = Q @ np.array([*x, 0]), Q @ np.array([*y, 0]), Q @ np.array([0, 0, s * 1.0])
            o = O + Q @ np.array([*(c * [w, h] + x * d["off"]), t if s > 0 else 0])
            up = math.cos(a) * Z - math.sin(a) * Y
            side = np.cross(up, X)
            M = np.stack([X, side, up])
            V = {
                q: (np.array([O2 + Q2 @ np.array(v) for v in itertools.product((0, w2), (0, h2), (0, t))]) - o) @ M.T
                for q, (O2, Q2, w2, h2) in B.items()
                if h2 > 0
            }
            out.append((V, d["w"], d["parent"]))
        return out

    def ok(done, k):
        key = (frozenset(done), k)
        if key not in memo:
            res = None
            for V, w, par in place(set(done), k):
                g = 0.02
                punch = np.array(
                    list(
                        itertools.product(
                            (g, w - g),
                            (-punch_width_mm / 2, punch_width_mm / 2),
                            (punch_width_mm * 0.9 + t, punch_height_mm),
                        )
                    )
                )
                die = np.array(
                    list(
                        itertools.product(
                            (g, w - g),
                            (-die_width_mm / 2, die_width_mm / 2),
                            (-die_height_mm - t * 4 - die_width_mm / 2, -t * 4 - die_width_mm / 2),
                        )
                    )
                )
                for q, P in V.items():
                    if q in (k, par):
                        continue
                    for n_, T in (("punch", punch), ("die", die)):
                        if convex_distance(P, T)[1] <= 1e-6:
                            res = [q, n_]
                            break
                    if res:
                        break
                if res:
                    break
            memo[key] = res
        return memo[key]

    sign = {f["id"]: f["angle_deg"] > 0 for f in flanges}
    best = None
    tried = 0
    why = {}

    def go(seq, flips):
        nonlocal best, tried
        if tried >= n or (best and flips >= best[1]):
            return
        if len(seq) == len(ids):
            best = (list(seq), flips)
            return
        for k in ids:
            if k in seq:
                continue
            tried += 1
            bad = ok(seq, k)
            if bad:
                why[k] = bad
                continue
            go(seq + [k], flips + (bool(seq) and sign[seq[-1]] != sign[k]))

    go([], 0)
    return {
        "found": best is not None,
        "sequence": best[0] if best else None,
        "flips": best[1] if best else None,
        "states_checked": len(memo),
        "last_contacts": {k: {"flange": v[0], "tool": v[1]} for k, v in why.items()} if not best else {},
        "tool": {"punch_height_mm": punch_height_mm, "punch_width_mm": punch_width_mm, "die_width_mm": die_width_mm},
        "scope": "box shaped punch and die cut to the bend length; parent and bent flange are handled by the V geometry",
    }
