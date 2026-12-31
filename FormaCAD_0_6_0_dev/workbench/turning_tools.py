"""Turning with real insert shapes, nose radius compensation, threading and two-spindle transfer."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, integer, vector, InputError

ANGLES = {"C": 80, "D": 55, "V": 35, "S": 90, "T": 60, "W": 80, "R": 360}


def _insert(tool):
    """profile of the insert around the nose centre: polygon in (z,x), x up = away from the axis, cutting towards -z"""
    from shapely.geometry import Point, Polygon

    k = tool["shape"]
    require(k in ANGLES, "Insert shape")
    r = number(tool["nose_radius_mm"], "nose radius", 0.01, 20)
    L = number(tool.get("edge_length_mm", 12), "edge length", r * 2, 60)
    c = Point(0, 0).buffer(r, quad_segs=64)
    if k == "R":
        return c, None, None, r
    lead = number(tool.get("cutting_edge_angle_deg", 95), "cutting edge angle", 30, 120)
    a = ANGLES[k]
    tr = 180 - lead - a
    require(tr >= 0, "Insert and approach angle leave no trailing clearance")
    # main edge leaves the nose at angle lead from the feed direction (-z); trailing edge points back over the finished surface
    m = np.array([-math.cos(math.radians(lead)), math.sin(math.radians(lead))])
    t = np.array([math.cos(math.radians(tr)), math.sin(math.radians(tr))])
    return (
        c.union(c.union(Point(*(m * L)).buffer(r, quad_segs=16)).convex_hull)
        .union(c.union(Point(*(t * L)).buffer(r, quad_segs=16)).convex_hull)
        .union(Polygon([(0, 0), tuple(m * L), tuple(t * L)])),
        lead,
        tr,
        r,
    )


def turn_profile(profile, stock_radius_mm, tool, depth_of_cut_mm, feed_mm_rev, finish_allowance_mm=0.3, chord_mm=0.01):
    """Roughing and finishing of an outside profile [[z,radius],...] with the real insert, z falling along the cut.

    The compensated path is the boundary of all nose centres whose insert does not cut the part.
    """
    from shapely.geometry import Polygon, LineString, MultiLineString, MultiPoint
    from shapely.affinity import translate, scale
    from shapely.ops import unary_union

    P = [vector(p, 2, "profile point", -1e5, 1e5) for p in profile]
    require(
        len(P) >= 2 and all(a[0] >= b[0] for a, b in zip(P, P[1:])) and all(p[1] >= 0 for p in P),
        "Profile must run towards falling z with positive radius",
    )
    R = number(stock_radius_mm, "stock radius", 0.1, 1e4)
    require(R >= max(p[1] for p in P), "Stock is smaller than the part")
    ap = number(depth_of_cut_mm, "depth of cut", 0.01, 50)
    f = number(feed_mm_rev, "feed", 0.001, 5)
    fa = number(finish_allowance_mm, "allowance", 0, 10)
    ins, lead, tr, r = _insert(tool)
    z0, z1 = P[0][0], P[-1][0]
    part = Polygon([(z0, -1), *P, (z1, -1)]).buffer(0)
    require(part.area > 0, "Profile")
    # forbidden nose centres = part (+) mirrored insert, from convex pieces
    mir = scale(ins, -1, -1, origin=(0, 0))
    hull = lambda A, B: (
        MultiPoint([(x + u, y + v) for x, y in A.exterior.coords[:-1] for u, v in B.exterior.coords[:-1]]).convex_hull
    )
    from shapely import constrained_delaunay_triangles as cdt

    ptri = list(cdt(part).geoms)
    mtri = [mir] if mir.convex_hull.area - mir.area < 1e-9 else list(cdt(mir.simplify(chord_mm * 0.1)).geoms)
    forb = unary_union([hull(a, b) for a in ptri for b in mtri])
    rough_forb = forb.buffer(fa) if fa else forb
    area = Polygon([(z0 + r + 2, 0), (z0 + r + 2, R + r + 2), (z1, R + r + 2), (z1, 0)])
    free = area.difference(forb)
    fin = free.boundary.intersection(forb.boundary.buffer(1e-7))
    lines = [g for g in (fin.geoms if hasattr(fin, "geoms") else [fin]) if g.length > 1e-6]
    from shapely.ops import linemerge

    path = linemerge(MultiLineString([l for l in lines if l.geom_type == "LineString"])) if len(lines) > 1 else lines[0]
    path = max(path.geoms, key=lambda g: g.length) if hasattr(path, "geoms") else path
    C = list(path.coords)
    if C[0][0] < C[-1][0]:
        C = C[::-1]
    finish = LineString(C)
    rough = []
    x = R + r - ap
    while x > r - 1e-9 and x > min(c[1] for c in C) + fa - 1e-9:
        l = LineString([(z0 + r + 1.5, x), (z1, x)]).difference(rough_forb)
        g = [q for q in (l.geoms if hasattr(l, "geoms") else [l]) if q.length > 1e-6]
        # only the piece that can be reached from the front is cut by plain roughing passes
        for q in g:
            if max(c[0] for c in q.coords) >= z0 + r + 1.4:
                rough.append([[max(c[0] for c in q.coords), x], [min(c[0] for c in q.coords), x]])
        x -= ap
    swept = unary_union(
        [
            translate(ins, *finish.interpolate(s).coords[0])
            for s in np.linspace(0, finish.length, max(2, min(1500, math.ceil(finish.length / min(r * 0.1, 0.2)))))
        ]
    )
    want = Polygon([(z0, R), *[(z, x) for z, x in P], (z1, R)]).buffer(0)
    left = want.difference(swept.buffer(chord_mm * 2))
    over = part.intersection(swept.buffer(-chord_mm * 2)).area
    big = [
        g
        for g in (left.geoms if hasattr(left, "geoms") else [left])
        if g.area > 0.02 and g.intersection(part.buffer(0.02)).length > 0.05
    ]
    tip = [[c[0] - r, c[1] - r] for c in C]
    return {
        "finish_center_path": C,
        "finish_programmed_tip": tip,
        "rough_passes": rough,
        "unreachable_areas": [
            {"z_range": [g.bounds[0], g.bounds[2]], "depth_mm": g.bounds[3] - g.bounds[1]} for g in big
        ],
        "gouge_area_mm2": over,
        "profile_complete": not big and over < 1e-3,
        "insert": {
            "trailing_angle_deg": tr,
            "steepest_down_slope_deg": max(
                [math.degrees(math.atan2(a[1] - b[1], a[0] - b[0])) for a, b in zip(P, P[1:]) if b[1] < a[1]],
                default=0.0,
            ),
        },
        "theoretical_roughness_um": {
            "Rt": f * f / (8 * r) * 1000,
            "Ra": f * f / (8 * r) * 1000 / (9 * math.sqrt(3) / 4),
        },
        "feed_ok": f <= 0.8 * r,
        "qualified_for_machine": False,
    }


def thread_program(
    major_radius_mm,
    pitch_mm,
    length_mm,
    rpm,
    first_depth_mm,
    minimum_depth_mm=0.05,
    finish_passes=1,
    external=True,
    infeed="flank",
    axis_acceleration_mm_s2=1000,
    encoder_ms=5,
    profile_angle_deg=60,
):
    """Multi-pass threading: equal chip area infeed, run-in length for spindle synchronisation, form check."""
    R = number(major_radius_mm, "radius", 0.5, 1e3)
    p = number(pitch_mm, "pitch", 0.05, 50)
    L = number(length_mm, "length", p, 1e4)
    n = number(rpm, "rpm", 1, 2e4)
    a1 = number(first_depth_mm, "first cut", 0.01, 5)
    mn = number(minimum_depth_mm, "minimum cut", 0.001, 1)
    a = math.radians(number(profile_angle_deg, "profile angle", 20, 90) / 2)
    require(infeed in ("flank", "radial", "alternate"), "Infeed")
    H = p / (2 * math.tan(a))
    depth = (17 / 24 if external else 5 / 8) * H if profile_angle_deg == 60 else 0.61 * p
    d = []
    x = 0.0
    i = 1
    while x < depth - 1e-12:
        x = min(max(a1 * math.sqrt(i), x + mn), depth)
        d.append(x)
        i += 1
        require(i < 200, "Too many passes")
    d += [depth] * integer(finish_passes, "finish passes", 0, 10)
    v = p * n / 60
    runin = v * v / (2 * axis_acceleration_mm_s2) + v * encoder_ms / 1000 + p
    out = math.ceil(v * v / (2 * axis_acceleration_mm_s2) / p * 10) / 10 * p
    s = -1 if external else 1
    P = []
    for k, q in enumerate(d):
        side = {
            "radial": 0,
            "flank": (depth - q) * math.tan(a) * 0.97,
            "alternate": (depth - q) * math.tan(a) * 0.5 * (1 if k % 2 else -1),
        }[infeed]
        r = R + s * q
        P.append({"radius_mm": r, "depth_mm": q, "start_z_mm": runin + side, "end_z_mm": -L - out, "lead_mm": p})
    # chip area of every pass from the V profile
    area = [math.tan(a) * (q * q - (d[k - 1] ** 2 if k else 0)) for k, q in enumerate(d)]
    txt = [f"G97 S{n:g} M3"]
    for q in P:
        txt += [
            f"G0 X{2 * (R - s * 2):.3f} Z{q['start_z_mm']:.4f}",
            f"G0 X{2 * q['radius_mm']:.4f}",
            f"G32 Z{q['end_z_mm']:.4f} F{p:.4f}",
            f"G0 X{2 * (R - s * 2):.3f}",
        ]
    return {
        "passes": P,
        "thread_depth_mm": depth,
        "run_in_mm": runin,
        "run_out_mm": out,
        "chip_areas_mm2": area,
        "area_spread": max(area[: -1 - finish_passes] or [1]) / max(min(area[: -1 - finish_passes] or [1]), 1e-12),
        "feed_rate_mm_min": v * 60,
        "program": "\n".join(txt) + "\n",
        "minor_radius_mm": R + s * depth,
        "qualified_for_machine": False,
    }


def spindle_transfer(
    rpm_main,
    rpm_sub,
    phase_main_deg,
    phase_sub_deg,
    acceleration_rad_s2,
    approach_mm,
    feed_mm_min,
    phase_tolerance_deg=0.5,
    pull_mm=0,
    cut_off_time_s=0,
):
    """Speed and phase match of main and sub spindle before the part changes over, with a waiting-mark timeline."""
    w1, w2 = (number(q, "rpm", 0, 2e4) * math.pi / 30 for q in (rpm_main, rpm_sub))
    A = number(acceleration_rad_s2, "acceleration", 0.1, 1e6)
    t1 = abs(w1 - w2) / A
    s = 1 if w1 >= w2 else -1
    ph2 = math.radians(number(phase_sub_deg, "phase")) + w2 * t1 + s * A * t1 * t1 / 2
    ph1 = math.radians(number(phase_main_deg, "phase")) + w1 * t1
    e = (ph1 - ph2 + math.pi) % (2 * math.pi) - math.pi
    t2 = 2 * math.sqrt(abs(e) / A)
    top = w1 + math.copysign(A * t2 / 2, e) if e else w1
    ta = number(approach_mm, "approach", 0, 5e3) / number(feed_mm_min, "feed", 1, 1e6) * 60
    t = t1 + t2
    x = ph2 + w1 * t2 + e
    ev = [
        ("main", "wait mark 1", 0),
        ("sub", "match speed", t1),
        ("sub", "correct phase", t),
        ("sub", "approach", t + ta),
        ("sub", "clamp", t + ta + 0.3),
        ("main", "unclamp", t + ta + 0.6),
    ]
    if pull_mm:
        ev.append(("sub", "pull", t + ta + 0.6 + pull_mm / feed_mm_min * 60))
    ev.append(("main", "cut off", ev[-1][2] + cut_off_time_s))
    final = math.degrees(abs((ph1 + w1 * t2 - x + math.pi) % (2 * math.pi) - math.pi))
    return {
        "synchronised": final <= phase_tolerance_deg,
        "phase_error_deg": final,
        "phase_correction_deg": math.degrees(e),
        "peak_sub_rpm": top * 30 / math.pi,
        "time_to_sync_s": t,
        "timeline": [{"channel": a, "event": b, "at_s": c} for a, b, c in ev],
        "scope": "ideal drives; servo following error is not included",
    }


def bore_profile(profile, bore_radius_mm, tool, bar_diameter_mm, depth_of_cut_mm, feed_mm_rev, finish_allowance_mm=0.3):
    """Inside contour [[z,radius],...]: the outside solution in mirrored radius, plus a check that the bar fits the bore."""
    P = [vector(p, 2, "profile point", -1e5, 1e5) for p in profile]
    r0 = number(bore_radius_mm, "start bore radius", 0.5, 1e4)
    d = number(bar_diameter_mm, "bar diameter", 0.5, 1e4)
    require(all(p[1] >= r0 - 1e-9 for p in P), "The finished bore must be larger than the start bore")
    R = max(p[1] for p in P) + 5
    q = turn_profile([[z, R - r] for z, r in P], R - r0, tool, depth_of_cut_mm, feed_mm_rev, finish_allowance_mm)
    back = lambda c: [[z, R - x] for z, x in c]
    path = back(q["finish_center_path"])
    nose = tool["nose_radius_mm"]
    lowest = min(p[1] for p in path) + nose - d
    return {
        **{k: v for k, v in q.items() if k not in ("finish_center_path", "finish_programmed_tip", "rough_passes")},
        "finish_center_path": path,
        "rough_passes": [[[z, R - x] for z, x in p] for p in q["rough_passes"]],
        "bar_clearance_mm": min(2 * r0 - d, lowest + r0),
        "bar_fits": 2 * r0 - d > 0.2 and lowest + r0 > 0.1,
    }


def turning_post(operations, controller="fanuc_t", max_rpm=3000):
    """Lathe program with diameter values, constant surface speed, threading and channel marks; decoded again and compared.

    ops: tool(number) speed(vc_m_min | rpm) coolant(on) rapid(to [x radius, z]) feed(to, f mm/rev) arc(to, center, cw, f) thread(to, lead) wait(mark, channels) end
    """
    require(controller in ("fanuc_t", "siemens_t"), "Lathe controller")
    F = controller == "fanuc_t"
    mx = number(max_rpm, "speed limit", 1, 2e4)
    L = [f"G50 S{mx:g}" if F else f"LIMS={mx:g}", "G21 G18 G40 G99" if F else "G71 G18 G40 DIAMON"]
    ev = [("limit", mx)]
    pos = None
    run = False
    ended = False
    x2 = lambda p: f"X{2 * p[0]:.3f} Z{p[1]:.3f}"
    for o in operations:
        k = o["op"]
        require(not ended, "Operation after the end")
        if k == "tool":
            n = integer(o["number"], "tool", 1, 99)
            L.append(f"T{n:02d}{n:02d}" if F else f"T{n} D1")
            ev.append(("tool", n))
            run = False
        elif k == "speed":
            if "vc_m_min" in o:
                v = number(o["vc_m_min"], "cutting speed", 0.1, 5000)
                L.append(f"G96 S{v:g} M4")
                ev.append(("css", v))
            else:
                v = number(o["rpm"], "rpm", 1, mx)
                L.append(f"G97 S{v:g} M4")
                ev.append(("rpm", v))
            run = True
            mode = "css" if "vc_m_min" in o else "rpm"
        elif k == "coolant":
            L.append("M8" if o["on"] else "M9")
            ev.append(("coolant", bool(o["on"])))
        elif k in ("rapid", "feed", "arc", "thread"):
            to = vector(o["to"], 2, "position", -1e4, 1e4)
            require(to[0] >= 0 or k == "feed", "Negative radius")
            if k != "rapid":
                require(run and pos is not None, "Cut without spindle or start point")
            if k == "rapid":
                L.append("G0 " + x2(to))
                ev.append(("rapid", *to))
            elif k == "feed":
                f = number(o["f"], "feed", 0.001, 20)
                L.append(f"G1 {x2(to)} F{f:.4f}")
                ev.append(("feed", *to, f))
            elif k == "arc":
                c = vector(o["center"], 2, "centre", -1e4, 1e4)
                a, b = math.dist(pos, c), math.dist(to, c)
                require(a > 1e-3 and abs(a - b) <= 0.002, "Arc radii differ")
                f = number(o["f"], "feed", 0.001, 20)
                L.append(f"{'G2' if o['cw'] else 'G3'} {x2(to)} I{c[0] - pos[0]:.4f} K{c[1] - pos[1]:.4f} F{f:.4f}")
                ev.append(("arc", *to, *c, bool(o["cw"]), f))
            else:
                require(mode == "rpm", "Threading needs a constant spindle speed")
                p = number(o["lead"], "lead", 0.01, 50)
                L.append((f"G32 {x2(to)} F{p:.4f}" if F else f"G33 {x2(to)} K{p:.4f}"))
                ev.append(("thread", *to, p))
            pos = to
        elif k == "wait":
            m = integer(o["mark"], "mark", 100, 199)
            c = "".join(str(q) for q in o["channels"])
            require(set(c) <= set("123") and len(c) > 1, "Channels")
            L.append(f"M{m} P{c}" if F else f"WAITM({m},{','.join(c)})")
            ev.append(("wait", m, c))
        elif k == "end":
            L += ["M9", "M5", "M30"]
            if next((e[1] for e in ev[::-1] if e[0] == "coolant"), False):
                ev.append(("coolant", False))
            ev.append(("end",))
            ended = True
        else:
            raise InputError(f"Unsupported operation {k}")
    require(ended, "Program needs an end")
    text = "\n".join(L) + "\n"
    back = decode_turning(text, controller)
    bad = []
    for i, (a, b) in enumerate(zip(ev, back)):
        if len(a) != len(b) or any(
            (abs(p - q) > 0.0011 if type(p) in (int, float) and type(q) in (int, float) else p != q)
            for p, q in zip(a, b)
        ):
            bad.append({"index": i, "expected": a, "decoded": b})
    if len(ev) != len(back):
        bad.append({"expected_count": len(ev), "decoded_count": len(back)})
    return {
        "program": text if not bad else None,
        "trace_matches": not bad,
        "differences": bad[:20],
        "controller": controller,
        "qualified_for_machine": False,
        "scope": "agrees with the decoder in this software; the controller has not confirmed it",
    }


def decode_turning(program, controller):
    """Reads lathe text only; diameters back to radii."""
    import re

    F = controller == "fanuc_t"
    E = []
    x = z = 0.0
    mot = None
    f = 0.0
    cool = False
    for l in program.splitlines():
        l = l.strip()
        if not l:
            continue
        m = re.fullmatch(r"WAITM\((\d+),([\d,]+)\)", l)
        if m:
            E.append(("wait", int(m[1]), m[2].replace(",", "")))
            continue
        if l.startswith("LIMS="):
            E.append(("limit", float(l[5:])))
            continue
        l = l.replace("DIAMON", "").strip()
        W = re.findall(r"([A-Z])([+-]?\d*\.?\d+)", l)
        require("".join(a + b for a, b in W) == l.replace(" ", ""), f"Unreadable block: {l}")
        g = [float(b) for a, b in W if a == "G"]
        w = {a: float(b) for a, b in W if a not in "GM"}
        M = [int(b) for a, b in W if a == "M"]
        require(
            set(g) <= {0, 1, 2, 3, 18, 21, 32, 33, 40, 50, 71, 96, 97, 99}
            and set(M) <= {4, 5, 8, 9, 30} | set(range(100, 200)),
            f"Unknown code: {l}",
        )
        if 50 in g:
            E.append(("limit", w["S"]))
            continue
        if "T" in w:
            t = int(w["T"])
            E.append(("tool", t // 100 if F else t))
            continue
        if 96 in g or 97 in g:
            E.append(("css" if 96 in g else "rpm", w["S"]))
            continue
        for q in M:
            if q in (8, 9):
                if (q == 8) != cool:
                    E.append(("coolant", q == 8))
                cool = q == 8
            if q >= 100:
                E.append(("wait", q, str(int(w["P"]))))
            if q == 30:
                E.append(("end",))
        for q in g:
            if q in (0, 1, 2, 3, 32, 33):
                mot = q
        if "X" in w or "Z" in w:
            n = (w.get("X", 2 * x) / 2, w.get("Z", z))
            f = w.get("F", f)
            E.append(
                ("rapid", *n)
                if mot == 0
                else ("feed", *n, f)
                if mot == 1
                else ("thread", *n, w["F"] if mot == 32 else w["K"])
                if mot in (32, 33)
                else ("arc", *n, x + w["I"], z + w["K"], mot == 2, f)
            )
            x, z = n
    return E
