"""Frame members from a section library: copes, mitres, weld sizes, cut list and stock bars."""

from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import json, math
import numpy as np
from .core import require, number, integer, vector, InputError


@lru_cache(1)
def _lib():
    return json.loads((Path(__file__).parent / "data" / "sections.json").read_text())["sections"]


def section_search(family=None, min_modulus_mm3=0, min_area_mm2=0, max_height_mm=None, limit=20):
    """Lightest library sections that meet the wanted properties."""
    q = [
        {"name": k, **v}
        for k, v in _lib().items()
        if (family is None or v["family"] == family)
        and v.get("Wy", 0) >= min_modulus_mm3
        and v["A"] >= min_area_mm2
        and (max_height_mm is None or v.get("h", v.get("d", 0)) <= max_height_mm)
    ]
    q.sort(key=lambda r: r["kg_m"])
    return {
        "sections": q[: integer(limit, "limit", 1, 500)],
        "found": len(q),
        "library_size": len(_lib()),
        "families": sorted({v["family"] for v in _lib().values()}),
    }


def _outline(name):
    """Section faces (list of closed polygons / circles) centred on the box middle, y horizontal, z vertical"""
    s = _lib().get(name.upper().replace(" ", ""))
    require(s is not None, f"Section {name} is not in the library")
    k = s["shape"]
    g = lambda *n: next(s[q] for q in n if q in s)
    if k in ("I", "C", "U"):
        h, b, w, f = s["h"], s["b"], s["tw"], s["tf"]
        P = (
            [
                (-b / 2, -h / 2),
                (b / 2, -h / 2),
                (b / 2, -h / 2 + f),
                (w / 2, -h / 2 + f),
                (w / 2, h / 2 - f),
                (b / 2, h / 2 - f),
                (b / 2, h / 2),
                (-b / 2, h / 2),
                (-b / 2, h / 2 - f),
                (-w / 2, h / 2 - f),
                (-w / 2, -h / 2 + f),
                (-b / 2, -h / 2 + f),
            ]
            if k == "I"
            else [
                (-b / 2, -h / 2),
                (b / 2, -h / 2),
                (b / 2, -h / 2 + f),
                (-b / 2 + w, -h / 2 + f),
                (-b / 2 + w, h / 2 - f),
                (b / 2, h / 2 - f),
                (b / 2, h / 2),
                (-b / 2, h / 2),
            ]
        )
        return s, [("poly", P)], h, b
    if k == "BOX":
        h, b, t = s["h"], s["b"], g("tf", "t", "tw")
        return (
            s,
            [
                ("poly", [(-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, h / 2), (-b / 2, h / 2)]),
                (
                    "hole",
                    [
                        (-b / 2 + t, -h / 2 + t),
                        (b / 2 - t, -h / 2 + t),
                        (b / 2 - t, h / 2 - t),
                        (-b / 2 + t, h / 2 - t),
                    ],
                ),
            ],
            h,
            b,
        )
    if k == "PIPE":
        d, t = g("d", "h"), g("t", "tf", "tw")
        return s, [("circle", d / 2), ("holec", d / 2 - t)], d, d
    if k == "L":
        a, b, t = g("h", "a"), s["b"], g("t", "tw", "tf")
        return (
            s,
            [
                (
                    "poly",
                    [
                        (-b / 2, -a / 2),
                        (b / 2, -a / 2),
                        (b / 2, -a / 2 + t),
                        (-b / 2 + t, -a / 2 + t),
                        (-b / 2 + t, a / 2),
                        (-b / 2, a / 2),
                    ],
                )
            ],
            a,
            b,
        )
    raise InputError(f"Section shape {k} cannot be modelled")


def _solid(name, p, q, up, solid=False, grow=0):
    import cadquery as cq

    s, F, h, b = _outline(name)
    d = q - p
    L = float(np.linalg.norm(d))
    pl = cq.Plane(
        origin=tuple(map(float, p)), xDir=tuple(map(float, np.cross(up, d / L))), normal=tuple(map(float, d / L))
    )
    W = lambda f: (
        (cq.Workplane(pl).circle(f[1] + grow) if "c" in f[0] else cq.Workplane(pl).polyline(f[1]).close())
        .extrude(L)
        .val()
    )
    if solid:
        return (
            (
                cq.Workplane(pl).circle(F[0][1] + grow)
                if F[0][0] == "circle"
                else cq.Workplane(pl).rect(b + 2 * grow, h + 2 * grow)
            )
            .extrude(L)
            .val()
        )
    r = W(F[0])
    return r.cut(W(F[1])) if len(F) > 1 else r


def detail_frame(nodes, members, joints=(), gap_mm=2, density_kg_m3=7850):
    """Trim members at joints. joint: node, kind mitre|cope|butt, main (kept), members (cut)."""
    import cadquery as cq

    N = {q["id"]: np.array(vector(q["at"], 3, "node", -1e6, 1e6)) for q in nodes}
    M = {}
    gap = number(gap_mm, "gap", 0, 50)
    far = 2 * max(float(np.linalg.norm(a - b)) for a in N.values() for b in N.values()) + 1000
    for m in members:
        a, b = N[m["a"]], N[m["b"]]
        d = b - a
        L = np.linalg.norm(d)
        require(L > 1e-3 and m["id"] not in M, "Member")
        d = d / L
        u = (
            np.array(vector(m["up"], 3, "up", -1, 1))
            if m.get("up")
            else (np.array([0, 0, 1.0]) if abs(d[2]) < 0.99 else np.array([1.0, 0, 0]))
        )
        u -= d * (u @ d)
        u /= np.linalg.norm(u)
        s, _, h, b_ = _outline(m["section"])
        M[m["id"]] = {
            "m": m,
            "a": a,
            "b": b,
            "d": d,
            "up": u,
            "h": h,
            "w": b_,
            "s": s,
            "ext": [0, 0],
            "cuts": [],
            "end": {},
        }
    for j in joints:
        n = j["node"]
        require(j["kind"] in ("mitre", "cope", "butt"), "Joint kind")
        cut = j["members"]
        side = lambda k: 0 if M[k]["m"]["a"] == n else 1
        for k in cut:
            require(k in M and n in (M[k]["m"]["a"], M[k]["m"]["b"]), f"Member {k} does not end at node {n}")
        if j["kind"] != "mitre":
            g = M.get(j.get("main"))
            require(g is not None, "Main member needed")
            x = float(np.clip((N[n] - g["a"]) @ g["d"], 0, np.linalg.norm(g["b"] - g["a"])))
            require(
                np.linalg.norm(g["a"] + x * g["d"] - N[n]) <= g["h"] + g["w"], f"Main member does not pass node {n}"
            )
        if j["kind"] == "mitre":
            require(
                len(cut) == 2 and M[cut[0]]["m"]["section"] == M[cut[1]]["m"]["section"],
                "A mitre joins two members of the same section",
            )
            v = [M[k]["d"] * (1 if side(k) == 0 else -1) for k in cut]
            nrm = v[0] - v[1]
            require(np.linalg.norm(nrm) > 1e-6 and np.linalg.norm(np.cross(*v)) > 1e-6, "Members are in line")
            nrm /= np.linalg.norm(nrm)
            for k, w, sg in ((cut[0], v[0], 1), (cut[1], v[1], -1)):
                e = max(M[k]["h"], M[k]["w"]) * (1 + 1 / max(abs(float(w @ nrm)), 0.05))
                M[k]["ext"][side(k)] = max(M[k]["ext"][side(k)], e)
                M[k]["cuts"].append(("plane", N[n], sg * nrm))
                M[k]["end"][side(k)] = {
                    "cut": "mitre",
                    "angle_deg": 90 - math.degrees(math.asin(min(1, abs(float(w @ nrm))))),
                }
        else:
            main = M[j["main"]]
            for k in cut:
                M[k]["cuts"].append((j["kind"], j["main"], N[n], side(k)))
                M[k]["end"][side(k)] = {
                    "cut": j["kind"],
                    "against": j["main"],
                    "angle_deg": 90 - math.degrees(math.acos(min(1, abs(float(M[k]["d"] @ main["d"]))))),
                }
    S = {
        k: _solid(q["m"]["section"], q["a"] - q["d"] * q["ext"][0], q["b"] + q["d"] * q["ext"][1], q["up"])
        for k, q in M.items()
    }
    out = {}
    for k, q in M.items():
        s = S[k]
        for c in q["cuts"]:
            if c[0] == "plane":
                pl = cq.Plane(origin=tuple(map(float, c[1])), normal=tuple(map(float, -c[2])))
                s = s.cut(cq.Workplane(pl).rect(far, far).extrude(far).val())
            elif c[0] == "cope":
                g = M[c[1]]
                main = _solid(g["m"]["section"], g["a"] - g["d"] * 200, g["b"] + g["d"] * 200, g["up"])
                cl = main
                if gap:
                    # clearance: moved copies of the main member along its cross directions
                    x = np.cross(g["up"], g["d"])
                    for v in (x, -x, g["up"], -g["up"]):
                        cl = cl.fuse(main.moved(cq.Location(cq.Vector(*map(float, v * gap)))))
                s = s.cut(cl)
            else:
                g = M[c[1]]
                s = s.cut(_solid(g["m"]["section"], g["a"] - g["d"] * 200, g["b"] + g["d"] * 200, g["up"], True, gap))
        P = s.Solids()
        require(P, f"Member {k} is cut away")
        (q["a"] + q["b"]) / 2
        s = max(P, key=lambda z: z.Volume())
        out[k] = s
    rows = []
    for k, q in M.items():
        s = out[k]
        x = np.array([[v.X, v.Y, v.Z] for v in s.Vertices()]) @ q["d"]
        L = float(np.ptp(x))
        rows.append(
            {
                "id": k,
                "section": q["m"]["section"],
                "grade": q["m"].get("grade"),
                "cut_length_mm": L,
                "start": q["end"].get(0, {"cut": "square", "angle_deg": 0}),
                "end": q["end"].get(1, {"cut": "square", "angle_deg": 0}),
                "mass_kg": s.Volume() * 1e-9 * density_kg_m3,
                "library_mass_kg": L / 1000 * q["s"]["kg_m"],
            }
        )
    clash = []
    ids = list(out)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            v = out[a].intersect(out[b]).Volume()
            if v > 1e-3:
                clash.append({"members": [a, b], "volume_mm3": v})
    return {
        "members": rows,
        "clashes": clash,
        "total_mass_kg": sum(r["mass_kg"] for r in rows),
        "step_ready": not clash,
        "scope": "root fillets are left out of the model; library mass includes them",
    }


def cut_stock(pieces, bar_length_mm, kerf_mm=3, end_trim_mm=0, exact_limit=14):
    """Bars per section: exact search for small sets, otherwise best-fit decreasing with its lower bound."""
    B = number(bar_length_mm, "bar length", 1, 1e6) - 2 * number(end_trim_mm, "trim", 0, 1e4)
    k = number(kerf_mm, "kerf", 0, 50)
    G = {}
    out = {}
    for p in pieces:
        for i in range(integer(p.get("quantity", 1), "quantity", 1, 10000)):
            G.setdefault((p["section"], p.get("grade")), []).append(
                (
                    number(p["cut_length_mm"], "length", 0.1, 1e6) + k,
                    f"{p['id']}" if p.get("quantity", 1) == 1 else f"{p['id']}#{i + 1}",
                )
            )
    for g, P in G.items():
        P.sort(reverse=True)
        cap = B + k
        require(P[0][0] <= cap + 1e-9, f"{P[0][1]} is longer than a bar")
        low = math.ceil(sum(l for l, _ in P) / cap - 1e-9)
        bins = []
        for l, i in P:
            f = [b for b in bins if b[0] + l <= cap + 1e-9]
            if f:
                b = max(f, key=lambda b: b[0])
                b[0] += l
                b[1].append((l, i))
            else:
                bins.append([l, [(l, i)]])
        best = [list(b[1]) for b in bins]
        if len(P) <= exact_limit and len(best) > low:

            def go(i, cur, use):
                nonlocal best
                if len(cur) >= len(best):
                    return
                if i == len(P):
                    best = [list(c) for c in cur]
                    return
                seen = set()
                for j in range(len(cur)):
                    if use[j] + P[i][0] <= cap + 1e-9 and round(use[j], 6) not in seen:
                        seen.add(round(use[j], 6))
                        cur[j].append(P[i])
                        use[j] += P[i][0]
                        go(i + 1, cur, use)
                        cur[j].pop()
                        use[j] -= P[i][0]
                go(i + 1, cur + [[P[i]]], use + [P[i][0]])

            go(0, [], [])
        out[f"{g[0]}|{g[1]}"] = {
            "bars": [
                {
                    "pieces": [i for _, i in b],
                    "used_mm": sum(l for l, _ in b) - k,
                    "offcut_mm": B - (sum(l for l, _ in b) - k),
                }
                for b in best
            ],
            "bar_count": len(best),
            "lower_bound": low,
            "optimal": len(best) == low or len(P) <= exact_limit,
        }
    return {"groups": out}


def weld_size(
    length_mm,
    force_N,
    yield_or_ultimate_MPa,
    connected_thickness_mm,
    correlation=0.9,
    partial_factor=1.25,
    sides=2,
    electrode_MPa=None,
    method="EN1993",
):
    """Fillet weld leg for one straight weld group in combined loading; force = [along, across in plane, normal to plate]."""
    L = number(length_mm, "length", 1, 1e5)
    P, V, N = vector(force_N, 3, "force", -1e9, 1e9)
    fu = number(yield_or_ultimate_MPa, "strength", 50, 2000)
    t = number(connected_thickness_mm, "thickness", 0.5, 500)
    n = integer(sides, "sides", 1, 2)
    require(method in ("EN1993", "AISC360"), "Method")
    if method == "EN1993":

        def use(a):
            Le = L - 2 * a
            if Le < max(30, 6 * a):
                return math.inf
            A = n * a * Le
            tl = P / A
            s = (N / math.sqrt(2) + V / math.sqrt(2)) / A
            ta = (N / math.sqrt(2) - V / math.sqrt(2)) / A
            s2 = (abs(N) + abs(V)) / math.sqrt(2) / A
            return max(
                math.sqrt(max(s * s + 3 * (ta * ta + tl * tl), s2 * s2 + 3 * tl * tl))
                / (fu / (correlation * partial_factor)),
                abs(s2) / (0.9 * fu / partial_factor),
            )

        lo = max(3.0, 0)
        a = next((x / 2 for x in range(int(2 * lo), 80) if use(x / 2) <= 1), None)
        return {
            "method": "EN 1993-1-8 directional method (4.5.3.2)",
            "throat_mm": a,
            "leg_mm": None if a is None else a * math.sqrt(2),
            "utilisation": None if a is None else use(a),
            "practical": a is not None and a <= 0.7 * t,
            "advice": None if a is not None and a <= 0.7 * t else "use a butt weld or a longer weld",
        }
    fe = number(electrode_MPa, "electrode strength", 300, 900)
    R = math.sqrt(P * P + V * V + N * N)
    mn = 3 if t <= 6 else 5 if t <= 13 else 6 if t <= 19 else 8
    D = max(mn, math.ceil(R / (0.75 * 0.6 * fe * 0.7071 * L * n) * 2) / 2)
    mx = t if t < 6 else t - 2
    return {
        "method": "AISC 360 J2.4 without the directional increase",
        "leg_mm": D,
        "minimum_leg_mm": mn,
        "maximum_leg_mm": mx,
        "utilisation": R / (0.75 * 0.6 * fe * 0.7071 * D * L * n),
        "practical": D <= mx and L >= 4 * D,
        "advice": None if D <= mx else "use a groove weld or a longer weld",
    }
