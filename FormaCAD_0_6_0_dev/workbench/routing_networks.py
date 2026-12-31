"""Pipe networks with free directions and branches, and electrical harness engineering."""

from __future__ import annotations
import heapq, itertools, math
import numpy as np
from .core import require, number, vector
from .motion_depth import segment_box_distance


def _bend_points(P, R):
    """polyline -> list of ('line',a,b) and ('arc',c,u,v,angle) with radius R; None if a leg is too short"""
    cut = [0.0] * len(P)
    ang = [0.0] * len(P)
    for i in range(1, len(P) - 1):
        u = (P[i] - P[i - 1]) / np.linalg.norm(P[i] - P[i - 1])
        v = (P[i + 1] - P[i]) / np.linalg.norm(P[i + 1] - P[i])
        a = math.acos(max(-1, min(1, float(u @ v))))
        ang[i] = a
        if a > math.radians(150):
            return None
        cut[i] = R * math.tan(a / 2)
    if any(np.linalg.norm(P[i + 1] - P[i]) < cut[i] + cut[i + 1] - 1e-9 for i in range(len(P) - 1)):
        return None
    out = []
    cur = P[0]
    for i in range(1, len(P)):
        d = (P[i] - P[i - 1]) / np.linalg.norm(P[i] - P[i - 1])
        e = P[i] - cut[i] * d
        if np.linalg.norm(e - cur) > 1e-9:
            out.append(("line", cur, e))
        cur = e
        if i < len(P) - 1 and ang[i] > 1e-7:
            v = (P[i + 1] - P[i]) / np.linalg.norm(P[i + 1] - P[i])
            n = v - d * (d @ v)
            n /= np.linalg.norm(n)
            out.append(("arc", e + R * n, -n, d, ang[i], R))
            cur = P[i] + cut[i] * v
    return out


def _clear(parts, boxes, need):
    """smallest distance to boxes minus need, with a safe bound on arcs"""
    best = math.inf
    for q in parts:
        if q[0] == "line":
            best = min([best] + [segment_box_distance(q[1], q[2], lo, hi) for lo, hi in boxes])
        else:
            _, c, u, d, a, R = q
            n = max(2, math.ceil(a / math.radians(5)))
            t = np.linspace(0, a, n + 1)
            p = c + R * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * d)
            sag = R * (1 - math.cos(a / n / 2))
            best = min(
                [best] + [segment_box_distance(x, y, lo, hi) - sag for x, y in zip(p, p[1:]) for lo, hi in boxes]
            )
    return best - need


def _astar(start, goals, boxes, need, lo, hi, h):
    """26-neighbour search on a grid anchored at the start; goals: list of points"""
    lambda p: tuple(int(round(v)) for v in (p - start) / h)
    G = [np.array(g) for g in goals]
    heap = [(0, 0, (0, 0, 0), None)]
    seen = {}
    n = itertools.count()
    near = lambda p: min(range(len(G)), key=lambda i: np.linalg.norm(p - G[i]))

    def free(p, q):
        return all(segment_box_distance(p, q, a, b) >= need for a, b in boxes)

    heap = [(0.0, next(n), 0.0, (0, 0, 0), None)]
    pop = 0
    while heap:
        _, _, g, k, par = heapq.heappop(heap)
        if k in seen:
            continue
        seen[k] = par
        p = start + h * np.array(k)
        pop += 1
        require(pop < 60000, "Search limit reached; use a larger grid step")
        j = near(p)
        if np.linalg.norm(p - G[j]) <= h * 1.8 and free(p, G[j]):
            path = [G[j]]
            while k is not None:
                path.append(start + h * np.array(k))
                k = seen[k]
            return path[::-1], j
        for d in itertools.product((-1, 0, 1), repeat=3):
            if d == (0, 0, 0):
                continue
            m = tuple(a + b for a, b in zip(k, d))
            q = start + h * np.array(m)
            if m in seen or np.any(q < lo) or np.any(q > hi):
                continue
            if free(p, q):
                c = g + h * math.sqrt(sum(map(abs, d)))
                heapq.heappush(heap, (c + min(np.linalg.norm(q - x) for x in G), next(n), c, m, k))
    return None, None


def _shorten(P, boxes, need, R, rng, tail=()):
    P = [np.array(p) for p in P]
    ok = lambda q: (b := _bend_points(q + list(tail), R)) is not None and _clear(b, boxes, need) >= 0
    i = 0
    # longest visible skips first
    best = None
    Q = [P[0]]
    while i < len(P) - 1:
        for j in range(len(P) - 1, i, -1):
            if all(segment_box_distance(P[i], P[j], a, b) >= need for a, b in boxes):
                break
        Q.append(P[j])
        i = j
    cand = [Q, P]
    for q in cand:
        if ok(q):
            best = q
            break
    if best is None:
        # spread corners: take every k-th point
        for k in range(2, len(P)):
            q = [P[0], *P[k:-1:k], P[-1]]
            if ok(q):
                best = q
                break
    if best is None:
        return None
    L = lambda q: sum(np.linalg.norm(b - a) for a, b in zip(q, q[1:]))
    for _ in range(250):
        if len(best) < 3:
            break
        q = [p.copy() for p in best]
        i = int(rng.integers(1, len(q) - 1))
        if rng.random() < 0.25:
            q.pop(i)
        else:
            q[i] = q[i] + (((q[i - 1] + q[i + 1]) / 2 - q[i]) * rng.random() + rng.normal(0, R * 0.2, 3))
        if L(q) < L(best) - 1e-9 and ok(q):
            best = q
    return best


def pipe_network(
    source,
    terminals,
    outer_diameter_mm,
    wall_mm,
    bend_radius_mm,
    obstacles,
    clearance_mm,
    bounds,
    grid_mm,
    fittings=None,
    design=None,
    fluid=None,
    seed=0,
):
    """Route a branched network, pick fittings, and check pressure thickness and pressure loss."""
    D = number(outer_diameter_mm, "outer diameter", 0.5, 5000)
    t = number(wall_mm, "wall", 0.01, D / 2 * 0.99)
    R = number(bend_radius_mm, "bend radius", D / 2, 1e5)
    need = D / 2 + number(clearance_mm, "clearance", 0, 1e4)
    h = number(grid_mm, "grid step", 0.1, 1e5)
    lo, hi = (np.array(vector(b, 3, "bounds", -1e6, 1e6)) for b in bounds)
    boxes = [
        (np.array(vector(o[0], 3, "obstacle", -1e6, 1e6)), np.array(vector(o[1], 3, "obstacle", -1e6, 1e6)))
        for o in obstacles
    ]
    rng = np.random.default_rng(seed)
    S = np.array(vector(source, 3, "source", -1e6, 1e6))
    T = {
        q["id"]: (np.array(vector(q["at"], 3, "terminal", -1e6, 1e6)), number(q.get("flow_m3_h", 0), "flow", 0, 1e6))
        for q in terminals
    }
    require(T, "Terminal needed")
    runs = []
    nodes = [("source", S)]
    left = dict(T)
    n = 0
    for k, (p, _) in T.items():
        require(all(segment_box_distance(p, p, a, b) >= need for a, b in boxes), f"{k} is too close to an obstacle")
    while left:
        # tee positions: free points along straight parts, far enough from bends and other tees
        spots = [(None, x) for _, x in nodes] if not runs else []
        for i, r in enumerate(runs):
            for q in r["parts"]:
                if q[0] == "line":
                    m = np.linalg.norm(q[2] - q[1])
                    u = (q[2] - q[1]) / m
                    spots += [((i,), q[1] + s * u) for s in np.arange(1.5 * D, m - 1.5 * D + 1e-9, max(h / 2, D / 2))]
        require(spots, "No room for a branch fitting")
        k = min(left, key=lambda k: min(np.linalg.norm(left[k][0] - x) for _, x in spots))
        p = left.pop(k)[0]
        order = sorted(spots, key=lambda s: np.linalg.norm(s[1] - p))
        path = None
        for own, x in order[:12]:
            tail = ()
            goal = x
            if own is not None:
                # leave a tee at right angles with a straight stub
                r = runs[own[0]]
                d = next(
                    (
                        (b[2] - b[1]) / np.linalg.norm(b[2] - b[1])
                        for b in r["parts"]
                        if b[0] == "line" and segment_box_distance(b[1], b[2], np.minimum(x, x), x) < 1e-6
                    ),
                    None,
                )
                if d is None:
                    continue
                w = (p - x) - d * ((p - x) @ d)
                w = w / np.linalg.norm(w) if np.linalg.norm(w) > 1e-9 else np.linalg.svd(d[None])[2][1]
                stub = x + w * (1.5 * D + 1.2 * R)
                turn = np.linalg.norm(p - stub) > 1e-6
                if not all(segment_box_distance(x, stub, a, b) >= need for a, b in boxes) or not turn:
                    continue
                goal, tail = stub, (x,)
            q, _ = _astar(p, [goal], boxes, need, lo, hi, h)
            if q is None:
                continue
            s = _shorten(q, boxes, need, R, rng, tail)
            if s is None:
                continue
            s = s + list(tail)
            path = s
            break
        if path is None:
            return {"status": "no_route", "terminal": k, "runs": runs}
        runs.append(
            {
                "id": f"run{n}",
                "terminal": k,
                "to": "source" if own is None else runs[own[0]]["id"],
                "joins_at": path[-1],
                "points": path,
                "parts": _bend_points(path, R),
            }
        )
        n += 1
    # flows: every run carries its own terminal and everything that joins it
    child = {r["id"]: [q for q in runs if q["to"] == r["id"]] for r in runs}
    out = []
    bom = {}
    di = D - 2 * t

    def add(kind, q=1, **k):
        key = (kind, *sorted(k.items()))
        bom[key] = bom.get(key, 0) + q

    straight = 0.0

    def arclen(q):
        return np.linalg.norm(q[2] - q[1]) if q[0] == "line" else q[4] * q[5]

    for r in runs:
        gap = _clear(r["parts"], boxes, D / 2)
        np.array(r["points"])
        for q in r["parts"]:
            if q[0] == "arc":
                add("bend", angle_deg=round(math.degrees(q[4]), 2), radius_mm=R)
            else:
                straight += np.linalg.norm(q[2] - q[1])
        if r["to"] != "source":
            add("tee", angle_deg=90, diameter_mm=D)
        out.append(
            {k: r[k] for k in ("id", "terminal", "to", "joins_at", "points")}
            | {
                "length_mm": sum(map(arclen, r["parts"])),
                "bends": sum(q[0] == "arc" for q in r["parts"]),
                "obstacle_clearance_mm": None if gap == math.inf else gap,
            }
        )
    issues = []
    if fittings is not None:
        for kind, *a in list(bom):
            a = dict(a)
            ok = [
                f
                for f in fittings
                if f["kind"] == kind
                and abs(f.get("diameter_mm", D) - D) < 1e-6
                and (
                    kind != "bend"
                    or (
                        abs(f["radius_mm"] - R) < 1e-6
                        and f.get("min_angle_deg", 0) <= a["angle_deg"] <= f.get("max_angle_deg", 180)
                    )
                )
            ]
            if not ok:
                issues.append(f"no catalogue {kind} for {a}")
    res = {
        "status": "routed",
        "runs": out,
        "straight_length_mm": straight,
        "fittings": [{"kind": k[0], **dict(k[1:]), "quantity": v} for k, v in bom.items()],
    }
    if design:
        P = number(design["pressure_MPa"], "pressure", 0, 1000)
        s = number(design["allowable_MPa"], "allowable stress", 0.1, 5000)
        E = number(design.get("joint_factor", 1), "joint factor", 0.1, 1)
        Y = number(design.get("y", 0.4), "Y", 0, 1)
        c = number(design.get("corrosion_mm", 0), "corrosion", 0, 50)
        mt = number(design.get("mill_tolerance", 0.125), "mill tolerance", 0, 0.5)
        tr = (P * D / (2 * (s * E + P * Y)) + c) / (1 - mt)
        ib = (4 * R / D - 1) / (4 * R / D - 2)
        tb = (P * D / (2 * (s * E / ib + P * Y)) + c) / (1 - mt)
        res["pressure_check"] = {
            "formula": "straight pipe and intrados of bends, ASME B31.3 304.1.2 / 304.2.1 form",
            "required_straight_mm": tr,
            "required_bend_mm": tb,
            "wall_mm": t,
            "passes": t >= max(tr, tb),
            "branch_reinforcement": "not checked" if any(r["to"] != "source" for r in runs) else "no branch",
        }
        if t < max(tr, tb):
            issues.append("wall is too thin")
    if fluid:
        rho, mu = (
            number(fluid["density_kg_m3"], "density", 0.01, 3e4),
            number(fluid["viscosity_Pa_s"], "viscosity", 1e-7, 1e3),
        )
        eps = number(fluid.get("roughness_mm", 0.045), "roughness", 0, 10)
        Kb, Kt = fluid.get("k_bend", 0.3), fluid.get("k_tee", 1.0)
        A = math.pi * (di / 1000) ** 2 / 4

        def dp(Q, L, K):
            v = Q / 3600 / A
            Re = rho * v * di / 1000 / mu
            if v == 0:
                return 0.0
            if Re < 2300:
                f = 64 / Re
            else:
                f = 0.02
                for _ in range(60):
                    f = 1 / (-2 * math.log10(eps / di / 3.7 + 2.51 / (Re * math.sqrt(f)))) ** 2
            return (f * L / di + K) * rho * v * v / 2

        def position(r, x):
            c = 0
            best = (1e9, 0)
            for q in r["parts"][::-1]:
                if q[0] == "line":
                    m = np.linalg.norm(q[2] - q[1])
                    u = (q[1] - q[2]) / m
                    s = float(np.clip((x - q[2]) @ u, 0, m))
                    d = np.linalg.norm(q[2] + s * u - x)
                    if d < best[0]:
                        best = (d, c + s)
                c += arclen(q)
            return best[1]

        total = lambda r: T[r["terminal"]][1] + sum(total(q) for q in child[r["id"]])
        by = {r["id"]: r for r in runs}

        def pressure(r, upto):
            """loss from the source to distance `upto` along r (measured from its joint)"""
            base = (
                0.0
                if r["to"] == "source"
                else pressure(by[r["to"]], position(by[r["to"]], r["joins_at"])) + dp(total(r), 0, Kt)
            )
            js = sorted((position(r, q["joins_at"]), total(q)) for q in child[r["id"]])
            x = 0
            Q = total(r)
            s = 0
            for a, f in js + [(math.inf, 0)]:
                e = min(a, upto)
                s += dp(Q, max(e - x, 0), 0)
                x = e
                if a >= upto:
                    break
                Q -= f
            nb = sum(q[0] == "arc" for q in r["parts"])
            return base + s + dp(total(r), 0, Kb * nb if upto >= sum(map(arclen, r["parts"])) - 1e-6 else 0)

        res["pressure_loss_Pa"] = {r["terminal"]: pressure(r, sum(map(arclen, r["parts"]))) for r in runs}
        res["velocity_m_s"] = {r["id"]: total(r) / 3600 / A for r in runs}
    return {
        **res,
        "issues": issues,
        "scope": "box obstacles; support spans, thermal expansion and branch reinforcement need a pipe stress check",
    }


def harness(nodes, branches, connectors, wires, limits, wire_types):
    """Electrical harness: netlist check, routing on the branch tree, currents, voltage drop, bundle size and flat layout."""
    N = {q["id"]: np.array(vector(q["at"], 3, "node", -1e6, 1e6)) for q in nodes}
    E = {}
    adj = {k: [] for k in N}
    issues = []
    pins = {}
    for b in branches:
        L = number(b.get("length_mm") or float(np.linalg.norm(N[b["a"]] - N[b["b"]])), "branch length", 0.1, 1e6)
        require(L >= np.linalg.norm(N[b["a"]] - N[b["b"]]) - 1e-6, f"{b['id']}: shorter than the straight distance")
        E[b["id"]] = {**b, "length_mm": L}
        adj[b["a"]].append((b["b"], b["id"]))
        adj[b["b"]].append((b["a"], b["id"]))
    for c in connectors:
        require(c["node"] in N, "Connector node missing")
        for p in c["pins"]:
            pins[c["id"], str(p["id"])] = {**p, "node": c["node"], "used": []}
    W = []
    for w in wires:
        ends = []
        for e in (w["from"], w["to"]):
            k = (e[0], str(e[1]))
            if k not in pins:
                issues.append({"wire": w["id"], "issue": f"pin {k[0]}.{k[1]} does not exist"})
                ends = []
                break
            ends.append(pins[k])
            pins[k]["used"].append(w["id"])
        if not ends:
            continue
        ty = wire_types.get(w["type"])
        if ty is None:
            issues.append({"wire": w["id"], "issue": "unknown wire type"})
            continue
        dist = {ends[0]["node"]: (0, None, None)}
        heap = [(0.0, ends[0]["node"])]
        while heap:
            d, k = heapq.heappop(heap)
            if d > dist[k][0]:
                continue
            for m, b in adj[k]:
                if d + E[b]["length_mm"] < dist.get(m, (1e18,))[0]:
                    dist[m] = (d + E[b]["length_mm"], k, b)
                    heapq.heappush(heap, (dist[m][0], m))
        if ends[1]["node"] not in dist:
            issues.append({"wire": w["id"], "issue": "no branch connects the ends"})
            continue
        path = []
        k = ends[1]["node"]
        while dist[k][1] is not None:
            path.append(dist[k][2])
            k = dist[k][1]
        for e in ends:
            a, b = e.get("wire_mm2", [0, 1e9])
            if not a <= ty["area_mm2"] <= b:
                issues.append({"wire": w["id"], "issue": "wire does not fit the terminal"})
            if w.get("current_A", 0) > e.get("max_A", 1e9):
                issues.append({"wire": w["id"], "issue": "pin current exceeded"})
        W.append(
            {
                **w,
                "path": path[::-1],
                "length_mm": dist[ends[1]["node"]][0] + 2 * limits.get("end_allowance_mm", 0),
                "ty": ty,
            }
        )
    for k, p in pins.items():
        nets = {w["net"] for w in W if w["id"] in p["used"]}
        if len(nets) > 1:
            issues.append({"pin": ".".join(k), "issue": f"short between nets {sorted(nets)}"})
        if p.get("required") and not p["used"]:
            issues.append({"pin": ".".join(k), "issue": "required pin is open"})
    # each net must be one connected group
    nets = {}
    for w in W:
        nets.setdefault(w["net"], []).append(((w["from"][0], str(w["from"][1])), (w["to"][0], str(w["to"][1]))))
    for n, e in nets.items():
        g = [set(q) for q in e]
        i = 0
        while i < len(g):
            j = next((j for j in range(i + 1, len(g)) if g[i] & g[j]), None)
            if j is None:
                i += 1
            else:
                g[i] |= g.pop(j)
                i = 0 if i else i
        if len(g) > 1:
            issues.append({"net": n, "issue": "net is split into separate groups"})
    der = limits["bundle_derating"]
    rows = []
    bun = {b: [w for w in W if b in w["path"]] for b in E}
    amb = number(limits["ambient_C"], "ambient", -80, 300)
    factor = lambda n: next(f for m, f in sorted(((int(k), v) for k, v in der.items()), reverse=True) if n >= m)
    require(1 in {int(k) for k in der}, "Derating table must start at one wire")
    for w in W:
        ty = w["ty"]
        n = max((sum(q.get("current_A", 0) > 0 for q in bun[b]) for b in w["path"]), default=1)
        tm = ty["max_C"]
        base = ty["ampacity_A"]
        ta = math.sqrt(max(0, (tm - amb) / (tm - ty["rated_ambient_C"])))
        cap = base * factor(max(n, 1)) * ta
        I = w.get("current_A", 0)
        r = ty["resistance_ohm_km"] / 1e6 * w["length_mm"] * (1 + 0.00393 * (tm - 20))
        dv = I * r * (2 if w.get("return_path") else 1)
        if I > cap:
            issues.append({"wire": w["id"], "issue": f"current {I:g} A above {cap:.1f} A"})
        if "max_drop_V" in w and dv > w["max_drop_V"]:
            issues.append({"wire": w["id"], "issue": f"voltage drop {dv:.3f} V"})
        rows.append(
            {
                "id": w["id"],
                "net": w["net"],
                "type": w["type"],
                "length_mm": w["length_mm"],
                "path": w["path"],
                "capacity_A": cap,
                "drop_V": dv,
            }
        )
    B = []
    for b, q in bun.items():
        d = [w["ty"]["outer_diameter_mm"] for w in q]
        dia = 0 if not d else d[0] if len(d) == 1 else 1.2 * math.sqrt(sum(x * x for x in d))
        rmin = limits.get("bend_factor", 5) * dia
        if "bend_radius_mm" in E[b] and E[b]["bend_radius_mm"] < rmin:
            issues.append({"branch": b, "issue": f"bend radius below {rmin:.1f} mm"})
        if "max_diameter_mm" in E[b] and dia > E[b]["max_diameter_mm"]:
            issues.append({"branch": b, "issue": "bundle does not fit"})
        B.append(
            {
                "id": b,
                "wires": len(q),
                "bundle_diameter_mm": dia,
                "minimum_bend_radius_mm": rmin,
                "length_mm": E[b]["length_mm"],
            }
        )
    flat = _flatten(N, E, adj) if len(E) == len(N) - 1 else None
    if flat is None:
        issues.append({"issue": "flat layout needs a harness without closed loops"})
    return {
        "ok": not issues,
        "issues": issues,
        "wires": rows,
        "branches": B,
        "flat_layout": flat,
        "scope": "ampacity uses the supplied wire data and derating table",
    }


def _flatten(N, E, adj):
    """Board layout with true lengths: every subtree gets its own angular sector, so branches never cross."""
    root = max(adj, key=lambda k: len(adj[k]))
    pos = {root: [0.0, 0.0]}
    size = {}

    def leaves(k, p):
        size[k] = max(1, sum(leaves(m, k) for m, _ in adj[k] if m != p))
        return size[k]

    leaves(root, None)
    todo = [(root, None, 0.0, 2 * math.pi)]
    while todo:
        k, p, a, w = todo.pop()
        ch = [(m, b) for m, b in adj[k] if m != p]
        tot = sum(size[m] for m, _ in ch)
        for m, b in ch:
            s = w * size[m] / tot
            c = a + s / 2
            L = E[b]["length_mm"]
            pos[m] = [pos[k][0] + L * math.cos(c), pos[k][1] + L * math.sin(c)]
            # child sector stays inside a half plane so that lines keep apart
            s2 = min(s, math.pi * 0.95)
            todo.append((m, k, c - s2 / 2, s2))
            a += s
    return {k: v for k, v in pos.items()} if len(pos) == len(N) else None
