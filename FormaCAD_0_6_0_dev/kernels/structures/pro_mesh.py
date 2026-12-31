"""Automatic meshing: slabs and walls with openings, framed edges and tapered members."""

from __future__ import annotations

import math

import numpy as np

from kernels.structures.engine import plain
from kernels.structures.pro_solver import ProModel
from kernels.structures.schema import ModelError, items, num, obj, require

TOL = 1e-5


class _Editor:
    """Working copy of a model that can split members and reuse nodes by position."""

    def __init__(self, model: dict) -> None:
        self.m = {
            **model,
            "nodes": [dict(n) for n in model["nodes"]],
            "members": [dict(e) for e in model.get("members", [])],
            "plates": list(model.get("plates", [])),
            "cases": [dict(c) for c in model["cases"]],
        }
        self.at = {self._key(n["xyz"]): n["id"] for n in self.m["nodes"]}
        self.pos = {n["id"]: np.array(n["xyz"], float) for n in self.m["nodes"]}
        self.count = 0
        self.fix_new = [False] * 6

    def _key(self, x: object) -> tuple:
        return tuple(int(round(float(v) / 1e-4)) for v in x)

    def find(self, x: np.ndarray) -> str | None:
        k = self._key(x)
        for d in ((0, 0, 0), *((a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1))):
            n = self.at.get((k[0] + d[0], k[1] + d[1], k[2] + d[2]))
            if n and np.linalg.norm(self.pos[n] - x) < 1e-4:
                return n
        return None

    def node(self, x: np.ndarray, tag: str) -> str:
        n = self.find(x)
        if n is None:
            self.count += 1
            n = f"{tag}n{self.count}"
            while n in self.pos:
                self.count += 1
                n = f"{tag}n{self.count}"
            self.m["nodes"].append({"id": n, "xyz": [float(v) for v in x], "fix": list(self.fix_new)})
            self.at[self._key(x)] = n
            self.pos[n] = np.asarray(x, float)
        return n

    def split_members(self, new: list) -> int:
        """Split every member that passes through one of the given nodes."""
        P = np.array([self.pos[n] for n in new])
        out, moved, done = [], {}, 0
        for e in self.m["members"]:
            a, b = self.pos[e["i"]], self.pos[e["j"]]
            d = b - a
            L = np.linalg.norm(d)
            t = (P - a) @ d / L**2
            off = np.linalg.norm(P - a - t[:, None] * d, axis=1)
            on = np.flatnonzero((off < 1e-4) & (t > 1e-6) & (t < 1 - 1e-6))
            if not len(on) or e.get("kind", "frame") != "frame" or "offset_i" in e or "offset_j" in e:
                out.append(e)
                continue
            order = on[np.argsort(t[on])]
            cut = [0.0, *t[order], 1.0]
            ids = [e["i"], *(new[k] for k in order), e["j"]]
            seg = []
            for k in range(len(ids) - 1):
                r = [q for q in e.get("release", []) if (q < 6 and k == 0) or (q >= 6 and k == len(ids) - 2)]
                f = {**e, "id": f"{e['id']}.{k + 1}", "i": ids[k], "j": ids[k + 1]}
                f.pop("release", None)
                if r:
                    f["release"] = r
                out.append(f)
                seg.append((f["id"], cut[k], cut[k + 1]))
            moved[e["id"]] = seg
            done += 1
        self.m["members"] = out
        for c in self.m["cases"]:
            for key in ("uniform", "thermal"):
                if c.get(key):
                    c[key] = [
                        {**q, "member": s}
                        for q in c[key]
                        for s in ([z[0] for z in moved.get(q["member"], [])] or [q["member"]])
                    ]
            if c.get("point"):
                c["point"] = [self._point(q, moved) for q in c["point"]]
            if c.get("line"):
                c["line"] = [r for q in c["line"] for r in self._line(q, moved)]
        if moved:  # keep the original member as one physical member for buckling length and deflection
            phys = dict(self.m.get("physical", {}))
            for k, seg in moved.items():
                own = next((q for q, v in phys.items() if k in v), None)
                if own:
                    phys[own] = [s for q in phys[own] for s in ([z[0] for z in seg] if q == k else [q])]
                else:
                    phys[k] = [z[0] for z in seg]
            self.m["physical"] = phys
        d = self.m.get("design")
        if d and moved:
            swap = lambda v: v if v == "all" else [s for q in v for s in ([z[0] for z in moved.get(q, [])] or [q])]
            self.m["design"] = {
                **d,
                **{k: [{**r, "members": swap(r["members"])} for r in d[k]] for k in ("parameters", "groups") if k in d},
            }
        self.moved = moved
        return done

    @staticmethod
    def _point(q: dict, moved: dict) -> dict:
        for s, a, b in moved.get(q["member"], []):
            if a - 1e-12 <= q["t"] <= b + 1e-12:
                return {**q, "member": s, "t": float(min(1.0, max(0.0, (q["t"] - a) / (b - a))))}
        return q

    @staticmethod
    def _line(q: dict, moved: dict) -> list:
        if q["member"] not in moved:
            return [q]
        out = []
        qa, qb = np.array(q["qa"], float), np.array(q["qb"], float)
        for s, a, b in moved[q["member"]]:
            lo, hi = max(a, q["a"]), min(b, q["b"])
            if hi - lo > 1e-9:
                f = lambda t: (qa + (qb - qa) * (t - q["a"]) / (q["b"] - q["a"])).tolist()
                out.append(
                    {
                        **q,
                        "member": s,
                        "a": float((lo - a) / (b - a)),
                        "b": float(min(1.0, (hi - a) / (b - a))),
                        "qa": f(lo),
                        "qb": f(hi),
                    }
                )
        return out


def _cuts(L: float, size: float, extra: list) -> np.ndarray:
    """Grid lines along one side that pass through every fixed position."""
    p = sorted({0.0, L, *(v for v in extra if TOL < v < L - TOL)})
    keep = [p[0]]
    for v in p[1:]:
        if v - keep[-1] > 1e-3:
            keep.append(v)
        elif v == L:
            keep[-1] = L
    out = [0.0]
    for a, b in zip(keep[:-1], keep[1:], strict=True):
        n = max(1, math.ceil((b - a) / size - 1e-6))
        out += [a + (b - a) * (k + 1) / n for k in range(n)]
    return np.array(out)


PANEL = ("id", "corners", "thickness", "material", "openings", "pressure", "case", "kind")


def mesh_panels(model: dict, panels: list, size_m: float = 0.5) -> dict:
    """Mesh four-sided slabs or walls and connect them to beams, columns and each other.

    Corners are node names or coordinates in order. Openings are ``[u0, v0, u1, v1]`` in metres
    along the first and last side. Beams on the panel are split at the mesh nodes.
    """
    size = num(size_m, "mesh size", 0.02, 20)
    ed = _Editor(model)
    made, info, area = [], [], 0.0
    rows = []
    for p in items(panels, "panels", 2000, 1):
        obj(p, PANEL, ("id", "corners", "thickness", "material"), "panel")
        c = p["corners"]
        require(isinstance(c, list) and len(c) == 4, f"Panel {p['id']}: give four corners")
        P = []
        for q in c:
            if isinstance(q, str):
                require(q in ed.pos, f"Panel {p['id']}: unknown node {q}")
                P.append(ed.pos[q])
            else:
                P.append(np.array([num(v, "corner", -1e6, 1e6) for v in q], float))
        P = np.array(P)
        nn = np.cross(P[2] - P[0], P[3] - P[1])
        require(np.linalg.norm(nn) > 1e-9, f"Panel {p['id']}: no area")
        nn /= np.linalg.norm(nn)
        require(
            abs((P[1] - P[0]) @ nn) < 1e-3 and abs((P[2] - P[0]) @ nn) < 1e-3,
            f"Panel {p['id']}: corners are not in one plane",
        )
        rows.append((p, P, nn))
    # Shared sides must have the same grid, so collect every fixed point first.
    fixed = [ed.pos[n] for n in ed.pos] + [q for _, P, _ in rows for q in P]
    F = np.array(fixed)
    for p, P, nn in rows:
        Lu, Lv = np.linalg.norm(P[1] - P[0]), np.linalg.norm(P[3] - P[0])
        para = np.linalg.norm(P[0] + P[2] - P[1] - P[3]) < 1e-3
        eu, ev = [], []
        ops = [[num(v, "opening", 0, 1e4) for v in o] for o in p.get("openings", [])]
        require(not ops or para, "Openings need a rectangular or parallelogram panel")
        if para:
            B = np.stack([P[1] - P[0], P[3] - P[0]], 1)
            q = np.linalg.lstsq(B, (F - P[0]).T, rcond=None)[0].T
            on = (np.abs((F - P[0]) @ nn) < 1e-4) & np.all((q > -1e-6) & (q < 1 + 1e-6), axis=1)
            eu, ev = (q[on, 0] * Lu).tolist(), (q[on, 1] * Lv).tolist()
        for o in ops:
            require(
                len(o) == 4 and 0 <= o[0] < o[2] <= Lu + TOL and 0 <= o[1] < o[3] <= Lv + TOL,
                "Opening outside the panel",
            )
            eu += [o[0], o[2]]
            ev += [o[1], o[3]]
        U, V = _cuts(Lu, size, eu) / Lu, _cuts(Lv, size, ev) / Lv
        require(len(U) * len(V) <= 60000, "Mesh too fine for one panel")
        ids = {}

        def at(
            i: int,
            j: int,
            U: np.ndarray = U,
            V: np.ndarray = V,
            P: np.ndarray = P,
            ids: dict = ids,
            p: dict = p,
        ) -> str:
            if (i, j) not in ids:
                u, v = U[i], V[j]
                ids[i, j] = ed.node(
                    (1 - u) * (1 - v) * P[0] + u * (1 - v) * P[1] + u * v * P[2] + (1 - u) * v * P[3], p["id"]
                )
            return ids[i, j]

        k0 = len(ed.m["plates"])
        for i in range(len(U) - 1):
            for j in range(len(V) - 1):
                cu, cv = (U[i] + U[i + 1]) / 2 * Lu, (V[j] + V[j + 1]) / 2 * Lv
                if any(o[0] < cu < o[2] and o[1] < cv < o[3] for o in ops):
                    continue
                k = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]
                ed.m["plates"].append(
                    {
                        "id": f"{p['id']}-{i}-{j}",
                        "nodes": k,
                        "material": p["material"],
                        "thickness": p["thickness"],
                    }
                )
                X = np.array([ed.pos[q] for q in k])
                area += 0.5 * np.linalg.norm(np.cross(X[2] - X[0], X[3] - X[1]))
        new = [q["id"] for q in ed.m["plates"][k0:]]
        made += new
        if p.get("pressure"):
            cid = p.get("case", "SLAB")
            c = next((c for c in ed.m["cases"] if c["id"] == cid), None)
            if c is None:
                c = {"id": cid}
                ed.m["cases"].append(c)
            up = ed.m.get("up", "Z")
            c["pressure"] = [
                *c.get("pressure", []),
                *({"plate": q, "p": -abs(num(p["pressure"], "pressure")), "direction": up} for q in new),
            ]
        info.append(
            {
                "id": p["id"],
                "kind": p.get("kind", "slab"),
                "divisions": [len(U) - 1, len(V) - 1],
                "plates": len(new),
                "size_m": [Lu, Lv],
                "nodes_along": [at(i, 0) for i in range(len(U)) if (i, 0) in ids],
            }
        )
    split = ed.split_members([n["id"] for n in ed.m["nodes"][len(model["nodes"]) :]] or [ed.m["nodes"][0]["id"]])
    joined = _stitch(ed)
    mesh = {
        **ed.m.get("mesh", {}),
        **{r["id"]: {"kind": r["kind"], "size_m": r["size_m"], "divisions": r["divisions"]} for r in info},
    }
    out = {**ed.m, "mesh": mesh}
    m = ProModel(out)
    return plain(
        {
            "model": out,
            "panels": info,
            "plates": len(made),
            "nodes": m.n,
            "area_m2": area,
            "members_split": split,
            "edges_joined": joined,
        }
    )


def _stitch(ed: _Editor) -> int:
    """Report plate edges that pass through a node they do not use: a gap in the mesh."""
    X = np.array(list(ed.pos.values()))
    edges: dict = {}
    for p in ed.m["plates"]:
        k = p["nodes"]
        for a, b in zip(k, k[1:] + k[:1], strict=True):
            edges[frozenset((a, b))] = edges.get(frozenset((a, b)), 0) + 1
    single = [tuple(e) for e, c in edges.items() if c == 1]
    if not single:
        return 0
    from scipy.spatial import cKDTree

    tree = cKDTree(X)
    for a, b in single:
        A, B = ed.pos[a], ed.pos[b]
        L = np.linalg.norm(B - A)
        for q in tree.query_ball_point((A + B) / 2, L / 2 - 1e-3):
            t = (X[q] - A) @ (B - A) / L**2
            if 1e-4 < t < 1 - 1e-4 and np.linalg.norm(X[q] - A - t * (B - A)) < 1e-4:
                raise ModelError(
                    "Neighbouring panels do not share mesh nodes near "
                    f"{np.round(X[q], 3).tolist()}. Use matching panel corners or a smaller mesh size"
                )
    return len(edges) - len(single)


def building_slabs(
    model: dict,
    thickness_m: float,
    material: str,
    size_m: float = 1.0,
    load_Pa: float = 0.0,
    case: str = "SLAB",
    levels: list | None = None,
) -> dict:
    """Fill every four-sided beam panel of each floor with a meshed slab."""
    from kernels.structures.pro_loads import _corners, _panels

    m = ProModel(model)
    z = m.X[:, m.up]
    flat = [e for e in range(len(m.mids)) if abs(m.E[e, 0, m.up]) < 1e-3]
    lv = sorted({round(float(z[m.conn[e, 0]]), 3) for e in flat}) if levels is None else levels
    panels = []
    for k, h in enumerate(lv):
        idx = [e for e in flat if abs(z[m.conn[e, 0]] - h) < 0.01]
        for q, (f, _) in enumerate(_panels(m, idx)):
            c = _corners(m, f)
            if len(c) == 4:
                panels.append(
                    {
                        "id": f"S{k + 1}-{q + 1}",
                        "corners": [m.ids[f[i]] for i in c],
                        "thickness": thickness_m,
                        "material": material,
                        "pressure": load_Pa,
                        "case": case,
                    }
                )
    require(panels, "No four-sided floor panels were found")
    return mesh_panels(model, panels, size_m)


def taper_member(model: dict, member: str, start: list, end: list, segments: int = 8) -> dict:
    """Replace a member by plate-girder segments whose depth and flanges vary linearly.

    ``start`` and ``end`` are ``[depth, width, web, flange]`` in metres.
    """
    a, b = (np.array([num(v, "tapered size", 1e-3, 10) for v in q]) for q in (start, end))
    n = int(num(segments, "segments", 2, 40))
    ed = _Editor(model)
    e = next((q for q in ed.m["members"] if q["id"] == member), None)
    require(e is not None, "Unknown member")
    L = float(np.linalg.norm(ed.pos[e["j"]] - ed.pos[e["i"]]))
    A = ed.pos[e["i"]]
    new = [ed.node(A + (ed.pos[e["j"]] - A) * (k + 1) / n, member) for k in range(n - 1)]
    ed.split_members(new)
    ed.m["sections"] = list(model["sections"])
    ids = []
    for k, (s, _, _) in enumerate(ed.moved[member]):
        v = a + (b - a) * (k + 0.5) / n
        name = "PG" + "X".join(f"{q * 1e3:.4g}" for q in v)
        ed.m["sections"].append({"id": f"{member}-T{k + 1}", "profile": name})
        next(q for q in ed.m["members"] if q["id"] == s)["section"] = f"{member}-T{k + 1}"
        ids.append(s)
    ProModel(ed.m)
    return plain(
        {
            "model": ed.m,
            "segments": ids,
            "length_m": L,
            "note": "Each segment is designed with its own section and the full member length, which is conservative for buckling",
        }
    )
