"""Tetrahedral mesh repair and in-path remeshing with inelastic state transfer.

Edge splits, collapses, 2-3 swaps, general edge removal and quality-driven
node relocation act on the deformed configuration. Signed quality makes the
same operators untangle inverted elements. Elastic metrics are transferred by
log-Euclidean averaging, so transferred states stay admissible.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial import cKDTree

from kernels.structures.coupled_contact import boundary_faces
from kernels.structures.engine import plain
from kernels.structures.schema import indexed, integer, items, num, obj, require, vector

FACES = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))
SAMPLES = np.array(
    [[0.25] * 4]
    + [[0.7 if i == j else 0.1 for j in range(4)] for i in range(4)]
    + [[0.4 if j in p else 0.1 for j in range(4)] for p in itertools.combinations(range(4), 2)]
)


def tet_quality(p: np.ndarray) -> np.ndarray:
    """Signed mean-ratio quality: one for a regular element, negative if inverted."""
    a, b, c = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
    v = np.sum(np.cross(a, b) * c, axis=1) / 6
    l2 = sum(np.sum(e * e, axis=1) for e in (a, b, c, b - a, c - a, c - b)) / 6
    return 6 * np.sqrt(2) * v / np.maximum(l2, 1e-300) ** 1.5


class TetEditor:
    """Mutable tetrahedral mesh with local topological operators."""

    def __init__(
        self,
        x: np.ndarray,
        tets: np.ndarray,
        group: np.ndarray,
        frozen: np.ndarray,
        sign: list,
        surface: bool,
        angle: float = 12.0,
    ) -> None:
        self.x = [p.copy() for p in x]
        self.t: list = [tuple(e) for e in tets.tolist()]
        self.group = group.tolist()
        self.tag = list(range(len(self.t)))
        self.nt: list = [set() for _ in self.x]
        for i, e in enumerate(self.t):
            for v in e:
                self.nt[v].add(i)
        self.frozen = frozen.tolist()
        self.sign = list(sign)
        self.moved = [False] * len(self.x)
        self.origin = list(range(len(self.x)))
        self.surface = surface
        self.ops = dict.fromkeys(("split", "collapse", "swap", "relocate"), 0)
        self.q = tet_quality(x[tets]).tolist()
        bf, _ = boundary_faces(tets)
        self.on = [False] * len(self.x)
        self.normals: list = [None] * len(self.x)
        n = np.cross(x[bf[:, 1]] - x[bf[:, 0]], x[bf[:, 2]] - x[bf[:, 0]])
        area = np.linalg.norm(n, axis=1)
        n /= np.maximum(area, 1e-300)[:, None]
        mean = np.zeros_like(x)
        np.add.at(mean, bf, (n * area[:, None])[:, None])
        mean /= np.maximum(np.linalg.norm(mean, axis=1), 1e-300)[:, None]
        worst = np.ones(len(x))
        np.minimum.at(worst, bf, np.sum(mean[bf] * n[:, None], axis=2))
        cos = np.cos(np.radians(angle))
        for v in np.unique(bf).tolist():
            self.on[v] = True
            self.normals[v] = mean[v] if worst[v] > cos else None

    def pts(self, e: tuple) -> np.ndarray:
        """Corner coordinates of one element."""
        return np.array([self.x[v] for v in e])

    def qual(self, els: list) -> np.ndarray:
        """Quality of candidate elements."""
        return tet_quality(np.array([[self.x[v] for v in e] for e in els]))

    def replace(self, old: list, new: list, q: np.ndarray, tags: list) -> None:
        """Exchange a cavity."""
        g = self.group[old[0]]
        for i in old:
            for v in self.t[i]:
                self.nt[v].discard(i)
            self.t[i] = None
        for e, qq, tg in zip(new, q, tags, strict=True):
            k = len(self.t)
            self.t.append(tuple(e))
            self.q.append(float(qq))
            self.group.append(g)
            self.tag.append(tg)
            for v in e:
                self.nt[v].add(k)

    def boundary_edge(self, a: int, b: int, ring: list) -> bool:
        """True if some face containing edge ab is exterior."""
        cnt: dict = {}
        for i in ring:
            for v in self.t[i]:
                if v not in (a, b):
                    cnt[v] = cnt.get(v, 0) + 1
        return any(c == 1 for c in cnt.values())

    def split(self, a: int, b: int) -> bool:
        """Bisect an edge; children keep the parent state exactly."""
        ring = list(self.nt[a] & self.nt[b])
        if not ring:
            return False
        ext = self.on[a] and self.on[b] and self.boundary_edge(a, b, ring)
        k = len(self.x)
        sa, sb = self.sign[a], self.sign[b]
        self.x.append(0.5 * (self.x[a] + self.x[b]))
        fix = tuple(p and q for p, q in zip(sa[0], sb[0], strict=True)) if ext else (False,) * 6
        self.sign.append((fix, tuple(0.5 * (p + q) if f else 0.0 for p, q, f in zip(sa[1], sb[1], fix, strict=True))))
        self.nt.append(set())
        self.frozen.append(False)
        self.moved.append(True)
        self.origin.append(-1)
        self.on.append(ext)
        na, nb = self.normals[a], self.normals[b]
        self.normals.append(na if ext and na is not None else nb if ext else None)
        groups: dict = {}
        for i in ring:
            groups.setdefault(self.group[i], []).append(i)
        if len(groups) > 1:
            self.frozen[k] = True
        for old in groups.values():
            new, tags = [], []
            for i in old:
                for v in (a, b):
                    new.append(tuple(k if w == v else w for w in self.t[i]))
                    tags.append(self.tag[i])
            self.replace(old, new, self.qual(new), tags)
        self.ops["split"] += 1
        return True

    def collapse(self, a: int, b: int, floor: float) -> bool:
        """Merge node a into b when topology, boundary and quality allow it."""
        if self.frozen[a]:
            return False
        ring = self.nt[a] & self.nt[b]
        if not ring:
            return False
        if self.on[a]:
            if not (self.surface and self.on[b] and self.normals[a] is not None):
                return False
            if not self.boundary_edge(a, b, list(ring)):
                return False
        fa, fb = self.sign[a], self.sign[b]
        if any(p and not q for p, q in zip(fa[0], fb[0], strict=True)) or (
            any(fa[0]) and any(abs(p - q) > 1e-12 for p, q, f in zip(fa[1], fb[1], fa[0], strict=True) if f)
        ):
            return False
        if len({self.group[i] for i in self.nt[a]}) > 1:
            return False
        opp = {v for i in ring for v in self.t[i]} - {a, b}
        na = {v for i in self.nt[a] for v in self.t[i]}
        nb = {v for i in self.nt[b] for v in self.t[i]}
        if (na & nb) - {a, b} != opp:
            return False
        keep = [i for i in self.nt[a] if i not in ring]
        if not keep:
            return False
        new = [tuple(b if v == a else v for v in self.t[i]) for i in keep]
        q = self.qual(new)
        worst = min(self.q[i] for i in self.nt[a])
        if q.min() < max(floor, worst + 1e-9):
            return False
        if self.on[a] and not self._volume_kept(list(self.nt[a]), new, 1e-3):
            return False
        self.replace(list(self.nt[a]), new, q, [-1] * len(new))
        self.ops["collapse"] += 1
        return True

    def _vol(self, els: list) -> float:
        p = np.array([[self.x[v] for v in e] for e in els])
        return float(np.linalg.det(p[:, 1:] - p[:, :1]).sum() / 6)

    def _volume_kept(self, old: list, new: list, tol: float) -> bool:
        v = self._vol([self.t[i] for i in old])
        return abs(self._vol(new) - v) <= tol * abs(v)

    def remove_edge(self, a: int, b: int) -> bool:
        """Replace all elements around an interior edge if the worst improves."""
        ring = list(self.nt[a] & self.nt[b])
        n = len(ring)
        if not 3 <= n <= 7 or len({self.group[i] for i in ring}) > 1:
            return False
        nxt = {}
        for i in ring:
            e = self.t[i]
            r = [v for v in e if v not in (a, b)]
            p = [a, b, r[0], r[1]]
            perm = [e.index(v) for v in p]
            odd = sum(perm[i] > perm[j] for i in range(4) for j in range(i + 1, 4)) % 2
            c, d = (r[1], r[0]) if odd else (r[0], r[1])
            if c in nxt:
                return False
            nxt[c] = d
        start = next(iter(nxt))
        poly = [start]
        while len(poly) < n:
            v = nxt.get(poly[-1])
            if v is None or v in poly:
                return False
            poly.append(v)
        if nxt.get(poly[-1]) != start:
            return False
        worst = min(self.q[i] for i in ring)
        if worst <= 0:
            return False
        best, choice = worst + 1e-6, None
        for s in range(n if n > 3 else 1):
            o = poly[s:] + poly[:s]
            new = []
            for k in range(1, n - 1):
                new.append((a, o[0], o[k], o[k + 1]))
                new.append((o[0], o[k], o[k + 1], b))
            # (a, b, c, d) positive means the ring runs so that a sees it clockwise.
            new = [(e[0], e[1], e[2], e[3]) for e in new]
            q = self.qual(new)
            if q.max() < 0:
                new = [(e[1], e[0], e[2], e[3]) for e in new]
                q = -q
            if q.min() > best:
                best, choice = q.min(), (new, q)
        if choice is None or not self._volume_kept(ring, choice[0], 1e-9):
            return False
        self.replace(ring, choice[0], choice[1], [-1] * len(choice[0]))
        self.ops["swap"] += 1
        return True

    def swap_face(self, i: int, k: int) -> bool:
        """2-3 swap across one interior face."""
        e = self.t[i]
        f = [e[j] for j in FACES[k]]
        nb = (self.nt[f[0]] & self.nt[f[1]] & self.nt[f[2]]) - {i}
        if len(nb) != 1:
            return False
        j = nb.pop()
        if self.group[i] != self.group[j]:
            return False
        d = e[k]
        o = next(v for v in self.t[j] if v not in f)
        if self.nt[d] & self.nt[o]:
            return False
        new = [(d, f[p], f[(p + 1) % 3], o) for p in range(3)]
        q = self.qual(new)
        if q.max() < 0:
            new = [(e[1], e[0], e[2], e[3]) for e in new]
            q = -q
        worst = min(self.q[i], self.q[j])
        if worst <= 0:
            return False
        if q.min() <= worst + 1e-6 or not self._volume_kept([i, j], new, 1e-9):
            return False
        self.replace([i, j], new, q, [-1] * 3)
        self.ops["swap"] += 1
        return True

    def relocate(self, v: int, rng: np.random.Generator, rounds: int = 4) -> bool:
        """Move one node to raise the worst surrounding quality."""
        if self.frozen[v]:
            return False
        n = None
        if self.on[v]:
            n = self.normals[v]
            if not self.surface or n is None or any(self.sign[v][0]):
                return False
        els = list(self.nt[v])
        if not els:
            return False
        P = np.array([[self.x[w] for w in self.t[i]] for i in els])
        mask = np.array([[w != v for w in self.t[i]] for i in els])
        x0 = self.x[v]
        start = best = min(self.q[i] for i in els)
        center = P[mask].mean(axis=0)
        size = np.sqrt(np.mean(np.sum((P[mask] - x0) ** 2, axis=1)))
        cur, step = x0.copy(), 0.5 * size
        vol0 = np.linalg.det(P[:, 1:] - P[:, :1]).sum()
        for k in range(rounds):
            y = cur + step * rng.normal(size=(16, 3)) / 1.7
            if k == 0:
                y[0], y[1], y[2] = center, 0.5 * (center + x0), 0.25 * center + 0.75 * x0
            if n is not None:
                y = y - ((y - x0) @ n)[:, None] * n
            C = np.where(mask[None, :, :, None], P[None], y[:, None, None])
            q = tet_quality(C.reshape(-1, 4, 3)).reshape(16, -1).min(axis=1)
            if n is not None:
                vol = np.linalg.det(C[:, :, 1:] - C[:, :, :1]).sum(axis=1)
                q = np.where(np.abs(vol - vol0) < 1e-4 * abs(vol0), q, -np.inf)
            w = int(np.argmax(q))
            if q[w] > best:
                best, cur = q[w], y[w]
            step *= 0.45
        if best < start + 1e-4:
            return False
        self.x[v] = cur
        self.moved[v] = True
        for i, q in zip(els, self.qual([self.t[i] for i in els]), strict=True):
            self.q[i] = float(q)
            self.tag[i] = -1
        self.ops["relocate"] += 1
        return True

    def untangle(self, sweeps: int = 60) -> bool:
        """Remove inverted elements by moving nodes over a growing region."""
        rng = np.random.default_rng(1)
        low = np.inf
        ring = 0
        for _ in range(sweeps):
            bad = [i for i, e in enumerate(self.t) if e is not None and self.q[i] <= 0.02]
            if not bad:
                return True
            measure = len(bad)
            if measure >= low:
                ring = min(ring + 1, 6)
            low = min(low, measure)
            region = {v for i in bad for v in self.t[i]}
            for _r in range(ring):
                region |= {w for v in region for i in self.nt[v] for w in self.t[i]}
            move = [v for v in region if not self.frozen[v] and not self.on[v]]
            if ring:  # averaging spreads room into the tangled zone
                for v in move:
                    nb = {w for i in self.nt[v] for w in self.t[i]} - {v}
                    self.x[v] = np.mean([self.x[w] for w in nb], axis=0)
                    self.moved[v] = True
                touched = list({i for v in move for i in self.nt[v]})
                for i, q in zip(touched, self.qual([self.t[i] for i in touched]), strict=True):
                    self.q[i], self.tag[i] = float(q), -1
            for v in move:
                if min(self.q[i] for i in self.nt[v]) < 0.1:
                    self.relocate(v, rng)
        return not any(e is not None and self.q[i] <= 0 for i, e in enumerate(self.t))

    def improve(self, h: float | None, goal: float, passes: int) -> None:
        """Run operator sweeps until quality and size targets are met."""
        rng = np.random.default_rng(0)
        self.untangle()
        for _ in range(passes):
            before = sum(self.ops.values())
            if h:
                for a, b, s in self._edges(lambda s: s > 1.5 * h, True):
                    if self.nt[a] & self.nt[b]:
                        self.split(a, b)
                for a, b, s in self._edges(lambda s: s < 0.55 * h, False):
                    if self.nt[a] & self.nt[b]:
                        _ = self.collapse(a, b, 0.05) or self.collapse(b, a, 0.05)
            self._sweep(goal, rng)
            bad = [i for i, e in enumerate(self.t) if e is not None and self.q[i] < 0.5 * goal]
            for i in bad:
                if self.t[i] is None:
                    continue
                e = self.t[i]
                pairs = sorted(itertools.combinations(e, 2), key=lambda p: np.sum((self.x[p[0]] - self.x[p[1]]) ** 2))
                if any(self.collapse(a, b, 0.0) or self.collapse(b, a, 0.0) for a, b in pairs):
                    continue
                a, b = pairs[-1]
                if self.q[i] > 0 and h and np.linalg.norm(self.x[a] - self.x[b]) > h:
                    self.split(a, b)
            self._sweep(goal, rng)
            if sum(self.ops.values()) == before:
                break

    def _edges(self, test: object, longest: bool) -> list:
        el = np.array([e for e in self.t if e is not None])
        pr = np.unique(
            np.sort(np.concatenate([el[:, list(p)] for p in itertools.combinations(range(4), 2)]), axis=1),
            axis=0,
        )
        x = np.array(self.x)
        s = np.linalg.norm(x[pr[:, 0]] - x[pr[:, 1]], axis=1)
        out = [(int(a), int(b), float(q)) for (a, b), q in zip(pr, s, strict=True) if test(q)]
        return sorted(out, key=lambda r: -r[2] if longest else r[2])

    def _sweep(self, goal: float, rng: np.random.Generator) -> None:
        for _ in range(3):
            bad = sorted(
                (i for i, e in enumerate(self.t) if e is not None and self.q[i] < goal),
                key=self.q.__getitem__,
            )
            done = 0
            for i in bad:
                e = self.t[i]
                if e is None:
                    continue
                if any(self.remove_edge(a, b) for a, b in itertools.combinations(e, 2)) or any(
                    self.swap_face(i, k) for k in range(4)
                ):
                    done += 1
                    continue
                done += sum(self.relocate(v, rng) for v in e)
            if not done:
                break

    def arrays(self) -> tuple:
        """Compact node and element arrays with the retained-node map."""
        live = [i for i, e in enumerate(self.t) if e is not None]
        t = np.array([self.t[i] for i in live])
        return np.array(self.x), t, np.array(live)


def coherent_orientation(tets: np.ndarray, x: np.ndarray) -> tuple:
    """Fix node ordering through face adjacency, independent of geometry."""
    t = tets.copy()
    f = t[:, np.array(FACES)].reshape(-1, 3)
    own = np.repeat(np.arange(len(t)), 4)
    key = np.sort(f, axis=1)
    order = np.lexsort(key.T[::-1])
    k = key[order]
    same = np.all(k[1:] == k[:-1], axis=1)
    require(not np.any(same[1:] & same[:-1]), "Three elements share one face")

    def parity(a: np.ndarray) -> np.ndarray:
        return ((a[:, 0] > a[:, 1]).astype(int) + (a[:, 0] > a[:, 2]) + (a[:, 1] > a[:, 2])) % 2

    par = parity(f)
    nb: list = [[] for _ in t]
    for a, b in zip(order[:-1][same], order[1:][same], strict=True):
        flip = int(par[a] == par[b])
        nb[own[a]].append((int(own[b]), flip))
        nb[own[b]].append((int(own[a]), flip))
    state = np.full(len(t), -1)
    vol = np.linalg.det(x[t[:, 1:]] - x[t[:, :1]]) / 6
    for s in range(len(t)):
        if state[s] >= 0:
            continue
        state[s] = 0
        comp, stack = [s], [s]
        while stack:
            i = stack.pop()
            for j, flip in nb[i]:
                want = state[i] ^ flip
                if state[j] < 0:
                    state[j] = want
                    stack.append(j)
                    comp.append(j)
                else:
                    require(state[j] == want, "Mesh is not orientable")
        c = np.array(comp)
        if np.sum(np.where(state[c] == 1, -vol[c], vol[c])) < 0:
            state[c] ^= 1
    flip = state == 1
    t[flip] = t[flip][:, [1, 0, 2, 3]]
    return t, int(flip.sum())


def repair_tetrahedral_mesh(
    nodes: list,
    solids: list,
    target_edge: float | None = None,
    min_quality: float = 0.2,
    max_passes: int = 8,
    move_boundary: bool = False,
) -> dict:
    """Untangle and improve a possibly inverted tetrahedral mesh.

    Boundary shape is preserved: surface nodes stay put unless
    ``move_boundary`` allows sliding along smooth facets.
    """
    nd = indexed(items(nodes, "nodes", 20000, 4), "node")
    ids = list(nd)
    ix = {k: i for i, k in enumerate(ids)}
    x = np.array(
        [vector(obj(n, ("id", "xyz"), ("id", "xyz"), "node")["xyz"], 3, "xyz", -1e6, 1e6) for n in nd.values()]
    )
    rows = list(indexed(items(solids, "solids", 60000, 1), "solid").values())
    t = []
    for r in rows:
        obj(r, ("id", "nodes", "material"), ("id", "nodes"), "solid")
        a = r["nodes"]
        require(isinstance(a, list) and len(a) == 4 and len(set(a)) == 4 and set(a) <= set(ix), "T4 connectivity")
        t.append([ix[k] for k in a])
    mats = [r.get("material", "") for r in rows]
    names = sorted(set(mats))
    group = np.array([names.index(m) for m in mats])
    goal = num(min_quality, "minimum quality", 0.01, 0.8)
    mp = integer(max_passes, "passes", 1, 40)
    h = num(target_edge, "target edge", 1e-9, 1e6) if target_edge is not None else None
    raw = np.array(t)
    require(len(np.unique(raw)) == len(x), "Isolated node")
    q0 = tet_quality(x[raw])
    t, flipped = coherent_orientation(raw, x)
    q1 = tet_quality(x[t])
    signed = float(np.linalg.det(x[t[:, 1:]] - x[t[:, :1]]).sum() / 6)
    touch = np.zeros((len(x), len(names)), bool)
    for c in range(4):
        touch[t[:, c], group] = True
    ed = TetEditor(x, t, group, touch.sum(1) > 1, [((False,) * 6, (0.0,) * 6)] * len(x), bool(move_boundary))
    for _ in range(mp):
        ed.improve(h, max(goal, 0.05), 1)
        if min(q for q, e in zip(ed.q, ed.t, strict=True) if e is not None) >= goal:
            break
    y, tt, live = ed.arrays()
    used = np.unique(tt)
    m = np.full(len(y), -1)
    m[used] = np.arange(len(used))
    label = [ids[o] if (o := ed.origin[k]) >= 0 else f"RM{k}" for k in used]
    q = tet_quality(y[tt])
    vol = float(np.linalg.det(y[tt[:, 1:]] - y[tt[:, :1]]).sum() / 6)
    return plain(
        {
            "nodes": [{"id": a, "xyz": p} for a, p in zip(label, y[used], strict=True)],
            "solids": [
                {"id": f"E{i}", "nodes": [label[m[v]] for v in e], "material": names[ed.group[k]]}
                for i, (e, k) in enumerate(zip(tt, live, strict=True))
            ],
            "input": {
                "inverted_as_ordered": int(np.sum(q0 <= 0)),
                "reordered": flipped,
                "geometrically_inverted": int(np.sum(q1 <= 0)),
                "minimum_quality": q0.min(),
            },
            "output": {"inverted": int(np.sum(q <= 0)), "minimum_quality": q.min(), "mean_quality": q.mean()},
            "volume_before_m3": signed,
            "volume_after_m3": vol,
            "operations": ed.ops,
            "repaired": bool(q.min() > 0),
            "quality_target_met": bool(q.min() >= goal),
            "scope": "Local topology and node relocation inside the given boundary surface; a self-intersecting "
            "boundary cannot be repaired and is reported as repaired = false",
        }
    )


def locate(p: np.ndarray, x: np.ndarray, t: np.ndarray) -> tuple:
    """Containing (or nearest) element and clipped barycentric coordinates."""
    c = x[t].mean(1)
    k = min(48, len(t))
    _, cand = cKDTree(c).query(p, k)
    cand = cand.reshape(len(p), k)
    J = np.swapaxes(x[t[:, 1:]] - x[t[:, :1]], 1, 2)
    Ji = np.linalg.inv(J)
    d = p[:, None] - x[t[cand, 0]]
    b = np.einsum("pkij,pkj->pki", Ji[cand], d)
    b = np.concatenate([1 - b.sum(2, keepdims=True), b], axis=2)
    pick = np.argmax(b.min(2), axis=1)
    r = np.arange(len(p))
    w = np.maximum(b[r, pick], 0)
    return cand[r, pick], w / w.sum(1, keepdims=True)


def _logm(A: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(A)
    return np.einsum("mia,ma,mja->mij", v, np.log(w), v)


def _expm(A: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(A)
    return np.einsum("mia,ma,mja->mij", v, np.exp(w), v)


def remesh_model(md: object, opts: dict, force: bool) -> dict | None:
    """Remesh the deformed solids of a model and transfer all state in place."""
    x, t = md.x, md.tets
    q0 = tet_quality(x[t])
    if not force and q0.min() >= opts["q"]:
        return None
    if not hasattr(md, "h0"):
        md.h0 = md.Lc
    F = np.einsum("mai,maj->mij", x[t], md.G)
    be = F @ md.Cpi @ np.swapaxes(F, 1, 2)
    lbe = _logm(0.5 * (be + np.swapaxes(be, 1, 2)))
    frozen = np.zeros(len(x), bool)
    for a in (md.beams, md.shells, md.press, md.coh["a"], md.coh["b"], np.array(md.links, int)):
        frozen[np.asarray(a, int).ravel()] = True
    frozen |= np.any(md.force != 0, 1) | np.any(md.moment != 0, 1) | (md.m0 > 0)
    _, group = np.unique(md.tmat, axis=0, return_inverse=True)
    group = group.ravel()
    seen = np.full(len(x), -1)
    for c in range(4):
        hit = seen[t[:, c]]
        frozen[t[:, c][(hit >= 0) & (hit != group)]] = True
        seen[t[:, c]] = group
    sign = [(tuple(f), tuple(p)) for f, p in zip(md.fix.tolist(), md.pre.tolist(), strict=True)]
    ed = TetEditor(x, t, group, frozen, sign, md.contact is None)
    ed.improve(opts["h"] or md.h0, max(0.45, opts["q"]), opts["passes"])
    y, tt, live = ed.arrays()
    q1 = tet_quality(y[tt])
    if sum(ed.ops.values()) == 0 or q1.min() <= max(q0.min(), 0) + 1e-9 and not force:
        return None
    require(q1.min() > 0, "Remeshing produced an invalid element")
    require(len(tt) <= 200000, "Remeshed model exceeds the element budget")
    P0, L0, E0 = md.momentum()
    ep0 = float(md.ep.max())
    mass0 = float(md.m.sum())
    vol0 = float(np.linalg.det(x[t[:, 1:]] - x[t[:, :1]]).sum() / 6)
    tag = np.array(ed.tag)[live]
    log = np.empty((len(tt), 3, 3))
    ep = np.empty(len(tt))
    keep = tag >= 0
    log[keep], ep[keep] = lbe[tag[keep]], md.ep[tag[keep]]
    s = np.flatnonzero(~keep)
    if len(s):
        pts = np.einsum("sa,mai->msi", SAMPLES, y[tt[s]]).reshape(-1, 3)
        host, _ = locate(pts, x, t)
        host = host.reshape(len(s), -1)
        log[s] = lbe[host].mean(1)
        ep[s] = md.ep[host].mean(1)
    first = np.full(int(group.max()) + 1, 0)
    first[group] = np.arange(len(group))
    tmat = md.tmat[first[np.array(ed.group)[live]]]
    # Node data: originals keep theirs, moved and new nodes interpolate.
    n_old = len(x)
    src = np.array(ed.origin)
    mv = np.flatnonzero(np.array(ed.moved))
    host, w = locate(y[mv], x, t) if len(mv) else (np.zeros(0, int), np.zeros((0, 4)))

    def nodal(a: np.ndarray) -> np.ndarray:
        out = np.zeros((len(y), *a.shape[1:]), a.dtype)
        out[:n_old] = a
        if len(mv):
            out[mv] = np.einsum("pk,pki->pi", w, a[t[host]])
        return out

    def static(a: np.ndarray) -> np.ndarray:
        out = np.zeros((len(y), *a.shape[1:]), a.dtype)
        out[:n_old] = a
        return out

    X, v = nodal(md.X), nodal(md.v)
    fix = np.array([q[0] for q in ed.sign], bool)
    pre = np.array([q[1] for q in ed.sign], float)
    used = np.zeros(len(y), bool)
    used[tt] = True
    for a in (md.beams, md.shells, np.array(md.links, int)):
        used[np.asarray(a, int).ravel()] = True
    used[:n_old] |= md.m0 > 0
    m = np.cumsum(used) - 1
    names = set(md.ids)
    ids = []
    k = 0
    for o in src[used]:
        if o >= 0:
            ids.append(md.ids[o])
        else:
            while f"RM{k}" in names:
                k += 1
            names.add(f"RM{k}")
            ids.append(f"RM{k}")
    R = np.tile(np.eye(3), (len(y), 1, 1))
    R[:n_old] = md.R
    md.force, md.moment, md.m0 = static(md.force)[used], static(md.moment)[used], static(md.m0)[used]
    md.follow, md.J0, md.pi = static(md.follow)[used], static(md.J0)[used], static(md.pi)[used]
    if hasattr(md, "body0"):
        b = static(md.body0)
        for i in np.flatnonzero(src < 0):
            b[i] = b[t[host[np.flatnonzero(mv == i)[0]], 0]]
        md.body0 = b[used]
    md.ids, md.X, md.v, md.fix, md.pre, md.R = ids, X[used], v[used], fix[used], pre[used], R[used]
    md.x = y[used]
    md.Xr = md.x.copy()
    md.tets = m[tt]
    md.beams, md.shells, md.press = m[md.beams], m[md.shells], m[md.press]
    md.links = [(int(m[a]), int(m[b])) for a, b in md.links]
    md.tmat, md.ep, md.Cpi = tmat, ep, _expm(log)
    c = md.coh
    c["a"], c["b"] = m[c["a"]], m[c["b"]]
    if len(c["a"]):
        look = {}
        for i, e in enumerate(md.tets.tolist()):
            for f in FACES:
                look.setdefault(tuple(sorted(e[j] for j in f)), i)
        for side, name in (("a", "ta"), ("b", "tb")):
            own = [look[tuple(sorted(f))] for f in c[side].tolist()]
            c[name] = np.array(
                [[i, *[md.tets[i].tolist().index(q) for q in f]] for i, f in zip(own, c[side].tolist(), strict=True)]
            )
    md.build()
    if E0 > 0:
        _restore_momentum(md, P0, L0)
    return plain(
        {
            "old_nodes": n_old,
            "nodes": md.n,
            "old_solids": len(t),
            "solids": len(md.tets),
            "old_min_quality": q0.min(),
            "min_quality": q1.min(),
            "operations": ed.ops,
            "volume_error": float(np.linalg.det(y[tt[:, 1:]] - y[tt[:, :1]]).sum() / 6) / vol0 - 1,
            "mass_error": float(md.m.sum()) / mass0 - 1 if mass0 > 0 else 0.0,
            "max_plastic_strain_before": ep0,
            "max_plastic_strain": float(ep.max()),
        }
    )


def _restore_momentum(md: object, P0: np.ndarray, L0: np.ndarray) -> None:
    """Rigid velocity correction that conserves both momenta through a remesh."""
    P, L, _ = md.momentum()
    c = np.einsum("n,ni->i", md.m, md.x) / md.m.sum()
    r = md.x - c
    I = np.einsum("n,nij->ij", md.m, np.sum(r * r, 1)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None])
    dv = (P0 - P) / md.m.sum()
    dL = L0 - L - np.cross(c, P0 - P)
    md.v = md.v + dv + np.cross(np.linalg.solve(I, dL), r)
