"""Production analysis for building and plant models: frames, plates and bracing.

One sparse stiffness serves every primary case. Second-order and one-way
member behaviour is solved per combination, because superposition no longer
holds. Member convention: local x along the member, y-y major bending axis.
"""

from __future__ import annotations

import logging
import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from kernels.structures.coupled_kernels import beam_stiffness, shell_stiffness, skew
from kernels.structures.engine import plain
from kernels.structures.pro_sections import section
from kernels.structures.schema import ModelError, indexed, integer, items, num, obj, require, string, vector

LOG = logging.getLogger(__name__)
G0 = 9.80665
NS = 11
CASE = (
    "id",
    "type",
    "nodal",
    "uniform",
    "line",
    "point",
    "gravity",
    "thermal",
    "settlement",
    "pressure",
    "label",
)
KINDS = ("frame", "truss", "tension", "compression")


def _bools(x: object, n: int, label: str) -> list:
    require(isinstance(x, list) and len(x) == n and all(type(b) is bool for b in x), f"{label}: {n} booleans")
    return x


class ProModel:
    """Validated arrays, stiffness and load vectors for one structure."""

    def __init__(self, model: dict, max_nodes: int = 50000, max_members: int = 80000) -> None:
        obj(
            model,
            (
                "name",
                "units",
                "up",
                "nodes",
                "materials",
                "sections",
                "members",
                "plates",
                "solids",
                "diaphragms",
                "cases",
                "combinations",
                "design",
                "groups",
                "grids",
                "mesh",
                "physical",
            ),
            ("nodes", "materials", "sections", "cases"),
            "model",
        )
        require(model.get("units", "SI") == "SI", "Units must be SI")
        self.raw = model
        self.name = string(model.get("name", "Model"), "model name")
        up = model.get("up", "Z")
        require(up in ("Y", "Z"), "Vertical axis must be Y or Z")
        self.up = "XYZ".index(up)
        nd = indexed(items(model["nodes"], "nodes", max_nodes, 2), "node")
        self.ids = list(nd)
        self.ix = {k: i for i, k in enumerate(nd)}
        n = self.n = len(nd)
        self.X = np.array([vector(r["xyz"], 3, "node coordinates", -1e6, 1e6) for r in nd.values()])
        self.fix = np.zeros((n, 6), bool)
        self.spring = np.zeros((n, 6))
        self.mass0 = np.zeros(n)
        for i, r in enumerate(nd.values()):
            obj(r, ("id", "xyz", "fix", "spring", "mass_kg"), ("id", "xyz"), "node")
            self.fix[i] = _bools(r.get("fix", [False] * 6), 6, "node fix")
            self.spring[i] = vector(r.get("spring", [0] * 6), 6, "node spring", 0, 1e15)
            self.mass0[i] = num(r.get("mass_kg", 0), "node mass", 0, 1e12)
        mats = indexed(items(model["materials"], "materials", 200, 1), "material")
        for r in mats.values():
            obj(
                r,
                ("id", "E", "G", "rho", "alpha", "label", "nu", "fy", "fu", "fck", "grade"),
                ("id", "E"),
                "material",
            )
            r = num(r["E"], "E", 1e3, 1e14)
        self.mats = mats
        self.secs = {}
        for k, r in indexed(items(model["sections"], "sections", 2000, 0), "section").items():
            obj(
                r,
                ("id", "A", "Iy", "Iz", "J", "Ay", "Az", "cy", "cz", "ky", "kz", "label", "profile"),
                ("id",),
                "section",
            )
            p = section(r["profile"]) if r.get("profile") else {}
            q = {**p, **{a: r[a] for a in ("A", "Iy", "Iz", "J", "Ay", "Az", "cy", "cz") if a in r}}
            require({"A", "Iy", "Iz", "J"} <= set(q), f"section {k}: give a profile or A, Iy, Iz and J")
            for a in ("A", "Iy", "Iz", "J"):
                num(q[a], f"section {a}", 1e-14, 1e6)
            q.setdefault("Ay", q["A"] * r["ky"] if r.get("ky") else np.inf)  # inf: no shear flexibility
            q.setdefault("Az", q["A"] * r["kz"] if r.get("kz") else np.inf)
            self.secs[k] = q
        self._members(model, max_members)
        self._plates(model, max_members)
        self._solids(model, max_members)
        self._diaphragms(model)
        self._cases(model)
        self._stiffness()

    # ------------------------------------------------------------ input

    def _g(self, m: dict) -> float:
        return float(m["G"]) if "G" in m else m["E"] / (2 * (1 + m.get("nu", 0.3)))

    def _members(self, model: dict, limit: int) -> None:
        rows = indexed(items(model.get("members", []), "members", limit), "member")
        self.mids = list(rows)
        self.mix = {k: i for i, k in enumerate(rows)}
        m = len(rows)
        self.conn = np.zeros((m, 2), int)
        self.kind = np.zeros(m, int)
        prop = np.zeros((m, 11))
        ref = np.full((m, 3), np.nan)
        beta = np.zeros(m)
        self.off = np.zeros((m, 2, 3))
        self.rel = np.zeros((m, 12), bool)
        self.msec, self.mmat = [], []
        for e, r in enumerate(rows.values()):
            obj(
                r,
                (
                    "id",
                    "i",
                    "j",
                    "material",
                    "section",
                    "kind",
                    "ref",
                    "beta",
                    "release",
                    "offset_i",
                    "offset_j",
                ),
                ("id", "i", "j", "material", "section"),
                "member",
            )
            require(
                r["i"] in self.ix and r["j"] in self.ix and r["i"] != r["j"],
                f"member {r['id']}: unknown node",
            )
            require(r["material"] in self.mats, f"member {r['id']}: unknown material")
            require(r["section"] in self.secs, f"member {r['id']}: unknown section")
            self.conn[e] = self.ix[r["i"]], self.ix[r["j"]]
            k = r.get("kind", "frame")
            require(k in KINDS, "Member kind must be frame, truss, tension or compression")
            self.kind[e] = KINDS.index(k)
            a, s = self.mats[r["material"]], self.secs[r["section"]]
            prop[e] = (
                a["E"],
                self._g(a),
                s["A"],
                s["Iy"],
                s["Iz"],
                s["J"],
                s["Ay"],
                s["Az"],
                num(a.get("rho", 0), "density", 0, 1e6),
                num(a.get("alpha", 0), "alpha", -0.01, 0.01),
                0,
            )
            if "ref" in r:
                ref[e] = vector(r["ref"], 3, "orientation reference")
            beta[e] = num(r.get("beta", 0), "beta angle in degrees", -360, 360)
            for q, name in enumerate(("offset_i", "offset_j")):
                if name in r:
                    self.off[e, q] = vector(r[name], 3, "member offset", -100, 100)
            for d in items(r.get("release", []), "releases", 12):
                self.rel[e, integer(d, "release coordinate", 0, 11)] = True
            self.msec.append(r["section"])
            self.mmat.append(r["material"])
        self.prop = prop
        P = self.X[self.conn] + self.off
        d = P[:, 1] - P[:, 0]
        self.L = np.linalg.norm(d, axis=1)
        require(m == 0 or np.min(self.L) > 1e-6, "Zero-length member")
        e1 = d / np.maximum(self.L, 1e-300)[:, None]
        z = np.zeros(3)
        z[self.up] = 1
        alt = np.array([1.0, 0.0, 0.0])  # columns: section depth along global X
        vert = np.abs(e1 @ z) >= 0.99
        auto = np.isnan(ref[:, 0])
        ref = np.where(auto[:, None], np.where(vert[:, None], alt, z), ref)
        e2 = np.cross(ref, e1)
        nn = np.linalg.norm(e2, axis=1)
        require(m == 0 or np.min(nn) > 1e-8, "Orientation reference parallel to member")
        e2 /= np.maximum(nn, 1e-300)[:, None]
        e3 = np.cross(e1, e2)
        c, s = np.cos(np.radians(beta))[:, None], np.sin(np.radians(beta))[:, None]
        self.E = np.stack([e1, c * e2 + s * e3, -s * e2 + c * e3], axis=1)  # rows are local axes
        T = np.zeros((m, 12, 12))
        for q in range(2):
            b = 6 * q
            T[:, b : b + 3, b : b + 3] = self.E
            T[:, b + 3 : b + 6, b + 3 : b + 6] = self.E
            T[:, b : b + 3, b + 3 : b + 6] = -self.E @ skew(self.off[:, q])
        self.T = T
        self.mdof = (6 * self.conn[:, :, None] + np.arange(6)).reshape(m, 12)

    def _plates(self, model: dict, limit: int) -> None:
        rows = indexed(items(model.get("plates", []), "plates", limit), "plate")
        self.pids = list(rows)
        self.pix = {k: i for i, k in enumerate(rows)}
        tri, own, w = [], [], []
        self.pthk, self.pmat, self.pnodes = [], [], []
        for e, r in enumerate(rows.values()):
            obj(r, ("id", "nodes", "material", "thickness"), ("id", "nodes", "material", "thickness"), "plate")
            k = r["nodes"]
            require(
                isinstance(k, list) and len(k) in (3, 4) and len(set(k)) == len(k) and all(q in self.ix for q in k),
                f"plate {r['id']}: 3 or 4 known nodes",
            )
            require(r["material"] in self.mats, "Unknown plate material")
            a = [self.ix[q] for q in k]
            self.pnodes.append(a)
            self.pthk.append(num(r["thickness"], "plate thickness", 1e-5, 20))
            self.pmat.append(r["material"])
            if len(a) == 3:
                tri.append(a)
                own.append(e)
                w.append(1.0)
            else:  # both diagonals at half weight keeps a quadrilateral symmetric
                for t in ((0, 1, 2), (0, 2, 3), (0, 1, 3), (1, 2, 3)):
                    tri.append([a[q] for q in t])
                    own.append(e)
                    w.append(0.5)
        self.tri = np.array(tri, int).reshape(-1, 3)
        self.town = np.array(own, int)
        self.tw = np.array(w, float)
        self.pthk = np.array(self.pthk, float)
        if len(self.tri):
            X = self.X[self.tri]
            a = X[:, 1] - X[:, 0]
            nn = np.cross(a, X[:, 2] - X[:, 0])
            A2 = np.linalg.norm(nn, axis=1)
            require(np.min(A2) > 1e-12, "Degenerate plate")
            nn /= A2[:, None]
            e1 = a / np.linalg.norm(a, axis=1)[:, None]
            self.tE = np.stack([e1, np.cross(nn, e1), nn], axis=1)
            self.tA = A2 / 2
            self.txy = np.einsum("mij,mnj->mni", self.tE, X - X.mean(1, keepdims=True))[..., :2]
            m = [self.mats[self.pmat[o]] for o in self.town]
            E = np.array([q["E"] for q in m], float)
            nu = np.array([q.get("nu", q["E"] / (2 * self._g(q)) - 1 if "G" in q else 0.3) for q in m], float)
            self.tmat = (E, nu, self.pthk[self.town], np.array([q.get("rho", 0) for q in m], float))
        self.tdof = (6 * self.tri[:, :, None] + np.arange(6)).reshape(-1, 18)

    def _solids(self, model: dict, limit: int) -> None:
        """Eight-node bricks with incompatible bending modes (Wilson-Taylor)."""
        rows = indexed(items(model.get("solids", []), "solids", limit), "solid")
        self.sids = list(rows)
        self.scon = np.zeros((len(rows), 8), int)
        C, rho = [], []
        for e, r in enumerate(rows.values()):
            obj(r, ("id", "nodes", "material"), ("id", "nodes", "material"), "solid")
            k = r["nodes"]
            require(
                isinstance(k, list) and len(k) == 8 and len(set(k)) == 8 and all(q in self.ix for q in k),
                f"solid {r['id']}: 8 different known nodes",
            )
            require(r["material"] in self.mats, "Unknown solid material")
            self.scon[e] = [self.ix[q] for q in k]
            m = self.mats[r["material"]]
            nu = m.get("nu", m["E"] / (2 * self._g(m)) - 1 if "G" in m else 0.3)
            require(-1 < nu < 0.499, "Solid needs a Poisson ratio below 0.499")
            la, mu = m["E"] * nu / ((1 + nu) * (1 - 2 * nu)), m["E"] / (2 * (1 + nu))
            D = np.diag([2 * mu] * 3 + [mu] * 3).astype(float)
            D[:3, :3] += la
            C.append(D)
            rho.append(m.get("rho", 0))
        self.sdof = (6 * self.scon[:, :, None] + np.arange(3)).reshape(-1, 24)
        self.srho = np.array(rho, float)
        self.svol = np.zeros(len(rows))
        if not rows:
            return
        X, D = self.X[self.scon], np.array(C)
        self.sD = D
        sg = np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ],
            float,
        )

        def grad(x: np.ndarray) -> np.ndarray:
            f = 1 + sg * x
            return np.stack([sg[:, a] * f[:, (a + 1) % 3] * f[:, (a + 2) % 3] / 8 for a in range(3)], 1)

        J0 = np.einsum("nd,eni->edi", grad(np.zeros(3)), X)
        j0 = np.linalg.det(J0)
        require(np.min(j0) > 1e-14, "Solid is inverted or flat: check the node order")
        J0i = np.linalg.inv(J0)

        def bmat(g: np.ndarray) -> np.ndarray:  # g: element, node, xyz
            B = np.zeros((len(g), 6, 3 * g.shape[1]))
            for a in range(3):
                B[:, a, a::3] = g[:, :, a]
            for r, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
                B[:, 3 + r, a::3], B[:, 3 + r, b::3] = g[:, :, b], g[:, :, a]
            return B

        K, Kc, Ka = np.zeros((len(X), 24, 24)), np.zeros((len(X), 24, 9)), np.zeros((len(X), 9, 9))
        q = 1 / math.sqrt(3)
        for a in (-q, q):
            for b in (-q, q):
                for c in (-q, q):
                    x = np.array([a, b, c])
                    dn = grad(x)
                    J = np.einsum("nd,eni->edi", dn, X)
                    j = np.linalg.det(J)
                    require(np.min(j) > 0, "Solid is too distorted")
                    B = bmat(np.einsum("eid,nd->eni", np.linalg.inv(J), dn))
                    gi = np.einsum("eid,d,nd->eni", J0i, -2 * x, np.eye(3)) * (j0 / j)[:, None, None]
                    Bi = bmat(gi)
                    w = j[:, None, None]
                    DB, DBi = D @ B * w, D @ Bi * w
                    K += np.swapaxes(B, 1, 2) @ DB
                    Kc += np.swapaxes(B, 1, 2) @ DBi
                    Ka += np.swapaxes(Bi, 1, 2) @ DBi
                    self.svol += j
        self.Ks = K - Kc @ np.linalg.solve(Ka, np.swapaxes(Kc, 1, 2))
        self.sB = bmat(np.einsum("eid,nd->eni", J0i, grad(np.zeros(3))))

    def _diaphragms(self, model: dict) -> None:
        self.dia = []
        seen: set = set()
        for r in indexed(items(model.get("diaphragms", []), "diaphragms", 500), "diaphragm").values():
            obj(r, ("id", "nodes"), ("id", "nodes"), "diaphragm")
            a = [self.ix[k] for k in items(r["nodes"], "diaphragm nodes", 20000, 2) if k in self.ix]
            require(len(a) == len(r["nodes"]) and not seen & set(a), "Diaphragm nodes unknown or used twice")
            seen |= set(a)
            p = [k for k in range(3) if k != self.up]
            a = [k for k in a if not np.any(self.fix[k, p])]
            if len(a) > 1:
                self.dia.append((r["id"], np.array(a)))

    def _cases(self, model: dict) -> None:
        self.cases = indexed(items(model["cases"], "cases", 200, 1), "case")
        self.cids = list(self.cases)
        self.combos = {}
        for r in items(model.get("combinations", []), "combinations", 2000):
            obj(r, ("id", "factors", "type", "label"), ("id", "factors"), "combination")
            require(isinstance(r["factors"], dict) and r["factors"], "Combination factors required")
            require(r["id"] not in self.cases and r["id"] not in self.combos, "Duplicate combination")
            self.combos[r["id"]] = {k: num(v, "combination factor", -100, 100) for k, v in r["factors"].items()}
        N = 6 * self.n
        nc = len(self.cids)
        self.F = np.zeros((N, nc))
        self.U0 = np.zeros((N, nc))
        self.ml: list = [[] for _ in range(nc)]  # member loads in local axes
        self.mp: list = [[] for _ in range(nc)]
        self.th = np.zeros((nc, len(self.mids)))
        xs = np.tile(np.linspace(0, 1, NS), (len(self.mids), 1))
        for c, r in enumerate(self.cases.values()):
            obj(r, CASE, ("id",), "case")
            for q in items(r.get("nodal", []), "nodal loads", 200000):
                require(q["node"] in self.ix, "Nodal load on unknown node")
                i = 6 * self.ix[q["node"]]
                self.F[i : i + 6, c] += vector(q["f"], 6, "nodal load")
            g = np.array(vector(r.get("gravity", [0, 0, 0]), 3, "gravity", -100, 100))
            if np.any(g):
                self._gravity(c, g)
            for q in items(r.get("uniform", []), "uniform loads", 200000):
                self._line(c, q, 0.0, 1.0, q["q"], q["q"])
            for q in items(r.get("line", []), "line loads", 400000):
                self._line(c, q, num(q["a"], "start", 0, 1), num(q["b"], "end", 0, 1), q["qa"], q["qb"])
            for q in items(r.get("point", []), "point loads", 200000):
                e = self._mem(q)
                f = np.array(vector(q["f"], 6, "point load"))
                if q.get("system", "global") == "global":
                    f = np.r_[self.E[e] @ f[:3], self.E[e] @ f[3:]]
                t = num(q["t"], "position", 0, 1)
                self.mp[c].append((e, t, f))
                k = int(round(t * (NS - 1)))
                if 0 < k < NS - 1 and 0 < t < 1:
                    xs[e, k] = t
            for q in items(r.get("thermal", []), "thermal loads", 200000):
                self.th[c, self._mem(q)] += num(q["delta_k"], "temperature change", -2000, 2000)
            for q in items(r.get("settlement", []), "settlements", 20000):
                i = self.ix[q["node"]]
                u = np.array(vector(q["u"], 6, "settlement", -10, 10))
                require(not np.any((u != 0) & ~self.fix[i]), "Settlement needs a restrained coordinate")
                self.U0[6 * i : 6 * i + 6, c] = u
            for q in items(r.get("pressure", []), "plate pressures", 200000):
                self._pressure(c, q)
        self.xs = np.sort(xs, axis=1)
        for k, f in self.combos.items():
            for q in f:
                require(q in self.cases or q.startswith("RS"), f"combination {k}: unknown case {q}")

    def _mem(self, q: dict) -> int:
        require(q["member"] in self.mix, "Load on unknown member")
        return self.mix[q["member"]]

    def _line(self, c: int, q: dict, a: float, b: float, qa: list, qb: list) -> None:
        e = self._mem(q)
        require(b > a, "Load interval must have length")
        va, vb = np.array(vector(qa, 3, "line load")), np.array(vector(qb, 3, "line load"))
        if q.get("system", "global") == "global":
            va, vb = self.E[e] @ va, self.E[e] @ vb
        self.ml[c].append((e, a, b, va, vb))

    def _gravity(self, c: int, g: np.ndarray) -> None:
        w = self.prop[:, 8] * self.prop[:, 2]
        loc = self.E @ g
        for e in np.flatnonzero(w > 0):
            self.ml[c].append((e, 0.0, 1.0, w[e] * loc[e], w[e] * loc[e]))
        if len(self.sids):
            f = (self.srho * self.svol / 8)[:, None, None] * g
            np.add.at(
                self.F[:, c],
                6 * self.scon[:, :, None] + np.arange(3),
                np.broadcast_to(f, (*self.scon.shape, 3)),
            )
        if len(self.tri):
            f = (self.tmat[3] * self.tmat[2] * self.tA * self.tw / 3)[:, None, None] * g
            np.add.at(
                self.F[:, c],
                6 * self.tri[:, :, None] + np.arange(3),
                np.broadcast_to(f, (*self.tri.shape, 3)),
            )

    def _pressure(self, c: int, q: dict) -> None:
        obj(q, ("plate", "p", "direction"), ("plate", "p"), "pressure")
        require(q["plate"] in self.pix, "Pressure on unknown plate")
        s = np.flatnonzero(self.town == self.pix[q["plate"]])
        p = num(q["p"], "pressure")
        d = q.get("direction", "normal")
        require(d in ("normal", "X", "Y", "Z"), "Pressure direction must be normal, X, Y or Z")
        v = self.tE[s, 2] if d == "normal" else np.tile(np.eye(3)["XYZ".index(d)], (len(s), 1))
        f = (p * self.tA[s] * self.tw[s] / 3)[:, None, None] * v[:, None, :]
        np.add.at(self.F[:, c], 6 * self.tri[s][:, :, None] + np.arange(3), np.broadcast_to(f, (len(s), 3, 3)))

    # ------------------------------------------------------------ stiffness

    def _stiffness(self) -> None:
        p = self.prop
        m = len(self.mids)
        if m:
            As = np.where(self.kind[:, None] == 0, p[:, 6:8], np.inf)
            with np.errstate(divide="ignore"):
                self.Kl = beam_stiffness(
                    self.L, p[:, 0], p[:, 1], p[:, 2], p[:, 3], p[:, 4], p[:, 5], As[:, 0], As[:, 1]
                )
            t = self.kind > 0
            K = np.zeros((int(t.sum()), 12, 12))
            k = p[t, 0] * p[t, 2] / self.L[t]
            K[:, 0, 0] = K[:, 6, 6] = k
            K[:, 0, 6] = K[:, 6, 0] = -k
            self.Kl[t] = K
            with np.errstate(divide="ignore"):
                self.phi = np.stack(
                    [
                        12 * p[:, 0] * p[:, 4] / (p[:, 1] * As[:, 0] * self.L**2),
                        12 * p[:, 0] * p[:, 3] / (p[:, 1] * As[:, 1] * self.L**2),
                    ],
                    1,
                )
        else:
            self.Kl = np.zeros((0, 12, 12))
            self.phi = np.zeros((0, 2))
        self.fe = np.stack([self._fixed_end(c) for c in range(len(self.cids))], 0)  # case, member, 12
        Kc, fe = self.release(self.Kl, self.fe)
        self.Kc = Kc
        self.fec = fe
        for c in range(len(self.cids)):
            np.add.at(self.F[:, c], self.mdof, np.einsum("mji,mj->mi", self.T, fe[c]))
        if len(self.tri):
            Kp = shell_stiffness(self.txy, *self.tmat[:3]) * self.tw[:, None, None]
            R = np.zeros((len(self.tri), 18, 18))
            for a in range(6):
                R[:, 3 * a : 3 * a + 3, 3 * a : 3 * a + 3] = self.tE
            self.Kpl = Kp
            self.tR = R
            self.Kp = np.swapaxes(R, 1, 2) @ Kp @ R
        self.K0 = self.assemble(self.Kc)
        self._constraints()

    def release(self, K: np.ndarray, fe: np.ndarray) -> tuple:
        """Condense released coordinates out of element stiffness and loads."""
        K = K.copy()
        fe = fe.copy()
        r = np.flatnonzero(self.rel.any(1) & (self.kind == 0))
        for d in range(12):
            s = r[self.rel[r, d]]
            if not len(s):
                continue
            k = K[s, d, d]
            ok = k > 1e-9 * np.abs(K[s]).max(axis=(1, 2))
            s, k = s[ok], k[ok]
            col = K[s, :, d] / k[:, None]
            fe[:, s] -= fe[:, s, d][:, :, None] * col[None]
            K[s] -= col[:, :, None] * K[s, d][:, None, :]
        return K, fe

    def assemble(self, Kc: np.ndarray, active: np.ndarray | None = None) -> sparse.csc_matrix:
        """Global stiffness from condensed member blocks, plates and springs."""
        N = 6 * self.n
        r, c, v = [], [], []
        if len(self.mids):
            Kg = np.swapaxes(self.T, 1, 2) @ Kc @ self.T
            if active is not None:
                Kg = Kg * active[:, None, None]
            r.append(np.repeat(self.mdof, 12, axis=1).ravel())
            c.append(np.tile(self.mdof, (1, 12)).ravel())
            v.append(Kg.ravel())
        if len(self.tri):
            r.append(np.repeat(self.tdof, 18, axis=1).ravel())
            c.append(np.tile(self.tdof, (1, 18)).ravel())
            v.append(self.Kp.ravel())
        if len(self.sids):
            r.append(np.repeat(self.sdof, 24, axis=1).ravel())
            c.append(np.tile(self.sdof, (1, 24)).ravel())
            v.append(self.Ks.ravel())
        d = np.arange(N)
        r.append(d)
        c.append(d)
        v.append(self.spring.ravel())
        return sparse.coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(N, N)).tocsc()

    def _constraints(self) -> None:
        """Map independent unknowns to all coordinates (supports, diaphragms, unused)."""
        N = 6 * self.n
        fixed = self.fix.ravel().copy()
        dia = np.abs(self.K0).max(axis=0).toarray().ravel()
        loaded = np.any(self.F != 0, axis=1)
        idle = (dia <= 1e-12 * dia.max()) & ~fixed
        require(not np.any(idle & loaded), "A load acts on a coordinate that nothing resists")
        keep = ~fixed & ~idle
        r, c, v = [], [], []
        p = [k for k in range(3) if k != self.up]
        sg = 1.0 if self.up == 2 else -1.0  # rotation about up: u = -s*(x2), v = +s*(x1)
        extra = 0
        dep = []
        self.center = []
        for _, a in self.dia:
            x0 = self.X[a].mean(0)
            self.center.append(x0)
            for q in range(2):
                dep.append(6 * a + p[q])
                r.append(6 * a + p[q])
                c.append(np.full(len(a), N + extra + q))
                v.append(np.ones(len(a)))
                other = self.X[a, p[1 - q]] - x0[p[1 - q]]
                r.append(6 * a + p[q])
                c.append(np.full(len(a), N + extra + 2))
                v.append((-sg if q == 0 else sg) * other)
            dep.append(6 * a + 3 + self.up)
            r.append(6 * a + 3 + self.up)
            c.append(np.full(len(a), N + extra + 2))
            v.append(np.ones(len(a)))
            extra += 3
        if dep:
            keep[np.concatenate(dep)] = False
        i = np.flatnonzero(keep)
        r.append(i)
        c.append(i)
        v.append(np.ones(len(i)))
        C = sparse.csc_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(N, N + extra))
        cols = np.r_[i, np.arange(N, N + extra)]
        self.C = C[:, cols].tocsc()
        require(self.C.shape[1] > 0, "Every coordinate is restrained")

    # ------------------------------------------------------------ member loads

    def _shape(self, t: np.ndarray, L: np.ndarray, ph: np.ndarray) -> tuple:
        """Shear-flexible deflection and slope shapes for one bending plane."""
        d = 1 + ph
        w = (
            np.stack(
                [
                    1 - 3 * t**2 + 2 * t**3 + ph * (1 - t),
                    L * (t - 2 * t**2 + t**3 + ph / 2 * (t - t**2)),
                    3 * t**2 - 2 * t**3 + ph * t,
                    L * (-(t**2) + t**3 - ph / 2 * (t - t**2)),
                ]
            )
            / d
        )
        r = (
            np.stack(
                [
                    6 * (t**2 - t) / L,
                    1 - 4 * t + 3 * t**2 + ph * (1 - t),
                    6 * (t - t**2) / L,
                    3 * t**2 - 2 * t + ph * t,
                ]
            )
            / d
        )
        return w, r

    def _fixed_end(self, c: int) -> np.ndarray:
        """Work-equivalent local end loads of one case."""
        fe = np.zeros((len(self.mids), 12))
        if self.ml[c]:
            e = np.array([q[0] for q in self.ml[c]])
            a, b = np.array([q[1] for q in self.ml[c]]), np.array([q[2] for q in self.ml[c]])
            qa, qb = np.array([q[3] for q in self.ml[c]]), np.array([q[4] for q in self.ml[c]])
            L = self.L[e]
            ph = np.where(self.kind[e][:, None] == 0, self.phi[e], 0.0)
            for g, wt in zip(*np.polynomial.legendre.leggauss(4), strict=True):
                s = (g + 1) / 2
                t = a + s * (b - a)
                q = (qa * (1 - s)[..., None] + qb * s if np.ndim(s) else qa * (1 - s) + qb * s) * (
                    wt / 2 * (b - a) * L
                )[:, None]
                f = np.zeros((len(e), 12))
                f[:, 0], f[:, 6] = q[:, 0] * (1 - t), q[:, 0] * t
                tr = self.kind[e] > 0
                for ax, rr, sg, k in ((1, 5, 1, 0), (2, 4, -1, 1)):
                    w, _ = self._shape(t, L, ph[:, k])
                    w = np.where(tr, np.stack([1 - t, 0 * t, t, 0 * t]), w)
                    f[:, ax] += w[0] * q[:, ax]
                    f[:, rr] += sg * w[1] * q[:, ax]
                    f[:, ax + 6] += w[2] * q[:, ax]
                    f[:, rr + 6] += sg * w[3] * q[:, ax]
                np.add.at(fe, e, f)
        for e, t, f in self.mp[c]:
            g = np.zeros(12)
            g[[0, 6, 3, 9]] = f[0] * (1 - t), f[0] * t, f[3] * (1 - t), f[3] * t
            if self.kind[e]:
                g[[1, 7, 2, 8]] = f[1] * (1 - t), f[1] * t, f[2] * (1 - t), f[2] * t
            else:
                for ax, rr, sg, k in ((1, 5, 1, 0), (2, 4, -1, 1)):
                    w, r = self._shape(np.float64(t), self.L[e], self.phi[e, k])
                    g[[ax, rr, ax + 6, rr + 6]] += np.array([1, sg, 1, sg]) * w * f[ax]
                    g[[ax, rr, ax + 6, rr + 6]] += np.array([1, sg, 1, sg]) * r * sg * f[rr]
            fe[e] += g
        if np.any(self.th[c]):
            N = self.prop[:, 0] * self.prop[:, 2] * self.prop[:, 9] * self.th[c]
            fe[:, 0] -= N
            fe[:, 6] += N
        return fe

    def geometric(self, N: np.ndarray) -> np.ndarray:
        """Consistent beam geometric stiffness for tension N."""
        L = self.L
        K = np.zeros((len(L), 12, 12))
        k = N / L
        t = self.kind > 0
        for ax, rr, sg in ((1, 5, 1.0), (2, 4, -1.0)):
            for i, j, v in (
                (ax, ax, np.where(t, 1, 1.2) * k),
                (ax + 6, ax + 6, np.where(t, 1, 1.2) * k),
                (ax, ax + 6, -np.where(t, 1, 1.2) * k),
                (ax, rr, sg * 0.1 * N * ~t),
                (ax, rr + 6, sg * 0.1 * N * ~t),
                (ax + 6, rr, -sg * 0.1 * N * ~t),
                (ax + 6, rr + 6, -sg * 0.1 * N * ~t),
                (rr, rr, 2 / 15 * N * L * ~t),
                (rr + 6, rr + 6, 2 / 15 * N * L * ~t),
                (rr, rr + 6, -N * L / 30 * ~t),
            ):
                K[:, i, j] += v
                if i != j:
                    K[:, j, i] += v
        return K


def is_production(model: object) -> bool:
    """True when a model needs the production engine rather than the compact one."""
    if not isinstance(model, dict):
        return False
    if any(k in model for k in ("up", "plates", "solids", "diaphragms", "design", "groups", "grids", "physical")):
        return True
    rows = lambda k: [r for r in model.get(k, []) if isinstance(r, dict)] if isinstance(model.get(k, []), list) else []
    if len(rows("nodes")) > 2000 or len(rows("members")) > 4000 or any("profile" in r for r in rows("sections")):
        return True
    return any({"beta", "offset_i", "offset_j"} & set(r) or r.get("kind") in KINDS[2:] for r in rows("members"))


def production_model(model: dict) -> dict:
    """Validate a production model and fill the defaults the editor relies on."""
    ProModel(model)
    return {
        **model,
        "name": model.get("name", "Model"),
        "units": "SI",
        "up": model.get("up", "Z"),
        "nodes": [{"fix": [False] * 6, "mass_kg": 0, **r} for r in model["nodes"]],
        "members": [{"kind": "frame", **r} for r in model.get("members", [])],
        "combinations": model.get("combinations", []),
    }


class ProAnalysis:
    """Solutions, member actions and envelopes for a production model."""

    def __init__(self, model: dict | ProModel) -> None:
        self.m = model if isinstance(model, ProModel) else ProModel(model)
        self.lu = self._factor(self.m.K0)
        self.U = self._solve(self.lu, self.m.K0, self.m.F, self.m.U0)
        self.spectra: dict = {}
        self.modes: dict | None = None

    def _dynamic(self) -> None:
        """Stiffness for vibration."""
        self.Kdyn, self.ludyn = self.m.K0, self.lu
        if np.any(self.m.kind > 1):
            # A one-way member works for half of each vibration cycle: a crossed pair acts as one brace.
            self.Kdyn = self.m.assemble(self.m.Kc, np.where(self.m.kind > 1, 0.5, 1.0))
            self.ludyn = self._factor(self.Kdyn)

    def _factor(self, K: sparse.csc_matrix) -> object:
        C = self.m.C
        A = (C.T @ K @ C).tocsc()
        d = np.sqrt(np.maximum(np.abs(A.diagonal()), 1e-300))
        S = sparse.diags(1 / d)
        B = (S @ A @ S).tocsc()
        try:
            # Diagonal pivots only: the factor signs then count negative eigenvalues (Sylvester).
            lu = splu(B, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
        except RuntimeError as exc:
            raise ModelError("Structure is unstable: a mechanism or missing support was found") from exc
        u = np.abs(lu.U.diagonal())
        if u.min() < 1e-11 * u.max():
            k = int(np.argmin(u))
            j = int(np.flatnonzero(lu.perm_c == k)[0]) if len(lu.perm_c) else 0
            row = self.m.C[:, j].nonzero()[0]
            at = f" near node {self.m.ids[row[0] // 6]}" if len(row) else ""
            raise ModelError("Structure is unstable: a mechanism or missing support was found" + at)
        if np.array_equal(lu.perm_r, lu.perm_c):
            neg = int(np.sum(lu.U.diagonal() < 0))
        else:  # a row swap hides the inertia, so ask for the lowest eigenvalue directly
            neg = (
                int(
                    eigsh(
                        B,
                        k=1,
                        v0=np.random.default_rng(1).random(B.shape[0]),
                        which="SA",
                        return_eigenvectors=False,
                        tol=1e-3,
                    )[0]
                    < 0
                )
                if B.shape[0] > 2
                else int(np.linalg.eigvalsh(B.toarray())[0] < 0)
            )
        return lu, d, B, neg

    def _solve(self, fac: tuple, K: sparse.csc_matrix, F: np.ndarray, U0: np.ndarray) -> np.ndarray:
        lu, d, B, _ = fac
        C = self.m.C
        b = (C.T @ (F - K @ U0)) / d[:, None]
        x = lu.solve(b)
        for _ in range(2):
            x = x + lu.solve(b - B @ x)
        return C @ (x / d[:, None]) + U0

    # ------------------------------------------------------------ actions

    def end_forces(self, U: np.ndarray, fe: np.ndarray, K: np.ndarray | None = None) -> np.ndarray:
        """Local end forces (member, 12) for one displacement field."""
        m = self.m
        d = np.einsum("mij,mj->mi", m.T, U[m.mdof])
        return np.einsum("mij,mj->mi", m.Kc if K is None else K, d) - fe

    def _sag(self, fe: np.ndarray, loads: list) -> tuple:
        """Deflection of each member under its own loads with both ends held, in local y and z."""
        m = self.m
        S = self.stations(-fe, loads)
        h = np.diff(m.xs, axis=1) * m.L[:, None]
        out, slope = [], []
        for comp, col, sg, sh in ((5, 4, 1.0, 1), (4, 3, -1.0, 2)):
            GA = np.where(m.kind == 0, m.prop[:, 1] * m.prop[:, 5 + sh], np.inf)[:, None]
            v = S[:, :, sh] / GA
            k = sg * S[:, :, comp] / (m.prop[:, 0] * m.prop[:, col])[:, None]
            th = np.concatenate([np.zeros((len(k), 1)), np.cumsum((k[:, 1:] + k[:, :-1]) / 2 * h, 1)], 1)
            inc = th[:, :-1] * h + (k[:, :-1] / 3 + k[:, 1:] / 6) * h * h + (v[:, 1:] + v[:, :-1]) / 2 * h
            w = np.concatenate([np.zeros((len(k), 1)), np.cumsum(inc, 1)], 1)
            # Remove the small trapezoid drift so that both ends stay at zero.
            x = m.xs
            out.append(w - w[:, -1:] * x**2 * (3 - 2 * x))
            slope.append(th - w[:, -1:] * 6 * x * (1 - x) / m.L[:, None])
        return tuple(out), tuple(slope)

    def _beam_column(self, N: np.ndarray, sf: float, sag: tuple, slope: tuple) -> tuple:
        """Exact-converging member stiffness with axial force ``N`` (tension positive).

        Every frame member is divided at its stations and condensed back to its two ends, so that bowing
        between the nodes and its effect on the end moments are included. ``sag`` and ``slope`` describe the
        held member under its own loads. Returns stiffness, extra end loads and data to recover deflections.
        """
        m = self.m
        n, fr = len(N), m.kind == 0
        K, fe, keep = m.Kl * sf, np.zeros((n, 12)), []
        K[~fr] += m.geometric(N)[~fr]
        h = np.diff(m.xs, axis=1) * m.L[:, None]
        for ax, rr, sg, k, col in ((1, 5, 1.0, 0, 4), (2, 4, -1.0, 1, 3)):
            EI = (sf * m.prop[:, 0] * m.prop[:, col])[:, None]
            require(
                np.all((N > -4 * np.pi**2 * EI[:, 0] / m.L**2 * 0.999) | ~fr),
                "Second-order analysis: the load exceeds the elastic critical load of a member",
            )
            ph = np.where(fr, m.phi[:, k], 0)[:, None] * (m.L[:, None] / h) ** 2
            q, T = EI / (h**3 * (1 + ph)), N[:, None] / h
            Z = np.zeros_like(h)
            E = np.array(
                [
                    [12 + Z, 6 * h, -12 + Z, 6 * h],
                    [6 * h, (4 + ph) * h**2, -6 * h, (2 - ph) * h**2],
                    [-12 + Z, -6 * h, 12 + Z, -6 * h],
                    [6 * h, (2 - ph) * h**2, -6 * h, (4 + ph) * h**2],
                ]
            )
            g = np.array(
                [
                    [1.2 + Z, h / 10, -1.2 + Z, h / 10],
                    [h / 10, 2 / 15 * h**2, -h / 10, -(h**2) / 30],
                    [-1.2 + Z, -h / 10, 1.2 + Z, -h / 10],
                    [h / 10, -(h**2) / 30, -h / 10, 2 / 15 * h**2],
                ]
            )
            A, G = np.zeros((n, 2 * NS, 2 * NS)), np.zeros((n, 2 * NS, 2 * NS))
            for e in range(NS - 1):
                i = slice(2 * e, 2 * e + 4)
                ge = np.moveaxis(g[:, :, :, e] * T[:, e], 2, 0)
                A[:, i, i] += np.moveaxis(E[:, :, :, e] * q[:, e], 2, 0) + ge
                G[:, i, i] += ge
            u0 = np.stack([sag[k], slope[k]], 2).reshape(n, -1)
            r = -np.einsum("mij,mj->mi", G, u0)
            o, c = [0, 1, 2 * NS - 2, 2 * NS - 1], np.arange(2, 2 * NS - 2)
            X = np.linalg.solve(A[:, c][:, :, c], np.concatenate([A[:, c][:, :, o], r[:, c, None]], 2))
            B = A[:, o][:, :, o] - A[:, o][:, :, c] @ X[:, :, :4]
            f = r[:, o] - np.einsum("mij,mj->mi", A[:, o][:, :, c], X[:, :, 4])
            d, s = [ax, rr, ax + 6, rr + 6], np.array([1, sg, 1, sg])
            B, f = B * s[:, None] * s, f * s
            for a in range(4):
                fe[fr, d[a]] = f[fr, a]
                for b in range(4):
                    K[fr, d[a], d[b]] = B[fr, a, b]
            keep.append((d, s, X[:, ::2], sag[k]))
        return K, fe, keep

    @staticmethod
    def _bow(keep: list, d: np.ndarray) -> tuple:
        """Total deflection at the stations for the local end displacements ``d``."""
        out = []
        for c, s, X, w0 in keep:
            e = d[:, c] * s
            w = w0.copy()
            w[:, 0] += e[:, 0]
            w[:, -1] += e[:, 2]
            w[:, 1:-1] += X[:, :, 4] - np.einsum("mij,mj->mi", X[:, :, :4], e)
            out.append(w)
        return tuple(out)

    def stations(self, f: np.ndarray, loads: list, defl: tuple | None = None) -> np.ndarray:
        """Section actions N, Vy, Vz, T, My, Mz at stations; tension positive."""
        m = self.m
        x = m.xs * m.L[:, None]
        S = np.repeat(-f[:, None, :6], NS, axis=1)
        S[:, :, 4] -= x * f[:, 2:3]
        S[:, :, 5] += x * f[:, 1:2]
        for fac, ml, mp in loads:
            if ml:
                e = np.array([q[0] for q in ml])
                a, b = np.array([q[1] for q in ml])[:, None], np.array([q[2] for q in ml])[:, None]
                qa, qb = np.array([q[3] for q in ml]), np.array([q[4] for q in ml])
                L = m.L[e][:, None]
                t = m.xs[e]
                s = np.clip((t - a) / (b - a), 0, 1)
                w = (b - a) * L
                R0 = w[..., None] * (qa[:, None] * (s - s * s / 2)[..., None] + qb[:, None] * (s * s / 2)[..., None])
                # First moment of the applied part about the section.
                arm = (t - a) * L
                R1 = w[..., None] * (
                    qa[:, None] * (arm * (s - s * s / 2) - w * (s * s / 2 - s**3 / 3))[..., None]
                    + qb[:, None] * (arm * s * s / 2 - w * s**3 / 3)[..., None]
                )
                D = np.zeros((len(e), NS, 6))
                D[..., :3] = -R0
                D[..., 4] = -R1[..., 2]
                D[..., 5] = R1[..., 1]
                np.add.at(S, e, fac * D)
            for e, t, p in mp:
                on = m.xs[e] > t - 1e-12 if t < 1 else m.xs[e] > 2
                arm = (m.xs[e] - t) * m.L[e]
                D = np.zeros((NS, 6))
                D[:] = -p
                D[:, 4] -= arm * p[2]
                D[:, 5] += arm * p[1]
                S[e] += fac * D * on[:, None]
        if defl is not None:  # member curvature effect of axial force
            for w, comp in zip(defl, (5, 4), strict=True):
                rel = (w - w[:, :1]) * (m.kind == 0)[:, None]
                S[:, :, comp] += (1 if comp == 4 else -1) * f[:, 0:1] * rel
        return S

    def case_actions(self, c: int) -> np.ndarray:
        """Member station actions for one primary case."""
        if not hasattr(self, "_ca"):
            self._ca: dict = {}
        if c not in self._ca:
            m = self.m
            f = self.end_forces(self.U[:, c], m.fec[c])
            self._ca[c] = self.stations(f, [(1.0, m.ml[c], m.mp[c])]).astype(np.float32)
        return self._ca[c]

    # ------------------------------------------------------------ combinations

    def linear_ok(self, second_order: bool) -> bool:
        """True when superposition of primary cases is valid."""
        return not second_order and not np.any(self.m.kind > 1)

    def combine(self, name: str, second_order: bool = False, stiffness_factor: float = 1.0, tol: float = 1e-5) -> list:
        """Results of a case or combination; spectrum terms give +/- variants."""
        m = self.m
        fac = m.combos.get(name) or {name: 1.0}
        rs = {k: v for k, v in fac.items() if k not in m.cases}
        st = [(m.cids.index(k), v) for k, v in fac.items() if k in m.cases]
        for k in rs:
            require(k in self.spectra, f"Spectrum result {k} has not been calculated")
        info: dict = {"iterations": 0}
        if self.linear_ok(second_order):
            U = sum((v * self.U[:, c] for c, v in st), np.zeros(6 * m.n))
            S = sum((v * self.case_actions(c) for c, v in st), np.zeros((len(m.mids), NS, 6)))
        else:
            U, S, info = self._nonlinear(st, second_order, stiffness_factor, tol)
        if not rs:
            return [{"id": name, "U": U, "S": S, **info}]
        parts = {"static_U": U, "spectra": [(abs(v), k) for k, v in rs.items()]}
        dU = sum(abs(v) * self.spectra[k]["U"] for k, v in rs.items())
        dS = sum(abs(v) * self.spectra[k]["S"] for k, v in rs.items())
        return [
            {
                "id": f"{name}{t}",
                "U": U + s * dU,
                "S": self._one_way(S + s * dS),
                "spectrum": True,
                **parts,
                **info,
            }
            for t, s in (("(+)", 1), ("(-)", -1))
        ]

    def _one_way(self, S: np.ndarray) -> np.ndarray:
        """Remove compression from tension-only members and tension from compression-only members."""
        k = self.m.kind
        if np.any(k > 1):
            S[k == 2, :, 0] = np.maximum(S[k == 2, :, 0], 0)
            S[k == 3, :, 0] = np.minimum(S[k == 3, :, 0], 0)
        return S

    def respond(self, r: dict, fn: object) -> tuple:
        """Static value and spectral amplitude of a linear quantity ``fn(U)`` for one result.

        Combined spectral displacements have no signs, so forces must never be computed from them.
        The quantity is evaluated for every modal field and then combined.
        """
        if not r.get("spectrum"):
            q = fn(r["U"])
            return q, np.zeros_like(q)
        if not hasattr(self, "_rc"):
            self._rc: dict = {}
        q = fn(r["static_U"])
        amp = np.zeros_like(q)
        for v, k in r["spectra"]:
            key = (k, getattr(fn, "__name__", "?"), id(getattr(fn, "__func__", fn)))
            if key not in self._rc:
                H = self.spectra[k]["fields"].T
                self._rc[key] = np.sqrt(sum(fn(h) ** 2 for h in H if np.abs(h).max() > 0))
            amp = amp + v * self._rc[key]
        return q, amp

    def _nonlinear(self, st: list, second: bool, sf: float, tol: float) -> tuple:
        m = self.m
        F = sum((v * m.F[:, c] for c, v in st), np.zeros(6 * m.n))
        U0 = sum((v * m.U0[:, c] for c, v in st), np.zeros(6 * m.n))
        fe0 = sum((v * m.fe[c] for c, v in st), np.zeros((len(m.mids), 12)))
        # Rebuild member loads after releases with the current element stiffness.
        base = F - self._scatter(sum((v * m.fec[c] for c, v in st), np.zeros_like(fe0)))
        act = np.ones(len(m.mids))
        N = np.zeros(len(m.mids))
        one = m.kind > 1
        reduce = m.Kl * sf
        seen: set = set()
        loads = [(v, m.ml[c], m.mp[c]) for c, v in st]
        sag, slope = self._sag(fe0, loads) if second else (None, None)
        if second:
            sag, slope = tuple(q / sf for q in sag), tuple(q / sf for q in slope)
        for it in range(1, 61):
            K, add, bow = self._beam_column(N, sf, sag, slope) if second else (reduce, 0.0, None)
            full = fe0 + add
            Kc, fe = m.release(K, full[None])
            fe = fe[0]
            A = m.assemble(Kc, act)
            if sf != 1.0 and len(m.tri):
                A = A + (sf - 1.0) * self._plates_only()
            fac = self._factor(A)
            if second and fac[3]:
                raise ModelError("Second-order analysis: the load exceeds the elastic critical load")
            U = self._solve(fac, A, (base + self._scatter(fe * act[:, None]))[:, None], U0[:, None])[:, 0]
            f = self.end_forces(U, fe, Kc) * act[:, None]
            new = f[:, 6]
            d = np.einsum("mij,mj->mi", m.T, U[m.mdof])
            ext = d[:, 6] - d[:, 0]
            want = act.copy()
            want[(m.kind == 2) & (act > 0) & (new < -1e-9 * np.abs(new).max())] = 0
            want[(m.kind == 3) & (act > 0) & (new > 1e-9 * np.abs(new).max())] = 0
            want[(m.kind == 2) & (act == 0) & (ext > 0)] = 1
            want[(m.kind == 3) & (act == 0) & (ext < 0)] = 1
            same = np.array_equal(want, act)
            key = want[one].tobytes()
            if not same and key in seen and it > 12:  # break cycling: keep members switched off
                want = np.minimum(want, act)
            seen.add(key)
            change = np.abs(new - N).max() / max(np.abs(new).max(), 1e-12) if len(N) else 0.0
            N, act = new, want
            if same and (not second or change < tol):
                break
        else:
            raise ModelError("Second-order or one-way member iteration did not converge")
        if second:  # a released end turns on its own, not with the node
            for e in np.flatnonzero(m.rel.any(1) & (m.kind == 0)):
                q = np.flatnonzero(m.rel[e] & (np.diag(K[e]) > 1e-9 * np.abs(K[e]).max()))
                o = np.setdiff1d(np.arange(12), q)
                d[e, q] = np.linalg.lstsq(K[e][np.ix_(q, q)], full[e, q] - K[e][np.ix_(q, o)] @ d[e, o], rcond=None)[0]
            S = self.stations(f, loads, self._bow(bow, d))
        else:
            S = self.stations(f, loads)
        S[act == 0] = 0
        return U, S, {"iterations": it, "inactive_members": [m.mids[i] for i in np.flatnonzero(act == 0)]}

    def _scatter(self, fe: np.ndarray) -> np.ndarray:
        out = np.zeros(6 * self.m.n)
        np.add.at(out, self.m.mdof, np.einsum("mji,mj->mi", self.m.T, fe))
        return out

    def _plates_only(self) -> sparse.csc_matrix:
        m = self.m
        N = 6 * m.n
        return sparse.coo_matrix(
            (m.Kp.ravel(), (np.repeat(m.tdof, 18, axis=1).ravel(), np.tile(m.tdof, (1, 18)).ravel())),
            shape=(N, N),
        ).tocsc()

    def reactions(self, U: np.ndarray, F: np.ndarray, K: sparse.csc_matrix | None = None) -> np.ndarray:
        """Support reactions including springs (node, 6)."""
        m = self.m
        R = ((m.K0 if K is None else K) @ U - F).reshape(-1, 6)
        sp = -m.spring * U.reshape(-1, 6)
        return np.where(m.fix, R, 0.0) + sp

    # ------------------------------------------------------------ dynamics

    def mass(self, source: list | None = None) -> np.ndarray:
        """Lumped translational nodal mass from self weight and load cases."""
        m = self.m
        M = m.mass0.copy()
        w = m.prop[:, 8] * m.prop[:, 2] * m.L / 2
        np.add.at(M, m.conn, w[:, None])
        if len(m.tri):
            np.add.at(M, m.tri, (m.tmat[3] * m.tmat[2] * m.tA * m.tw / 3)[:, None])
        if len(m.sids):
            np.add.at(M, m.scon, (m.srho * m.svol / 8)[:, None])
        for r in source or []:
            require(r["case"] in m.cases, "Mass source refers to an unknown case")
            f = m.F[:, m.cids.index(r["case"])].reshape(-1, 6)[:, m.up]
            g = m.cases[r["case"]].get("gravity", [0, 0, 0])[m.up]
            own = np.zeros(m.n)
            if g:  # self weight is already counted
                np.add.at(own, m.conn, (w * g)[:, None])
                if len(m.tri):
                    np.add.at(own, m.tri, (m.tmat[3] * m.tmat[2] * m.tA * m.tw / 3 * g)[:, None])
                if len(m.sids):
                    np.add.at(own, m.scon, (m.srho * m.svol / 8 * g)[:, None])
            M += np.maximum(-(f - own) / G0, 0) * num(r.get("factor", 1), "mass factor", 0, 10)
        require(M.sum() > 0, "Dynamic analysis needs mass")
        return M

    def modal(self, count: int, source: list | None = None) -> dict:
        """Lowest vibration modes with participation in the three directions."""
        m = self.m
        self._dynamic()
        lu, d, _, _ = self.ludyn
        C = m.C
        M = self.mass(source)
        diag = np.zeros((m.n, 6))
        diag[:, :3] = M[:, None]
        Mr = (C.T @ sparse.diags(diag.ravel()) @ C).tocsc()
        n = Mr.shape[0]
        rank = int(np.sum(Mr.diagonal() > 1e-12 * Mr.diagonal().max()))
        k = min(integer(count, "mode count", 1, 300), max(rank - 1, 1), max(n - 2, 1))
        Kr = C.T @ self.Kdyn @ C
        inv = LinearOperator((n, n), matvec=lambda x: lu.solve(x.ravel() / d) / d)
        if n < 60:
            from scipy.linalg import eigh

            mu, V = eigh(Mr.toarray(), Kr.toarray())
            mu, V = mu[-k:], V[:, -k:]
        else:
            mu, V = eigsh(
                Mr, k=k, M=Kr.tocsc(), Minv=inv, v0=np.random.default_rng(1).random(Mr.shape[0]), which="LA", tol=1e-9
            )
        s = np.argsort(-mu)
        mu, V = np.maximum(mu[s], 1e-300), V[:, s]
        w = 1 / np.sqrt(mu)
        V = V / np.sqrt(np.einsum("ij,ij->j", V, Mr @ V))
        P = C @ V
        gam = np.stack([np.einsum("ij,i->j", P.reshape(m.n, 6, -1)[:, a], M) for a in range(3)])
        eff = np.array([M[~m.fix[:, a]].sum() for a in range(3)])
        self.modes = {
            "w": w,
            "P": P,
            "gamma": gam,
            "mass": M,
            "effective": gam**2 / np.maximum(eff, 1e-300)[:, None],
        }
        return self.modes

    def response_spectrum(
        self,
        name: str,
        direction: list,
        periods: list,
        acceleration: list,
        damping: float = 0.05,
        method: str = "CQC",
        scale: float = 1.0,
    ) -> dict:
        """Modal combination of displacements and member actions for one direction."""
        require(self.modes is not None, "Run the modal analysis first")
        require(isinstance(name, str) and name.startswith("RS"), "Spectrum names start with RS")
        q = self.modes
        T = 2 * np.pi / q["w"]
        p, a = (
            np.array(vector(periods, len(periods), "periods", 0, 1000)),
            np.array(vector(acceleration, len(acceleration), "spectral acceleration", 0, 1000)),
        )
        require(len(p) == len(a) >= 2 and np.all(np.diff(p) > 0), "Spectrum needs increasing periods")
        r = np.array(vector(direction, 3, "direction", -1, 1))
        r = r / np.linalg.norm(r)
        Sa = np.interp(T, p, a) * scale
        g = r @ q["gamma"]
        amp = g * Sa / q["w"] ** 2
        z = num(damping, "damping", 1e-4, 0.5)
        if method == "CQC":
            b = q["w"][:, None] / q["w"][None]
            rho = 8 * z * z * (1 + b) * b**1.5 / ((1 - b * b) ** 2 + 4 * z * z * b * (1 + b) ** 2)
        else:
            require(method == "SRSS", "Combination must be CQC or SRSS")
            rho = np.eye(len(T))
        ev, Q = np.linalg.eigh(rho)
        H = Q * np.sqrt(np.maximum(ev, 0))  # rho = H H^T: responses become sums of squares
        F = (q["P"] * amp) @ H
        m = self.m
        U2 = np.sum(F**2, axis=1)
        S2 = np.zeros((len(m.mids), NS, 6))
        zero = np.zeros((len(m.mids), 12))
        for k in range(F.shape[1]):
            if np.abs(F[:, k]).max() > 0:
                S2 += self.stations(self.end_forces(F[:, k], zero), []) ** 2
        Vb = g * g * Sa
        V = float(np.sqrt(max(Vb @ rho @ Vb, 0)))
        out = {
            "U": np.sqrt(U2),
            "S": np.sqrt(S2),
            "fields": F,
            "base_shear_N": V,
            "Sa": Sa,
            "direction": r,
            "mass_fraction": float((r * r) @ q["effective"].sum(1)),
        }
        self.spectra[name] = out
        return out

    def buckling(self, name: str, count: int = 3) -> list:
        """Lowest elastic critical load factors of the frame for one combination."""
        m = self.m
        require(len(m.mids) > 0, "Buckling needs members")
        r = self.combine(name)[0]
        N = r["S"][:, NS // 2, 0]
        Kg, _ = m.release(m.Kl + 1e-3 * m.geometric(N), np.zeros((1, len(N), 12)))
        # Condensation is nonlinear in the load, so use its directional derivative.
        act = np.ones(len(N))
        act[[m.mix[k] for k in r.get("inactive_members", [])]] = 0
        own = -N * act * (m.kind == 0) * m.L**2 / (4 * np.pi**2 * m.prop[:, 0] * np.minimum(m.prop[:, 3], m.prop[:, 4]))
        K0 = m.assemble(m.Kc, act) if not act.all() else m.K0
        G = (m.assemble(Kg, act) - K0) * 1e3
        C = m.C
        lu, d, _, _ = self._factor(K0) if not act.all() else self.lu
        A, Kr = (C.T @ G @ C).tocsc(), (C.T @ K0 @ C).tocsc()
        n = A.shape[0]
        k = min(integer(count, "buckling modes", 1, 20), n - 2) if n > 2 else 1
        if n < 80:
            from scipy.linalg import eigh

            mu = eigh(-A.toarray(), Kr.toarray(), eigvals_only=True)
        else:
            inv = LinearOperator((n, n), matvec=lambda x: lu.solve(x.ravel() / d) / d)
            mu = eigsh(-A, k=k, M=Kr, Minv=inv, which="LA", tol=1e-8, return_eigenvectors=False)
        mu = np.sort(mu[mu > 1e-9])[::-1][:k]
        if act.all() and np.any(m.kind == 0):
            return self._refine_buckling([float(1 / v) for v in mu], N, own, count)
        return [float(1 / v) for v in mu]

    def _refine_buckling(self, first: list, N: np.ndarray, own: np.ndarray, count: int) -> list:
        """Correct one-piece member estimates by counting critical loads below a trial factor.

        The estimates are upper bounds. A held member buckles on its own at ``1/own``.
        """
        m = self.m
        zero = tuple(np.zeros((len(N), NS)) for _ in range(2))
        top = 0.995 / max(float(own.max(initial=0.0)), 1e-12)

        def below(lam: float) -> int:
            K, _, _ = self._beam_column(lam * N, 1.0, zero, zero)
            Kc, _ = m.release(K, np.zeros((1, len(N), 12)))
            try:
                return self._factor(m.assemble(Kc))[3]
            except ModelError:
                return 1

        out: list = []
        for i, up in enumerate(first or [top]):
            hi = min(up * 1.0005, top)
            if below(hi) <= i:  # governed by a member that buckles between held ends
                if up >= top and not i:
                    out.append(top / 0.995)
                break
            lo = out[-1] if out else 0.0
            while hi - lo > 2e-5 * hi:
                mid = (lo + hi) / 2
                if below(mid) > i:
                    hi = mid
                else:
                    lo = mid
            out.append(hi)
        return out or first

    def solid_stress(self, U: np.ndarray) -> np.ndarray:
        """Centroid stress of bricks: Sx Sy Sz Sxy Syz Szx."""
        m = self.m
        if not len(m.sids):
            return np.zeros((0, 6))
        return np.einsum("eij,ejk,ek->ei", m.sD, m.sB, U[m.sdof])

    def plate_actions(self, U: np.ndarray) -> np.ndarray:
        """Centroid membrane forces and moments per plate: Nx Ny Nxy Mx My Mxy."""
        m = self.m
        if not len(m.tri):
            return np.zeros((0, 6))
        d = np.einsum("mij,mj->mi", m.tR, U[m.tdof])
        E, nu, t, _ = m.tmat
        x, y = m.txy[..., 0], m.txy[..., 1]
        A2 = 2 * m.tA
        g = (
            np.stack(
                [
                    np.stack([y[:, (a + 1) % 3] - y[:, (a + 2) % 3], x[:, (a + 2) % 3] - x[:, (a + 1) % 3]], 1)
                    for a in range(3)
                ],
                1,
            )
            / A2[:, None, None]
        )
        u = d.reshape(-1, 3, 6)
        eps = np.stack(
            [
                np.sum(g[..., 0] * u[..., 0], 1),
                np.sum(g[..., 1] * u[..., 1], 1),
                np.sum(g[..., 1] * u[..., 0] + g[..., 0] * u[..., 1], 1),
            ],
            1,
        )
        # DKT slopes: corners from rotations, midsides from edge deflection.
        s = np.zeros((len(d), 6, 2))
        s[:, :3, 0], s[:, :3, 1] = -u[..., 4], u[..., 3]
        for k, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
            e = m.txy[:, j] - m.txy[:, i]
            le = np.linalg.norm(e, axis=1)[:, None]
            tn = e / le
            av = 0.5 * (s[:, i] + s[:, j])
            along = 1.5 * (u[:, j, 2] - u[:, i, 2])[:, None] / le - 0.5 * np.sum(av * tn, 1, keepdims=True)
            s[:, 3 + k] = av + (along - np.sum(av * tn, 1, keepdims=True)) * tn
        dn = [g[:, a] / 3 for a in range(3)] + [4 / 3 * (g[:, i] + g[:, j]) for i, j in ((0, 1), (1, 2), (2, 0))]
        kap = np.zeros((len(d), 3))
        for a, q in enumerate(dn):
            kap[:, 0] += q[:, 0] * s[:, a, 0]
            kap[:, 1] += q[:, 1] * s[:, a, 1]
            kap[:, 2] += q[:, 1] * s[:, a, 0] + q[:, 0] * s[:, a, 1]
        D = (E / (1 - nu**2))[:, None]

        def res(v: np.ndarray) -> np.ndarray:
            return D * np.stack([v[:, 0] + nu * v[:, 1], v[:, 1] + nu * v[:, 0], (1 - nu) / 2 * v[:, 2]], 1)

        out = np.concatenate([res(eps) * t[:, None], res(kap) * (t**3 / 12)[:, None]], 1)
        # Rotate each triangle to the first triangle's axes of the same plate, then average.
        first = np.full(len(m.pids), -1)
        for k in range(len(m.tri) - 1, -1, -1):
            first[m.town[k]] = k
        ax = m.tE[first[m.town], 0]
        cs = np.sum(m.tE[:, 0] * ax, 1)
        sn = np.sum(np.cross(m.tE[:, 0], ax) * m.tE[:, 2], 1)
        for b in (0, 3):
            p, q, r = out[:, b].copy(), out[:, b + 1].copy(), out[:, b + 2].copy()
            out[:, b] = p * cs**2 + q * sn**2 + 2 * r * sn * cs
            out[:, b + 1] = p * sn**2 + q * cs**2 - 2 * r * sn * cs
            out[:, b + 2] = (q - p) * sn * cs + r * (cs**2 - sn**2)
        acc = np.zeros((len(m.pids), 6))
        w = m.tw * m.tA
        np.add.at(acc, m.town, out * w[:, None])
        tot = np.bincount(m.town, w, len(m.pids))
        return acc / tot[:, None]


COMP = ("N", "Vy", "Vz", "T", "My", "Mz")


def run_analysis(model: dict, options: dict | None = None) -> tuple:
    """Shared driver: returns the analysis object, combination results and summary."""
    o = obj(
        options or {},
        ("second_order", "stiffness_factor", "modes", "mass_source", "spectra", "cases", "detail"),
        (),
        "analysis options",
    )
    A = ProAnalysis(model)
    m = A.m
    summary: dict = {
        "nodes": m.n,
        "members": len(m.mids),
        "plates": len(m.pids),
        "free_coordinates": m.C.shape[1],
        "diaphragms": len(m.dia),
    }
    if o.get("modes") or o.get("spectra"):
        q = A.modal(o.get("modes", 12), o.get("mass_source"))
        summary["modal"] = [
            {
                "mode": i + 1,
                "period_s": 2 * np.pi / w,
                "frequency_hz": w / (2 * np.pi),
                "mass_fraction": q["effective"][:, i],
                "cumulative": q["effective"][:, : i + 1].sum(1),
            }
            for i, w in enumerate(q["w"])
        ]
        for s in items(o.get("spectra", []), "spectra", 12):
            r = A.response_spectrum(
                s["id"],
                s["direction"],
                s["periods"],
                s["acceleration"],
                s.get("damping", 0.05),
                s.get("method", "CQC"),
                num(s.get("scale", 1), "scale", 0, 1e6),
            )
            summary.setdefault("spectra", {})[s["id"]] = {
                "base_shear_N": r["base_shear_N"],
                "mass_fraction_captured": r["mass_fraction"],
                "enough_modes": r["mass_fraction"] >= 0.9,
            }
    second = bool(o.get("second_order", False))
    sf = num(o.get("stiffness_factor", 1), "stiffness factor", 0.1, 1)
    names = o.get("cases") or [*m.cids, *m.combos, *A.spectra]
    summary["second_order"] = second
    if second and m.combos:
        summary["first_order_cases"] = [k for k in names if k in m.cases]
    out = []
    for k in names:
        require(k in m.cases or k in m.combos or k in A.spectra, f"Unknown case {k}")
        nl = second and (k in m.combos or not m.combos)
        if k in A.spectra:
            out.append(
                {
                    "id": k,
                    "U": A.spectra[k]["U"],
                    "S": A.spectra[k]["S"],
                    "spectrum": True,
                    "static_U": np.zeros(6 * m.n),
                    "spectra": [(1.0, k)],
                    "iterations": 0,
                }
            )
        else:
            out += A.combine(k, nl, sf if nl else 1.0)
    return A, out, summary, o


def professional_analysis(model: dict, options: dict | None = None) -> dict:
    """Analyse all cases and combinations and return displacements and envelopes."""
    A, res, summary, o = run_analysis(model, options)
    m = A.m
    detail = o.get("detail", m.n <= 1500 and len(res) <= 60)
    rows = {}
    for r in res:
        u = r["U"].reshape(-1, 6)
        k = int(np.argmax(np.sum(u[:, :3] ** 2, 1)))
        row = {
            "max_nodal_translation_m": float(np.linalg.norm(u[k, :3])),
            "at_node": m.ids[k],
            "iterations": r["iterations"],
        }
        if r.get("inactive_members"):
            row["inactive_members"] = r["inactive_members"]
        if r["id"] in m.cases:
            c = m.cids.index(r["id"])
            if A.linear_ok(bool(o.get("second_order")) and not m.combos):
                R = A.reactions(r["U"], m.F[:, c])
                tot = m.F[:, c].reshape(-1, 6)
                row["applied_force_N"] = tot[:, :3].sum(0)
                row["reaction_sum_N"] = R[:, :3].sum(0)
                scale = max(np.abs(tot[:, :3]).sum(), np.abs(R[:, :3]).max(), 1e-12)
                row["relative_force_error"] = float(np.abs(tot[:, :3].sum(0) + R[:, :3].sum(0)).max() / scale)
                if detail:
                    row["reactions"] = [
                        {"node": m.ids[i], "values": R[i]} for i in np.flatnonzero(m.fix.any(1) | (m.spring > 0).any(1))
                    ]
        if detail:
            row["nodal"] = [{"id": m.ids[i], "displacement": u[i]} for i in range(m.n)]
        if len(m.pids):
            P, dP = A.respond(r, A.plate_actions)
            row["plate_extremes"] = {
                c: [float((P - dP)[:, q].min()), float((P + dP)[:, q].max())]
                for q, c in enumerate(("Nx", "Ny", "Nxy", "Mx", "My", "Mxy"))
            }
            if detail:
                row["plates"] = [
                    {"id": k, "values": P[i], **({"spectral_amplitude": dP[i]} if r.get("spectrum") else {})}
                    for i, k in enumerate(m.pids)
                ]
        if len(m.sids) and not r.get("spectrum"):
            S = A.solid_stress(r["U"])
            row["solid_extremes_Pa"] = {
                c: [float(S[:, q].min()), float(S[:, q].max())]
                for q, c in enumerate(("Sx", "Sy", "Sz", "Sxy", "Syz", "Szx"))
            }
            if detail:
                row["solids"] = [{"id": k, "values": S[i]} for i, k in enumerate(m.sids)]
        rows[r["id"]] = row
    env = []
    if len(m.mids):
        # Primary cases only when no combination was asked for; a bare spectrum acts in both senses.
        use = res if not m.combos else [r for r in res if r["id"] not in m.cases] or res
        S = np.stack([r["S"] for r in use])
        hi = S.max(2)
        lo = np.stack([(-r["S"] if r["id"] in A.spectra else r["S"]).min(1) for r in use])
        ih, il = hi.argmax(0), lo.argmin(0)
        for e, k in enumerate(m.mids):
            env.append(
                {
                    "member": k,
                    "max": {
                        c: {"value": float(hi[ih[e, q], e, q]), "case": use[ih[e, q]]["id"]} for q, c in enumerate(COMP)
                    },
                    "min": {
                        c: {"value": float(lo[il[e, q], e, q]), "case": use[il[e, q]]["id"]} for q, c in enumerate(COMP)
                    },
                }
            )
    return plain(
        {
            **summary,
            "results": rows,
            "member_envelope": env,
            "scope": "Linear elastic frames and flat plates, one-way members, rigid floor diaphragms, optional "
            "second-order effects in frames (plates keep first-order stiffness), modal and response-spectrum analysis",
        }
    )
