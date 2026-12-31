"""Model state and tangent assembly for the coupled nonlinear solver.

Global unknowns are ordered as 3N translations followed by 3N spatial spins.
One residual contains frames, shells, finite-strain solids, exact rigid links,
cohesive cracks, automatic contact, follower loads and full inertia.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from kernels.structures.coupled_contact import SurfaceContact, blocks, boundary_faces
from kernels.structures.coupled_kernels import (
    beam_stiffness,
    corotational,
    dexp_inv,
    exp_so3,
    log_so3,
    shell_stiffness,
    skew,
    solid_response,
    tet_gradients,
)
from kernels.structures.schema import indexed, items, num, obj, require, vector

NODE = (
    "id",
    "xyz",
    "fix",
    "prescribed",
    "force",
    "moment",
    "follower",
    "mass",
    "inertia",
    "velocity",
    "omega",
)
MATERIAL = (
    "id",
    "E",
    "nu",
    "rho",
    "yield_stress",
    "hardening",
    "tensile_strength",
    "fracture_energy",
)
STAB = 0.05  # share of the bulk modulus kept inside each element for pressure stability
SECTION = ("A", "Iy", "Iz", "J", "Ay", "Az")


def _nodes(row: dict, count: int, ix: dict) -> list:
    a = row["nodes"]
    require(isinstance(a, list) and len(a) == count and len(set(a)) == count, "Element connectivity")
    require(all(isinstance(k, str) and k in ix for k in a), "Element refers to an unknown node")
    return [ix[k] for k in a]


class CoupledModel:
    """Parsed project, committed state and force/tangent evaluation."""

    def __init__(self, project: dict, contact: dict | None = None, limit: int = 60000) -> None:
        obj(
            project,
            (
                "nodes",
                "materials",
                "beams",
                "shells",
                "solids",
                "links",
                "pressures",
                "gravity",
                "solid_pressure",
            ),
            ("nodes",),
            "coupled model",
        )
        rows = indexed(items(project["nodes"], "nodes", limit, 2), "node")
        self.ids = list(rows)
        ix = {k: i for i, k in enumerate(self.ids)}
        n = len(self.ids)
        self.X = np.zeros((n, 3))
        self.fix = np.zeros((n, 6), bool)
        self.pre = np.zeros((n, 6))
        self.force = np.zeros((n, 3))
        self.moment = np.zeros((n, 3))
        self.follow = np.zeros(n, bool)
        self.m0 = np.zeros(n)
        self.J0 = np.zeros((n, 3, 3))
        self.v = np.zeros((n, 3))
        om = np.zeros((n, 3))
        for i, r in enumerate(rows.values()):
            obj(r, NODE, ("id", "xyz"), "node")
            self.X[i] = vector(r["xyz"], 3, "xyz", -1e6, 1e6)
            f = r.get("fix", [False] * 6)
            require(isinstance(f, list) and len(f) in (3, 6) and all(type(b) is bool for b in f), "Fixities")
            self.fix[i, : len(f)] = f
            p = r.get("prescribed", [0] * 6)
            require(isinstance(p, list) and len(p) in (3, 6), "Prescribed motion needs 3 or 6 values")
            self.pre[i, : len(p)] = vector(p, len(p), "prescribed", -1e6, 1e6)
            require(not np.any((self.pre[i] != 0) & ~self.fix[i]), "Prescribed motion on a free coordinate")
            require(not np.any(self.pre[i, 3:]) or np.all(self.fix[i, 3:]), "Prescribed rotation needs 3 fixes")
            self.force[i] = vector(r.get("force", [0] * 3), 3, "force")
            self.moment[i] = vector(r.get("moment", [0] * 3), 3, "moment")
            require(type(r.get("follower", False)) is bool, "Boolean follower flag")
            self.follow[i] = r.get("follower", False)
            self.m0[i] = num(r.get("mass", 0), "mass", 0, 1e15)
            self.J0[i] = np.diag(vector(r.get("inertia", [0] * 3), 3, "inertia", 0, 1e15))
            self.v[i] = vector(r.get("velocity", [0] * 3), 3, "velocity", -1e6, 1e6)
            om[i] = vector(r.get("omega", [0] * 3), 3, "omega", -1e6, 1e6)
        self.ptype = project.get("solid_pressure", "auto")
        require(self.ptype in ("auto", "nodal", "element"), "solid_pressure must be auto, nodal or element")
        self.gravity = np.array(vector(project.get("gravity", [0] * 3), 3, "gravity", -1e6, 1e6))
        mats = {}
        for k, r in indexed(items(project.get("materials", []), "materials", 500), "material").items():
            obj(r, MATERIAL, ("id", "E", "nu"), "material")
            E, nu = num(r["E"], "E", 1e-6, 1e15), num(r["nu"], "nu", -0.9, 0.4999)
            sy = num(r["yield_stress"], "yield stress", 1e-9, 1e15) if "yield_stress" in r else np.inf
            ft = num(r["tensile_strength"], "strength", 1e-9, 1e15) if "tensile_strength" in r else np.inf
            require(np.isinf(ft) or "fracture_energy" in r, "Tensile strength needs a fracture energy")
            mats[k] = {
                "E": E,
                "nu": nu,
                "rho": num(r.get("rho", 0), "density", 0, 1e9),
                "sy": sy,
                "h": num(r.get("hardening", 0), "hardening", 0, 1e15),
                "ft": ft,
                "gc": num(r.get("fracture_energy", 1), "fracture energy", 1e-12, 1e15),
            }

        def mat(r: dict) -> dict:
            require(r["material"] in mats, "Unknown material")
            return mats[r["material"]]

        names = set()

        def fresh(r: dict) -> str:
            require(r["id"] not in names, "Duplicate element ID")
            names.add(r["id"])
            return r["id"]

        # beams
        rows = list(indexed(items(project.get("beams", []), "beams", limit), "beam").values())
        self.beam_ids, conn, vals, refs, rad = [], [], [], [], []
        for r in rows:
            obj(
                r,
                ("id", "nodes", "material", "section", "ref", "radius"),
                ("id", "nodes", "material", "section"),
                "beam",
            )
            self.beam_ids.append(fresh(r))
            conn.append(_nodes(r, 2, ix))
            q = mat(r)
            s = obj(r["section"], SECTION, ("A", "Iy", "Iz", "J"), "section")
            c = [num(s[k], k, 1e-18, 1e12) for k in SECTION[:4]]
            c += [num(s[k], k, 1e-18, 1e12) if k in s else np.inf for k in SECTION[4:]]
            vals.append([q["E"], q["E"] / (2 * (1 + q["nu"])), *c, q["rho"]])
            refs.append(vector(r["ref"], 3, "beam reference") if "ref" in r else [np.nan] * 3)
            rad.append(num(r.get("radius", 0), "contact radius", 0, 1e6))
        self.beams = np.array(conn, int).reshape(-1, 2)
        self.beam_rad = np.array(rad, float)
        self._beam_setup(np.array(vals, float).reshape(-1, 9), np.array(refs, float).reshape(-1, 3))
        # shells
        rows = list(indexed(items(project.get("shells", []), "shells", limit), "shell").values())
        conn, vals = [], []
        self.shell_ids = []
        for r in rows:
            obj(r, ("id", "nodes", "material", "thickness"), ("id", "nodes", "material", "thickness"), "shell")
            fresh(r)
            q = mat(r)
            t = num(r["thickness"], "thickness", 1e-9, 1e4)
            require(isinstance(r["nodes"], list), "Shell connectivity")
            k = _nodes(r, 4 if len(r["nodes"]) == 4 else 3, ix)
            for tri in [k] if len(k) == 3 else self._quad(k):
                conn.append(tri)
                vals.append([q["E"], q["nu"], t, q["rho"]])
                self.shell_ids.append(r["id"])
        self.shells = np.array(conn, int).reshape(-1, 3)
        self._shell_setup(np.array(vals, float).reshape(-1, 4))
        # solids
        rows = list(indexed(items(project.get("solids", []), "solids", 6 * limit), "solid").values())
        conn, vals = [], []
        self.tet_ids = []
        for r in rows:
            obj(r, ("id", "nodes", "material"), ("id", "nodes", "material"), "solid")
            self.tet_ids.append(fresh(r))
            conn.append(_nodes(r, 4, ix))
            q = mat(r)
            lam = q["E"] * q["nu"] / ((1 + q["nu"]) * (1 - 2 * q["nu"]))
            vals.append([q["E"] / (2 * (1 + q["nu"])), lam, q["sy"], q["h"], q["rho"], q["ft"], q["gc"], q["E"]])
        self.tets = np.array(conn, int).reshape(-1, 4)
        self.tmat = np.array(vals, float).reshape(-1, 8)
        self.Cpi = np.tile(np.eye(3), (len(self.tets), 1, 1))
        self.ep = np.zeros(len(self.tets))
        self.Xr = self.X.copy()
        # rigid links
        self.links = []
        taken = set()
        for r in indexed(items(project.get("links", []), "links", 5000), "link").values():
            obj(r, ("id", "master", "slaves"), ("id", "master", "slaves"), "link")
            require(r["master"] in ix, "Unknown link master")
            for s in items(r["slaves"], "link slaves", 5000, 1):
                require(s in ix and s != r["master"] and s not in taken, "Link slave used twice or unknown")
                taken.add(s)
                require(not np.any(self.fix[ix[s]]), "Link slaves cannot also be restrained")
                self.links.append((ix[r["master"]], ix[s]))
        require(not taken & {self.ids[m] for m, _ in self.links}, "A link slave cannot be a master")
        # follower pressure on triangles
        self.press, self.pval = [], []
        for r in items(project.get("pressures", []), "pressures", limit):
            obj(r, ("nodes", "value"), ("nodes", "value"), "pressure")
            self.press.append(_nodes(r, 3, ix))
            self.pval.append(num(r["value"], "pressure"))
        self.press = np.array(self.press, int).reshape(-1, 3)
        self.pval = np.array(self.pval, float)
        # cohesive cracks: minus nodes, plus nodes, strength, energy, stiffness, area, max opening, tet pair
        self.coh = {
            "a": np.zeros((0, 3), int),
            "b": np.zeros((0, 3), int),
            "ft": np.zeros(0),
            "gc": np.zeros(0),
            "k": np.zeros(0),
            "area": np.zeros(0),
            "kap": np.zeros((0, 3)),
            "n": np.zeros((0, 3)),
            "ta": np.zeros((0, 3), int),
            "tb": np.zeros((0, 3), int),
        }
        self.crack_area = 0.0
        self.released_energy = 0.0
        self.x = self.X.copy()
        self.R = np.tile(np.eye(3), (n, 1, 1))
        self.copt = contact
        self.contact: SurfaceContact | None = None
        self.build()
        self.pi = np.einsum("nij,nj->ni", self.J, om)

    # ------------------------------------------------------------ set-up

    def _quad(self, k: list) -> list:
        """Split a quadrilateral along its shorter diagonal."""
        d1 = np.linalg.norm(self.X[k[0]] - self.X[k[2]])
        d2 = np.linalg.norm(self.X[k[1]] - self.X[k[3]])
        if d1 <= d2:
            return [[k[0], k[1], k[2]], [k[0], k[2], k[3]]]
        return [[k[0], k[1], k[3]], [k[1], k[2], k[3]]]

    def _beam_setup(self, p: np.ndarray, ref: np.ndarray) -> None:
        self.bprop = p
        if not len(p):
            self.bE0 = np.zeros((0, 3, 3))
            self.bXb = np.zeros((0, 2, 3))
            return
        X = self.X[self.beams]
        d = X[:, 1] - X[:, 0]
        L = np.linalg.norm(d, axis=1)
        require(np.min(L) > 1e-10, "Zero-length beam")
        e1 = d / L[:, None]
        auto = np.isnan(ref[:, 0])
        vertical = np.abs(e1[:, 2]) > 0.999
        ref = np.where(auto[:, None], np.where(vertical[:, None], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]), ref)
        e2 = np.cross(ref, e1)
        nn = np.linalg.norm(e2, axis=1)
        require(np.min(nn) > 1e-8, "Beam reference vector is parallel to its axis")
        e2 /= nn[:, None]
        self.bE0 = np.stack([e1, e2, np.cross(e1, e2)], axis=2)
        self.bXb = np.einsum("mji,mnj->mni", self.bE0, X - X.mean(1, keepdims=True))
        self.bL = L
        self.bK = beam_stiffness(L, *p[:, :8].T)

    def _shell_setup(self, p: np.ndarray) -> None:
        self.sprop = p
        if not len(p):
            self.sE0 = np.zeros((0, 3, 3))
            self.sXb = np.zeros((0, 3, 3))
            return
        X = self.X[self.shells]
        a = X[:, 1] - X[:, 0]
        nn = np.cross(a, X[:, 2] - X[:, 0])
        A2 = np.linalg.norm(nn, axis=1)
        require(np.min(A2) > 1e-14, "Degenerate shell")
        nn /= A2[:, None]
        e1 = a / np.linalg.norm(a, axis=1)[:, None]
        self.sE0 = np.stack([e1, np.cross(nn, e1), nn], axis=2)
        self.sXb = np.einsum("mji,mnj->mni", self.sE0, X - X.mean(1, keepdims=True))
        self.sA = A2 / 2
        self.sK = shell_stiffness(self.sXb[..., :2], *p[:, :3].T)

    def build(self) -> None:
        """Rebuild everything that depends on connectivity."""
        n = len(self.X)
        self.n = n
        if len(self.tets):
            self.G, vol = tet_gradients(self.Xr[self.tets])
            self.jr = np.sqrt(np.linalg.det(self.Cpi))
            self.V0 = vol / self.jr
            self._patches()
        else:
            self.G, self.V0 = np.zeros((0, 4, 3)), np.zeros(0)
        m = self.m0.copy()
        J = self.J0.copy()
        rot = np.zeros(n, bool)
        if len(self.tets):
            np.add.at(m, self.tets, (self.tmat[:, 4] * self.V0 / 4)[:, None])
        if len(self.beams):
            rot[self.beams] = True
            p = self.bprop
            np.add.at(m, self.beams, (p[:, 8] * p[:, 2] * self.bL / 2)[:, None])
            loc = np.zeros((len(p), 3, 3))
            loc[:, 0, 0], loc[:, 1, 1], loc[:, 2, 2] = p[:, 3] + p[:, 4], p[:, 3], p[:, 4]
            loc = (p[:, 8] * self.bL / 2)[:, None, None] * self.bE0 @ loc @ np.swapaxes(self.bE0, 1, 2)
            np.add.at(J, self.beams, loc[:, None])
        if len(self.shells):
            rot[self.shells] = True
            p = self.sprop
            w = p[:, 3] * self.sA * p[:, 2] / 3
            np.add.at(m, self.shells, w[:, None])
            np.add.at(J, self.shells, (w * p[:, 2] ** 2 / 12)[:, None, None, None] * np.eye(3))
        self.m, self.J = m, J
        rot |= np.trace(J, axis1=1, axis2=2) > 0
        used = np.zeros(n, bool)
        for c in (self.beams, self.shells, self.tets):
            used[c] = True
        slave = np.zeros(n, bool)
        for a, b in self.links:
            rot[a] = True
            used[a] = True
            slave[b] = True
        used |= m > 0
        require(np.all(used), "Every node needs an element, a link or mass")
        self.rot = rot
        self.slave = slave
        act = np.concatenate([np.repeat(~slave, 3), np.repeat(rot & ~slave, 3)])
        fixed = np.concatenate([self.fix[:, :3].ravel(), self.fix[:, 3:].ravel()])
        self.free = np.flatnonzero(act & ~fixed)
        self.held = np.flatnonzero(act & fixed)
        require(len(self.free) > 0, "No free coordinates")
        ends = [self.X[c[:, 1]] - self.X[c[:, 0]] for c in (self.beams, self.shells, self.tets) if len(c)]
        self.Lc = float(np.median(np.linalg.norm(np.concatenate(ends), axis=1))) if ends else 1.0
        self.scale = np.concatenate([np.ones(3 * n), np.full(3 * n, 1 / self.Lc)])
        self.dofb = self._dofs(self.beams)
        self.dofs = self._dofs(self.shells)
        self.pattern = None
        if len(self.tets):
            i = np.repeat(self.tets, 4, axis=1).ravel().astype(np.int64)
            j = np.tile(self.tets, (1, 4)).ravel().astype(np.int64)
            key, inv = np.unique(i * n + j, return_inverse=True)
            row = key // n
            ptr = np.r_[0, np.cumsum(np.bincount(row, minlength=n))]
            self.pattern = (ptr, (key % n).astype(np.int32), inv.reshape(-1).astype(np.int32), len(key))
        self._surfaces()
        self.mg = None

    def _patches(self) -> None:
        """Node/material patches that carry the averaged volumetric energy."""
        mu, lam, sy = self.tmat[:, 0], self.tmat[:, 1], self.tmat[:, 2]
        self.nodal = self.ptype == "nodal" or (
            self.ptype == "auto" and bool(np.any(np.isfinite(sy)) or np.any(lam > 4 * mu))
        )
        self.kmat = self.tmat[:, :4].copy()
        if not self.nodal:
            return
        kap = lam + 2 * mu / 3
        self.kmat[:, 1] = STAB * kap - 2 * mu / 3
        _, grp = np.unique(self.tmat[:, [0, 1]], axis=0, return_inverse=True)
        key = self.tets + self.n * grp.reshape(-1, 1)
        uq, pid = np.unique(key, return_inverse=True)
        self.pid = pid.reshape(-1, 4)
        self.pvol = np.bincount(self.pid.ravel(), np.repeat(self.V0 / 4, 4), len(uq))
        self.pkap = np.zeros(len(uq))
        self.pkap[self.pid] = ((1 - STAB) * kap)[:, None]

    def solid(self, x: np.ndarray, visc: float = 0.0, old: np.ndarray | None = None, tangent: bool = True) -> tuple:
        """Tetrahedra with node-averaged volume change where locking matters.

        Returns force, element tangent, energy, state and the nonlocal
        volumetric tangent (or None). All terms derive from one potential.
        """
        f, K, w, st = solid_response(self.G, self.V0, x[self.tets], self.Cpi, self.ep, self.kmat, visc, old, tangent)
        st["Jt"] = st["J"] * self.jr
        if not self.nodal:
            return f, K, float(w.sum()), st, None
        th = st["Jt"]
        q = np.repeat(self.V0 * th / 4, 4)
        n = len(self.pvol)
        bar = np.bincount(self.pid.ravel(), q, n) / self.pvol
        ln = np.log(bar)
        p = (self.pkap * ln / bar)[self.pid].mean(1)
        F = np.einsum("mai,maj->mij", x[self.tets], self.G)
        g = np.einsum("maj,mji->mai", self.G, np.linalg.inv(F))
        s = self.V0 * p * th
        f = f + s[:, None, None] * g
        st["tau"] = st["tau"] + (p * th)[:, None, None] * np.eye(3)
        W = float(w.sum() + np.sum(self.pvol * self.pkap * ln**2) / 2)
        if not tangent:
            return f, None, W, st, None
        gg = np.einsum("mai,mbk->maibk", g, g)
        K = K + s[:, None, None, None, None] * (gg - gg.transpose(0, 1, 4, 3, 2))
        col = np.tile((3 * self.tets[:, :, None] + np.arange(3)).reshape(-1, 12), (1, 4)).ravel()
        row = np.repeat(self.pid, 12, axis=1).ravel()
        val = np.tile(((self.V0 * th / 4)[:, None, None] * g).reshape(-1, 12), (1, 4)).ravel()
        D = sparse.csr_matrix((val, (row, col)), shape=(n, 3 * self.n))
        c = self.pkap * (1 - ln) / bar**2 / self.pvol
        return f, K, W, st, (D.T @ sparse.diags(c) @ D).tocsr()

    def _dofs(self, c: np.ndarray) -> np.ndarray:
        t = 3 * c[:, :, None] + np.arange(3)
        return np.concatenate([t, t + 3 * self.n], axis=2).reshape(len(c), 6 * c.shape[1])

    def _surfaces(self) -> None:
        bf, _ = boundary_faces(self.tets)
        self.bfaces = bf
        if self.copt is None:
            return
        old = self.contact
        c = obj(
            self.copt,
            ("distance", "friction", "stiffness", "slip", "beams", "damping"),
            ("distance",),
            "contact",
        )
        faces = np.concatenate([bf, self.shells])
        beams = self.beams if c.get("beams", False) else np.zeros((0, 2), int)
        rad = np.zeros(self.n)
        for conn, r in ((self.shells, self.sprop[:, 2] / 2), (beams, self.beam_rad[: len(beams)])):
            for a in range(conn.shape[1]):
                np.maximum.at(rad, conn[:, a], r)
        e = [
            np.stack([q[:, 0], q[:, k]], 1) for q in (self.beams, self.shells, self.tets) for k in range(1, q.shape[1])
        ] + [np.array(self.links, int).reshape(-1, 2)]
        e = np.concatenate(e)
        _, body = connected_components(
            sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(self.n, self.n)), directed=False
        )
        # Pieces cut from one body stay related: compare through reference positions.
        self.body = body if not hasattr(self, "body0") else self.body0
        k = c.get("stiffness")
        self.contact = SurfaceContact(
            faces,
            beams,
            rad,
            self.body,
            self.X,
            num(c["distance"], "contact distance", 1e-12, 1e3),
            num(k, "contact stiffness", 1e-9, 1e18) if k is not None else 0.0,
            num(c.get("friction", 0), "friction", 0, 10),
        )
        if old is not None:
            self.contact.k = old.k
        self.cdamp = num(c["damping"], "contact damping time", 0, 1e3) if "damping" in c else None
        self.slip = num(c.get("slip", 0.01 * c["distance"]), "stick slip tolerance", 1e-15, 1e3)

    # ------------------------------------------------------------ forces

    def assemble(self, xm: np.ndarray, Rm: np.ndarray, ctx: dict, tangent: bool = True) -> dict:
        """Residual (internal + inertia - external) and tangent at a trial state."""
        n, h = self.n, ctx["h"]
        N = 6 * n
        eta = ctx.get("eta", 0.0)
        c = 2 * eta / h if h and eta else 0.0
        f = np.zeros(N)
        fabs = np.zeros(N)
        rr, cc, vv = [], [], []
        W = 0.0
        out = {}
        for kind, conn, dof, Xb, E0, Kl in (
            ("beam", self.beams, self.dofb, self.bXb, self.bE0, getattr(self, "bK", None)),
            ("shell", self.shells, self.dofs, self.sXb, self.sE0, getattr(self, "sK", None)),
        ):
            if not len(conn):
                continue
            fe, Ke, w, db, Bl = corotational(
                kind,
                Xb,
                E0,
                Kl,
                xm[conn],
                Rm[conn],
                ctx.get("old_" + kind) if c else None,
                c,
                tangent,
                ctx.get("mixed_" + kind),
            )
            if tangent:
                out["B_" + kind] = Bl
            np.add.at(f, dof, fe)
            np.add.at(fabs, dof, np.abs(fe))
            W += w.sum()
            out[kind] = db
            if tangent:
                k = dof.shape[1]
                rr.append(np.repeat(dof, k, axis=1).ravel())
                cc.append(np.tile(dof, (1, k)).ravel())
                vv.append(Ke.ravel())
        S = None
        if len(self.tets):
            fe, Ke, w, st, Kv = self.solid(xm, c, ctx.get("old_solid") if c else None, tangent)
            t = 3 * self.tets[:, :, None] + np.arange(3)
            np.add.at(f, t, fe)
            np.add.at(fabs, t, np.abs(fe))
            W += w
            out["solid"] = st
            if tangent:
                ptr, idx, inv, nnz = self.pattern
                B = Ke.transpose(0, 1, 3, 2, 4).reshape(-1, 9)
                data = np.stack([np.bincount(inv, B[:, q], nnz) for q in range(9)], axis=1)
                S = sparse.bsr_matrix((data.reshape(-1, 3, 3), idx, ptr), shape=(3 * n, 3 * n)).tocsr()
                if Kv is not None:
                    S = (S + Kv).tocsr()
        if len(self.coh["a"]):
            self._cohesive(xm, f, fabs, rr, cc, vv, out, tangent)
            W += out["cohesive_energy"]
        fext = self.external(xm, Rm, ctx, rr, cc, vv, tangent)
        r = f - fext
        inertia = np.zeros(N)
        if h:
            self._inertia(xm, Rm, ctx, inertia, rr, cc, vv, tangent, out)
            r += inertia
        xe = 2 * xm - ctx["x"] if h else xm
        out["contact_energy"] = 0.0
        if self.contact is not None and self.contact.k > 0:
            ct = self.contact
            ct.ensure(xe)
            ev = ct.evaluate(xe, ctx["x"] if h else None)
            out["contact"] = ev
            fac = 2.0 if h else 1.0
            sets = [(ev["pairs"], ev["w"], ev["f"], ev["H"])] if len(ev["pairs"]) else []
            out["contact_energy"] = ev["energy"]
            if ct.mu > 0 or h:
                dmp = 0.0 if not h or self.cdamp is None else self.cdamp / h
                fr = ct.friction(xe, ctx["x"], self.slip, dmp)
                if fr is not None:
                    sets.append(fr[:4])
                    out["friction_work"] = fr[4]
                    out["damping_work"] = fr[5]
            fc = np.zeros((n, 3))
            for pairs, w4, fp, H in sets:
                np.add.at(fc, pairs, fp)
                if tangent:
                    a, b, v = blocks(pairs, w4, H)
                    rr.append(a)
                    cc.append(b)
                    vv.append(fac * v)
            r[: 3 * n] += fc.ravel()
            fabs[: 3 * n] += np.abs(fc.ravel())
            out["contact_force"] = fc
        out.update(r=r, fabs=fabs, fext=fext, inertia=inertia, strain_energy=W)
        if tangent:
            K = (
                sparse.coo_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(N, N)).tocsr()
                if vv
                else sparse.csr_matrix((N, N))
            )
            if S is not None:
                S = sparse.csr_matrix((S.data, S.indices, np.r_[S.indptr, np.full(3 * n, S.nnz)]), shape=(N, N))
                K = S if not vv else K + S
            out["K"] = K
        return out

    def external(
        self, xm: np.ndarray, Rm: np.ndarray, ctx: dict, rr: list, cc: list, vv: list, tangent: bool
    ) -> np.ndarray:
        """Dead, follower, pressure and gravity loads with their load stiffness."""
        n, lam = self.n, ctx["lam"]
        F = np.zeros((2, n, 3))
        fo = self.follow
        F[0] = np.where(fo[:, None], 0.0, lam * self.force)
        F[1] = np.where(fo[:, None], 0.0, lam * self.moment)
        F[0] += (1.0 if ctx["h"] else lam) * self.m[:, None] * self.gravity
        if np.any(fo):
            i = np.flatnonzero(fo)
            for q, vec in ((0, self.force), (1, self.moment)):
                g = lam * np.einsum("nij,nj->ni", Rm[i], vec[i])
                F[q, i] += g
                if tangent:
                    # d(R g) = -skew(R g) dw, and the residual carries -F.
                    d = 3 * i[:, None] + np.arange(3)
                    rr.append(np.repeat(d + q * 3 * n, 3, axis=1).ravel())
                    cc.append(np.tile(d + 3 * n, (1, 3)).ravel())
                    vv.append(skew(g).ravel())
        if len(self.press):
            p = xm[self.press]
            nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            np.add.at(F[0], self.press, (-lam * self.pval / 6)[:, None, None] * nrm[:, None, :])
            if tangent:
                e = np.stack([p[:, 2] - p[:, 1], p[:, 0] - p[:, 2], p[:, 1] - p[:, 0]], axis=1)
                blk = (lam * self.pval / 6)[:, None, None, None] * skew(e)  # d nrm / d x_b = skew(e_b)
                d = 3 * self.press[:, :, None] + np.arange(3)
                for a in range(3):
                    for b in range(3):
                        rr.append(np.repeat(d[:, a], 3, axis=1).ravel())
                        cc.append(np.tile(d[:, b], (1, 3)).ravel())
                        vv.append(blk[:, b].ravel())
        return F.reshape(-1)

    def _inertia(
        self,
        xm: np.ndarray,
        Rm: np.ndarray,
        ctx: dict,
        f: np.ndarray,
        rr: list,
        cc: list,
        vv: list,
        tangent: bool,
        out: dict,
    ) -> None:
        """Momentum-conserving implicit midpoint, including full gyroscopic terms."""
        n, h = self.n, ctx["h"]
        al = ctx.get("alpha", 0.0)
        vm = 2 * (xm - ctx["x"]) / h
        f[: 3 * n] = (self.m[:, None] * (2 * (vm - self.v) / h + al * vm)).ravel()
        i = np.flatnonzero(self.rot)
        phi = log_so3(Rm[i] @ np.swapaxes(ctx["R"][i], 1, 2))
        Js = Rm[i] @ self.J[i] @ np.swapaxes(Rm[i], 1, 2)
        om = 2 * phi / h
        pim = np.einsum("nij,nj->ni", Js, om)
        fr = np.zeros((n, 3))
        fr[i] = 2 * (pim - self.pi[i]) / h + al * pim
        f[3 * n :] = fr.ravel()
        out["vm"], out["pim"] = vm, np.zeros((n, 3))
        out["pim"][i] = pim
        if tangent:
            d = np.arange(3 * n)
            rr.append(d)
            cc.append(d)
            vv.append(np.repeat(self.m * (4 / h**2 + 2 * al / h), 3))
            K = (2 / h + al) * (-skew(pim) + Js @ skew(om) + 2 / h * Js @ dexp_inv(phi))
            d = 3 * n + 3 * i[:, None] + np.arange(3)
            rr.append(np.repeat(d, 3, axis=1).ravel())
            cc.append(np.tile(d, (1, 3)).ravel())
            vv.append(K.ravel())

    def _cohesive(
        self,
        x: np.ndarray,
        f: np.ndarray,
        fabs: np.ndarray,
        rr: list,
        cc: list,
        vv: list,
        out: dict,
        tangent: bool,
    ) -> None:
        """Irreversible mixed-opening traction separation at three nodal points."""
        c = self.coh
        d = x[c["b"]] - x[c["a"]]
        nn = c["n"][:, None, :]
        dn = np.sum(d * nn, axis=2)
        comp = np.minimum(dn, 0)
        op = d - comp[..., None] * nn
        lam = np.linalg.norm(op, axis=2)
        k = c["k"][:, None]
        d0 = c["ft"][:, None] / k
        df = 2 * c["gc"][:, None] / c["ft"][:, None]
        kap = np.maximum(np.maximum(c["kap"], lam), d0)
        D = np.where(kap >= df, 1.0, df * (kap - d0) / (kap * (df - d0)))
        wa = c["area"][:, None] / 3
        s = (1 - D) * k
        T = s[..., None] * op + (k * comp)[..., None] * nn
        ft = (wa[..., None] * T).reshape(-1, 3)
        F = f[: 3 * self.n].reshape(-1, 3)
        Fa = fabs[: 3 * self.n].reshape(-1, 3)
        a, b = c["a"].ravel(), c["b"].ravel()
        np.add.at(F, b, ft)
        np.add.at(F, a, -ft)
        np.add.at(Fa, b, np.abs(ft))
        np.add.at(Fa, a, np.abs(ft))
        out["coh_kap"] = np.where(lam > d0, np.maximum(c["kap"], lam), c["kap"])
        out["cohesive_energy"] = float(np.sum(wa * 0.5 * (s * lam**2 + k * comp**2)))
        if not tangent:
            return
        load = (lam > np.maximum(c["kap"], d0)) & (kap < df)
        dD = np.where(load, df * d0 / (np.maximum(lam, d0) ** 2 * (df - d0)), 0.0)
        u = op / np.maximum(lam, 1e-300)[..., None]
        Pn = nn[..., :, None] * nn[..., None, :]
        dop = np.eye(3) - (comp < 0)[..., None, None] * Pn
        K = s[..., None, None] * dop + (k * (comp < 0))[..., None, None] * Pn
        K = K - (k * dD * lam)[..., None, None] * u[..., :, None] * u[..., None, :]
        K = (wa[..., None, None] * K).reshape(-1, 3, 3)
        da, db = 3 * a[:, None] + np.arange(3), 3 * b[:, None] + np.arange(3)
        for p, q, sg in ((da, da, 1), (db, db, 1), (da, db, -1), (db, da, -1)):
            rr.append(np.repeat(p, 3, axis=1).ravel())
            cc.append(np.tile(q, (1, 3)).ravel())
            vv.append(sg * K.ravel())

    # ------------------------------------------------------------ constraints

    def reduce(self, ev: dict, xm: np.ndarray, Rm: np.ndarray, ctx: dict) -> tuple:
        """Eliminate exact rigid links; return reduced residual and tangent maps."""
        r = ev["r"]
        if not self.links:
            return r, ev.get("K"), None
        n = self.n
        ms, sl = np.array(self.links, int).T
        a = self.X[sl] - self.X[ms]
        if ctx["h"]:
            Rn = ctx["R"][ms]
            Q = Rm[ms] @ np.swapaxes(Rn, 1, 2)
            Re = Q @ Rm[ms]
            ra = np.einsum("nij,nj->ni", Re, a)
            arm = 0.5 * (ra + np.einsum("nij,nj->ni", Rn, a))
            right = -0.5 * skew(ra) @ (np.eye(3) + Q)
        else:
            arm = np.einsum("nij,nj->ni", Rm[ms], a)
            right = -skew(arm)
        dm, ds = 3 * ms[:, None] + np.arange(3), 3 * sl[:, None] + np.arange(3)
        keep = np.ones(6 * n)
        keep[ds] = 0
        keep[ds + 3 * n] = 0

        def mat(block: np.ndarray) -> sparse.csr_matrix:
            i = [np.arange(6 * n), ds.ravel(), np.repeat(ds, 3, axis=1).ravel(), (ds + 3 * n).ravel()]
            j = [np.arange(6 * n), dm.ravel(), np.tile(dm + 3 * n, (1, 3)).ravel(), (dm + 3 * n).ravel()]
            v = [keep, np.ones(ds.size), block.ravel(), np.ones(ds.size)]
            return sparse.csr_matrix((np.concatenate(v), (np.concatenate(i), np.concatenate(j))), shape=(6 * n, 6 * n))

        left, rmat = mat(-skew(arm)), mat(right)
        rs = r[: 3 * n].reshape(-1, 3)[sl]
        out = left.T @ r
        K = ev.get("K")
        if K is not None:
            geo = -skew(rs) @ right
            d = dm + 3 * n
            K = left.T @ K @ rmat + sparse.csr_matrix(
                (geo.ravel(), (np.repeat(d, 3, axis=1).ravel(), np.tile(d, (1, 3)).ravel())), shape=K.shape
            )
        return out, K.tocsr() if K is not None else None, rmat

    def move(self, xm: np.ndarray, Rm: np.ndarray, dq: np.ndarray, ctx: dict) -> tuple:
        """Apply a spin/translation increment and re-impose rigid links exactly."""
        n = self.n
        x = xm + dq[: 3 * n].reshape(-1, 3)
        R = exp_so3(dq[3 * n :].reshape(-1, 3)) @ Rm
        if self.links:
            ms, sl = np.array(self.links, int).T
            a = self.X[sl] - self.X[ms]
            if ctx["h"]:
                Re = R[ms] @ np.swapaxes(ctx["R"][ms], 1, 2) @ R[ms]
                xe = 2 * x[ms] - ctx["x"][ms] + np.einsum("nij,nj->ni", Re, a)
                x[sl] = 0.5 * (ctx["x"][sl] + xe)
            else:
                x[sl] = x[ms] + np.einsum("nij,nj->ni", R[ms], a)
            R[sl] = R[ms]
        return x, R

    def boundary_gap(self, xm: np.ndarray, Rm: np.ndarray, ctx: dict) -> np.ndarray:
        """Remaining prescribed motion for restrained coordinates."""
        lam = ctx["lam_end"]
        tx = self.X + lam * self.pre[:, :3]
        gap = np.zeros((2, self.n, 3))
        base = ctx.get("held", self.x)
        target = np.where(self.pre[:, :3] != 0, tx, base)
        if ctx["h"]:
            target = 0.5 * (target + ctx["x"])
        gap[0] = target - xm
        i = np.flatnonzero(np.any(self.pre[:, 3:] != 0, axis=1))
        if len(i):
            Rt = exp_so3(lam * self.pre[i, 3:])
            if ctx["h"]:
                Rt = exp_so3(0.5 * log_so3(Rt @ np.swapaxes(ctx["R"][i], 1, 2))) @ ctx["R"][i]
            gap[1, i] = log_so3(Rt @ np.swapaxes(Rm[i], 1, 2))
        g = np.zeros(6 * self.n)
        g[self.held] = gap.reshape(-1)[self.held]
        return g

    # ------------------------------------------------------------ results

    def cauchy(self, st: dict) -> np.ndarray:
        """Cauchy stress of every tetrahedron from a solid state."""
        return st["tau"] / st["Jt"][:, None, None]

    def momentum(self) -> tuple:
        """Total linear and angular momentum and kinetic energy."""
        p = self.m[:, None] * self.v
        i = self.rot & (np.trace(self.J, axis1=1, axis2=2) > 0)
        Js = self.R[i] @ self.J[i] @ np.swapaxes(self.R[i], 1, 2)
        om = np.einsum("nij,nj->ni", np.linalg.pinv(Js), self.pi[i]) if np.any(i) else np.zeros((0, 3))
        T = 0.5 * np.sum(p * self.v) + 0.5 * np.sum(om * self.pi[i])
        return p.sum(0), (np.cross(self.x, p) + self.pi).sum(0), float(T)
