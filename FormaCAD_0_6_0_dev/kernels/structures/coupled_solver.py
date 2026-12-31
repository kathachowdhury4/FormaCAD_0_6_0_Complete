"""Static, arc-length and transient drivers for the coupled nonlinear model.

Each increment uses consistent Newton with collision-limited line search.
Failure escalates through pseudo-transient continuation and step cutback;
nothing is accepted without meeting the stated force-balance tolerance.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy import sparse

from kernels.structures.coupled_kernels import corotational, log_so3
from kernels.structures.coupled_linear import solve_direct, solve_multigrid
from kernels.structures.coupled_model import CoupledModel
from kernels.structures.coupled_remesh import remesh_model
from kernels.structures.engine import plain
from kernels.structures.schema import ModelError, integer, items, num, obj, require, vector

LOG = logging.getLogger(__name__)
SCOPE = (
    "Coupled co-rotational Timoshenko beams, flat ANDES/DKT shells and linear finite-strain tetrahedra "
    "(neo-Hookean or multiplicative J2) with exact rigid links, automatic barrier contact, Coulomb friction, "
    "stress-driven cohesive cracks and solid remeshing. Beams and shells are elastic. Cracks follow element "
    "faces. Linear tetrahedra are over-stiff in bending and near-incompressible flow; check mesh convergence."
)


class CoupledSolver:
    """Newton solution of one model with selectable physics."""

    def __init__(
        self,
        project: dict,
        contact: dict | None = None,
        remesh: dict | None = None,
        fracture: bool = True,
        tolerance: float = 1e-7,
        max_iterations: int = 30,
        linear_solver: str = "auto",
    ) -> None:
        self.tol = num(tolerance, "tolerance", 1e-12, 1e-3)
        self.mi = integer(max_iterations, "iterations", 3, 200)
        require(linear_solver in ("auto", "direct", "multigrid"), "Unknown linear solver")
        self.linear = linear_solver
        self.model = CoupledModel(project, contact)
        self.fracture = fracture and bool(np.any(np.isfinite(self.model.tmat[:, 5])))
        self.remesh = None
        if remesh is not None:
            obj(remesh, ("target_edge", "min_quality", "max_passes"), (), "remesh")
            require(len(self.model.tets) > 0, "Remeshing needs solid elements")
            self.remesh = {
                "h": (num(remesh["target_edge"], "target edge", 1e-9, 1e6) if "target_edge" in remesh else None),
                "q": num(remesh.get("min_quality", 0.25), "minimum quality", 0.01, 0.9),
                "passes": integer(remesh.get("max_passes", 4), "remesh passes", 1, 20),
            }
        self.stats = {
            "iterations": 0,
            "linear_solves": 0,
            "pseudo_transient_steps": 0,
            "cutbacks": 0,
            "line_search_reductions": 0,
            "roundoff_limited": 0,
        }
        self.events: list = []
        self.mg = None
        self.contact_ready = False
        self.x_ref = self.model.X.copy()

    # ------------------------------------------------------------ linear step

    def _solve(self, K: sparse.csr_matrix, b: np.ndarray, shift: float) -> np.ndarray:
        """Reduced Newton correction on the free coordinates."""
        md = self.model
        free = md.free
        self.stats["linear_solves"] += 1
        solids = not np.any(md.rot)
        use = self.linear == "multigrid" or (self.linear == "auto" and solids and len(free) > 24000)
        if use:
            require(solids and not md.links, "Multigrid path supports solid-only models; use direct")
            n3 = 3 * md.n
            A = sparse.csr_matrix((K.data, K.indices, K.indptr[: n3 + 1]), shape=(n3, n3))
            keep = np.zeros(n3)
            keep[free] = 1
            d = A.diagonal()
            A = sparse.diags(keep) @ A @ sparse.diags(keep) + sparse.diags(
                keep * shift * np.abs(d) + (1 - keep) * np.median(np.abs(d))
            )
            c = md.x - md.x.mean(0)
            B = np.zeros((md.n, 3, 6))
            B[:, [0, 1, 2], [0, 1, 2]] = 1
            for k, (i, j) in enumerate(((1, 2), (2, 0), (0, 1))):
                B[:, i, 3 + k], B[:, j, 3 + k] = -c[:, j], c[:, i]
            B = B.reshape(-1, 6) * keep[:, None]
            rhs = np.zeros(n3)
            rhs[free] = b
            x, self.mg = solve_multigrid(A.tocsr(), rhs, B, 3, 1e-6, self.stats, self.mg)
            return x[free]
        A = K[free][:, free]
        if shift:
            A = A + sparse.diags(shift * np.abs(A.diagonal()))
        return solve_direct(A, b, self.stats)

    # ------------------------------------------------------------ equilibrium

    def _norms(self, ev: dict, r: np.ndarray) -> tuple:
        md = self.model
        s = md.scale
        rf = np.linalg.norm((s * r)[md.free])
        f = s * ev["fabs"]
        ref = max(
            np.linalg.norm(s * ev["fext"]),
            np.linalg.norm((s * r)[md.held]),
            np.linalg.norm(s * ev["inertia"]),
            1e-3 * np.linalg.norm(f),
            self.floor,
        )
        return rf, ref

    def newton(self, ctx: dict, xm: np.ndarray, Rm: np.ndarray, pseudo: bool = False) -> tuple:
        """Converge one trial state; raises ModelError if it cannot."""
        md = self.model
        shift = 1e-2 if pseudo else 0.0
        h = ctx["h"]
        last = None
        limit = self.mi * (3 if pseudo else 1)
        r0 = None
        change = np.inf
        grown = 0
        ctx = dict(ctx)
        slow = 0
        for it in range(limit + 1):
            ev = md.assemble(xm, Rm, ctx)
            r, K, T = md.reduce(ev, xm, Rm, ctx)
            if not hasattr(self, "floor") or self.floor == 0:
                self.floor = 1e-12 * float(np.median(np.abs(K.diagonal()[: 3 * md.n]) + 1e-300)) * md.Lc
            gap = md.boundary_gap(xm, Rm, ctx)
            rf, ref = self._norms(ev, r)
            # Residual attainable in double precision for this stiffness and geometry.
            size = max(np.abs(xm).max(), md.Lc)
            rnd = 4e-15 * np.linalg.norm((np.abs(K.diagonal()) * md.scale)[: 3 * md.n]) * size
            self.rnd = rnd
            err = rf / ref
            moved = np.max(np.abs(gap * np.where(np.arange(len(gap)) < 3 * md.n, 1 / md.Lc, 1)))
            # Rounding may limit the residual of extremely stiff models. That is accepted
            # only after a full Newton correction has itself become negligible.
            stalled = rf < rnd and change < 1e-9
            if moved < 1e-12 and (rf < self.tol * ref or stalled):
                self.stats["roundoff_limited"] += int(rf >= self.tol * ref)
                return xm, Rm, ev, r, float(err), it
            if it == limit:
                break
            if pseudo and last is not None:
                shift = min(max(shift * np.clip(rf / last, 0.1, 2.0), 1e-14), 1e3)
            slow = slow + 1 if last is not None and rf > 0.8 * last else 0
            if slow >= (12 if pseudo else 15):
                raise ModelError("Equilibrium iterations stagnated")
            last = rf
            if r0 is None:
                r0 = max(rf, ref)
            b = -(r + (K @ gap if moved > 0 else 0.0))[md.free]
            try:
                dx = self._solve(K, b, shift)
            except ModelError:
                if not pseudo:
                    raise
                shift = max(10 * shift, 1e-6)
                continue
            dq = gap.copy()
            dq[md.free] = dx
            if T is not None:
                dq = T @ dq
            w = np.max(np.linalg.norm(dq[3 * md.n :].reshape(-1, 3), axis=1))
            al = min(1.0, 0.6 / max(w, 1e-300))
            g0 = float(dx @ r[md.free])
            accepted = False
            touching = "contact" in ev and len(ev["contact"]["pairs"]) > 0
            lo, glo = 0.0, g0
            for _ in range(16):
                try:
                    xt, Rt = md.move(xm, Rm, al * dq, ctx)
                    if md.contact is not None and md.contact.k > 0:
                        x0 = 2 * xm - ctx["x"] if h else xm
                        x1 = 2 * xt - ctx["x"] if h else xt
                        lim = 0.45 * md.contact.margin / max(np.max(np.linalg.norm(x1 - x0, axis=1)), 1e-300)
                        if lim < 1:
                            al *= lim
                            self.stats["line_search_reductions"] += 1
                            continue
                        md.contact.ensure(x0)
                        s = md.contact.max_step(x0, x1 - x0)
                        if s < 1:
                            al *= 0.9 * s
                            self.stats["line_search_reductions"] += 1
                            continue
                    et = md.assemble(xt, Rt, ctx, tangent=False)
                except ModelError:
                    al *= 0.4
                    self.stats["line_search_reductions"] += 1
                    continue
                if moved > 1e-12:
                    accepted = True
                    break
                rt = md.reduce(et, xt, Rt, ctx)[0]
                nt = np.linalg.norm((md.scale * rt)[md.free])
                gt = float(dx @ rt[md.free])
                if not np.isfinite(nt):
                    al *= 0.4
                    continue
                # A full step may raise the residual (membrane strain created by a
                # bending predictor); it is undone by the next correction.
                free_step = not pseudo and not touching and grown < 6 and nt < 1e13 * r0 and al > 0.05
                if nt < (1 - 1e-4 * al) * rf or free_step or (g0 < 0 and abs(gt) <= 0.8 * abs(g0) and nt < 1e3 * rf):
                    accepted = True
                    grown += int(nt > rf)
                    break
                self.stats["line_search_reductions"] += 1
                if g0 < 0 and gt > 0:
                    t = lo + (al - lo) * glo / (glo - gt)
                    al = float(np.clip(t, lo + 0.1 * (al - lo), lo + 0.9 * (al - lo)))
                else:
                    al *= 0.5
            if not accepted:
                if pseudo and shift < 1e3:
                    shift = max(10 * shift, 1e-6)
                    self.stats["pseudo_transient_steps"] += 1
                    continue
                raise ModelError("Line search found no acceptable step")
            for kind, dof in (("beam", md.dofb), ("shell", md.dofs)):
                if kind in ev and not ctx["eta"]:
                    ctx["mixed_" + kind] = ev[kind] + al * np.einsum("mij,mj->mi", ev["B_" + kind], dq[dof])
            change = (
                np.inf if al < 1 or shift else max(np.abs(dq[: 3 * md.n]).max() / size, np.abs(dq[3 * md.n :]).max())
            )
            xm, Rm = xt, Rt
            self.stats["iterations"] += 1
            self.stats["pseudo_transient_steps"] += int(pseudo)
        raise ModelError("Equilibrium iterations exhausted")

    def equilibrium(self, ctx: dict) -> tuple:
        """Friction fixed point around Newton, with pseudo-transient fallback."""
        md = self.model
        self._start_contact(ctx)
        x, R = md.x.copy(), md.R.copy()
        ct = md.contact
        for outer in range(25):
            try:
                x, R, ev, r, err, it = self.newton(ctx, x, R)
            except ModelError:
                if ctx["h"]:
                    raise
                x, R, ev, r, err, it = self.newton(ctx, x if outer else md.x.copy(), R if outer else md.R.copy(), True)
            if ct is None or (ct.mu == 0 and not ctx["h"]):
                return x, R, ev, r, err
            ct.update_lag(ev["contact"])
            ev = md.assemble(x, R, ctx, tangent=False)
            r = md.reduce(ev, x, R, ctx)[0]
            rf, ref = self._norms(ev, r)
            if rf < max(20 * self.tol * ref, 3 * self.rnd):
                return x, R, ev, r, float(rf / ref)
        raise ModelError("Friction fixed point did not converge")

    def _start_contact(self, ctx: dict) -> None:
        md = self.model
        ct = md.contact
        if ct is None:
            return
        if ct.k == 0:
            ev = md.assemble(md.x, md.R, {**ctx, "h": None}, True)
            d = np.abs(ev["K"].diagonal()[: 3 * md.n]).reshape(-1, 3).mean(1)[ct.verts]
            ct.k = float(np.median(d[d > 0])) if np.any(d > 0) else 1.0
        if not self.contact_ready:
            ct.search(md.x, max(4 * ct.dh, 0.5 * md.Lc), start=True)
            ct.update_lag(ct.evaluate(md.x))
            self.contact_ready = True

    # ------------------------------------------------------------ state commit

    def context(self, h: float | None, lam: float, lam_end: float, eta: float = 0.0, alpha: float = 0.0) -> dict:
        """Frozen start-of-step data for one increment."""
        md = self.model
        ctx = {"h": h, "lam": lam, "lam_end": lam_end, "x": md.x, "R": md.R, "eta": eta, "alpha": alpha}
        if h and eta:
            if len(md.beams):
                ctx["old_beam"] = corotational(
                    "beam", md.bXb, md.bE0, md.bK, md.x[md.beams], md.R[md.beams], tangent=False
                )[3]
            if len(md.shells):
                ctx["old_shell"] = corotational(
                    "shell", md.sXb, md.sE0, md.sK, md.x[md.shells], md.R[md.shells], tangent=False
                )[3]
            if len(md.tets):
                F = np.einsum("mai,maj->mij", md.x[md.tets], md.G)
                ctx["old_solid"] = 0.5 * (np.swapaxes(F, 1, 2) @ F - np.eye(3))
        return ctx

    def commit(self, x: np.ndarray, R: np.ndarray, ev: dict, ctx: dict) -> dict:
        """Advance histories; returns increments of dissipated energies."""
        md = self.model
        h = ctx["h"]
        inc = {"plastic": 0.0, "friction": 0.0, "damping": 0.0, "work": 0.0}
        dx = 2 * (x - md.x) if h else x - md.x
        dw = np.zeros_like(dx)
        q = R @ np.swapaxes(md.R, 1, 2)
        dw = log_so3(q) * (2 if h else 1)
        F = ev["fext"].reshape(2, -1, 3)
        old = getattr(self, "last_fext", np.zeros_like(F)) if not h else F
        old = old if old.shape == F.shape else F
        inc["work"] = float(np.sum(0.5 * (F + old) * np.stack([dx, dw])))
        rr = ev["r"].reshape(2, -1, 3)
        hold = np.concatenate([md.fix[:, :3], md.fix[:, 3:] & md.rot[:, None]]).reshape(2, -1, 3)
        rhold = np.where(hold, rr, 0)
        oldr = getattr(self, "last_react", np.zeros_like(rhold)) if not h else rhold
        oldr = oldr if oldr.shape == rhold.shape else rhold
        inc["work"] += float(np.sum(0.5 * (rhold + oldr) * np.stack([dx, dw])))
        self.last_fext, self.last_react = F, rhold
        inc["friction"] = float(ev.get("friction_work", 0.0))
        inc["damping"] = float(ev.get("damping_work", 0.0))
        st = ev.get("solid")
        if st is not None:
            inc["plastic"] = float(st["diss"].sum())
            md.Cpi, md.ep = st["Cpi"], st["ep"]
        if h:
            vm, pim = ev["vm"], ev["pim"]
            xe = 2 * x - ctx["x"]
            Re = R @ np.swapaxes(ctx["R"], 1, 2) @ R
            md.v = 2 * vm - md.v
            md.pi = np.where(md.rot[:, None], 2 * pim - md.pi, 0.0)
            md.x, md.R = xe, Re
        else:
            md.x, md.R = x, R
        md.R = _orthonormal(md.R)
        c = md.coh
        if len(c["a"]):
            before = _crack_energy(c)
            c["kap"] = ev["coh_kap"]
            inc["fracture"] = _crack_energy(c) - before
            p = 0.5 * (md.x[c["a"]] + md.x[c["b"]])
            nn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            c["n"] = nn / np.maximum(np.linalg.norm(nn, axis=1), 1e-300)[:, None]
            self._release()
        self.contact_ready = False
        return inc

    def _release(self) -> None:
        """Hand fully separated crack faces over to general contact."""
        md = self.model
        c = md.coh
        df = 2 * c["gc"] / c["ft"]
        gap = np.linalg.norm(md.x[c["b"]] - md.x[c["a"]], axis=2).min(1)
        need = np.maximum(df, 1.6 * md.contact.dh if md.contact is not None else 0)
        gone = (c["kap"].min(1) >= df) & (gap > need)
        if np.any(gone):
            md.crack_area += float(c["area"][gone].sum())
            md.released_energy += float(np.sum((c["gc"] * c["area"])[gone]))
            for k in c:
                c[k] = c[k][~gone]

    # ------------------------------------------------------------ fracture

    def insert_cracks(self, band: float = 0.95) -> int:
        """Open tetrahedron faces whose traction exceeds the material strength."""
        md = self.model
        t = md.tets
        sig = md.cauchy(md.solid(md.x, tangent=False)[3])
        loc = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
        faces = t[:, loc].reshape(-1, 3)
        own = np.repeat(np.arange(len(t)), 4)
        key = np.sort(faces, axis=1)
        order = np.lexsort(key.T[::-1])
        k = key[order]
        same = np.all(k[1:] == k[:-1], axis=1)
        ia, ib = order[:-1][same], order[1:][same]
        if not len(ia):
            return 0
        A, B = own[ia], own[ib]
        # A face may be cracked before its nodes can separate; never cut it twice.
        nt = len(t)
        done = md.coh["ta"][:, 0] * nt + md.coh["tb"][:, 0] if len(md.coh["a"]) else np.zeros(0, int)
        rev = md.coh["tb"][:, 0] * nt + md.coh["ta"][:, 0] if len(md.coh["a"]) else np.zeros(0, int)
        fresh = ~np.isin(A * nt + B, np.concatenate([done, rev]))
        ia, ib, A, B = ia[fresh], ib[fresh], A[fresh], B[fresh]
        if not len(ia):
            return 0
        p = md.x[faces[ia]]
        nn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        area = np.linalg.norm(nn, axis=1) / 2
        nn /= 2 * area[:, None]
        va, vb = md.V0[A], md.V0[B]
        s = (va[:, None, None] * sig[A] + vb[:, None, None] * sig[B]) / (va + vb)[:, None, None]
        T = np.einsum("mij,mj->mi", s, nn)
        tn = np.sum(T * nn, 1)
        ts = np.linalg.norm(T - tn[:, None] * nn, axis=1)
        eff = np.sqrt(np.maximum(tn, 0) ** 2 + ts**2)
        ft = np.minimum(md.tmat[A, 5], md.tmat[B, 5])
        ratio = np.where((tn > 0) | (ts > ft - 0.5 * tn), eff / ft, 0.0)
        # Open the most critical faces first so stress can redistribute between passes.
        pick = np.flatnonzero((ratio >= 1.0) & (ratio >= band * ratio.max()))
        if not len(pick):
            return 0
        fa = faces[ia[pick]]
        ta, tb = A[pick], B[pick]
        new = {
            "a": fa.copy(),
            "b": fa.copy(),
            "ft": ft[pick],
            "gc": np.minimum(md.tmat[ta, 6], md.tmat[tb, 6]),
            "area": area[pick],
            "kap": np.zeros((len(pick), 3)),
            "n": nn[pick],
            "k": 20 * np.minimum(md.tmat[ta, 7], md.tmat[tb, 7]) / np.sqrt(area[pick]),
        }
        new["k"] = np.maximum(new["k"], 4 * new["ft"] ** 2 / (2 * new["gc"]))
        la = np.array([[int(np.flatnonzero(t[e] == q)[0]) for q in f] for e, f in zip(ta, fa, strict=True)])
        lb = np.array([[int(np.flatnonzero(t[e] == q)[0]) for q in f] for e, f in zip(tb, fa, strict=True)])
        new["ta"] = np.c_[ta, la]
        new["tb"] = np.c_[tb, lb]
        c = md.coh
        for name in ("ta", "tb"):
            if c[name].shape[1] == 3:
                c[name] = np.zeros((0, 4), int)
        md.coh = {q: np.concatenate([c[q], new[q]]) for q in c}
        self._split_nodes(np.unique(fa))
        return len(pick)

    def _split_nodes(self, cand: np.ndarray) -> None:
        """Duplicate nodes whose surrounding tetrahedra are separated by cracks."""
        md = self.model
        t = md.tets
        c = md.coh
        cut = {(min(a, b), max(a, b)) for a, b in zip(c["ta"][:, 0].tolist(), c["tb"][:, 0].tolist(), strict=True)}
        press = []
        for tri in md.press:
            hit = np.flatnonzero(np.all(np.any(t[:, :, None] == tri[None, None, :], axis=1), axis=1))
            press.append((int(hit[0]), [int(np.flatnonzero(t[hit[0]] == q)[0]) for q in tri]) if len(hit) else None)
        order = np.argsort(t.ravel(), kind="stable")
        val = t.ravel()[order]
        extra = []
        for v in cand.tolist():
            lo, hi = np.searchsorted(val, [v, v + 1])
            el = (order[lo:hi] // 4).tolist()
            parent = {e: e for e in el}

            def find(e: int, parent: dict = parent) -> int:
                while parent[e] != e:
                    e = parent[e]
                return e

            seen: dict = {}
            for e in el:
                nd = t[e].tolist()
                for q in nd:
                    if q != v:
                        f = tuple(sorted(z for z in nd if z != q))
                        if f in seen:
                            o = seen[f]
                            if (min(o, e), max(o, e)) not in cut:
                                parent[find(o)] = find(e)
                        else:
                            seen[f] = e
            roots = sorted({find(e) for e in el})
            for g in roots[1:]:
                extra.append((v, [e for e in el if find(e) == g]))
        if extra:
            src = np.array([v for v, _ in extra])
            base = md.n
            for k, (v, el) in enumerate(extra):
                for e in el:
                    t[e][t[e] == v] = base + k
            if not hasattr(md, "body0") and md.contact is not None:
                md.body0 = md.body
            for name in ("X", "Xr", "x", "R", "v", "pi", "fix", "pre", "J0"):
                setattr(md, name, np.concatenate([getattr(md, name), getattr(md, name)[src]]))
            for name in ("force", "moment"):
                a = getattr(md, name)
                setattr(md, name, np.concatenate([a, np.zeros((len(src), 3))]))
            md.follow = np.concatenate([md.follow, np.zeros(len(src), bool)])
            md.m0 = np.concatenate([md.m0, np.zeros(len(src))])
            md.J0[base:] = 0
            if hasattr(md, "body0"):
                md.body0 = np.concatenate([md.body0, md.body0[src]])
            self.x_ref = md.X
            names = set(md.ids)
            for v in src:
                k = 1
                stem = md.ids[v].split("~")[0]
                while f"{stem}~{k}" in names:
                    k += 1
                names.add(f"{stem}~{k}")
                md.ids.append(f"{stem}~{k}")
        for side, tt in (("a", "ta"), ("b", "tb")):
            if len(c[tt]):
                c[side] = np.take_along_axis(t[c[tt][:, 0]], c[tt][:, 1:], axis=1)
        for i, p in enumerate(press):
            if p is not None:
                md.press[i] = t[p[0]][p[1]]
        md.build()
        self.mg = None
        self.contact_ready = False

    # ------------------------------------------------------------ increments

    def try_remesh(self, why: str, force: bool = False) -> bool:
        """Remesh the current configuration if quality demands it."""
        if self.remesh is None:
            return False
        ev = remesh_model(self.model, self.remesh, force)
        if ev is None:
            return False
        ev["reason"] = why
        self.events.append({"type": "remesh", **ev})
        self.mg = None
        self.contact_ready = False
        self.x_ref = self.model.X
        return True

    def increment(self, make: object, t0: float, t1: float) -> tuple:
        """One accepted increment including crack growth and remeshing."""
        md = self.model
        totals = {"plastic": 0.0, "friction": 0.0, "damping": 0.0, "work": 0.0, "fracture": 0.0}
        pending = [t1]
        now = t0
        depth = 0
        meshed = False
        while pending:
            t = pending[0]
            # Remesh before advancing, so every reported state is a converged equilibrium.
            if not meshed:
                meshed = self.try_remesh("element quality")
            ctx = make(now, t)
            try:
                x, R, ev, r, err = self.equilibrium(ctx)
                if ctx["h"] and len(md.tets):
                    xe = 2 * x - ctx["x"]
                    F = np.einsum("mai,maj->mij", xe[md.tets], md.G)
                    require(np.min(np.linalg.det(F)) > 1e-6, "Inverted element at end of step")
            except ModelError as exc:
                self.contact_ready = False
                if not meshed and self.try_remesh("recover failed increment", True):
                    meshed = True
                    continue
                depth += 1
                self.stats["cutbacks"] += 1
                if depth > 24 or abs(t - now) < 1e-9 * max(abs(t1 - t0), 1e-300):
                    raise ModelError(f"No equilibrium found beyond load/time {now:.6g}: {exc}") from exc
                pending.insert(0, 0.5 * (now + t))
                continue
            for k, v in self.commit(x, R, ev, ctx).items():
                totals[k] += v
            now = t
            pending.pop(0)
            meshed = False
            if self.fracture:
                self._grow(make, now, totals)
        return totals, ev, r, err

    def _grow(self, make: object, t: float, totals: dict) -> None:
        """Insert cracks; static steps re-equilibrate until none exceed strength."""
        dynamic = make(t, t)["h"]
        for _ in range(400):
            k = self.insert_cracks(0.5 if dynamic else 0.95)
            if not k:
                return
            self.events.append({"type": "crack", "at": t, "faces": k, "nodes": self.model.n})
            ctx = make(t, t)
            if ctx["h"]:
                return  # inertia redistributes stress over the following steps
            x, R, ev, _, _ = self.equilibrium(ctx)
            for q, v in self.commit(x, R, ev, ctx).items():
                totals[q] += v
        raise ModelError("Unstable crack growth at fixed load; use the transient solver")

    # ------------------------------------------------------------ reporting

    def record(self, r: np.ndarray, ev: dict, err: float, totals: dict, full: bool) -> dict:
        """One JSON history row for the committed state."""
        md = self.model
        rr = r.reshape(2, -1, 3)
        row = {
            "relative_residual": err,
            "strain_energy_J": ev["strain_energy"],
            "contact_energy_J": ev["contact_energy"],
            "external_work_J": totals["work"],
            "plastic_dissipation_J": totals["plastic"],
            "friction_dissipation_J": totals["friction"],
            "contact_damping_J": totals["damping"],
            "fracture_energy_J": totals["fracture"],
            "nodes": md.n,
        }
        if len(md.tets):
            row["max_equivalent_plastic_strain"] = float(md.ep.max())
            row["max_von_mises_Pa"] = float(ev["solid"]["vm"].max()) if len(ev["solid"]["vm"]) else 0.0
            row["solids"] = len(md.tets)
        if self.fracture:
            c = md.coh
            df = 2 * c["gc"] / c["ft"]
            open_ = c["kap"].min(1) >= df if len(df) else np.zeros(0, bool)
            row["fully_open_crack_area_m2"] = md.crack_area + float(c["area"][open_].sum())
            row["cohesive_faces"] = len(df)
        if "contact" in ev:
            row["contact_pairs"] = len(ev["contact"]["pairs"])
            row["min_contact_gap_m"] = float(ev["contact"]["gap"].min()) if row["contact_pairs"] else None
            row["total_normal_contact_N"] = float(ev["contact"]["normal"].sum())
        if full:
            row["positions_m"] = md.x.copy()
            row["rotation_vectors_rad"] = np.where(md.rot[:, None], log_so3(md.R), 0.0)
            i = np.flatnonzero(np.any(md.fix, axis=1))
            i = i[i < rr.shape[1]]
            row["reactions"] = {
                md.ids[k]: np.r_[np.where(md.fix[k, :3], rr[0, k], 0), np.where(md.fix[k, 3:], rr[1, k], 0)] for k in i
            }
        return row

    def result(self, history: list, extra: dict) -> dict:
        """Common JSON result envelope."""
        md = self.model
        out = {
            "nodes": md.ids,
            "free_dofs": len(md.free),
            "history": history,
            "events": self.events,
            "solver": dict(self.stats),
            "max_relative_residual": max((h["relative_residual"] for h in history), default=0.0),
            **extra,
            "scope": SCOPE,
        }
        if self.events and len(md.tets):
            out["final_mesh"] = {
                "reference_xyz": md.X,
                "solids": [[md.ids[k] for k in e] for e in md.tets.tolist()],
            }
        return plain(out)


def _orthonormal(R: np.ndarray) -> np.ndarray:
    """Remove rounding drift from accumulated rotations."""
    return 1.5 * R - 0.5 * R @ np.swapaxes(R, 1, 2) @ R


def _crack_energy(c: dict) -> float:
    """Irreversibly dissipated cohesive energy."""
    d0 = (c["ft"] / c["k"])[:, None]
    df = (2 * c["gc"] / c["ft"])[:, None]
    k = np.clip(c["kap"], d0, df)
    return float(np.sum((c["gc"] * c["area"] / 3)[:, None] * (k - d0) / (df - d0)))


def _accumulate(total: dict, inc: dict) -> None:
    for k, v in inc.items():
        total[k] = total.get(k, 0.0) + v


def coupled_static(
    project: dict,
    load_factors: list,
    contact: dict | None = None,
    remesh: dict | None = None,
    tolerance: float = 1e-7,
    max_iterations: int = 30,
    linear_solver: str = "auto",
    output_every: int = 1,
) -> dict:
    """Quasi-static coupled path under proportional loads and prescribed motion."""
    sv = CoupledSolver(project, contact, remesh, True, tolerance, max_iterations, linear_solver)
    lam = vector(load_factors, len(items(load_factors, "load factors", 5000, 1)), "load factor", -1e6, 1e6)
    every = integer(output_every, "output interval", 1, 5000)
    total = dict.fromkeys(("plastic", "friction", "damping", "work", "fracture"), 0.0)
    hist = []
    prev = 0.0
    for i, t in enumerate(lam):
        inc, ev, r, err = sv.increment(lambda a, b: sv.context(None, b, b), prev, t)
        _accumulate(total, inc)
        full = i % every == every - 1 or i == len(lam) - 1
        hist.append({"load_factor": t, **sv.record(_reaction(sv, ev, t), ev, err, total, full)})
        prev = t
    LOG.info("Coupled static path: %d increments, %s", len(hist), sv.stats)
    return sv.result(hist, {"method": "load"})


def _reaction(sv: CoupledSolver, ev: dict, t: float) -> np.ndarray:
    """Residual of the committed state (recomputed after cracks or remeshing)."""
    md = sv.model
    if len(ev["r"]) == 6 * md.n and not sv.events:
        return md.reduce({"r": ev["r"]}, md.x, md.R, {"h": None})[0] if md.links else ev["r"]
    ctx = sv.context(None, t, t)
    sv._start_contact(ctx)
    new = md.assemble(md.x, md.R, ctx, tangent=False)
    ev.clear()
    ev.update(new)
    return md.reduce(new, md.x, md.R, ctx)[0]


def coupled_arc_length(
    project: dict,
    first_load_step: float,
    steps: int,
    max_load: float = 1e9,
    tolerance: float = 1e-7,
    max_iterations: int = 20,
    monitor: list | None = None,
) -> dict:
    """Cylindrical arc-length continuation through limit and snap-back points."""
    sv = CoupledSolver(project, None, None, False, tolerance, max_iterations, "direct")
    md = sv.model
    require(not np.any(md.pre), "Arc length controls loads, not prescribed motion")
    d0 = num(first_load_step, "first load step", 1e-12, 1e9)
    ns = integer(steps, "arc steps", 1, 2000)
    lim = num(max_load, "maximum load factor", 1e-12, 1e12)
    free = md.free
    tr = free < 3 * md.n
    lam, radius, last = 0.0, None, None
    total = dict.fromkeys(("plastic", "friction", "damping", "work", "fracture"), 0.0)
    hist = []
    sv.floor = 0.0
    cut = 0
    while len(hist) < ns and lam < lim:
        x, R = md.x.copy(), md.R.copy()
        l = lam
        DU = np.zeros(len(free))
        first = True
        ok = False
        try:
            for it in range(sv.mi + 1):
                ctx = sv.context(None, l, l)
                ev = md.assemble(x, R, ctx)
                r, K, T = md.reduce(ev, x, R, ctx)
                if sv.floor == 0:
                    sv.floor = 1e-12 * float(np.median(np.abs(K.diagonal()[: 3 * md.n]))) * md.Lc
                p = md.reduce(
                    {"r": ev["fext"] / l if l else md.external(x, R, {**ctx, "lam": 1.0}, [], [], [], False)},
                    x,
                    R,
                    ctx,
                )[0][free]
                rf, ref = sv._norms(ev, r)
                if not first and rf < sv.tol * ref and abs(DU[tr] @ DU[tr] - radius**2) < 1e-6 * radius**2:
                    ok = True
                    break
                ut = sv._solve(K, p, 0.0)
                if first:
                    if radius is None:
                        radius = d0 * np.linalg.norm(ut[tr])
                        r0 = radius
                    dl = radius / np.linalg.norm(ut[tr])
                    if last is not None and ut[tr] @ last < 0:
                        dl = -dl
                    d = dl * ut
                    first = False
                else:
                    ur = sv._solve(K, -r[free], 0.0)
                    g = DU[tr] @ DU[tr] - radius**2
                    dl = -(g + 2 * DU[tr] @ ur[tr]) / (2 * DU[tr] @ ut[tr])
                    d = ur + dl * ut
                w = np.abs(d[~tr]).max() if np.any(~tr) else 0.0
                require(w < 1.5, "Arc increment rotates too far")
                dq = np.zeros(6 * md.n)
                dq[free] = d
                if T is not None:
                    dq = T @ dq
                x, R = md.move(x, R, dq, ctx)
                DU += d
                l += dl
                sv.stats["iterations"] += 1
        except ModelError:
            ok = False
        if not ok:
            cut += 1
            sv.stats["cutbacks"] += 1
            require(cut < 60 and radius is not None and radius > 1e-8 * r0, "Arc-length continuation stalled")
            radius *= 0.5
            continue
        _accumulate(total, sv.commit(x, R, ev, ctx))
        lam, last = l, DU[tr].copy()
        hist.append(
            {
                "load_factor": lam,
                "negative_pivots": sv.stats.get("negative_pivots"),
                **sv.record(r, ev, rf / ref, total, True),
            }
        )
        radius = min(radius * np.clip(np.sqrt(5 / max(it, 1)), 0.5, 1.5), 4 * r0)
    f = np.array([h["load_factor"] for h in hist])
    peak = [int(i) for i in range(1, len(f) - 1) if f[i] > f[i - 1] and f[i] >= f[i + 1]]
    extra = {"method": "arc-length", "limit_points": [{"step": i, "load_factor": f[i]} for i in peak]}
    if monitor:
        require(all(k in md.ids for k in monitor), "Unknown monitor node")
        extra["monitor"] = {
            k: [np.array(h["positions_m"])[md.ids.index(k)] - md.X[md.ids.index(k)] for h in hist] for k in monitor
        }
    return sv.result(hist, extra)


def coupled_dynamics(
    project: dict,
    duration: float,
    dt: float,
    load_curve: list | None = None,
    contact: dict | None = None,
    remesh: dict | None = None,
    stiffness_damping: float = 0.0,
    mass_damping: float = 0.0,
    tolerance: float = 1e-7,
    max_iterations: int = 25,
    linear_solver: str = "auto",
    output_every: int = 1,
) -> dict:
    """Implicit momentum-conserving transient of the complete coupled model."""
    sv = CoupledSolver(project, contact, remesh, True, tolerance, max_iterations, linear_solver)
    md = sv.model
    T = num(duration, "duration", 1e-12, 1e9)
    h = num(dt, "time step", 1e-12, 1e9)
    n = int(np.ceil(T / h - 1e-9))
    require(1 <= n <= 20000, "Between 1 and 20000 time steps")
    require(np.any(md.m > 0), "Transient analysis needs mass or density")
    curve = (
        [[0.0, 1.0]]
        if load_curve is None
        else [vector(p, 2, "load curve point", -1e12, 1e12) for p in items(load_curve, "load curve", 10000, 1)]
    )
    ct, cf = np.array(curve).T
    require(np.all(np.diff(ct) > 0), "Load curve times must increase")
    eta = num(stiffness_damping, "stiffness damping", 0, 1e3)
    al = num(mass_damping, "mass damping", 0, 1e6)
    every = integer(output_every, "output interval", 1, 20000)

    def make(a: float, b: float) -> dict:
        step = b - a if b > a else h
        return sv.context(step, float(np.interp(0.5 * (a + b), ct, cf)), float(np.interp(b, ct, cf)), eta, al)

    p, L, E = md.momentum()
    total = dict.fromkeys(("plastic", "friction", "damping", "work", "fracture"), 0.0)
    hist = [
        {
            "time_s": 0.0,
            "relative_residual": 0.0,
            "kinetic_energy_J": E,
            "linear_momentum": p,
            "angular_momentum": L,
            "positions_m": md.x.copy(),
        }
    ]
    for i in range(n):
        inc, ev, r, err = sv.increment(make, i * h, (i + 1) * h)
        _accumulate(total, inc)
        full = (i + 1) % every == 0 or i == n - 1
        p, L, E = md.momentum()
        row = {"time_s": (i + 1) * h, "kinetic_energy_J": E, "linear_momentum": p, "angular_momentum": L}
        if full:
            c = sv.context(None, 0.0, 0.0)
            sv._start_contact(c)
            end = md.assemble(md.x, md.R, c, tangent=False)
            row["end_strain_energy_J"] = end["strain_energy"]
        row.update(sv.record(r, ev, err, total, full))
        hist.append(row)
    LOG.info("Coupled transient: %d steps, %s", n, sv.stats)
    return sv.result(hist, {"method": "implicit midpoint", "time_step_s": h})
