"""Distributed-memory finite-strain solid solver (MPI domain decomposition).

Each rank stores only its own elements, owned nodes and one halo layer. Newton
corrections use preconditioned conjugate gradients with a distributed smoothed
aggregation level; the much smaller coarse level is replicated. Run with

    mpiexec -n 4 python -m kernels.structures.distributed_solver --cells 70 70 70

Without mpi4py the same code runs on one rank.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import resource
import sys
import time

import numpy as np
from scipy import sparse

from kernels.structures.coupled_kernels import solid_response, tet_gradients
from kernels.structures.coupled_linear import Multigrid, _aggregate
from kernels.structures.schema import ModelError, integer, num, require

LOG = logging.getLogger(__name__)


class SerialComm:
    """Single-rank stand-in with the few mpi4py calls used here."""

    rank = 0
    size = 1

    def allreduce(self, value: object, op: object = None) -> object:
        """Identity reduction."""
        return value

    def allgather(self, value: object) -> list:
        """Single contribution."""
        return [value]


def communicator() -> object:
    """MPI world communicator, or the serial stand-in."""
    if "mpi4py" in sys.modules or _under_mpi():
        from mpi4py import MPI

        return MPI.COMM_WORLD
    return SerialComm()


def _under_mpi() -> bool:
    import os

    return any(
        k in os.environ for k in ("PMI_RANK", "PMI_SIZE", "OMPI_COMM_WORLD_RANK", "PMIX_RANK", "MPI_LOCALRANKID")
    )


class Halo:
    """Owned/ghost numbering and neighbour exchange for nodal blocks."""

    def __init__(self, comm: object, start: np.ndarray, ghosts: np.ndarray) -> None:
        self.comm = comm
        r = comm.rank
        self.lo, self.hi = int(start[r]), int(start[r + 1])
        self.no = self.hi - self.lo
        self.ghosts = ghosts
        owner = np.searchsorted(start, ghosts, side="right") - 1
        want = {int(p): ghosts[owner == p] for p in np.unique(owner)}
        every = comm.allgather({p: v for p, v in want.items()})
        self.recv = {p: np.flatnonzero(owner == p) + self.no for p in want}
        self.send = {q: every[q][r] - self.lo for q in range(comm.size) if r in every[q]}

    def pull(self, x: np.ndarray) -> np.ndarray:
        """Return owned plus ghost rows for owned data (n, k)."""
        out = np.empty((self.no + len(self.ghosts), *x.shape[1:]))
        out[: self.no] = x
        if self.send or self.recv:
            from mpi4py import MPI

            req = []
            for p, i in self.recv.items():
                buf = np.empty((len(i), *x.shape[1:]))
                req.append((self.comm.Irecv(buf, source=p, tag=7), i, buf))
            out_req = [self.comm.Isend(np.ascontiguousarray(x[i]), dest=q, tag=7) for q, i in self.send.items()]
            for q, i, buf in req:
                q.Wait()
                out[i] = buf
            MPI.Request.Waitall(out_req)
        return out


class DistributedBlock:
    """Structured tetrahedral block split into slabs of whole node layers."""

    def __init__(self, comm: object, cells: tuple, size: tuple, material: tuple, taper: float) -> None:
        self.comm = comm
        nx, ny, nz = cells
        self.cells = cells
        self.N = (nx + 1) * (ny + 1) * (nz + 1)
        require(comm.size <= nx + 1, "More ranks than node layers")
        layer = (ny + 1) * (nz + 1)
        cut = np.linspace(0, nx + 1, comm.size + 1).round().astype(int)
        start = cut * layer
        a, b = int(cut[comm.rank]), int(cut[comm.rank + 1])
        # Rows of owned nodes are complete because cells on both sides are included.
        ci = np.arange(max(a - 1, 0), min(b, nx))
        i, j, k = (q.ravel() for q in np.meshgrid(ci, np.arange(ny), np.arange(nz), indexing="ij"))
        tets = []
        for pm in itertools.permutations(range(3)):
            p = np.stack([i, j, k], 1)
            c = [p.copy()]
            for ax in pm:
                p = p.copy()
                p[:, ax] += 1
                c.append(p)
            if np.linalg.det(np.eye(3)[list(pm)]) < 0:
                c[1], c[2] = c[2], c[1]
            tets.append(np.stack([(q[:, 0] * (ny + 1) + q[:, 1]) * (nz + 1) + q[:, 2] for q in c], 1))
        g = np.concatenate(tets)
        used = np.unique(g)
        lo, hi = int(start[comm.rank]), int(start[comm.rank + 1])
        ghosts = used[(used < lo) | (used >= hi)]
        self.halo = Halo(comm, start, ghosts)
        self.gid = np.concatenate([np.arange(lo, hi), ghosts])
        order = np.argsort(self.gid)
        self.t = order[np.searchsorted(self.gid[order], g)]
        idx = np.stack([self.gid // layer, self.gid % layer // (nz + 1), self.gid % (nz + 1)], 1)
        s = idx / np.array(cells)
        X = s * np.array(size)
        shrink = 1 - taper * np.sin(np.pi * s[:, 0])
        for ax in (1, 2):
            X[:, ax] = (s[:, ax] - 0.5) * size[ax] * shrink
        self.X = X
        self.s = s
        self.no = self.halo.no
        self.end = np.where(s[:, 0] == 0, -1, np.where(s[:, 0] == 1, 1, 0))
        # Elements are counted once globally by the owner of their first cell layer.
        self.mine = np.tile((ci >= a)[i - ci[0]], 6)
        self.mat = np.array(material, float)
        self.G, self.V = tet_gradients(X[self.t])
        m = len(self.t)
        self.Cpi = np.tile(np.eye(3), (m, 1, 1))
        self.ep = np.zeros(m)
        # Sparse pattern of owned block rows.
        r = np.repeat(self.t, 4, axis=1).ravel()
        c = np.tile(self.t, (1, 4)).ravel()
        self.sel = np.flatnonzero(r < self.no)
        nl = len(self.gid)
        key, inv = np.unique(r[self.sel].astype(np.int64) * nl + c[self.sel], return_inverse=True)
        self.pos = np.full(len(r), -1, np.int32)
        self.pos[self.sel] = inv
        self.nnz = len(key)
        self.ptr = np.r_[0, np.cumsum(np.bincount(key // nl, minlength=self.no))]
        self.col = (key % nl).astype(np.int32)

    def assemble(self, x: np.ndarray, tangent: bool = True, chunk: int = 25000) -> tuple:
        """Owned residual rows, block matrix and energy; elements in chunks."""
        f = np.zeros((len(self.gid), 3))
        data = np.zeros((self.nnz, 9)) if tangent else None
        W = 0.0
        new = (np.empty_like(self.Cpi), np.empty_like(self.ep))
        ok = True
        for a in range(0, len(self.t), chunk):
            s = slice(a, a + chunk)
            t = self.t[s]
            try:
                fe, Ke, w, st = solid_response(
                    self.G[s],
                    self.V[s],
                    x[t],
                    self.Cpi[s],
                    self.ep[s],
                    np.tile(self.mat, (len(t), 1)),
                    tangent=tangent,
                )
            except ModelError:
                ok = False
                break
            for q in range(3):
                f[:, q] += np.bincount(t.ravel(), fe[:, :, q].ravel(), len(f))
            W += float(w[self.mine[s]].sum())
            new[0][s], new[1][s] = st["Cpi"], st["ep"]
            if tangent:
                p = self.pos[16 * a : 16 * (a + len(t))]
                B = Ke.transpose(0, 1, 3, 2, 4).reshape(-1, 9)
                k = p >= 0
                for q in range(9):
                    data[:, q] += np.bincount(p[k], B[k, q], self.nnz)
        if not self.comm.allreduce(int(ok)) == self.comm.size:
            raise ModelError("Inverted element in distributed trial state")
        A = None
        if tangent:
            A = sparse.bsr_matrix((data.reshape(-1, 3, 3), self.col, self.ptr), shape=(3 * self.no, 3 * len(self.gid)))
        return f[: self.no], A, float(self.comm.allreduce(W)), new


class DistributedPreconditioner:
    """Chebyshev smoothing plus one distributed aggregation level."""

    def __init__(self, mesh: DistributedBlock, A: sparse.bsr_matrix, x: np.ndarray) -> None:
        self.m = mesh
        comm, halo, no = mesh.comm, mesh.halo, mesh.no
        n2 = np.sqrt(np.sum(A.data**2, axis=(1, 2)))
        row = np.repeat(np.arange(no), np.diff(A.indptr))
        own = A.indices < no
        diag = np.zeros(no)
        d = row == A.indices
        diag[row[d]] = n2[d]
        k = own & (n2 > 0.02 * np.sqrt(diag[row] * diag[np.minimum(A.indices, no - 1)]))
        free = mesh.end[:no] == 0
        graph = sparse.csr_matrix((np.ones(k.sum(), np.int8), (row[k], A.indices[k])), shape=(no, no))
        del n2, row, own, d, k
        self.A = A.tocsr()
        A.data = np.zeros((0, 3, 3))  # the block copy is no longer needed
        self.Di = 1 / self.A.diagonal()
        agg = _aggregate(graph, ~free)
        del graph
        nc = int(agg.max()) + 1
        counts = comm.allgather(nc)
        off = int(np.sum(counts[: comm.rank]))
        self.nc = int(np.sum(counts))
        B = np.zeros((no, 3, 6))
        c = x[:no]
        B[:, [0, 1, 2], [0, 1, 2]] = 1
        nodes = np.flatnonzero(agg >= 0)
        cnt = np.bincount(agg[nodes], minlength=nc)
        ctr = np.stack([np.bincount(agg[nodes], c[nodes, q], nc) for q in range(3)], 1) / cnt[:, None]
        y = np.zeros_like(c)
        y[nodes] = c[nodes] - ctr[agg[nodes]]
        for q, (i, j) in enumerate(((1, 2), (2, 0), (0, 1))):
            B[:, i, 3 + q], B[:, j, 3 + q] = -y[:, j], y[:, i]
        order = nodes[np.argsort(agg[nodes], kind="stable")]
        pos = np.arange(len(order)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        pad = np.zeros((nc, max(int(cnt.max()), 2), 3, 6))
        pad[agg[order], pos] = B[order]
        Q, R = np.linalg.qr(pad.reshape(nc, -1, 6))
        rd = np.abs(np.einsum("nii->ni", R))
        good = rd > 1e-9 * rd.max(1, keepdims=True)
        Q = (Q * good[:, None]).reshape(nc, -1, 3, 6)
        T = np.zeros((no, 3, 6))
        T[order] = Q[agg[order], pos]
        # Coarse near-kernel: rigid modes about the global origin, expressed in the local bases.
        Bg = np.zeros((no, 3, 6))
        Bg[:, [0, 1, 2], [0, 1, 2]] = 1
        for q, (i, j) in enumerate(((1, 2), (2, 0), (0, 1))):
            Bg[:, i, 3 + q], Bg[:, j, 3 + q] = -c[:, j], c[:, i]
        Bg *= free[:, None, None]
        Bc = np.zeros((nc, 6, 6))
        np.add.at(Bc, agg[nodes], np.einsum("nij,nik->njk", T[nodes], Bg[nodes]))
        Bc = np.concatenate(comm.allgather(Bc)).reshape(-1, 6)
        # Tentative prolongator over owned and ghost rows.
        aggl = halo.pull(np.where(agg >= 0, agg + off, -1).astype(float)[:, None])[:, 0].astype(int)
        Tl = halo.pull(T)
        on = np.flatnonzero(aggl >= 0)
        r = (3 * on[:, None, None] + np.arange(3)[None, :, None]) * np.ones((1, 1, 6), int)
        cc = (6 * aggl[on][:, None, None] + np.arange(6)[None, None]) * np.ones((1, 3, 1), int)
        Tl = sparse.csr_matrix((Tl[on].ravel(), (r.ravel(), cc.ravel())), shape=(3 * len(mesh.gid), 6 * self.nc))
        Tl.eliminate_zeros()
        self.hi = 1.1 * self._radius()
        P = (Tl[: 3 * no] - sparse.diags(4 / (3 * self.hi / 1.1) * self.Di) @ (self.A @ Tl)).tocoo()
        # The Galerkin product needs smoothed rows of ghost nodes as well.
        AP = self.A @ self._ghost_rows(P.tocsr())
        P = P.tocsr()
        del Tl
        Ac = (P.T @ AP).tocoo()
        del AP
        parts = comm.allgather((Ac.row.astype(np.int32), Ac.col.astype(np.int32), Ac.data))
        Ac = sparse.coo_matrix(
            (
                np.concatenate([p[2] for p in parts]),
                (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])),
            ),
            shape=(6 * self.nc, 6 * self.nc),
        ).tocsr()
        z = Ac.diagonal()
        Ac = Ac + sparse.diags(np.where(z <= 1e-12 * z.max(), z.max(), 0.0))
        self.P, self.PT = P, P.T.tocsr()
        self.coarse = Multigrid(Ac.tocsr(), Bc, 6)

    def _ghost_rows(self, P: sparse.csr_matrix) -> sparse.csr_matrix:
        """Append the prolongator rows of ghost nodes received from neighbours."""
        h = self.m.halo
        if not h.recv and not h.send:
            return P
        comm = h.comm
        out = {}
        for q, i in h.send.items():
            rows = (3 * i[:, None] + np.arange(3)).ravel()
            S = P[rows]
            out[q] = (S.indptr, S.indices, S.data)
        reqs = [comm.isend(v, dest=q, tag=9) for q, v in out.items()]
        blocks = {}
        for p in h.recv:
            blocks[p] = comm.recv(source=p, tag=9)
        for r in reqs:
            r.wait()
        ng = len(h.ghosts)
        r, c, v = [], [], []
        for p, (ptr, ind, dat) in blocks.items():
            rows = (3 * (h.recv[p] - h.no)[:, None] + np.arange(3)).ravel()
            r.append(np.repeat(rows, np.diff(ptr)))
            c.append(ind)
            v.append(dat)
        G = sparse.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(3 * ng, P.shape[1]))
        return sparse.vstack([P, G], format="csr")

    def matvec(self, v: np.ndarray) -> np.ndarray:
        """Distributed product with a halo exchange."""
        return self.A @ self.m.halo.pull(v.reshape(-1, 3)).ravel()

    def _dot(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(self.m.comm.allreduce(float(a @ b)))

    def _radius(self) -> float:
        no = self.m.no
        v = np.sin(1.0 + 3.7 * self.m.gid[:no, None] + np.arange(3) * 1.3).ravel()
        lam = 1.0
        for _ in range(12):
            v = v / np.sqrt(self._dot(v, v))
            v = self.Di * self.matvec(v)
            lam = np.sqrt(self._dot(v, v))
        return lam

    def smooth(self, b: np.ndarray, x: np.ndarray | None) -> np.ndarray:
        """Chebyshev polynomial smoother (three products)."""
        lo = self.hi / 8
        th, de = (self.hi + lo) / 2, (self.hi - lo) / 2
        p = self.Di * (b if x is None else b - self.matvec(x)) / th
        x = p.copy() if x is None else x + p
        rho = de / th
        for _ in range(2):
            new = 1 / (2 * th / de - rho)
            p = new * rho * p + 2 * new / de * self.Di * (b - self.matvec(x))
            x = x + p
            rho = new
        return x

    def apply(self, b: np.ndarray) -> np.ndarray:
        """Symmetric two-level cycle with a replicated multigrid coarse solve."""
        x = self.smooth(b, None)
        rc = np.asarray(self.m.comm.allreduce(self.PT @ (b - self.matvec(x))))
        x = x + self.P @ self.coarse.cycle(rc)
        return self.smooth(b, x)

    def solve(self, b: np.ndarray, tol: float, limit: int = 200) -> tuple:
        """Preconditioned conjugate gradients."""
        x = np.zeros_like(b)
        r = b.copy()
        z = self.apply(r)
        p = z.copy()
        rz = self._dot(r, z)
        bn = np.sqrt(self._dot(b, b))
        for it in range(1, limit + 1):
            Ap = self.matvec(p)
            curv = self._dot(p, Ap)
            require(curv > 0, "Distributed tangent is not positive definite")
            al = rz / curv
            x += al * p
            r -= al * Ap
            if np.sqrt(self._dot(r, r)) < tol * bn:
                return x, it
            z = self.apply(r)
            new = self._dot(r, z)
            p = z + new / rz * p
            rz = new
        raise ModelError("Distributed conjugate gradients did not converge")


def solve_block(
    cells: tuple = (8, 8, 8),
    size: tuple = (1.0, 1.0, 1.0),
    stretch: float = 0.1,
    steps: int = 1,
    E: float = 210e9,
    nu: float = 0.3,
    yield_stress: float | None = None,
    hardening: float = 0.0,
    taper: float = 0.1,
    tolerance: float = 1e-8,
    max_iterations: int = 25,
    comm: object = None,
) -> dict:
    """Stretch a waisted block with fully clamped ends (a genuine 3D field)."""
    comm = comm or communicator()
    cells = tuple(integer(int(c), "cells", 2, 400) for c in cells)
    size = tuple(num(float(c), "size", 1e-9, 1e6) for c in size)
    e = num(float(stretch), "stretch", -0.6, 3)
    ns = integer(steps, "steps", 1, 200)
    E, nu = num(float(E), "E", 1e-6, 1e15), num(float(nu), "nu", 0, 0.45)
    sy = np.inf if yield_stress is None else num(float(yield_stress), "yield", 1e-9, 1e15)
    tol = num(tolerance, "tolerance", 1e-12, 1e-4)
    mat = (E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu)), sy, num(float(hardening), "H", 0, 1e15))
    t0 = time.perf_counter()
    mesh = DistributedBlock(comm, cells, size, mat, num(float(taper), "taper", 0, 0.5))
    no = mesh.no
    fixed = mesh.end != 0
    keep = np.repeat(~fixed[:no], 3).astype(float)
    kcol = np.repeat(~fixed, 3).astype(float)
    x = mesh.X.copy()
    clock = {"setup": time.perf_counter() - t0, "assembly": 0.0, "preconditioner": 0.0, "krylov": 0.0}
    hist = []
    total = dict.fromkeys(("newton", "krylov"), 0)

    def norm(v: np.ndarray) -> float:
        return float(np.sqrt(comm.allreduce(float(np.sum(v * v)))))

    def timed(name: str, fn: object, *a: object) -> object:
        s = time.perf_counter()
        r = fn(*a)
        clock[name] += time.perf_counter() - s
        return r

    for step in range(1, ns + 1):
        jump = np.zeros_like(x)
        jump[mesh.end == 1, 0] = e * size[0] / ns
        its = []
        for it in range(max_iterations + 1):
            f, A, W, new = timed("assembly", mesh.assemble, x)
            r = f.ravel()
            moving = it == 0
            ref = max(norm(r * (1 - keep)), 1e-300)
            err = norm(r * keep) / ref
            if not moving and err < tol:
                break
            require(it < max_iterations, "Distributed Newton did not converge")
            rhs = -r * keep
            if moving:
                rhs -= keep * (A @ jump.ravel())
            # Dirichlet rows/columns become identity while the block pattern is kept.
            row = np.repeat(np.arange(no), np.diff(A.indptr))
            A.data *= keep.reshape(-1, 3)[row][:, :, None]
            A.data *= kcol.reshape(-1, 3)[A.indices][:, None, :]
            A.data[(row == A.indices) & fixed[row]] = np.eye(3) * E * size[0] / cells[0]
            del row, r
            pc = timed("preconditioner", DistributedPreconditioner, mesh, A, x)
            del A
            dx, k = timed("krylov", pc.solve, rhs, 1e-6 if it else 1e-5)
            its.append(k)
            coarse = pc.coarse.n
            del pc
            step_x = mesh.halo.pull(dx.reshape(-1, 3)) + jump if moving else mesh.halo.pull(dx.reshape(-1, 3))
            al = 1.0
            for _ in range(12):
                try:
                    if al < 1 or not moving:
                        timed("assembly", mesh.assemble, x + al * step_x, False)
                    elif np.isfinite(mat[2]) or e < 0:
                        timed("assembly", mesh.assemble, x + step_x, False)
                    break
                except ModelError:
                    al *= 0.5
            require(al == 1.0 or not moving, "Load step inverts elements; use more steps")
            x = x + al * step_x
            jump[:] = 0
        mesh.Cpi, mesh.ep = new
        react = np.array(comm.allreduce(np.sum(f[mesh.end[:no] == 1], axis=0)))
        total["newton"] += len(its)
        total["krylov"] += sum(its)
        hist.append(
            {
                "stretch": e * step / ns,
                "reaction_N": react.tolist(),
                "strain_energy_J": W,
                "relative_residual": err,
                "newton_iterations": len(its),
                "krylov_iterations": its,
                "max_equivalent_plastic_strain": max(comm.allgather(float(mesh.ep.max()))),
            }
        )
        if comm.rank == 0:
            LOG.info("step %d residual %.2e newton %d", step, err, len(its))
    mid = np.flatnonzero((mesh.s[:no] == [0.5, 0.0, 0.5]).all(1))
    probe = [q for q in comm.allgather((x[mid[0]] - mesh.X[mid[0]]).tolist() if len(mid) else None) if q]
    rss = comm.allgather(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    owned = comm.allgather(no)
    ne = int(comm.allreduce(int(mesh.mine.sum())))
    return {
        "ranks": comm.size,
        "nodes": mesh.N,
        "elements": ne,
        "total_dofs": 3 * mesh.N,
        "free_dofs": 3 * (mesh.N - 2 * (cells[1] + 1) * (cells[2] + 1)),
        "owned_nodes_per_rank": owned,
        "coarse_level_sizes": coarse,
        "history": hist,
        "newton_iterations": total["newton"],
        "krylov_iterations": total["krylov"],
        "waist_displacement_m": probe[0] if probe else None,
        "seconds": time.perf_counter() - t0,
        "phase_seconds_rank0": clock,
        "peak_memory_MB_per_rank": rss,
        "scope": "MPI slab decomposition of a structured tetrahedral block, neo-Hookean or multiplicative J2. "
        "Fine-level data are distributed; the coarse grid is replicated on every rank, which limits scaling "
        "to moderate rank counts.",
    }


def distributed_block(
    cells: list,
    stretch: float,
    steps: int = 1,
    E: float = 210e9,
    nu: float = 0.3,
    yield_stress: float | None = None,
    hardening: float = 0.0,
    taper: float = 0.1,
    ranks: int = 1,
) -> dict:
    """Catalogue entry: run in process, or launch MPI ranks when requested."""
    require(isinstance(cells, list) and len(cells) == 3, "Three cell counts required")
    cells = [integer(c, "cells", 2, 40) for c in cells]
    require(np.prod(cells) <= 30000, "Interactive limit 30000 cells; use the command line for larger runs")
    n = integer(ranks, "ranks", 1, 16)
    if n == 1:
        return solve_block(cells, (1, 1, 1), stretch, steps, E, nu, yield_stress, hardening, taper, comm=SerialComm())
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    exe = shutil.which("mpiexec")
    require(exe is not None, "mpiexec not found; install an MPI library and mpi4py, or use ranks = 1")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "r.json"
        cmd = [
            exe,
            "-n",
            str(n),
            sys.executable,
            "-m",
            "kernels.structures.distributed_solver",
            "--cells",
            *map(str, cells),
            "--stretch",
            repr(float(stretch)),
            "--steps",
            str(steps),
            "--E",
            repr(float(E)),
            "--nu",
            repr(float(nu)),
            "--taper",
            repr(float(taper)),
            "--hardening",
            repr(float(hardening)),
            "--out",
            str(out),
        ]
        if yield_stress is not None:
            cmd += ["--yield-stress", repr(float(yield_stress))]
        done = subprocess.run(
            cmd,
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=170,
            check=False,
        )
        require(done.returncode == 0 and out.is_file(), "MPI run failed: " + done.stderr[-300:])
        return json.loads(out.read_text())


def main() -> None:
    """Command line entry for mpiexec."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells", type=int, nargs=3, default=[8, 8, 8])
    p.add_argument("--size", type=float, nargs=3, default=[1, 1, 1])
    p.add_argument("--stretch", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--E", type=float, default=210e9)
    p.add_argument("--nu", type=float, default=0.3)
    p.add_argument("--yield-stress", type=float)
    p.add_argument("--hardening", type=float, default=0.0)
    p.add_argument("--taper", type=float, default=0.1)
    p.add_argument("--out")
    a = p.parse_args()
    comm = communicator()
    logging.basicConfig(level=logging.INFO if comm.rank == 0 else logging.WARNING)
    r = solve_block(
        tuple(a.cells),
        tuple(a.size),
        a.stretch,
        a.steps,
        a.E,
        a.nu,
        a.yield_stress,
        a.hardening,
        a.taper,
        comm=comm,
    )
    if comm.rank == 0:
        text = json.dumps(r, indent=2)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.write(text)
        else:
            print(text)


if __name__ == "__main__":
    main()
