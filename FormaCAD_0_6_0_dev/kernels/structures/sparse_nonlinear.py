"""Scalable sparse geometrically nonlinear elastic 3D axial network.

Independent sparse assembly of exact engineering-strain truss force and
geometric stiffness. Load steps with rollback/cutback and equilibrated LU.
"""

from __future__ import annotations
import logging
import time
import numpy as np
from scipy import sparse
from kernels.structures.finite_rotation_path import _solve
from kernels.structures.schema import obj, indexed, items, vector, num, require, integer, ModelError
from kernels.structures.engine import plain

LOG = logging.getLogger(__name__)


class SparseTruss:
    """Preassembled topology; vectorized material and geometric tangents."""

    def __init__(self, project: dict) -> None:
        obj(project, ("nodes", "bars", "loads"), ("nodes", "bars", "loads"), "sparse nonlinear truss")
        nd = indexed(items(project["nodes"], "nodes", 10000, 2), "node")
        self.ids = list(nd)
        ix = {k: i for i, k in enumerate(nd)}
        self.X = np.array([vector(n["xyz"], 3, "xyz", -1e6, 1e6) for n in nd.values()])
        self.N = 3 * len(nd)
        fix = []
        for i, n in enumerate(nd.values()):
            obj(n, ("id", "xyz", "fix"), ("id", "xyz", "fix"), "node")
            f = n["fix"]
            require(
                isinstance(f, list) and len(f) == 3 and all(type(v) is bool for v in f),
                "Three Boolean restraints",
            )
            fix.extend(3 * i + j for j, v in enumerate(f) if v)
        self.fixed = np.array(fix, int)
        self.free = np.setdiff1d(np.arange(self.N), self.fixed)
        require(len(self.free) > 0, "No free coordinates")
        self.bars = indexed(items(project["bars"], "bars", 40000, 1), "bar")
        edges = []
        EA = []
        types = []
        for e in self.bars.values():
            obj(e, ("id", "i", "j", "EA", "kind"), ("id", "i", "j", "EA"), "bar")
            require(e["i"] in ix and e["j"] in ix and e["i"] != e["j"], "Invalid connectivity")
            edges.append([ix[e["i"]], ix[e["j"]]])
            EA.append(num(e["EA"], "axial rigidity", 1e-6, 1e18))
            kind = e.get("kind", "bilateral")
            require(kind in ("bilateral", "tension", "compression"), "Unsupported bar type")
            types.append({"bilateral": 0, "tension": 1, "compression": -1}[kind])
        self.ends = np.asarray(edges)
        self.EA = np.asarray(EA)
        self.kind = np.asarray(types)
        self.reference_chord = self.X[self.ends[:, 1]] - self.X[self.ends[:, 0]]
        self.L0 = np.linalg.norm(self.reference_chord, axis=1)
        require(np.min(self.L0) > 1e-9, "Zero reference length")
        self.dofs = (3 * self.ends[:, :, None] + np.arange(3)).reshape(-1, 6)
        self.rows = np.repeat(self.dofs, 6, axis=1).ravel()
        self.cols = np.tile(self.dofs, (1, 6)).ravel()
        self.F = np.zeros(self.N)
        for r in items(project["loads"], "loads", 30000, 1):
            obj(r, ("node", "f"), ("node", "f"), "load")
            require(r["node"] in ix, "Unknown node")
            i = ix[r["node"]]
            self.F[3 * i : 3 * i + 3] += vector(r["f"], 3, "nodal force", -1e15, 1e15)
        require(np.any(self.F[self.free]), "No free excitation")

    def evaluate(self, u: np.ndarray, tangent: bool = True) -> tuple:
        v = u.reshape(-1, 3)
        delta = v[self.ends[:, 1]] - v[self.ends[:, 0]]
        d = self.reference_chord + delta
        l = np.linalg.norm(d, axis=1)
        require(np.min(l) > 1e-10, "Collapsed member")
        n = d / l[:, None]
        # Rationalized length difference avoids catastrophic cancellation
        # when a very stiff element extends by only a few nanometres.
        extension = (2 * np.sum(self.reference_chord * delta, axis=1) + np.sum(delta * delta, axis=1)) / (l + self.L0)
        strain = extension / self.L0
        active = (self.kind == 0) | (self.kind * strain >= 0)
        N = self.EA * strain * active
        fe = N[:, None] * n
        fint = np.zeros(self.N)
        np.add.at(fint, self.dofs.ravel(), np.c_[-fe, fe].ravel())
        K = None
        if tangent:
            P = n[:, :, None] * n[:, None, :]
            a = (self.EA / self.L0 * active)[:, None, None] * P + (N / l)[:, None, None] * (np.eye(3) - P)
            local = np.concatenate([np.concatenate([a, -a], axis=2), np.concatenate([-a, a], axis=2)], axis=1)
            K = sparse.coo_matrix((local.ravel(), (self.rows, self.cols)), shape=(self.N, self.N)).tocsc()
        return fint, K, N, float(0.5 * np.sum(self.EA * self.L0 * strain**2 * active))


def sparse_nonlinear_truss(
    project: dict, load_factors: list[float], tolerance: float = 1e-7, max_iterations: int = 25
) -> dict:
    """Sparse elastic axial-network continuation with residual-gated cutbacks."""
    sy = SparseTruss(project)
    factors = vector(load_factors, len(items(load_factors, "load factors", 500, 1)), "factor", -1e6, 1e6)
    require(len(factors) * len(sy.EA) <= 2_000_000, "Element-step work budget")
    tol = num(tolerance, "tolerance", 1e-10, 1e-4)
    mi = integer(max_iterations, "iterations", 2, 100)
    free = sy.free
    u = np.zeros(sy.N)
    previous = 0.0
    pending = list(factors)
    rows = []
    cuts = 0
    while pending:
        t = pending[0]
        v = u.copy()
        converged = False
        scale = max(1.0, abs(t) * np.linalg.norm(sy.F[free]))
        try:
            for it in range(mi):
                F, K, N, E = sy.evaluate(v)
                r = (F - t * sy.F)[free]
                err = np.linalg.norm(r) / scale
                if err <= tol:
                    converged = True
                    break
                dx = _solve(K[free, :][:, free], -r)
                for ls in range(16):
                    q = v.copy()
                    q[free] += dx * 2.0 ** (-ls)
                    ff, *_ = sy.evaluate(q, False)
                    if np.linalg.norm((ff - t * sy.F)[free]) < np.linalg.norm(r):
                        v = q
                        break
                else:
                    raise ModelError("Sparse truss line search failed")
        except ModelError:
            converged = False
        if not converged:
            cuts += 1
            require(cuts <= 24 and abs(t - previous) > 1e-10, "Sparse nonlinear path did not converge")
            pending.insert(0, (previous + t) / 2)
            continue
        previous = t
        u = v
        pending.pop(0)
        rows.append(
            {
                "factor": t,
                "iterations": it + 1,
                "relative_residual": err,
                "energy_J": E,
                "max_displacement_m": float(np.max(np.linalg.norm(u.reshape(-1, 3), axis=1))),
            }
        )
    F, K, N, E = sy.evaluate(u)
    reaction = np.zeros(sy.N)
    reaction[sy.fixed] = (F - previous * sy.F)[sy.fixed]
    return plain(
        {
            "nodes": sy.ids,
            "displacements_m": u.reshape(-1, 3),
            "reactions_N": reaction.reshape(-1, 3),
            "bars": list(sy.bars),
            "axial_forces_N": N,
            "history": rows,
            "cutbacks": cuts,
            "free_dofs": len(free),
            "tangent_nonzeros": K.nnz,
            "scope": "Sparse nonlinear elastic axial network, unilateral bar active sets; no material plasticity or general shell contact",
        }
    )


def nonlinear_chain_qualification(
    nodes: int = 2001, EA: float = 1e7, force: float = 1e5, length: float = 100.0
) -> dict:
    """Executed large nonlinear axial-chain comparison to closed-form elongation."""
    n = integer(nodes, "nodes", 2, 10000)
    ea = num(EA, "EA", 1.0, 1e18)
    P = num(force, "force", 1e-6, 0.25 * ea)
    L = num(length, "length", 1e-6, 1e6)
    nd = [{"id": f"N{i}", "xyz": [i * L / (n - 1), 0, 0], "fix": [i == 0, True, True]} for i in range(n)]
    es = [{"id": f"B{i}", "i": f"N{i}", "j": f"N{i + 1}", "EA": ea} for i in range(n - 1)]
    t = time.perf_counter()
    r = sparse_nonlinear_truss({"nodes": nd, "bars": es, "loads": [{"node": f"N{n - 1}", "f": [P, 0, 0]}]}, [0.5, 1.0])
    elapsed = time.perf_counter() - t
    actual = r["displacements_m"][-1][0]
    exact = P * L / ea
    error = abs(actual - exact) / exact
    force_error = max(abs(x - P) for x in r["axial_forces_N"]) / P
    require(error < 1e-6 and force_error < 1e-6, "Large chain analytical benchmark failure")
    LOG.info("Nonlinear chain benchmark %s nodes in %.3f seconds", n, elapsed)
    return {
        "nodes": n,
        "bars": n - 1,
        "free_dofs": r["free_dofs"],
        "tangent_nonzeros": r["tangent_nonzeros"],
        "exact_tip_m": exact,
        "computed_tip_m": actual,
        "relative_tip_error": error,
        "maximum_bar_force_relative_error": force_error,
        "seconds": elapsed,
        "history": r["history"],
        "passed": True,
        "scope": "Synthetic constrained axial nonlinear chain only; not independent industry qualification",
    }
