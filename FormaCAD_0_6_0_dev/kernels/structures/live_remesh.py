"""In-path conforming tetrahedral refinement and elastic reequilibration."""

from __future__ import annotations
import logging
import itertools
import numpy as np
from scipy import sparse
from kernels.structures.nonlinear_mixed import solid_tangent
from kernels.structures.finite_rotation_path import _solve
from kernels.structures.schema import obj, items, indexed, vector, integer, num, require, ModelError
from kernels.structures.engine import plain

LOG = logging.getLogger(__name__)


def adaptive_hyperelastic_tet(
    project: dict,
    load_factors: list,
    current_edge_limit_m: float,
    max_refinements: int = 4,
    tolerance: float = 1e-7,
) -> dict:
    """Finite-strain T4 path; refine the accepted current mesh, transfer and resolve.

    Reference material and affine current displacement transfer exactly on
    bisection. No history variables exist for this hyperelastic constitutive
    law. Dead nodal loads retain their original identity; common boundary-edge
    prescribed components are linearly interpolated. No remeshing of inverted
    elements or general inelastic stress-history mapping is claimed.
    """
    obj(project, ("nodes", "solids"), ("nodes", "solids"), "adaptive solid")
    ns = indexed(items(project["nodes"], "nodes", 3000, 4), "node")
    names = list(ns)
    ix = {k: i for i, k in enumerate(names)}
    X = []
    fixed = []
    pre = []
    loads = []
    for n in ns.values():
        obj(n, ("id", "xyz", "fix", "prescribed", "force"), ("id", "xyz", "fix"), "solid node")
        X.append(vector(n["xyz"], 3, "reference position", -1e5, 1e5))
        f = n["fix"]
        require(isinstance(f, list) and len(f) == 3 and all(type(v) is bool for v in f), "Boolean restraints")
        fixed.append(f)
        p = vector(n.get("prescribed", [0] * 3), 3, "prescribed vector", -1e5, 1e5)
        require(all(v == 0 or b for v, b in zip(p, f, strict=True)), "Prescribed free coordinate")
        pre.append(p)
        loads.append(vector(n.get("force", [0] * 3), 3, "dead nodal force", -1e15, 1e15))
    X, fixed, pre, loads = map(np.asarray, (X, fixed, pre, loads))
    u = np.zeros_like(X)
    elements = []
    for e in indexed(items(project["solids"], "T4 elements", 5000, 1), "solid").values():
        obj(e, ("id", "nodes", "mu", "lambda"), ("id", "nodes", "mu", "lambda"), "solid")
        a = e["nodes"]
        require(len(a) == 4 and len(set(a)) == 4 and set(a) <= set(ix), "T4 connectivity")
        ids = [ix[k] for k in a]
        require(np.linalg.det(X[ids][1:] - X[ids][0]) > 1e-12, "Positive signed reference volume required")
        elements.append((e["id"], ids, num(e["mu"], "mu", 1, 1e15), num(e["lambda"], "lambda", 0, 1e15)))
    require(set(itertools.chain.from_iterable(e[1] for e in elements)) == set(range(len(X))), "Isolated node")
    limit = num(current_edge_limit_m, "current edge limit", 1e-6, 1e6)
    budget = integer(max_refinements, "refinements", 0, 10)
    tol = num(tolerance, "tolerance", 1e-10, 1e-4)
    factors = vector(load_factors, len(items(load_factors, "load factors", 200, 1)), "factor", -1e3, 1e3)
    pending = list(factors)
    last = 0.0
    cuts = 0
    refinement = 0
    history = []
    events = []

    def assemble(v: np.ndarray) -> tuple:
        N = 3 * len(X)
        I = np.zeros(N)
        rows = []
        cols = []
        vals = []
        energy = 0.0
        jac = []
        for _, a, mu, lam in elements:
            f, K, W, J = solid_tangent(X[a], X[a] + v[a], mu, lam)
            dof = (3 * np.asarray(a)[:, None] + np.arange(3)).ravel()
            I[dof] += f
            rows.extend(np.repeat(dof, 12))
            cols.extend(np.tile(dof, 12))
            vals.extend(K.ravel())
            energy += W
            jac.append(J)
        return I, sparse.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsc(), energy, min(jac)

    def solve(start: np.ndarray, t: float) -> tuple:
        v = start.copy()
        v[fixed] = t * pre[fixed]
        free = np.flatnonzero(~fixed.ravel())
        scale = max(1.0, np.linalg.norm(t * loads), max(e[2] for e in elements) * np.linalg.norm(t * pre))
        for it in range(60):
            F, K, W, J = assemble(v)
            R = F - t * loads.ravel()
            err = np.linalg.norm(R[free]) / scale
            if err < tol:
                return v, err, W, J, it + 1
            dx = _solve(K[free, :][:, free], -R[free])
            for ls in range(18):
                q = v.copy()
                q.ravel()[free] += dx * 2.0 ** (-ls)
                try:
                    rf, *_ = assemble(q)
                    if np.linalg.norm((rf - t * loads.ravel())[free]) < np.linalg.norm(R[free]):
                        v = q
                        break
                except ModelError:
                    continue
            else:
                raise ModelError("Solid line search failed")
        raise ModelError("Solid equilibrium did not converge")

    def longest() -> tuple:
        current = X + u
        edges = {tuple(sorted((i, j))) for _, a, _, _ in elements for i, j in itertools.combinations(a, 2)}
        edge = max(sorted(edges), key=lambda e: np.linalg.norm(current[e[0]] - current[e[1]]))
        return edge, float(np.linalg.norm(current[edge[0]] - current[edge[1]]))

    while pending:
        t = pending[0]
        try:
            v, err, W, J, it = solve(u, t)
        except ModelError:
            cuts += 1
            require(cuts <= 24 and abs(t - last) > 1e-10, "Adaptive solid load path exhausted")
            pending.insert(0, (last + t) / 2)
            continue
        u = v
        last = t
        pending.pop(0)
        edge, length = longest()
        while length > limit and refinement < budget:
            a, b = edge
            m = len(X)
            # Boundary face incidence determines whether the split edge is external.
            faces = {}
            for _, el, _, _ in elements:
                for face in itertools.combinations(el, 3):
                    key = tuple(sorted(face))
                    faces[key] = faces.get(key, 0) + 1
            boundary = any(a in f and b in f and count == 1 for f, count in faces.items())
            fmid = (fixed[a] & fixed[b]) if boundary else np.zeros(3, bool)
            pmid = np.where(fmid, 0.5 * (pre[a] + pre[b]), 0.0)
            X = np.vstack([X, 0.5 * (X[a] + X[b])])
            u = np.vstack([u, 0.5 * (u[a] + u[b])])
            fixed = np.vstack([fixed, fmid])
            pre = np.vstack([pre, pmid])
            loads = np.vstack([loads, np.zeros(3)])
            generated = f"RM{refinement + 1}"
            require(generated not in names, "Generated node collision")
            names.append(generated)
            new = []
            split = 0
            for name, el, mu, lam in elements:
                if a in el and b in el:
                    split += 1
                    for k, suffix in ((a, "A"), (b, "B")):
                        new.append((f"{name}_{refinement + 1}{suffix}", [m if z == k else z for z in el], mu, lam))
                else:
                    new.append((name, el, mu, lam))
            elements = new
            refinement += 1
            require(len(elements) <= 8000 and len(X) <= 4000, "Refined solid work budget")
            # Evaluate transferred state before reequilibrium to verify energy conservation.
            _, _, transferred_energy, _ = assemble(u)
            before = W
            require(
                abs(transferred_energy - before) <= 1e-8 * max(1.0, abs(before)),
                "Elastic state transfer energy mismatch",
            )
            u, err, W, J, iterations = solve(u, t)
            events.append(
                {
                    "factor": t,
                    "edge": [names[a], names[b]],
                    "new_node": generated,
                    "split_elements": split,
                    "old_energy_J": before,
                    "transferred_energy_J": transferred_energy,
                    "reequilibrated_energy_J": W,
                    "relative_residual": err,
                    "iterations": iterations,
                }
            )
            edge, length = longest()
        history.append(
            {
                "factor": t,
                "nodes": len(X),
                "elements": len(elements),
                "relative_residual": err,
                "strain_energy_J": W,
                "minimum_J": J,
                "maximum_current_edge_m": length,
                "indicator_satisfied": length <= limit,
                "iterations": it,
            }
        )
    LOG.info("Live T4 refinement: %s mesh subdivisions", refinement)
    return plain(
        {
            "nodes": [{"id": name, "xyz": p, "fix": f} for name, p, f in zip(names, X, fixed, strict=True)],
            "solids": [
                {"id": name, "nodes": [names[i] for i in a], "mu": mu, "lambda": lam} for name, a, mu, lam in elements
            ],
            "displacements_m": u,
            "history": history,
            "refinement_events": events,
            "cutbacks": cuts,
            "scope": "In-path conforming elastic T4 edge refinement with transferred displacement, reference material, boundary values and reequilibration; no inelastic history, crack remeshing or guaranteed distortion repair",
        }
    )
