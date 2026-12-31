"""Nonlinear node/facet friction and irreversible cohesive network equilibrium.

The contact target is a fixed oriented triangular surface; the source is a
spring-supported point. Cohesive fracture propagates only along preinserted
scalar interfaces. Neither is unrestricted three-dimensional contact/fracture.
"""

from __future__ import annotations
import logging
import numpy as np
from scipy import sparse
from scipy.optimize import root
from kernels.structures.engine import plain
from kernels.structures.finite_rotation_path import _solve
from kernels.structures.schema import obj, indexed, items, num, vector, require, integer, ModelError

LOG = logging.getLogger(__name__)


def triangular_contact_equilibrium(
    point: list[float],
    surface: dict,
    anchor_stiffness: list[float],
    forces: list[list[float]],
    normal_penalty: float,
    tangent_penalty: float,
    friction: float,
    search_distance: float = 1.0,
) -> dict:
    """Incremental static point-to-rigid-triangular-facet penalty Coulomb contact.

    Projection is accepted only on triangle interiors (including boundaries).
    Tangential return mapping retains history on a facet and resets at a new
    facet explicitly. Search is local; no edge-edge or deformable master contact.
    """
    X = np.array(vector(point, 3, "point", -1e5, 1e5))
    k = np.array(vector(anchor_stiffness, 3, "anchor stiffness", 1e-6, 1e15))
    kn = num(normal_penalty, "normal penalty", 1e-6, 1e18)
    kt = num(tangent_penalty, "tangent penalty", 1e-6, 1e18)
    mu = num(friction, "Coulomb coefficient", 0, 10)
    rmax = num(search_distance, "search distance", 1e-8, 1e4)
    obj(surface, ("nodes", "triangles"), ("nodes", "triangles"), "oriented surface")
    ns = indexed(items(surface["nodes"], "nodes", 10000, 3), "node")
    triangles = indexed(items(surface["triangles"], "triangles", 20000, 1), "facet")
    a = []
    b = []
    c = []
    for row in triangles.values():
        ids = row["nodes"]
        require(
            isinstance(ids, list) and len(ids) == 3 and len(set(ids)) == 3 and set(ids) <= set(ns),
            "Invalid facet",
        )
        xyz = [vector(ns[i]["xyz"], 3, "xyz", -1e5, 1e5) for i in ids]
        aa, bb, cc = xyz
        a.append(aa)
        b.append(bb)
        c.append(cc)
    a, b, c = map(np.asarray, (a, b, c))
    v = b - a
    w = c - a
    n = np.cross(v, w)
    l = np.linalg.norm(n, axis=1)
    require(np.min(l) > 1e-12, "Degenerate facet")
    n = n / l[:, None]
    vv = np.sum(v * v, axis=1)
    vw = np.sum(v * w, axis=1)
    ww = np.sum(w * w, axis=1)
    den = vv * ww - vw * vw
    path = [np.array(vector(f, 3, "load N", -1e15, 1e15)) for f in items(forces, "forces", 500, 1)]
    require(len(path) * len(a) <= 500000, "Contact search budget")
    cur = X.copy()
    last = -1
    old_t = np.zeros(3)
    slip_energy = 0.0
    history = []

    def contact(x: np.ndarray) -> tuple:
        d = x - a
        gap = np.sum(d * n, axis=1)
        dp = d - gap[:, None] * n
        dv = np.sum(dp * v, axis=1)
        dw = np.sum(dp * w, axis=1)
        beta = (ww * dv - vw * dw) / den
        gamma = (vv * dw - vw * dv) / den
        candidates = np.flatnonzero(
            (beta >= -1e-9) & (gamma >= -1e-9) & (beta + gamma <= 1 + 1e-9) & (gap < 0) & (gap >= -rmax)
        )
        if not len(candidates):
            return np.zeros(3), -1, 0.0, np.zeros(3), 0.0, False
        j = candidates[np.argmin(abs(gap[candidates]))]
        normal = n[j]
        force = -kn * gap[j]
        dx = x - cur
        tangential = dx - normal * np.dot(normal, dx)
        old = old_t - normal * np.dot(normal, old_t) if j == last else np.zeros(3)
        trial = old - kt * tangential
        norm = np.linalg.norm(trial)
        cap = mu * force
        friction_force = trial * min(1.0, cap / max(norm, 1e-30))
        plastic = (trial - friction_force) / kt
        diss = float(np.linalg.norm(friction_force) * np.linalg.norm(plastic))
        return (
            force * normal + friction_force,
            int(j),
            float(gap[j]),
            friction_force,
            diss,
            norm > cap + 1e-10,
        )

    for load in path:

        def residual(x: np.ndarray) -> np.ndarray:
            return (k * (x - X) - load - contact(x)[0]) / max(1.0, np.linalg.norm(load))

        guess = cur.copy()
        sol = root(residual, guess, method="hybr", options={"xtol": 1e-10})
        if np.linalg.norm(residual(sol.x)) > 1e-7:
            sol = root(residual, X + load / k, method="hybr", options={"xtol": 1e-10})
        x = sol.x
        err = np.linalg.norm(residual(x))
        require(err < 1e-7, "Node/facet equilibrium did not converge")
        # Fail closed if final state penetrates a locally projected facet beyond search range.
        d = x - a
        gap = np.sum(d * n, axis=1)
        dp = d - gap[:, None] * n
        dv = np.sum(dp * v, axis=1)
        dw = np.sum(dp * w, axis=1)
        beta = (ww * dv - vw * dw) / den
        gamma = (vv * dw - vw * dv) / den
        require(
            not np.any((beta >= 0) & (gamma >= 0) & (beta + gamma <= 1) & (gap < -rmax)),
            "Search range exceeded; refine load path or surface patch",
        )
        reaction, j, g, t, dd, slide = contact(x)
        slip_energy += dd
        history.append(
            {
                "position_m": x.copy(),
                "applied_force_N": load,
                "contact_reaction_N": reaction,
                "facet": list(triangles)[j] if j >= 0 else None,
                "gap_m": g,
                "tangential_force_N": t,
                "sliding": slide,
                "friction_dissipation_J": slip_energy,
                "relative_residual": err,
            }
        )
        cur = x
        old_t = t
        last = j
    LOG.info("Node/facet contact solved %s steps", len(history))
    return plain(
        {
            "history": history,
            "scope": "Spring-supported point against fixed oriented triangular patches, local penalty/Coulomb return; no deformable surface, edge-edge, self-contact or general contact search",
        }
    )


def cohesive_network_fracture(
    project: dict, displacement_factors: list[float], tolerance: float = 1e-8, max_iterations: int = 100
) -> dict:
    """Displacement-driven scalar cohesive lattice with crack-front evolution.

    Elastic bulk springs and preinserted opening/compression cohesive links.
    Irreversible maximum-opening history, secant equilibrium iterations,
    explicit fracture energy per link. No arbitrary crack insertion/remeshing.
    """
    obj(project, ("nodes", "links"), ("nodes", "links"), "cohesive network")
    ns = indexed(items(project["nodes"], "nodes", 3000, 2), "node")
    ix = {k: i for i, k in enumerate(ns)}
    n = len(ns)
    fixed = []
    imposed = np.zeros(n)
    for name, r in ns.items():
        obj(r, ("id", "prescribed"), ("id",), "scalar node")
        if "prescribed" in r:
            i = ix[name]
            fixed.append(i)
            imposed[i] = num(r["prescribed"], "reference displacement", -1e5, 1e5)
    require(fixed and np.any(imposed), "Nonzero prescribed displacement required")
    free = np.setdiff1d(np.arange(n), fixed)
    links = indexed(items(project["links"], "links", 10000, 1), "link")
    ends = []
    k = []
    d0 = []
    df = []
    for e in links.values():
        obj(e, ("id", "i", "j", "k", "strength", "fracture_energy"), ("id", "i", "j", "k"), "link")
        require(e["i"] in ix and e["j"] in ix and e["i"] != e["j"], "Bad link connectivity")
        ends.append([ix[e["i"]], ix[e["j"]]])
        stiff = num(e["k"], "stiffness N/m", 1e-8, 1e18)
        k.append(stiff)
        if "strength" in e:
            s = num(e["strength"], "strength N", 1e-8, 1e15)
            G = num(e.get("fracture_energy"), "energy J", 1e-12, 1e15)
            d0.append(s / stiff)
            df.append(2 * G / s)
            require(df[-1] > d0[-1], "Cohesive softening requires sufficient fracture energy")
        else:
            require("fracture_energy" not in e, "Strength required for cohesive link")
            d0.append(np.inf)
            df.append(np.inf)
    ends, k, d0, df = map(np.asarray, (ends, k, d0, df))
    A = sparse.coo_matrix(
        (np.tile([-1.0, 1.0], len(ends)), (np.repeat(np.arange(len(ends)), 2), ends.ravel())),
        shape=(len(ends), n),
    ).tocsc()
    maximum = np.zeros(len(ends))
    u = np.zeros(n)
    history = []
    factors = vector(
        displacement_factors,
        len(items(displacement_factors, "displacement factors", 500, 1)),
        "factor",
        -1e5,
        1e5,
    )
    tol = num(tolerance, "tolerance", 1e-12, 1e-4)
    mi = integer(max_iterations, "iterations", 2, 300)
    require(len(ends) * len(factors) <= 1_000_000, "Cohesive work budget")
    finite = np.isfinite(df)
    for t in factors:
        u[fixed] = t * imposed[fixed]
        for it in range(mi):
            opening = A @ u
            trial = np.maximum(maximum, opening)
            damage = np.zeros(len(ends))
            soft = finite & (trial > d0)
            damage[soft] = np.minimum(1.0, df[soft] * (trial[soft] - d0[soft]) / (trial[soft] * (df[soft] - d0[soft])))
            effective = k * np.where(opening >= 0, 1 - damage, 1.0)
            force = effective * opening
            R = A.T @ force
            scale = max(1.0, np.linalg.norm(R[fixed]))
            err = np.linalg.norm(R[free]) / scale if len(free) else 0.0
            if err < tol:
                break
            K = A.T @ sparse.diags(effective) @ A
            solve = _solve(K[free, :][:, free], -R[free])
            # Secant iterations are damped, and no damage is committed until equilibrium.
            u[free] += 0.7 * solve
        else:
            raise ModelError("Cohesive network failed to converge; refine imposed path")
        maximum = trial
        m = np.minimum(maximum[finite], df[finite])
        s = k[finite] * d0[finite]
        elastic = m <= d0[finite]
        work = np.where(
            elastic,
            0.5 * k[finite] * m * m,
            0.5 * s * d0[finite] + s * (m - d0[finite]) - 0.5 * s * (m - d0[finite]) ** 2 / (df[finite] - d0[finite]),
        )
        dissip = np.zeros(len(ends))
        dissip[finite] = np.maximum(0.0, work - 0.5 * k[finite] * (1 - damage[finite]) * maximum[finite] ** 2)
        history.append(
            {
                "factor": t,
                "displacements_m": u.copy(),
                "nodal_internal_force_N": R,
                "link_force_N": force,
                "damage": damage,
                "fractured_links": [name for name, d in zip(links, damage, strict=True) if d >= 1 - 1e-10],
                "dissipated_energy_J": float(np.sum(dissip)),
                "relative_residual": err,
                "iterations": it + 1,
            }
        )
    return plain(
        {
            "nodes": list(ns),
            "links": list(links),
            "history": history,
            "scope": "Scalar displacement-controlled cohesive lattice; cracks evolve along specified interfaces only; no arbitrary 3D fracture topology",
        }
    )
