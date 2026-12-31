"""Two-sided deformable nodal/facet contact and irreversible cohesive interfaces."""

from __future__ import annotations
import logging
import numpy as np
from scipy.optimize import root
from kernels.structures.schema import obj, items, indexed, vector, num, require
from kernels.structures.engine import plain

LOG = logging.getLogger(__name__)


def deformable_contact_fracture(
    project: dict,
    load_factors: list,
    normal_penalty: float,
    tangent_penalty: float,
    friction: float,
    search_distance: float = 1.0,
) -> dict:
    """Spring-supported deformable triangulated bodies with vertex-face contact.

    Explicit directed pairs permit self-contact between nonincident patches.
    Cohesive interfaces use a scalar mixed opening/shear damage norm and
    unilateral compression, with committed irreversible damage. Nodal springs
    are the bulk constitutive model, not general FE volume elements.
    """
    obj(
        project,
        ("nodes", "facets", "contact_pairs", "cohesive"),
        ("nodes", "facets", "contact_pairs"),
        "interface model",
    )
    nd = indexed(items(project["nodes"], "nodes", 300, 2), "node")
    ids = list(nd)
    ix = {n: i for i, n in enumerate(ids)}
    X = []
    K = []
    fixed = []
    load = []
    for n in nd.values():
        obj(n, ("id", "xyz", "spring", "fix", "force"), ("id", "xyz", "spring", "fix"), "interface node")
        X.append(vector(n["xyz"], 3, "reference point", -1e5, 1e5))
        K.append(vector(n["spring"], 3, "nodal bulk stiffness", 0, 1e15))
        f = n["fix"]
        require(isinstance(f, list) and len(f) == 3 and all(type(v) is bool for v in f), "Boolean fixities")
        fixed.append(f)
        load.append(vector(n.get("force", [0] * 3), 3, "load", -1e15, 1e15))
    X, K, fixed, load = map(np.asarray, (X, K, fixed, load))
    free = np.flatnonzero(~fixed.ravel())
    require(len(free) > 0 and np.all(K.ravel()[free] > 0), "Positive spring stiffness on free DOFs")
    faces = {}
    for e in indexed(items(project["facets"], "facets", 1000, 1), "facet").values():
        obj(e, ("id", "nodes"), ("id", "nodes"), "facet")
        a = e["nodes"]
        require(len(a) == 3 and len(set(a)) == 3 and set(a) <= set(ix), "Facet connectivity")
        faces[e["id"]] = [ix[k] for k in a]
    pairs = []
    for e in items(project["contact_pairs"], "contact pairs", 1000, 1):
        obj(e, ("slave", "facets"), ("slave", "facets"), "directed contact pair")
        require(
            e["slave"] in ix and set(e["facets"]) <= set(faces) and len(e["facets"]) > 0,
            "Contact pair identity",
        )
        j = ix[e["slave"]]
        candidates = [(k, faces[k]) for k in e["facets"] if j not in faces[k]]
        require(candidates, "Nonincident contact facets required")
        pairs.append((j, candidates))
    require(len({j for j, _ in pairs}) == len(pairs), "One candidate group per slave node")
    bonds = []
    for e in indexed(items(project.get("cohesive", []), "cohesive bonds", 1000), "interface").values():
        obj(
            e,
            ("id", "i", "j", "normal", "stiffness", "strength", "fracture_energy"),
            ("id", "i", "j", "normal", "stiffness", "strength", "fracture_energy"),
            "cohesive bond",
        )
        require(e["i"] in ix and e["j"] in ix and e["i"] != e["j"], "Bond connectivity")
        norm = np.asarray(vector(e["normal"], 3, "interface normal", -1, 1))
        require(np.linalg.norm(norm) > 1e-9, "Nonzero normal")
        k = num(e["stiffness"], "bond stiffness", 1e-8, 1e15)
        p = num(e["strength"], "bond strength", 1e-8, 1e15)
        G = num(e["fracture_energy"], "bond fracture energy", 1e-12, 1e15)
        require(2 * G / p > p / k, "Invalid cohesive softening")
        bonds.append((e["id"], ix[e["i"]], ix[e["j"]], norm / np.linalg.norm(norm), k, p / k, 2 * G / p))
    kn = num(normal_penalty, "normal penalty", 1e-8, 1e15)
    kt = num(tangent_penalty, "tangent penalty", 1e-8, 1e15)
    mu = num(friction, "friction", 0, 10)
    search = num(search_distance, "search distance", 1e-8, 1e5)
    factors = vector(load_factors, len(items(load_factors, "factors", 300, 1)), "factor", -1e5, 1e5)
    require(len(factors) * sum(len(p) for _, p in pairs) * len(free) <= 2_000_000, "Contact search work budget")
    previous = X.copy()
    old_contact = {}
    maximum = np.zeros(len(bonds))
    cumulative = 0.0
    history = []

    def forces(x: np.ndarray) -> tuple:
        F = np.zeros_like(x)
        records = []
        current = {}
        diss = 0.0
        for j, candidates in pairs:
            options = []
            for tag, idx in candidates:
                a, b, c = x[idx]
                v = b - a
                w = c - a
                normal = np.cross(v, w)
                mag = np.linalg.norm(normal)
                require(mag > 1e-12, "Collapsed contact facet")
                n = normal / mag
                gap = np.dot(x[j] - a, n)
                uv = np.linalg.solve(
                    np.array([[v @ v, v @ w], [v @ w, w @ w]]), np.array([v @ (x[j] - a), w @ (x[j] - a)])
                )
                bary = np.r_[1 - uv.sum(), uv]
                if min(bary) >= -1e-9 and gap < 0:
                    require(gap >= -search, "Contact search depth exceeded")
                    options.append((abs(gap), tag, idx, n, gap, bary))
            if not options:
                continue
            _, tag, idx, n, gap, bary = min(options, key=lambda v: v[0])
            normal_force = -kn * gap
            old = old_contact.get(j)
            tangent_old = old[1].copy() if old and old[0] == tag else np.zeros(3)
            tangent_old -= n * np.dot(n, tangent_old)
            relative = x[j] - previous[j] - bary @ (x[idx] - previous[idx])
            tangent = relative - n * np.dot(n, relative)
            trial = tangent_old - kt * tangent
            t = trial * min(1.0, mu * normal_force / max(np.linalg.norm(trial), 1e-30))
            diss += np.linalg.norm(t) * np.linalg.norm(trial - t) / kt
            total = normal_force * n + t
            F[j] += total
            np.add.at(F, idx, -bary[:, None] * total)
            current[j] = (tag, t.copy())
            records.append(
                {
                    "slave": ids[j],
                    "facet": tag,
                    "gap_m": gap,
                    "normal_force_N": normal_force,
                    "tangent_force_N": t,
                    "contact_force_N": total,
                    "sliding": np.linalg.norm(trial) > mu * normal_force + 1e-8,
                }
            )
        trialmax = maximum.copy()
        fractures = []
        damage = []
        energies = []
        for q, (name, i, j, n, k, d0, df) in enumerate(bonds):
            delta = (x[j] - x[i]) - (X[j] - X[i])
            dn = delta @ n
            shear = delta - dn * n
            opening = np.linalg.norm(shear + max(dn, 0) * n)
            trialmax[q] = max(maximum[q], opening)
            m = trialmax[q]
            d = 0.0 if m <= d0 else min(1.0, df * (m - d0) / (m * (df - d0)))
            traction = k * ((1 - d) * (shear + max(dn, 0) * n) + min(dn, 0) * n)
            F[i] += traction
            F[j] -= traction
            damage.append(d)
            peak = k * d0
            z = min(m, df)
            work = (
                0.5 * k * z * z
                if z <= d0
                else 0.5 * peak * d0 + peak * (z - d0) - 0.5 * peak * (z - d0) ** 2 / (df - d0)
            )
            energies.append(max(0.0, work - 0.5 * k * (1 - d) * m * m))
            if d >= 1 - 1e-9:
                fractures.append(name)
        return F, records, current, diss, trialmax, damage, fractures, energies

    for factor in factors:

        def evaluate(q: np.ndarray) -> tuple:
            x = previous.copy()
            x.ravel()[free] = q
            data = forces(x)
            R = K * (x - X) - factor * load - data[0]
            return x, R, data

        scale = max(1.0, abs(factor) * np.linalg.norm(load.ravel()[free]))
        sol = root(
            lambda q: evaluate(q)[1].ravel()[free] / scale,
            previous.ravel()[free],
            method="hybr",
            options={"xtol": 1e-10},
        )
        x, R, data = evaluate(sol.x)
        err = np.linalg.norm(R.ravel()[free]) / scale
        alternate = False
        if err >= 1e-7:
            # A softening interface may jump to a different equilibrium branch.
            # Retry from the uncoupled spring equilibrium; report branch fallback.
            guess = X.ravel()[free] + factor * load.ravel()[free] / K.ravel()[free]
            sol = root(lambda q: evaluate(q)[1].ravel()[free] / scale, guess, method="hybr", options={"xtol": 1e-10})
            x, R, data = evaluate(sol.x)
            err = np.linalg.norm(R.ravel()[free]) / scale
            alternate = True
        require(err < 1e-7, "Deformable interface equilibrium failed; reduce load increment")
        F, records, old_contact, diss, maximum, damage, fractures, energies = data
        cumulative += diss
        history.append(
            {
                "factor": factor,
                "positions_m": x.copy(),
                "interface_forces_N": F,
                "contact": records,
                "damage": damage,
                "fractured_bonds": fractures,
                "fracture_dissipation_J": sum(energies),
                "friction_dissipation_J": cumulative,
                "relative_residual": err,
                "alternate_equilibrium_guess": alternate,
                "interface_force_balance_N": np.sum(F, axis=0),
            }
        )
        previous = x
    LOG.info("Deformable interface equilibrium: %s increments", len(history))
    return plain(
        {
            "nodes": ids,
            "history": history,
            "scope": "Directed vertex-face deformable contact with equal/opposite barycentric traction and preinserted mixed-mode cohesive bonds; nodal elastic support, no automatic edge-edge contact or arbitrary crack insertion",
        }
    )
