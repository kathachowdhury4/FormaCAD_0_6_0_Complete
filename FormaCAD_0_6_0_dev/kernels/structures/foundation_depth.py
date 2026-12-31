"""Beam on unilateral Winkler/Pasternak foundation and layered nonlinear p-y pile.
Incremental elastic beam with local soil constitutive response."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.schema import require, num, integer, vector
from kernels.structures.engine import plain


def beam_soil(
    length: "float | int",
    EI: "float | int",
    loads: "_sl_typing.Any",
    subgrade: "float | int",
    ultimate: "float | int" = None,
    shear_layer: "float | int" = 0.0,
    elements: "int" = 40,
    compression_only: "bool" = False,
    boundary: "str" = "free",
    steps: "int" = 12,
) -> "_sl_typing.Any":
    L = num(length, "length", 1e-3, 1e5)
    EI = num(EI, "EI", 1e-3, 1e22)
    n = integer(elements, "elements", 2, 200)
    steps = integer(steps, "steps", 1, 80)
    shear = num(shear_layer, "shear layer", 0, 1e15)
    h = L / n
    require(
        type(compression_only) is bool and boundary in ("free", "pinned", "clamped", "pile_tip"),
        "Invalid foundation options",
    )
    k = (
        np.array(vector(subgrade, n + 1, "subgrade stiffness per length", 0, 1e15))
        if isinstance(subgrade, list)
        else np.full(n + 1, num(subgrade, "subgrade stiffness", 0, 1e15))
    )
    pu = (
        np.array(vector(ultimate, n + 1, "ultimate soil resistance per length", 1e-8, 1e15))
        if isinstance(ultimate, list)
        else None
        if ultimate is None
        else np.full(n + 1, num(ultimate, "ultimate", 1e-8, 1e15))
    )
    K = np.zeros((2 * n + 2, 2 * n + 2))
    F = np.zeros(len(K))
    ke = (
        EI
        / h**3
        * np.array(
            [
                [12, 6 * h, -12, 6 * h],
                [6 * h, 4 * h * h, -6 * h, 2 * h * h],
                [-12, -6 * h, 12, -6 * h],
                [6 * h, 2 * h * h, -6 * h, 4 * h * h],
            ]
        )
    )
    for x, w in zip(*np.polynomial.legendre.leggauss(3), strict=False):
        t = (x + 1) / 2
        B = np.array([(-6 * t + 6 * t * t) / h, 1 - 4 * t + 3 * t * t, (6 * t - 6 * t * t) / h, -2 * t + 3 * t * t])
        ke += w * h / 2 * shear * np.outer(B, B)
    for i in range(n):
        ix = np.arange(2 * i, 2 * i + 4)
        K[np.ix_(ix, ix)] += ke
    require(isinstance(loads, list) and 1 <= len(loads) <= n + 1, "Nodal foundation loads required")
    for r in loads:
        j = integer(r["node"], "node", 0, n)
        F[2 * j] += num(r["force"], "force", -1e14, 1e14)
        F[2 * j + 1] += num(r.get("moment", 0), "moment", -1e14, 1e14)
    fixed = {
        "free": [],
        "pinned": [0, 2 * n],
        "clamped": [0, 1, 2 * n, 2 * n + 1],
        "pile_tip": [2 * n, 2 * n + 1],
    }[boundary]
    free = np.setdiff1d(np.arange(len(F)), fixed)
    weights = np.full(n + 1, h)
    weights[[0, -1]] *= 0.5
    u = np.zeros_like(F)

    def state(v: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        y = v[::2]
        a = k * y
        if pu is not None:
            t = np.tanh(a / pu)
            p = pu * t
            kt = k * (1 - t * t)
        else:
            p = a
            kt = k.copy()
        if compression_only:
            p = np.where(y >= 0, p, 0)
            kt = np.where(y >= 0, kt, 0)
        r = K @ v
        s = K.copy()
        r[::2] += weights * p
        s[::2, ::2] += np.diag(weights * kt)
        return r, s, p

    scale = max(1.0, np.linalg.norm(F))
    hist = []
    for lam in np.linspace(1 / steps, 1, steps):
        for it in range(60):
            r, kt, p = state(u)
            res = (lam * F - r)[free]
            err = np.linalg.norm(res) / scale
            if err < 1e-8:
                break
            try:
                d = linalg.solve(kt[np.ix_(free, free)], res, assume_a="sym")
            except linalg.LinAlgError as ex:
                raise ValueError("Mechanism, uplift instability or soil saturation") from ex
            for j in range(20):
                v = u.copy()
                v[free] += d / 2**j
                if np.linalg.norm((lam * F - state(v)[0])[free]) < np.linalg.norm(res):
                    u = v
                    break
            else:
                raise ValueError("Soil Newton line search failed")
        else:
            raise ValueError("Soil equilibrium did not converge")
        hist.append({"load_factor": lam, "relative_residual": err, "iterations": it + 1})
    moments = []
    for i in range(n):
        d = u[2 * i : 2 * i + 4]
        moments.append(
            [
                EI * np.dot(np.array([-6 / h**2, -4 / h, 6 / h**2, -2 / h]), d),
                EI * np.dot(np.array([6 / h**2, 2 / h, -6 / h**2, 4 / h]), d),
            ]
        )
    return plain(
        {
            "x_m": np.linspace(0, L, n + 1),
            "displacement_m": u[::2],
            "rotation_rad": u[1::2],
            "soil_resistance_N_m": p,
            "element_bending_moment_Nm": moments,
            "support_residual": r - F,
            "history": hist,
            "scope": "Elastic beam, lumped nonlinear hyperbolic soil springs and Pasternak shear; user-specified soil law, no site/geotechnical certification.",
        }
    )


def tendon_profile(
    length: "float | int",
    stations: "_sl_typing.Any",
    eccentricity: "_sl_typing.Any",
    jacking_force: "float | int",
    friction: "float | int",
    wobble: "float | int",
    area: "float | int",
    E: "float | int",
    anchor_slip: "float | int" = 0.0,
) -> "_sl_typing.Any":
    L = num(length, "length", 1e-3, 1e5)
    P = num(jacking_force, "jacking force", 1, 1e12)
    mu = num(friction, "friction", 0, 2)
    k = num(wobble, "wobble", 0, 1.0)
    A = num(area, "area", 1e-10, 1.0)
    E = num(E, "E", 1e8, 1e13)
    slip = num(anchor_slip, "slip", 0, 0.1)
    require(isinstance(stations, list) and 3 <= len(stations) <= 1000, "3–1000 tendon stations required")
    x = np.array(vector(stations, len(stations), "stations", 0, L))
    y = np.array(vector(eccentricity, len(x), "eccentricity", -L, L))
    require(
        x[0] == 0 and abs(x[-1] - L) < 1e-9 * L and np.all(np.diff(x) > 0),
        "Stations must cover member in increasing order",
    )
    angle = np.arctan(np.diff(y) / np.diff(x))
    turns = np.r_[0, 0, np.cumsum(abs(np.diff(angle)))]
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    force = P * np.exp(-mu * turns - k * arc)
    # uniform-stress seating loss approximation, explicitly separate from friction
    force = np.maximum(0, force - E * A * slip / arc[-1])
    seg = 0.5 * (force[:-1] + force[1:])
    t = np.c_[np.cos(angle), np.sin(angle)] * seg[:, None]
    nodal = np.vstack([t[0], np.diff(t, axis=0), -t[-1]])
    return plain(
        {
            "stations_m": x,
            "eccentricity_m": y,
            "force_N": force,
            "section_prestress_moment_Nm": force * y,
            "equivalent_tendon_forces_N": nodal,
            "force_balance_N": nodal.sum(0),
            "scope": "Polyline tendon friction/wobble loss and approximate uniform seating loss; not a code-specific time-dependent prestress check.",
        }
    )
