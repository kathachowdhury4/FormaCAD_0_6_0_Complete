"""Material/section research kernels and explicit user-data calibration.
No jurisdiction-specific resistance checks or supplied empirical material truth."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.schema import require, num, vector, items, obj
from kernels.structures.sections import polygon_properties
from kernels.structures.engine import plain


def open_section(
    kind: "_sl_typing.Any", b: "float | int", h: "float | int", tw: "float | int", tf: "float | int"
) -> "_sl_typing.Any":
    b = num(b, "width", 1e-6, 100)
    h = num(h, "height", 1e-6, 100)
    tw = num(tw, "web thickness", 1e-6, b)
    tf = num(tf, "flange thickness", 1e-6, h)
    require(tw < b and tf < h, "Degenerate open section")
    if kind == "angle":
        v = [[0, 0], [b, 0], [b, tf], [tw, tf], [tw, h], [0, h]]
    elif kind == "tee":
        v = [
            [(b - tw) / 2, 0],
            [(b + tw) / 2, 0],
            [(b + tw) / 2, h - tf],
            [b, h - tf],
            [b, h],
            [0, h],
            [0, h - tf],
            [(b - tw) / 2, h - tf],
        ]
    else:
        raise ValueError("Angle or tee required")
    s = polygon_properties(v)
    y, z = s["centroid_yz_m"]
    s["extreme_distances_m"] = {"y_minus": y, "y_plus": b - y, "z_minus": z, "z_plus": h - z}
    s["vertices_yz_m"] = v
    return s


def orthotropic(E: "_sl_typing.Any", nu: "_sl_typing.Any", G: "_sl_typing.Any") -> "_sl_typing.Any":
    e = np.array(vector(E, 3, "modulus", 1e3, 1e13))
    n = np.array(vector(nu, 3, "nu12 nu23 nu31", -2, 2))
    g = np.array(vector(G, 3, "G12 G23 G31", 1e3, 1e13))
    S = np.zeros((6, 6))
    S[:3, :3] = np.diag(1 / e)
    for (i, j), x in zip(((0, 1), (1, 2), (2, 0)), n, strict=False):
        S[i, j] = S[j, i] = -x / e[i]
    S[3:, 3:] = np.diag(1 / g)
    eig = linalg.eigvalsh(S)
    require(eig[0] > 1e-12 * eig[-1], "Orthotropic compliance not positive definite")
    return plain(
        {
            "compliance_1_pa": S,
            "stiffness_pa": linalg.solve(S, np.eye(6), assume_a="pos"),
            "poisson_reciprocal": [n[0] * e[1] / e[0], n[1] * e[2] / e[1], n[2] * e[0] / e[2]],
            "scope": "Material axes, engineering shear 12/23/31, orthotropic elasticity only",
        }
    )


def temperature_props(
    temperatures: "_sl_typing.Any",
    E: "_sl_typing.Any",
    G: "_sl_typing.Any",
    alpha: "_sl_typing.Any",
    query: "float | int",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    n = len(temperatures)
    require(2 <= n <= 1000, "Temperature table length")
    t = vector(temperatures, n, "temperature", -2000, 3000)
    require(all(b > a for a, b in zip(t, t[1:], strict=False)), "Temperature knots must increase")
    E = vector(E, n, "E", 1e3, 1e13)
    G = vector(G, n, "G", 1e3, 1e13)
    alpha = vector(alpha, n, "alpha", -1e-2, 1e-2)
    require(
        all(-0.99 < e / (2 * g) - 1 < 0.499 for e, g in zip(E, G, strict=False)),
        "Invalid isotropic modulus ratio",
    )
    q = num(query, "query", t[0], t[-1])
    return {
        "temperature": q,
        "E": float(np.interp(q, t, E)),
        "G": float(np.interp(q, t, G)),
        "alpha": float(np.interp(q, t, alpha)),
        "scope": "Piecewise linear supplied data. No extrapolation or verified fire properties",
    }


def curve_material(
    strains: "_sl_typing.Any",
    stresses: "_sl_typing.Any",
    query: "float | int",
    source: "_sl_typing.Any",
    units: "str" = "SI",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    require(isinstance(source, str) and 1 <= len(source) <= 500, "Material source required")
    require(units == "SI", "SI Pa and dimensionless strain only")
    n = len(strains)
    require(2 <= n <= 10000, "Curve length")
    e = vector(strains, n, "strain", -1, 1)
    s = vector(stresses, n, "stress", -1e13, 1e13)
    require(all(b > a for a, b in zip(e, e[1:], strict=False)), "Strain knots must increase")
    q = num(query, "query", e[0], e[-1])
    i = min(n - 2, max(0, np.searchsorted(e, q, side="right") - 1))
    return {
        "stress_pa": float(np.interp(q, e, s)),
        "tangent_pa": (s[i + 1] - s[i]) / (e[i + 1] - e[i]),
        "source": source,
        "units": units,
        "scope": "Supplied monotonic path interpolation; no automatic cyclic history",
    }


def prony(
    E_inf: "float | int", terms: "_sl_typing.Any", times: "_sl_typing.Any", strain: "float | int"
) -> "_sl_typing.Any":
    E_inf = num(E_inf, "long-term modulus", 0, 1e13)
    eps = num(strain, "step strain", -1, 1)
    ts = vector(times, len(times), "time", 0, 1e12)
    require(1 <= len(ts) <= 10000, "Time bound")
    mod = np.full(len(ts), E_inf)
    for term in items(terms, "Prony terms", 100, 1):
        obj(term, ("E", "tau"), ("E", "tau"), "Prony")
        m = num(term["E"], "term modulus", 0, 1e13)
        tau = num(term["tau"], "relaxation time", 1e-12, 1e12)
        mod += m * np.exp(-np.array(ts) / tau)
    return plain(
        {
            "time_s": ts,
            "relaxation_modulus_pa": mod,
            "stress_pa": eps * mod,
            "scope": "Generalized Maxwell uniaxial step response with supplied parameters",
        }
    )


def laminate(plies: "_sl_typing.Any") -> "_sl_typing.Any":
    A = np.zeros((3, 3))
    B = A.copy()
    D = A.copy()
    th = []
    qs = []
    for p in items(plies, "plies", 100, 1):
        obj(
            p,
            ("E1", "E2", "G12", "nu12", "angle_deg", "thickness"),
            ("E1", "E2", "G12", "nu12", "angle_deg", "thickness"),
            "ply",
        )
        e1 = num(p["E1"], "E1", 1e3, 1e13)
        e2 = num(p["E2"], "E2", 1e3, 1e13)
        G = num(p["G12"], "G", 1e3, 1e13)
        v = num(p["nu12"], "nu", -1, 1)
        den = 1 - v * v * e2 / e1
        require(den > 1e-8, "Invalid ply compliance")
        q11 = e1 / den
        q22 = e2 / den
        q12 = v * e2 / den
        t = num(p["angle_deg"], "angle", -360, 360) * np.pi / 180
        c = np.cos(t)
        s = np.sin(t)
        q = np.array(
            [
                [
                    q11 * c**4 + 2 * (q12 + 2 * G) * s * s * c * c + q22 * s**4,
                    (q11 + q22 - 4 * G) * s * s * c * c + q12 * (s**4 + c**4),
                    (q11 - q12 - 2 * G) * c**3 * s - (q22 - q12 - 2 * G) * c * s**3,
                ],
                [
                    0,
                    q11 * s**4 + 2 * (q12 + 2 * G) * s * s * c * c + q22 * c**4,
                    (q11 - q12 - 2 * G) * c * s**3 - (q22 - q12 - 2 * G) * c**3 * s,
                ],
                [0, 0, (q11 + q22 - 2 * q12 - 2 * G) * s * s * c * c + G * (s**4 + c**4)],
            ]
        )
        q = q + q.T - np.diag(np.diag(q))
        qs.append(q)
        th.append(num(p["thickness"], "ply thickness", 1e-8, 10))
    z = -sum(th) / 2
    for t, q in zip(th, qs, strict=False):
        A += q * t
        B += q * ((z + t) ** 2 - z**2) / 2
        D += q * ((z + t) ** 3 - z**3) / 3
        z += t
    return plain(
        {
            "A_N_m": A,
            "B_N": B,
            "D_Nm": D,
            "total_thickness_m": sum(th),
            "scope": "Classical laminate small-strain ABD; no through-thickness failure or shell coupling",
        }
    )


def composite_beam(layers: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    rows = []
    for r in items(layers, "layers", 100, 1):
        obj(r, ("b", "h", "z", "E"), ("b", "h", "z", "E"), "layer")
        b = num(r["b"], "b", 1e-6, 100)
        h = num(r["h"], "h", 1e-6, 100)
        z = num(r["z"], "z", -100, 100)
        E = num(r["E"], "E", 1e3, 1e13)
        rows.append((b, h, z, E))
    for i, (b, h, z, E) in enumerate(rows):
        for _, hh, zz, _ in rows[i + 1 :]:
            require(abs(z - zz) >= (h + hh) / 2 - 1e-10, "Overlapping horizontal layers")
    EA = sum(E * b * h for b, h, z, E in rows)
    neutral = sum(E * b * h * z for b, h, z, E in rows) / EA
    EI = sum(E * (b * h**3 / 12 + b * h * (z - neutral) ** 2) for b, h, z, E in rows)
    return {
        "EA_N": EA,
        "neutral_axis_m": neutral,
        "EI_Nm2": EI,
        "scope": "Perfect bond, horizontally layered elastic beam, transformed constituent stiffness, no composite slip",
    }


def section_loss(
    diameter: "float | int", wall: "float | int", loss: "float | int"
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    from kernels.structures.sections import section_properties

    D = num(diameter, "outer diameter", 1e-5, 100)
    t = num(wall, "wall", 1e-7, D / 2 * 0.999)
    l = num(loss, "uniform external depth", 0, t * 0.999)
    old = section_properties("tube", "BASE", {"d": D, "t": t})["section"]
    new = section_properties("tube", "LOSS", {"d": D - 2 * l, "t": t - l})["section"]
    return {
        "before": old,
        "after": new,
        "loss_m": l,
        "area_reduction_fraction": 1 - new["A"] / old["A"],
        "scope": "Uniform external concentric corrosion loss supplied by user; no corrosion-rate prediction or strength qualification",
    }


def calibrate_elastic(
    strain: "_sl_typing.Any",
    stress: "_sl_typing.Any",
    validation_strain: "_sl_typing.Any",
    validation_stress: "_sl_typing.Any",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    n = len(strain)
    require(3 <= n <= 10000, "Training bounds")
    x = np.array(vector(strain, n, "strain", -1, 1))
    y = np.array(vector(stress, n, "stress", -1e13, 1e13))
    require(np.linalg.norm(x) > 0, "Degenerate calibration set")
    E = float(x @ y / (x @ x))
    require(E > 0, "Nonpositive fitted modulus")
    require(2 <= len(validation_strain) <= 10000, "Independent holdout bounds")
    v = np.array(vector(validation_strain, len(validation_strain), "holdout strain", -1, 1))
    w = np.array(vector(validation_stress, len(v), "holdout stress", -1e13, 1e13))
    return {
        "E_pa": E,
        "training_rmse_pa": float(np.sqrt(np.mean((E * x - y) ** 2))),
        "holdout_rmse_pa": float(np.sqrt(np.mean((E * v - w) ** 2))),
        "training_points": n,
        "holdout_points": len(v),
        "scope": "Origin-constrained linear fit, user-provided separate holdout; not external validation",
    }


def fatigue_damage(
    stress_ranges: "_sl_typing.Any",
    cycles: "_sl_typing.Any",
    S0: "float | int",
    N0: "float | int",
    slope: "float | int",
) -> "_sl_typing.Any":
    s = np.array(vector(stress_ranges, len(stress_ranges), "stress ranges", 1, 1e13))
    n = np.array(vector(cycles, len(s), "cycles", 0, 1e15))
    require(len(n) <= 10000, "Cycle bound")
    S = num(S0, "reference stress range", 1, 1e13)
    N = num(N0, "reference cycles", 1, 1e15)
    b = num(slope, "S-N exponent", 0.1, 30)
    allowed = N * (S / s) ** b
    damage = n / allowed
    require(np.isfinite(damage).all(), "Fatigue overflow")
    return plain(
        {
            "damage_sum": sum(damage),
            "per_bin": damage,
            "life_cycles_at_ranges": allowed,
            "scope": "Linear Palmgren-Miner accumulation with user-supplied power S-N relation; not a code detail category",
        }
    )
