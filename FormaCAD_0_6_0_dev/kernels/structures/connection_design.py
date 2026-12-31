"""Mechanics for net section deductions, block shear paths, weld group loads,
and rigid base bearing. Explicit resistance coefficients supplied by user."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, vector, items
from kernels.structures.engine import plain


def net_section(
    width: "float | int", thickness: "float | int", paths: "_sl_typing.Any"
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    b = num(width, "gross width", 1e-8, 100)
    t = num(thickness, "thickness", 1e-8, b)
    out = []
    for p in items(paths, "candidate fracture paths", 1000, 1):
        holes = vector(p["hole_diameters"], len(p["hole_diameters"]), "deduction diameter", 0, b)
        stagger = 0.0
        for r in items(p.get("stagger", []), "stagger pairs", 100):
            s = num(r["s"], "longitudinal pitch", 0, 100)
            g = num(r["g"], "transverse gauge", 1e-8, 100)
            stagger += s * s / (4 * g)
        net = b - sum(holes) + stagger
        require(net > 0, "Nonpositive net width")
        net = min(net, b)
        out.append(
            {
                "id": p.get("id", str(len(out) + 1)),
                "net_width_m": net,
                "net_area_m2": t * net,
                "deducted_width_m": sum(holes),
                "stagger_credit_m": stagger,
            }
        )
    return {
        "gross_area_m2": b * t,
        "paths": out,
        "governing": min(out, key=lambda x: x["net_area_m2"]),
        "scope": "Caller-defined candidate fracture paths, standard-type stagger geometry; no automatic hole type, pattern search, resistance factors or edition verification",
    }


def block_shear(
    gross_shear_area: "float | int",
    net_shear_area: "float | int",
    net_tension_area: "float | int",
    fy: "float | int",
    fu: "float | int",
    coefficient_shear_yield: "float | int",
    coefficient_shear_rupture: "float | int",
    coefficient_tension: "float | int",
    overall_factor: "float | int",
    source: "_sl_typing.Any",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    Ag = num(gross_shear_area, "gross shear", 1e-12, 1e5)
    An = num(net_shear_area, "net shear", 1e-12, Ag)
    At = num(net_tension_area, "net tension", 1e-12, 1e5)
    y = num(fy, "yield", 1, 1e12)
    u = num(fu, "ultimate", y, 1e12)
    a = num(coefficient_shear_yield, "yield shear factor", 0, 10)
    b = num(coefficient_shear_rupture, "rupture shear factor", 0, 10)
    c = num(coefficient_tension, "tension factor", 0, 10)
    f = num(overall_factor, "overall factor", 0, 10)
    require(isinstance(source, str) and source.strip(), "User source required")
    R1 = f * (a * y * Ag + c * u * At)
    R2 = f * (b * u * An + c * u * At)
    return {
        "yield_shear_with_tension_N": R1,
        "rupture_shear_with_tension_N": R2,
        "governing_supplied_formula_N": min(R1, R2),
        "source": source,
        "scope": "Specified areas and coefficient-based two-mode resistance screen; no code qualification or automatic path search",
    }


def weld_group(
    segments: "_sl_typing.Any",
    force: "_sl_typing.Any",
    moment: "_sl_typing.Any",
    allowable: "float | int" = None,
) -> "_sl_typing.Any":
    """Line weld throat model, rigid attachment, linear stress distribution."""
    seg = items(segments, "weld segments", 2000, 1)
    F = np.array(vector(force, 3, "force"))
    M = np.array(vector(moment, 3, "moment about origin"))
    P = []
    W = []
    owners = []
    q, w = np.polynomial.legendre.leggauss(4)
    for i, r in enumerate(seg):
        a = np.array(vector(r["a"], 2, "endpoint"))
        b = np.array(vector(r["b"], 2, "endpoint"))
        t = num(r["throat"], "throat", 1e-8, 1)
        L = np.linalg.norm(b - a)
        require(L > 1e-8, "Zero weld length")
        for z, v in zip((q + 1) / 2, w / 2, strict=False):
            P.append(a + z * (b - a))
            W.append(t * L * v)
            owners.append(i)
    X = np.array(P)
    A = np.array(W)
    area = A.sum()
    center = A @ X / area
    Y = X - center
    M = M - np.cross(np.r_[center, 0], F)
    Ip = A @ np.sum(Y * Y, axis=1)
    require(Ip > 1e-18, "Degenerate group")
    B = np.column_stack([np.ones(len(A)), Y[:, 1], -Y[:, 0]])
    K = B.T @ (A[:, None] * B)
    require(np.linalg.matrix_rank(K) == 3, "Out-of-plane moment requires noncollinear group")
    stress = np.column_stack(
        [
            F[0] / area - M[2] * Y[:, 1] / Ip,
            F[1] / area + M[2] * Y[:, 0] / Ip,
            B @ np.linalg.solve(K, np.r_[F[2], M[:2]]),
        ]
    )
    mag = np.linalg.norm(stress, axis=1)
    return plain(
        {
            "throat_area_m2": area,
            "centroid_xy": center,
            "samples": [
                {"xy": x, "stress_components_pa": v, "resultant_pa": r, "segment": i}
                for x, v, r, i in zip(X, stress, mag, owners, strict=False)
            ],
            "max_sampled_resultant_pa": mag.max(),
            "ratio_to_user_limit": (
                None if allowable is None else mag.max() / num(allowable, "supplied stress limit", 1, 1e12)
            ),
            "force_residual_N": (A[:, None] * stress).sum(0) - F,
            "scope": "Elastic line-weld group demand, Gauss sample peak (not exact endpoint maximum), no weld failure interaction, joint geometry or standard review",
        }
    )
