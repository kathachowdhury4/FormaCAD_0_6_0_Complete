"""Orthotropic layered shell stiffness and ply-level stress recovery."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, items
from kernels.structures.engine import plain


def laminate_properties(plies: "_sl_typing.Any", shear_factor: "float | int" = 5 / 6) -> "tuple[_sl_typing.Any, ...]":
    sf = num(shear_factor, "transverse shear correction", 0.01, 1.0)
    data = []
    for p in items(plies, "plies", 100, 1):
        E1 = num(p["E1"], "E1", 1e3, 1e13)
        E2 = num(p["E2"], "E2", 1e3, 1e13)
        G = num(p["G12"], "G12", 1e3, 1e13)
        v = num(p["nu12"], "nu12", -0.99, 0.99)
        den = 1 - v * v * E2 / E1
        require(den > 1e-8, "Unstable ply")
        G13 = num(p["G13"], "G13", 1e3, 1e13)
        G23 = num(p["G23"], "G23", 1e3, 1e13)
        t = num(p["thickness"], "thickness", 1e-8, 10)
        a = np.deg2rad(num(p["angle_deg"], "ply angle", -360, 360))
        c, s = np.cos(a), np.sin(a)
        Q = np.array([[E1 / den, v * E2 / den, 0], [v * E2 / den, E2 / den, 0], [0, 0, G]])
        # Global engineering strain -> ply engineering strain; energy-conjugate stress mapping is transpose.
        L = np.array([[c * c, s * s, c * s], [s * s, c * c, -c * s], [-2 * c * s, 2 * c * s, c * c - s * s]])
        Rs = np.array([[c, s], [-s, c]])
        strengths = None
        if "strengths" in p:
            strengths = {k: num(p["strengths"][k], k, 1, 1e12) for k in ("Xt", "Xc", "Yt", "Yc", "S12")}
        data.append((t, Q, L, Rs, np.diag([G13, G23]), strengths))
    thickness = sum(r[0] for r in data)
    z = -thickness / 2
    A = np.zeros((3, 3))
    B = A.copy()
    D = A.copy()
    S = np.zeros((2, 2))
    rec = []
    for t, Q, L, R, G, strengths in data:
        qb = L.T @ Q @ L
        A += qb * t
        B += qb * ((z + t) ** 2 - z * z) / 2
        D += qb * ((z + t) ** 3 - z**3) / 3
        S += sf * (R.T @ G @ R) * t
        rec.append((z, z + t, Q, L, R, G, strengths))
        z += t
    ABD = np.block([[A, B], [B, D]])
    return thickness, ABD, S, rec


def recover_plies(
    generalized_strain: "_sl_typing.Any", shear: "_sl_typing.Any", records: "_sl_typing.Any"
) -> "_sl_typing.Any":
    out = []
    for j, (z0, z1, Q, L, R, G, strengths) in enumerate(records, 1):
        row = []
        for z in (z0, z1):
            eps = L @ (generalized_strain[:3] + z * generalized_strain[3:])
            sigma = Q @ eps
            ts = G @ (R @ shear)
            ratio = None
            if strengths:
                ratio = max(
                    abs(sigma[0]) / (strengths["Xt"] if sigma[0] >= 0 else strengths["Xc"]),
                    abs(sigma[1]) / (strengths["Yt"] if sigma[1] >= 0 else strengths["Yc"]),
                    abs(sigma[2]) / strengths["S12"],
                )
            row.append(
                {
                    "z_m": z,
                    "ply_strain": eps,
                    "ply_stress_pa": sigma,
                    "ply_transverse_shear_pa": ts,
                    "max_inplane_stress_ratio": ratio,
                }
            )
        out.append({"ply": j, "faces": row})
    return out


def laminate_response(
    plies: "_sl_typing.Any",
    membrane_strain: "_sl_typing.Any",
    curvature: "_sl_typing.Any",
    transverse_shear: "_sl_typing.Any",
    shear_factor: "_sl_typing.Any" = 5 / 6,
) -> "_sl_typing.Any":
    from kernels.structures.schema import vector

    t, ABD, S, rec = laminate_properties(plies, shear_factor)
    e = np.array(vector(membrane_strain, 3, "membrane strain") + vector(curvature, 3, "curvature"))
    g = np.array(vector(transverse_shear, 2, "transverse shear"))
    q = ABD @ e
    return plain(
        {
            "thickness_m": t,
            "ABD": ABD,
            "transverse_shear_stiffness_N_m": S,
            "membrane_N_m": q[:3],
            "moments_N": q[3:],
            "shear_N_m": S @ g,
            "plies": recover_plies(e, g, rec),
            "scope": "Classical laminated membrane-bending and first-order transverse shear, linear elastic ply stress. Max in-plane stress screening with supplied strengths; no delamination, damage, buckling or certified composite design.",
        }
    )
