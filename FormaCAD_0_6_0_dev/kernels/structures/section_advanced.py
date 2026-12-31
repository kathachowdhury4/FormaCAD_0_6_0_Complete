"""Idealized cold formed/built-up cross-section geometry."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, items
from kernels.structures.engine import plain
from kernels.structures.thinwall import open_thinwall


def channel_section(
    width: "float | int", depth: "float | int", web_thickness: "float | int", flange_thickness: "float | int"
) -> "_sl_typing.Any":
    b = num(width, "flange width", 1e-5, 100)
    h = num(depth, "depth", 1e-5, 100)
    tw = num(web_thickness, "web", 1e-6, b)
    tf = num(flange_thickness, "flange", 1e-6, h / 2, True)
    require(tw < b and 2 * tf < h, "Positive channel openings")
    # y positive toward open flange edge, z upward. Exact rectangles, thin-wall J/Cw.
    hw = h - 2 * tf
    A = np.array([tw * hw, b * tf, b * tf])
    y = np.array([tw / 2, b / 2, b / 2])
    _z = np.array([0, (h - tf) / 2, -(h - tf) / 2])
    cent = A @ y / A.sum()
    Iy = tw * hw**3 / 12 + 2 * (b * tf**3 / 12 + b * tf * ((h - tf) / 2) ** 2)
    Iz = hw * tw**3 / 12 + tw * hw * (tw / 2 - cent) ** 2 + 2 * (tf * b**3 / 12 + b * tf * (b / 2 - cent) ** 2)
    thin = open_thinwall(
        [[b, -(h - tf) / 2], [tw / 2, -(h - tf) / 2], [tw / 2, (h - tf) / 2], [b, (h - tf) / 2]], [tf, tw, tf]
    )
    return plain(
        {
            "area_m2": A.sum(),
            "centroid_yz_m": [cent, 0],
            "Iy_m4": Iy,
            "Iz_m4": Iz,
            "J_thinwall_m4": thin["J_open_approx_m4"],
            "Cw_thinwall_m6": thin["warping_constant_m6"],
            "shear_center_yz_m": thin["sectorial_pole_yz_m"],
            "elastic_modulus_y_m3": Iy / (h / 2),
            "elastic_modulus_z_min_m3": Iz / max(cent, b - cent),
            "scope": "Sharp channel geometry, thin-wall sectorial quantities approximate; no fillets or local strength.",
        }
    )


def built_up_section(rectangles: "_sl_typing.Any") -> "_sl_typing.Any":
    parts = []
    for r in items(rectangles, "rectangles", 200, 1):
        b = num(r["width"], "width", 1e-6, 100)
        h = num(r["depth"], "depth", 1e-6, 100)
        y = num(r["y"], "y", -100, 100)
        z = num(r["z"], "z", -100, 100)
        for bb, hh, yy, zz in parts:
            require(
                abs(y - yy) >= (b + bb) / 2 - 1e-10 or abs(z - zz) >= (h + hh) / 2 - 1e-10,
                "Overlapping parts",
            )
        parts.append((b, h, y, z))
    P = np.array(parts)
    b, h, y, z = P.T
    A = b * h
    yc = A @ y / A.sum()
    zc = A @ z / A.sum()
    Iy = np.sum(b * h**3 / 12 + A * (z - zc) ** 2)
    Iz = np.sum(h * b**3 / 12 + A * (y - yc) ** 2)
    Iyz = np.sum(A * (y - yc) * (z - zc))
    principal = np.linalg.eigvalsh([[Iy, -Iyz], [-Iyz, Iz]])
    return plain(
        {
            "area_m2": A.sum(),
            "centroid_yz_m": [yc, zc],
            "Iy_m4": Iy,
            "Iz_m4": Iz,
            "Iyz_m4": Iyz,
            "principal_m4": principal,
            "scope": "Fully composite nonoverlapping axis-aligned rectangles; excludes connection slip, torsional constant and built-up-member stability checks.",
        }
    )
