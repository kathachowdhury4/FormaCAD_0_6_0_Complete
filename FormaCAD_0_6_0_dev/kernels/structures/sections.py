"""Geometric section properties only. No section-capacity or code claims."""

import typing as _sl_typing

import math
from kernels.structures.schema import obj, num, require, ident


def section_properties(
    shape: "_sl_typing.Any", id: "str", dimensions: "_sl_typing.Any"
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    ident(id, "section id")
    require(isinstance(shape, str), "Shape required")

    def dims(keys: "_sl_typing.Any") -> "list[_sl_typing.Any]":
        obj(dimensions, keys, keys, "dimensions")
        return [num(dimensions[k], k, 1e-6, 100) for k in keys]

    def rect(b: "_sl_typing.Any", h: "_sl_typing.Any") -> "_sl_typing.Any":
        a, c = max(b, h), min(b, h)
        return a * c**3 * (1 / 3 - 0.21 * c / a * (1 - c**4 / (12 * a**4)))

    if shape == "rectangle":
        b, h = dims(("b", "h"))
        A = b * h
        Iy = b * h**3 / 12
        Iz = h * b**3 / 12
        J = rect(b, h)
        cy = b / 2
        cz = h / 2
        method = "Saint-Venant rectangle approximation"
    elif shape == "circle":
        (d,) = dims(("d",))
        A = math.pi * d * d / 4
        Iy = Iz = math.pi * d**4 / 64
        J = 2 * Iy
        cy = cz = d / 2
        method = "exact circular section"
    elif shape == "tube":
        d, t = dims(("d", "t"))
        require(2 * t < d, "Tube inner diameter must be positive")
        di = d - 2 * t
        A = math.pi * (d * d - di * di) / 4
        Iy = Iz = math.pi * (d**4 - di**4) / 64
        J = 2 * Iy
        cy = cz = d / 2
        method = "exact concentric circular annulus"
    elif shape == "box":
        b, h, t = dims(("b", "h", "t"))
        require(2 * t < min(b, h), "Positive hollow core required")
        bi = b - 2 * t
        hi = h - 2 * t
        A = b * h - bi * hi
        Iy = (b * h**3 - bi * hi**3) / 12
        Iz = (h * b**3 - hi * bi**3) / 12
        require(t / min(b, h) <= 0.1, "Box torsion formulation requires thin walls (t/min <= 0.1)")
        J = 4 * ((b - t) * (h - t)) ** 2 * t / (2 * (b + h - 2 * t))
        cy = b / 2
        cz = h / 2
        method = "closed thin-wall Bredt torsion; sharp corners"
    elif shape == "i":
        b, h, tw, tf = dims(("b", "h", "tw", "tf"))
        require(tw < b and 2 * tf < h, "Invalid I-section dimensions")
        hw = h - 2 * tf
        A = 2 * b * tf + tw * hw
        Iy = (b * h**3 - (b - tw) * hw**3) / 12
        Iz = (2 * tf * b**3 + hw * tw**3) / 12
        J = (2 * b * tf**3 + hw * tw**3) / 3
        cy = b / 2
        cz = h / 2
        method = "open thin-wall torsion approximation; excludes fillets and warping"
        require(tf / b <= 0.1 and tw / hw <= 0.1, "I torsion approximation requires thin webs/flanges")
    else:
        raise ValueError("Shape must be rectangle, circle, tube, box or i")
    return {
        "section": {"id": id, "A": A, "Iy": Iy, "Iz": Iz, "J": J, "cy": cy, "cz": cz},
        "derived": {
            "elastic_modulus_y_m3": Iy / cz,
            "elastic_modulus_z_m3": Iz / cy,
            "radius_gyration_y_m": math.sqrt(Iy / A),
            "radius_gyration_z_m": math.sqrt(Iz / A),
            "torsion_method": method,
        },
        "scope": "Idealized geometry, not rolled-section tables, capacity or code approval",
    }


def polygon_properties(vertices: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    """Simple non-self-intersecting polygon, no holes. Return area and centroidal
    inertias only: torsional constant is intentionally not inferred."""
    from kernels.structures.schema import items, vector
    import numpy as np

    xy = np.array([vector(v, 2, "polygon vertex", -100, 100) for v in items(vertices, "vertices", 100, 3)])
    require(len({tuple(v) for v in xy}) == len(xy), "Repeated polygon vertices")

    def cross(a: "_sl_typing.Any", b: "_sl_typing.Any") -> "_sl_typing.Any":
        return a[0] * b[1] - a[1] * b[0]

    def intersect(a: "_sl_typing.Any", b: "_sl_typing.Any", c: "_sl_typing.Any", d: "_sl_typing.Any") -> "bool":
        o = [cross(b - a, c - a), cross(b - a, d - a), cross(d - c, a - c), cross(d - c, b - c)]
        # Reject crossings/touching nonadjacent edges, including collinear overlaps.
        if o[0] * o[1] < 0 and o[2] * o[3] < 0:
            return True
        for value, p, q, r in [(o[0], c, a, b), (o[1], d, a, b), (o[2], a, c, d), (o[3], b, c, d)]:
            if abs(value) < 1e-12 and np.all(p >= np.minimum(q, r) - 1e-12) and np.all(p <= np.maximum(q, r) + 1e-12):
                return True
        return False

    n = len(xy)
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            require(not intersect(xy[i], xy[(i + 1) % n], xy[j], xy[(j + 1) % n]), "Self-intersecting polygon")
    a = xy
    b = np.roll(xy, -1, axis=0)
    c = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    A = c.sum() / 2
    require(abs(A) > 1e-12, "Zero area polygon")
    if A < 0:
        c = -c
        A = -A
    cy = np.sum((a[:, 0] + b[:, 0]) * c) / (6 * A)
    cz = np.sum((a[:, 1] + b[:, 1]) * c) / (6 * A)
    Iy = np.sum((a[:, 1] ** 2 + a[:, 1] * b[:, 1] + b[:, 1] ** 2) * c) / 12 - A * cz**2
    Iz = np.sum((a[:, 0] ** 2 + a[:, 0] * b[:, 0] + b[:, 0] ** 2) * c) / 12 - A * cy**2
    Iyz = (
        np.sum((2 * a[:, 0] * a[:, 1] + a[:, 0] * b[:, 1] + b[:, 0] * a[:, 1] + 2 * b[:, 0] * b[:, 1]) * c) / 24
        - A * cy * cz
    )
    principal = np.linalg.eigvalsh([[Iy, -Iyz], [-Iyz, Iz]])
    require(principal[0] > 0, "Invalid centroidal inertia")
    return {
        "area_m2": float(A),
        "centroid_yz_m": [float(cy), float(cz)],
        "Iy_m4": float(Iy),
        "Iz_m4": float(Iz),
        "Iyz_m4": float(Iyz),
        "principal_m4": principal.tolist(),
        "J_m4": None,
        "scope": "Simple polygon area properties only; no holes, warping or torsional stiffness",
    }
