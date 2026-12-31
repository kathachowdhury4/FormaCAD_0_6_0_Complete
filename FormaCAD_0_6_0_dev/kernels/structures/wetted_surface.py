"""Conservative hydrostatic loading of partially wetted triangular surfaces."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, vector, items
from kernels.structures.engine import plain


def wetted_surface_load(
    nodes: "_sl_typing.Any",
    triangles: "_sl_typing.Any",
    water_elevation: "float | int",
    density: "float | int" = 1000.0,
    gravity: "float | int" = 9.80665,
    up_axis: "int" = 2,
    pressure_side: "int" = 1,
) -> "_sl_typing.Any":
    from kernels.structures.schema import integer

    require(isinstance(nodes, list) and 3 <= len(nodes) <= 20000, "Nodes required")
    X = np.array([vector(x, 3, "node") for x in nodes])
    nd = len(X)
    axis = integer(up_axis, "up axis", 0, 2)
    side = integer(pressure_side, "pressure side", -1, 1)
    require(side != 0, "Pressure side must be +/-1")
    h = num(water_elevation, "water elevation")
    rho = num(density, "density", 1e-6, 1e6)
    g = num(gravity, "gravity", 1e-9, 1e3)
    F = np.zeros((nd, 3))
    wet = 0.0
    exact_force = np.zeros(3)
    exact_moment = np.zeros(3)
    perface = []
    # Degree two triangle rule: pressure multiplied by original linear shape
    # functions is quadratic. Clip in original barycentric coordinates.
    rule = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
    for tri in items(triangles, "triangles", 40000, 1):
        require(
            isinstance(tri, list)
            and len(tri) == 3
            and len(set(tri)) == 3
            and all(type(i) is int and 0 <= i < nd for i in tri),
            "Invalid triangle",
        )
        P = X[tri]
        cross = np.cross(P[1] - P[0], P[2] - P[0])
        a = np.linalg.norm(cross)
        require(a > 1e-12, "Degenerate triangle")
        normal = side * cross / a
        dep = h - P[:, axis]
        poly = []
        for i in range(3):
            j = (i + 1) % 3
            u = np.eye(3)[i]
            v = np.eye(3)[j]
            if dep[i] >= 0:
                poly.append(u)
            if (dep[i] < 0 < dep[j]) or (dep[j] < 0 < dep[i]):
                poly.append(u + (v - u) * dep[i] / (dep[i] - dep[j]))
        ff = np.zeros((3, 3))
        ar = 0.0
        for j in range(1, len(poly) - 1):
            B = np.array([poly[0], poly[j], poly[j + 1]])
            Y = B @ P
            area = np.linalg.norm(np.cross(Y[1] - Y[0], Y[2] - Y[0])) / 2
            ar += area
            for N in rule @ B:
                point = N @ P
                pressure = rho * g * max(0, h - point[axis])
                force = pressure * area / 3 * normal
                ff += N[:, None] * force
                exact_force += force
                exact_moment += np.cross(point, force)
        F[tri] += ff
        wet += ar
        perface.append({"triangle": tri, "wetted_area_m2": ar, "force_N": ff.sum(axis=0)})
    total = F.sum(axis=0)
    moment = np.cross(X, F).sum(axis=0)
    scale = max(1, np.linalg.norm(exact_force), np.linalg.norm(exact_moment))
    require(
        max(np.linalg.norm(total - exact_force), np.linalg.norm(moment - exact_moment)) < 1e-8 * scale,
        "Hydrostatic force transfer conservation",
    )
    return plain(
        {
            "nodal_forces_N": F,
            "wetted_area_m2": wet,
            "resultant_N": total,
            "moment_about_origin_Nm": moment,
            "faces": perface,
            "scope": "Static hydrostatic pressure on planar triangular facets; partial submergence clipped exactly, consistent linear nodal traction. Face orientation controls pressure direction; no waves, scour or dynamic fluid coupling.",
        }
    )
