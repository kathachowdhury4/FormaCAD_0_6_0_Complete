"""Conforming structured tetrahedral discretization and boundary integration.

The generator is exact for axis-aligned rectangular solids. Other CAD geometry
is rejected instead of silently using a bounding box as the analysis domain.
"""

from __future__ import annotations
from collections import Counter
from itertools import permutations
import numpy as np
from .cad import build
from .core import require, integer, vector, number
from .fea import mesh_tets


def block_mesh(document, divisions):
    solid, _ = build(document["features"], document.get("parameters"))
    b = solid.BoundingBox()
    lo = np.array([b.xmin, b.ymin, b.zmin])
    hi = np.array([b.xmax, b.ymax, b.zmax])
    dims = hi - lo
    volume = float(np.prod(dims))
    require(
        len(solid.Solids()) == 1 and abs(solid.Volume() - volume) <= max(1e-10, volume * 1e-9),
        "Exact block mesh requires a filled rectangular solid",
    )
    require(isinstance(divisions, list) and len(divisions) == 3, "Three mesh divisions required")
    nx, ny, nz = [integer(v, "division", 1, 30) for v in divisions]
    require((nx + 1) * (ny + 1) * (nz + 1) <= 15000 and 6 * nx * ny * nz <= 60000, "Mesh budget")
    axes = [np.linspace(lo[i] / 1000, hi[i] / 1000, n + 1) for i, n in enumerate((nx, ny, nz))]
    nodes = [[float(x), float(y), float(z)] for x in axes[0] for y in axes[1] for z in axes[2]]

    def idx(i, j, k):
        return i * (ny + 1) * (nz + 1) + j * (nz + 1) + k

    elements = []
    # Freudenthal subdivision shares the same face diagonal across cells.
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for perm in permutations(range(3)):
                    p = [i, j, k]
                    tet = [idx(*p)]
                    for a in perm:
                        p[a] += 1
                        tet.append(idx(*p))
                    xyz = np.array([nodes[m] for m in tet])
                    if np.linalg.det(xyz[1:] - xyz[0]) < 0:
                        tet[1], tet[2] = tet[2], tet[1]
                    elements.append(tet)
    boundaries = {name: [] for name in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")}
    for i, p in enumerate(nodes):
        for a, k in enumerate("xyz"):
            if p[a] == axes[a][0]:
                boundaries[k + "min"].append(i)
            if p[a] == axes[a][-1]:
                boundaries[k + "max"].append(i)
    return {
        "nodes": nodes,
        "elements": elements,
        "boundaries": boundaries,
        "element_count": len(elements),
        "actual_volume_m3": volume * 1e-9,
        "unit": "m",
        "qualified": False,
    }


def boundary_facets(nodes, elements):
    """Exterior faces oriented outward, rejecting nonmanifold face adjacency."""
    xyz, tets = mesh_tets(nodes, elements)
    counts = Counter()
    faces = {}
    for t in tets:
        for opposite in range(4):
            face = [int(v) for i, v in enumerate(t.nodes) if i != opposite]
            a, b, c = xyz[face]
            cross = np.cross(b - a, c - a)
            if cross @ (xyz[t.nodes[opposite]] - a) > 0:
                face[1], face[2] = face[2], face[1]
                cross = -cross
            key = tuple(sorted(face))
            counts[key] += 1
            require(counts[key] <= 2, "Nonmanifold tetrahedral face")
            if key in faces:
                require(float(np.dot(cross, faces[key]["normal"])) < 0, "Adjacent tetrahedra lie on same face side")
            area = float(np.linalg.norm(cross) / 2)
            require(area > 0, "Degenerate boundary face")
            faces[key] = {"nodes": face, "area_m2": area, "normal": (cross / (2 * area)).tolist()}
    exterior = [faces[k] for k, c in counts.items() if c == 1]
    return {
        "facets": exterior,
        "surface_area_m2": sum(f["area_m2"] for f in exterior),
        "volume_m3": sum(t.volume for t in tets),
    }


def surface_load(nodes, elements, selected_nodes, pressure_pa=None, traction_pa=None, heat_flux_w_m2=None):
    require(
        sum(x is not None for x in (pressure_pa, traction_pa, heat_flux_w_m2)) == 1,
        "Choose pressure, traction or surface heat flux",
    )
    selected = set(integer(v, "boundary node", 0, len(nodes) - 1) for v in selected_nodes)
    require(bool(selected), "No selected nodes")
    boundary = boundary_facets(nodes, elements)["facets"]
    chosen = [f for f in boundary if set(f["nodes"]) <= selected]
    require(bool(chosen), "No complete exterior facet selected")
    force = np.zeros((len(nodes), 3))
    heat = np.zeros(len(nodes))
    total = 0.0
    for f in chosen:
        area = f["area_m2"]
        total += area
        ids = f["nodes"]
        if heat_flux_w_m2 is not None:
            heat[ids] += number(heat_flux_w_m2, "heat flux", -1e12, 1e12) * area / 3
        else:
            t = (
                np.asarray(vector(traction_pa, 3, "traction", -1e15, 1e15))
                if traction_pa is not None
                else -number(pressure_pa, "compressive pressure", -1e15, 1e15) * np.asarray(f["normal"])
            )
            force[ids] += t * area / 3
    if heat_flux_w_m2 is not None:
        return {
            "loads": [{"node": int(i), "watts": float(v)} for i, v in enumerate(heat) if v != 0],
            "total_heat_W": float(heat.sum()),
            "area_m2": total,
        }
    return {
        "loads": [{"node": i, "force_N": v.tolist()} for i, v in enumerate(force) if np.any(v)],
        "total_force_N": force.sum(axis=0).tolist(),
        "area_m2": total,
    }


def block_analysis(document, divisions, E, nu, fixed_face, loaded_face, pressure_pa):
    from .fea import linear

    mesh = block_mesh(document, divisions)
    require(
        fixed_face in mesh["boundaries"] and loaded_face in mesh["boundaries"] and fixed_face != loaded_face,
        "Distinct block faces required",
    )
    fix = [{"node": i, "component": j} for i in mesh["boundaries"][fixed_face] for j in range(3)]
    load = surface_load(mesh["nodes"], mesh["elements"], mesh["boundaries"][loaded_face], pressure_pa=pressure_pa)
    result = linear(mesh["nodes"], mesh["elements"], E, nu, fix, load["loads"])
    return {
        "mesh_data": mesh,
        "load": load,
        "analysis": result,
        "qualification": "structured linear elastic reference only",
    }
