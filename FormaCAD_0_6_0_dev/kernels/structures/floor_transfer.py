"""Simply supported two-way rectangular slab pressure transfer to frame edges."""

import typing as _sl_typing

import numpy as np
from kernels.structures.advanced_frame import extended_model
from kernels.structures.shell import solve_shell
from kernels.structures.schema import require, num, integer
from kernels.structures.engine import plain


def two_way_floor_transfer(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    edge_members: "_sl_typing.Any",
    pressure: "float | int",
    thickness: "float | int",
    E: "float | int",
    nu: "float | int",
    nx: "int" = 8,
    ny: "int" = 8,
) -> "_sl_typing.Any":
    m = extended_model(model)
    nd = {r["id"]: np.array(r["xyz"]) for r in m["nodes"]}
    mb = {r["id"]: r for r in m["members"]}
    c = next((r for r in m["cases"] if r["id"] == case), None)
    require(c is not None, "Unknown case")
    require(
        isinstance(edge_members, list)
        and len(edge_members) == 4
        and len(set(edge_members)) == 4
        and all(k in mb and mb[k]["kind"] == "frame" for k in edge_members),
        "Four ordered frame edge members",
    )
    es = [mb[k] for k in edge_members]
    common = {es[0]["i"], es[0]["j"]} & {es[1]["i"], es[1]["j"]}
    require(len(common) == 1, "Edges must form a closed rectangle")
    first = next(iter({es[0]["i"], es[0]["j"]} - common))
    v = first
    cs = [v]
    orient = []
    for e in es:
        require(v in (e["i"], e["j"]), "Discontinuous edges")
        orientation = v == e["i"]
        orient.append(orientation)
        v = e["j"] if orientation else e["i"]
        cs.append(v)
    require(v == first and len(set(cs[:-1])) == 4, "Closed four corner rectangle required")
    P = np.array([nd[k] for k in cs[:-1]])
    a = P[1] - P[0]
    b = P[3] - P[0]
    L = np.linalg.norm(a)
    W = np.linalg.norm(b)
    require(
        L > 1e-6 and W > 1e-6 and abs(a @ b) < 1e-6 * L * W and np.linalg.norm(P[2] - P[0] - a - b) < 1e-6 * max(L, W),
        "Edges do not describe a planar rectangle",
    )
    normal = np.cross(a / L, b / W)
    q = num(pressure, "signed panel normal pressure")
    t = num(thickness, "slab thickness", 1e-5, 100)
    E = num(E, "slab E", 1e4, 1e13)
    nu = num(nu, "nu", -0.95, 0.49)
    nx = integer(nx, "x subdivisions", 2, 30)
    ny = integer(ny, "y subdivisions", 2, 30)
    nodes = []
    edges = []
    shells = []
    for i in range(nx + 1):
        for j in range(ny + 1):
            key = f"N{i}_{j}"
            boundary = i in (0, nx) or j in (0, ny)
            nodes.append(
                {
                    "id": key,
                    "xyz": [float(L * i / nx), float(W * j / ny), 0.0],
                    "fix": [True, True, boundary, False, False, True],
                }
            )
            incident = []
            if j == 0:
                incident.append((0, i / nx))
            if i == nx:
                incident.append((1, j / ny))
            if j == ny:
                incident.append((2, 1 - i / nx))
            if i == 0:
                incident.append((3, 1 - j / ny))
            edges.append(incident)
    for i in range(nx):
        for j in range(ny):
            shells.append(
                {
                    "id": f"Q{i}_{j}",
                    "nodes": [f"N{i}_{j}", f"N{i + 1}_{j}", f"N{i + 1}_{j + 1}", f"N{i}_{j + 1}"],
                    "E": E,
                    "nu": nu,
                    "thickness": t,
                }
            )
    solved = solve_shell(
        {
            "nodes": nodes,
            "elements": shells,
            "pressures": [{"element": e["id"], "pressure": q} for e in shells],
        }
    )
    force = np.zeros(3)
    moment = np.zeros(3)
    trace = []
    sums = np.zeros(4)
    for r, incident in zip(solved["nodes"], edges, strict=False):
        if not incident:
            continue
        vn = -r["reaction"][2] / len(incident)
        pos = P[0] + a * r["xyz_m"][0] / L + b * r["xyz_m"][1] / W
        for k, t0 in incident:
            f = vn * normal
            local_t = t0 if orient[k] else 1 - t0
            c["point"].append(
                {
                    "member": edge_members[k],
                    "t": local_t,
                    "system": "global",
                    "f": [*f.tolist(), 0.0, 0.0, 0.0],
                }
            )
            force += f
            moment += np.cross(pos, f)
            sums[k] += vn
            trace.append({"member": edge_members[k], "position_fraction": local_t, "force_N": f})
    expected = q * L * W * normal
    M = np.cross(P.mean(axis=0), expected)
    scale = max(1.0, np.linalg.norm(expected))
    require(
        np.linalg.norm(force - expected) < 1e-7 * scale
        and np.linalg.norm(moment - M) < 1e-7 * scale * (1 + np.max(np.linalg.norm(P, axis=1))),
        "Floor transfer force/moment imbalance",
    )
    return plain(
        {
            "model": extended_model(m),
            "slab_displacements": solved["nodes"],
            "transfer": trace,
            "edge_signed_resultants_N": dict(zip(edge_members, sums, strict=False)),
            "force_error_N": force - expected,
            "moment_error_Nm": moment - M,
            "scope": "Separate simply supported linear two-way slab on rigid edge supports, reactions transferred as consistent frame point loads, corner reactions shared. No supporting beam flexibility interaction (use mixed structure for that), cracking, punching or code design.",
        }
    )
