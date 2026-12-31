"""Consistent generalized member load and partial thermal strain conversion."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, vector, items
from kernels.structures.advanced_frame import extended_model
from kernels.structures.engine import plain


def generalized_member_loads(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    distributed_moments: "_sl_typing.Any" = None,
    thermal_gradients: "_sl_typing.Any" = None,
    solve: "bool" = False,
) -> "_sl_typing.Any":
    m = extended_model(model)
    c = next((x for x in m["cases"] if x["id"] == case), None)
    require(c is not None, "Unknown base case")
    nd = {r["id"]: np.array(r["xyz"]) for r in m["nodes"]}
    mb = {r["id"]: r for r in m["members"]}
    materials = {r["id"]: r for r in m["materials"]}
    sections = {r["id"]: r for r in m["sections"]}
    gx, gw = np.polynomial.legendre.leggauss(3)
    trace = []
    for r in items(distributed_moments or [], "distributed moments", 1000):
        k = r["member"]
        require(k in mb and mb[k]["kind"] == "frame", "Frame member needed")
        b = mb[k]
        L = np.linalg.norm(nd[b["j"]] - nd[b["i"]])
        a = num(r.get("a", 0), "start", 0, 1)
        d = num(r.get("b", 1), "end", a, 1, True)
        system = r.get("system", "local")
        require(system in ("global", "local"), "Unknown load coordinate system")
        qa = np.array(vector(r["ma"], 3, "start moment per length"))
        qb = np.array(vector(r["mb"], 3, "end moment per length"))
        # Linear rotational shape products integrated exactly using three Gauss points.
        for x, w in zip(gx, gw, strict=False):
            z = (1 + x) / 2
            t = a + (d - a) * z
            f = (qa + (qb - qa) * z) * L * (d - a) * w / 2
            c["point"].append({"member": k, "system": system, "t": float(t), "f": [0, 0, 0, *f.tolist()]})
        trace.append({"member": k, "integrated_moment_Nm": L * (d - a) * (qa + qb) / 2})
    for r in items(thermal_gradients or [], "thermal gradients", 1000):
        k = r["member"]
        require(k in mb and mb[k]["kind"] == "frame", "Frame member needed")
        b = mb[k]
        mat = materials[b["material"]]
        sec = sections[b["section"]]
        L = np.linalg.norm(nd[b["j"]] - nd[b["i"]])
        a = num(r.get("a", 0), "start", 0, 1)
        d = num(r.get("b", 1), "end", a, 1, True)
        # Free axial strain and rotations per unit length; explicit curvature sign convention.
        temp = num(r.get("mean_delta_K", 0), "mean temp", -1e4, 1e4)
        grad_y = num(r.get("dT_dy_K_m", 0), "local y gradient", -1e9, 1e9)
        grad_z = num(r.get("dT_dz_K_m", 0), "local z gradient", -1e9, 1e9)
        ky = mat["alpha"] * grad_z
        kz = -mat["alpha"] * grad_y
        N = mat["E"] * sec["A"] * mat["alpha"] * temp
        My = mat["E"] * sec["Iy"] * ky
        Mz = mat["E"] * sec["Iz"] * kz
        # Uniform eigenstrain over subinterval: integral of gradient of interpolation
        # gives opposing generalized actions at interval endpoints, not external heating forces.
        q = np.array([N, 0, 0, 0, My, Mz])
        c["point"] += [
            {"member": k, "system": "local", "t": a, "f": (-q).tolist()},
            {"member": k, "system": "local", "t": d, "f": q.tolist()},
        ]
        trace.append(
            {
                "member": k,
                "interval": [a, d],
                "mean_free_strain": mat["alpha"] * temp,
                "free_curvatures_per_m": [ky, kz],
                "equivalent_generalized_actions": q,
            }
        )
    m = extended_model(m)
    out = {
        "model": m,
        "trace": trace,
        "scope": "Equivalent generalized actions for linear varying distributed moments and piecewise constant thermal eigenstrain. Member-end resultants only; original action recovery does not distinguish physical point actions from thermal equivalents.",
    }
    require(type(solve) is bool, "Invalid solve option")
    if solve:
        from kernels.structures.advanced_frame import solve_advanced

        out["analysis"] = solve_advanced(m)
    return plain(out)
