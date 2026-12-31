"""Multi-member vehicle loading and influence response using one factorization."""

import typing as _sl_typing

import numpy as np
from kernels.structures.engine import System, plain
from kernels.structures.advanced_frame import shapes
from kernels.structures.second_order import get_case
from kernels.structures.schema import require, num, vector, DOFS


def moving_path(
    model: "_sl_typing.Any",
    path: "_sl_typing.Any",
    axles: "_sl_typing.Any",
    positions: "_sl_typing.Any",
    node: "_sl_typing.Any",
    dof: "str" = "uz",
    base_case: "_sl_typing.Any" = None,
) -> "_sl_typing.Any":
    s = System(model)
    require(
        isinstance(path, list) and 1 <= len(path) <= 100 and len(set(path)) == len(path),
        "Unique ordered member path required",
    )
    require(all(k in s.el and s.el[k].kind == "frame" for k in path), "Unknown or non-frame member")
    es = [s.el[k] for k in path]
    orient = []
    if len(es) > 1:
        common = {es[0].i, es[0].j} & {es[1].i, es[1].j}
        require(len(common) == 1, "Path must connect end to end")
        cursor = next(iter({es[0].i, es[0].j} - common))
    else:
        cursor = es[0].i
    for e in es:
        require(cursor in (e.i, e.j), "Discontinuous or branching path")
        orient.append(e.i == cursor)
        cursor = e.j if e.i == cursor else e.i
    edges = np.r_[0, np.cumsum([e.L for e in es])]
    require(node in s.nd and dof in DOFS, "Invalid monitor coordinate")
    m = 6 * s.nd[node] + DOFS.index(dof)
    require(isinstance(axles, list) and 1 <= len(axles) <= 40, "1–40 axles required")
    ax = [(num(a["offset_m"], "offset", 0, 1e5), np.array(vector(a["f"], 6, "axle force", -1e12, 1e12))) for a in axles]
    require(isinstance(positions, list) and 1 <= len(positions) <= 2000, "1–2000 positions required")
    base = np.zeros(len(s.K)) if base_case is None else get_case(s, base_case)[0]
    rows = []
    for p in positions:
        p = num(p, "vehicle reference position", -1e6, 1e6)
        F = base.copy()
        active = []
        for off, f in ax:
            x = p - off
            if x < 0 or x > edges[-1]:
                continue
            i = min(len(es) - 1, int(np.searchsorted(edges, x, side="right") - 1))
            e = es[i]
            t = (x - edges[i]) / e.L
            t = t if orient[i] else 1 - t
            local = e.T[:6, :6] @ f
            F[e.dofs] += e.T.T @ shapes(t, e.L).T @ local
            active.append(e.id)
        u, _ = s.solve_vector(F)
        rows.append({"position_m": p, "response": u[m], "loaded_members": active})
    return plain(
        {
            "path_length_m": edges[-1],
            "member_boundaries_m": edges,
            "monitor": node + ":" + dof,
            "minimum": min(rows, key=lambda r: r["response"]),
            "maximum": max(rows, key=lambda r: r["response"]),
            "rows": rows,
            "scope": "Quasi-static vehicle axle force envelopes on a connected frame path; not vehicle-bridge interaction.",
        }
    )
