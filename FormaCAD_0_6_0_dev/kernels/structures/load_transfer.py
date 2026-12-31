"""Conservative distributed pressure to planar panel nodal force and moment
transfer using Q4 shape functions. Explicit correspondence; no CFD field extrapolation."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, vector, items
from kernels.structures.isoparametric import derivatives, quadrature
from kernels.structures.engine import plain


def panel_pressure(vertices: "_sl_typing.Any", corner_pressure: "_sl_typing.Any") -> "_sl_typing.Any":
    X = np.array([vector(v, 3, "xyz") for v in items(vertices, "panel vertices", 4, 4)])
    p = np.array(vector(corner_pressure, 4, "pressure", -1e12, 1e12))
    f = np.zeros((4, 3))
    total = np.zeros(3)
    moment = np.zeros(3)
    ref = np.cross(X[1] - X[0], X[3] - X[0])
    require(np.linalg.norm(ref) > 1e-12, "Degenerate face")
    for xi, w in quadrature("Q4"):
        N, G = derivatives("Q4", xi)
        J = X.T @ G
        n = np.cross(J[:, 0], J[:, 1])
        require(n @ ref > 0, "Inverted or folded panel")
        q = -float(p @ N) * n * w
        f += N[:, None] * q
        total += q
        moment += np.cross(N @ X, q)
    return plain(
        {
            "nodal_force_N": f,
            "total_force_N": total,
            "total_moment_Nm": moment,
            "force_transfer_error_N": f.sum(0) - total,
            "moment_transfer_error_Nm": np.cross(X, f).sum(0) - moment,
            "scope": "Bilinear quadrilateral traction, prescribed vertex pressures on the same panel. Nonmatching CFD mesh search not implemented",
        }
    )


def support_acceleration(model: "_sl_typing.Any", acceleration: "_sl_typing.Any", case_id: "str") -> "_sl_typing.Any":
    from kernels.structures.advanced_frame import extended_model
    from kernels.structures.sparse_plus import frame_matrices
    from kernels.structures.schema import ident

    m = extended_model(model)
    ident(case_id, "case ID")
    require(case_id not in {c["id"] for c in m["cases"]}, "Duplicate case")
    accel = np.array(vector(acceleration, 3, "acceleration", -1e5, 1e5))
    _, K, M, free, es = frame_matrices(m)
    a = np.tile(np.r_[accel, [0, 0, 0]], len(m["nodes"]))
    F = -(M @ a)
    raw = {
        "id": case_id,
        "nodal": [{"node": x["id"], "f": F[6 * i : 6 * i + 6].tolist()} for i, x in enumerate(m["nodes"])],
    }
    m["cases"].append(raw)
    return plain(
        {
            "model": extended_model(m),
            "inertial_force_N": F.reshape(-1, 6),
            "scope": "Equivalent static inertia from consistent frame mass, uniform imposed translational acceleration; not a seismic design generator",
        }
    )
