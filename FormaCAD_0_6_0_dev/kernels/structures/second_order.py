"""Fixed-reference axial-force geometric stiffness analysis and linear harmonic
response. Bounded small-displacement research only; not general large displacement."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.engine import System, plain, norm
from kernels.structures.schema import require, num, vector, index_hash
from kernels.structures.reference_frame3d import Frame3D


def get_case(sy: "_sl_typing.Any", cid: "_sl_typing.Any") -> "_sl_typing.Any":
    require(isinstance(cid, str), "Case ID required")
    cases = {x["id"]: x for x in sy.model["cases"]}
    comb = {x["id"]: x["factors"] for x in sy.model["combinations"]}
    if cid in cases:
        return sy.load_case(cases[cid])
    require(cid in comb, "Unknown reference case")
    F = np.zeros(len(sy.K))
    fe = [np.zeros(12) for _ in sy.elements]
    q = [np.zeros(3) for _ in sy.elements]
    for k, a in comb[cid].items():
        f, ff, qq = sy.load_case(cases[k])
        F += a * f
        for j in range(len(fe)):
            fe[j] += a * ff[j]
            q[j] += a * qq[j]
    return F, fe, q


def pdelta(
    model: "_sl_typing.Any",
    reference_case: "_sl_typing.Any",
    lateral_case: "_sl_typing.Any",
    factor: "float | int" = 1.0,
) -> "_sl_typing.Any":
    """Assemble geometric stiffness from fixed first-order axial preforces,
    then solve linearized incremental lateral response around that state."""
    sy = System(model)
    require(len(sy.free) > 0 and all(e.kind == "frame" for e in sy.elements), "P-delta requires free frame DOFs")
    factor = num(factor, "preload factor", 0, 100)
    F, fe, qs = get_case(sy, reference_case)
    r = sy.compute(F, fe, qs)
    Kg = np.zeros_like(sy.K)
    for e, v in zip(sy.elements, r["members"], strict=False):
        require(
            abs(v["local_uniform_N_m"][0]) * e.L
            < 1e-8 * max(1, abs(v["local_end_actions"][0]), abs(v["local_end_actions"][6])),
            "P-delta reference axial force must be approximately constant",
        )
        tension = 0.5 * (v["local_end_actions"][6] - v["local_end_actions"][0])
        Kg[np.ix_(e.dofs, e.dofs)] += e.T.T @ Frame3D._kg(tension * factor, e.L) @ e.T
    G = Kg[np.ix_(sy.free, sy.free)]
    Kt = sy.Kf + G
    A = sy.D[:, None] * Kt * sy.D[None, :]
    eig = linalg.eigvalsh(A)
    require(eig[0] > max(1e-11, eig[-1] * 1e-12), "Preloaded tangent unstable or too close to bifurcation")
    F, _, _ = get_case(sy, lateral_case)
    u0, _ = sy.solve_vector(F)
    u = np.zeros_like(u0)
    u[sy.free] = sy.D * linalg.solve(A, sy.D * F[sy.free], assume_a="pos")
    res = norm(Kt @ u[sy.free] - F[sy.free]) / max(1.0, norm(F[sy.free]))
    require(res < 1e-7, "Second-order incremental equilibrium failed")
    rot = np.max(abs(u.reshape(-1, 6)[:, 3:]))
    require(rot < 0.1, "Incremental rotations exceed research small-rotation bound")
    return plain(
        {
            "model_sha256": index_hash(sy.model),
            "reference_case": reference_case,
            "lateral_case": lateral_case,
            "preload_factor": factor,
            "scaled_tangent_min_eigenvalue": eig[0],
            "relative_residual": res,
            "nodes": [
                {
                    "id": name,
                    "first_order": u0[6 * i : 6 * i + 6],
                    "second_order_increment": u[6 * i : 6 * i + 6],
                }
                for i, name in enumerate(sy.ids)
            ],
            "scope": "Fixed axial reference geometric stiffness; incremental second-order elastic response only; no nonlinear axial-force updating, material yield, ultimate strength or load history",
        }
    )


def harmonic(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    frequencies_hz: "_sl_typing.Any",
    node: "_sl_typing.Any",
    dof: "str" = "uz",
    rayleigh_alpha: "float | int" = 0.0,
    rayleigh_beta: "float | int" = 0.0,
) -> "_sl_typing.Any":
    sy = System(model)
    require(
        isinstance(node, str) and node in sy.nd and dof in ("ux", "uy", "uz", "rx", "ry", "rz"),
        "Unknown harmonic output coordinate",
    )
    idx = 6 * sy.nd[node] + ("ux", "uy", "uz", "rx", "ry", "rz").index(dof)
    require(idx in sy.free, "Output must be free")
    i = int(np.where(sy.free == idx)[0][0])
    require(isinstance(frequencies_hz, list) and 1 <= len(frequencies_hz) <= 1000, "1–1000 frequencies required")
    freq = vector(frequencies_hz, len(frequencies_hz), "frequencies", 0, 1e5)
    a = num(rayleigh_alpha, "alpha", 0, 1e4)
    b = num(rayleigh_beta, "beta", 0, 1e4)
    require(len(sy.free) <= 600, "Harmonic active DOF limit exceeded")
    F = get_case(sy, case)[0][sy.free]
    M = sy.M[np.ix_(sy.free, sy.free)]
    K = sy.Kf
    C = a * M + b * K
    results = []
    for f in freq:
        w = 2 * np.pi * f
        A = K - w * w * M + 1j * w * C
        S = sy.D[:, None] * A * sy.D[None, :]
        sing = linalg.svdvals(S)
        require(sing[-1] > 1e-12 * sing[0], "Singular or unresolved undamped resonance")
        U = sy.D * linalg.solve(S, sy.D * F)
        err = norm(A @ U - F) / max(1, norm(F))
        require(err < 1e-7, "Harmonic equilibrium failed")
        results.append(
            {
                "frequency_hz": f,
                "real": U[i].real,
                "imag": U[i].imag,
                "amplitude": abs(U[i]),
                "phase_rad": np.angle(U[i]),
                "relative_residual": err,
            }
        )
    return plain(
        {
            "model_sha256": index_hash(sy.model),
            "node": node,
            "dof": dof,
            "rows": results,
            "scope": "Linear steady-state harmonic force with Rayleigh damping; complex response, not transient or nonlinear vibration",
        }
    )
