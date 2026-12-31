"""Data-driven POD + Gaussian-process prediction, then physics residual gating.
Restricted to affine material-stiffness-scaled linear models, fixed geometry and
nonthermal loads. ML cannot silently override an equilibrium solution."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from kernels.structures.engine import System, plain
from kernels.structures.schema import require, num, integer, index_hash
from kernels.structures.advanced_frame import editor_model, has_extensions
from kernels.structures.second_order import get_case


def physics_ml_surrogate(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    material_bounds: "_sl_typing.Any",
    query: "_sl_typing.Any",
    training_count: "int" = 24,
    validation_count: "int" = 8,
    rank: "int" = 6,
    seed: "int" = 42,
    residual_tolerance: "float | int" = 1e-7,
    error_bound_tolerance: "float | int" = 1e-5,
) -> "_sl_typing.Any":
    m = editor_model(model)
    require(not has_extensions(m), "Affine surrogate supports unextended linear model only")
    require(
        not any(c["thermal"] for c in m["cases"]),
        "Thermal force depends on stiffness; unsupported affine RHS",
    )
    sy = System(m)
    require(1 <= len(sy.free) <= 300, "Free-coordinate budget")
    require(
        isinstance(material_bounds, dict) and 1 <= len(material_bounds) <= 6 and set(material_bounds) <= set(sy.mats),
        "Select existing material IDs",
    )
    names = sorted(material_bounds)
    lo = []
    hi = []
    for k in names:
        b = material_bounds[k]
        require(isinstance(b, list) and len(b) == 2, "Two material scale bounds")
        a, z = [num(v, "stiffness multiplier", 0.05, 20) for v in b]
        require(z > a, "Increasing bounds")
        lo.append(a)
        hi.append(z)
    lo = np.array(lo)
    hi = np.array(hi)
    require(isinstance(query, dict) and set(query) == set(names), "Query must cover selected materials")
    q = np.array([num(query[k], k, 0.05, 20) for k in names])
    require(np.all(q >= lo) and np.all(q <= hi), "Query outside trained range")
    nt = integer(training_count, "training count", 8, 80)
    nv = integer(validation_count, "holdout count", 3, 30)
    rank = integer(rank, "POD rank", 1, 30)
    seed = integer(seed, "seed", 0, 2**31 - 1)
    rt = num(residual_tolerance, "residual tolerance", 1e-12, 1e-5)
    et = num(error_bound_tolerance, "scaled relative error bound tolerance", 1e-10, 0.01)
    # Decompose stiffness into fixed and parameter-affine matrices from the actual element matrices.
    parts = {k: np.zeros_like(sy.K) for k in names}
    fixed = np.zeros_like(sy.K)
    for e in sy.elements:
        K = e.T.T @ e.k @ e.T
        part = parts.get(e.material["id"], fixed)
        part[np.ix_(e.dofs, e.dofs)] += K
    D = sy.D

    def scaled(a: "_sl_typing.Any") -> "_sl_typing.Any":
        return D[:, None] * a[np.ix_(sy.free, sy.free)] * D[None, :]

    A0 = scaled(fixed)
    As = np.array([scaled(parts[k]) for k in names])
    require(
        np.linalg.norm(A0 + As.sum(0) - sy.Ks) < 1e-9 * max(1, np.linalg.norm(sy.Ks)),
        "Affine assembly identity failed",
    )
    b = D * get_case(sy, case)[0][sy.free]
    bn = np.linalg.norm(b)
    require(bn > 1e-15, "Nonzero free load required")
    base_min = float(linalg.eigvalsh(sy.Ks, subset_by_index=[0, 0])[0])

    def matrix(x: "_sl_typing.Any") -> "_sl_typing.Any":
        return A0 + np.einsum("i,ijk->jk", x, As)

    def exact(x: "_sl_typing.Any") -> "_sl_typing.Any":
        return linalg.solve(matrix(x), b, assume_a="pos")

    sampler = qmc.LatinHypercube(len(names), seed=seed)
    X = sampler.random(nt + nv)
    Y = np.array([exact(lo + t * (hi - lo)) for t in X])
    U, s, Vt = linalg.svd(Y[:nt], full_matrices=False)
    k = min(rank, max(1, int(np.sum(s > s[0] * 1e-12))))
    Q = Vt[:k].T
    coeff = Y[:nt] @ Q
    scale = np.maximum(np.std(coeff, axis=0), np.max(np.abs(coeff), axis=0) * 1e-10 + 1e-30)
    gp = GaussianProcessRegressor(
        kernel=ConstantKernel(1.0, constant_value_bounds="fixed")
        * RBF(np.ones(len(names)) * 0.35, length_scale_bounds="fixed"),
        alpha=1e-8,
        optimizer=None,
        normalize_y=True,
    )
    gp.fit(X[:nt], coeff / scale)

    def check(x: "_sl_typing.Any", y: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
        residual = np.linalg.norm(b - matrix(x) @ y)
        lower = min(1.0, float(min(x))) * base_min
        absolute = residual / lower
        # ||u_exact|| >= ||y|| - absolute; conservative scaled-coordinate relative bound.
        denom = np.linalg.norm(y) - absolute
        bound = absolute / denom if denom > 0 else None
        return {
            "scaled_residual": float(residual / bn),
            "scaled_absolute_error_bound": float(absolute),
            "scaled_relative_error_bound": None if bound is None else float(bound),
            "accepted": bool(residual / bn <= rt and bound is not None and bound <= et),
        }

    def candidate(x: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        pred, std = gp.predict(((x - lo) / (hi - lo))[None, :], return_std=True)
        z = Q @ (np.atleast_1d(pred[0]) * scale)
        a = matrix(x)
        rom = Q @ linalg.solve(Q.T @ a @ Q, Q.T @ b, assume_a="pos")
        c = check(x, z)
        g = check(x, rom)
        if c["accepted"]:
            retained = z
            mode = "ml_verified"
        elif g["accepted"]:
            retained = rom
            mode = "physics_projected"
        else:
            retained = exact(x)
            mode = "full_solver_fallback"
        return z, retained, mode, c, g, float(np.max(std))

    hold = []
    for x, y in zip(X[nt:], Y[nt:], strict=False):
        theta = lo + x * (hi - lo)
        pred, out, mode, c, g, _ = candidate(theta)
        den = max(1e-30, np.linalg.norm(y))
        hold.append(
            {
                "material_scales": dict(zip(names, theta, strict=False)),
                "ml_relative_error": np.linalg.norm(pred - y) / den,
                "retained_relative_error": np.linalg.norm(out - y) / den,
                "retained": mode,
            }
        )
    pred, out, mode, c, g, std = candidate(q)
    ref = exact(q)
    full = np.zeros(len(sy.K))
    full[sy.free] = D * out
    reference = np.zeros_like(full)
    reference[sy.free] = D * ref
    raw = np.zeros_like(full)
    raw[sy.free] = D * pred
    return plain(
        {
            "model_sha256": index_hash(m),
            "case": case,
            "materials": names,
            "training_count": nt,
            "holdout_count": nv,
            "reduced_rank": k,
            "snapshot_energy_fraction": sum(s[:k] ** 2) / sum(s**2),
            "holdout": hold,
            "max_holdout_retained_error": max(v["retained_relative_error"] for v in hold),
            "query": {
                "material_scales": query,
                "retained": mode,
                "ml_candidate": c,
                "physics_projection": g,
                "gp_max_std_normalized_coefficients": std,
                "retained_relative_error_against_full_solution": np.linalg.norm(out - ref)
                / max(1e-30, np.linalg.norm(ref)),
                "baseline_nodal_displacements": [
                    {"node": n, "values": reference[6 * i : 6 * i + 6]} for i, n in enumerate(sy.ids)
                ],
                "raw_ml_nodal_displacements": [
                    {"node": n, "values": raw[6 * i : 6 * i + 6]} for i, n in enumerate(sy.ids)
                ],
                "raw_ml_relative_error_against_full_solution": np.linalg.norm(pred - ref)
                / max(1e-30, np.linalg.norm(ref)),
                "nodal_displacements": [{"node": n, "values": full[6 * i : 6 * i + 6]} for i, n in enumerate(sy.ids)],
            },
            "scope": "Affine linear elasticity; deterministic GP on reduced FE snapshots; equilibrium and scaled-coordinate numerical error bound gates, with exact fallback and query verification. Not an industrial speed claim, nonlinear model or certification.",
        }
    )
