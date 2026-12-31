"""Multivariate load multiplier uncertainty on linear frame responses.
Normal multipliers may be signed; not reliability certification or empirical calibration."""

import typing as _sl_typing

import numpy as np
from scipy import linalg, stats
from scipy.stats import qmc
from kernels.structures.engine import System, plain
from kernels.structures.schema import require, num, integer, vector, index_hash, items, obj
from kernels.structures.project_tools import serviceability_screen, quantities
from kernels.structures.schema import rectangle
import copy


def load_uncertainty(
    model: "_sl_typing.Any",
    cases: "_sl_typing.Any",
    means: "_sl_typing.Any",
    std: "_sl_typing.Any",
    correlation: "_sl_typing.Any",
    node: "_sl_typing.Any",
    dof: "str" = "uz",
    samples: "int" = 2000,
    seed: "int" = 20261222,
    method: "str" = "normal",
    limit: "float | int" = None,
) -> "_sl_typing.Any":
    sy = System(model)
    names = items(cases, "case IDs", 20, 1)
    require(all(isinstance(k, str) for k in names) and len(set(names)) == len(names), "Case IDs must be distinct")
    c = {i["id"]: i for i in sy.model["cases"]}
    require(set(names) <= set(c), "Unknown base case")
    require(
        isinstance(node, str) and node in sy.nd and dof in ("ux", "uy", "uz", "rx", "ry", "rz"),
        "Invalid monitor",
    )
    d = 6 * sy.nd[node] + ("ux", "uy", "uz", "rx", "ry", "rz").index(dof)
    require(d in sy.free, "Monitor must be free")
    n = len(names)
    mu = np.array(vector(means, n, "means", -100, 100))
    sig = np.array(vector(std, n, "standard deviations", 0, 100))
    require(isinstance(correlation, list) and len(correlation) == n, "Correlation matrix shape")
    C = np.array([vector(r, n, "correlation coefficients", -1, 1) for r in correlation])
    require(
        np.allclose(C, C.T, rtol=0, atol=1e-12) and np.allclose(np.diag(C), 1, rtol=0, atol=1e-12),
        "Correlation must be symmetric with unit diagonal",
    )
    eig = linalg.eigvalsh(C)
    require(eig[0] > 1e-10, "Correlation must be positive definite")
    m = integer(samples, "samples", 20, 100000)
    seed = integer(seed, "seed", 0, 2**32 - 1)
    require(method in ("normal", "lhs"), "Method must be normal or lhs")
    if method == "lhs":
        require(
            np.allclose(C, np.eye(n), rtol=0, atol=1e-12),
            "Independent LHS only; correlated LHS not implemented",
        )
        raw = stats.norm.ppf(qmc.LatinHypercube(d=n, seed=seed).random(m))
    else:
        raw = np.random.default_rng(seed).standard_normal((m, n)) @ linalg.cholesky(C, lower=True).T
    X = mu + raw * sig
    coefficients = []
    for k in names:
        F = sy.load_case(c[k])[0]
        u, _ = sy.solve_vector(F)
        coefficients.append(float(u[d]))
    b = np.array(coefficients)
    Y = X @ b
    expected = float(mu @ b)
    variance = float((sig * b) @ C @ (sig * b))
    out = {
        "model_sha256": index_hash(sy.model),
        "cases": names,
        "node": node,
        "dof": dof,
        "method": method,
        "sample_count": m,
        "seed": seed,
        "linear_response_coefficients": b,
        "analytical_mean": expected,
        "analytical_std": np.sqrt(variance),
        "sample_mean": np.mean(Y),
        "sample_std": np.std(Y, ddof=1),
        "sample_quantiles": {str(q): np.quantile(Y, q) for q in (0.01, 0.05, 0.5, 0.95, 0.99)},
        "scope": "Signed Gaussian multipliers, linear nodal response; distribution is a user assumption, not verified structural reliability",
    }
    if limit is not None:
        lim = num(limit, "absolute monitor threshold", 0, 1e3, True)
        s = np.sqrt(variance)
        p = (
            float(stats.norm.cdf((-lim - expected) / s) + stats.norm.sf((lim - expected) / s))
            if s > 0
            else float(abs(expected) > lim)
        )
        out.update(
            absolute_threshold=lim,
            sample_exceedance_fraction=float(np.mean(abs(Y) > lim)),
            analytical_exceedance_probability=p,
        )
    return plain(out)


def pareto_sections(
    model: "_sl_typing.Any",
    section_id: "_sl_typing.Any",
    alternatives: "_sl_typing.Any",
    translation_limit_m: "_sl_typing.Any",
    normal_stress_limit_pa: "_sl_typing.Any",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    require(isinstance(section_id, str), "Section ID required")
    base = copy.deepcopy(model)
    require(any(s["id"] == section_id for s in base["sections"]), "Unknown section")
    rows = []
    for i, a in enumerate(items(alternatives, "options", 25, 2)):
        obj(a, ("b", "h", "cost_per_kg"), ("b", "h", "cost_per_kg"), "option")
        cost = num(a["cost_per_kg"], "relative cost per kg", 0, 1e9, True)
        p = copy.deepcopy(base)
        p["sections"] = [rectangle(section_id, a["b"], a["h"]) if s["id"] == section_id else s for s in p["sections"]]
        check = serviceability_screen(p, translation_limit_m, normal_stress_limit_pa)
        mass = quantities(p)["total_member_mass_kg"]
        rows.append(
            {
                "index": i,
                "dimensions_m": [a["b"], a["h"]],
                "member_mass_kg": mass,
                "indicative_member_material_cost": mass * cost,
                "max_translation_ratio": max(x["translation_ratio"] for x in check["checks"]),
                "feasible": check["all_within_user_limits"],
            }
        )

    def dominates(a: "_sl_typing.Any", b: "_sl_typing.Any") -> "_sl_typing.Any":
        x = [a[k] for k in ("member_mass_kg", "indicative_member_material_cost", "max_translation_ratio")]
        y = [b[k] for k in ("member_mass_kg", "indicative_member_material_cost", "max_translation_ratio")]
        return all(i <= j for i, j in zip(x, y, strict=False)) and any(i < j for i, j in zip(x, y, strict=False))

    feasible = [x for x in rows if x["feasible"]]
    front = [x["index"] for x in feasible if not any(dominates(o, x) for o in feasible)]
    return {
        "options": rows,
        "pareto_indexes": front,
        "scope": "Finite user-provided rectangle candidates, mass vs indicative cost vs absolute translation; elastic screen only; not structural design optimization or final recommendation",
    }
