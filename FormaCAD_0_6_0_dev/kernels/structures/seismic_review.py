"""Correlated modal relative displacement and member demand recovery.
Spectrum, damping and acceptance thresholds must be supplied by the engineer."""

import typing as _sl_typing

import numpy as np
from kernels.structures.advanced_frame import editor_model, has_extensions
from kernels.structures.advanced_dynamics import modes_and_mass, direction_vector
from kernels.structures.engine import System, plain
from kernels.structures.schema import require, num, vector, integer, index_hash, obj


def seismic_review(
    model: "_sl_typing.Any",
    direction: "_sl_typing.Any",
    periods: "_sl_typing.Any",
    acceleration: "_sl_typing.Any",
    drift_pairs: "_sl_typing.Any",
    mode_count: "int" = 20,
    damping: "float | int" = 0.05,
    combination: "str" = "CQC",
    min_mass_fraction: "float | int" = None,
) -> "_sl_typing.Any":
    m = editor_model(model)
    require(
        not has_extensions(m),
        "Seismic modal solver does not support releases, springs or extended member loads; no silent loss",
    )
    sy = System(m)
    n = integer(mode_count, "modes", 1, 100)
    z = num(damping, "damping", 0.001, 0.5)
    require(combination in ("SRSS", "CQC"), "Choose SRSS or CQC")
    require(isinstance(periods, list) and 2 <= len(periods) <= 1000, "Spectrum point count")
    T = np.array(vector(periods, len(periods), "periods", 0, 1e4))
    Sa = np.array(vector(acceleration, len(T), "pseudo spectral acceleration", 0, 1e5))
    require(np.all(np.diff(T) > 0), "Increasing spectrum periods required")
    eig, V, M = modes_and_mass(sy)
    n = min(n, len(eig))
    w = np.sqrt(eig[:n])
    tp = 2 * np.pi / w
    require(min(tp) >= T[0] and max(tp) <= T[-1], "Spectrum must cover retained periods")
    r = direction_vector(sy, direction)
    gamma = V[:, :n].T @ (sy.M @ r)[sy.free]
    sa = np.interp(tp, T, Sa)
    full = np.zeros((len(r), n))
    full[sy.free, :] = V[:, :n] * (gamma * sa / eig[:n])[None, :]
    if combination == "SRSS":
        corr = np.eye(n)
    else:
        beta = w[None, :] / w[:, None]
        corr = 8 * z * z * (1 + beta) * beta**1.5 / ((1 - beta**2) ** 2 + 4 * z * z * beta * (1 + beta) ** 2)
        corr = (corr + corr.T) / 2

    def combine(x: "_sl_typing.Any") -> "_sl_typing.Any":
        return np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", x, corr, x), 0))

    require(isinstance(drift_pairs, list) and 1 <= len(drift_pairs) <= 400, "Explicit drift pair list required")
    pairs = []
    for pair in drift_pairs:
        obj(pair, ("lower", "upper", "height_m", "limit"), ("lower", "upper", "height_m"), "drift pair")
        a, b = pair["lower"], pair["upper"]
        require(a in sy.nd and b in sy.nd and a != b, "Unknown/repeated drift nodes")
        h = num(pair["height_m"], "story height", 1e-5, 1e4)
        # Combine the signed modal differences, not differences of combined magnitudes.
        d = np.array(direction) @ (full[6 * sy.nd[b] : 6 * sy.nd[b] + 3] - full[6 * sy.nd[a] : 6 * sy.nd[a] + 3])
        v = float(combine(d))
        ratio = v / h
        lim = pair.get("limit")
        lim = None if lim is None else num(lim, "supplied drift limit", 1e-8, 1.0)
        pairs.append(
            {
                "lower": a,
                "upper": b,
                "signed_modal_relative_displacements_m": d,
                "relative_displacement_m": v,
                "drift_ratio": ratio,
                "limit": lim,
                "utilization": None if lim is None else ratio / lim,
            }
        )
    members = []
    for e in sy.elements:
        end = e.k @ (e.T @ full[e.dofs, :])
        members.append({"member": e.id, "unsigned_local_end_action_amplitudes": combine(end)})
    total = float(r @ sy.M @ r)
    require(total > 0, "No directional mass")
    frac = float(sum(gamma**2) / total)
    require(frac <= 1 + 1e-7, "Effective mass discrepancy")
    threshold = None if min_mass_fraction is None else num(min_mass_fraction, "supplied mass fraction threshold", 0, 1)
    return plain(
        {
            "model_sha256": index_hash(sy.model),
            "method": combination,
            "frequency_hz": w / (2 * np.pi),
            "modal_mass_kg": gamma**2,
            "retained_mass_fraction": frac,
            "mass_threshold_met": None if threshold is None else frac >= threshold,
            "modal_base_shear_N": gamma**2 * sa,
            "retained_base_shear_N": combine(gamma**2 * sa),
            "drift_pairs": pairs,
            "member_end_actions": members,
            "scope": "Elastic user-spectrum, signed modal relative displacement and local member actions before SRSS/CQC. Retained modes only, no missing-mass addition, accidental eccentricity, ductility, code loading or combination certification.",
        }
    )
