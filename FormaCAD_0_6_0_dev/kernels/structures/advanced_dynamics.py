"""Linear dynamic research utilities: mass participation, user-defined response
spectrum (SRSS/CQC) and Newmark base-motion or force integration; no code spectrum."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.engine import System, plain, norm
from kernels.structures.schema import require, vector, num, integer, index_hash


def modes_and_mass(sy: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
    require(len(sy.free) > 0, "Dynamic analysis needs active free coordinates")
    M = sy.M[np.ix_(sy.free, sy.free)]
    K = sy.Kf
    w, Q = linalg.eigh(M)
    require(w[-1] > 0 and w[0] > -1e-10 * w[-1], "Invalid dynamic mass")
    live = w > max(1e-14, w[-1] * 1e-14)
    P = Q[:, live]
    D = Q[:, ~live]
    require(P.shape[1] > 0, "No positive mass coordinates")
    if D.shape[1]:
        P = P - D @ linalg.solve(D.T @ K @ D, D.T @ K @ P, assume_a="pos")
    w2, V = linalg.eigh(P.T @ K @ P, P.T @ M @ P)
    require(np.all(w2 > 0), "Nonpositive eigenvalue")
    phi = P @ V
    require(np.max(abs(phi.T @ M @ phi - np.eye(len(w2)))) < 1e-6, "Mass orthogonality failure")
    return w2, phi, M


def direction_vector(sy: "_sl_typing.Any", direction: "_sl_typing.Any") -> "_sl_typing.Any":
    v = np.array(vector(direction, 3, "excitation direction", -1, 1))
    require(abs(norm(v) - 1) < 1e-8, "Excitation direction must be a unit vector")
    full = np.zeros(len(sy.K))
    full.reshape(-1, 6)[:, :3] = v
    return full


def mass_participation(
    model: "_sl_typing.Any", direction: "_sl_typing.Any", mode_count: "int" = 20
) -> "_sl_typing.Any":
    sy = System(model)
    m = integer(mode_count, "mode count", 1, 20)
    w2, phi, M = modes_and_mass(sy)
    r = direction_vector(sy, direction)
    b = (sy.M @ r)[sy.free]
    gamma = phi.T @ b
    total = float(r @ sy.M @ r)
    require(total > 0, "No total directional mass")
    ff = gamma**2 / total
    require(sum(ff) <= 1 + 1e-7, "Directional effective mass exceeds total")
    n = min(m, len(w2))
    return plain(
        {
            "model_sha256": index_hash(sy.model),
            "direction": direction,
            "total_mass_kg": total,
            "retained_mass_fraction": sum(ff[:n]),
            "all_modes_mass_fraction": sum(ff),
            "modes": [
                {
                    "mode": i + 1,
                    "period_s": 2 * np.pi / np.sqrt(w2[i]),
                    "frequency_hz": np.sqrt(w2[i]) / (2 * np.pi),
                    "participation_factor": gamma[i],
                    "effective_mass_kg": gamma[i] ** 2,
                    "fraction": ff[i],
                    "cumulative_fraction": sum(ff[: i + 1]),
                }
                for i in range(n)
            ],
            "scope": "Linear effective modal mass, including total restrained mass denominator; no code acceptance threshold",
        }
    )


def spectrum(
    model: "_sl_typing.Any",
    direction: "_sl_typing.Any",
    periods: "_sl_typing.Any",
    acceleration: "_sl_typing.Any",
    mode_count: "int" = 20,
    damping: "float | int" = 0.05,
    combination: "str" = "SRSS",
) -> "_sl_typing.Any":
    sy = System(model)
    n = integer(mode_count, "mode count", 1, 20)
    z = num(damping, "damping", 0.001, 0.5)
    require(combination in ("SRSS", "CQC"), "Combination method must be SRSS or CQC")
    require(isinstance(periods, list) and 2 <= len(periods) <= 1000, "Spectrum needs 2-1000 periods")
    T = np.array(vector(periods, len(periods), "periods", 0, 10000))
    a = np.array(vector(acceleration, len(T), "spectral acceleration m/s2", 0, 1e5))
    require(np.all(np.diff(T) > 0), "Spectrum periods must be strictly increasing")
    w2, V, M = modes_and_mass(sy)
    n = min(n, len(w2))
    w = np.sqrt(w2[:n])
    tp = 2 * np.pi / w
    require(
        min(tp) >= T[0] and max(tp) <= T[-1],
        "Spectrum must cover all retained modal periods; no extrapolation",
    )
    sa = np.interp(tp, T, a)
    r = direction_vector(sy, direction)
    gamma = V[:, :n].T @ (sy.M @ r)[sy.free]
    amplitudes = V[:, :n] * (gamma * sa / w2[:n])[None, :]
    full = np.zeros((len(sy.K), n))
    full[sy.free, :] = amplitudes
    if combination == "SRSS":
        corr = np.eye(n)
    else:
        beta = w[None, :] / w[:, None]
        corr = 8 * z * z * (1 + beta) * beta**1.5 / ((1 - beta * beta) ** 2 + 4 * z * z * beta * (1 + beta) ** 2)
        corr = (corr + corr.T) / 2

    def combine(X: "_sl_typing.Any") -> "_sl_typing.Any":
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X, corr, X), 0))

    R = combine(full)
    total = float(r @ sy.M @ r)
    require(total > 0, "No directional mass")
    return plain(
        {
            "model_sha256": index_hash(sy.model),
            "combination": combination,
            "damping_ratio_for_cqc": z,
            "retained_mass_fraction": sum(gamma**2) / total,
            "modal_periods_s": tp,
            "modal_sa_m_s2": sa,
            "nodes": [{"id": name, "component_amplitude": R[6 * i : 6 * i + 6]} for i, name in enumerate(sy.ids)],
            "scope": "User-specified pseudo-acceleration spectrum; unsigned component amplitudes (not simultaneous); no seismic design code",
        }
    )


def newmark(
    model: "_sl_typing.Any",
    dt: "float | int",
    samples: "_sl_typing.Any",
    node: "_sl_typing.Any",
    dof: "str" = "uz",
    direction: "_sl_typing.Any" = None,
    case: "_sl_typing.Any" = None,
    rayleigh_alpha: "float | int" = 0,
    rayleigh_beta: "float | int" = 0,
) -> "_sl_typing.Any":
    sy = System(model)
    dt = num(dt, "dt", 1e-6, 10)
    aa = num(rayleigh_alpha, "mass damping coefficient", 0, 1e4)
    bb = num(rayleigh_beta, "stiffness damping coefficient", 0, 1e4)
    require(isinstance(samples, list) and 2 <= len(samples) <= 10001, "2-10001 samples required")
    a = np.array(vector(samples, len(samples), "amplitude", -1e6, 1e6))
    require(
        isinstance(node, str) and node in sy.nd and dof in ("ux", "uy", "uz", "rx", "ry", "rz"),
        "Unknown monitor coordinate",
    )
    require((direction is None) != (case is None), "Specify exactly one base acceleration direction or force case")
    target = 6 * sy.nd[node] + ("ux", "uy", "uz", "rx", "ry", "rz").index(dof)
    require(target in sy.free, "Monitor must be free")
    idx = int(np.where(sy.free == target)[0][0])
    K = sy.Kf
    M = sy.M[np.ix_(sy.free, sy.free)]
    ev = linalg.eigvalsh(M)
    require(ev[0] > max(1e-14, ev[-1] * 1e-14), "Newmark requires positive-definite active mass")
    if direction is not None:
        f = -(sy.M @ direction_vector(sy, direction))[sy.free]
        kind = "uniform base acceleration, relative motion"
    else:
        cases = {c["id"]: c for c in sy.model["cases"]}
        require(isinstance(case, str) and case in cases, "Unknown base force case")
        f = sy.load_case(cases[case])[0][sy.free]
        kind = "reference force multiplier"
    C = aa * M + bb * K
    b = 0.25
    g = 0.5
    coef0 = 1 / (b * dt**2)
    coef1 = g / (b * dt)
    coef2 = 1 / (b * dt)
    coef3 = 1 / (2 * b) - 1
    coef4 = g / b - 1
    coef5 = dt * (g / (2 * b) - 1)
    Keff = K + coef0 * M + coef1 * C
    fac = linalg.cho_factor(Keff)
    u = np.zeros(len(f))
    v = u.copy()
    acc = linalg.solve(M, f * a[0], assume_a="pos")
    record = [[u[idx], v[idx], acc[idx]]]
    max_res = 0.0
    for amplitude in a[1:]:
        un = linalg.cho_solve(
            fac,
            f * amplitude + M @ (coef0 * u + coef2 * v + coef3 * acc) + C @ (coef1 * u + coef4 * v + coef5 * acc),
        )
        an = coef0 * (un - u) - coef2 * v - coef3 * acc
        vn = v + dt * ((1 - g) * acc + g * an)
        term = [M @ an, C @ vn, K @ un]
        err = norm(sum(term) - f * amplitude) / max(1.0, norm(f * amplitude), *(norm(t) for t in term))
        max_res = max(max_res, err)
        u, v, acc = un, vn, an
        record.append([u[idx], v[idx], acc[idx]])
    require(max_res < 1e-6, "Dynamic equilibrium residual exceeded")
    R = np.array(record)
    highest = np.sqrt(linalg.eigh(K, M, eigvals_only=True, subset_by_index=[len(f) - 1, len(f) - 1])[0]) / (2 * np.pi)
    out = {
        "model_sha256": index_hash(sy.model),
        "excitation": kind,
        "node": node,
        "dof": dof,
        "time_s": np.arange(len(a)) * dt,
        "response": R,
        "columns": ["displacement", "velocity", "acceleration"],
        "peak_absolute": np.max(abs(R), axis=0),
        "max_relative_equilibrium_residual": max_res,
        "samples_per_shortest_period": 1 / (highest * dt),
        "scope": "Linear Newmark average acceleration; zero initial displacement/velocity; time-resolution diagnostic, not code-qualified",
    }
    if direction is not None:
        out["absolute_acceleration"] = R[:, 2] + a * direction_vector(sy, direction)[target]
    return plain(out)
