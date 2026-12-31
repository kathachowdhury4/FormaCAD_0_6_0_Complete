"""Modal damping, residual static correction, PSD, record ingestion and linear
multiple-support excitation. User-provided motions, no seismic code generation."""

import typing as _sl_typing

import csv
import io
import numpy as np
from scipy import linalg, signal
from kernels.structures.engine import System, plain
from kernels.structures.advanced_dynamics import modes_and_mass, direction_vector
from kernels.structures.second_order import get_case
from kernels.structures.schema import require, num, integer, vector
from kernels.structures.reference_duhamel import duhamel


def record_import(
    csv_text: "_sl_typing.Any",
    acceleration_unit: "str" = "m/s2",
    scale: "float | int" = 1.0,
    lowpass_hz: "float | int" = None,
) -> "_sl_typing.Any":
    require(isinstance(csv_text, str) and len(csv_text) < 2_000_000, "CSV record bound")
    require(acceleration_unit in ("m/s2", "g", "cm/s2"), "Unsupported input unit")
    factor = {"m/s2": 1, "g": 9.80665, "cm/s2": 0.01}[acceleration_unit] * num(scale, "scale", 0, 100, True)
    reader = csv.DictReader(io.StringIO(csv_text))
    require(reader.fieldnames == ["time_s", "acceleration"], "Expected time_s,acceleration header")
    t = []
    a = []
    for r in reader:
        require(None not in r and None not in r.values(), "Malformed CSV")
        t.append(float(r["time_s"]))
        a.append(float(r["acceleration"]) * factor)
        require(len(t) <= 100000, "Sample bound")
    require(len(t) >= 3 and np.isfinite(t + a).all(), "Bad samples")
    d = np.diff(t)
    dt = d[0]
    require(dt > 0 and np.allclose(d, dt, rtol=1e-7, atol=1e-10), "Nonuniform record sampling")
    if lowpass_hz is not None:
        f = num(lowpass_hz, "cutoff", 1e-8, float(0.499 / dt))
        require(len(a) > 30, "Record too short for zero-phase filter")
        sos = signal.butter(4, f, fs=1 / dt, output="sos")
        a = signal.sosfiltfilt(sos, a)
    return plain(
        {
            "dt_s": dt,
            "time_s": t,
            "acceleration_m_s2": a,
            "original_unit": acceleration_unit,
            "scale": scale,
            "lowpass_hz": lowpass_hz,
            "scope": "Uniform CSV, explicit conversion and optional fourth-order zero-phase Butterworth filter",
        }
    )


def modal_history(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    dt: "float | int",
    samples: "_sl_typing.Any",
    damping: "_sl_typing.Any",
    mode_count: "int" = 6,
) -> "_sl_typing.Any":
    sy = System(model)
    dt = num(dt, "dt", 1e-6, 10)
    require(isinstance(samples, list) and 2 <= len(samples) <= 5000, "Sample bound")
    a = np.array(vector(samples, len(samples), "multipliers", -1e6, 1e6))
    w, V, M = modes_and_mass(sy)
    n = min(integer(mode_count, "modes", 1, 20), len(w))
    z = vector(damping, n, "damping ratios", 0, 0.95)
    full_force, member_loads, _ = get_case(sy, case)
    F = full_force[sy.free]
    modal = V[:, :n].T @ F
    q = np.array([duhamel(a * modal[j], dt, 1, w[j], z[j]) for j in range(n)])
    U = np.zeros((len(sy.K), len(a)))
    U[sy.free] = V[:, :n] @ q
    recovered = []
    for e in sy.elements:
        end = e.k @ e.T @ U[e.dofs]
        # Equivalent member loading retained with the same amplitude history.
        j = len(recovered)
        fe = member_loads[j]
        end -= fe[:, None] * a[None, :]
        recovered.append(
            {
                "id": e.id,
                "end_actions": end.T,
                "scope": "Elastic member end actions incl. applied fixed-end load multipliers",
            }
        )
    return plain(
        {
            "time_s": np.arange(len(a)) * dt,
            "nodes": [{"id": name, "u": U[6 * i : 6 * i + 6].T} for i, name in enumerate(sy.ids)],
            "members": recovered,
            "damping": z,
            "retained_modes": n,
            "scope": "CFDE Duhamel modal force history; zero initial conditions; member-end action recovery; no continuum dynamic stress or code acceptance",
        }
    )


def missing_mass(
    model: "_sl_typing.Any",
    direction: "_sl_typing.Any",
    mode_count: "int" = 1,
    zero_period_acceleration: "float | int" = 1.0,
) -> "_sl_typing.Any":
    sy = System(model)
    w, V, M = modes_and_mass(sy)
    n = min(integer(mode_count, "modes", 1, 20), len(w))
    a = num(zero_period_acceleration, "ZPA", 0, 1e6)
    r = direction_vector(sy, direction)
    f = (sy.M @ r)[sy.free]
    q = V[:, :n].T @ f
    ret = V[:, :n] @ (q / w[:n])
    exact = linalg.solve(sy.Kf, f, assume_a="pos")
    res = (exact - ret) * a
    return plain(
        {
            "retained_static_per_unit_acceleration": ret,
            "full_static_per_unit_acceleration": exact,
            "residual_static_correction": res,
            "zpa": a,
            "retained_effective_mass": np.sum(q * q),
            "scope": "Residual static response to zero-period acceleration; not combined automatically with design spectrum",
        }
    )


def vibration_psd(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    frequency_hz: "_sl_typing.Any",
    input_psd: "_sl_typing.Any",
    node: "_sl_typing.Any",
    dof: "str" = "uz",
    rayleigh_alpha: "float | int" = 0.0,
    rayleigh_beta: "float | int" = 0.0,
) -> "_sl_typing.Any":
    sy = System(model)
    n = len(frequency_hz)
    require(3 <= n <= 5000, "PSD samples bound")
    f = np.array(vector(frequency_hz, n, "frequency", 0, 1e5))
    p = np.array(vector(input_psd, n, "force multiplier PSD", 0, 1e15))
    require(np.all(np.diff(f) > 0), "Frequency grid must increase")
    require(node in sy.nd and dof in ("ux", "uy", "uz", "rx", "ry", "rz"), "Unknown monitor")
    j = 6 * sy.nd[node] + ("ux", "uy", "uz", "rx", "ry", "rz").index(dof)
    require(j in sy.free, "Monitor fixed")
    i = np.where(sy.free == j)[0][0]
    M = sy.M[np.ix_(sy.free, sy.free)]
    K = sy.Kf
    C = num(rayleigh_alpha, "alpha", 0, 1e5) * M + num(rayleigh_beta, "beta", 0, 1e5) * K
    F = get_case(sy, case)[0][sy.free]
    amp = []
    for hz in f:
        w = 2 * np.pi * hz
        A = K - w * w * M + 1j * w * C
        require(np.min(linalg.svdvals(A)) > 1e-13 * np.max(abs(A)), "Singular resonance")
        amp.append(abs(linalg.solve(A, F)[i]) ** 2)
    y = p * np.array(amp)
    var = np.sum((y[1:] + y[:-1]) * np.diff(f) / 2)
    return plain(
        {
            "frequency_hz": f,
            "response_psd": y,
            "variance": var,
            "rms": np.sqrt(var),
            "scope": "One-sided user-specified force-multiplier PSD, linear complex stiffness, finite sampled frequency band",
        }
    )


def floor_spectrum(
    acceleration: "_sl_typing.Any",
    dt: "float | int",
    frequencies_hz: "_sl_typing.Any",
    damping: "float | int" = 0.05,
) -> "_sl_typing.Any":
    dt = num(dt, "time step", 1e-6, 10)
    n = len(acceleration)
    require(3 <= n <= 10000, "Acceleration length bound")
    a = np.array(vector(acceleration, n, "accel m/s2", -1e6, 1e6))
    z = num(damping, "damping", 0, 0.95)
    fre = vector(frequencies_hz, len(frequencies_hz), "frequencies", 1e-5, 1e5)
    require(1 <= len(fre) <= 200, "Frequency bound")
    rows = []
    for f in fre:
        w = 2 * np.pi * f
        require(dt * w < 0.4, "Sampling too coarse for oscillator")
        u = duhamel(-a, dt, 1, w * w, z)
        rows.append(
            {
                "frequency_hz": f,
                "period_s": 1 / f,
                "peak_relative_m": max(abs(u)),
                "pseudo_acceleration_m_s2": w * w * max(abs(u)),
            }
        )
    return plain(
        {
            "rows": rows,
            "scope": "SDOF pseudo-acceleration spectra from supplied floor acceleration record; no design scaling",
        }
    )


def support_motion(
    model: "_sl_typing.Any",
    times: "_sl_typing.Any",
    supports: "_sl_typing.Any",
    node: "_sl_typing.Any",
    dof: "str" = "ux",
) -> "_sl_typing.Any":
    sy = System(model)
    require(3 <= len(times) <= 5000, "Time bound")
    T = np.array(vector(times, len(times), "time", 0, 1e7))
    dt = T[1] - T[0]
    require(
        dt > 0 and T[0] == 0 and np.allclose(np.diff(T), dt, rtol=1e-8),
        "Time must start at 0 and be uniformly sampled",
    )
    require(node in sy.nd and dof in ("ux", "uy", "uz", "rx", "ry", "rz"), "Unknown monitor")
    i = 6 * sy.nd[node] + ("ux", "uy", "uz", "rx", "ry", "rz").index(dof)
    require(i in sy.free, "Monitor fixed")
    idx = list(sy.free).index(i)
    f = sy.free
    c = sy.fixed
    Uc = np.zeros((len(T), len(c)))
    Vc = Uc.copy()
    Ac = Uc.copy()
    seen = set()
    for r in supports:
        k = 6 * sy.nd[r["node"]] + integer(r["dof"], "dof", 0, 5)
        require(k in c and k not in seen, "Support coordinate must be fixed and unique")
        seen.add(k)
        j = list(c).index(k)
        Uc[:, j] = vector(r["displacement"], len(T), "displacement", -0.5, 0.5)
        Vc[:, j] = vector(r["velocity"], len(T), "velocity", -100, 100)
        Ac[:, j] = vector(r["acceleration"], len(T), "acceleration", -1e5, 1e5)
    require(
        np.max(abs(Uc[0])) < 1e-12 and np.max(abs(Vc[0])) < 1e-12,
        "Compatible zero initial support position and velocity required",
    )
    # Require consistency with sampled Newmark kinematics within stated tolerance.
    require(
        np.max(abs(np.diff(Uc, axis=0) - dt * (Vc[1:] + Vc[:-1]) / 2)) < 1e-6
        and np.max(abs(np.diff(Vc, axis=0) - dt * (Ac[1:] + Ac[:-1]) / 2)) < 1e-5,
        "Support displacement/velocity/acceleration inconsistent",
    )
    K = sy.Kf
    M = sy.M[np.ix_(f, f)]
    Kc = sy.K[np.ix_(f, c)]
    Mc = sy.M[np.ix_(f, c)]
    linalg.cholesky(M)
    force = -(Uc @ Kc.T + Ac @ Mc.T)
    fac = linalg.cho_factor(K + 4 * M / dt**2)
    u = np.zeros(len(f))
    v = u.copy()
    acc = linalg.solve(M, force[0], assume_a="pos")
    hist = [[0, 0, acc[idx]]]
    for p in force[1:]:
        un = linalg.cho_solve(fac, p + M @ (4 * u / dt**2 + 4 * v / dt + acc))
        an = 4 * (un - u) / dt**2 - 4 * v / dt - acc
        vn = v + dt * (acc + an) / 2
        require(
            np.linalg.norm(M @ an + K @ un - p) < 1e-6 * max(1, np.linalg.norm(p), np.linalg.norm(K @ un)),
            "Dynamic equilibrium failure",
        )
        u, v, acc = un, vn, an
        hist.append([u[idx], v[idx], acc[idx]])
    return plain(
        {
            "time_s": T,
            "response": hist,
            "node": node,
            "dof": dof,
            "scope": "Linear undamped multiple-support prescribed displacement/velocity/acceleration; absolute free-coordinate response",
        }
    )
