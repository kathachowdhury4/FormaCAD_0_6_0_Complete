"""Control and estimation: FOPDT identification, PID (SIMC tuning) closed-loop simulation with transport delay and
Smith predictor, building RC thermal model with thermostat/PI, linear Kalman filter, battery ECM state estimation
(Coulomb counting + EKF on a 1-RC model) with lumped electro-thermal temperature."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

from kernels.engineering.engineering_solvers._common import chk


def fopdt_step(t: np.ndarray, K: float, tau: float, theta: float) -> np.ndarray:
    return np.where(t > theta, K * (1 - np.exp(-(t - theta) / max(tau, 1e-12))), 0.0)


def fit_fopdt(t: np.ndarray, y: np.ndarray, u_step: float = 1.0) -> tuple[float, float, float]:
    t = np.asarray(t, float)
    y = np.asarray(y, float) / u_step
    x0 = [y[-1], (t[-1] - t[0]) / 5, (t[-1] - t[0]) / 20]
    r = least_squares(lambda p: fopdt_step(t, p[0], abs(p[1]), abs(p[2])) - y, x0)
    return float(r.x[0]), float(abs(r.x[1])), float(abs(r.x[2]))


def fopdt_sim(u: np.ndarray, dt: float, K: float, tau: float, theta: float) -> np.ndarray:
    """Exact-ZOH response of K e^{-theta s}/(tau s + 1) to an arbitrary sampled input (deviation variables)."""
    a = math.exp(-dt / max(tau, 1e-9))
    d = int(round(theta / dt))
    ud = np.r_[np.zeros(d), u[: len(u) - d]] if d else u
    y = np.zeros(len(u))
    for i in range(1, len(u)):
        y[i] = a * y[i - 1] + (1 - a) * K * ud[i - 1]
    return y


def fit_fopdt_io(
    t: np.ndarray, u: np.ndarray, y: np.ndarray, x0: tuple[float, float, float] | None = None
) -> tuple[float, float, float]:
    """Identify FOPDT from any input/output record (works on closed-loop step tests with an exciting MV)."""
    t, u, y = (np.asarray(v, float) for v in (t, u, y))
    dt = float(np.median(np.diff(t)))
    du, dy = u - u[0], y - y[0]
    K0 = float(np.dot(du, dy) / max(np.dot(du, du), 1e-12))
    x0 = x0 or (K0 if abs(K0) > 1e-6 else 1.0, (t[-1] - t[0]) / 20, dt)

    def fit(d: int, p0: list[float]) -> tuple[float, float, float]:
        r = least_squares(lambda p: fopdt_sim(du, dt, p[0], abs(p[1]), d * dt) - dy, p0)
        return float(r.cost), float(r.x[0]), float(abs(r.x[1]))

    dmax = max(1, len(t) // 5)
    coarse = sorted({int(x) for x in np.linspace(0, dmax, 25)})
    res = {d: fit(d, [x0[0], x0[1]]) for d in coarse}
    d0 = min(res, key=lambda d: res[d][0])
    step = max(1, dmax // 24)
    for d in range(max(0, d0 - step), d0 + step + 1):
        if d not in res:
            res[d] = fit(d, [res[d0][1], res[d0][2]])
    d = min(res, key=lambda k: res[k][0])
    return res[d][1], res[d][2], d * dt


def simc_pi(K: float, tau: float, theta: float, tau_c: float | None = None) -> tuple[float, float]:
    """Skogestad SIMC PI: Kc = tau / (K (tau_c + theta)), Ti = min(tau, 4 (tau_c + theta))."""
    tc = max(theta, 0.1 * tau) if tau_c is None else tau_c
    return tau / (K * (tc + theta)), min(tau, 4 * (tc + theta))


def simulate_loop(
    K: float,
    tau: float,
    theta: float,
    Kc: float,
    Ti: float,
    sp: float = 1.0,
    t_end: float | None = None,
    dt: float | None = None,
    smith: bool = False,
    disturbance: float = 0.0,
    u_lim: float = 1e9,
) -> dict:
    """Discrete PI on a FOPDT plant (exact ZOH), optional Smith predictor. Returns IAE, overshoot %, settling time."""
    dt = dt or max(min(tau, theta if theta > 0 else tau) / 50, 1e-6)
    t_end = t_end or 10 * (tau + theta)
    dt = max(dt, t_end / 200000)  # bound the simulation length (memory and time)
    n = int(t_end / dt)
    d = int(round(theta / dt))
    a = math.exp(-dt / tau)
    y = ym = 0.0
    ubuf = [0.0] * (d + 1)
    ymbuf = [0.0] * (d + 1)
    integ = 0.0
    out = np.zeros(n)
    for i in range(n):
        fb = y + (ym - ymbuf[0]) if smith else y
        e = sp - fb
        integ += e * dt
        u = Kc * (e + integ / Ti)
        if abs(u) > u_lim:
            integ -= e * dt  # anti-windup
            u = math.copysign(u_lim, u)
        ubuf.append(u)
        y = a * y + (1 - a) * K * (ubuf.pop(0) + disturbance)
        ym = a * ym + (1 - a) * K * u
        ymbuf.append(ym)
        ymbuf.pop(0)
        out[i] = y
    tt = np.arange(n) * dt
    err = np.abs(sp - out)
    outside = np.where(err > 0.02 * abs(sp))[0]
    return {
        "IAE": float(err.sum() * dt),
        "overshoot_pct": float(max(out.max() - sp, 0) / abs(sp) * 100),
        "settling_time": float(tt[outside[-1]] if len(outside) else 0.0),
        "final": float(out[-1]),
    }


def building_rc(
    T_out: np.ndarray, Q_int: np.ndarray, R: float, C: float, sp: float, Qmax: float, dt: float, Kp: float | None = None
) -> dict:
    """1R1C zone model C dT/dt = (T_out - T)/R + Q_int + Q_hvac with PI heating/cooling capped at +/-Qmax.
    Returns energy (kWh), comfort violation degree-hours (|T - sp| > 1 K)."""
    T = sp
    Kp = Kp if Kp else 20.0 / R  # proportional gain W/K: default 20x the envelope conductance
    Ti = R * C / 4
    integ = 0.0
    E = 0.0
    viol = 0.0
    Ts = []
    for To, Qi in zip(T_out, Q_int):
        e = sp - T
        q = Kp * (e + integ / Ti)
        if abs(q) < Qmax:
            integ += e * dt
        q = max(-Qmax, min(Qmax, q))
        T += dt / C * ((To - T) / R + Qi + q)
        E += abs(q) * dt / 3.6e6
        viol += max(abs(T - sp) - 1, 0) * dt / 3600
        Ts.append(T)
    return {"energy_kWh": E, "violation_Kh": viol, "T": np.array(Ts)}


def kalman(
    z: np.ndarray, F: np.ndarray, H: np.ndarray, Qn: np.ndarray, Rn: np.ndarray, x0: np.ndarray, P0: np.ndarray
) -> np.ndarray:
    x, P = x0.astype(float), P0.astype(float)
    out = []
    for zk in z:
        x = F @ x
        P = F @ P @ F.T + Qn
        S = H @ P @ H.T + Rn
        Kg = P @ H.T @ np.linalg.inv(S)
        x = x + Kg @ (np.atleast_1d(zk) - H @ x)
        P = (np.eye(len(x)) - Kg @ H) @ P
        out.append(x.copy())
    return np.array(out)


def ocv(soc: np.ndarray | float) -> np.ndarray | float:
    """Generic Li-ion OCV curve (V) for soc in [0, 1]."""
    s = np.clip(soc, 1e-4, 1 - 1e-4)
    return 3.2 + 0.9 * s + 0.08 * np.log(s / (1 - s)) * 0.5


def battery_ecm(
    current: np.ndarray,
    dt: float,
    Q_Ah: float,
    R0: float,
    R1: float,
    C1: float,
    soc0: float,
    m_cp: float = 900.0,
    hA: float = 2.0,
    T_amb: float = 25.0,
) -> dict:
    """1-RC ECM with lumped thermal node (I^2 R heating). Positive current = discharge."""
    soc, v1, T = soc0, 0.0, T_amb
    a = math.exp(-dt / (R1 * C1))
    V, S, Tt = [], [], []
    for i in current:
        soc -= i * dt / (3600 * Q_Ah)
        v1 = a * v1 + R1 * (1 - a) * i
        V.append(float(ocv(soc)) - v1 - R0 * i)
        T += dt / m_cp * (i * i * R0 + v1 * v1 / R1 - hA * (T - T_amb))
        S.append(soc)
        Tt.append(T)
    return {"V": np.array(V), "soc": np.array(S), "T": np.array(Tt)}


def ekf_soc(
    V_meas: np.ndarray,
    current: np.ndarray,
    dt: float,
    Q_Ah: float,
    R0: float,
    R1: float,
    C1: float,
    soc_guess: float,
    r_meas: float = 1e-4,
) -> np.ndarray:
    a = math.exp(-dt / (R1 * C1))
    x = np.array([soc_guess, 0.0])
    P = np.diag([0.1, 1e-3])
    Qn = np.diag([1e-8, 1e-7])
    out = []
    for z, i in zip(V_meas, current):
        x = np.array([x[0] - i * dt / (3600 * Q_Ah), a * x[1] + R1 * (1 - a) * i])
        P = np.diag([1, a]) @ P @ np.diag([1, a]) + Qn
        h = 1e-5
        dO = (ocv(x[0] + h) - ocv(x[0] - h)) / (2 * h)
        Hm = np.array([[dO, -1.0]])
        S = Hm @ P @ Hm.T + r_meas
        Kg = P @ Hm.T / S
        x = x + (Kg * (z - (ocv(x[0]) - x[1] - R0 * i))).ravel()
        P = (np.eye(2) - Kg @ Hm) @ P
        out.append(x[0])
    return np.array(out)


def verify() -> dict:
    t = np.linspace(0, 100, 401)
    K, tau, th = 2.0, 12.0, 4.0
    fit = fit_fopdt(t, fopdt_step(t, K, tau, th))
    Kc, Ti = simc_pi(K, tau, th)
    r1 = simulate_loop(K, tau, th, Kc, Ti)
    r2 = simulate_loop(K, tau, th, 2.5 * Kc, Ti, smith=True)
    rng = np.random.default_rng(3)
    xs = np.cumsum(np.ones(300)) * 0.1
    z = xs + rng.normal(0, 0.5, 300)
    est = kalman(
        z,
        np.array([[1, 1], [0, 1]]),
        np.array([[1.0, 0]]),
        np.diag([1e-6, 1e-6]),
        np.array([[0.25]]),
        np.array([0.0, 0.0]),
        np.eye(2),
    )
    cur = np.full(1800, 5.0)
    sim = battery_ecm(cur, 1.0, 5.0, 0.01, 0.015, 2000, 0.9)
    est_soc = ekf_soc(sim["V"] + rng.normal(0, 0.005, 1800), cur, 1.0, 5.0, 0.01, 0.015, 2000, 0.6)
    Tlong = battery_ecm(np.full(40000, 5.0) * 0 + 5.0, 1.0, 1e6, 0.01, 1e-9, 1.0, 0.5)["T"][-1]
    return {
        "fopdt_fit_recovers_parameters": chk(
            max(abs(fit[0] - K) / K, abs(fit[1] - tau) / tau, abs(fit[2] - th) / th), 1e-3
        ),
        "io_identification_recovers_fopdt": chk(_io_check(), 0.02),
        "pi_zero_steady_state_error": chk(abs(r1["final"] - 1.0), 1e-3),
        "smith_predictor_allows_higher_gain_stably": chk(abs(r2["final"] - 1.0), 1e-2),
        "kalman_reduces_error_vs_raw": chk(
            float(np.abs(est[100:, 0] - xs[100:]).mean() / np.abs(z[100:] - xs[100:]).mean()), 0.5
        ),
        "coulomb_counting_exact": chk(abs(sim["soc"][-1] - (0.9 - 5 * 1800 / 3600 / 5)), 1e-12),
        "ekf_converges_from_wrong_soc": chk(abs(est_soc[-1] - sim["soc"][-1]), 0.02),
        "analytic_thermal_steady_state": chk(abs(Tlong - (25 + 25 * (0.01 + 1e-9) / 2.0)), 1e-3),
    }


def _io_check() -> float:
    rng = np.random.default_rng(4)
    u = np.repeat(rng.normal(0, 1, 40), 25)
    t = np.arange(len(u), dtype=float)
    y = fopdt_sim(u - u[0], 1.0, 2.0, 15.0, 6.0) + 10  # plant at steady state at t = 0
    K, tau, th = fit_fopdt_io(t, u, y)
    return max(abs(K - 2) / 2, abs(tau - 15) / 15, abs(th - 6) / 6)
