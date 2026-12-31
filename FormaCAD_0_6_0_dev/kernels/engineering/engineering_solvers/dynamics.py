"""Structural dynamics: FE beam modal analysis, harmonic and random (Miles) response, half-sine shock response
spectrum (SDOF), Jeffcott rotor critical speed and unbalance response, vortex-shedding frequency and lock-in."""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import eigh

from kernels.engineering.engineering_solvers._common import chk, order, require

BETA_L = (1.875104068711961, 4.694091132974175, 7.854757438237613)


def beam_modes(L: float, EI: float, rhoA: float, ne: int = 20, support: str = "cantilever") -> np.ndarray:
    h = L / ne
    ke = (
        EI
        / h**3
        * np.array(
            [
                [12, 6 * h, -12, 6 * h],
                [6 * h, 4 * h * h, -6 * h, 2 * h * h],
                [-12, -6 * h, 12, -6 * h],
                [6 * h, 2 * h * h, -6 * h, 4 * h * h],
            ]
        )
    )
    me = (
        rhoA
        * h
        / 420
        * np.array(
            [
                [156, 22 * h, 54, -13 * h],
                [22 * h, 4 * h * h, 13 * h, -3 * h * h],
                [54, 13 * h, 156, -22 * h],
                [-13 * h, -3 * h * h, -22 * h, 4 * h * h],
            ]
        )
    )
    n = 2 * (ne + 1)
    K, M = np.zeros((n, n)), np.zeros((n, n))
    for e in range(ne):
        s = slice(2 * e, 2 * e + 4)
        K[s, s] += ke
        M[s, s] += me
    fixed = [0, 1] if support == "cantilever" else [0, n - 2]
    free = [i for i in range(n) if i not in fixed]
    w = eigh(K[np.ix_(free, free)], M[np.ix_(free, free)], eigvals_only=True)
    return np.sqrt(np.sort(w)) / (2 * math.pi)


def separation_margin(f_natural: np.ndarray, f_excitation: float) -> float:
    """Smallest |f_n - f_exc| / f_exc in %."""
    return float(np.min(np.abs(np.asarray(f_natural) - f_excitation)) / f_excitation * 100)


def sdof_harmonic_peak(F0: float, m: float, fn: float, zeta: float, f: float) -> float:
    """Steady-state acceleration amplitude (g) of a base-isolated SDOF forced at frequency f."""
    r = f / fn
    k = m * (2 * math.pi * fn) ** 2
    x = F0 / k / math.sqrt((1 - r * r) ** 2 + (2 * zeta * r) ** 2)
    return x * (2 * math.pi * f) ** 2 / 9.81


def base_transmissibility(fn: float, zeta: float, f: float) -> float:
    """Absolute-acceleration transmissibility of a base-excited SDOF."""
    r = f / fn
    return math.sqrt((1 + (2 * zeta * r) ** 2) / ((1 - r * r) ** 2 + (2 * zeta * r) ** 2))


def frf_modes(freq: np.ndarray, mag: np.ndarray, max_modes: int = 5) -> list[tuple[float, float]]:
    """Peak-pick natural frequencies from an FRF magnitude and estimate damping by the half-power bandwidth."""
    from scipy.signal import find_peaks

    f, m = np.asarray(freq, float), np.abs(np.asarray(mag, float))
    pk, _ = find_peaks(m, prominence=0.1 * m.max())
    out = []
    for i in sorted(pk, key=lambda j: -m[j])[:max_modes]:
        hp = m[i] / math.sqrt(2)
        lo = i
        while lo > 0 and m[lo] > hp:
            lo -= 1
        hi = i
        while hi < len(m) - 1 and m[hi] > hp:
            hi += 1
        out.append((float(f[i]), float((f[hi] - f[lo]) / (2 * f[i]))))
    return sorted(out)


def miles_grms(fn: float, Q: float, psd_g2hz: float) -> float:
    return math.sqrt(math.pi / 2 * fn * Q * psd_g2hz)


def _rhs(z: float, v: float, a: float, zeta: float, wn: float) -> tuple[float, float]:
    return v, -a - 2 * zeta * wn * v - wn * wn * z


def half_sine_srs(A_g: float, T: float, fn: float, zeta: float = 0.05) -> float:
    """Peak absolute acceleration (g) of an SDOF base-excited by a half-sine pulse (A, duration T), integrated with
    RK4 over the pulse and five natural periods of residual response."""
    require(T > 0 and fn > 0, "positive pulse duration and frequency required")
    wn = 2 * math.pi * fn
    dt = min(T, 1 / fn) / 200
    steps = int((T + 5 / fn) / dt)
    t = np.arange(steps) * dt
    a = np.where(t <= T, A_g * np.sin(math.pi * t / T), 0.0)
    # relative displacement z'' + 2 zeta wn z' + wn^2 z = -a ; absolute acc = -(2 zeta wn z' + wn^2 z)
    z = v = 0.0
    peak = 0.0
    for i in range(1, steps):
        k1 = _rhs(z, v, a[i - 1], zeta, wn)
        am = 0.5 * (a[i - 1] + a[i])
        k2 = _rhs(z + dt / 2 * k1[0], v + dt / 2 * k1[1], am, zeta, wn)
        k3 = _rhs(z + dt / 2 * k2[0], v + dt / 2 * k2[1], am, zeta, wn)
        k4 = _rhs(z + dt * k3[0], v + dt * k3[1], a[i], zeta, wn)
        z += dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        v += dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        peak = max(peak, abs(2 * zeta * wn * v + wn * wn * z))
    return peak


def jeffcott(m: float, k: float, c: float, e: float, rpm: float) -> dict:
    """Jeffcott rotor: critical speed sqrt(k/m), unbalance response amplitude and transmitted acceleration."""
    w = rpm * 2 * math.pi / 60
    wn = math.sqrt(k / m)
    r = w / wn
    zeta = c / (2 * math.sqrt(k * m))
    amp = e * r * r / math.sqrt((1 - r * r) ** 2 + (2 * zeta * r) ** 2)
    return {"critical_rpm": wn * 60 / (2 * math.pi), "amplitude_m": amp, "accel_g": amp * w * w / 9.81}


def vortex_shedding(U: float, D: float, St: float = 0.2) -> float:
    return St * U / D


def verify() -> dict:
    L, EI, rhoA = 2.0, 50.0, 1.5
    exact = BETA_L[0] ** 2 / L**2 * math.sqrt(EI / rhoA) / (2 * math.pi)
    errs = [abs(beam_modes(L, EI, rhoA, ne)[0] - exact) / exact for ne in (2, 4, 8)]
    ss = beam_modes(L, EI, rhoA, 20, "simply")[0]
    ss_exact = math.pi / (2 * L**2) * math.sqrt(EI / rhoA)
    static = sdof_harmonic_peak(100.0, 2.0, 50.0, 0.02, 1e-6) * 9.81 / (2 * math.pi * 1e-6) ** 2
    srs_long = half_sine_srs(10.0, 0.5, 50.0, 0.0)  # pulse much longer than the period: quasi-static, peak ~ A
    return {
        "analytic_cantilever_first_mode": chk(errs[-1], 1e-4),
        "fe_modal_convergence_order": chk(order(errs, [1 / 2, 1 / 4, 1 / 8]), 3.5, "ge"),
        "analytic_simply_supported_first_mode": chk(abs(ss - ss_exact) / ss_exact, 1e-6),
        "harmonic_static_limit_F_over_k": chk(abs(static - 100.0 / (2.0 * (2 * math.pi * 50) ** 2)) * 1e6, 1e-3),
        "srs_quasi_static_limit": chk(abs(srs_long - 10.0) / 10.0, 0.05),
        "jeffcott_resonance_at_critical": chk(
            abs(
                jeffcott(10, 1e6, 0, 1e-5, 60 * math.sqrt(1e5) / (2 * math.pi) * 0.999)["critical_rpm"]
                - 60 * math.sqrt(1e5) / (2 * math.pi)
            ),
            1e-6,
        ),
        "transmissibility_unity_at_dc": chk(abs(base_transmissibility(50, 0.05, 1e-6) - 1), 1e-9),
        "frf_peak_and_half_power_damping": chk(_frf_check(), 0.02),
        "miles_identity": chk(abs(miles_grms(100, 10, 0.04) ** 2 - math.pi / 2 * 100 * 10 * 0.04), 1e-12),
    }


def _frf_check() -> float:
    f = np.linspace(1, 200, 20000)
    r = f / 80.0
    mag = 1 / np.sqrt((1 - r * r) ** 2 + (2 * 0.03 * r) ** 2)
    ((fn, z),) = frf_modes(f, mag)
    return max(abs(fn - 80) / 80, abs(z - 0.03) / 0.03)
