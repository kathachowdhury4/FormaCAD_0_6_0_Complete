"""Registry extension, second set (release 1.4): models found missing in the 1,000-client-case run.

  CFD-ER-02  Oka et al. (2005) erosion with wall hardness (angle function and E90 law).
  CFD-FS-01  Two-way fluid-structure interaction: Euler-Bernoulli cantilever (Hermite finite elements, modal
             dynamics, Newmark) coupled to quasi-steady aerodynamic load; torsional divergence.
  CFD-AC-02  Ffowcs Williams-Hawkings loading term integrated over a stationary surface (Farassat 1A).
  CFD-RO-11  Physics-guided surrogate: scaling-law baseline + Gaussian-process residual (see gp_kriging).

Oka constants: the defaults are the values commonly cited from Oka, Okamura & Yoshida (2005) for SiO2 sand;
confirm them against the paper (or calibrate) before production use. All constants are arguments.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import eigh

from kernels.engineering.field_models.gp_kriging import verify_physics_guided
from kernels.engineering.field_models.wave2_reacting import _chk, order
from kernels.engineering.field_models.wave2_wear import C0, RHO0, fwh_compact, wall_loss


# ================================================================== Oka erosion
def oka_exponents(hv_gpa: float, s1: float = 0.71, q1: float = 0.14, s2: float = 2.4, q2: float = -0.94):
    return s1 * hv_gpa**q1, s2 * hv_gpa**q2


def oka_angle(alpha: np.ndarray | float, hv_gpa: float, **kw) -> np.ndarray:
    """g(alpha) = (sin a)^n1 (1 + Hv (1 - sin a))^n2, normalised so g(90 deg) = 1."""
    n1, n2 = oka_exponents(hv_gpa, **kw)
    s = np.sin(np.asarray(alpha, float))
    return s**n1 * (1 + hv_gpa * (1 - s)) ** n2


def oka_e90(
    v: float,
    d_um: float,
    hv_gpa: float,
    K: float = 65.0,
    k1: float = -0.12,
    k3: float = 0.19,
    v_ref: float = 104.0,
    d_ref: float = 326.0,
) -> float:
    """Normal-impact erosion (mm3 per kg of particles): E90 = K Hv^k1 (V/V')^k2 (D/D')^k3, k2 = 2.3 Hv^0.038."""
    k2 = 2.3 * hv_gpa**0.038
    return K * hv_gpa**k1 * (v / v_ref) ** k2 * (d_um / d_ref) ** k3


def oka_erosion(v: float, alpha: float, d_um: float, hv_gpa: float) -> float:
    return float(oka_e90(v, d_um, hv_gpa) * oka_angle(alpha, hv_gpa))


def oka_peak_angle(hv_gpa: float) -> float:
    """Root of d ln g / d alpha = 0:  n1 (1 + Hv (1 - s)) = n2 Hv s,  s = sin(alpha)."""
    n1, n2 = oka_exponents(hv_gpa)
    s = n1 * (1 + hv_gpa) / (n1 * hv_gpa + n2 * hv_gpa)
    return math.degrees(math.asin(min(s, 1.0)))


def verify_oka() -> dict:
    al = np.linspace(1e-4, math.pi / 2, 200001)
    peaks = {hv: float(np.degrees(al[np.argmax(oka_angle(al, hv))])) for hv in (1.5, 10.0)}
    k2 = 2.3 * 1.5**0.038
    flux = lambda t: 0.4 * (1 + math.cos(2 * math.pi * t))  # noqa: E731
    E = oka_erosion(25.0, math.radians(30), 150.0, 1.5) * 7.8e-6  # mm3/kg -> kg/kg for steel (7.8 mg/mm3)
    dh, M = wall_loss(flux, E, 7800.0, 1.0, 40)
    errs = [
        abs(wall_loss(flux, E, 7800.0, 0.43, n)[1] - E * 0.4 * (0.43 + math.sin(2 * math.pi * 0.43) / (2 * math.pi)))
        for n in (4, 8, 16)
    ]
    return {
        "analytic_normal_impact_normalisation": _chk(abs(float(oka_angle(math.pi / 2, 1.5)) - 1.0), 1e-14),
        "analytic_peak_angle_ductile": _chk(abs(peaks[1.5] - oka_peak_angle(1.5)), 1e-3),
        "analytic_peak_angle_hard": _chk(abs(peaks[10.0] - oka_peak_angle(10.0)), 1e-3),
        "hardness_shifts_peak_to_higher_angle": _chk(float(peaks[10.0] > peaks[1.5] + 15), 1.0, "ge"),
        "analytic_velocity_exponent_law": _chk(abs(oka_e90(50, 150, 1.5) / oka_e90(25, 150, 1.5) - 2**k2), 1e-12),
        "wall_mass_balance": _chk(abs(dh * 7800.0 - M) / M + abs(M - E * 0.4) / (E * 0.4), 1e-9),
        "rk4_time_convergence_order": _chk(order(errs, [1 / 4, 1 / 8, 1 / 16]), 3.5, "ge"),
    }


# ================================================================== modal FSI
BETA_L = (1.875104068711961, 4.694091132974175, 7.854757438237613)


def beam_matrices(L: float, EI: float, rhoA: float, ne: int) -> tuple[np.ndarray, np.ndarray]:
    """Clamped-free Euler-Bernoulli beam, Hermite cubic elements (consistent mass); DOFs (w, w') per node."""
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
    return K[2:, 2:], M[2:, 2:]  # clamp node 0


def beam_load(L: float, q: float, ne: int) -> np.ndarray:
    h = L / ne
    f = np.zeros(2 * (ne + 1))
    for e in range(ne):
        f[2 * e : 2 * e + 4] += q * h * np.array([0.5, h / 12, 0.5, -h / 12])
    return f[2:]


def newmark(K: np.ndarray, M: np.ndarray, force, T: float, n: int, C: np.ndarray | None = None):
    """Average-acceleration Newmark (unconditionally stable, energy-conserving for undamped linear systems)."""
    C = np.zeros_like(K) if C is None else C
    dt = T / n
    u = np.zeros(len(K))
    v = np.zeros(len(K))
    a = np.linalg.solve(M, force(0.0) - C @ v - K @ u)
    Keff = K + 2 / dt * C + 4 / dt**2 * M
    hist = []
    for i in range(1, n + 1):
        rhs = force(i * dt) + M @ (4 / dt**2 * u + 4 / dt * v + a) + C @ (2 / dt * u + v)
        un = np.linalg.solve(Keff, rhs)
        vn = 2 / dt * (un - u) - v
        a = 4 / dt**2 * (un - u) - 4 / dt * v - a
        u, v = un, vn
        hist.append((u.copy(), v.copy()))
    return hist


def fsi_tip_response(
    L: float,
    EI: float,
    rhoA: float,
    q_dyn: float,
    chord: float,
    cl_alpha: float,
    alpha0: float,
    zeta: float = 0.02,
    ne: int = 20,
    gust: float = 0.2,
    f_gust: float | None = None,
) -> dict:
    """Two-way coupled response of a cantilever to a quasi-steady aerodynamic load: the lift per length
    q_dyn c Cl_alpha (alpha0 + w'/1 rad slope coupling) and aerodynamic damping q_dyn c Cl_alpha (dw/dt)/U are
    fed back from the structure every step. Returns peak and static tip deflection."""
    K, M = beam_matrices(L, EI, rhoA, ne)
    w, V = eigh(K, M)
    om1 = math.sqrt(w[0])
    U = math.sqrt(2 * q_dyn / RHO0)
    f_gust = f_gust or om1 / (2 * math.pi) * 0.9
    C = 2 * zeta * om1 * M + q_dyn * chord * cl_alpha / U * M / rhoA  # structural + aerodynamic damping
    base = beam_load(L, 1.0, ne)
    lift = q_dyn * chord * cl_alpha * alpha0
    static = np.linalg.solve(K, lift * base)
    hist = newmark(
        K, M, lambda t: lift * (1 + gust * math.sin(2 * math.pi * f_gust * t)) * base, 20 * 2 * math.pi / om1, 4000, C
    )
    tip = np.array([u[-2] for u, _ in hist])
    return {"tip_peak": float(np.abs(tip).max()), "tip_static": float(static[-2]), "f1_hz": om1 / (2 * math.pi)}


def divergence_twist(theta0: float, q: float, q_div: float, iters: int = 400) -> float:
    """Two-way static coupling by fixed point: aerodynamic moment adds twist, twist adds moment.
    theta = theta0 + (q / q_div) theta  ->  theta = theta0 / (1 - q / q_div) (q < q_div)."""
    th = theta0
    for _ in range(iters):
        th = theta0 + (q / q_div) * th
    return th


def verify_fsi() -> dict:
    L, EI, rhoA = 2.0, 50.0, 1.5
    K, M = beam_matrices(L, EI, rhoA, 16)
    w = np.sort(eigh(K, M, eigvals_only=True))[:3]
    om_ex = [b**2 / L**2 * math.sqrt(EI / rhoA) for b in BETA_L]
    rel = max(abs(math.sqrt(w[i]) - om_ex[i]) / om_ex[i] for i in range(3))
    errs = []
    for ne in (2, 4, 8):
        Kn, Mn = beam_matrices(L, EI, rhoA, ne)
        errs.append(abs(math.sqrt(np.sort(eigh(Kn, Mn, eigvals_only=True))[0]) - om_ex[0]) / om_ex[0])
    tip = np.linalg.solve(K, beam_load(L, 3.0, 16))[-2]
    u0 = np.linalg.solve(K, beam_load(L, 1.0, 16))
    E0 = 0.5 * u0 @ K @ u0
    # free vibration released from the static shape: average-acceleration Newmark conserves the energy
    E_end = _free_vibration(K, M, u0, 5.0, 2000)
    return {
        "analytic_cantilever_frequencies": _chk(rel, 1e-4),
        "fe_frequency_convergence_order": _chk(order(errs, [1 / 2, 1 / 4, 1 / 8]), 3.5, "ge"),
        "analytic_static_tip_deflection": _chk(abs(tip - 3.0 * L**4 / (8 * EI)) / (3.0 * L**4 / (8 * EI)), 1e-10),
        "newmark_energy_conservation": _chk(abs(E_end - E0) / E0, 1e-10),
        "analytic_two_way_divergence_twist": _chk(abs(divergence_twist(0.02, 0.6, 1.0) - 0.02 / 0.4) / 0.05, 1e-10),
    }


def _free_vibration(K: np.ndarray, M: np.ndarray, u0: np.ndarray, T: float, n: int) -> float:
    dt = T / n
    u, v = u0.copy(), np.zeros_like(u0)
    a = np.linalg.solve(M, -K @ u)
    Keff = K + 4 / dt**2 * M
    for _ in range(n):
        un = np.linalg.solve(Keff, M @ (4 / dt**2 * u + 4 / dt * v + a))
        vn = 2 / dt * (un - u) - v
        a = 4 / dt**2 * (un - u) - 4 / dt * v - a
        u, v = un, vn
    return float(0.5 * u @ K @ u + 0.5 * v @ M @ v)


# ================================================================== surface FW-H
def sphere_panels(a: float, n_theta: int, n_phi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-Legendre in cos(theta) x uniform in azimuth: panel centres, outward normals, areas."""
    mu, wq = np.polynomial.legendre.leggauss(n_theta)
    ph = (np.arange(n_phi) + 0.5) * 2 * math.pi / n_phi
    st = np.sqrt(1 - mu**2)
    n = np.stack([np.outer(st, np.cos(ph)), np.outer(st, np.sin(ph)), np.outer(mu, np.ones(n_phi))], -1).reshape(-1, 3)
    area = np.outer(wq, np.full(n_phi, 2 * math.pi / n_phi)).ravel() * a * a
    return a * n, n, area


def fwh_surface(
    obs: np.ndarray, t: np.ndarray, pts: np.ndarray, normals: np.ndarray, area: np.ndarray, p_fn, dp_fn
) -> np.ndarray:
    """Farassat 1A loading term, stationary impermeable surface:
    p'(x,t) = 1/(4 pi) sum_S [ dp/dt cos(th) / (c r) + p cos(th) / r^2 ]_(t - r/c) dS,  cos(th) = n.(x - y)/r."""
    d = obs[None, :] - pts
    r = np.linalg.norm(d, axis=1)
    cos_t = np.einsum("ij,ij->i", normals, d) / r
    out = np.zeros_like(t)
    for k, tk in enumerate(t):
        tau = tk - r / C0
        out[k] = np.sum((dp_fn(pts, tau) * cos_t / (C0 * r) + p_fn(pts, tau) * cos_t / r**2) * area)
    return out / (4 * math.pi)


def verify_surface_fwh() -> dict:
    f0, P = 200.0, 10.0
    w = 2 * math.pi * f0
    t = np.linspace(0, 5 / f0, 401)[:-1]
    obs = np.array([0.0, 0.0, 60.0])

    def run(a: float, nt: int = 16, nphi: int = 16) -> np.ndarray:
        pts, nrm, ar = sphere_panels(a, nt, nphi)
        cz = lambda y: y[:, 2] / a  # noqa: E731  (cos of polar angle on the sphere)
        return fwh_surface(
            obs,
            t,
            pts,
            nrm,
            ar,
            lambda y, tau: P * cz(y) * np.sin(w * tau),
            lambda y, tau: P * w * cz(y) * np.cos(w * tau),
        )

    def compact(a: float) -> np.ndarray:
        F = P * 4 * math.pi * a * a / 3
        return fwh_compact(
            obs, t, lambda s: np.array([0, 0, F * math.sin(w * s)]), lambda s: np.array([0, 0, F * w * math.cos(w * s)])
        )

    rms = lambda x: float(math.sqrt(np.mean(x**2)))  # noqa: E731
    a0 = 0.02  # k a = 0.073: acoustically compact
    e = [rms(run(a) - compact(a)) / rms(compact(a)) for a in (4 * a0, 2 * a0, a0)]
    q_err = [rms(run(a0, n, 2 * n) - run(a0, 24, 48)) / rms(compact(a0)) for n in (2, 4, 6)]
    p1 = rms(run(a0))
    obs2 = obs * 2
    pts, nrm, ar = sphere_panels(a0, 16, 16)
    p2 = rms(
        fwh_surface(
            obs2,
            t,
            pts,
            nrm,
            ar,
            lambda y, tau: P * y[:, 2] / a0 * np.sin(w * tau),
            lambda y, tau: P * w * y[:, 2] / a0 * np.cos(w * tau),
        )
    )
    return {
        "analytic_compact_dipole_limit": _chk(e[-1], 5e-3),
        "compactness_convergence_order": _chk(order(e, [4 * a0, 2 * a0, a0]), 1.8, "ge"),
        "quadrature_converged": _chk(q_err[-1], 1e-6),
        "inverse_distance_decay_law": _chk(abs(p1 * 60 / (p2 * 120) - 1), 1e-3),
        "far_field_energy_flux_invariant": _chk(abs((p1 * 60) ** 2 - (p2 * 120) ** 2) / (p1 * 60) ** 2, 2e-3),
    }


WAVE2_EXT = {
    "CFD-ER-02": ("erosion_oka", "Oka et al. (2005) hardness-dependent erosion with wall loss", verify_oka),
    "CFD-FS-01": ("fsi_modal", "Two-way FSI: Euler-Bernoulli FE cantilever + quasi-steady aerodynamics", verify_fsi),
    "CFD-AC-02": ("fwh_surface", "FW-H loading term over a stationary surface (Farassat 1A)", verify_surface_fwh),
    "CFD-RO-11": ("physics_guided_gp", "Physics-guided surrogate: scaling law + GP residual", verify_physics_guided),
}
