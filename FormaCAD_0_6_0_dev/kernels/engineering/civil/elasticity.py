"""Elasticity: models and computer-aided simulated tests.

Models
    stress_transform / principal   2-D and 3-D stress transformation, principal stresses and directions, invariants,
                                   octahedral and von Mises stresses
    mohr_circle                    centre, radius, max shear
    hooke_3d                       isotropic constitutive matrix (3-D, plane stress, plane strain)
    compatibility_check            Saint-Venant compatibility of a 2-D strain field (symbolic-free finite differences)
    airy_cantilever                Airy stress function solution of an end-loaded cantilever (Timoshenko & Goodier)
    kirsch                         plate with a circular hole in uniaxial tension (stress concentration 3)
    lame                           thick cylinder under internal / external pressure
    rotating_disc                  solid / annular rotating disc stresses
    prandtl_torsion                Prandtl stress function by finite differences for any section; torsion constant J
                                   and maximum shear (square bar check against Saint-Venant series)
    boussinesq / flamant           point load on a half-space (vertical stress) and line load on a half-plane
Simulated tests
    test_plate_hole                virtual strain-gauge survey around a hole; computes Kt from "measured" strains
    test_torsion                   virtual torsion test of a rectangular bar: torque-twist readings, J recovered
"""

from __future__ import annotations

import math

import numpy as np


def principal(S) -> dict:
    S = np.asarray(S, float)
    w, v = np.linalg.eigh(S)
    w, v = w[::-1], v[:, ::-1]
    I1 = np.trace(S)
    I2 = 0.5 * (I1**2 - np.trace(S @ S))
    I3 = np.linalg.det(S)
    vm = (
        math.sqrt(0.5 * ((w[0] - w[1]) ** 2 + (w[1] - w[2]) ** 2 + (w[2] - w[0]) ** 2))
        if len(w) == 3
        else math.sqrt(w[0] ** 2 - w[0] * w[1] + w[1] ** 2)
    )
    oct_ = math.sqrt((w[0] - w[1]) ** 2 + (w[1] - w[2]) ** 2 + (w[2] - w[0]) ** 2) / 3 if len(w) == 3 else None
    return {
        "principal": w,
        "directions": v,
        "I": (I1, I2, I3),
        "von_mises": vm,
        "tau_oct": oct_,
        "tau_max": (w[0] - w[-1]) / 2,
    }


def stress_transform(sx, sy, txy, theta) -> tuple:
    c, s = math.cos(2 * theta), math.sin(2 * theta)
    a = (sx + sy) / 2
    b = (sx - sy) / 2
    return a + b * c + txy * s, a - b * c - txy * s, -b * s + txy * c


def mohr_circle(sx, sy, txy) -> dict:
    C = (sx + sy) / 2
    R = math.hypot((sx - sy) / 2, txy)
    return {
        "centre": C,
        "radius": R,
        "s1": C + R,
        "s2": C - R,
        "tau_max": R,
        "theta_p": 0.5 * math.atan2(2 * txy, sx - sy),
    }


def hooke_3d(E, nu, kind="3d"):
    if kind == "plane_stress":
        return E / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    if kind == "plane_strain":
        return E / ((1 + nu) * (1 - 2 * nu)) * np.array([[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, (1 - 2 * nu) / 2]])
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[3:, 3:] = np.eye(3) * mu
    return D


def compatibility_check(ex, ey, gxy, h=1e-3) -> float:
    """Residual of d2ex/dy2 + d2ey/dx2 - d2gxy/dxdy at a few points (functions of x, y)."""
    pts = [(0.3, 0.2), (0.7, -0.4), (1.1, 0.5)]
    r = 0.0
    for x, y in pts:
        d2ex = (ex(x, y + h) - 2 * ex(x, y) + ex(x, y - h)) / h**2
        d2ey = (ey(x + h, y) - 2 * ey(x, y) + ey(x - h, y)) / h**2
        d2g = (gxy(x + h, y + h) - gxy(x + h, y - h) - gxy(x - h, y + h) + gxy(x - h, y - h)) / (4 * h * h)
        r = max(r, abs(d2ex + d2ey - d2g))
    return r


def airy_cantilever(P, L, c, t, x, y) -> dict:
    """Cantilever depth 2c, thickness t, end load P at x = 0 (fixed at x = L). I = 2 t c^3 / 3."""
    I = 2 * t * c**3 / 3
    return {"sx": -P * x * y / I, "sy": 0.0, "txy": -P / (2 * I) * (c * c - y * y)}


def kirsch(S, a, r, theta) -> dict:
    q = a * a / (r * r)
    srr = S / 2 * (1 - q) + S / 2 * (1 - 4 * q + 3 * q * q) * math.cos(2 * theta)
    stt = S / 2 * (1 + q) - S / 2 * (1 + 3 * q * q) * math.cos(2 * theta)
    srt = -S / 2 * (1 + 2 * q - 3 * q * q) * math.sin(2 * theta)
    return {"srr": srr, "stt": stt, "srt": srt}


def lame(a, b, pi, po, r) -> dict:
    A = (pi * a * a - po * b * b) / (b * b - a * a)
    B = (pi - po) * a * a * b * b / (b * b - a * a)
    return {"sr": A - B / r**2, "st": A + B / r**2}


def rotating_disc(rho, omega, nu, b, r, a=0.0) -> dict:
    k = rho * omega**2
    if a == 0:
        return {"sr": (3 + nu) / 8 * k * (b * b - r * r), "st": k / 8 * ((3 + nu) * b * b - (1 + 3 * nu) * r * r)}
    return {
        "sr": (3 + nu) / 8 * k * (b * b + a * a - a * a * b * b / r**2 - r * r),
        "st": (3 + nu) / 8 * k * (b * b + a * a + a * a * b * b / r**2 - (1 + 3 * nu) / (3 + nu) * r * r),
    }


def prandtl_torsion(mask: np.ndarray, h: float, G: float = 1.0, theta: float = 1.0) -> dict:
    """Solve lap(phi) = -2 G theta inside mask, phi = 0 on boundary; T = 2 int phi dA, J = T/(G theta)."""
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve

    idx = -np.ones(mask.shape, int)
    inside = np.argwhere(mask)
    for k, (i, j) in enumerate(inside):
        idx[i, j] = k
    A = lil_matrix((len(inside), len(inside)))
    b = np.full(len(inside), -2 * G * theta * h * h)
    for k, (i, j) in enumerate(inside):
        A[k, k] = -4
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ii, jj = i + di, j + dj
            if 0 <= ii < mask.shape[0] and 0 <= jj < mask.shape[1] and idx[ii, jj] >= 0:
                A[k, idx[ii, jj]] = 1
    phi_v = spsolve(A.tocsr(), b)
    phi = np.zeros(mask.shape)
    phi[mask] = phi_v[idx[mask]]
    T = 2 * phi.sum() * h * h
    gy, gx = np.gradient(phi, h)
    tau = np.hypot(gx, gy)
    return {"J": T / (G * theta), "T": T, "tau_max": float(tau.max()), "phi": phi}


def j_rect_series(a, b, nterms=50):
    """Saint-Venant torsion constant of an a x b rectangle (a >= b)."""
    s = sum(1 / n**5 * math.tanh(n * math.pi * a / (2 * b)) for n in range(1, 2 * nterms, 2))
    return a * b**3 / 3 * (1 - 192 / math.pi**5 * b / a * s)


def boussinesq_sz(P, z, r):
    return 3 * P / (2 * math.pi) * z**3 / (r * r + z * z) ** 2.5


def flamant_sr(Pline, r, theta):
    return -2 * Pline / (math.pi * r) * math.cos(theta)


def test_plate_hole(S=100e6, a=0.01, E=2e11, nu=0.3, noise=2e-7, seed=0) -> dict:
    """Virtual lab: hoop-direction gauges at r = 1.05a..3a on theta = 90 deg; Kt by extrapolation to r = a."""
    rng = np.random.default_rng(seed)
    r = a * np.array([1.05, 1.2, 1.5, 2.0, 3.0])
    eps_t = []
    for ri in r:
        s = kirsch(S, a, ri, math.pi / 2)
        eps_t.append((s["stt"] - nu * s["srr"]) / E + rng.normal(0, noise))
    eps_t = np.array(eps_t)
    # stress from biaxial-gauge pair would be ideal; here assume srr measured too (rosette): reconstruct stt
    srr_m = np.array([kirsch(S, a, ri, math.pi / 2)["srr"] for ri in r])
    stt_m = E * eps_t + nu * srr_m
    coef = np.polyfit(a / r, stt_m, 3)
    Kt = np.polyval(coef, 1.0) / S
    return {"r": r, "readings_microstrain": eps_t * 1e6, "Kt_measured": float(Kt), "Kt_theory": 3.0}


def test_torsion(a=0.04, b=0.02, G=8e10, L=0.5, noise=0.002, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    J = j_rect_series(a, b)
    T = np.linspace(20, 200, 10)
    twist = T * L / (G * J) * (1 + rng.normal(0, noise, len(T)))
    slope = np.polyfit(T, twist, 1)[0]
    return {"torque": T, "twist_rad": twist, "J_measured": float(L / (G * slope)), "J_theory": J}


def verify() -> dict:
    out = {}
    p = principal([[50, 30, 0], [30, -20, 0], [0, 0, 10]])
    m = mohr_circle(50, -20, 30)
    out["principal_ok"] = abs(p["principal"][0] - m["s1"]) < 1e-9
    sx, sy, txy = stress_transform(50, -20, 30, m["theta_p"])
    out["transform_ok"] = abs(sx - m["s1"]) < 1e-9 and abs(txy) < 1e-9
    D = hooke_3d(2e11, 0.3)
    out["bulk"] = float(D[:3, :3].sum() / 9)
    out["compat_res"] = compatibility_check(
        lambda x, y: x * x * y, lambda x, y: x * y * y, lambda x, y: x * x * y + x * y * y * 0 + (2 / 3) * 0 + 0 * x
    )  # not compatible
    out["compat_ok_res"] = compatibility_check(lambda x, y: x * y, lambda x, y: 0 * x, lambda x, y: x * x / 2 + 0 * y)
    ai = airy_cantilever(1000, 1.0, 0.05, 0.01, 1.0, 0.05)
    I = 2 * 0.01 * 0.05**3 / 3
    out["airy_ok"] = abs(ai["sx"] + 1000 * 1.0 * 0.05 / I) < 1e-6
    out["kirsch_Kt"] = kirsch(1.0, 1.0, 1.0, math.pi / 2)["stt"]
    l = lame(0.1, 0.2, 10e6, 0, 0.1)
    out["lame_st_inner"] = l["st"]
    disc = rotating_disc(7850, 300, 0.3, 0.3, 0.0)
    out["disc_centre_equal"] = abs(disc["sr"] - disc["st"]) < 1e-6
    n = 81
    h = 0.02 / (n - 1)
    mask = np.zeros((n + 2, n + 2), bool)
    mask[1:-1, 1:-1] = True
    pt = prandtl_torsion(mask, h, 1.0, 1.0)
    out["J_fd"], out["J_series"] = pt["J"], j_rect_series(0.02 + 2 * h, 0.02 + 2 * h)
    out["boussinesq_axis"] = boussinesq_sz(1.0, 1.0, 0.0)
    tp = test_plate_hole()
    tt = test_torsion()
    out.update(lab_Kt=tp["Kt_measured"], lab_J_ratio=tt["J_measured"] / tt["J_theory"])
    out["pass"] = (
        out["principal_ok"]
        and out["transform_ok"]
        and abs(out["bulk"] - 2e11 / (3 * (1 - 0.6))) / 1e11 < 1e-9
        and out["compat_res"] > 1e-3
        and out["compat_ok_res"] < 1e-6
        and out["airy_ok"]
        and abs(out["kirsch_Kt"] - 3) < 1e-12
        and abs(out["lame_st_inner"] - 10e6 * (0.01 + 0.04) / (0.04 - 0.01)) < 1e-3
        and out["disc_centre_equal"]
        and abs(out["J_fd"] / out["J_series"] - 1) < 0.03
        and abs(out["boussinesq_axis"] - 3 / (2 * math.pi)) < 1e-12
        and abs(out["lab_Kt"] - 3) < 0.15
        and abs(out["lab_J_ratio"] - 1) < 0.01
    )
    return out


# ---------------------------------------------------------------- model upgrades (elasticity)
def _lame_fd(c, n=400):
    """Independent reference: axisymmetric Navier equation u'' + u'/r - u/r^2 = 0 by finite differences,
    plane stress, traction BCs sigma_r(a) = -pi, sigma_r(b) = 0; returns hoop stress at r = a."""
    a, b, p, E, nu = c["a"], c["b"], c["p"], 2e11, 0.3
    r = np.linspace(a, b, n)
    h = r[1] - r[0]
    A = np.zeros((n, n))
    f = np.zeros(n)
    for i in range(1, n - 1):
        A[i, i - 1] = 1 / h**2 - 1 / (2 * h * r[i])
        A[i, i] = -2 / h**2 - 1 / r[i] ** 2
        A[i, i + 1] = 1 / h**2 + 1 / (2 * h * r[i])
    k = E / (1 - nu**2)
    # sigma_r = k (u' + nu u / r), second-order one-sided u'
    A[0, :3] = k * np.array([-3, 4, -1]) / (2 * h)
    A[0, 0] += k * nu / r[0]
    f[0] = -p
    A[-1, -3:] = k * np.array([1, -4, 3]) / (2 * h)
    A[-1, -1] += k * nu / r[-1]
    f[-1] = 0.0
    u = np.linalg.solve(A, f)
    du0 = (-3 * u[0] + 4 * u[1] - u[2]) / (2 * h)
    return k * (u[0] / r[0] + nu * du0)


def _register_upgrades():
    from kernels.engineering.civil.upgrades import Upgrade, register

    register(
        Upgrade(
            "ELAS-U1",
            "Elasticity",
            "torsion constant J of a rectangular section",
            lambda c: c["a"] * c["b"] ** 3 / 3,
            lambda c: c["a"] * c["b"] ** 3 * (1 / 3 - 0.21 * c["b"] / c["a"] * (1 - c["b"] ** 4 / (12 * c["a"] ** 4))),
            lambda c: j_rect_series(c["a"], c["b"]),
            [{"a": 1.0, "b": x} for x in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)],
            "m^4",
            "thin-strip J = a b^3 / 3",
            "Roark end-effect correction",
            "Thin-strip theory ignores the shear-free ends; the correction "
            "recovers the Saint-Venant series within about 1 % over all aspect ratios.",
        )
    )
    register(
        Upgrade(
            "ELAS-U2",
            "Elasticity",
            "peak hoop stress in a pressurised cylinder",
            lambda c: c["p"] * c["a"] / (c["b"] - c["a"]),
            lambda c: lame(c["a"], c["b"], c["p"], 0.0, c["a"])["st"],
            _lame_fd,
            [{"a": 0.1, "b": 0.1 * k, "p": 20e6} for k in (1.05, 1.1, 1.25, 1.5, 2.0, 3.0)],
            "Pa",
            "thin-wall p r / t",
            "Lame thick-cylinder solution",
            "Thin-wall theory under-predicts the bore stress as the "
            "wall thickens; Lame captures the 1/r^2 gradient. Reference: finite-difference solution of the Navier equation.",
        )
    )


_register_upgrades()
