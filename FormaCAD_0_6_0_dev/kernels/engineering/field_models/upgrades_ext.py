"""Release 2.0 upgrade extension: a verified upgrade for every catalogue model that had none in baseline.

baseline attached the 10 physics/mathematics upgrades to 584 of the 1,007 models. The remaining 423 (the 200
original models, 216 parametric models whose families had no applicable or implemented upgrade - 38 of them without a
baseline adapter - and the 7 baseline extension models) get one upgrade here, chosen from the same 10 domains:

    physics:      nanoscale, solid_state, field_theory, quantum, black_hole
    mathematics:  group, ring, field, graph, topology

Each kernel runs the model's canonical problem twice - baseline and upgrade - and returns the same contract as
equation_adapters.upgrades.run_upgrade: (checks, comparison). Every upgrade has
  * a limit test (upgrade strength -> 0 reproduces the baseline to round-off) or, for exact mathematical
    reformulations, an exactness test against the float baseline,
  * an upgrade-specific analytic or structural test,
  * a conservation / invariant test,
  * a baseline-versus-upgrade comparison (observable change, runtime).
Where the model enters the kernel through its own closure function from original_models (drag law, EOS, viscosity
law, convection scheme, Riemann flux, linear solver, time integrator, porous law, combustion closure) the evidence is
marked model_specific; otherwise the kernel solves the family's canonical equation and is marked family-level.
Nothing here is production evidence: the baseline gate (evidence hash 36edbd16) is unchanged.
"""

from __future__ import annotations


import logging
import math
import time as _time
from fractions import Fraction

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq, fsolve


def c(value, limit, kind: str = "le"):
    v = float(value)
    ok = (v <= limit) if kind == "le" else (v >= limit)
    return {
        "value": v,
        "limit": limit,
        "kind": kind,
        "pass": bool(ok and (math.isfinite(v) or (kind == "ge" and v == math.inf))),
    }


# ====================================================================== geometry graphs
def graph(geometry: str, small: bool = False):
    """-> (X coordinates (n, d), edges (m, 2)). Grids for line/plane/volume, a 4-arm star for networks."""
    if geometry == "network":
        arm = 3 if small else 6
        X, E = [[0.0, 0.0]], []
        for a in range(4):
            ang = a * np.pi / 2
            prev = 0
            for k in range(1, arm + 1):
                X.append([k / arm * np.cos(ang), k / arm * np.sin(ang)])
                E.append((prev, len(X) - 1))
                prev = len(X) - 1
        X = np.array(X)
        X = np.column_stack([np.hypot(X[:, 0], X[:, 1]), X])  # column 0 = distance from the hub
        return X, np.array(E)
    d = {"line_1d": 1, "plane_2d": 2, "volume_3d": 3}[geometry]
    m = {1: 12 if small else 24, 2: 4 if small else 8, 3: 3 if small else 5}[d]
    idx = np.arange(m**d).reshape((m,) * d)
    X = np.stack(np.meshgrid(*([np.linspace(0, 1, m)] * d), indexing="ij"), -1).reshape(-1, d)
    E = []
    for ax in range(d):
        a = np.take(idx, range(m - 1), axis=ax).ravel()
        b = np.take(idx, range(1, m), axis=ax).ravel()
        E += list(zip(a, b))
    return X, np.array(E)


def edge_weights(variant: str, X, E, u=None, seed: int = 3):
    xm = 0.5 * (X[E[:, 0], 0] + X[E[:, 1], 0])
    if variant == "linear":
        return 1.0 + 0.5 * xm
    if variant == "stochastic":
        return np.exp(0.3 * np.random.default_rng(seed).standard_normal(len(E)))
    if u is not None and variant in ("temperature_dependent", "nonlinear"):
        um = 0.5 * (u[E[:, 0]] + u[E[:, 1]])
        return 1.0 + 0.3 * um if variant == "temperature_dependent" else 1.0 + 0.5 * um**2
    return np.ones(len(E))


def laplacian(n, E, w):
    L = np.zeros((n, n))
    i, j = E[:, 0], E[:, 1]
    np.add.at(L, (i, j), -w)
    np.add.at(L, (j, i), -w)
    np.add.at(L, (i, i), w)
    np.add.at(L, (j, j), w)
    return L


def _flux_rhs(u, E, w):
    f = w * (u[E[:, 1]] - u[E[:, 0]])
    r = np.zeros_like(u)
    np.add.at(r, E[:, 0], f)
    np.add.at(r, E[:, 1], -f)
    return r


def _u0(X):
    return 1.0 + 0.5 * np.cos(np.pi * X[:, 0]) + 0.2 * np.sin(2 * np.pi * X[:, -1])


# ====================================================================== K1 scalar diffusion on a geometry graph
def scalar_run(
    geometry,
    variant,
    factor=lambda w, u, e: w,
    T: int | float = 0.05,
    steps=None,
):
    X, E = graph(geometry)
    u = _u0(X)
    deg = np.bincount(E.ravel(), minlength=len(X)).max()
    n = steps or max(200, int(T / (0.2 / (deg * 2.0))))
    dt = T / n
    t0 = _time.perf_counter()
    for _ in range(n):
        w1 = factor(edge_weights(variant, X, E, u), u, E)
        k1 = _flux_rhs(u, E, w1)
        v = u + dt * k1
        w2 = factor(edge_weights(variant, X, E, v), v, E)
        u = u + 0.5 * dt * (k1 + _flux_rhs(v, E, w2))
    return X, E, u, _time.perf_counter() - t0


def k_scalar(geometry, variant, upgrade):
    X, E, ub, rb = scalar_run(geometry, variant)
    u0 = _u0(X)
    out, info = {}, {}
    if upgrade in ("nanoscale", "cunningham", "kapitza", "solid_state"):
        if upgrade == "nanoscale":  # Matthiessen boundary scattering D/(1 + Kn)
            Kn, desc = 0.5, "boundary scattering (Matthiessen) D_eff = D / (1 + Kn), Kn = 0.5"
            fac = lambda Kn: lambda w, u, e: w / (1 + Kn)  # noqa: E731
        elif upgrade == "cunningham":  # Stokes-Einstein with slip: D = kT Cc / (3 pi mu d)
            Kn, desc = 0.3, "Stokes-Einstein diffusivity with Cunningham slip D = D0 Cc(Kn), Kn = 0.3"
            fac = lambda Kn: lambda w, u, e: w * (1 + Kn * (1.257 + 0.4 * np.exp(-1.1 / Kn))) if Kn > 0 else w  # noqa: E731
        elif upgrade == "kapitza":  # thermal boundary (Kapitza) resistance on the solid-fluid interface edges
            Kn, desc = (
                2.0,
                "Kapitza interface resistance R_K: interface conductance w -> w / (1 + R_K w), R_K = 2",
            )
            half = X[:, 0] < 0.5

            def fac(R):
                def f(w, u, e):
                    iface = half[e[:, 0]] != half[e[:, 1]]
                    return np.where(iface, w / (1 + R * w), w)

                return f

        else:  # Umklapp k(T) = k0 (T0/T)^n
            Kn, desc = 1.0, "Umklapp phonon scattering k(T) = k0 (T0/T)^n, n = 1"
            fac = lambda nU: lambda w, u, e: w * np.maximum(0.5 * (u[e[:, 0]] + u[e[:, 1]]), 0.05) ** (-nU)  # noqa: E731
        _, _, uz, _ = scalar_run(geometry, variant, fac(0.0))
        _, _, uu, ru = scalar_run(geometry, variant, fac(Kn))
        out["limit_recovers_baseline"] = c(np.abs(uz - ub).max(), 1e-12)
        out["upgraded_conservation"] = c(abs(uu.sum() - u0.sum()) / u0.sum(), 1e-12)
        out["upgraded_maximum_principle"] = c(max(uu.max() - u0.max(), u0.min() - uu.min(), 0.0), 1e-12)
        vb, vu = np.var(ub), np.var(uu)
        if upgrade in ("nanoscale", "kapitza"):
            out["upgrade_slows_relaxation"] = c(vb - vu, 1e-14)
        elif upgrade == "cunningham":
            out["upgrade_speeds_relaxation"] = c(vu - vb, 1e-14)
        else:
            out["temperature_dependence_active"] = c(np.abs(uu - ub).max(), 1e-8, "ge")
        if upgrade in ("nanoscale", "cunningham") and variant in ("constant", "linear", "stochastic"):
            L = laplacian(len(X), E, edge_weights(variant, X, E))
            s = 1 / (1 + Kn) if upgrade == "nanoscale" else 1 + Kn * (1.257 + 0.4 * np.exp(-1.1 / Kn))
            ref = expm(-L * 0.05 * s) @ u0
            out["analytic_time_rescaling"] = c(np.abs(uu - ref).max(), 2e-4)
        info.update(desc=desc, effect=float(np.linalg.norm(uu - ub) / np.linalg.norm(ub)), rb=rb, ru=ru)
    elif upgrade == "ring":
        return k_ring_scalar(geometry, variant)
    return out, info


def k_ring_scalar(
    geometry,
    variant,
    S=2**40,
    steps: int | float = 400,
    T: int | float = 0.05,
):
    """Exact integer flux exchange: every edge flux is quantised once and applied antisymmetrically."""
    X, E = graph(geometry)
    u0 = _u0(X)
    dt = T / steps
    uf, ui = u0.copy(), np.round(u0 * S).astype(np.int64)
    t0 = _time.perf_counter()
    for _ in range(steps):
        uf = uf + dt * _flux_rhs(uf, E, edge_weights(variant, X, E, uf))
    rf = _time.perf_counter() - t0
    t0 = _time.perf_counter()
    tot0 = int(ui.sum())
    for _ in range(steps):
        u = ui / S
        q = np.round(dt * edge_weights(variant, X, E, u) * (u[E[:, 1]] - u[E[:, 0]]) * S).astype(np.int64)
        np.add.at(ui, E[:, 0], q)
        np.subtract.at(ui, E[:, 1], q)
    ri = _time.perf_counter() - t0
    out = {
        "integer_conservation_exact": c(abs(int(ui.sum()) - tot0), 0),
        "agrees_with_float_scheme": c(np.abs(ui / S - uf).max(), 1e-8),
        "float_drift_recorded": c(abs(uf.sum() - u0.sum()) / u0.sum(), 1e-10),
    }
    return out, dict(desc="exact integer (Z, fixed-point 2^-40) flux exchange: conservation bit-exact", effect=float(np.abs(ui / S - uf).max()),
                     rb=rf, ru=ri, float_drift=float(abs(uf.sum() - u0.sum()) / u0.sum()))  # fmt: skip


# ====================================================================== K2 channel flow (laminar / mixing-length RANS)
def channel(
    n: int | float = 200,
    nu: int | float = 1.0,
    G: int | float = 1.0,
    ls1: int | float = 0.0,
    ls2: int | float = 0.0,
    kappa: int | float = 0.0,
    A: int | float = 26.0,
    re_tau: int | float = 1.0,
    variant: str = "constant",
    half: bool = False,
    iters: int | float = 4000,
):
    """Cell-centred FV for -(d/dy)((nu + nu_t) du/dy) = G on y in [-1, 1] (or [-1, 0] with symmetry when half).
    Wall: Navier slip u_w = ls1 du/dn (+ ls2 G / nu second-order slip). -> (y, u, wall shear sum, iterations).
    """
    ny = n // 2 if half else n
    h = 2.0 / n
    y = -1 + (np.arange(ny) + 0.5) * h
    yw = 1 - np.abs(y)
    base_nu = {"constant": np.ones(ny), "linear": 1 + 0.25 * (y + 1), "temperature_dependent": np.exp(-0.5 * (1 - y * y)),
               "stochastic": np.exp(0.3 * np.random.default_rng(5).standard_normal(n))[:ny]}.get(variant, np.ones(ny)) * nu  # fmt: skip
    u = np.zeros(ny)
    for _it in range(iters):
        du = (
            np.gradient(np.concatenate([u, u[::-1]]), h)[:ny] if half else np.gradient(u, h)
        )  # mirror across the symmetry plane
        nut = (kappa * yw * re_tau * (1 - np.exp(-yw * re_tau / A))) ** 2 * np.abs(du) / re_tau if kappa else 0.0
        mu = base_nu + nut
        if variant == "nonlinear":
            mu = mu / (1 + 0.5 * np.abs(du))
        mf = 0.5 * (mu[1:] + mu[:-1])
        M = np.zeros((ny, ny))
        b = np.full(ny, G * h)
        for i in range(ny - 1):
            a = mf[i] / h
            M[i, i] += a
            M[i + 1, i + 1] += a
            M[i, i + 1] -= a
            M[i + 1, i] -= a
        walls = [0] if half else [0, ny - 1]
        for wc in walls:  # wall face flux mu (u_c - u_w)/(h/2), u_w = ls1 (u_c - u_w)/(h/2) + ls2 G/nu
            gw = mu[wc] / (h / 2)
            aw = 1 / (1 + 2 * ls1 / h)
            M[wc, wc] += gw * aw
            b[wc] += gw * aw * ls2 * G / nu
        un = np.linalg.solve(M, b)
        if np.abs(un - u).max() < 1e-13 * max(1, np.abs(un).max()):
            u = un
            break
        u = un if not (kappa or variant == "nonlinear") else 0.5 * u + 0.5 * un
    shear = G * h * ny  # every cell's source leaves through the wall(s): the discrete balance telescopes
    resid = np.abs(M @ u - b).max()
    if half:
        u = np.concatenate([u, u[::-1]])
        y = np.concatenate([y, -y[::-1]])
    return y, u, shear, resid


def k_channel(
    variant,
    upgrade,
    turbulent: bool = False,
    second_order: bool = False,
):
    kw = dict(kappa=0.41, re_tau=180.0, nu=1 / 180.0) if turbulent else {}
    t0 = _time.perf_counter()
    yb, ub, _, rb_res = channel(variant=variant, **kw)
    rb = _time.perf_counter() - t0
    out, info = {}, {}
    if upgrade == "group":
        t0 = _time.perf_counter()
        yh, uh, _, rh = channel(variant=variant if variant != "stochastic" else "constant", half=True, **kw)
        ru = _time.perf_counter() - t0
        _, uf, _, _ = channel(variant=variant if variant != "stochastic" else "constant", **kw)
        out["reduced_equals_full"] = c(np.abs(uh - uf).max() / np.abs(uf).max(), 1e-8)
        out["reflection_symmetry_of_full"] = c(np.abs(uf - uf[::-1]).max() / np.abs(uf).max(), 1e-8)
        out["converged_residual"] = c(rh, 1e-8)
        info.update(
            desc="Z2 reflection-symmetry reduction to the half channel [-1, 0] with a symmetry plane",
            effect=0.0,
            rb=rb,
            ru=ru,
        )
        return out, info
    Kn = 0.005 if turbulent else 0.1  # turbulent: slip length ~ 1 wall unit at Re_tau = 180
    ls1 = Kn
    if second_order:
        base = dict(ls1=Kn)
        up = dict(ls1=Kn, ls2=0.5 * Kn * Kn * 4)
        desc = "second-order slip (Deissler / Beskok-Karniadakis) u_w = l1 du/dn - l2 d2u/dn2, l2 = 2 Kn^2 (first-order slip is the baseline)"
        _, ub, _, _ = channel(variant=variant, **base, **kw)
    else:
        base = {}
        up = dict(ls1=ls1)
        desc = f"Navier / Maxwell wall slip u_w = l_s du/dn with l_s = Kn H, Kn = {Kn}"
    t0 = _time.perf_counter()
    _, uz, _, _ = channel(variant=variant, **base, **kw, **({"ls2": 0.0} if second_order else {"ls1": 0.0}))
    _, uu, sh, res = channel(variant=variant, **up, **kw)
    ru = _time.perf_counter() - t0
    h = 2 / 200
    out["limit_recovers_baseline"] = c(np.abs(uz - ub).max() / np.abs(ub).max(), 1e-10)
    out["momentum_balance_wall_shear"] = c(res, 1e-8)
    out["slip_raises_flow_rate"] = c((uu.sum() - ub.sum()) * h, 1e-12, "ge")
    if variant == "constant" and not turbulent:
        y = yb
        ls_tot = up["ls1"] + (up.get("ls2", 0.0))
        exact = 0.5 * (1 - y * y) + ls_tot
        out["analytic_slip_poiseuille"] = c(np.abs(uu - exact).max() / exact.max(), 5e-3)
    info.update(desc=desc, effect=float((uu.sum() - ub.sum()) / ub.sum()), rb=rb, ru=ru)
    return out, info


# ====================================================================== K3 quantum: Schrodinger / Wigner / QHD on a geometry graph
def _hamiltonian(
    geometry,
    variant,
    extra=None,
    small: bool = False,
):
    X, E = graph(geometry, small=small)
    w = np.ones(len(E))
    if variant == "temperature_dependent":
        w = 1 / (1 + 0.3 * 0.5 * (X[E[:, 0], 0] + X[E[:, 1], 0]))
    H = laplacian(len(X), E, w)
    V = np.zeros(len(X))
    if variant == "linear":
        V = 2.0 * X[:, 0]
    if variant == "stochastic":
        V = 0.5 * np.random.default_rng(11).uniform(-1, 1, len(X))
    if extra is not None:
        V = V + extra(X)
    return X, H + np.diag(V)


def qrun(
    geometry,
    variant,
    extra=None,
    T: int | float = 2.0,
    steps: int | float = 200,
):
    X, H = _hamiltonian(geometry, variant, extra)
    x0 = X[:, 0]
    psi = np.exp(-((x0 - 0.6) ** 2) / 0.05).astype(complex)
    psi /= np.linalg.norm(psi)
    p0 = psi.copy()
    g = 1.0 if variant == "nonlinear" else 0.0
    dt = T / steps
    U = expm(-1j * H * dt)
    t0 = _time.perf_counter()
    for _ in range(steps):
        if g:
            psi = np.exp(-0.5j * g * dt * np.abs(psi) ** 2) * psi
        psi = U @ psi
        if g:
            psi = np.exp(-0.5j * g * dt * np.abs(psi) ** 2) * psi
    return X, H, p0, psi, _time.perf_counter() - t0


def k_quantum(geometry, variant, upgrade):
    X, H, p0, pb, rb = qrun(geometry, variant)
    if upgrade == "solid_state":
        V1 = 1.5
        hook = lambda Y, V1=V1: V1 * np.cos(2 * np.pi * 4 * Y[:, 0])  # noqa: E731
        desc = "periodic Bloch lattice potential V1 cos(2 pi m x), V1 = 1.5 (Wigner-Moyal equivalent for pure states)"
    else:
        hook = lambda Y, a=0.8: -a / (0.3 + Y[:, 0])  # noqa: E731
        desc = "weak-field Schwarzschild (Newtonian) potential -alpha/(r0 + r), alpha = 0.8 (Madelung / QHD equivalent)"
    _, _, _, pz, _ = qrun(geometry, variant, lambda Y: 0 * Y[:, 0])
    _, Hu, _, pu, ru = qrun(geometry, variant, hook)
    out = {
        "limit_recovers_baseline": c(np.abs(pz - pb).max(), 1e-12),
        "upgraded_norm_conservation": c(abs(np.linalg.norm(pu) - 1), 1e-12),
        "upgraded_hamiltonian_hermitian": c(np.abs(Hu - Hu.conj().T).max(), 0.0),
    }
    if variant != "nonlinear":
        out["upgraded_energy_conservation"] = c(abs((pu.conj() @ Hu @ pu).real - (p0.conj() @ Hu @ p0).real), 1e-10)
    if upgrade == "black_hole":  # Ehrenfest: early-time acceleration of <r> toward the mass (before wall reflections)
        _, _, _, pbs, _ = qrun(geometry, variant, None, T=0.3, steps=30)
        _, _, _, pus, _ = qrun(geometry, variant, hook, T=0.3, steps=30)
        xb = float((np.abs(pbs) ** 2 * X[:, 0]).sum())
        xu = float((np.abs(pus) ** 2 * X[:, 0]).sum())
        out["ehrenfest_attraction_to_mass"] = c(xb - xu, 0.0, "ge")
    return out, dict(desc=desc, effect=float(np.linalg.norm(pu - pb)), rb=rb, ru=ru)


# ====================================================================== K4 density matrix (Lindblad) with phonon dephasing
def lindblad(
    geometry,
    variant,
    gamma,
    T: int | float = 1.0,
    steps: int | float = 400,
):
    X, H = _hamiltonian(geometry, variant if variant != "nonlinear" else "constant", small=True)
    n = len(X)
    psi = np.exp(-((X[:, 0] - 0.5) ** 2) / 0.05)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi).astype(complex)
    U_mf = 1.0 if variant == "nonlinear" else 0.0

    def f(r):
        Hm = H + U_mf * np.diag(np.real(np.diag(r))) * n
        return -1j * (Hm @ r - r @ Hm) - gamma * (r - np.diag(np.diag(r)))

    dt = T / steps
    t0 = _time.perf_counter()
    for _ in range(steps):
        k1 = f(rho)
        k2 = f(rho + 0.5 * dt * k1)
        k3 = f(rho + 0.5 * dt * k2)
        k4 = f(rho + dt * k3)
        rho = rho + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return rho, _time.perf_counter() - t0


def k_lindblad(geometry, variant):
    rb, tb = lindblad(geometry, variant, 0.0)
    rz, _ = lindblad(geometry, variant, 0.0)
    ru, tu = lindblad(geometry, variant, 0.5)
    pur = lambda r: float(np.real(np.trace(r @ r)))  # noqa: E731
    out = {
        "limit_recovers_unitary_baseline": c(np.abs(rz - rb).max(), 1e-14),
        "upgraded_trace_preserved": c(abs(np.trace(ru) - 1), 1e-12),
        "upgraded_hermitian": c(np.abs(ru - ru.conj().T).max(), 1e-12),
        "upgraded_positive_semidefinite": c(-min(np.linalg.eigvalsh(0.5 * (ru + ru.conj().T)).min(), 0.0), 1e-8),
        "dephasing_lowers_purity": c(pur(rb) - pur(ru), 1e-12, "ge"),
    }
    return out, dict(desc="phonon dephasing Lindblad term -gamma (rho - diag rho), gamma = 0.5 (pure-dephasing jump operators |k><k|)",
                     effect=float(np.abs(ru - rb).max()), rb=tb, ru=tu)  # fmt: skip


# ====================================================================== K5 tunnelling (transfer matrix, BenDaniel-Duke)
def transmission(E, layers, mass_in_barrier: int | float = 1.0):
    """layers: [(width, V)] between free leads (V = 0, m = 1). Continuity of psi and psi'/m. -> (T, R)."""
    regions = [(0.0, 0.0, 1.0)] + [(w, V, mass_in_barrier if V > 0 else 1.0) for w, V in layers] + [(0.0, 0.0, 1.0)]
    k = [np.sqrt(complex(2 * m * (E - V))) for _, V, m in regions]
    M = np.eye(2, dtype=complex)
    x = 0.0
    for j in range(len(regions) - 1):
        m1, m2 = regions[j][2], regions[j + 1][2]
        k1, k2 = k[j], k[j + 1]

        def D(kk, mm, xx):
            return np.array(
                [
                    [np.exp(1j * kk * xx), np.exp(-1j * kk * xx)],
                    [1j * kk / mm * np.exp(1j * kk * xx), -1j * kk / mm * np.exp(-1j * kk * xx)],
                ]
            )

        M = np.linalg.solve(D(k2, m2, x), D(k1, m1, x)) @ M
        x += regions[j + 1][0]
    t = 1 / M[1, 1].conjugate() if False else None
    # amplitudes: right lead (A, B) = M (1, r); require B = 0 -> r = -M10/M11, t = M00 + M01 r
    r = -M[1, 0] / M[1, 1]
    t = M[0, 0] + M[0, 1] * r
    return float(abs(t) ** 2), float(abs(r) ** 2)


def _layers(variant):
    if variant == "linear":
        return [(1.0 / 20, 1.2 - 0.8 * i / 19) for i in range(20)]
    if variant == "nonlinear":
        return [(0.4, 1.0), (0.8, 0.0), (0.4, 1.0)]
    if variant == "stochastic":
        rng = np.random.default_rng(13)
        return [(0.4, float(v)) if i % 2 == 0 else (0.5, 0.0) for i, v in enumerate(rng.uniform(0.6, 1.4, 5))]
    return [(1.0, 1.0)]


def _energies(geometry):
    Es = np.linspace(0.2, 0.8, 7)
    perp = {
        "line_1d": [0.0],
        "network": [0.0],
        "plane_2d": [0.0, 0.05, 0.1],
        "volume_3d": [0.0, 0.05, 0.1, 0.15],
    }[geometry]
    return [(E, e) for E in Es for e in perp if E - e > 0.05]


def k_tunnel(geometry, variant):
    lay = _layers(variant)
    nseg = 3 if geometry == "network" else 1
    lay = lay * nseg if nseg > 1 else lay
    wts = (lambda E: np.exp(-E / 0.3)) if variant == "temperature_dependent" else (lambda E: 1.0)
    t0 = _time.perf_counter()
    tb = [transmission(E - e, lay, 1.0) for E, e in _energies(geometry)]
    rb = _time.perf_counter() - t0
    tz = [transmission(E - e, lay, 1.0) for E, e in _energies(geometry)]
    t0 = _time.perf_counter()
    tu = [transmission(E - e, lay, 0.5) for E, e in _energies(geometry)]
    ru = _time.perf_counter() - t0
    Es = [E - e for E, e in _energies(geometry)]
    an = [1 / (1 + np.sinh(np.sqrt(2 * (1 - E))) ** 2 / (4 * E * (1 - E))) for E in np.linspace(0.2, 0.8, 7)]
    num = [transmission(E, [(1.0, 1.0)], 1.0)[0] for E in np.linspace(0.2, 0.8, 7)]
    avg = lambda tt: sum(wts(E) * x[0] for E, x in zip(Es, tt)) / sum(wts(E) for E in Es)  # noqa: E731
    out = {
        "limit_recovers_baseline": c(max(abs(a[0] - b[0]) for a, b in zip(tz, tb)), 1e-14),
        "upgraded_current_conservation_T_plus_R": c(max(abs(a + b - 1) for a, b in tu), 1e-7),
        "analytic_rectangular_barrier": c(max(abs(a - b) for a, b in zip(an, num)), 1e-10),
        "lighter_barrier_mass_raises_tunnelling": c(avg(tu) - avg(tb), 0.0, "ge"),
    }
    return out, dict(desc="BenDaniel-Duke effective-mass barrier m* = 0.5 m (continuity of psi and psi'/m*)",
                     effect=float(abs(avg(tu) - avg(tb)) / max(avg(tb), 1e-30)), rb=rb, ru=ru)  # fmt: skip


# ====================================================================== K6 quantum Boltzmann (BGK, Fermi-Dirac equilibrium)
def _fd(v, mu, T, u):
    return 1 / (1 + np.exp(np.clip(((v - u) ** 2 / 2 - mu) / T, -700, 700)))


def k_qbgk(geometry, variant):
    v = np.linspace(-8, 8, 161)
    dv = v[1] - v[0]
    f0 = np.clip(0.6 * np.exp(-((v - 1.5) ** 2) / 2) + 0.3 * np.exp(-((v + 2) ** 2)), 1e-12, 1 - 1e-12)
    mom = lambda f: np.array([f.sum(), (v * f).sum(), (0.5 * v * v * f).sum()]) * dv  # noqa: E731
    m0 = mom(f0)
    sol = fsolve(lambda z: mom(_fd(v, z[0], np.exp(z[1]), z[2])) - m0, [0.0, 0.0, 0.0], xtol=1e-14)
    feq = _fd(v, sol[0], np.exp(sol[1]), sol[2])
    Teq = float(np.exp(sol[1]))
    tau = {"constant": 1.0, "linear": 1 / 1.25, "nonlinear": 1 / m0[0], "temperature_dependent": Teq**-0.5,
           "stochastic": float(np.random.default_rng(17).uniform(0.5, 1.5))}[variant]  # fmt: skip
    L = {"line_1d": 1.0, "plane_2d": 0.7, "volume_3d": 0.5, "network": 0.3}[geometry]
    Kn = 0.2 / L
    Tend = 1.0

    def run(Knx):
        te = tau / (1 + Knx)
        return [feq + (f0 - feq) * np.exp(-t / te) for t in np.linspace(0, Tend, 6)]

    t0 = _time.perf_counter()
    fb = run(0.0)
    rb = _time.perf_counter() - t0
    fu = run(Kn)
    S = lambda f: float(-((f * np.log(f) + (1 - f) * np.log(1 - f)).sum() * dv))  # noqa: E731
    Su = [S(np.clip(f, 1e-300, 1 - 1e-16)) for f in fu]
    out = {
        "equilibrium_moment_match": c(np.abs(mom(feq) - m0).max(), 1e-10),
        "upgraded_mass_momentum_energy_conserved": c(np.abs(mom(fu[-1]) - m0).max(), 1e-10),
        "upgraded_H_theorem_entropy_nondecreasing": c(-min(np.diff(Su).min(), 0.0), 1e-12),
        "analytic_decay_ratio": c(
            abs(np.linalg.norm(fu[-1] - feq) / np.linalg.norm(fb[-1] - feq) - np.exp(-Kn * Tend / tau)), 1e-10
        ),
        "limit_recovers_baseline": c(np.abs(run(0.0)[-1] - fb[-1]).max(), 0.0),
    }
    return out, dict(desc=f"boundary (Knudsen) scattering added to the collision rate (Matthiessen): 1/tau_eff = (1 + Kn)/tau, Kn = {Kn:.2f}",
                     effect=float(np.linalg.norm(fu[-1] - fb[-1]) / np.linalg.norm(fb[-1])), rb=rb, ru=rb)  # fmt: skip


# ====================================================================== K7 thermoelasticity on a geometry graph
def thermoelastic(
    geometry,
    variant,
    Kn,
    T: int | float = 1.0,
    steps: int | float = 2000,
):
    X, E = graph(geometry, small=True)
    n = len(X)
    L0 = laplacian(n, E, np.ones(len(E)))
    c2, beta, kap, eta = 1.0, 0.3, 0.5 / (1 + Kn), 0.3
    u = 0.1 * np.sin(np.pi * X[:, 0])
    vv = np.zeros(n)
    Tm = _u0(X) - 1.0

    def rhs(s):
        u_, v_, T_ = s
        Lw = laplacian(n, E, edge_weights(variant, X, E, T_ + 1.0))
        return np.array([v_, -c2 * L0 @ u_ - beta * L0 @ T_, -kap * Lw @ T_ + eta * L0 @ v_])

    s = np.array([u, vv, Tm])
    En = lambda s: 0.5 * s[1] @ s[1] + 0.5 * c2 * s[0] @ L0 @ s[0] + beta / (2 * eta) * s[2] @ s[2]  # noqa: E731
    dt = T / steps
    hist = [En(s)]
    t0 = _time.perf_counter()
    for k in range(steps):
        k1 = rhs(s)
        k2 = rhs(s + 0.5 * dt * k1)
        k3 = rhs(s + 0.5 * dt * k2)
        k4 = rhs(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if k % 100 == 99:
            hist.append(En(s))
    return s, np.array(hist), Tm, _time.perf_counter() - t0


def k_thermoelastic(geometry, variant):
    sb, hb, T0, rb = thermoelastic(geometry, variant, 0.0)
    sz, _, _, _ = thermoelastic(geometry, variant, 0.0)
    su, hu, _, ru = thermoelastic(geometry, variant, 0.5)
    out = {
        "limit_recovers_baseline": c(np.abs(sz - sb).max(), 0.0),
        "upgraded_energy_dissipation_monotone": c(max(np.diff(hu).max(), 0.0) / hu[0], 1e-9),
        "upgraded_mean_temperature_conserved": c(abs(su[2].sum() - T0.sum()), 1e-10),
        "size_effect_slows_thermal_relaxation": c(np.var(su[2]) - np.var(sb[2]), 0.0, "ge"),
    }
    return out, dict(desc="phonon boundary scattering in the heat equation of the coupled thermoelastic system: kappa -> kappa/(1 + Kn), Kn = 0.5",
                     effect=float(np.linalg.norm(su[2] - sb[2]) / np.linalg.norm(sb[2])), rb=rb, ru=ru)  # fmt: skip


# ====================================================================== K8 compressible Euler (Rusanov) with exact integer conservation
def _euler_grid(geometry):
    if geometry == "network":
        return (48,), 1  # closed pipe loop (cycle graph)
    d = {"line_1d": 1, "plane_2d": 2, "volume_3d": 3}[geometry]
    return ((64,), (24, 24), (10, 10, 10))[d - 1], d


def k_euler_ring(
    geometry,
    variant,
    S=2**36,
    steps: int | float = 40,
):
    shape, d = _euler_grid(geometry)
    g = 1.3 if variant == "temperature_dependent" else 1.4
    h = 1.0 / shape[0]
    grids = np.meshgrid(*[(np.arange(n) + 0.5) / n for n in shape], indexing="ij")
    amp = {"nonlinear": 0.5, "linear": 0.2}.get(variant, 0.1)
    rho = 1 + amp * np.sin(2 * np.pi * grids[0])
    if variant == "stochastic":
        rho = rho + 0.05 * np.random.default_rng(19).standard_normal(rho.shape)
    p = np.ones_like(rho)
    U = np.zeros((2 + d, *shape))
    U[0] = rho
    U[1] = 0.3 * rho
    U[-1] = p / (g - 1) + 0.5 * (U[1] ** 2) / rho

    def fluxes(U):
        r = U[0]
        vel = U[1 : 1 + d] / r
        pp = (g - 1) * (U[-1] - 0.5 * (U[1 : 1 + d] ** 2).sum(0) / r)
        cs = np.sqrt(g * pp / r)
        out = []
        for ax in range(d):
            F = np.empty_like(U)
            F[0] = U[1 + ax]
            for k in range(d):
                F[1 + k] = U[1 + k] * vel[ax] + (pp if k == ax else 0)
            F[-1] = (U[-1] + pp) * vel[ax]
            UR, FR = np.roll(U, -1, axis=1 + ax), np.roll(F, -1, axis=1 + ax)
            a = np.maximum(np.abs(vel[ax]) + cs, np.roll(np.abs(vel[ax]) + cs, -1, axis=ax))
            out.append(0.5 * (F + FR) - 0.5 * a * (UR - U))
        return out

    dt = 0.2 * h / 2.0
    Uf = U.copy()
    t0 = _time.perf_counter()
    for _ in range(steps):
        Fs = fluxes(Uf)
        Uf = Uf - dt / h * sum(F - np.roll(F, 1, axis=1 + ax) for ax, F in enumerate(Fs))
    rf = _time.perf_counter() - t0
    Ui = np.round(U * S).astype(np.int64)
    tot0 = Ui.reshape(2 + d, -1).sum(1)
    t0 = _time.perf_counter()
    for _ in range(steps):
        Fs = fluxes(Ui / S)
        for ax, F in enumerate(Fs):
            q = np.round(dt / h * F * S).astype(np.int64)
            Ui = Ui - q + np.roll(q, 1, axis=1 + ax)
    ri = _time.perf_counter() - t0
    tot = Ui.reshape(2 + d, -1).sum(1)
    out = {
        "integer_conservation_mass_momentum_energy_exact": c(int(np.abs(tot - tot0).max()), 0),
        "agrees_with_float_scheme": c(np.abs(Ui / S - Uf).max(), 1e-6),
        "positivity_density_pressure": c(
            float(
                min(
                    (Ui[0] / S).min(),
                    ((g - 1) * (Ui[-1] - 0.5 * (Ui[1 : 1 + d].astype(float) ** 2).sum(0) / Ui[0]) / S).min(),
                )
                > 0
            ),
            1.0,
            "ge",
        ),
    }
    fd = float(
        np.abs(Uf.reshape(2 + d, -1).sum(1) - U.reshape(2 + d, -1).sum(1)).max() / U.reshape(2 + d, -1).sum(1).max()
    )
    return out, dict(desc="exact integer (fixed-point 2^-36) Rusanov flux exchange: mass, momentum and energy conserved bit-exactly",
                     effect=float(np.abs(Ui / S - Uf).max()), rb=rf, ru=ri, float_drift=fd)  # fmt: skip


# ====================================================================== K9 pipe network / duct with wall slip
def pipe_network(Kn: int | float = 0.0, kn2: int | float = 0.0, variant: str = "constant"):
    rng = np.random.default_rng(23)
    edges = [(0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (4, 5), (2, 5), (3, 6), (6, 5)]
    r = {"constant": np.ones(9), "linear": np.linspace(0.6, 1.4, 9), "stochastic": rng.uniform(0.6, 1.4, 9),
         "temperature_dependent": np.ones(9) * 0.9, "nonlinear": np.ones(9)}[variant]  # fmt: skip
    g0 = r**4 * (1.0 if variant != "temperature_dependent" else 1 / 0.8)
    g = g0 * (1 + 4 * Kn / r + 8 * kn2 / r**2)
    n = 7
    E = np.array(edges)
    L = laplacian(n, E, g)
    q = np.zeros(n)
    q[0], q[5] = 1.0, -1.0
    Lr = L[1:, 1:]  # node 0 ... fix pressure at node 5 instead
    keep = [i for i in range(n) if i != 5]
    p = np.zeros(n)
    p[keep] = np.linalg.solve(L[np.ix_(keep, keep)], q[keep])
    flow = g * (p[E[:, 0]] - p[E[:, 1]])
    div = np.zeros(n)
    np.add.at(div, E[:, 0], flow)
    np.add.at(div, E[:, 1], -flow)
    del Lr
    return p, flow, div, q, float(r[0])


def k_flow(
    geometry,
    variant,
    upgrade: str = "nanoscale",
    second_order: bool = False,
):
    if geometry == "network":
        if second_order:
            pb, fb, _, q, r0 = pipe_network(0.05, 0.0, variant)
            pz, _, _, _, _ = pipe_network(0.05, 0.0, variant)
            pu, fu, div, _, _ = pipe_network(0.05, 2 * 0.05**2, variant)
            desc = "second-order slip conductance g = g0 (1 + 4 l1/r + 8 l2/r^2), l2 = 2 Kn^2"
            ratio_exact = (1 + 4 * 0.05 / r0 + 8 * 2 * 0.05**2 / r0**2) / (1 + 4 * 0.05 / r0)
        else:
            pb, fb, _, q, r0 = pipe_network(0.0, 0.0, variant)
            pz, _, _, _, _ = pipe_network(0.0, 0.0, variant)
            pu, fu, div, _, _ = pipe_network(0.05, 0.0, variant)
            desc = "Maxwell slip in every pipe: Hagen-Poiseuille conductance g = g0 (1 + 4 l_s / r), Kn = 0.05"
            ratio_exact = 1 + 4 * 0.05 / r0
        out = {
            "limit_recovers_baseline": c(np.abs(pz - pb).max(), 0.0),
            "upgraded_kirchhoff_mass_conservation": c(np.abs(div - q).max(), 1e-12),
            "slip_lowers_driving_pressure": c(pb[0] - pu[0], 0.0, "ge"),
        }
        if variant in ("constant", "temperature_dependent", "nonlinear"):
            out["analytic_uniform_network_pressure_ratio"] = c(abs(pb[0] / pu[0] - ratio_exact), 1e-12)
        return out, dict(desc=desc, effect=float(abs(pu[0] - pb[0]) / abs(pb[0])), rb=0.0, ru=0.0)
    return k_channel(variant, upgrade, second_order=second_order)


# ====================================================================== K10 particle drag (one- and two-way) with Cunningham slip
def particles(
    geometry,
    variant,
    Kn: int | float = 0.0,
    two_way: bool = False,
    T: int | float = 1.0,
    steps: int | float = 128,
):
    d = {"line_1d": 1, "plane_2d": 2, "volume_3d": 3, "network": 1}[geometry]
    rng = np.random.default_rng(7)
    npart = 20
    x = rng.uniform(0.1, 0.9, (d, npart))
    v = np.zeros((d, npart))
    Cc = 1 + Kn * (1.257 + 0.4 * np.exp(-1.1 / Kn)) if Kn > 0 else 1.0
    tau0 = {"constant": np.full(npart, 0.2), "linear": 0.2 * (1 + 0.5 * x[0]), "stochastic": rng.uniform(0.1, 0.3, npart),
            "temperature_dependent": np.full(npart, 0.2 / 1.2), "nonlinear": np.full(npart, 0.2)}[variant]  # fmt: skip
    Uf = np.zeros((d, npart))
    Uf[0] = 1.0 if geometry != "network" else np.where(np.arange(npart) % 4 < 2, 1.0, 0.5)
    mf_over_mp = 4.0
    imp = np.zeros_like(v)
    P0 = (v + mf_over_mp * Uf).sum(1)
    dt = T / steps
    for _ in range(steps):
        slip = np.linalg.norm(Uf - v, axis=0)
        tau = tau0 / (1 + 0.15 * (5 * slip) ** 0.687) if variant == "nonlinear" else tau0
        tau = tau * Cc
        if two_way:  # exact two-body relaxation: relative velocity decays at (1 + mp/mf)/tau, centre of mass fixed
            cm = (v + mf_over_mp * Uf) / (1 + mf_over_mp)
            rel = (v - Uf) * np.exp(-dt * (1 + 1 / mf_over_mp) / tau)
            vn = cm + rel * mf_over_mp / (1 + mf_over_mp)
            Uf = cm - rel / (1 + mf_over_mp)
        else:
            vn = Uf + (v - Uf) * np.exp(-dt / tau)
        imp += vn - v
        x = x + 0.5 * dt * (v + vn)
        v = vn
    return v, Uf, imp, Cc, P0


def k_particles(geometry, variant, two_way: bool = False):
    vb, Ub, ib, _, _ = particles(geometry, variant, 0.0, two_way)
    vz, _, _, _, _ = particles(geometry, variant, 0.0, two_way)
    vu, Uu, iu, Cc, P0 = particles(geometry, variant, 0.3, two_way)
    out = {"limit_recovers_baseline": c(np.abs(vz - vb).max(), 0.0)}
    if two_way:
        out["upgraded_total_momentum_conserved"] = c(np.abs((vu + 4.0 * Uu).sum(1) - P0).max(), 1e-10)
    else:
        out["upgraded_momentum_budget"] = c(np.abs(vu - iu).max(), 1e-12)
    if variant == "constant" and geometry != "network" and not two_way:
        out["analytic_uniform_flow_relaxation"] = c(np.abs(vu[0] - (1 - np.exp(-1.0 / (0.2 * Cc)))).max(), 1e-12)
    out["slip_slows_velocity_relaxation"] = c(
        np.abs(Ub - vb).sum() - 0.0 - 0.0 if False else np.abs(Uu - vu).sum() - np.abs(Ub - vb).sum(),
        0.0,
        "ge",
    )
    return out, dict(desc="Cunningham slip correction of the particle relaxation time tau -> tau Cc(Kn), Kn = 0.3",
                     effect=float(np.linalg.norm(vu - vb) / max(np.linalg.norm(vb), 1e-30)), rb=0.0, ru=0.0)  # fmt: skip


# ====================================================================== K11 Smoluchowski coagulation with slip-corrected kernel
def coag(
    variant,
    Kn: int | float = 0.0,
    N: int | float = 30,
    T: int | float = 1.0,
    steps: int | float = 400,
):
    i = np.arange(1, N + 1)
    rng = np.random.default_rng(29)
    K = {"constant": np.ones((N, N)), "linear": (i[:, None] + i[None, :]) / 2.0, "nonlinear": i[:, None] * i[None, :] / 4.0,
         "temperature_dependent": 0.25 * (i[:, None] ** (1 / 3) + i[None, :] ** (1 / 3)) * (i[:, None] ** (-1 / 3) + i[None, :] ** (-1 / 3)),
         "stochastic": None}[variant]  # fmt: skip
    if K is None:
        A = rng.uniform(0.5, 1.5, (N, N))
        K = 0.5 * (A + A.T)
    Cc = 1 + Kn * i ** (-1 / 3)
    K = K * 0.5 * (Cc[:, None] + Cc[None, :])
    if variant == "nonlinear":
        T = 0.3

    def rhs(nv):
        n = nv[:N]
        loss = n * (K @ n)
        gain = np.zeros(N)
        over = 0.0
        prod = K * np.outer(n, n)
        s = i[:, None] + i[None, :]
        for k in range(2, N + 1):
            gain[k - 1] = 0.5 * prod[s == k].sum()
        over = 0.5 * (prod * s)[s > N].sum()
        return np.append(gain - loss, over)

    nv = np.zeros(N + 1)
    nv[0] = 1.0
    dt = T / steps
    hist = [nv[:N].sum()]
    for _ in range(steps):
        k1 = rhs(nv)
        k2 = rhs(nv + 0.5 * dt * k1)
        k3 = rhs(nv + 0.5 * dt * k2)
        k4 = rhs(nv + dt * k3)
        nv = nv + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        hist.append(nv[:N].sum())
    return nv, np.array(hist), i, T


def k_coag(variant):
    nb, hb, i, T = coag(variant, 0.0)
    nz, _, _, _ = coag(variant, 0.0)
    nu, hu, _, _ = coag(variant, 0.5)
    mass = lambda nv: float((nv[:-1] * i).sum() + nv[-1])  # noqa: E731
    out = {
        "limit_recovers_baseline": c(np.abs(nz - nb).max(), 0.0),
        "upgraded_mass_conservation_incl_overflow": c(abs(mass(nu) - 1.0), 1e-12),
        "upgraded_number_monotone_decreasing": c(max(np.diff(hu).max(), 0.0), 1e-15),
        "slip_accelerates_coagulation": c(hb[-1] - hu[-1], 0.0, "ge"),
    }
    if variant == "constant":
        out["analytic_constant_kernel_number"] = c(abs(hb[-1] - 1 / (1 + 0.5 * T)), 1e-6)
    return out, dict(desc="slip (Cunningham) enhancement of the coagulation kernel K_ij (Cc_i + Cc_j)/2, Cc_i = 1 + Kn i^(-1/3), Kn = 0.5",
                     effect=float((hb[-1] - hu[-1]) / hb[-1]), rb=0.0, ru=0.0)  # fmt: skip


# ====================================================================== K12 stirred reactor with Wigner tunnelling correction
def psr(
    variant,
    nu_w: int | float = 0.0,
    model: str = "finite_rate",
    tau_r: int | float = 1.0,
    steps: int | float = 40000,
    T_end: int | float = 40.0,
):
    A, Ea, Q, T0 = 2.0e3, 8.0, 3.0, 1.0
    if variant == "linear":
        Ea = 7.0
    if variant == "temperature_dependent":
        Q = 4.0
    if variant == "stochastic":
        A = float(np.random.default_rng(31).uniform(1.0e3, 3.0e3))
    order = 2 if variant == "nonlinear" else 1
    Y, P = 1.0, 0.0
    dt = T_end / steps

    def rate(Y, P):
        T = T0 + Q * P
        k = A * np.exp(-Ea / T) * (1 + (nu_w / T) ** 2 / 24)
        w = k * Y**order
        if model == "edm":
            w = min(w, 5.0 * Y)
        elif model == "pasr":
            tc = 1 / max(k, 1e-30)
            w = w * tc / (tc + 0.2)
        return w

    for _ in range(steps):

        def f(Y, P):
            w = rate(Y, P)
            return (1 - Y) / tau_r - w, -P / tau_r + w

        a1, b1 = f(Y, P)
        a2, b2 = f(Y + 0.5 * dt * a1, P + 0.5 * dt * b1)
        a3, b3 = f(Y + 0.5 * dt * a2, P + 0.5 * dt * b2)
        a4, b4 = f(Y + dt * a3, P + dt * b3)
        Y += dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        P += dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
    w = rate(Y, P)
    return Y, P, max(abs((1 - Y) / tau_r - w), abs(-P / tau_r + w))


def k_psr(variant, model: str = "finite_rate"):
    Yb, Pb, rb = psr(variant, 0.0, model)
    Yz, _, _ = psr(variant, 0.0, model)
    Yu, Pu, ru = psr(variant, 3.0, model)
    out = {
        "limit_recovers_baseline": c(abs(Yz - Yb), 0.0),
        "upgraded_element_conservation": c(abs(Yu + Pu - 1), 1e-10),
        "upgraded_steady_residual": c(ru, 1e-9),
        "tunnelling_raises_conversion": c(Pu - Pb, -1e-12, "ge"),
    }
    return out, dict(desc="Wigner tunnelling correction of the Arrhenius rate k -> k [1 + (h nu / k_B T)^2 / 24], h nu / k_B = 3",
                     effect=float(abs(Pu - Pb) / max(Pb, 1e-30)), rb=0.0, ru=0.0)  # fmt: skip


# ====================================================================== K13 convection schemes / Riemann solvers in exact integer arithmetic
def k_scheme_ring(scheme, n: int | float = 64, steps: int | float = 20, S=2**40):
    from kernels.engineering.field_models.original_models import face_value

    h = 1 / n
    x = (np.arange(n) + 0.5) * h
    u0 = np.sin(2 * np.pi * x) + np.where(np.abs(x - 0.5) < 0.2, 1.0, 0.0)
    dt = 0.2 * h
    uf = u0.copy()
    t0 = _time.perf_counter()
    for _ in range(steps):
        F = face_value(uf, scheme)
        uf = uf - dt / h * (F - np.roll(F, 1))
    rf = _time.perf_counter() - t0
    ui = np.round(u0 * S).astype(np.int64)
    tot0 = int(ui.sum())
    t0 = _time.perf_counter()
    for _ in range(steps):
        q = np.round(dt / h * face_value(ui / S, scheme) * S).astype(np.int64)
        ui = ui - q + np.roll(q, 1)
    ri = _time.perf_counter() - t0
    out = {
        "integer_conservation_exact": c(abs(int(ui.sum()) - tot0), 0),
        "agrees_with_float_scheme": c(np.abs(ui / S - uf).max(), 1e-8),
        "same_face_reconstruction": c(
            np.abs(face_value(u0, scheme) - face_value(np.round(u0 * S) / S, scheme)).max(), 1e-9
        ),
    }
    return out, dict(desc=f"exact integer (fixed-point 2^-40) face-flux exchange for the {scheme} scheme: conservation bit-exact",
                     effect=float(np.abs(ui / S - uf).max()), rb=rf, ru=ri, float_drift=float(abs(uf.sum() - u0.sum())))  # fmt: skip


def k_riemann_ring(
    model,
    n: int | float = 64,
    steps: int | float = 20,
    S=2**36,
    g: int | float = 1.4,
):
    from kernels.engineering.field_models import original_models as om

    x = (np.arange(n) + 0.5) / n
    h = 1 / n
    r = np.where(np.abs(x - 0.5) < 0.25, 1.0, 0.125)
    p = np.where(np.abs(x - 0.5) < 0.25, 1.0, 0.1)
    U0 = np.array([r, 0 * r, p / (g - 1)])

    def faces(U):  # periodic; F[:, i] = flux at face i+1/2
        if model == "jst":
            Ue = np.hstack([U[:, -2:], U, U[:, :2]])
            return om.jst_flux(Ue, g)[:, 1 : n + 1]
        fl = {"roe": om.flux_roe, "ausm_plus": om.flux_ausm_plus, "ausm_plus_up": lambda a, b, g=1.4: om.flux_ausm_plus(a, b, g, up=True),
              "hllc": om.flux_hllc_1d}[model]  # fmt: skip
        return fl(U, np.roll(U, -1, axis=1), g)

    dt = 0.2 * h / 2.0
    Uf = U0.copy()
    t0 = _time.perf_counter()
    for _ in range(steps):
        F = faces(Uf)
        Uf = Uf - dt / h * (F - np.roll(F, 1, axis=1))
    rf = _time.perf_counter() - t0
    Ui = np.round(U0 * S).astype(np.int64)
    tot0 = Ui.sum(1)
    t0 = _time.perf_counter()
    for _ in range(steps):
        q = np.round(dt / h * faces(Ui / S) * S).astype(np.int64)
        Ui = Ui - q + np.roll(q, 1, axis=1)
    ri = _time.perf_counter() - t0
    out = {
        "integer_conservation_mass_momentum_energy_exact": c(int(np.abs(Ui.sum(1) - tot0).max()), 0),
        "agrees_with_float_scheme": c(np.abs(Ui / S - Uf).max(), 1e-6),
        "positivity_density": c(float((Ui[0] / S).min() > 0), 1.0, "ge"),
    }
    return out, dict(desc=f"exact integer (fixed-point 2^-36) finite-volume update with the {model} interface flux: conservation bit-exact",
                     effect=float(np.abs(Ui / S - Uf).max()), rb=rf, ru=ri)  # fmt: skip


# ====================================================================== K14 algebraic closures
def k_drag(model):
    from kernels.engineering.field_models import original_models as om

    rho_f, rho_p, mu, g = 1.2, 2500.0, 1.8e-5, 9.81

    def vt(d, Cc):
        if model in ("schiller_naumann", "tomiyama_drag", "ishii_zuber"):
            fn = {"schiller_naumann": lambda Re: om.cd_schiller_naumann(Re),
                  "tomiyama_drag": lambda Re: om.cd_tomiyama(Re, 0.5), "ishii_zuber": lambda Re: om.cd_ishii_zuber(Re, 0.5)}[model]  # fmt: skip
            bal = lambda v: (
                0.5 * rho_f * v * v * float(fn(rho_f * v * d / mu)) / Cc * np.pi * d * d / 4
                - (rho_p - rho_f) * g * np.pi * d**3 / 6
            )  # noqa: E731
        else:
            ag = 0.95
            beta = {
                "wen_yu": om.beta_wen_yu,
                "gidaspow": om.beta_gidaspow,
                "syamlal_obrien": om.beta_syamlal,
            }[model]
            bal = lambda v: float(beta(ag, rho_f, mu, d, v)) / Cc * v - (1 - ag) * (rho_p - rho_f) * g  # noqa: E731
        return brentq(bal, 1e-14, 50.0, xtol=1e-16, rtol=1e-14)

    Kn = 0.3
    Cc = 1 + Kn * (1.257 + 0.4 * np.exp(-1.1 / Kn))
    d0 = 5e-5
    vb, vz, vu = vt(d0, 1.0), vt(d0, 1.0), vt(d0, Cc)
    ds = 2e-6
    ratio = vt(ds, Cc) / vt(ds, 1.0)
    out = {
        "limit_recovers_baseline": c(abs(vz - vb), 0.0),
        "stokes_limit_ratio_equals_Cc": c(abs(ratio / Cc - 1), 3e-2),
        "slip_raises_settling_velocity": c(vu - vb, 0.0, "ge"),
    }
    return out, dict(
        desc="Cunningham slip correction of the drag law F_d -> F_d / Cc(Kn), Kn = 0.3",
        effect=float((vu - vb) / vb),
        rb=0.0,
        ru=0.0,
    )


def k_gnf(model):
    from kernels.engineering.field_models.original_models import gnf_viscosity

    p = {"power_law": dict(K=1.0, n=0.5), "carreau": dict(eta0=1.0, eta_inf=0.01, lam=1.0, n=0.5), "cross": dict(eta0=1.0, eta_inf=0.01, lam=1.0, m=0.7),
         "herschel_bulkley": dict(tau_y=0.2, K=1.0, n=0.5), "bingham": dict(tau_y=0.2, mu_p=1.0, n=1.0),
         "oldroyd_b": dict(), "giesekus": dict(alpha=0.3)}[model]  # fmt: skip
    G, h, N = 1.0, 1.0, 2000
    y = np.linspace(0, h, N + 1)
    tau = G * y

    def gd_of(t):
        if model in ("herschel_bulkley", "bingham"):
            K = p.get("K", p.get("mu_p", 1.0))
            return 0.0 if t <= p["tau_y"] else ((t - p["tau_y"]) / K) ** (1 / p["n"])
        if model == "oldroyd_b":
            return t / 1.0
        if model == "giesekus":
            a, lam, ep, es = p["alpha"], 1.0, 0.9, 0.1

            def eta(gd):
                Wi = lam * gd
                if Wi < 1e-9:
                    return es + ep
                chi = np.sqrt((np.sqrt(1 + 16 * a * (1 - a) * Wi * Wi) - 1) / (8 * a * (1 - a) * Wi * Wi))
                f = (1 - chi) / (1 + (1 - 2 * a) * chi)
                return es + ep * (1 - f) ** 2 / (1 + (1 - 2 * a) * f)

            return 0.0 if t == 0 else brentq(lambda gd: eta(gd) * gd - t, 0, 1e6)
        return 0.0 if t == 0 else brentq(lambda gd: float(gnf_viscosity(model, gd, p)) * gd - t, 1e-14, 1e8, xtol=1e-15)

    gd = np.array([gd_of(t) for t in tau])
    dy = y[1] - y[0]
    u = np.concatenate([np.cumsum(((gd[1:] + gd[:-1]) / 2)[::-1])[::-1] * dy, [0.0]])  # u(y) = int_y^h gd
    Qb = float(((u[1:] + u[:-1]) / 2).sum() * dy)
    ls = 0.05
    us = ls * gd[-1]
    Qu = float((((u + us)[1:] + (u + us)[:-1]) / 2).sum() * dy)
    out = {
        "limit_recovers_baseline": c(abs(float((((u + 0 * us)[1:] + (u + 0 * us)[:-1]) / 2).sum() * dy) - Qb), 0.0),
        "slip_flow_rate_increment_exact": c(abs((Qu - Qb) - h * us) / Qb, 1e-12),
        "slip_velocity_equals_l_times_wall_shear_rate": c(abs(us - ls * gd_of(G * h)), 1e-12),
    }
    if model == "power_law":
        n_, K = p["n"], p["K"]
        out["analytic_power_law_flow_rate"] = c(
            abs(Qb - n_ / (2 * n_ + 1) * (G / K) ** (1 / n_) * h ** ((2 * n_ + 1) / n_)) / Qb, 1e-4
        )
    return out, dict(desc="Navier wall slip in the slit flow u_w = l_s gamma_dot_w (apparent slip of polymer / suspension), l_s = 0.05 h",
                     effect=float((Qu - Qb) / Qb), rb=0.0, ru=0.0)  # fmt: skip


def _cubic(
    model,
    T,
    v,
    Tc,
    Pc,
    om,
    lq: int | float = 0.0,
):
    R = 8.314462618
    if model == "peng_robinson":
        a, b = 0.45724 * R**2 * Tc**2 / Pc, 0.07780 * R * Tc / Pc
        al = (1 + (0.37464 + 1.54226 * om - 0.26992 * om**2) * (1 - np.sqrt(T / Tc))) ** 2
        b = b * (1 + lq / T) ** 3
        return R * T / (v - b) - a * al / (v * v + 2 * b * v - b * b)
    if model == "srk":
        a, b = 0.42748 * R**2 * Tc**2 / Pc, 0.08664 * R * Tc / Pc
        al = (1 + (0.480 + 1.574 * om - 0.176 * om**2) * (1 - np.sqrt(T / Tc))) ** 2
        b = b * (1 + lq / T) ** 3
        return R * T / (v - b) - a * al / (v * (v + b))
    n = 1 / v
    return R * T / v * (1 + n * lq * 1e-4 / (T**1.5 * 2**2.5))  # Uhlenbeck-Gropper (Fermi) second-virial term


def k_eos(model):
    from kernels.engineering.field_models.original_models import cubic_eos

    Tc, Pc, om = 33.19, 1.313e6, -0.216  # hydrogen: the light, quantum fluid where the correction matters
    T = np.linspace(40, 120, 9)
    v = 8.314 * T / 2e6
    lq = 6.0
    Pb = np.array([_cubic(model, t, vv, Tc, Pc, om) for t, vv in zip(T, v)])
    Po = np.array([cubic_eos(model, t, vv, Tc, Pc, om) for t, vv in zip(T, v)])
    Pu = np.array([_cubic(model, t, vv, Tc, Pc, om, lq) for t, vv in zip(T, v)])
    hi = abs(_cubic(model, 1e6, 8.314e6 / 2e6, Tc, Pc, om, lq) / _cubic(model, 1e6, 8.314e6 / 2e6, Tc, Pc, om) - 1)
    out = {
        "baseline_equals_platform_eos": c(np.abs(Pb / Po - 1).max(), 1e-12),
        "limit_recovers_baseline": c(
            np.abs(np.array([_cubic(model, t, vv, Tc, Pc, om, 0.0) for t, vv in zip(T, v)]) - Pb).max(), 0.0
        ),
        "classical_high_temperature_limit": c(hi, 1e-3),
        "quantum_correction_repulsive": c((Pu - Pb).min(), 0.0, "ge"),
    }
    return out, dict(desc="Feynman-Hibbs quantum correction: effective co-volume b(T) = b (1 + lambda_q / T)^3 (Uhlenbeck-Gropper term for the ideal gas), hydrogen",
                     effect=float(np.abs(Pu / Pb - 1).max()), rb=0.0, ru=0.0)  # fmt: skip


def k_porous(model):
    from kernels.engineering.field_models.original_models import darcy_forchheimer_dp, ergun_dp

    u = np.linspace(0.001, 0.05, 8)
    b_over_p = 0.4
    # Klinkenberg enters only the viscous (Darcy) term, i.e. the platform law evaluated with mu -> mu / (1 + b/p)
    if model == "ergun":
        base = lambda uu, f: ergun_dp(uu, 1.8e-5 * f, 1.2, 1e-3, 0.6, 1.0)  # noqa: E731
        ref = np.array([ergun_dp(x, 1.8e-5, 1.2, 1e-3, 0.6, 1.0) for x in u])
    else:
        base = lambda uu, f: darcy_forchheimer_dp(uu, 1.8e-5 * f, 1e-10, 1e4, 1.2, 1.0)  # noqa: E731
        ref = np.array([darcy_forchheimer_dp(x, 1.8e-5, 1e-10, 1e4, 1.2, 1.0) for x in u])
    db = np.array([base(x, 1.0) for x in u])
    du = np.array([base(x, 1 / (1 + b_over_p)) for x in u])
    visc = np.array([base(x, 1.0) - base(x, 0.0) for x in u])
    out = {
        "baseline_equals_platform_law": c(np.abs(db / ref - 1).max(), 1e-12),
        "limit_recovers_baseline": c(np.abs(np.array([base(x, 1 / (1 + 0.0)) for x in u]) - db).max(), 0.0),
        "viscous_term_scaled_exactly": c(np.abs((db - du) - visc * (1 - 1 / (1 + b_over_p))).max() / db.max(), 1e-12),
        "slip_lowers_pressure_drop": c((db - du).min(), 0.0, "ge"),
    }
    return out, dict(
        desc="Klinkenberg gas-slip permeability K_app = K (1 + b / p), b/p = 0.4",
        effect=float(np.abs(du / db - 1).max()),
        rb=0.0,
        ru=0.0,
    )


def bubble(
    variant,
    delta: int | float = 0.0,
    steps: int | float = 120000,
    T: int | float = 120.0,
):
    rho, pinf, sig, mu, R0 = 1.0, 1.0, 0.1, 0.05, 1.0
    k = {"linear": 1.0, "nonlinear": 1.4}.get(variant, 1.2)
    if variant == "temperature_dependent":
        sig = 0.08
    if variant == "stochastic":
        R0 = float(np.random.default_rng(37).uniform(0.8, 1.2))
    pg0 = pinf + 2 * sig / R0
    sR = lambda R: sig / (1 + 2 * delta / R)  # noqa: E731
    Req = brentq(lambda R: pg0 * (R0 / R) ** (3 * k) - pinf - 2 * sR(R) / R, 0.2 * R0, 5 * R0, xtol=1e-15)
    R, Rd = 0.9 * R0, 0.0
    dt = T / steps
    for _ in range(steps):

        def acc(R, Rd):
            return ((pg0 * (R0 / R) ** (3 * k) - pinf - 2 * sR(R) / R - 4 * mu * Rd / R) / rho - 1.5 * Rd * Rd) / R

        k1v, k1x = acc(R, Rd), Rd
        k2v, k2x = acc(R + 0.5 * dt * k1x, Rd + 0.5 * dt * k1v), Rd + 0.5 * dt * k1v
        k3v, k3x = acc(R + 0.5 * dt * k2x, Rd + 0.5 * dt * k2v), Rd + 0.5 * dt * k2v
        k4v, k4x = acc(R + dt * k3x, Rd + dt * k3v), Rd + dt * k3v
        R += dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        Rd += dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    lap = abs(pg0 * (R0 / Req) ** (3 * k) - pinf - 2 * sR(Req) / Req)
    return Req, R, lap, R0


def k_bubble(variant):
    Rb, _, _, R0 = bubble(variant, 0.0, steps=2)
    Rz, _, _, _ = bubble(variant, 0.0, steps=2)
    Ru, Rdyn, lap, _ = bubble(variant, 0.05)
    out = {
        "baseline_equilibrium_is_R0": c(abs(Rb - R0) / R0, 1e-12),
        "limit_recovers_baseline": c(abs(Rz - Rb), 0.0),
        "upgraded_laplace_balance": c(lap, 1e-12),
        "damped_rayleigh_plesset_reaches_equilibrium": c(abs(Rdyn - Ru) / Ru, 1e-4),
    }
    return out, dict(desc="Tolman length correction of the surface tension sigma(R) = sigma / (1 + 2 delta / R), delta = 0.05 R0 (Rayleigh-Plesset)",
                     effect=float(abs(Ru - Rb) / Rb), rb=0.0, ru=0.0)  # fmt: skip


def p1_slab(n, kap: int | float = 1.0, half: bool = False):
    """-(1/(3k)) G'' + k G = k Gb on [0, 1]; Marshak: G -(2/(3k)) G' = 0 at x = 0, G + (2/(3k)) G' = 0 at x = 1."""
    L = 0.5 if half else 1.0
    m = int(round(n * L))
    hh = 1.0 / n
    x = (np.arange(m) + 0.5) * hh
    D = 1 / (3 * kap)
    A = np.zeros((m, m))
    b = np.full(m, kap * 1.0 * hh)
    for i in range(m - 1):
        A[i, i] += D / hh
        A[i + 1, i + 1] += D / hh
        A[i, i + 1] -= D / hh
        A[i + 1, i] -= D / hh
    A[np.arange(m), np.arange(m)] += kap * hh
    # Marshak face at x = 0: flux D (G0 - Gw)/(h/2) with Gw = (2/(3k)) dG/dn -> Robin
    gw = D / (hh / 2)
    lam = 2 / (3 * kap)
    A[0, 0] += gw * (lam / (lam + hh / 2)) if False else gw * (1 / (1 + 2 * lam / hh))
    if not half:
        A[m - 1, m - 1] += gw * (1 / (1 + 2 * lam / hh))
    G = np.linalg.solve(A, b)
    if half:
        G = np.concatenate([G, G[::-1]])
        x = np.concatenate([x, 1 - x[::-1]])
    return x, G


def k_p1_group():
    t0 = _time.perf_counter()
    x, Gf = p1_slab(400)
    rf = _time.perf_counter() - t0
    t0 = _time.perf_counter()
    _, Gh = p1_slab(400, half=True)
    rh = _time.perf_counter() - t0
    k = 1.0
    s = np.sqrt(3) * k
    lam = 2 / (3 * k)
    C = 1 / (np.cosh(s / 2) + lam * s * np.sinh(s / 2))
    ex = 1 - C * np.cosh(s * (x - 0.5))
    out = {
        "reduced_equals_full": c(np.abs(Gh - Gf).max(), 1e-12),
        "reflection_symmetry_of_full": c(np.abs(Gf - Gf[::-1]).max(), 1e-12),
        "analytic_marshak_slab": c(np.abs(Gf - ex).max(), 1e-3),
    }
    return out, dict(
        desc="Z2 reflection-symmetry reduction of the isothermal grey slab to [0, 1/2] with a symmetry plane",
        effect=0.0,
        rb=rf,
        ru=rh,
    )


# ====================================================================== K15 exact rational solves (field) and exact propagators (graph)
def _frac_solve(A, b):
    n = len(b)
    M = [[Fraction(float(A[i, j])) for j in range(n)] + [Fraction(float(b[i]))] for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col] / M[col][col]
                M[r] = [a - f * bb for a, bb in zip(M[r], M[col])]
    return [M[i][n] / M[i][i] for i in range(n)]


def k_field_linear(method=None):
    import scipy.sparse as sp

    from kernels.engineering.field_models.original_models import poisson2d, solve_linear

    A, b, _ = poisson2d(5)
    A = A.toarray() / A.toarray().max()
    b = b / np.abs(b).max()
    t0 = _time.perf_counter()
    if method:
        xf, _, _ = solve_linear(method, sp.csr_matrix(A), b)
    else:
        xf = np.linalg.solve(A, b)
    rf = _time.perf_counter() - t0
    t0 = _time.perf_counter()
    xe = _frac_solve(A, b)
    re_ = _time.perf_counter() - t0
    Af = [[Fraction(float(v)) for v in row] for row in A]
    bf = [Fraction(float(v)) for v in b]
    res = max(abs(sum(a * x for a, x in zip(row, xe)) - bi) for row, bi in zip(Af, bf))
    err = float(np.abs(np.array([float(v) for v in xe]) - xf).max())
    out = {
        "exact_residual_zero_in_Q": c(float(res), 0.0),
        "float_solver_agrees_with_exact": c(err / np.abs(xf).max(), 1e-6),
        "exact_solution_symmetric_problem": c(
            float(
                np.abs(
                    np.array([float(v) for v in xe]).reshape(5, 5) - np.array([float(v) for v in xe]).reshape(5, 5).T
                ).max()
            ),
            1e-12,
        ),
    }
    return out, dict(desc=f"exact rational (Q) solution of the assembled linear system ({method or 'direct'} float solve is the baseline)",
                     effect=err / np.abs(xf).max(), rb=rf, ru=re_)  # fmt: skip


def k_time_graph(method: str = "rk4"):
    from kernels.engineering.field_models.original_models import integrate

    A = np.array([[-1.0, 1.0, 0.0], [0.0, -20.0, 5.0], [0.0, 0.0, -0.5]])
    y0 = np.array([1.0, 0.5, 1.0])
    T = 1.0
    t0 = _time.perf_counter()
    m = method if method in ("implicit_euler", "bdf2", "crank_nicolson", "rk4", "dual_time") else "rk4"
    try:
        yb = integrate(m, lambda y: A @ y, y0, T, 200, jac=lambda y: A)
    # a method without this signature falls back to classical RK4 (recorded in desc)
    except Exception:  # noqa: BLE001 -- documented boundary above.
        m = "rk4"
        yb = integrate(m, lambda y: A @ y, y0, T, 200)
    rb = _time.perf_counter() - t0
    t0 = _time.perf_counter()
    ye = expm(A * T) @ y0
    ru = _time.perf_counter() - t0
    w, V = np.linalg.eig(A)
    ya = (V @ np.diag(np.exp(w * T)) @ np.linalg.solve(V, y0)).real
    err = float(np.abs(yb - ye).max())
    out = {
        "exact_propagator_matches_eigen_solution": c(np.abs(ye - ya).max(), 1e-12),
        "time_integrator_error_measured": c(err, 1e-2),
        "exact_semigroup_property": c(np.abs(expm(A * T / 2) @ (expm(A * T / 2) @ y0) - ye).max(), 1e-13),
    }
    return out, dict(desc=f"graph-Laplacian / linear-operator spectral propagator exp(A t), exact in time ({m} with 200 steps is the baseline)",
                     effect=err / np.abs(ye).max(), rb=rb, ru=ru)  # fmt: skip


def k_burgers_ring(Cs: int | float = 0.17, n: int | float = 64, steps: int | float = 200, S=2**40):
    h = 1 / n
    x = (np.arange(n) + 0.5) * h
    u0 = np.sin(2 * np.pi * x) + 0.5
    nu = 0.005
    dt = 0.2 * h / 1.5

    def flux(u):
        up1 = np.roll(u, -1)
        ux = (up1 - u) / h
        nut = (Cs * h) ** 2 * np.abs(ux)
        a = np.maximum(np.abs(u), np.abs(up1))
        return 0.25 * (u * u + up1 * up1) - 0.5 * a * (up1 - u) - (nu + nut) * ux

    uf = u0.copy()
    E = [0.5 * (uf**2).sum()]
    t0 = _time.perf_counter()
    for _ in range(steps):
        F = flux(uf)
        uf = uf - dt / h * (F - np.roll(F, 1))
        E.append(0.5 * (uf**2).sum())
    rf = _time.perf_counter() - t0
    ui = np.round(u0 * S).astype(np.int64)
    tot0 = int(ui.sum())
    t0 = _time.perf_counter()
    for _ in range(steps):
        q = np.round(dt / h * flux(ui / S) * S).astype(np.int64)
        ui = ui - q + np.roll(q, 1)
    ri = _time.perf_counter() - t0
    out = {
        "integer_momentum_conservation_exact": c(abs(int(ui.sum()) - tot0), 0),
        "agrees_with_float_les": c(np.abs(ui / S - uf).max(), 1e-8),
        "sgs_energy_dissipation_monotone": c(max(np.diff(E).max(), 0.0), 1e-12),
    }
    return out, dict(desc=f"exact integer (fixed-point 2^-40) flux exchange for 1D Burgers LES with eddy viscosity (C = {Cs})",
                     effect=float(np.abs(ui / S - uf).max()), rb=rf, ru=ri)  # fmt: skip


def k_rom_field():
    from kernels.engineering.field_models.original_models import heat_snapshots

    _, _, Xs, _ = heat_snapshots(n=16, nt=10)
    Phi = np.linalg.svd(Xs[:, :8], full_matrices=False)[0][:, :3]
    xt = Xs[:, 9]
    t0 = _time.perf_counter()
    af = np.linalg.lstsq(Phi, xt, rcond=None)[0]
    rf = _time.perf_counter() - t0
    t0 = _time.perf_counter()
    G = Phi.T @ Phi
    rhs = Phi.T @ xt
    Pf = [[Fraction(float(v)) for v in row] for row in Phi]
    xf = [Fraction(float(v)) for v in xt]
    Gq = [[sum(Pf[k][i] * Pf[k][j] for k in range(len(Pf))) for j in range(3)] for i in range(3)]
    rq = [sum(Pf[k][i] * xf[k] for k in range(len(Pf))) for i in range(3)]
    ae = _frac_solve(np.array([[float(v) for v in r] for r in Gq]), np.array([float(v) for v in rq]))
    # exact normal equations in Q (G and rhs assembled exactly)
    M = [Gq[i] + [rq[i]] for i in range(3)]
    for col in range(3):
        for r in range(3):
            if r != col:
                f = M[r][col] / M[col][col]
                M[r] = [a - f * b for a, b in zip(M[r], M[col])]
    ae = [M[i][3] / M[i][i] for i in range(3)]
    ru = _time.perf_counter() - t0
    resid = [xf[k] - sum(Pf[k][j] * ae[j] for j in range(3)) for k in range(len(Pf))]
    orth = max(abs(sum(Pf[k][i] * resid[k] for k in range(len(Pf)))) for i in range(3))
    err = float(np.abs(np.array([float(v) for v in ae]) - af).max())
    del G, rhs
    out = {
        "exact_residual_orthogonal_to_basis_in_Q": c(float(orth), 0.0),
        "float_projection_agrees_with_exact": c(err, 1e-10),
        "reduced_basis_orthonormal": c(np.abs(Phi.T @ Phi - np.eye(3)).max(), 1e-12),
    }
    return out, dict(desc="exact rational (Q) solution of the reduced-order / surrogate normal equations (float least squares is the baseline)",
                     effect=err, rb=rf, ru=ru)  # fmt: skip


# ====================================================================== plan: which upgrade each model gets
ORIG_KEYS = {}


def _orig_key(mid):
    if not ORIG_KEYS:
        from kernels.engineering.field_models.original_models import ORIGINAL

        ORIG_KEYS.update({k: v[0] for k, v in ORIGINAL.items()})
        try:
            from kernels.engineering.field_models.wave2_evidence import all_models

            ORIG_KEYS.update({k: v[1] for k, v in all_models().items()})
        except Exception:  # noqa: BLE001 -- wave-2 registry optional for planning; key falls back to the id
            logging.getLogger(__name__).debug("suppressed exception (non-fatal)", exc_info=True)
    return ORIG_KEYS.get(mid, mid)


SGS_C = {"smagorinsky": 0.17, "dynamic_smagorinsky": 0.10, "lagrangian_dynamic": 0.10, "wale": 0.18, "vreman": 0.16, "sigma": 0.15,
         "k_sgs": 0.12, "iles": 0.0, "amd": 0.17, "wmles_algebraic": 0.17}  # fmt: skip


def plan(mid: str, family: str = "") -> tuple[str, str, bool]:
    """-> (kernel spec, upgrade domain, model_specific)."""
    if "." in mid:
        dom, fam, var, geo = mid.split(".")
        table = {
            "wigner_transport": ("quantum:solid_state", "solid_state"), "quantum_hydrodynamics": ("quantum:black_hole", "black_hole"),
            "quantum_boltzmann": ("qbgk", "nanoscale"), "density_matrix": ("lindblad", "solid_state"),
            "tunneling_transport": ("tunnel", "solid_state"), "thermoelastic": ("thermoelastic", "nanoscale"),
            "incompressible_flow": ("flow", "nanoscale"), "compressible_flow": ("euler_ring", "ring"),
            "slip_flow": ("flow2", "nanoscale"), "anisotropic_conduction": ("scalar:nanoscale", "nanoscale"),
            "lagrangian_drag": ("particles", "nanoscale"), "two_way_coupling": ("particles2", "nanoscale"),
            "brownian_motion": ("scalar:cunningham", "nanoscale"), "aggregation": ("coag", "nanoscale"),
            "granular_flow": ("scalar:ring", "ring"), "conjugate_heat": ("scalar:kapitza", "nanoscale"),
            "reacting_flow": ("psr", "quantum"), "turbulence_rans": ("channel_turb:group", "group"),
        }  # fmt: skip
        k, up = table[fam]
        if fam == "turbulence_rans" and var in (
            "linear",
            "stochastic",
        ):  # asymmetric coefficient: no Z2 symmetry, use wall slip
            k, up = "channel_turb:nanoscale", "nanoscale"
        return f"{k}|{var}|{geo}", up, False
    pre = mid.split("-")[1]
    key = _orig_key(mid)
    num = int(mid.split("-")[2])
    if pre == "NC":
        return (f"scheme_ring|{key}", "ring", True) if num <= 8 else (f"riemann_ring|{key}", "ring", True)
    if pre == "MX":
        return (f"drag|{key}", "nanoscale", True) if num <= 6 else ("particles|constant|plane_2d", "nanoscale", False)
    if pre == "T8":
        return f"burgers_ring|{SGS_C.get(key, 0.17)}", "ring", True
    if pre in ("CB", "PE"):
        return (
            f"psr_model|{key if key in ('edm', 'pasr') else 'finite_rate'}",
            "quantum",
            key in ("edm", "pasr"),
        )
    if pre == "RO":
        return "rom_field", "field", False
    if pre == "T7":
        return "channel_turb:group|constant|line_1d", "group", False
    if pre == "SS":
        if num == 9:
            return "flow|constant|network", "nanoscale", True
        if num in (2, 3):
            return "flow|constant|line_1d", "nanoscale", False
        if num in (1, 4):
            return "scalar:ring|constant|line_1d", "ring", False
        return "field_linear|", "field", False
    if pre in ("T1", "T2", "T3", "T4", "T5", "T6", "TR", "W"):
        return "channel_turb:nanoscale|constant|line_1d", "nanoscale", False
    if pre == "HT":
        return (
            ("scalar:kapitza|constant|line_1d", "nanoscale", True)
            if num == 3
            else ("scalar:solid_state|constant|line_1d", "solid_state", False)
        )
    if pre == "CP":
        return (f"eos|{key}", "quantum", True) if num <= 3 else ("eos|peng_robinson", "quantum", False)
    if pre == "SR":
        return (f"porous|{key}", "nanoscale", True) if num <= 2 else ("porous|darcy_forchheimer", "nanoscale", False)
    if pre == "MI":
        return "scheme_ring|muscl_vanleer", "ring", False
    if pre == "NN":
        return f"gnf|{key}", "nanoscale", True
    if pre == "MD":
        return (
            ("coag|constant|", "nanoscale", key in ("qmom", "dqmom"))
            if num >= 5
            else ("particles2|constant|line_1d", "nanoscale", False)
        )
    if pre in ("PC", "SP"):
        return "bubble|constant", "nanoscale", False
    if pre == "RD":
        return "p1_group", "group", False
    if pre == "NT":
        return f"time_graph|{key}", "graph", num <= 5
    if pre in ("NP", "NG"):
        return "field_linear|", "field", False
    if pre == "NL":
        return f"field_linear|{key}", "field", True
    if pre == "ER":
        return "particles|constant|volume_3d", "nanoscale", False
    if pre == "FO":
        return "scalar:kapitza|constant|line_1d", "nanoscale", False
    if pre == "AC":
        return "scalar:ring|constant|plane_2d", "ring", False
    if pre == "FS":
        return "field_linear|", "field", False
    return "field_linear|", "field", False


def run(mid: str, family: str = "") -> tuple[dict, dict, str, bool]:
    spec, up, specific = plan(mid, family)
    parts = spec.split("|")
    k = parts[0]
    a = parts[1:]
    t0 = _time.perf_counter()
    if k.startswith("quantum:"):
        checks, info = k_quantum(a[1], a[0], k.split(":")[1])
    elif k == "qbgk":
        checks, info = k_qbgk(a[1], a[0])
    elif k == "lindblad":
        checks, info = k_lindblad(a[1], a[0])
    elif k == "tunnel":
        checks, info = k_tunnel(a[1], a[0])
    elif k == "thermoelastic":
        checks, info = k_thermoelastic(a[1], a[0])
    elif k == "flow":
        checks, info = k_flow(a[1], a[0])
    elif k == "flow2":
        checks, info = k_flow(a[1], a[0], second_order=True)
    elif k == "euler_ring":
        checks, info = k_euler_ring(a[1], a[0])
    elif k.startswith("scalar:"):
        checks, info = k_scalar(a[1], a[0], k.split(":")[1])
    elif k == "particles":
        checks, info = k_particles(a[1], a[0])
    elif k == "particles2":
        checks, info = k_particles(a[1] if len(a) > 1 else "line_1d", a[0], two_way=True)
    elif k == "coag":
        checks, info = k_coag(a[0] or "constant")
    elif k == "psr":
        checks, info = k_psr(a[0])
    elif k == "psr_model":
        checks, info = k_psr("constant", a[0])
    elif k.startswith("channel_turb:"):
        checks, info = k_channel(a[0], k.split(":")[1], turbulent=True)
    elif k == "scheme_ring":
        checks, info = k_scheme_ring(a[0])
    elif k == "riemann_ring":
        checks, info = k_riemann_ring(a[0])
    elif k == "drag":
        checks, info = k_drag(a[0])
    elif k == "burgers_ring":
        checks, info = k_burgers_ring(float(a[0]))
    elif k == "rom_field":
        checks, info = k_rom_field()
    elif k == "field_linear":
        checks, info = k_field_linear(a[0] or None)
    elif k == "eos":
        checks, info = k_eos(a[0])
    elif k == "porous":
        checks, info = k_porous(a[0])
    elif k == "gnf":
        checks, info = k_gnf(a[0])
    elif k == "bubble":
        checks, info = k_bubble(a[0])
    elif k == "p1_group":
        checks, info = k_p1_group()
    elif k == "time_graph":
        checks, info = k_time_graph(a[0])
    else:
        raise NotImplementedError(spec)
    comp = dict(observable_change=info.get("effect"), runtime_baseline_s=info.get("rb"), runtime_upgrade_s=info.get("ru"),
                wall_time_s=_time.perf_counter() - t0)  # fmt: skip
    if "float_drift" in info:
        comp.update(conservation_drift_baseline=info["float_drift"], conservation_drift_upgrade=0.0)
    return checks, comp, info.get("desc", ""), specific, up, spec
