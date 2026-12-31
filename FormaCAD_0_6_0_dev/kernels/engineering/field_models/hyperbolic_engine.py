"""Hyperbolic solvers on the shared meshes.

phonon_transport (Cattaneo-Vernotte, hyperbolic heat):
    C dT/dt + div q = 0,   tau dq/dt + q = -k grad T
  T at cells, normal flux q at faces (staggered, any mesh), zero-flux walls.

compressible_flow (Euler, conservative, HLLC Riemann solver, first order):
    dU/dt + div F(U) = 0,  U = (rho, rho u, E)
  EOS variants: ideal gas, Noble-Abel (covolume), stiffened gas.
"""

from __future__ import annotations

import time as _time

import numpy as np

from kernels.engineering.field_models import variants as V
from kernels.engineering.field_models.mesh import build, default_levels, observed_order
from kernels.engineering.field_models.scalar_engine import l2


# ================================================================ Cattaneo
class Cattaneo:
    def __init__(self, mesh, variant, p=None, coefficient_hook=None):
        self.m, self.var = mesh, variant
        self.p = {"k": 0.1, "C": 1.0, "tau": 0.05, **(p or {})}
        self.hook = coefficient_hook

    def kf(self, T):
        m = self.m
        Tf = 0.5 * (T[m.L] + T[m.R])
        k = self.p["k"] * V.multiplier(self.var, Tf, m.XF, m.dim, True, self.p)
        return self.hook(k, m.XF) if self.hook else k

    def rhs(self, T, q):
        m = self.m
        dT = (np.bincount(m.L, -m.A * q, m.n) + np.bincount(m.R, m.A * q, m.n)) / (m.V * self.p["C"])
        dq = (-q - self.kf(T) * (T[m.R] - T[m.L]) / m.d) / self.p["tau"]
        return dT, dq

    def run(self, T0, T_end, dt=None):
        m = self.m
        T = np.array(T0, float)
        q = np.zeros(m.L.size)
        kmax = float(self.kf(T).max())
        c = np.sqrt(kmax / (self.p["tau"] * self.p["C"]))
        h = dt or min(0.4 * m.h / (c * np.sqrt(max(m.dim, 1))), 0.4 * self.p["tau"])
        n = max(1, int(np.ceil(T_end / h - 1e-12)))
        h = T_end / n
        t0 = _time.perf_counter()
        for _ in range(n):
            a1, b1 = self.rhs(T, q)
            T1, q1 = T + h * a1, q + h * b1
            a2, b2 = self.rhs(T1, q1)
            T2, q2 = 0.75 * T + 0.25 * (T1 + h * a2), 0.75 * q + 0.25 * (q1 + h * b2)
            a3, b3 = self.rhs(T2, q2)
            T, q = T / 3 + 2 / 3 * (T2 + h * a3), q / 3 + 2 / 3 * (q2 + h * b3)
        return dict(T=T, q=q, runtime=_time.perf_counter() - t0, stable=bool(np.all(np.isfinite(T))))

    def energy(self, T):
        return float((self.m.V * self.p["C"] * T).sum())


def _mode(mesh):
    if mesh.geometry == "network":
        return np.cos(np.pi * mesh.X[:, 0]), np.pi**2
    d = mesh.dim
    return np.prod(np.cos(np.pi * mesh.X[:, :d]), axis=1), d * np.pi**2


def cattaneo_amplitude(t, tau, alpha, k2):
    """a(t) for tau a'' + a' + alpha k2 a = 0, a(0) = 1, a'(0) = 0."""
    disc = 1 - 4 * tau * alpha * k2
    if disc >= 0:
        s = np.sqrt(disc)
        r1, r2 = (-1 + s) / (2 * tau), (-1 - s) / (2 * tau)
        return (r2 * np.exp(r1 * t) - r1 * np.exp(r2 * t)) / (r2 - r1)
    w = np.sqrt(-disc) / (2 * tau)
    s = -1 / (2 * tau)
    return np.exp(s * t) * (np.cos(w * t) - s / w * np.sin(w * t))


def cattaneo_verify(geometry, variant, p=None, T=0.3):
    out = {}
    levels = default_levels(geometry)
    sols, hs, errs = [], [], []
    for n in levels:
        m = build(geometry, n)
        mode, k2 = _mode(m)
        c = Cattaneo(m, variant, p)
        T0 = 1.0 + 0.3 * mode
        r = c.run(T0, T)
        sols.append((m, r))
        hs.append(m.h)
        if variant == "constant":
            a = cattaneo_amplitude(T, c.p["tau"], c.p["k"] / c.p["C"], k2)
            errs.append(l2(m, r["T"] - (1 + 0.3 * a * mode)))
    if variant == "constant":
        out["analytic_errors"] = errs
        out["order"] = observed_order(errs, hs)
    else:
        # self-convergence on a projected observable: energy-weighted modal amplitude
        amps = []
        for m, r in sols:
            mode, _ = _mode(m)
            amps.append(float((m.V * (r["T"] - 1) * mode).sum() / (m.V * mode * mode).sum()))
        e1, e2 = abs(amps[0] - amps[1]), abs(amps[1] - amps[2])
        out["self_convergence_amplitudes"] = amps
        out["order"] = float(np.log(e1 / e2) / np.log(hs[0] / hs[1])) if e2 > 0 else float("inf")
    m, r = sols[1]
    c = Cattaneo(m, variant, p)
    mode, _ = _mode(m)
    out["energy_drift"] = abs(c.energy(r["T"]) - c.energy(1 + 0.3 * mode)) / c.energy(1 + 0.3 * mode)
    out["stable"] = all(rr["stable"] for _, rr in sols)
    out["runtime"] = sum(rr["runtime"] for _, rr in sols)
    # Fourier limit: tau -> 0 recovers parabolic decay exp(-alpha k2 t)
    a_small = cattaneo_amplitude(T, 1e-6, 0.1, np.pi**2)
    out["fourier_limit_error"] = abs(a_small - np.exp(-0.1 * np.pi**2 * T))
    return out


# ================================================================ Euler
EOS = {
    "constant": "ideal gas p = (gamma - 1) rho e",
    "linear": "Noble-Abel p (1/rho - b) = (gamma - 1) e  (covolume b, linear in density correction)",
    "nonlinear": "stiffened gas p = (gamma - 1) rho e - gamma p_inf",
    "temperature_dependent": "thermally perfect gas p = rho R T, e(T) = cv0 (T + a T^2/2) (cv linear in T)",
    "stochastic": "two-species ideal-gas mixture, cv = Y cv1 + (1-Y) cv2, seeded random composition Y(x) "
    "advected conservatively (rho Y)",
}


class Euler:
    def __init__(self, mesh, variant, p=None):
        if not mesh.periodic and mesh.B.size and mesh.geometry == "network":
            raise ValueError("Euler solver requires a box mesh")
        if variant not in EOS:
            raise ValueError(f"EOS variant {variant} not implemented")
        self.m, self.var = mesh, variant
        self.p = {"gamma": 1.4, "b": 0.1, "p_inf": 1.0, "a_cv": 0.3, **(p or {})}
        self.cv0 = 1.0 / (self.p["gamma"] - 1.0)  # R = 1
        self.d = mesh.dim

    # --- EOS
    def _T_of_e(self, e):
        a = self.p["a_cv"]
        return (-1.0 + np.sqrt(1.0 + 2.0 * a * e / self.cv0)) / a

    def pressure(self, rho, e):
        g = self.p["gamma"]
        if self.var == "temperature_dependent":
            return rho * self._T_of_e(e)
        if self.var == "constant":
            return (g - 1) * rho * e
        if self.var == "linear":
            return (g - 1) * rho * e / (1 - self.p["b"] * rho)
        return (g - 1) * rho * e - g * self.p["p_inf"]

    def internal(self, rho, pr):
        g = self.p["gamma"]
        if self.var == "temperature_dependent":
            T = pr / rho
            return self.cv0 * (T + 0.5 * self.p["a_cv"] * T * T)
        if self.var == "constant":
            return pr / ((g - 1) * rho)
        if self.var == "linear":
            return pr * (1 - self.p["b"] * rho) / ((g - 1) * rho)
        return (pr + g * self.p["p_inf"]) / ((g - 1) * rho)

    def sound(self, rho, pr):
        g = self.p["gamma"]
        if self.var == "temperature_dependent":
            T = pr / rho
            return np.sqrt((1.0 + 1.0 / (self.cv0 * (1.0 + self.p["a_cv"] * T))) * T)
        if self.var == "constant":
            return np.sqrt(g * pr / rho)
        if self.var == "linear":
            return np.sqrt(g * pr / (rho * (1 - self.p["b"] * rho)))
        return np.sqrt(g * (pr + self.p["p_inf"]) / rho)

    def prim(self, U):
        rho = U[0]
        mom = U[1 : 1 + self.d]
        E = U[-1]
        u = mom / rho
        e = E / rho - 0.5 * (u * u).sum(axis=0)
        return rho, u, self.pressure(rho, e)

    def cons(self, rho, u, pr):
        e = self.internal(rho, pr)
        return np.vstack([rho[None], rho * u, (rho * (e + 0.5 * (u * u).sum(axis=0)))[None]])

    def flux(self, rho, u, pr, ax):
        un = u[ax]
        E = rho * (self.internal(rho, pr) + 0.5 * (u * u).sum(axis=0))
        F = np.vstack([(rho * un)[None], rho * u * un, ((E + pr) * un)[None]])
        F[1 + ax] += pr
        return F

    def hllc(self, UL, UR, ax):
        rL, uL, pL = self.prim(UL)
        rR, uR, pR = self.prim(UR)
        cL, cR = self.sound(rL, pL), self.sound(rR, pR)
        SL = np.minimum(uL[ax] - cL, uR[ax] - cR)
        SR = np.maximum(uL[ax] + cL, uR[ax] + cR)
        num = pR - pL + rL * uL[ax] * (SL - uL[ax]) - rR * uR[ax] * (SR - uR[ax])
        Sm = num / (rL * (SL - uL[ax]) - rR * (SR - uR[ax]))
        FL, FR = self.flux(rL, uL, pL, ax), self.flux(rR, uR, pR, ax)

        def star(U, r, u, pr, S):
            fac = r * (S - u[ax]) / (S - Sm)
            Us = np.empty_like(U)
            Us[0] = fac
            for k in range(self.d):
                Us[1 + k] = fac * (Sm if k == ax else u[k])
            E = U[-1]
            Us[-1] = fac * (E / r + (Sm - u[ax]) * (Sm + pr / (r * (S - u[ax]))))
            return Us

        UsL, UsR = star(UL, rL, uL, pL, SL), star(UR, rR, uR, pR, SR)
        F = np.where(SL >= 0, FL, np.where(Sm >= 0, FL + SL * (UsL - UL), np.where(SR > 0, FR + SR * (UsR - UR), FR)))
        return F, np.maximum(np.abs(SL), np.abs(SR))

    def rhs(self, U, t, bc):
        m = self.m
        out = np.zeros_like(U)
        smax = 0.0
        for ax in range(self.d):
            sel = m.faxis == ax
            L, R = m.L[sel], m.R[sel]
            F, s = self.hllc(U[:, L], U[:, R], ax)
            smax = max(smax, float(s.max()))
            for c in range(U.shape[0]):
                out[c] += np.bincount(L, -F[c] * m.A[sel], m.n) + np.bincount(R, F[c] * m.A[sel], m.n)
            if m.B.size:
                bsel = m.baxis == ax
                B = m.B[bsel]
                Ub = bc(U, B, ax, m.bsign[bsel])
                lo = m.bsign[bsel] < 0
                Fl, _ = self.hllc(Ub, U[:, B], ax)
                Fr, _ = self.hllc(U[:, B], Ub, ax)
                Fb = np.where(lo, -Fl, Fr)  # outward
                for c in range(U.shape[0]):
                    out[c] -= np.bincount(B, Fb[c] * m.AB[bsel], m.n)
        return out / m.V, smax

    def run(self, U0, T, cfl=0.4, bc=None):
        bc = bc or (lambda U, B, ax, sg: U[:, B].copy())  # transmissive
        U = np.array(U0, float)
        t = 0.0
        t0 = _time.perf_counter()
        while t < T - 1e-14:
            _, s = self.rhs(U, t, bc)
            h = min(cfl * self.m.h / (s * np.sqrt(self.d)), T - t)
            k1, _ = self.rhs(U, t, bc)
            U1 = U + h * k1
            k2, _ = self.rhs(U1, t + h, bc)
            U = 0.5 * (U + U1 + h * k2)
            t += h
            if not np.all(np.isfinite(U)):
                break
        return dict(U=U, runtime=_time.perf_counter() - t0, stable=bool(np.all(np.isfinite(U))))


class EulerMixture(Euler):
    """Two ideal gases (equal R = 1), conserved variables (rho, rho u, E, rho Y)."""

    def __init__(self, mesh, p=None):
        super().__init__(mesh, "stochastic", p)
        self.cv1, self.cv2 = 1.0 / (1.4 - 1.0), 1.0 / (1.67 - 1.0)

    def cv(self, Y):
        return Y * self.cv1 + (1 - Y) * self.cv2

    def prim(self, U):
        d = self.d
        rho = U[0]
        u = U[1 : 1 + d] / rho
        E = U[1 + d]
        Y = U[2 + d] / rho
        e = E / rho - 0.5 * (u * u).sum(axis=0)
        return rho, u, rho * e / self.cv(Y), Y

    def cons(self, rho, u, pr, Y):
        e = pr / rho * self.cv(Y)
        return np.vstack([rho[None], rho * u, (rho * (e + 0.5 * (u * u).sum(axis=0)))[None], (rho * Y)[None]])

    def sound(self, rho, pr, Y):
        return np.sqrt((1.0 + 1.0 / self.cv(Y)) * pr / rho)

    def flux(self, rho, u, pr, Y, ax):
        un = u[ax]
        E = rho * (pr / rho * self.cv(Y) + 0.5 * (u * u).sum(axis=0))
        F = np.vstack([(rho * un)[None], rho * u * un, ((E + pr) * un)[None], (rho * Y * un)[None]])
        F[1 + ax] += pr
        return F

    def hllc(self, UL, UR, ax):
        rL, uL, pL, YL = self.prim(UL)
        rR, uR, pR, YR = self.prim(UR)
        cL, cR = self.sound(rL, pL, YL), self.sound(rR, pR, YR)
        SL = np.minimum(uL[ax] - cL, uR[ax] - cR)
        SR = np.maximum(uL[ax] + cL, uR[ax] + cR)
        num = pR - pL + rL * uL[ax] * (SL - uL[ax]) - rR * uR[ax] * (SR - uR[ax])
        Sm = num / (rL * (SL - uL[ax]) - rR * (SR - uR[ax]))
        FL, FR = self.flux(rL, uL, pL, YL, ax), self.flux(rR, uR, pR, YR, ax)
        d = self.d

        def star(U, r, u, pr, Y, S):
            fac = r * (S - u[ax]) / (S - Sm)
            Us = np.empty_like(U)
            Us[0] = fac
            for k in range(d):
                Us[1 + k] = fac * (Sm if k == ax else u[k])
            Us[1 + d] = fac * (U[1 + d] / r + (Sm - u[ax]) * (Sm + pr / (r * (S - u[ax]))))
            Us[2 + d] = fac * Y
            return Us

        UsL, UsR = star(UL, rL, uL, pL, YL, SL), star(UR, rR, uR, pR, YR, SR)
        F = np.where(SL >= 0, FL, np.where(Sm >= 0, FL + SL * (UsL - UL), np.where(SR > 0, FR + SR * (UsR - UR), FR)))
        return F, np.maximum(np.abs(SL), np.abs(SR))


def mixture_Y(X, d, seed=11, sigma=0.8):
    from kernels.engineering.field_models.variants import random_field

    return 1.0 / (1.0 + np.exp(-sigma * random_field(X, d, seed)))


def make_euler(mesh, variant, p=None):
    return EulerMixture(mesh, p) if variant == "stochastic" else Euler(mesh, variant, p)


def sod_exact(x, t, gamma=1.4, x0=0.5, L=(1.0, 0.0, 1.0), R=(0.125, 0.0, 0.1)):
    """Exact Riemann solution (ideal gas), Toro ch. 4, Newton on p*."""
    rL, uL, pL = L
    rR, uR, pR = R
    cL, cR = np.sqrt(gamma * pL / rL), np.sqrt(gamma * pR / rR)

    def f(p, r, pk, ck):
        if p > pk:
            A = 2 / ((gamma + 1) * r)
            B = (gamma - 1) / (gamma + 1) * pk
            return (p - pk) * np.sqrt(A / (p + B)), np.sqrt(A / (p + B)) * (1 - (p - pk) / (2 * (B + p)))
        pr = p / pk
        return 2 * ck / (gamma - 1) * (pr ** ((gamma - 1) / (2 * gamma)) - 1), 1 / (r * ck) * pr ** (
            -(gamma + 1) / (2 * gamma)
        )

    p = 0.5 * (pL + pR)
    for _ in range(50):
        fL, dL = f(p, rL, pL, cL)
        fR, dR = f(p, rR, pR, cR)
        p -= (fL + fR + uR - uL) / (dL + dR)
    fL, _ = f(p, rL, pL, cL)
    fR, _ = f(p, rR, pR, cR)
    u = 0.5 * (uL + uR + fR - fL)
    g = gamma
    xi = (x - x0) / max(t, 1e-300)
    rho = np.empty_like(x)
    vel = np.empty_like(x)
    pre = np.empty_like(x)
    rLs = rL * (p / pL) ** (1 / g)
    cLs = cL * (p / pL) ** ((g - 1) / (2 * g))
    SHL, STL = uL - cL, u - cLs
    rRs = rR * ((p / pR + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * p / pR + 1))
    SR = uR + cR * np.sqrt((g + 1) / (2 * g) * p / pR + (g - 1) / (2 * g))
    for i, s in enumerate(xi):
        if s < SHL:
            rho[i], vel[i], pre[i] = rL, uL, pL
        elif s < STL:
            fan_u = 2 / (g + 1) * (cL + (g - 1) / 2 * uL + s)
            c = 2 / (g + 1) * (cL + (g - 1) / 2 * (uL - s))
            rho[i] = rL * (c / cL) ** (2 / (g - 1))
            vel[i] = fan_u
            pre[i] = pL * (c / cL) ** (2 * g / (g - 1))
        elif s < u:
            rho[i], vel[i], pre[i] = rLs, u, p
        elif s < SR:
            rho[i], vel[i], pre[i] = rRs, u, p
        else:
            rho[i], vel[i], pre[i] = rR, uR, pR
    return rho, vel, pre


def density_wave(mesh, solver, t):
    d = mesh.dim
    dirn = np.ones(d) / d
    phase = (mesh.X[:, :d] - dirn[None, :] * t).sum(axis=1)
    rho = 1.0 + 0.2 * np.sin(2 * np.pi * phase)
    u = np.tile(dirn[:, None], (1, mesh.n))
    pr = np.ones(mesh.n) * (2.0 if solver.var == "nonlinear" else 1.0)
    return rho, u, pr


def euler_verify(geometry, variant, p=None):
    out = {}
    levels = {"line_1d": (32, 64, 128), "plane_2d": (16, 32, 64), "volume_3d": (8, 16, 32)}[geometry]
    T = 0.1
    errs, hs, rt, stable, drift = [], [], 0.0, True, 0.0
    for n in levels:
        m = build(geometry, n, periodic=True)
        s = make_euler(m, variant, p)
        if variant == "stochastic":
            np.ones(m.dim) / m.dim
            U0 = s.cons(*density_wave(m, s, 0.0), mixture_Y(m.X[:, : m.dim] % 1.0, m.dim))
        else:
            U0 = s.cons(*density_wave(m, s, 0.0))
        r = s.run(U0, T)
        rt += r["runtime"]
        stable &= r["stable"]
        rho_ex = density_wave(m, s, T)[0]
        errs.append(l2(m, r["U"][0] - rho_ex))
        hs.append(m.h)
        tot0 = (U0 * m.V).sum(axis=1)
        tot1 = (r["U"] * m.V).sum(axis=1)
        drift = max(drift, float(np.max(np.abs(tot1 - tot0) / np.maximum(np.abs(tot0), 1))))
    out.update(
        density_wave_errors=errs, order=observed_order(errs, hs), conservation_drift=drift, stable=stable, runtime=rt
    )
    if geometry == "line_1d" and variant == "constant":
        es, hh = [], []
        for n in (100, 200, 400):
            m = build("line_1d", n)
            s = Euler(m, "constant", p)
            x = m.X[:, 0]
            rho = np.where(x < 0.5, 1.0, 0.125)
            pr = np.where(x < 0.5, 1.0, 0.1)
            r = s.run(s.cons(rho, np.zeros((1, n)), pr), 0.2)
            ex = sod_exact(x, 0.2)[0]
            es.append(float(np.mean(np.abs(r["U"][0] - ex))))
            hh.append(m.h)
        out["sod_L1_errors"] = es
        out["sod_order"] = observed_order(es, hh)
    return out
