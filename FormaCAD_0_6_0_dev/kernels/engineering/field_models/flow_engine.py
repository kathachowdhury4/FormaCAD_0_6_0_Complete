"""Incompressible Navier-Stokes (periodic pseudo-spectral projection) and
Lagrangian particle drag.

incompressible_flow (plane_2d, volume_3d):
    du/dt + (u.grad)u = -grad p + div(2 nu(x, |S|) S),  div u = 0
  Fourier pseudo-spectral, 2/3 de-aliasing, Leray projection, RK4.
  Exact checks: 2D Taylor-Green vortex, 3D Arnold-Beltrami-Childress (ABC) flow,
  both decay as exp(-nu k^2 t) for constant nu (nonlinear term is a pure gradient).

lagrangian_drag (line_1d, plane_2d, volume_3d):
    dx/dt = v,  dv/dt = f(Re_p) (u_f(x) - v) / tau_p   (+ gravity)
  RK4. Drag-factor variants: Stokes, Schiller-Naumann, Sutherland viscosity.
"""

from __future__ import annotations

import time as _time

import numpy as np

from kernels.engineering.field_models import variants as V


class SpectralNS:
    def __init__(self, dim, n, variant="constant", p=None, L=2 * np.pi, coefficient_hook=None, forcing=None):
        if dim not in (2, 3):
            raise ValueError("spectral NS defined for plane_2d / volume_3d")
        self.d, self.n, self.var = dim, n, variant
        self.p = {"nu": 0.05, **(p or {})}
        self.L = L
        k1 = np.fft.fftfreq(n, 1.0 / n) * 2 * np.pi / L
        self.K = np.meshgrid(*([k1] * dim), indexing="ij")
        self.k2 = sum(k * k for k in self.K)
        self.k2i = np.where(self.k2 == 0, 1.0, 1.0 / np.where(self.k2 == 0, 1.0, self.k2))
        kmax = np.abs(k1).max()
        self.mask = np.ones_like(self.k2, dtype=bool)
        for k in self.K:
            self.mask &= np.abs(k) < (2.0 / 3.0) * kmax + 1e-9
        x1 = np.arange(n) * L / n
        self.X = np.meshgrid(*([x1] * dim), indexing="ij")
        self.hook = coefficient_hook
        self.forcing = forcing  # callable t -> physical-space body force (dim, n, ..., n)
        self.t = 0.0

    def project(self, uh):
        div = sum(self.K[i] * uh[i] for i in range(self.d))
        return np.array([uh[i] - self.K[i] * div * self.k2i for i in range(self.d)])

    def nu_field(self, u):
        nu0 = self.p["nu"]
        if self.var == "constant":
            return None
        if self.var in ("linear", "temperature_dependent"):
            raise ValueError(
                "coefficient varying linearly in x is not periodic; not admissible on the periodic spectral domain"
            )
        # doubled coordinates make the declared random field 2*pi-periodic
        pts = np.stack([2 * x.ravel() / self.L for x in self.X], axis=1)
        if self.var == "nonlinear":
            S2 = self.strain2(u)
            g = 1.0 + V.DEFAULTS["beta"] * 0.1 * S2.ravel()
        else:
            g = V.multiplier(self.var, np.ones(pts.shape[0]), pts, self.d, False, self.p)
        nu = (nu0 * g).reshape(self.X[0].shape)
        return self.hook(nu) if self.hook else nu

    def grad(self, f_hat):
        return [np.real(np.fft.ifftn(1j * k * f_hat)) for k in self.K]

    def strain2(self, u):
        uh = [np.fft.fftn(c) for c in u]
        G = [[np.real(np.fft.ifftn(1j * self.K[j] * uh[i])) for j in range(self.d)] for i in range(self.d)]
        return sum((0.5 * (G[i][j] + G[j][i])) ** 2 for i in range(self.d) for j in range(self.d))

    def rhs(self, uh):
        u = [np.real(np.fft.ifftn(c)) for c in uh]
        N = []
        for i in range(self.d):
            gi = self.grad(uh[i])
            N.append(np.fft.fftn(sum(u[j] * gi[j] for j in range(self.d))))
        N = np.array(N) * self.mask
        nu = self.nu_field(u)
        if nu is None:
            visc = -self.p["nu"] * self.k2 * uh
        else:
            G = [[np.real(np.fft.ifftn(1j * self.K[j] * uh[i])) for j in range(self.d)] for i in range(self.d)]
            visc = (
                np.array(
                    [
                        sum(1j * self.K[j] * np.fft.fftn(nu * (G[i][j] + G[j][i])) for j in range(self.d))
                        for i in range(self.d)
                    ]
                )
                * self.mask
            )
        if self.forcing is not None:
            visc = visc + np.array([np.fft.fftn(c) for c in self.forcing(self.t)]) * self.mask
        return self.project(-N + visc)

    def run(self, u0, T, dt):
        uh = self.project(np.array([np.fft.fftn(c) for c in u0]))
        n = max(1, int(np.ceil(T / dt - 1e-12)))
        h = T / n
        t0 = _time.perf_counter()
        tt = 0.0
        for _ in range(n):
            self.t = tt
            k1 = self.rhs(uh)
            self.t = tt + 0.5 * h
            k2 = self.rhs(uh + 0.5 * h * k1)
            k3 = self.rhs(uh + 0.5 * h * k2)
            self.t = tt + h
            k4 = self.rhs(uh + h * k3)
            uh = uh + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            tt += h
        u = np.array([np.real(np.fft.ifftn(c)) for c in uh])
        return dict(
            u=u,
            runtime=_time.perf_counter() - t0,
            stable=bool(np.all(np.isfinite(u))),
            divergence=float(np.abs(sum(self.K[i] * uh[i] for i in range(self.d))).max()) / uh.size,
        )

    def initial(self):
        if self.d == 2:
            x, y = self.X
            return np.array([np.sin(x) * np.cos(y), -np.cos(x) * np.sin(y)]), 2.0
        x, y, z = self.X
        A, B, C = 1.0, 0.7, 0.4
        return np.array(
            [A * np.sin(z) + C * np.cos(y), B * np.sin(x) + A * np.cos(z), C * np.sin(y) + B * np.cos(x)]
        ), 1.0

    def energy(self, u):
        return float(0.5 * np.mean(sum(c * c for c in u)))

    def momentum(self, u):
        return [float(np.mean(c)) for c in u]


def ns_verify(geometry, variant, p=None):
    d = {"plane_2d": 2, "volume_3d": 3}[geometry]
    T = 0.5
    out = {}
    levels = (16, 24, 32) if d == 2 else (12, 16, 24)
    res = []
    for n in levels:
        s = SpectralNS(d, n, variant, p)
        u0, k2 = s.initial()
        r = s.run(u0, T, 0.01)
        res.append((s, r, u0, k2))
    s, r, u0, k2 = res[-1]
    if variant == "constant":
        ex = u0 * np.exp(-s.p["nu"] * k2 * T)
        out["analytic_error"] = float(np.abs(r["u"] - ex).max())
        sc = SpectralNS(d, levels[0], variant, p)
        uc, _ = sc.initial()
        exc = uc * np.exp(-sc.p["nu"] * k2 * T)
        dts = (0.25, 0.125, 0.0625)
        es = [float(np.abs(sc.run(uc, T, h)["u"] - exc).max()) for h in dts]
        out["time_errors"] = es
        out["time_order"] = float(np.polyfit(np.log(dts), np.log(es), 1)[0])
    # self-convergence in resolution on kinetic energy (spectral: rapid)
    Es = [rr.energy(r_["u"]) for rr, r_, *_ in res]
    out["energy_self_convergence"] = [abs(Es[0] - Es[-1]), abs(Es[1] - Es[-1])]
    out["order"] = (
        float("inf")
        if out["energy_self_convergence"][1] < 1e-12
        else float(
            np.log(out["energy_self_convergence"][0] / max(out["energy_self_convergence"][1], 1e-300))
            / np.log(levels[1] / levels[0])
        )
    )
    if variant in ("nonlinear", "stochastic"):
        out["mms_errors"] = ns_mms(geometry, variant, p)
    out["divergence"] = r["divergence"]
    out["momentum_drift"] = float(np.max(np.abs(np.array(s.momentum(r["u"])) - np.array(s.momentum(u0)))))
    out["energy_decay"] = s.energy(r["u"]) <= s.energy(u0) + 1e-14
    out["stable"] = all(r_["stable"] for _, r_, *_ in res)
    out["runtime"] = sum(r_["runtime"] for _, r_, *_ in res)
    return out


def _ns_mms_exact(d):
    A, B, C = 1.0, 0.7, 0.4

    def u(X, t):  # X: (npts, d) physical coordinates in [0, 2 pi)
        a = np.exp(-t)
        if d == 2:
            x, y = X[:, 0], X[:, 1]
            return np.array([a * np.sin(x) * np.cos(y), -a * np.cos(x) * np.sin(y)])
        x, y, z = X[:, 0], X[:, 1], X[:, 2]
        return a * np.array(
            [A * np.sin(z) + C * np.cos(y), B * np.sin(x) + A * np.cos(z), C * np.sin(y) + B * np.cos(x)]
        )

    return u


def ns_mms(geometry, variant, p=None, T=0.5, levels=None):
    """Manufactured solution for the variable-viscosity variants: exact field u_e = u0 exp(-t) (Taylor-Green /
    ABC), body force f = du_e/dt - div(2 nu(u_e, x) S(u_e)) (+ gradient terms removed by the projection; the
    advection of these fields is a pure gradient). f is evaluated by 4th-order finite differences of the exact
    field, independently of the solver's spectral operators."""
    from kernels.engineering.field_models.scalar_engine import _d

    d = {"plane_2d": 2, "volume_3d": 3}[geometry]
    levels = levels or ((16, 24, 32) if d == 2 else (8, 12, 16))  # fields are band-limited: spectral accuracy
    ue = _ns_mms_exact(d)
    pp = {"nu": 0.05, **(p or {})}
    errs = []
    for n in levels:
        s = SpectralNS(d, n, variant, p)
        X = np.stack([x.ravel() for x in s.X], 1)
        pts_scale = 2.0 / s.L

        def nu_at(Y, t):
            if variant == "nonlinear":
                G = [[_d(lambda Z, i=i: ue(Z, t)[i], Y, j) for j in range(d)] for i in range(d)]
                S2 = sum((0.5 * (G[i][j] + G[j][i])) ** 2 for i in range(d) for j in range(d))
                return pp["nu"] * (1.0 + V.DEFAULTS["beta"] * 0.1 * S2)
            return pp["nu"] * V.multiplier(variant, np.ones(Y.shape[0]), Y * pts_scale, d, False, s.p)  # noqa: B023 -- closure is consumed within this iteration (reviewed)

        cache = {}

        def force(t, X=X, shape=s.X[0].shape, cache=cache):
            key = round(t, 12)
            if key in cache:
                return cache[key]
            ut = -ue(X, t)
            div = np.zeros_like(ut)
            for i in range(d):
                for j in range(d):

                    def tau(Y, i=i, j=j):
                        return nu_at(Y, t) * (_d(lambda Z: ue(Z, t)[i], Y, j) + _d(lambda Z: ue(Z, t)[j], Y, i))

                    div[i] += _d(tau, X, j)
            cache[key] = np.array([(ut[i] - div[i]).reshape(shape) for i in range(d)])
            return cache[key]

        s.forcing = force
        u0 = np.array([c.reshape(s.X[0].shape) for c in ue(X, 0.0)])
        r = s.run(u0, T, 0.01)
        ex = np.array([c.reshape(s.X[0].shape) for c in ue(X, T)])
        errs.append(float(np.abs(r["u"] - ex).max()))
    return errs


# ================================================================ Lagrangian drag
def sutherland(T, mu_ref=1.716e-5, T_ref=273.15, S=110.4):
    return mu_ref * (T / T_ref) ** 1.5 * (T_ref + S) / (T + S)


def schiller_naumann(Re):
    return np.where(Re < 1000, 1 + 0.15 * np.abs(Re) ** 0.687, 0.44 * np.abs(Re) / 24)


class LagrangianDrag:
    """Non-dimensional: tau_p = rho_p d^2 / (18 mu); Re_p = |u_f - v| d / nu_f."""

    def __init__(self, dim, variant, p=None):
        self.d, self.var = dim, variant
        self.p = {"tau": 0.2, "Re_scale": 50.0, "U0": 1.0, "g": 0.0, **(p or {})}

    def fluid(self, x):
        U0 = self.p["U0"]
        if self.d == 1:
            return np.array([U0 * (1 + 0.2 * np.sin(np.pi * x[0]))])
        if self.d == 2:  # steady cellular (Taylor-Green) flow
            return np.array(
                [U0 * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1]), -U0 * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1])]
            )
        return np.array(
            [
                U0 * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1]),
                -U0 * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]),
                0.2 * U0 * np.ones_like(x[2]),
            ]
        )

    def tau(self, x, slip):
        tau = self.p["tau"]
        v = self.var
        if v == "constant":
            return np.full(x.shape[1], tau)
        if v == "linear":
            return tau * (1 + 0.5 * x.mean(axis=0))
        if v == "nonlinear":
            Re = self.p["Re_scale"] * np.sqrt((slip**2).sum(axis=0))
            return tau / schiller_naumann(Re)
        if v == "temperature_dependent":
            T = 300 + 100 * x.mean(axis=0)
            return tau * sutherland(300.0) / sutherland(T)
        if v == "stochastic":
            return tau * V.multiplier("stochastic", np.ones(x.shape[1]), x.T, self.d, False, self.p)
        raise ValueError(v)

    def rhs(self, x, v):
        uf = self.fluid(x)
        slip = uf - v
        a = slip / self.tau(x, slip)
        if self.p["g"]:
            a[-1] -= self.p["g"]
        return v, a

    def run(self, x0, v0, T, dt):
        x, v = np.array(x0, float), np.array(v0, float)
        n = max(1, int(np.ceil(T / dt - 1e-12)))
        h = T / n
        t0 = _time.perf_counter()
        imp = np.zeros_like(v)
        for _ in range(n):
            k1x, k1v = self.rhs(x, v)
            k2x, k2v = self.rhs(x + 0.5 * h * k1x, v + 0.5 * h * k1v)
            k3x, k3v = self.rhs(x + 0.5 * h * k2x, v + 0.5 * h * k2v)
            k4x, k4v = self.rhs(x + h * k3x, v + h * k3v)
            dv = h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            imp += dv
            x = x + h / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
            v = v + dv
        return dict(x=x, v=v, impulse=imp, runtime=_time.perf_counter() - t0, stable=bool(np.all(np.isfinite(x))))


def drag_verify(geometry, variant, p=None):
    d = {"line_1d": 1, "plane_2d": 2, "volume_3d": 3}[geometry]
    rng = np.random.default_rng(7)
    x0 = rng.uniform(0.1, 0.9, size=(d, 50))
    v0 = np.zeros((d, 50))
    sol = LagrangianDrag(d, variant, p)
    T = 1.0
    ref = sol.run(x0, v0, T, 1 / 1024)
    errs = [float(np.abs(sol.run(x0, v0, T, h)["x"] - ref["x"]).max()) for h in (1 / 16, 1 / 32, 1 / 64)]
    out = dict(
        order=float(np.polyfit(np.log([1 / 16, 1 / 32, 1 / 64]), np.log(errs), 1)[0]),
        errors=errs,
        stable=ref["stable"],
        runtime=ref["runtime"],
    )
    # momentum budget: v(T) - v(0) = integral of drag acceleration (RK-consistent)
    out["momentum_budget_error"] = float(np.abs(ref["v"] - v0 - ref["impulse"]).max())
    # analytic: uniform flow U0, constant tau: v = U0 (1 - exp(-t/tau))
    uni = LagrangianDrag(d, "constant", p)
    uni.fluid = lambda x: np.vstack([np.full(x.shape[1], uni.p["U0"])] + [np.zeros(x.shape[1])] * (d - 1))
    r = uni.run(x0, v0, T, 1 / 256)
    ex = uni.p["U0"] * (1 - np.exp(-T / uni.p["tau"]))
    out["analytic_error"] = float(np.abs(r["v"][0] - ex).max())
    return out
