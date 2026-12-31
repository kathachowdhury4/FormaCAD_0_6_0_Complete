"""Conservative finite-volume engine for (multi-component) transport equations

    C_c du_c/dt + div(a u_c) = div(D_c grad u_c) + R_c(U, x) + S_c(x, t)

on any mesh from ``mesh.py``. Central fluxes (second order), SSP-RK3 in time,
Dirichlet / zero-flux / Robin boundaries, exact budget bookkeeping, and a
method-of-manufactured-solutions (MMS) harness whose source terms are formed
by fourth-order numerical differentiation of the exact solution (no CAS).
"""

from __future__ import annotations

import time as _time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from kernels.engineering.field_models import variants as V
from kernels.engineering.field_models.mesh import (
    NETWORK_SLOPES,
    NETWORK_WEIGHTS,
    Mesh,
    build,
    default_levels,
    observed_order,
)

NET_SPEED = (-1.0, 0.5, 0.5)  # outward-from-junction speeds; sum to zero


@dataclass
class Family:
    name: str
    domain: str
    fields: tuple
    equation: str
    thermal: bool = False
    capacity: tuple = (1.0,)
    D0: tuple = (0.1,)
    advection: float = 0.0
    anisotropy: tuple | None = None  # per-axis multipliers (box only)
    reaction: Callable | None = None  # R(U, X, p) -> (nc, n)
    robin: float | None = None  # Robin coefficient on hi0 boundary
    bc: dict = field(default_factory=lambda: {"lo0": "dirichlet", "hi0": "dirichlet", "lateral": "dirichlet"})
    geometries: tuple = ("line_1d", "plane_2d", "volume_3d", "network")
    variants: tuple = V.VARIANTS
    variant_components: tuple = (0,)  # components whose D follows the variant law
    closure: str = ""
    params: dict = field(default_factory=dict)
    intrinsic: Callable | None = None  # g(c, u, X, p): family-intrinsic coefficient law
    potential: Callable | None = None  # phi(u): diffusive flux = -D grad phi(u)
    adv_shape: Callable | None = None  # f(u): advective flux = a f(u)
    drift: Callable | None = None  # extra velocity(X, axis, variant, p) (e.g. Ito drift)
    reaction_rate: float = 0.0  # stiffness bound for explicit dt
    exclude: dict = field(default_factory=dict)  # {(geometry, variant): reason}
    piecewise: tuple | None = None  # (k_lo, k_hi): material interface at x0 = 1/2
    exact: Callable | None = None  # exact(geometry, nc) override for MMS
    levels: dict = field(default_factory=dict)  # per-geometry MMS refinement levels

    def defined(self, geometry, variant):
        if geometry not in self.geometries:
            return False, f"equation not defined on {geometry}"
        if variant not in self.variants:
            return False, f"variant {variant} not defined for {self.name}"
        if (geometry, variant) in self.exclude:
            return False, self.exclude[(geometry, variant)]
        return True, ""

    @property
    def nc(self):
        return len(self.fields)


# ---------------------------------------------------------------- coefficients
def velocity(fam: Family, X, dim, geometry, axis=None, variant=None, p=None):
    """Velocity component along `axis` (box) or along s (network), at points X."""
    base = _base_velocity(fam, X, dim, geometry, axis)
    if fam.drift is not None:
        base = base + fam.drift(X, axis, dim, variant, {**fam.params, **(p or {})})
    return base


def _base_velocity(fam, X, dim, geometry, axis):
    if fam.advection == 0.0:
        return np.zeros(X.shape[0])
    if geometry == "network":
        e = X[:, 2].astype(int)
        sp = np.array(NET_SPEED)[np.clip(e, 0, 2)]
        return fam.advection * sp
    return np.full(X.shape[0], fam.advection * (1.0, 0.5, 0.25)[axis])


def diffusivity(fam: Family, c, u, X, dim, variant, axis=0, p=None):
    base = fam.D0[c]
    if fam.anisotropy is not None:
        base = base * fam.anisotropy[axis]
    out = np.full(u.shape, float(base))
    if fam.piecewise is not None:
        klo, khi = fam.piecewise
        x = X[:, 0]
        out = out * np.where(x < 0.5 - 1e-12, klo, np.where(x > 0.5 + 1e-12, khi, 2 * klo * khi / (klo + khi)))
    if c in fam.variant_components:
        out = out * V.multiplier(variant, u, X, dim, fam.thermal, p)
    if fam.intrinsic is not None:
        out = out * fam.intrinsic(c, u, X, p or {})
    return out


def capacity(fam):
    C = np.array(fam.capacity, float)
    return np.broadcast_to(C, (fam.nc,)).copy() if C.size == 1 else C


def phi(fam, u):
    return u if fam.potential is None else fam.potential(u)


def ashape(fam, u):
    return u if fam.adv_shape is None else fam.adv_shape(u)


# ---------------------------------------------------------------- operator
def bc_kinds(mesh: Mesh, fam: Family, override=None):
    spec = {**fam.bc, **(override or {})}
    kinds = []
    for ax, sg in zip(mesh.baxis, mesh.bsign):
        if ax == 0:
            kinds.append(spec["lo0"] if sg < 0 else spec["hi0"])
        else:
            kinds.append(spec["lateral"])
    return np.array(kinds, dtype=object)


class Problem:
    def __init__(
        self,
        fam: Family,
        mesh: Mesh,
        variant: str,
        p=None,
        *,
        exact=None,
        source=None,
        bc_override=None,
        robin_g=None,
        extra_velocity=None,
        coefficient_hook=None,
    ):
        if mesh.geometry not in fam.geometries:
            raise ValueError(f"{fam.name} not defined on {mesh.geometry}")
        if variant not in fam.variants:
            raise ValueError(f"{fam.name} variant {variant} not defined")
        self.f, self.m, self.var, self.p = fam, mesh, variant, {**fam.params, **(p or {})}
        self.exact, self.source, self.robin_g = exact, source, robin_g
        self.kinds = bc_kinds(mesh, fam, bc_override)
        self.C = capacity(fam)[:, None]
        self.extra_velocity = extra_velocity  # callable(X, axis) for upgrades
        self.coefficient_hook = coefficient_hook  # callable(c, D, u, X, axis) for upgrades
        m = mesh
        self.ax_f = m.faxis
        self.ax_b = m.baxis

    # face velocity normal component (L->R) and boundary outward normal
    def _vel(self, X, axis_arr, sign):
        out = np.zeros(X.shape[0])
        g = self.m.geometry
        for ax in np.unique(axis_arr):
            sel = axis_arr == ax
            v = velocity(self.f, X[sel], self.m.dim, g, ax, self.var, self.p)
            if self.extra_velocity is not None:
                v = v + self.extra_velocity(X[sel], ax)
            out[sel] = v * sign[sel]
        return out

    def _D(self, c, u, X, axis_arr):
        out = np.empty(X.shape[0])
        for ax in np.unique(axis_arr):
            sel = axis_arr == ax
            D = diffusivity(self.f, c, u[sel], X[sel], self.m.dim, self.var, ax, self.p)
            if self.coefficient_hook is not None:
                D = self.coefficient_hook(c, D, u[sel], X[sel], ax)
            out[sel] = D
        return out

    def rhs(self, U, t, budget=False):
        m, f = self.m, self.f
        out = np.zeros_like(U)
        inflow = 0.0
        an_f = self._vel(m.XF, self.ax_f, m.fsign)
        an_b = self._vel(m.XB, self.ax_b, m.bsign) if m.B.size else np.zeros(0)
        for c in range(f.nc):
            u = U[c]
            uL, uR = u[m.L], u[m.R]
            uf = 0.5 * (uL + uR)
            Df = self._D(c, uf, m.XF, self.ax_f)
            F = m.A * (-Df * (phi(f, uR) - phi(f, uL)) / m.d + an_f * ashape(f, uf))
            acc = np.bincount(m.R, F, m.n) - np.bincount(m.L, F, m.n)
            if m.B.size:
                Fb = np.zeros(m.B.size)
                uc = u[m.B]
                kinds = self.kinds
                dsel = kinds == "dirichlet"
                if dsel.any():
                    ub = self.exact(m.XB[dsel], t)[c]
                    Db = self._D(c, 0.5 * (ub + uc[dsel]), m.XB[dsel], self.ax_b[dsel])
                    Fb[dsel] = m.AB[dsel] * (
                        -Db * (phi(f, ub) - phi(f, uc[dsel])) / m.dB[dsel] + an_b[dsel] * ashape(f, ub)
                    )
                rsel = kinds == "robin"
                if rsel.any():
                    k = f.robin
                    g = self.robin_g(m.XB[rsel], t, self.ax_b[rsel], m.bsign[rsel])[c] if self.robin_g else 0.0
                    ub = uc[rsel].copy()
                    for _ in range(3):
                        Db = self._D(c, 0.5 * (ub + uc[rsel]), m.XB[rsel], self.ax_b[rsel])
                        ub = (Db * uc[rsel] / m.dB[rsel] + g) / (Db / m.dB[rsel] + k)
                    Fb[rsel] = m.AB[rsel] * (k * ub - g + an_b[rsel] * ashape(f, ub))
                # "neumann": zero total flux (wall)
                acc -= np.bincount(m.B, Fb, m.n)
                inflow -= Fb.sum()
            out[c] = acc / m.V
        src = np.zeros_like(U)
        if f.reaction is not None:
            src += f.reaction(U, m.X, self.p)
        if self.source is not None:
            src += self.source(m.X, t)
        out += src
        out /= self.C
        if budget:
            return out, inflow + float((src * m.V).sum())
        return out

    def stable_dt(self, U):
        m, f = self.m, self.f
        Dmax = 0.0
        for c in range(f.nc):
            uf = 0.5 * (U[c][m.L] + U[c][m.R])
            Dmax = max(Dmax, float(np.max(self._D(c, uf, m.XF, self.ax_f) / self.C[c, 0])))
        ndim = max(m.dim, 1)
        dt = 0.4 * m.h**2 / (2 * ndim * max(Dmax, 1e-12))
        if m.geometry == "network":
            dt = min(dt, 0.4 * (m.V.min() * m.h) / (3 * max(Dmax, 1e-12)))
        amax = abs(f.advection) * 2.0 + float(self.p.get("_drift_max", 0.0)) + 1e-12
        if self.extra_velocity is not None:
            amax += float(self.p.get("_vmax", 1.0))
        dt = min(dt, 0.5 * m.h / amax)
        rs = self.p.get("_reaction_rate") or f.reaction_rate
        if rs:
            dt = min(dt, 0.5 / rs)
        return dt

    def run(self, U0, T, dt=None):
        U = np.array(U0, float)
        t, steps, flux_int = 0.0, 0, 0.0
        t0 = _time.perf_counter()
        while t < T - 1e-14:
            h = min(dt or self.stable_dt(U), T - t)
            L0, b0 = self.rhs(U, t, True)
            U1 = U + h * L0
            L1, b1 = self.rhs(U1, t + h, True)
            U2 = 0.75 * U + 0.25 * (U1 + h * L1)
            L2, b2 = self.rhs(U2, t + 0.5 * h, True)
            U = U / 3 + 2 / 3 * (U2 + h * L2)
            flux_int += h * (b0 / 6 + b1 / 6 + 2 * b2 / 3)
            t += h
            steps += 1
            if not np.all(np.isfinite(U)):
                return dict(U=U, t=t, steps=steps, stable=False, budget_in=flux_int, runtime=_time.perf_counter() - t0)
        return dict(U=U, t=t, steps=steps, stable=True, budget_in=flux_int, runtime=_time.perf_counter() - t0)

    def total(self, U):
        return float((self.C * U * self.m.V).sum())


# ---------------------------------------------------------------- exact fields
def exact_box(dim, comp):
    amp, rate, off, slope = ((0.5, 1.0, 0.4, 0.2), (0.3, 0.5, 1.1, 0.1))[comp % 2]

    def u(X, t):
        prod = np.ones(X.shape[0])
        for k in range(dim):
            prod *= np.sin(np.pi * X[:, k] + 0.3 * k + off)
        return 1.0 + amp * np.exp(-rate * t) * prod + slope * X[:, 0]

    return u


def exact_network(comp):
    amp, rate = ((0.3, 1.0), (0.2, 0.5))[comp % 2]
    w = np.array(NETWORK_WEIGHTS)
    sl = np.array(NETWORK_SLOPES)

    def u(X, t):
        s = X[:, 0]
        e = np.clip(X[:, 2].astype(int), 0, 2)
        return 1.0 + amp * np.exp(-rate * t) * np.cos(np.pi * s) * (1 + w[e] * s * s) + sl[e] * s

    return u


def exact_for(mesh_or_geom, nc, fam=None):
    geometry = mesh_or_geom if isinstance(mesh_or_geom, str) else mesh_or_geom.geometry
    if fam is not None and fam.exact is not None:
        return fam.exact(geometry, nc)
    if geometry == "network":
        fs = [exact_network(c) for c in range(nc)]
    else:
        dim = {"line_1d": 1, "plane_2d": 2, "volume_3d": 3}[geometry]
        fs = [exact_box(dim, c) for c in range(nc)]
    return lambda X, t: np.array([f(X, t) for f in fs])


# ---------------------------------------------------------------- MMS source
_H = 1e-3


def _d(fun, X, k, h=_H):
    def sh(a):
        Y = X.copy()
        Y[:, k] += a * h
        return fun(Y)

    return (-sh(2) + 8 * sh(1) - 8 * sh(-1) + sh(-2)) / (12 * h)


def mms_source(fam: Family, geometry, variant, p=None, extra_velocity=None, coefficient_hook=None):
    """Return S(X, t) such that `exact_for(geometry)` solves the PDE exactly."""
    ue = exact_for(geometry, fam.nc, fam)
    dim = 1 if geometry == "network" else {"line_1d": 1, "plane_2d": 2, "volume_3d": 3}[geometry]
    pp = {**fam.params, **(p or {})}
    C = capacity(fam)

    def raw(X, t):
        U = ue(X, t)
        S = np.zeros_like(U)
        ht = 1e-4
        dudt = (-ue(X, t + 2 * ht) + 8 * ue(X, t + ht) - 8 * ue(X, t - ht) + ue(X, t - 2 * ht)) / (12 * ht)
        S += C[:, None] * dudt
        for c in range(fam.nc):
            for k in range(dim):

                def flux(Y, c=c, k=k):
                    uc = ue(Y, t)[c]
                    D = diffusivity(fam, c, uc, Y, dim, variant, k, pp)
                    if coefficient_hook is not None:
                        D = coefficient_hook(c, D, uc, Y, k)
                    v = velocity(fam, Y, dim, geometry, k, variant, pp)
                    if extra_velocity is not None:
                        v = v + extra_velocity(Y, k)
                    gu = _d(lambda Z: phi(fam, ue(Z, t)[c]), Y, k)
                    return v * ashape(fam, uc) - D * gu

                S[c] += _d(flux, X, k)
        if fam.reaction is not None:
            S -= fam.reaction(U, X, pp)
        return S

    if geometry != "network":
        return raw

    def net(X, t):
        S = raw(X, t)
        j = np.where(X[:, 2] < 0)[0]
        if j.size:
            acc = 0
            for e in range(3):
                Y = X[j].copy()
                Y[:, 2] = e
                Y[:, 1] = NETWORK_WEIGHTS[e]
                acc = acc + raw(Y, t)
            S[:, j] = acc / 3.0
        return S

    return net


def robin_data(fam, geometry, variant, p=None):
    """g such that outward diffusive flux k u - g equals the exact flux -D du/dn."""
    ue = exact_for(geometry, fam.nc, fam)
    dim = 1 if geometry == "network" else {"line_1d": 1, "plane_2d": 2, "volume_3d": 3}[geometry]
    pp = {**fam.params, **(p or {})}

    def g(X, t, axis, sign):
        U = ue(X, t)
        out = np.zeros_like(U)
        for c in range(fam.nc):
            for ax in np.unique(axis):
                sel = axis == ax
                D = diffusivity(fam, c, U[c][sel], X[sel], dim, variant, ax, pp)
                dn = _d(lambda Z: phi(fam, ue(Z, t)[c]), X[sel], ax) * sign[sel]  # noqa: B023 -- closure is consumed within this iteration (reviewed)
                out[c][sel] = fam.robin * U[c][sel] + D * dn
        return out

    return g


# ---------------------------------------------------------------- verification
def l2(mesh, e):
    return float(np.sqrt((mesh.V * e * e).sum() / mesh.V.sum()))


def mms_study(fam, geometry, variant, p=None, T=0.05, levels=None, **hooks):
    levels = levels or fam.levels.get(geometry) or default_levels(geometry)
    src = mms_source(fam, geometry, variant, p, hooks.get("extra_velocity"), hooks.get("coefficient_hook"))
    gR = robin_data(fam, geometry, variant, p) if fam.robin is not None else None
    errs, hs, runtime, stable = [], [], 0.0, True
    for n in levels:
        mesh = build(geometry, n)
        ue = exact_for(mesh, fam.nc, fam)
        pr = Problem(fam, mesh, variant, p, exact=ue, source=src, robin_g=gR, **hooks)
        r = pr.run(ue(mesh.X, 0.0), T)
        stable &= r["stable"]
        runtime += r["runtime"]
        err = max(l2(mesh, r["U"][c] - ue(mesh.X, T)[c]) for c in range(fam.nc))
        errs.append(err)
        hs.append(mesh.h)
    # asymptotic observed order from the two finest levels (fit over all levels kept for reference)
    return dict(
        errors=errs,
        h=hs,
        order=observed_order(errs[-2:], hs[-2:]),
        order_fit_all_levels=observed_order(errs, hs),
        stable=stable,
        runtime=runtime,
        finest_error=errs[-1],
    )


def conservation_study(fam, geometry, variant, p=None, n=None, T=0.05, **hooks):
    """Closed system (zero-flux walls, no MMS source): change in total = integrated sources."""
    mesh = build(geometry, n or default_levels(geometry)[1])
    ue = exact_for(mesh, fam.nc, fam)
    pr = Problem(
        fam, mesh, variant, p, exact=ue, bc_override={"lo0": "neumann", "hi0": "neumann", "lateral": "neumann"}, **hooks
    )
    U0 = ue(mesh.X, 0.0)
    r = pr.run(U0, T)
    tot0, tot1 = pr.total(U0), pr.total(r["U"])
    drift = abs(tot1 - tot0 - r["budget_in"]) / max(abs(tot0), 1e-30)
    return dict(
        total_initial=tot0,
        total_final=tot1,
        integrated_sources=r["budget_in"],
        relative_drift=drift,
        stable=r["stable"],
        runtime=r["runtime"],
    )
