"""3-D density-based compressible Euler solver (structured finite volume) with Roe, AUSM+ and HLLC fluxes,
MUSCL reconstruction, SSP-RK2; exact Riemann solver for verification; implicit dual-time stepping with
local pseudo-time steps; characteristic (non-reflecting) far-field boundary condition.

Closes:
  G018  density-based compressible solver (3-D, Roe/AUSM)   -> Euler3D, flux_roe, flux_ausm_plus, flux_hllc
  G115  implicit dual-time stepping for unsteady flow        -> dual_time_bdf2_1d
  G116  local time stepping for steady convergence           -> local pseudo-time step inside dual_time_bdf2_1d
                                                                and steady_nozzle (quasi-1-D, verified vs area-Mach)
  G118  non-reflecting characteristic boundary conditions    -> characteristic_ghost, acoustic_exit_test
Verification references: exact Riemann solution (Toro), exact translation of an entropy wave, isentropic
area-Mach relation, energy left in domain after an acoustic pulse leaves (should be ~0).
"""

from __future__ import annotations

import numpy as np

G = 1.4


# ----------------------------------------------------------------------------- state helpers
def prim2cons(r, u, v, w, p, g=G):
    E = p / (g - 1) + 0.5 * r * (u * u + v * v + w * w)
    return np.array([r, r * u, r * v, r * w, E])


def cons2prim(U, g=G):
    r = U[0]
    u = U[1] / r
    v = U[2] / r
    w = U[3] / r
    p = (g - 1) * (U[4] - 0.5 * r * (u * u + v * v + w * w))
    return r, u, v, w, p


def _phys_flux(r, un, vt1, vt2, p, H):
    return np.array([r * un, r * un * un + p, r * un * vt1, r * un * vt2, r * un * H])


# ----------------------------------------------------------------------------- numerical fluxes (normal frame)
def flux_roe(L, R, g=G):
    """Roe flux with Harten entropy fix. L, R: tuples (r, un, vt1, vt2, p) arrays."""
    rl, ul, vl, wl, pl = L
    rr, ur, vr, wr, pr = R
    Hl = g / (g - 1) * pl / rl + 0.5 * (ul**2 + vl**2 + wl**2)
    Hr = g / (g - 1) * pr / rr + 0.5 * (ur**2 + vr**2 + wr**2)
    sl, sr = np.sqrt(rl), np.sqrt(rr)
    u = (sl * ul + sr * ur) / (sl + sr)
    v = (sl * vl + sr * vr) / (sl + sr)
    w = (sl * wl + sr * wr) / (sl + sr)
    H = (sl * Hl + sr * Hr) / (sl + sr)
    q2 = u * u + v * v + w * w
    c = np.sqrt(np.maximum((g - 1) * (H - 0.5 * q2), 1e-12))
    r = sl * sr
    dr, du, dv, dw, dp = rr - rl, ur - ul, vr - vl, wr - wl, pr - pl
    a1 = (dp - r * c * du) / (2 * c * c)
    a2 = dr - dp / (c * c)
    a5 = (dp + r * c * du) / (2 * c * c)
    lam = [np.abs(u - c), np.abs(u), np.abs(u + c)]
    eps = 0.1 * c
    lam = [np.where(l < eps, (l * l + eps * eps) / (2 * eps), l) for l in lam]
    K1 = np.array([np.ones_like(u), u - c, v, w, H - u * c])
    K5 = np.array([np.ones_like(u), u + c, v, w, H + u * c])
    K2 = np.array([np.ones_like(u), u, v, w, 0.5 * q2])
    K3 = np.array([0 * u, 0 * u, np.ones_like(u), 0 * u, v])
    K4 = np.array([0 * u, 0 * u, 0 * u, np.ones_like(u), w])
    D = lam[0] * a1 * K1 + lam[1] * (a2 * K2 + r * dv * K3 + r * dw * K4) + lam[2] * a5 * K5
    return 0.5 * (_phys_flux(rl, ul, vl, wl, pl, Hl) + _phys_flux(rr, ur, vr, wr, pr, Hr)) - 0.5 * D


def flux_ausm_plus(L, R, g=G):
    """AUSM+ (Liou 1996) with common interface sound speed."""
    rl, ul, vl, wl, pl = L
    rr, ur, vr, wr, pr = R
    Hl = g / (g - 1) * pl / rl + 0.5 * (ul**2 + vl**2 + wl**2)
    Hr = g / (g - 1) * pr / rr + 0.5 * (ur**2 + vr**2 + wr**2)
    c = 0.5 * (np.sqrt(g * pl / rl) + np.sqrt(g * pr / rr))
    Ml, Mr = ul / c, ur / c

    def M4(M, s):
        return np.where(
            np.abs(M) >= 1, 0.5 * (M + s * np.abs(M)), s * 0.25 * (M + s) ** 2 + s * 0.125 * (M * M - 1) ** 2
        )

    def P5(M, s):
        return np.where(
            np.abs(M) >= 1,
            0.5 * (1 + s * np.sign(M)),
            0.25 * (M + s) ** 2 * (2 - s * M) + s * 0.1875 * M * (M * M - 1) ** 2,
        )

    m = M4(Ml, 1) + M4(Mr, -1)
    p = P5(Ml, 1) * pl + P5(Mr, -1) * pr
    PhiL = np.array([rl, rl * ul, rl * vl, rl * wl, rl * Hl]) * c
    PhiR = np.array([rr, rr * ur, rr * vr, rr * wr, rr * Hr]) * c
    F = 0.5 * m * (PhiL + PhiR) - 0.5 * np.abs(m) * (PhiR - PhiL)
    F[1] += p
    return F


def flux_hllc(L, R, g=G):
    rl, ul, vl, wl, pl = L
    rr, ur, vr, wr, pr = R
    cl, cr = np.sqrt(g * pl / rl), np.sqrt(g * pr / rr)
    El = pl / (g - 1) + 0.5 * rl * (ul**2 + vl**2 + wl**2)
    Er = pr / (g - 1) + 0.5 * rr * (ur**2 + vr**2 + wr**2)
    SL = np.minimum(ul - cl, ur - cr)
    SR = np.maximum(ul + cl, ur + cr)
    Sm = (pr - pl + rl * ul * (SL - ul) - rr * ur * (SR - ur)) / (rl * (SL - ul) - rr * (SR - ur))
    UL = np.array([rl, rl * ul, rl * vl, rl * wl, El])
    UR = np.array([rr, rr * ur, rr * vr, rr * wr, Er])
    FL = _phys_flux(rl, ul, vl, wl, pl, (El + pl) / rl)
    FR = _phys_flux(rr, ur, vr, wr, pr, (Er + pr) / rr)

    def star(r, u, v, w, p, E, S):
        f = r * (S - u) / (S - Sm)
        return np.array([f, f * Sm, f * v, f * w, f * (E / r + (Sm - u) * (Sm + p / (r * (S - u))))])

    ULs = star(rl, ul, vl, wl, pl, El, SL)
    URs = star(rr, ur, vr, wr, pr, Er, SR)
    return np.where(SL >= 0, FL, np.where(Sm >= 0, FL + SL * (ULs - UL), np.where(SR > 0, FR + SR * (URs - UR), FR)))


FLUXES = {"roe": flux_roe, "ausm+": flux_ausm_plus, "hllc": flux_hllc}


# ----------------------------------------------------------------------------- exact Riemann solver (Toro ch. 4)
def exact_riemann(WL, WR, x, t, x0=0.5, g=G):
    rl, ul, pl = WL
    rr, ur, pr = WR
    cl, cr = np.sqrt(g * pl / rl), np.sqrt(g * pr / rr)

    def f(p, rk, pk, ck):
        A, B = 2 / ((g + 1) * rk), (g - 1) / (g + 1) * pk
        if p > pk:
            return (p - pk) * np.sqrt(A / (p + B)), np.sqrt(A / (B + p)) * (1 - 0.5 * (p - pk) / (B + p))
        return 2 * ck / (g - 1) * ((p / pk) ** ((g - 1) / (2 * g)) - 1), (p / pk) ** (-(g + 1) / (2 * g)) / (rk * ck)

    p = max(1e-8, 0.5 * (pl + pr))
    for _ in range(100):
        fl, dl = f(p, rl, pl, cl)
        fr, dr = f(p, rr, pr, cr)
        pn = max(1e-10, p - (fl + fr + ur - ul) / (dl + dr))
        if abs(pn - p) < 1e-12 * p:
            p = pn
            break
        p = pn
    um = 0.5 * (ul + ur) + 0.5 * (f(p, rr, pr, cr)[0] - f(p, rl, pl, cl)[0])
    out = np.zeros((3, len(x)))
    for i, xi in enumerate(x):
        s = (xi - x0) / t
        if s <= um:  # left of contact
            if p > pl:
                SL = ul - cl * np.sqrt((g + 1) / (2 * g) * p / pl + (g - 1) / (2 * g))
                W = (
                    (rl, ul, pl)
                    if s < SL
                    else (rl * ((p / pl + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * p / pl + 1)), um, p)
                )
            else:
                cml = cl * (p / pl) ** ((g - 1) / (2 * g))
                SH, ST = ul - cl, um - cml
                if s < SH:
                    W = (rl, ul, pl)
                elif s > ST:
                    W = (rl * (p / pl) ** (1 / g), um, p)
                else:
                    c = 2 / (g + 1) * (cl + (g - 1) / 2 * (ul - s))
                    u = 2 / (g + 1) * (cl + (g - 1) / 2 * ul + s)
                    W = (rl * (c / cl) ** (2 / (g - 1)), u, pl * (c / cl) ** (2 * g / (g - 1)))
        else:
            if p > pr:
                SR = ur + cr * np.sqrt((g + 1) / (2 * g) * p / pr + (g - 1) / (2 * g))
                W = (
                    (rr, ur, pr)
                    if s > SR
                    else (rr * ((p / pr + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * p / pr + 1)), um, p)
                )
            else:
                cmr = cr * (p / pr) ** ((g - 1) / (2 * g))
                SH, ST = ur + cr, um + cmr
                if s > SH:
                    W = (rr, ur, pr)
                elif s < ST:
                    W = (rr * (p / pr) ** (1 / g), um, p)
                else:
                    c = 2 / (g + 1) * (cr - (g - 1) / 2 * (ur - s))
                    u = 2 / (g + 1) * (-cr + (g - 1) / 2 * ur + s)
                    W = (rr * (c / cr) ** (2 / (g - 1)), u, pr * (c / cr) ** (2 * g / (g - 1)))
        out[:, i] = W
    return out, p, um


# ----------------------------------------------------------------------------- 3-D structured solver
def _limiter(a, b, kind="vanleer"):
    if kind == "minmod":
        return np.where(a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)
    return np.where(a * b > 0, 2 * a * b / (a + b + 1e-300), 0.0)


class Euler3D:
    """Cell-centred FV on a uniform Cartesian box; 2 ghost layers; transmissive or periodic boundaries per axis."""

    def __init__(self, shape, lengths, flux="roe", limiter="vanleer", bc=("transmissive",) * 3, g=G):
        self.n = tuple(shape)
        self.h = [L / n for L, n in zip(lengths, shape)]
        self.flux = FLUXES[flux]
        self.lim = limiter
        self.bc = bc
        self.g = g

    def centers(self, axis):
        return (np.arange(self.n[axis]) + 0.5) * self.h[axis]

    def _ghost(self, W):
        for ax in range(3):
            pad = [(0, 0)] * 4
            pad[ax + 1] = (2, 2)
            W = np.pad(W, pad, mode="wrap" if self.bc[ax] == "periodic" else "edge")
        return W

    def residual(self, U):
        r, u, v, w, p = cons2prim(U, self.g)
        W = self._ghost(np.array([r, u, v, w, p]))
        dU = np.zeros_like(U)
        for ax in range(3):
            if self.n[ax] == 1:
                continue
            sl = lambda a, b: tuple(
                [slice(None)]
                + [
                    slice(a, W.shape[k + 1] - b if b else None) if k == ax else slice(2, W.shape[k + 1] - 2)
                    for k in range(3)
                ]
            )
            Wm, W0, Wp, Wpp = W[sl(0, 3)], W[sl(1, 2)], W[sl(2, 1)], W[sl(3, 0)]
            WL = W0 + 0.5 * _limiter(W0 - Wm, Wp - W0, self.lim)
            WR = Wp - 0.5 * _limiter(Wp - W0, Wpp - Wp, self.lim)
            perm = [0, 1 + ax] + [1 + k for k in range(3) if k != ax] + [4]
            F = self.flux(tuple(WL[perm]), tuple(WR[perm]), self.g)
            inv = np.argsort(perm)
            F = F[inv]
            idx = [slice(None)] * 4
            hi = list(idx)
            lo = list(idx)
            hi[ax + 1] = slice(1, None)
            lo[ax + 1] = slice(0, -1)
            dU -= (F[tuple(hi)] - F[tuple(lo)]) / self.h[ax]
        return dU

    def dt(self, U, cfl):
        r, u, v, w, p = cons2prim(U, self.g)
        c = np.sqrt(self.g * p / r)
        s = sum((np.abs(q) + c) / h for q, h, n in zip((u, v, w), self.h, self.n) if n > 1)
        return cfl / s.max()

    def run(self, U, t_end, cfl=0.5):
        t = 0.0
        while t < t_end - 1e-14:
            dt = min(self.dt(U, cfl), t_end - t)
            U1 = U + dt * self.residual(U)
            U = 0.5 * (U + U1 + dt * self.residual(U1))
            t += dt
        return U


def sod_3d(axis=0, n=200, flux="roe", t=0.2):
    shape = [2, 2, 2]
    shape[axis] = n
    L = [2 / n * 2] * 3
    L[axis] = 1.0
    s = Euler3D(shape, L, flux=flux)
    x = s.centers(axis)
    xs = x.reshape([-1 if k == axis else 1 for k in range(3)]) * np.ones(shape)
    r = np.where(xs < 0.5, 1.0, 0.125)
    p = np.where(xs < 0.5, 1.0, 0.1)
    z = 0 * r
    U = s.run(prim2cons(r, z, z, z, p), t)
    rho = cons2prim(U)[0]
    rho_line = rho.mean(axis=tuple(k for k in range(3) if k != axis))
    ex, _, _ = exact_riemann((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), x, t)
    return x, rho_line, ex[0], float(np.mean(np.abs(rho_line - ex[0])))


# ----------------------------------------------------------------------------- 1-D dual-time BDF2 with local pseudo time step
def _res1d(U, h, kind="roe", periodic=True, limiter=True):
    r, u, v, w, p = cons2prim(np.vstack([U[:2], 0 * U[:1], 0 * U[:1], U[2:]]))
    W = np.array([r, u, p])
    W = np.pad(W, ((0, 0), (2, 2)), mode="wrap" if periodic else "edge")
    d1 = W[:, 1:-2] - W[:, :-3]
    d2 = W[:, 2:-1] - W[:, 1:-2]
    d3 = W[:, 3:] - W[:, 2:-1]
    if limiter:
        WL = W[:, 1:-2] + 0.5 * _limiter(d1, d2)
        WR = W[:, 2:-1] - 0.5 * _limiter(d2, d3)
    else:  # kappa = 1/3 upwind-biased (third-order on smooth data)
        WL = W[:, 1:-2] + (d1 + 2 * d2) / 6
        WR = W[:, 2:-1] - (2 * d2 + d3) / 6
    z = 0 * WL[0]
    F = FLUXES[kind]((WL[0], WL[1], z, z, WL[2]), (WR[0], WR[1], z, z, WR[2]))
    F = F[[0, 1, 4]]
    return -(F[:, 1:] - F[:, :-1]) / h


def dual_time_bdf2_1d(U0, h, dt, nsteps, cfl_tau=0.9, tol=1e-9, max_inner=400, kind="roe"):
    """Physical BDF2 (BDF1 first step); each step solved by pseudo-time marching dU/dtau = R*(U) with
    explicit 3-stage RK and a LOCAL pseudo time step dtau_i = cfl*h/(|u_i|+c_i) limited by the dual-time term."""
    Un, Unm1 = U0.copy(), None
    inner_counts = []
    for k in range(nsteps):
        U = Un.copy()
        for it in range(max_inner):

            def Rstar(V):
                if Unm1 is None:
                    return _res1d(V, h, kind, limiter=False) - (V - Un) / dt
                return _res1d(V, h, kind, limiter=False) - (3 * V - 4 * Un + Unm1) / (2 * dt)

            r = U[0]
            u = U[1] / r
            p = 0.4 * (U[2] - 0.5 * r * u * u)
            c = np.sqrt(G * p / r)
            dtau = cfl_tau * h / (np.abs(u) + c)
            dtau = dtau / (1 + 1.5 * dtau / dt)  # point-implicit treatment of the physical-time term
            R0 = Rstar(U)
            U1 = U + dtau * R0
            U2 = 0.75 * U + 0.25 * (U1 + dtau * Rstar(U1))
            U = U / 3 + 2 / 3 * (U2 + dtau * Rstar(U2))
            if np.abs(R0).max() < tol:
                break
        inner_counts.append(it + 1)
        Unm1, Un = Un, U
    return Un, inner_counts


def entropy_wave_test(n, cfl_phys=4.0, t_end=1.0):
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h
    r = 1 + 0.2 * np.sin(2 * np.pi * x)
    u = np.ones(n)
    p = np.ones(n)
    U0 = np.array([r, r * u, p / 0.4 + 0.5 * r * u * u])
    dt0 = cfl_phys * h / (1 + np.sqrt(G))
    ns = int(np.ceil(t_end / dt0))
    dt = t_end / ns
    U, inner = dual_time_bdf2_1d(U0, h, dt, ns)
    exact = 1 + 0.2 * np.sin(2 * np.pi * (x - t_end))
    return float(np.sqrt(np.mean((U[0] - exact) ** 2))), ns, int(np.mean(inner))


# ----------------------------------------------------------------------------- quasi-1-D nozzle with local time stepping
def steady_nozzle(n=80, local=True, max_iter=40000, tol=1e-9, cfl=0.8):
    """Subsonic isentropic convergent-divergent nozzle A(x)=1+2(x-0.5)^2 on a STRETCHED grid, total conditions
    p0=1, rho0=1 at the inlet, static exit pressure pe=0.95. Returns (x, M, iterations, converged)."""
    s = np.linspace(0, 1, n + 1)
    xf = 0.5 * (1 - np.cos(np.pi * s))  # clustered at the ends
    xc = 0.5 * (xf[1:] + xf[:-1])
    dx = np.diff(xf)
    A = lambda x: 1 + 2 * (x - 0.5) ** 2
    Af, Ac = A(xf), A(xc)
    dAdx = 4 * (xc - 0.5)
    pe, p0, r0 = 0.95, 1.0, 1.0
    U = np.array([np.ones(n), 0.1 * np.ones(n), 1 / 0.4 + 0.005 * np.ones(n)])

    def ghosts(U):
        r, m, E = U
        u = m / r
        0.4 * (E - 0.5 * r * u * u)
        ui = max(u[0], 1e-6)
        c0 = np.sqrt(G * p0 / r0)  # inlet: total conditions + extrapolated velocity
        T = 1 - 0.2 * ui * ui / c0**2
        pin = p0 * T**3.5
        rin = r0 * T**2.5
        Wl = (rin, ui, pin)
        Wr = (r[-1], u[-1], pe)
        return Wl, Wr

    for it in range(max_iter):
        r, m, E = U
        u = m / r
        p = 0.4 * (E - 0.5 * r * u * u)
        Wl, Wr = ghosts(U)
        rr = np.concatenate([[Wl[0]], r, [Wr[0]]])
        uu = np.concatenate([[Wl[1]], u, [Wr[1]]])
        pp = np.concatenate([[Wl[2]], p, [Wr[2]]])
        z = 0 * rr[:-1]
        F = flux_roe((rr[:-1], uu[:-1], z, z, pp[:-1]), (rr[1:], uu[1:], z, z, pp[1:]))[[0, 1, 4]]
        R = -(Af[1:] * F[:, 1:] - Af[:-1] * F[:, :-1]) / (Ac * dx)
        R[1] += p * dAdx / Ac
        c = np.sqrt(G * p / r)
        dtl = cfl * dx / (np.abs(u) + c)
        dt = dtl if local else dtl.min()
        U = U + dt * R
        if np.abs(R[0]).max() < tol:
            break
    r, m, E = U
    u = m / r
    p = 0.4 * (E - 0.5 * r * u * u)
    return xc, u / np.sqrt(G * p / r), p, it + 1, bool(np.abs(R[0]).max() < tol)


def area_mach_exact(xc, pe=0.95):
    from scipy.optimize import brentq

    Me = np.sqrt(5 * ((1 / pe) ** (1 / 3.5) - 1))
    f = lambda M: (1 / M) * ((1 + 0.2 * M * M) / 1.2) ** 3
    Astar = (1 + 2 * 0.25) / f(Me)
    A = 1 + 2 * (xc - 0.5) ** 2
    return np.array([brentq(lambda M: f(M) * Astar - a, 1e-6, 0.999) for a in A])


# ----------------------------------------------------------------------------- characteristic far-field (non-reflecting) BC
def characteristic_ghost(r, u, p, rinf, uinf, pinf, side):
    """Riemann-invariant boundary: outgoing invariant taken from the interior, incoming from the far field."""
    c, cinf = np.sqrt(G * p / r), np.sqrt(G * pinf / rinf)
    Rp_int, Rm_int = u + 2 * c / 0.4, u - 2 * c / 0.4
    Rp_inf, Rm_inf = uinf + 2 * cinf / 0.4, uinf - 2 * cinf / 0.4
    if side == "right":  # subsonic: R+ out (interior), R- in (far field)
        Rp, Rm = Rp_int, Rm_inf
    else:
        Rp, Rm = Rp_inf, Rm_int
    ub = 0.5 * (Rp + Rm)
    cb = 0.1 * (Rp - Rm)
    s = p / r**G if (ub > 0) == (side == "right") else pinf / rinf**G  # entropy from upwind side
    rb = (cb * cb / (G * s)) ** (1 / 0.4)
    return rb, ub, rb * cb * cb / G


def acoustic_exit_test(n=200, bc="characteristic", t_end=1.2):
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h
    eps = 1e-3
    pert = eps * np.exp(-(((x - 0.5) / 0.05) ** 2))
    r = 1 + pert
    p = 1 / G + G * pert / G * 1.0
    c0 = 1.0
    p = 1 / G + pert
    u = pert / (1.0 * c0) * 0  # pressure pulse splitting into two acoustic waves
    U = np.array([r, r * u, p / 0.4 + 0.5 * r * u * u])
    e0 = None
    t = 0.0

    def energy(U):
        rr, m, E = U
        uu = m / rr
        pp = 0.4 * (E - 0.5 * rr * uu * uu)
        return float(np.sum((pp - 1 / G) ** 2 + (uu) ** 2 + (rr - 1) ** 2) * h)

    e0 = energy(U)
    while t < t_end - 1e-12:
        rr, m, E = U
        uu = m / rr
        pp = 0.4 * (E - 0.5 * rr * uu * uu)
        dt = min(0.5 * h / (np.abs(uu) + np.sqrt(G * pp / rr)).max(), t_end - t)
        if bc == "characteristic":
            gl = characteristic_ghost(rr[0], uu[0], pp[0], 1.0, 0.0, 1 / G, "left")
            gr = characteristic_ghost(rr[-1], uu[-1], pp[-1], 1.0, 0.0, 1 / G, "right")
        else:  # reflecting wall
            gl = (rr[0], -uu[0], pp[0])
            gr = (rr[-1], -uu[-1], pp[-1])
        R = np.concatenate([[gl[0]], rr, [gr[0]]])
        Uu = np.concatenate([[gl[1]], uu, [gr[1]]])
        P = np.concatenate([[gl[2]], pp, [gr[2]]])
        z = 0 * R[:-1]
        F = flux_roe((R[:-1], Uu[:-1], z, z, P[:-1]), (R[1:], Uu[1:], z, z, P[1:]))[[0, 1, 4]]
        U = U - dt / h * (F[:, 1:] - F[:, :-1])
        t += dt
    return energy(U) / e0


# ----------------------------------------------------------------------------- verification
def verify() -> dict:
    out = {}
    for fl in ("roe", "ausm+", "hllc"):
        _, _, _, e = sod_3d(0, 200, fl)
        out[f"sod_L1_{fl}_x"] = round(e, 5)
    _, _, _, ey = sod_3d(2, 200, "roe")
    out["sod_L1_roe_z"] = round(ey, 5)
    _, pstar, ustar = exact_riemann((1, 0, 1), (0.125, 0, 0.1), np.array([0.5]), 0.2)
    out["exact_pstar"] = round(pstar, 5)
    out["exact_ustar"] = round(ustar, 5)
    e1, ns1, in1 = entropy_wave_test(40)
    e2, ns2, in2 = entropy_wave_test(80)
    out["dual_time"] = {
        "err_n40": e1,
        "err_n80": e2,
        "order": float(np.log2(e1 / e2)),
        "steps": [ns1, ns2],
        "mean_inner": [in1, in2],
    }
    xc, M, p, it_l, ok_l = steady_nozzle(local=True)
    _, Mg, _, it_g, ok_g = steady_nozzle(local=False, max_iter=it_l * 3)
    Mex = area_mach_exact(xc)
    x40, M40, _, _, _ = steady_nozzle(n=40)
    e40 = float(np.abs(M40 - area_mach_exact(x40)).max())
    out["nozzle"] = {
        "iters_local": it_l,
        "converged_local": ok_l,
        "iters_global_cap": it_g,
        "converged_global": ok_g,
        "max_M_err_n80": float(np.abs(M - Mex).max()),
        "max_M_err_n40": e40,
    }
    out["acoustic_energy_left_char"] = acoustic_exit_test(bc="characteristic")
    out["acoustic_energy_left_wall"] = acoustic_exit_test(bc="wall")
    out["pass"] = (
        all(out[f"sod_L1_{f}_x"] < 0.006 for f in ("roe", "ausm+", "hllc"))
        and abs(out["sod_L1_roe_z"] - out["sod_L1_roe_x"]) < 1e-9
        and abs(pstar - 0.30313) < 1e-4
        and abs(ustar - 0.92745) < 1e-4
        and out["dual_time"]["order"] > 1.7
        and e2 < 1e-2
        and ok_l
        and (not ok_g)
        and out["nozzle"]["max_M_err_n80"] < 0.02
        and e40 / out["nozzle"]["max_M_err_n80"] > 1.6
        and out["acoustic_energy_left_char"] < 1e-3
        and out["acoustic_energy_left_wall"] > 0.3
    )
    return out
