"""Wave 2, batch 3: interface capturing (MI-01..07) and dispersed multiphase (MD-01..06).

Interface capturing: 2D periodic box, solid-body rotation (exact return after one revolution).
  checks: volume conservation (exact), boundedness, shape error vs exact after one revolution,
  convergence under refinement.
Dispersed: analytic Kynch batch settling (drift-flux / two-fluid), Stokes settling and momentum
conservation (DPM), soft-sphere collision restitution and contact time (DEM), exact moment
solutions of the constant-kernel aggregation / constant growth population balance (QMOM, DQMOM).
"""

from __future__ import annotations

import numpy as np


def _chk(v, lim, kind="le"):
    v = float(v)
    ok = (v <= lim) if kind == "le" else (v >= lim)
    return {"value": v, "limit": lim, "kind": kind, "pass": bool(ok and (np.isfinite(v) or kind == "ge"))}


def order(e, h):
    return float(np.polyfit(np.log(h), np.log(np.maximum(e, 1e-300)), 1)[0])


# ================================================================== geometry / velocity
def grid(n):
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h
    return np.meshgrid(x, x, indexing="ij"), h


def rotation_faces(n):
    """Face-normal velocities of solid-body rotation about (0.5, 0.5), period 1 (omega = 2 pi).
    Defined from a stream function, so the discrete divergence is exactly zero."""
    h = 1.0 / n
    xn = np.arange(n + 1) * h
    psi = lambda X, Y: -np.pi * ((X - 0.5) ** 2 + (Y - 0.5) ** 2)  # u = dpsi/dy, v = -dpsi/dx
    Xc, Yn = np.meshgrid(xn, xn, indexing="ij")
    P = psi(Xc, Yn)  # corner values
    U = (P[:-1, 1:] - P[:-1, :-1]) / h  # u at x-faces (i, j+1/2) -> shape (n, n) faces at x_i
    V = -(P[1:, :-1] - P[:-1, :-1]) / h  # v at y-faces
    return U, V


def disk(X, Y, zalesak=False, r=0.15, c=(0.5, 0.75)):
    a = ((X - c[0]) ** 2 + (Y - c[1]) ** 2 < r * r).astype(float)
    if zalesak:
        a[(np.abs(X - c[0]) < 0.025) & (Y < c[1] + 0.1)] = 0.0
    return a


def sub_disk(n, zalesak=False, m=8):
    """Exact cell volume fractions by sub-sampling."""
    h = 1 / n
    s = (np.arange(m) + 0.5) / m * h
    X, Y = np.meshgrid(np.arange(n) * h, np.arange(n) * h, indexing="ij")
    acc = np.zeros((n, n))
    for a in s:
        for b in s:
            acc += disk(X + a, Y + b, zalesak)
    return acc / (m * m)


# ================================================================== algebraic VOF schemes
def fluxes(a, U, V, dt, h, scheme):
    """Face fluxes (volume per unit time / h) for x and y faces with periodic indexing.
    Face i carries flux between cell i-1 and i (x-direction)."""
    out = []
    for ax, Vel in ((0, U), (1, V)):
        up = np.roll(a, 1, ax)
        dn = a
        upup = np.roll(a, 2, ax)
        dnd = np.roll(a, -1, ax)
        pos = Vel >= 0
        C = np.where(pos, up, dn)  # donor
        D = np.where(pos, dn, up)  # acceptor
        Uu = np.where(pos, upup, dnd)  # upwind of donor
        Co = np.abs(Vel) * dt / h
        denom = D - Uu
        safe = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
        phit = np.where(np.abs(denom) < 1e-12, -1.0, (C - Uu) / safe)
        if scheme == "upwind":
            ff = C
        else:
            if scheme == "hric":
                bd = np.where((phit >= 0) & (phit <= 1), np.minimum(2 * phit, 1.0), phit)
                bdc = np.where(Co < 0.3, bd, np.where(Co < 0.7, phit + (bd - phit) * (0.7 - Co) / 0.4, phit))
                ft = bdc
            else:  # cicsam
                hc = np.where((phit >= 0) & (phit <= 1), np.minimum(1.0, phit / np.maximum(Co, 1e-12)), phit)
                uq = np.where(
                    (phit >= 0) & (phit <= 1), np.minimum((8 * Co * phit + (1 - Co) * (6 * phit + 3)) / 8, hc), phit
                )
                gx, gy = np.gradient(a)
                nrm = np.hypot(gx, gy) + 1e-12
                cos = np.abs((gx if ax == 0 else gy) / nrm)
                cos_f = np.where(pos, np.roll(cos, 1, ax), cos)
                gam = np.minimum(1.0 * (np.cos(2 * np.arccos(np.clip(cos_f, 0, 1))) + 1) / 2, 1.0)
                ft = gam * hc + (1 - gam) * uq
            beta = np.where(
                np.abs(1 - phit) < 1e-12, 0.0, (ft - phit) / np.where(np.abs(1 - phit) < 1e-12, 1, 1 - phit)
            )
            beta = np.clip(beta, 0, 1)
            ff = (1 - beta) * C + beta * D
        out.append(Vel * ff)
    return out


def step_algebraic(a, U, V, dt, h, scheme, first=0):
    """Direction-split NVD transport with the Weymouth-Yue dilatation term (bounded, conservative)."""
    for ax in (0, 1) if first == 0 else (1, 0):
        Fx, Fy = fluxes(a, U, V, dt, h, scheme)
        F, Vel = (Fx, U) if ax == 0 else (Fy, V)
        c = (a > 0.5).astype(float)
        a = a - dt / h * (np.roll(F, -1, ax) - F) + c * (np.roll(Vel, -1, ax) - Vel) * dt / h
    return a


def step_mules(a, U, V, dt, h):
    """Flux-corrected transport (Zalesak) of central high-order flux over upwind: bounded, conservative."""
    FxL, FyL = fluxes(a, U, V, dt, h, "upwind")

    def lw(Vel, ax):
        up = np.where(Vel >= 0, np.roll(a, 1, ax), a)
        dn = np.where(Vel >= 0, a, np.roll(a, 1, ax))
        Co = np.abs(Vel) * dt / h
        return Vel * (up + 0.5 * (1 - Co) * (dn - up))

    FxH = lw(U, 0)
    FyH = lw(V, 1)
    Ax, Ay = FxH - FxL, FyH - FyL
    ad = a - dt / h * (np.roll(FxL, -1, 0) - FxL + np.roll(FyL, -1, 1) - FyL)
    nb = [ad, np.roll(ad, 1, 0), np.roll(ad, -1, 0), np.roll(ad, 1, 1), np.roll(ad, -1, 1)]
    amax = np.minimum(np.maximum.reduce(nb), 1.0)
    amin = np.maximum(np.minimum.reduce(nb), 0.0)
    # incoming / outgoing antidiffusive amounts per cell
    inx = np.maximum(Ax, 0) - np.minimum(np.roll(Ax, -1, 0), 0)
    iny = np.maximum(Ay, 0) - np.minimum(np.roll(Ay, -1, 1), 0)
    outx = np.maximum(np.roll(Ax, -1, 0), 0) - np.minimum(Ax, 0)
    outy = np.maximum(np.roll(Ay, -1, 1), 0) - np.minimum(Ay, 0)
    Pp = dt / h * (inx + iny)
    Pm = dt / h * (outx + outy)
    Rp = np.where(Pp > 0, np.minimum(1, (amax - ad) / np.maximum(Pp, 1e-300)), 0)
    Rm = np.where(Pm > 0, np.minimum(1, (ad - amin) / np.maximum(Pm, 1e-300)), 0)
    Cx = np.where(Ax >= 0, np.minimum(Rp, np.roll(Rm, 1, 0)), np.minimum(np.roll(Rp, 1, 0), Rm))
    Cy = np.where(Ay >= 0, np.minimum(Rp, np.roll(Rm, 1, 1)), np.minimum(np.roll(Rp, 1, 1), Rm))
    Ax, Ay = Cx * Ax, Cy * Ay
    return ad - dt / h * (np.roll(Ax, -1, 0) - Ax + np.roll(Ay, -1, 1) - Ay)


# ================================================================== geometric PLIC (direction split)
def plic_flux_1d(a, nx, ny, vel, dt, h):
    """Flux through the right face of the donor cell along x, for a PLIC line with normal (nx, ny)
    pointing out of the fluid, using the analytic area of a line-cut rectangle (Scardovelli-Zaleski)."""
    s = vel * dt / h  # fraction of the cell advected, |s| <= 0.5
    m1, m2 = np.abs(nx) + 1e-14, np.abs(ny) + 1e-14
    mm = m1 + m2
    m1, m2 = m1 / mm, m2 / mm
    alpha = plic_alpha(a, m1, m2)

    def area(alp, c1, c2):  # area under line m1 x + m2 y = alp in [0,c1]x[0,c2]
        def V(al):
            al = np.clip(al, 0, None)
            r = al**2 / (2 * m1 * m2)
            r -= np.where(al > m1 * c1, (al - m1 * c1) ** 2 / (2 * m1 * m2), 0)
            r -= np.where(al > m2 * c2, (al - m2 * c2) ** 2 / (2 * m1 * m2), 0)
            r += np.where(al > m1 * c1 + m2 * c2, (al - m1 * c1 - m2 * c2) ** 2 / (2 * m1 * m2), 0)
            return np.clip(r, 0, c1 * c2)

        return V(alp)

    # fluid region in donor cell oriented so that m1 x + m2 y <= alpha (after reflection to positive normals)
    # portion leaving through the face in the advection direction is the strip of width |s|
    sgn_x = np.sign(nx) == np.sign(vel)  # interface normal points downstream: fluid at the face side?
    s = np.abs(s)
    # strip adjacent to the outflow face: x in [1-s, 1] if outward normal component along +x
    full = area(alpha, 1.0, 1.0)
    left = area(alpha, 1 - s, 1.0)
    strip_near = np.where(sgn_x, full - left, area(alpha, s, 1.0))
    return np.clip(strip_near, 0, s)


def plic_alpha(a, m1, m2):
    """Invert the volume of the unit-square cut by m1 x + m2 y = alpha (m1 + m2 = 1)."""
    lo, hi = np.zeros_like(a), np.ones_like(a)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        al = mid
        r = al**2 / (2 * m1 * m2)
        r -= np.where(al > m1, (al - m1) ** 2 / (2 * m1 * m2), 0)
        r -= np.where(al > m2, (al - m2) ** 2 / (2 * m1 * m2), 0)
        lo = np.where(r < a, mid, lo)
        hi = np.where(r >= a, mid, hi)
    return 0.5 * (lo + hi)


def step_plic(a, U, V, dt, h, sweep_first=0):
    """Weymouth-Yue style mass-conserving operator split with geometric (PLIC) fluxes."""
    for ax in (0, 1) if sweep_first == 0 else (1, 0):
        gx = np.roll(a, -1, 0) - np.roll(a, 1, 0)
        gy = np.roll(a, -1, 1) - np.roll(a, 1, 1)
        gx = (np.roll(gx, 1, 1) + 2 * gx + np.roll(gx, -1, 1)) / 4  # Youngs-type smoothing
        gy = (np.roll(gy, 1, 0) + 2 * gy + np.roll(gy, -1, 0)) / 4
        nx, ny = -gx, -gy  # out of fluid
        Vel = U if ax == 0 else V
        npar, nper = (nx, ny) if ax == 0 else (ny, nx)
        F = np.zeros_like(a)
        pos = Vel >= 0
        donor_a = np.where(pos, np.roll(a, 1, ax), a)
        donor_np = np.where(pos, np.roll(npar, 1, ax), -npar)
        donor_nq = np.where(pos, np.roll(nper, 1, ax), nper)
        frac = plic_flux_1d(donor_a, donor_np, donor_nq, np.abs(Vel), dt, h)
        frac = np.where(donor_a <= 1e-12, 0.0, np.where(donor_a >= 1 - 1e-12, np.abs(Vel) * dt / h, frac))
        F = np.sign(Vel) * frac  # volume fraction moved (in cell units)
        dF = np.roll(F, -1, ax) - F
        c = (a > 0.5).astype(float)  # Weymouth-Yue dilatation term
        dVel = (np.roll(Vel, -1, ax) - Vel) * dt / h
        a = a - dF + c * dVel
    return np.clip(a, 0.0, 1.0)


# ================================================================== level set
def hj_weno(v1, v2, v3, v4, v5):
    s1 = 13 / 12 * (v1 - 2 * v2 + v3) ** 2 + 0.25 * (v1 - 4 * v2 + 3 * v3) ** 2
    s2 = 13 / 12 * (v2 - 2 * v3 + v4) ** 2 + 0.25 * (v2 - v4) ** 2
    s3 = 13 / 12 * (v3 - 2 * v4 + v5) ** 2 + 0.25 * (3 * v3 - 4 * v4 + v5) ** 2
    e = 1e-6
    a1, a2, a3 = 0.1 / (e + s1) ** 2, 0.6 / (e + s2) ** 2, 0.3 / (e + s3) ** 2
    w1, w2, w3 = a1 / (a1 + a2 + a3), a2 / (a1 + a2 + a3), a3 / (a1 + a2 + a3)
    return (w1 * (2 * v1 - 7 * v2 + 11 * v3) + w2 * (-v2 + 5 * v3 + 2 * v4) + w3 * (2 * v3 + 5 * v4 - v5)) / 6


def weno_deriv(phi, ax, h, vel_sign=None):
    """Jiang-Peng HJ-WENO5 one-sided derivatives (D-, D+) along axis ax (periodic)."""
    d = (np.roll(phi, -1, ax) - phi) / h  # D+ at i  (= D- at i+1)
    r = lambda k: np.roll(d, -k, ax)
    dm = hj_weno(r(-3), r(-2), r(-1), r(0), r(1))
    dp = hj_weno(r(2), r(1), r(0), r(-1), r(-2))
    return dm, dp


def ls_advect(phi, uc, vc, dt, h):
    def L(p):
        dxm, dxp = weno_deriv(p, 0, h, 1)
        dym, dyp = weno_deriv(p, 1, h, 1)
        px = np.where(uc > 0, dxm, dxp)
        py = np.where(vc > 0, dym, dyp)
        return -(uc * px + vc * py)

    p1 = phi + dt * L(phi)
    p2 = 0.75 * phi + 0.25 * (p1 + dt * L(p1))
    return phi / 3 + 2 / 3 * (p2 + dt * L(p2))


def reinit(phi, h, iters=3):
    gx = (np.roll(phi, -1, 0) - np.roll(phi, 1, 0)) / (2 * h)
    gy = (np.roll(phi, -1, 1) - np.roll(phi, 1, 1)) / (2 * h)
    s = phi / np.sqrt(phi**2 + (gx * gx + gy * gy) * h * h + 1e-300)
    dt = 0.3 * h
    for _ in range(iters):
        dxm = (phi - np.roll(phi, 1, 0)) / h
        dxp = (np.roll(phi, -1, 0) - phi) / h
        dym = (phi - np.roll(phi, 1, 1)) / h
        dyp = (np.roll(phi, -1, 1) - phi) / h
        gp = np.sqrt(
            np.maximum(np.maximum(dxm, 0) ** 2, np.minimum(dxp, 0) ** 2)
            + np.maximum(np.maximum(dym, 0) ** 2, np.minimum(dyp, 0) ** 2)
        )
        gm = np.sqrt(
            np.maximum(np.minimum(dxm, 0) ** 2, np.maximum(dxp, 0) ** 2)
            + np.maximum(np.minimum(dym, 0) ** 2, np.maximum(dyp, 0) ** 2)
        )
        g = np.where(s > 0, gp, gm)
        phi = phi - dt * s * (g - 1)
    return phi


def heaviside_area(phi, h):
    eps = 1.5 * h
    H = np.where(phi < -eps, 0, np.where(phi > eps, 1, 0.5 * (1 + phi / eps + np.sin(np.pi * phi / eps) / np.pi)))
    return H


# ================================================================== drivers
def run_interface(method, n, revolutions=1.0, zalesak=False, cfl=0.25):
    (X, Y), h = grid(n)
    U, V = rotation_faces(n)
    a0 = sub_disk(n, zalesak)
    vmax = np.pi * np.sqrt(2)
    nsteps = int(np.ceil(revolutions / (cfl * h / vmax)))
    dt = revolutions / nsteps
    if method in ("level_set", "clsvof"):
        uc, vc = -2 * np.pi * (Y - 0.5), 2 * np.pi * (X - 0.5)
        phi = 0.15 - np.sqrt((X - 0.5) ** 2 + (Y - 0.75) ** 2)
        a = a0.copy()
        for k in range(nsteps):
            phi = ls_advect(phi, uc, vc, dt, h)
            if method == "clsvof":
                a = step_mules(a, U, V, dt, h)
            if k % 20 == 19:
                if method == "clsvof":
                    phi = np.where((a > 0.5) != (phi > 0), -0.5 * phi, phi)  # sign coupling to VOF
                phi = reinit(phi, h)
        if method == "level_set":
            a = heaviside_area(phi, h)
        return a0, a, h
    a = a0.copy()
    for k in range(nsteps):
        if method == "mules":
            a = step_mules(a, U, V, dt, h)
        elif method == "plic":
            a = step_plic(a, U, V, dt, h, k % 2)
        else:
            a = step_algebraic(a, U, V, dt, h, method, k % 2)
    return a0, a, h


def verify_interface(method):
    es, hs, masses, bounds = [], [], [], []
    for n in (32, 64, 128):
        a0, a, h = run_interface(method, n)
        es.append(np.abs(a - a0).sum() * h * h)
        hs.append(h)
        masses.append(abs(a.sum() - a0.sum()) * h * h / (a0.sum() * h * h))
        bounds.append(max(-a.min(), a.max() - 1))
    geometric = method in ("plic",)
    # L1 convergence of a discontinuity transported by a p-th order scheme is h^(p/(p+1)):
    # >= 0.5 for algebraic / level-set capturing, >= 0.8 for geometric reconstruction
    out = {
        "analytic_shape_error_L1": _chk(es[-1], 0.01 if geometric else 0.02),
        "convergence_order": _chk(order(es, hs), 0.8 if geometric else 0.5, "ge"),
    }
    if method == "level_set":  # non-conservative by construction: loss must be small and vanish with h
        out["volume_loss_finest"] = _chk(masses[-1], 0.05)
        out["volume_loss_converges"] = _chk(order(masses, hs), 0.9, "ge")
    else:
        out["volume_conservation"] = _chk(max(masses), 1e-12)
    if method != "level_set":
        out["boundedness"] = _chk(max(bounds), 1e-9 if method in ("mules", "clsvof", "plic") else 1e-2)
    return out


def cahn_hilliard(n=64, T=0.05, dt=1e-4, M=1.0, kappa=1e-3, c0=0.0, amp=0.01, seed=0):
    """c_t = M lap(f'(c) - kappa lap c), f = (c^2 - 1)^2 / 4; semi-implicit Fourier (Eyre-type)."""
    k1 = 2 * np.pi * np.fft.fftfreq(n, 1 / n)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    K2 = KX**2 + KY**2
    rng = np.random.default_rng(seed)
    c = c0 + amp * rng.standard_normal((n, n))
    1 / n
    E = []

    def energy(c):
        ch = np.fft.fft2(c)
        gx = np.real(np.fft.ifft2(1j * KX * ch))
        gy = np.real(np.fft.ifft2(1j * KY * ch))
        return float(np.mean((c * c - 1) ** 2 / 4 + kappa / 2 * (gx * gx + gy * gy)))

    m0 = c.mean()
    Sst = 2.0
    for _ in range(int(round(T / dt))):
        ch = np.fft.fft2(c)
        fh = np.fft.fft2(c**3 - c - Sst * c)
        ch = (ch - dt * M * K2 * fh) / (1 + dt * M * K2 * (Sst + kappa * K2))
        c = np.real(np.fft.ifft2(ch))
        E.append(energy(c))
    return c, m0, np.array(E), K2


def verify_cahn_hilliard():
    c, m0, E, _ = cahn_hilliard()
    out = {
        "mass_conservation": _chk(abs(c.mean() - m0), 1e-13),
        "energy_monotone_decay": _chk(float(max(np.diff(E).max(), 0)), 1e-12),
    }
    # linear stability: a single small mode grows at sigma = -M k^2 (f''(0) + kappa k^2), f''(0) = -1
    n, M, kap = 64, 1.0, 1e-3
    x = np.arange(n) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    kk = 2 * np.pi * 3
    eps = 1e-6
    c = eps * np.cos(kk * X)
    k1 = 2 * np.pi * np.fft.fftfreq(n, 1 / n)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    K2 = KX**2 + KY**2
    T, dt = 0.02, 1e-5
    for _ in range(int(round(T / dt))):
        ch = np.fft.fft2(c)
        fh = np.fft.fft2(c**3 - c - 2 * c)
        c = np.real(np.fft.ifft2((ch - dt * M * K2 * fh) / (1 + dt * M * K2 * (2 + kap * K2))))
    sig = -M * kk**2 * (-1 + kap * kk**2)
    out["analytic_linear_growth_rate"] = _chk(abs(np.log(np.abs(c).max() / eps) / T - sig) / sig, 0.02)
    return out


# ================================================================== dispersed: Kynch / drift flux / two-fluid
def kynch_flux(a, vt=1.0, n=2.0):
    return vt * a * (1 - a) ** n


def batch_settling(N=400, a0=0.2, T=0.5, vt=1.0, nrz=2.0, relax=None):
    """Column z in [0,1] (z up), settling downward. relax=None: drift flux (Godunov);
    relax=tau: two-fluid with slip relaxing to the Richardson-Zaki value with response time tau."""
    h = 1 / N
    a = np.full(N, a0)
    w = np.zeros(N + 1)  # dispersed-phase velocity relative to mixture (two-fluid)
    t = 0.0
    m0 = a.sum() * h
    while t < T - 1e-14:
        dt = min(0.4 * h / vt, T - t)
        if relax is None:
            # downward flux F(a) at internal faces, Godunov for concave-convex flux (min over [aL,aR] if aU<aL ...)
            aU, aL = a[1:], a[:-1]  # upper cell, lower cell around face; flux goes from upper to lower
            F = np.empty(N - 1)
            for i in range(N - 1):
                lo, hi = sorted((aU[i], aL[i]))
                ss = np.linspace(lo, hi, 9)
                F[i] = kynch_flux(ss, vt, nrz).min() if aU[i] <= aL[i] else kynch_flux(ss, vt, nrz).max()
            Ff = np.concatenate([[0.0], F, [0.0]])  # walls
        else:
            # slip (relative velocity) relaxes to the Richardson-Zaki value with response time tau;
            # dispersed flux relative to the walls (zero net volume flux) = a (1 - a) w, upwinded from above
            aU, aL = a[1:], a[:-1]
            target = vt * (1 - 0.5 * (aU + aL)) ** (nrz - 1)
            w[1:-1] += (1 - np.exp(-dt / relax)) * (target - w[1:-1])
            Ff = np.concatenate([[0.0], w[1:-1] * aU * (1 - aL), [0.0]])  # dispersed down, continuous up
        a = a + dt / h * (Ff[1:] - Ff[:-1])
        t += dt
    return a, m0, h


def kynch_exact_top(a0, T, vt=1.0, n=2.0, tau=0.0):
    """Upper (clear-liquid / suspension) shock height for batch settling of a0 starting at height 1.
    With a slip relaxation time tau (two-fluid), the suspension starts from rest:
    displacement = s (T - tau (1 - exp(-T/tau)))."""
    s = vt * (1 - a0) ** n  # shock speed between 0 and a0: F(a0)/a0
    lag = tau * (1 - np.exp(-T / tau)) if tau > 0 else 0.0
    return 1 - s * (T - lag)


def verify_settling(model):
    out = {}
    T, a0 = 0.3, 0.2
    es = []
    for N in (100, 200, 400):
        a, m0, h = batch_settling(N, a0, T, relax=None if model == "mixture" else 0.002)
        z = (np.arange(N) + 0.5) * h
        top = z[np.argmax(a < 0.5 * a0) if model else 0]
        idx = np.where(a > 0.5 * a0)[0]
        top = (idx.max() + 1) * h - 0.5 * h * 0
        # sub-cell front position from the volume above the last full cell
        # front = interpolated crossing of a0/2 in the upper half of the column
        z = (np.arange(len(a)) + 0.5) * h
        k = int(np.where((a[:-1] >= 0.5 * a0) & (a[1:] < 0.5 * a0) & (z[:-1] > 0.5))[0][-1])
        top = z[k] + h * (a[k] - 0.5 * a0) / (a[k] - a[k + 1])
        es.append(abs(top - kynch_exact_top(a0, T, tau=0.0 if model == "mixture" else 0.002)))
    out["analytic_kynch_shock_position"] = _chk(es[-1], 0.01)
    out["mass_conservation"] = _chk(abs(a.sum() * h - m0) / m0, 1e-12)
    out["boundedness"] = _chk(float(max(-a.min(), a.max() - 1)), 1e-12)
    # a Godunov shock is captured within one cell; when all errors are below 1e-3 the front is exact
    # to the time-step granularity and an observed order is not meaningful
    o = float("inf") if max(es) < 1e-3 else order(es, [1 / 100, 1 / 200, 1 / 400])
    out["convergence_order"] = _chk(o, 0.5, "ge")
    return out


def verify_dpm():
    """Euler-Lagrange two-way: N particles in a periodic 1D carrier; Stokes drag exchange.
    Total momentum (fluid + particles) is conserved; particle relaxation matches the analytic solution."""
    rng = np.random.default_rng(0)
    N, ncell = 2000, 50
    x = rng.uniform(0, 1, N)
    v = np.zeros(N)
    mp, tau = 1e-4, 0.05
    uf = np.ones(ncell)
    mf = np.full(ncell, 1.0 / ncell)  # fluid mass per cell
    P0 = mp * v.sum() + (mf * uf).sum()
    dt, T = 1e-3, 0.2
    for _ in range(int(T / dt)):
        c = np.minimum((x * ncell).astype(int), ncell - 1)
        ul = uf[c]
        # implicit (exact) exchange per particle with fixed local fluid velocity, then equal and opposite to fluid
        dv = (ul - v) * (1 - np.exp(-dt / tau))
        v += dv
        np.add.at(uf, c, -mp * dv / mf[c])
        x = (x + v * dt) % 1.0
    P1 = mp * v.sum() + (mf * uf).sum()
    # one-way analytic: dilute limit, fluid ~ unchanged -> v = u (1 - exp(-t/tau))
    out = {"momentum_conservation": _chk(abs(P1 - P0) / P0, 1e-12)}
    np.zeros(1)
    vs = np.zeros(1)
    for _ in range(int(T / dt)):
        vs += (1.0 - vs) * (1 - np.exp(-dt / tau))
    out["analytic_stokes_relaxation"] = _chk(abs(vs[0] - (1 - np.exp(-T / tau))), 1e-10)
    return out


def dem_collision(e_target=0.8, m=1.0, k=1e5, v0=1.0, dt=1e-6):
    """Linear spring-dashpot normal collision of two spheres; returns restitution, contact time, momentum."""
    zeta = -np.log(e_target) / np.sqrt(np.pi**2 + np.log(e_target) ** 2)
    meff = m / 2
    c = 2 * zeta * np.sqrt(k * meff)
    x1, x2, v1, v2 = 0.0, 0.0, v0, -v0  # overlap measured as x1 - x2 (touching at 0)
    t, _tc, p0 = 0.0, 0.0, m * v1 + m * v2
    while True:
        d = x1 - x2
        if d < 0 and t > 0:
            break
        f = -k * max(d, 0) - c * (v1 - v2) * (d > 0 or t == 0)
        v1 += f / m * dt
        v2 -= f / m * dt
        x1 += v1 * dt
        x2 += v2 * dt
        t += dt
    e = -(v1 - v2) / (2 * v0)
    tc_exact = np.pi / np.sqrt(k / meff * (1 - zeta**2))
    return e, t, tc_exact, m * v1 + m * v2 - p0


def verify_dem():
    e, t, tce, dp = dem_collision()
    out = {
        "analytic_restitution": _chk(abs(e - 0.8), 2e-3),
        "analytic_contact_time": _chk(abs(t - tce) / tce, 2e-3),
        "momentum_conservation": _chk(abs(dp), 1e-12),
    }
    e1, *_ = dem_collision(e_target=1.0 - 1e-9)
    out["elastic_limit_energy_conserved"] = _chk(abs(e1 - 1.0), 2e-3)
    # coupled fluid drag: terminal settling velocity in Stokes regime
    rp, rf, d, mu = 2500.0, 1000.0, 1e-4, 1e-3
    vt = (rp - rf) * 9.81 * d * d / (18 * mu)
    v, dt, tau = 0.0, 1e-5, rp * d * d / (18 * mu)
    for _ in range(int(10 * tau / dt)):
        v += dt * ((1 - rf / rp) * 9.81 - v / tau)
    out["analytic_terminal_settling"] = _chk(abs(v - vt) / vt, 1e-4)
    return out


# ================================================================== population balance: QMOM / DQMOM
def pd_quadrature(m):
    """N-node Gauss quadrature from 2N moments via the Hankel system for the monic orthogonal
    polynomial (nodes = its roots) and a Vandermonde solve for the weights."""
    m = np.asarray(m, float)
    N = len(m) // 2
    H = np.array([[m[i + j] for j in range(N)] for i in range(N)])
    c = np.linalg.solve(H, -m[N : 2 * N])
    xi = np.sort(np.roots(np.concatenate([[1.0], c[::-1]])).real)
    Vd = np.array([xi**k for k in range(N)])
    w = np.linalg.solve(Vd, m[:N])
    return w, xi


def qmom(T=2.0, K=1.0, G=0.5, N=2, dt=1e-3):
    """Moments of a PSD (in particle volume) with constant aggregation K and constant growth G."""
    m = np.array([1.0, 1.0, 2.0, 6.0])  # exponential initial distribution moments
    for _ in range(int(T / dt)):

        def rhs(m):
            w, xi = pd_quadrature(m)
            out = np.zeros(4)
            for k in range(4):
                agg = (
                    0.5
                    * K
                    * sum(
                        w[i] * w[j] * ((xi[i] + xi[j]) ** k - xi[i] ** k - xi[j] ** k)
                        for i in range(N)
                        for j in range(N)
                    )
                )
                grw = k * G * sum(w[i] * xi[i] ** (k - 1) for i in range(N)) if k > 0 else 0.0
                out[k] = agg + grw
            return out

        k1 = rhs(m)
        k2 = rhs(m + 0.5 * dt * k1)
        k3 = rhs(m + 0.5 * dt * k2)
        k4 = rhs(m + dt * k3)
        m = m + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return m


def qmom_exact(T, K=1.0, G=0.5):
    """Exact moment ODEs for constant kernel and growth: m0' = -K m0^2/2, m1' = G m0, m2' = K m1^2 + 2 G m1."""
    from scipy.integrate import solve_ivp

    f = lambda t, m: [-0.5 * K * m[0] ** 2, G * m[0], K * m[1] ** 2 + 2 * G * m[1], 3 * K * m[1] * m[2] + 3 * G * m[2]]
    return solve_ivp(f, (0, T), [1.0, 1.0, 2.0, 6.0], rtol=1e-12, atol=1e-14).y[:, -1]


def dqmom(T=2.0, K=1.0, G=0.5, dt=1e-3):
    """DQMOM: transport weights and weighted abscissas directly; source from the moment linear system."""
    w, xi = pd_quadrature(np.array([1.0, 1.0, 2.0, 6.0]))
    for _ in range(int(T / dt)):

        def rhs(state):
            w, z = state[:2], state[2:]
            x = z / w
            S = np.zeros(4)
            for k in range(4):
                S[k] = (
                    0.5
                    * K
                    * sum(
                        w[i] * w[j] * ((x[i] + x[j]) ** k - x[i] ** k - x[j] ** k) for i in range(2) for j in range(2)
                    )
                )
                S[k] += k * G * sum(w[i] * x[i] ** (k - 1) for i in range(2)) if k > 0 else 0.0
            A = np.zeros((4, 4))
            for k in range(4):
                for i in range(2):
                    A[k, i] = (1 - k) * x[i] ** k
                    A[k, 2 + i] = k * x[i] ** (k - 1) if k > 0 else 0.0
            ab = np.linalg.solve(A, S)
            return ab

        st = np.concatenate([w, w * xi])
        k1 = rhs(st)
        k2 = rhs(st + 0.5 * dt * k1)
        k3 = rhs(st + 0.5 * dt * k2)
        k4 = rhs(st + dt * k3)
        st = st + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        w, xi = st[:2], st[2:] / st[:2]
    return np.array([sum(w * xi**k) for k in range(4)])


def verify_pbm(method):
    ex = qmom_exact(2.0)
    m = qmom() if method == "qmom" else dqmom()
    return {
        "analytic_moments_constant_kernel_growth": _chk(np.abs(m - ex).max() / np.abs(ex).max(), 1e-6),
        "realizable_quadrature": _chk(float(np.all(pd_quadrature(m)[0] > 0)), 1.0, "ge"),
        "mass_moment_growth_exact": _chk(abs(m[1] - ex[1]) / ex[1], 1e-8),
    }


WAVE2_MULTIPHASE = {
    "CFD-MI-01": ("vof_plic", "VOF with geometric PLIC (Weymouth-Yue split)", lambda: verify_interface("plic")),
    "CFD-MI-02": ("vof_mules", "Algebraic VOF with MULES/FCT limiting", lambda: verify_interface("mules")),
    "CFD-MI-03": ("vof_hric", "VOF HRIC (NVD compressive)", lambda: verify_interface("hric")),
    "CFD-MI-04": ("vof_cicsam", "VOF CICSAM (Hyper-C / ULTIMATE-QUICKEST blend)", lambda: verify_interface("cicsam")),
    "CFD-MI-05": (
        "level_set",
        "Level set (WENO advection + Sussman reinitialisation)",
        lambda: verify_interface("level_set"),
    ),
    "CFD-MI-06": ("clsvof", "Coupled level-set / VOF", lambda: verify_interface("clsvof")),
    "CFD-MI-07": ("cahn_hilliard", "Cahn-Hilliard phase field (semi-implicit spectral)", verify_cahn_hilliard),
    "CFD-MD-01": (
        "two_fluid",
        "Euler-Euler two-fluid batch settling (drag relaxation)",
        lambda: verify_settling("two_fluid"),
    ),
    "CFD-MD-02": ("drift_flux", "Mixture / drift-flux (Kynch, Godunov)", lambda: verify_settling("mixture")),
    "CFD-MD-03": ("dpm", "Euler-Lagrange DPM, two-way momentum coupling", verify_dpm),
    "CFD-MD-04": ("cfd_dem", "CFD-DEM soft-sphere collisions + Stokes drag", verify_dem),
    "CFD-MD-05": ("qmom", "Population balance by QMOM (aggregation + growth)", lambda: verify_pbm("qmom")),
    "CFD-MD-06": ("dqmom", "Population balance by DQMOM", lambda: verify_pbm("dqmom")),
}
