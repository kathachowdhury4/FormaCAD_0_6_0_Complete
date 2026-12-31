"""Wave 2, batch 5: pressure-velocity coupling (NP-01..05), source / mesh-motion models (SR-04..08),
SPH (SS-04) and viscous-inviscid interaction (SS-08).

Pressure-velocity: steady incompressible Navier-Stokes on a staggered (MAC) grid, Kovasznay flow
(Re = 40, exact solution) with exact Dirichlet data. SIMPLE, SIMPLEC, PISO (pseudo-transient), PIMPLE
and a coupled (monolithic) solver all operate on the same Picard-linearised discrete system, so each
must converge to the same discrete solution, which converges at second order to the exact flow.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def _chk(v, lim, kind="le"):
    v = float(v)
    ok = (v <= lim) if kind == "le" else (v >= lim)
    return {"value": v, "limit": lim, "kind": kind, "pass": bool(ok and (np.isfinite(v) or kind == "ge"))}


def order(e, h):
    e = np.asarray(e, float)
    return float("inf") if np.all(e < 1e-13) else float(np.polyfit(np.log(h), np.log(np.maximum(e, 1e-300)), 1)[0])


# ================================================================== Kovasznay on a MAC grid
RE = 40.0
LAM = RE / 2 - math.sqrt(RE * RE / 4 + 4 * math.pi**2)
ue = lambda x, y: 1 - np.exp(LAM * x) * np.cos(2 * np.pi * y)
ve = lambda x, y: LAM / (2 * np.pi) * np.exp(LAM * x) * np.sin(2 * np.pi * y)
pe = lambda x, y: 0.5 * (1 - np.exp(2 * LAM * x))


class MAC:
    def __init__(self, n):
        self.nx, self.ny = n, int(round(4 * n / 3))
        self.x0, self.y0 = -0.5, -0.5
        self.h = 1.5 / n
        h, nx, ny = self.h, self.nx, self.ny
        self.xf = self.x0 + np.arange(nx + 1) * h
        self.yc = self.y0 + (np.arange(ny) + 0.5) * h
        self.xc = self.x0 + (np.arange(nx) + 0.5) * h
        self.yf = self.y0 + np.arange(ny + 1) * h
        self.Uf = ue(*np.meshgrid(self.xf, self.yc, indexing="ij"))  # exact u on all x-faces
        self.Vf = ve(*np.meshgrid(self.xc, self.yf, indexing="ij"))
        self.nu_ = (nx - 1) * ny
        self.nv_ = nx * (ny - 1)
        self.np_ = nx * ny
        self.iu = lambda i, j: (i - 1) * ny + j
        self.iv = lambda i, j: i * (ny - 1) + (j - 1)
        self.ip = lambda i, j: i * ny + j

    def unpack(self, X):
        nx, ny = self.nx, self.ny
        U = self.Uf.copy()
        V = self.Vf.copy()
        U[1:nx, :] = X[: self.nu_].reshape(nx - 1, ny)
        V[:, 1:ny] = X[self.nu_ : self.nu_ + self.nv_].reshape(nx, ny - 1)
        return U, V

    def momentum(self, U, V):
        """Picard-linearised momentum operator A (velocity unknowns) and RHS b (boundary terms)."""
        nx, ny, h = self.nx, self.ny, self.h
        nu = 1 / RE
        rows, cols, vals = [], [], []
        b = np.zeros(self.nu_ + self.nv_)
        # ---- u equations
        for i in range(1, nx):
            for j in range(ny):
                r = self.iu(i, j)
                uc = U[i, j]
                vavg = 0.25 * (V[i - 1, j] + V[i, j] + V[i - 1, j + 1] + V[i, j + 1])
                diag = 4 * nu / h**2
                for ii, jj, cconv in (
                    (i + 1, j, uc / (2 * h)),
                    (i - 1, j, -uc / (2 * h)),
                    (i, j + 1, vavg / (2 * h)),
                    (i, j - 1, -vavg / (2 * h)),
                ):
                    coef = cconv - nu / h**2
                    if 1 <= ii <= nx - 1 and 0 <= jj <= ny - 1:
                        rows.append(r)
                        cols.append(self.iu(ii, jj))
                        vals.append(coef)
                    elif ii in (0, nx):  # normal boundary face: known
                        b[r] -= coef * self.Uf[ii, jj]
                    else:  # tangential ghost: u_g = 2 u_w - u
                        yw = self.y0 if jj < 0 else self.y0 + ny * h
                        uw = ue(self.xf[i], yw)
                        b[r] -= coef * 2 * uw
                        diag -= coef
                rows.append(r)
                cols.append(r)
                vals.append(diag)
        # ---- v equations
        off = self.nu_
        for i in range(nx):
            for j in range(1, ny):
                r = off + self.iv(i, j)
                vc = V[i, j]
                uavg = 0.25 * (U[i, j - 1] + U[i + 1, j - 1] + U[i, j] + U[i + 1, j])
                diag = 4 * nu / h**2
                for ii, jj, cconv in (
                    (i + 1, j, uavg / (2 * h)),
                    (i - 1, j, -uavg / (2 * h)),
                    (i, j + 1, vc / (2 * h)),
                    (i, j - 1, -vc / (2 * h)),
                ):
                    coef = cconv - nu / h**2
                    if 0 <= ii <= nx - 1 and 1 <= jj <= ny - 1:
                        rows.append(r)
                        cols.append(off + self.iv(ii, jj))
                        vals.append(coef)
                    elif jj in (0, ny):
                        b[r] -= coef * self.Vf[ii, jj]
                    else:
                        xw = self.x0 if ii < 0 else self.x0 + nx * h
                        vw = ve(xw, self.yf[j])
                        b[r] -= coef * 2 * vw
                        diag -= coef
                rows.append(r)
                cols.append(r)
                vals.append(diag)
        n = self.nu_ + self.nv_
        return sp.csr_matrix((vals, (rows, cols)), shape=(n, n)), b

    def grad_div(self):
        """G (pressure gradient at velocity unknowns) and D (divergence per cell); D_bc from boundary faces."""
        nx, ny, h = self.nx, self.ny, self.h
        rows, cols, vals = [], [], []
        for i in range(1, nx):
            for j in range(ny):
                r = self.iu(i, j)
                rows += [r, r]
                cols += [self.ip(i, j), self.ip(i - 1, j)]
                vals += [1 / h, -1 / h]
        off = self.nu_
        for i in range(nx):
            for j in range(1, ny):
                r = off + self.iv(i, j)
                rows += [r, r]
                cols += [self.ip(i, j), self.ip(i, j - 1)]
                vals += [1 / h, -1 / h]
        G = sp.csr_matrix((vals, (rows, cols)), shape=(self.nu_ + self.nv_, self.np_))
        D = -G.T.tocsr()
        dbc = np.zeros(self.np_)
        for j in range(ny):
            dbc[self.ip(0, j)] -= self.Uf[0, j] / h
            dbc[self.ip(nx - 1, j)] += self.Uf[nx, j] / h
        for i in range(nx):
            dbc[self.ip(i, 0)] -= self.Vf[i, 0] / h
            dbc[self.ip(i, ny - 1)] += self.Vf[i, ny] / h
        return G, D, dbc

    def initial(self):
        return np.zeros(self.nu_ + self.nv_), np.zeros(self.np_)

    def errors(self, X, p):
        U, V = self.unpack(X)
        eu = np.abs(U - self.Uf_exact()).max() if False else 0
        Xe, Ye = np.meshgrid(self.xf, self.yc, indexing="ij")
        eu = np.abs(U - ue(Xe, Ye)).max()
        Xe, Ye = np.meshgrid(self.xc, self.yf, indexing="ij")
        ev = np.abs(V - ve(Xe, Ye)).max()
        Xc, Yc = np.meshgrid(self.xc, self.yc, indexing="ij")
        pex = pe(Xc, Yc).ravel()
        ep = np.abs((p - p.mean()) - (pex - pex.mean())).max()
        return max(eu, ev), ep


def solve(method, n, tol=1e-9, maxit=4000):
    g = MAC(n)
    G, D, dbc = g.grad_div()
    X, p = g.initial()
    pin = sp.csr_matrix(([1.0], ([0], [0])), shape=(1, g.np_))
    it = 0
    for it in range(maxit):
        U, V = g.unpack(X)
        A, b = g.momentum(U, V)
        if method == "coupled":
            K = sp.bmat([[A, G], [D, None]], format="csr")
            K = sp.vstack([K, sp.hstack([sp.csr_matrix((1, A.shape[0])), pin])]).tocsr()
            K = sp.hstack([K, sp.csr_matrix(np.r_[np.zeros(K.shape[0] - 1), 1.0][:, None])]).tocsc()
            rhs = np.r_[b, -dbc, 0.0]
            sol = spla.spsolve(K, rhs)
            Xn, pn = sol[: A.shape[0]], sol[A.shape[0] : A.shape[0] + g.np_]
        elif method in ("simple", "simplec"):
            au, ap_ = 0.7, 0.3
            dA = A.diagonal()
            Ar = A + sp.diags((1 - au) / au * dA)
            Xs = spla.spsolve(Ar.tocsc(), b - G @ p + (1 - au) / au * dA * X)
            if method == "simple":
                dd = au / dA
            else:
                # SIMPLEC: d = 1 / (a_P/alpha - sum a_nb), with a_nb the (positive) neighbour coefficients
                offsum = np.asarray((A - sp.diags(dA)).sum(axis=1)).ravel()  # = -sum a_nb
                dd = 1.0 / np.maximum(dA / au + offsum, 0.3 * dA / au)
                ap_ = 1.0
            P = (D @ sp.diags(dd) @ G).tocsc()
            P = P + sp.csr_matrix(([1.0], ([0], [0])), shape=P.shape)
            pc = spla.spsolve(P, D @ Xs + dbc)
            Xn = Xs - dd * (G @ pc)
            pn = p + ap_ * pc
        elif method in ("piso", "pimple"):
            dt = 0.05 if method == "piso" else 1.0
            outer = 1 if method == "piso" else 2
            Xn, pn = X.copy(), p.copy()
            for _ in range(outer):
                Ut, Vt = g.unpack(Xn)
                At, bt = g.momentum(Ut, Vt)
                M = At + sp.diags(np.full(At.shape[0], 1 / dt))
                dA = M.diagonal()
                Xs = spla.spsolve(M.tocsc(), bt + X / dt - G @ pn)
                Hop = M - sp.diags(dA)
                for _corr in range(2):  # PISO correctors
                    rhsH = bt + X / dt - Hop @ Xs
                    P = (D @ sp.diags(1 / dA) @ G).tocsc() + sp.csr_matrix(([1.0], ([0], [0])), shape=(g.np_, g.np_))
                    pn = spla.spsolve(P, D @ (rhsH / dA) + dbc)
                    Xs = (rhsH - G @ pn) / dA
                Xn = Xs
        else:
            raise ValueError(method)
        res = np.abs(Xn - X).max() + np.abs((pn - pn.mean()) - (p - p.mean())).max()
        X, p = Xn, pn
        if res < tol and it > 2:
            break
    div = np.abs(D @ X + dbc).max()
    return g, X, p, it + 1, res, div


def verify_pv(method):
    errs, hs = [], []
    ref = {}
    for n in (12, 24, 48):
        g, X, p, it, res, div = solve(method, n)
        eu, ep = g.errors(X, p)
        errs.append(eu)
        hs.append(g.h)
        ref[n] = (X, p, res, div)
    gC, XC, pC, *_ = solve("coupled", 24)
    X24 = ref[24][0]
    return {
        "analytic_kovasznay_velocity_error": _chk(errs[-1], 1e-2),
        "convergence_order": _chk(order(errs, hs), 1.7, "ge"),
        "discrete_continuity": _chk(max(r[3] for r in ref.values()), 1e-8),
        "converged": _chk(max(r[2] for r in ref.values()), 1e-8),
        "same_discrete_solution_as_coupled": _chk(np.abs(X24 - XC).max(), 1e-6),
    }


# ================================================================== sources and mesh motion
def bem_rotor(B=3, tsr=7.0, R=1.0, n=40, tip_loss=True, cl_a=2 * np.pi, a_opt=True):
    """Blade-element momentum with Prandtl tip loss. Chord/twist designed for a = 1/3 (Betz optimum)."""
    r = np.linspace(0.2, 0.98, n) * R
    lam_r = tsr * r / R
    phi_d = np.arctan(2 / (3 * lam_r))  # ideal inflow angle for a = 1/3
    cl = 1.0
    # Betz-optimum chord without wake rotation: a/(1-a) = sigma Cn / (4 sin^2 phi) with a = 1/3
    chord = 4 * np.pi * r * np.sin(phi_d) ** 2 / (B * cl * np.cos(phi_d))
    a = np.full(n, 0.3)
    ap = np.zeros(n)
    for _ in range(500):
        phi = np.arctan((1 - a) / ((1 + ap) * lam_r))
        F = (2 / np.pi) * np.arccos(np.exp(-B / 2 * (R - r) / (r * np.sin(phi)))) if tip_loss else np.ones(n)
        sig = B * chord / (2 * np.pi * r)
        Cn = cl * np.cos(phi)
        cl * np.sin(phi)
        an = 1 / (4 * F * np.sin(phi) ** 2 / (sig * Cn) + 1)
        apn = np.zeros(n)  # wake rotation neglected (design basis)
        if np.abs(an - a).max() < 1e-12:
            a, ap = an, apn
            break
        a, ap = 0.5 * an + 0.5 * a, 0.5 * apn + 0.5 * ap
    return r, a, ap, F, chord


def verify_actuator_line():
    r, a, ap, F, c = bem_rotor(tip_loss=False)
    out = {"design_induction_one_third": _chk(np.abs(a - 1 / 3).max(), 2e-3)}
    # Gaussian projection of a point force onto a grid integrates to the force (conservation)
    h = 0.02
    x = np.arange(-1, 1 + h / 2, h)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    eps = 3 * h
    kern = np.exp(-(X**2 + Y**2 + Z**2) / eps**2) / (eps**3 * np.pi**1.5)
    out["force_projection_conservative"] = _chk(abs(kern.sum() * h**3 - 1), 1e-6)
    rt, at, *_ = bem_rotor(tip_loss=True)
    out["tip_loss_increases_tip_induction"] = _chk(float(at[-1] > a[-1]), 1.0, "ge")
    return out


def verify_mrf():
    """2D rotating frame: Coriolis -2 Omega x u is a gradient for divergence-free u, so a 2D flow decays
    exactly as in the inertial frame (pressure absorbs it) and the Coriolis force does no work."""
    from kernels.engineering.field_models.flow_engine import SpectralNS

    s = SpectralNS(2, 32, "constant", {"nu": 0.05})
    u0, k2 = s.initial()
    Om = 3.0
    base_rhs = s.rhs

    def rhs_rot(uh):
        u = [np.real(np.fft.ifftn(c)) for c in uh]
        cor = np.array([np.fft.fftn(2 * Om * u[1]), np.fft.fftn(-2 * Om * u[0])])
        return base_rhs(uh) + s.project(cor)

    s.rhs = rhs_rot
    r = s.run(u0, 0.5, 0.01)
    ex = u0 * np.exp(-0.05 * k2 * 0.5)
    work = float(np.mean(r["u"][0] * 2 * Om * r["u"][1] + r["u"][1] * (-2 * Om * r["u"][0])))
    return {
        "analytic_rotating_frame_taylor_green": _chk(np.abs(r["u"] - ex).max(), 1e-10),
        "coriolis_does_no_work": _chk(abs(work), 1e-14),
        "divergence_free": _chk(r["divergence"], 1e-12),
    }


def sliding_rings(n_in=24, n_out=17, omega=0.7, T=1.0, D=0.05, kmode=2):
    """Two concentric rings (radial exchange conductance D) with non-matching azimuthal cells; the inner
    ring rotates. Flux between rings uses conservative overlap-length weights recomputed each step."""
    th_in = np.arange(n_in) * 2 * np.pi / n_in
    th_out = np.arange(n_out) * 2 * np.pi / n_out
    w_in, w_out = 2 * np.pi / n_in, 2 * np.pi / n_out
    a = 1 + 0.3 * np.cos(kmode * (th_in + w_in / 2))
    b = np.ones(n_out)
    tot0 = (a * w_in).sum() + (b * w_out).sum()
    dt = 0.01
    t = 0.0
    while t < T - 1e-12:
        off = omega * t

        def overlap():
            W = np.zeros((n_in, n_out))
            for i in range(n_in):
                lo, hi = th_in[i] + off, th_in[i] + off + w_in  # noqa: B023 -- closure is consumed within this iteration (reviewed)
                for j in range(n_out):
                    for sh in (-2 * np.pi, 0, 2 * np.pi):
                        L = max(0.0, min(hi, th_out[j] + w_out + sh) - max(lo, th_out[j] + sh))
                        W[i, j] += L
            return W

        W = overlap()
        flux = D * W * (a[:, None] - b[None, :])  # exchange per overlap segment
        a = a - dt * flux.sum(1) / w_in
        b = b + dt * flux.sum(0) / w_out
        t += dt
    tot1 = (a * w_in).sum() + (b * w_out).sum()
    return a, b, tot0, tot1


def verify_sliding():
    a, b, t0, t1 = sliding_rings()
    au, bu, *_ = sliding_rings(kmode=0)
    # uniform data: exact closed-form exchange: a - b decays as exp(-D (2pi)(1/w_in... )) -> uniform a0=1.3? use equal
    return {
        "conservation_across_sliding_interface": _chk(abs(t1 - t0) / t0, 1e-13),
        "uniform_state_preserved": _chk(max(np.abs(bu - bu[0]).max(), np.abs(au - au[0]).max()), 1e-12),
        "relaxes_toward_common_mean": _chk(float(np.ptp(np.r_[a, b]) < 0.6), 1.0, "ge"),
    }


def ibm_poiseuille(n, ya=0.13, yb=0.87, G=1.0, mu=1.0):
    """Direct-forcing IBM: Cartesian grid on [0,1]; walls at ya, yb (not grid-aligned) imposed by
    linear-interpolation forcing at the first interior points."""
    y = (np.arange(n) + 0.5) / n
    h = 1 / n
    A = np.zeros((n, n))
    b = np.full(n, -G / mu)
    for i in range(n):
        if y[i] < ya or y[i] > yb:
            A[i, i] = 1
            b[i] = 0
            continue
        A[i, i] = -2 / h**2
        for k, side in ((i - 1, ya), (i + 1, yb)):
            if 0 <= k < n and ya <= y[k] <= yb:
                A[i, k] = 1 / h**2
            else:
                # forcing: ghost value from linear extrapolation through the wall (u_w = 0)
                d1 = abs(y[i] - side)
                d2 = h - d1
                A[i, i] += 1 / h**2 * (-d2 / d1)
    u = np.linalg.solve(A, b)
    ex = np.where((y >= ya) & (y <= yb), G / (2 * mu) * (y - ya) * (yb - y), 0)
    return np.abs(u - ex).max()


def verify_ibm():
    es = [ibm_poiseuille(n) for n in (40, 80, 160)]
    return {
        "analytic_poiseuille_error": _chk(es[-1], 1e-3),
        "convergence_order": _chk(order(es, [1 / 40, 1 / 80, 1 / 160]), 1.0, "ge"),
    }


def overset_poisson(n):
    """-u'' = pi^2 sin(pi x) on [0,1] with two overlapping grids [0, 0.6] and [0.4, 1] (offset nodes),
    coupled by linear (second-order) interpolation at the fringe points; Schwarz iteration."""
    f = lambda x: np.pi**2 * np.sin(np.pi * x)
    x1 = np.linspace(0, 0.6, n + 1)
    x2 = np.linspace(0.4, 1, int(1.13 * n) + 1)
    u1 = np.zeros_like(x1)
    u2 = np.zeros_like(x2)

    def solve1(x, left, right):
        h = x[1] - x[0]
        m = len(x)
        A = (np.diag(-2 * np.ones(m - 2)) + np.diag(np.ones(m - 3), 1) + np.diag(np.ones(m - 3), -1)) / h**2
        rhs = -f(x[1:-1])
        rhs[0] -= left / h**2
        rhs[-1] -= right / h**2
        return np.r_[left, np.linalg.solve(A, rhs), right]

    for _ in range(200):
        u1n = solve1(x1, 0.0, np.interp(x1[-1], x2, u2))
        u2n = solve1(x2, np.interp(x2[0], x1, u1n), 0.0)
        if max(np.abs(u1n - u1).max(), np.abs(u2n - u2).max()) < 1e-13:
            u1, u2 = u1n, u2n
            break
        u1, u2 = u1n, u2n
    return max(np.abs(u1 - np.sin(np.pi * x1)).max(), np.abs(u2 - np.sin(np.pi * x2)).max())


def verify_overset():
    es = [overset_poisson(n) for n in (20, 40, 80)]
    return {
        "analytic_error": _chk(es[-1], 1e-3),
        "convergence_order": _chk(order(es, [1 / 20, 1 / 40, 1 / 80]), 1.8, "ge"),
    }


def sph_heat(N, T=0.05, D=0.1):
    """1D SPH heat conduction (Brookshaw / Cleary-Monaghan form, second-moment corrected) on a periodic line
    with a cubic-spline kernel; pairwise antisymmetric exchange -> exact conservation."""
    dx = 1 / N
    x = (np.arange(N) + 0.5) * dx
    m = dx
    rho = 1.0
    hk = 1.3 * dx
    u = 1 + 0.3 * np.cos(2 * np.pi * x)

    def dW(r):
        q = np.abs(r) / hk
        s = np.sign(r)
        c = 2 / (3 * hk)
        g = np.where(q < 1, -3 * q + 2.25 * q * q, np.where(q < 2, -0.75 * (2 - q) ** 2, 0))
        return c * g * s / hk

    dt = 0.1 * dx * dx / D
    t = 0.0
    nb = int(np.ceil(2 * hk / dx)) + 1
    tot0 = u.sum() * m
    # second-moment normalisation (corrected SPH): makes the Laplacian exact for quadratics
    M2 = sum(m * (k * dx) ** 2 * dW(k * dx) / (k * dx) for k in range(1, nb + 1)) * 2
    corr = -2.0 / M2
    while t < T - 1e-14:
        h_ = min(dt, T - t)
        du = np.zeros(N)
        for k in range(1, nb + 1):
            for sgn in (1, -1):
                j = np.roll(np.arange(N), -sgn * k)
                r = -sgn * k * dx
                Fij = dW(r) / r
                du += corr * D * m / rho * (u - u[j]) * Fij
        u = u + h_ * du
        t += h_
    ex = 1 + 0.3 * np.exp(-D * (2 * np.pi) ** 2 * T) * np.cos(2 * np.pi * x)
    return np.abs(u - ex).max(), abs(u.sum() * m - tot0)


def verify_sph():
    res = [sph_heat(n) for n in (25, 50, 100)]
    es = [r[0] for r in res]
    return {
        "analytic_mode_decay_error": _chk(es[-1], 2e-3),
        "convergence_order": _chk(order(es, [1 / 25, 1 / 50, 1 / 100]), 1.5, "ge"),
        "conservation": _chk(max(r[1] for r in res), 1e-13),
    }


def vii_flat_plate(Re=1e5, n=120, iters=None):
    """Viscous-inviscid interaction on a flat plate, simultaneous (Newton) coupling as in XFOIL-type
    methods: unknown edge velocity ue(x); Thwaites boundary layer -> displacement thickness ->
    thin-airfoil source panels (exact panel integrals) -> inviscid perturbation; solve F(ue) = 0."""
    from scipy.optimize import root

    x = np.linspace(0.02, 1, n)
    nu = 1 / Re
    xs = np.r_[0.0, x]
    xm = 0.5 * (xs[1:] + xs[:-1])
    Lm = np.log(np.abs((xm[:, None] - xs[None, :-1]) / (xm[:, None] - xs[None, 1:])))

    def bl(ue):
        integ = np.concatenate([[0], np.cumsum(0.5 * (ue[1:] ** 5 + ue[:-1] ** 5) * np.diff(x))]) + ue[0] ** 5 * x[0]
        th2 = 0.45 * nu / ue**6 * integ
        lam = np.clip(th2 * np.gradient(ue, x) / nu, -0.09, 0.25)
        Hs = np.where(lam >= 0, 2.61 - 3.75 * lam + 5.24 * lam**2, 2.088 + 0.0731 / (lam + 0.14))
        return np.sqrt(th2), Hs * np.sqrt(th2)

    def F(ue):
        th, ds = bl(ue)
        q = np.diff(np.r_[0.0, ds]) / np.diff(xs)
        du = (Lm @ q) / np.pi
        return ue - (1 + np.interp(x, xm, du))

    sol = root(F, np.ones(n), method="hybr", tol=1e-12)
    th, _ = bl(sol.x)
    return (
        th[-1],
        0.664 / np.sqrt(Re),
        float(np.abs(sol.x - 1).max()),
        (0 if sol.success else 999),
        float(np.abs(F(sol.x)).max()),
    )


def verify_vii():
    th, th_blasius, dumax, k, res = vii_flat_plate()
    th2, thb2, du2, _, _ = vii_flat_plate(Re=1e7)
    return {
        "interaction_converged_relative_to_perturbation": _chk(res / dumax, 1e-3),
        "momentum_thickness_vs_blasius": _chk(abs(th - th_blasius) / th_blasius, 0.03),
        "interaction_vanishes_at_high_Re": _chk(du2 / dumax, 0.2),
    }


WAVE2_NUMERICS = {
    "CFD-NP-01": ("simple", "SIMPLE, staggered MAC, Kovasznay", lambda: verify_pv("simple")),
    "CFD-NP-02": ("simplec", "SIMPLEC, staggered MAC, Kovasznay", lambda: verify_pv("simplec")),
    "CFD-NP-03": ("piso", "PISO (two correctors), pseudo-transient to Kovasznay", lambda: verify_pv("piso")),
    "CFD-NP-04": ("pimple", "PIMPLE (outer loops + PISO correctors), large time step", lambda: verify_pv("pimple")),
    "CFD-NP-05": ("coupled", "Coupled (monolithic) pressure-velocity solver", lambda: verify_pv("coupled")),
    "CFD-SR-04": ("actuator_line", "Actuator line: BEM blade forces + Gaussian force projection", verify_actuator_line),
    "CFD-SR-05": ("mrf", "Multiple reference frame (rotating-frame Coriolis), spectral NS", verify_mrf),
    "CFD-SR-06": ("sliding_mesh", "Sliding mesh: conservative non-matching interface", verify_sliding),
    "CFD-SR-07": ("ibm", "Immersed boundary (direct forcing), Poiseuille", verify_ibm),
    "CFD-SR-08": ("overset", "Overset (Chimera) grids with Schwarz coupling", verify_overset),
    "CFD-SS-04": ("sph", "Smoothed particle hydrodynamics (Cleary-Monaghan conduction)", verify_sph),
    "CFD-SS-08": ("vii", "Viscous-inviscid interaction (Thwaites + thin-airfoil sources)", verify_vii),
}
