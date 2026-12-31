"""Fully developed turbulent channel flow with RANS closures (1D, wall-resolved).

Half channel y in [0, 1] (wall at 0, symmetry at 1), u_tau = 1, nu = 1/Re_tau.
Mean momentum is integrated exactly: (nu + nu_t) dU/dy = 1 - y, so the total
shear stress balance (momentum conservation) holds to round-off by
construction; the turbulence equations are solved by implicit pseudo-time
marching on a wall-clustered grid (second-order non-uniform differences).

Models: Spalart-Allmaras (noft2), SA-neg, Wilcox k-omega 1988 and 2006,
Menter BSL and SST k-omega, Launder-Sharma and Chien low-Re k-epsilon.
Verification (not validation): grid convergence of bulk velocity, exact
laminar limit, and log-layer slope versus the model's implied von Karman
constant.
"""

from __future__ import annotations

import time as _time

import numpy as np
from scipy.linalg import solve_banded

MODELS = ("SA", "SA-neg", "Wilcox1988", "Wilcox2006", "BSL", "SST", "LaunderSharma", "Chien")


def grid(n, stretch=3.0):
    s = np.linspace(0, 1, n + 1)
    return 1 + np.tanh(stretch * (s - 1)) / np.tanh(stretch)


def ddy(f, y):
    d = np.empty_like(f)
    h1 = y[1:-1] - y[:-2]
    h2 = y[2:] - y[1:-1]
    d[1:-1] = (f[2:] * h1**2 - f[:-2] * h2**2 + f[1:-1] * (h2**2 - h1**2)) / (h1 * h2 * (h1 + h2))
    d[0] = (f[1] - f[0]) / (y[1] - y[0])
    d[-1] = 0.0
    return d


def diffusion_matrix(Gamma, y, a_diag, rhs, bc_lo, sym_hi=True):
    """Assemble -d/dy(Gamma dphi/dy) + a phi = rhs (banded), Dirichlet at y0, Neumann at y1."""
    n = y.size
    Gf = 0.5 * (Gamma[1:] + Gamma[:-1])
    h = np.diff(y)
    ab = np.zeros((3, n))
    b = rhs.copy()
    for i in range(1, n - 1):
        vol = 0.5 * (y[i + 1] - y[i - 1])
        wl = Gf[i - 1] / h[i - 1]
        wr = Gf[i] / h[i]
        ab[1, i] = (wl + wr) / vol + a_diag[i]
        ab[0, i + 1] = -wr / vol
        ab[2, i - 1] = -wl / vol
    ab[1, 0] = 1.0
    b[0] = bc_lo
    i = n - 1
    vol = 0.5 * (y[i] - y[i - 1])
    wl = Gf[i - 1] / h[i - 1]
    ab[1, i] = wl / vol + a_diag[i]
    ab[2, i - 1] = -wl / vol
    return ab, b


class Channel:
    def __init__(self, model, Re_tau=395.0, n=128, laminar=False, dt=None):
        slow = model in ("SA", "SA-neg", "LaunderSharma")
        self.dt = dt or (0.02 if slow else 0.05)
        self.relax = 0.3 if slow else 0.5
        if model not in MODELS:
            raise ValueError(model)
        self.model, self.nu, self.n = model, 1.0 / Re_tau, n
        self.y = grid(n)
        self.laminar = laminar

    def velocity(self, nut):
        dUdy = (1 - self.y) / (self.nu + nut)
        U = np.concatenate([[0.0], np.cumsum(0.5 * (dUdy[1:] + dUdy[:-1]) * np.diff(self.y))])
        return U, dUdy

    # ------------------------------------------------------------ SA
    def _sa(self, iters, neg):
        y, nu = self.y, self.nu
        cb1, sig, cb2, kap, cw2, cw3, cv1 = 0.1355, 2 / 3, 0.622, 0.41, 0.3, 2.0, 7.1
        cw1 = cb1 / kap**2 + (1 + cb2) / sig
        nt = np.where(y > 0, 3 * nu * np.ones_like(y), 0.0)
        if neg:
            nt[1:6] = -0.5 * nu  # robustness test start (SA-neg handles nt < 0)
        d = np.maximum(y, 1e-12)
        dt = self.dt or 1.0
        for it in range(iters):
            chi = nt / nu
            fv1 = np.where(nt > 0, chi**3 / (chi**3 + cv1**3), 0.0)
            U, dUdy = self.velocity(np.maximum(nt, 0) * fv1)
            S = np.abs(dUdy)
            if neg:
                pos = nt >= 0
            else:
                nt = np.maximum(nt, 0)
                pos = np.ones_like(nt, bool)
            fv2 = 1 - chi / (1 + chi * fv1)
            Sb = nt * fv2 / (kap**2 * d**2)
            St = np.where(Sb >= -0.7 * S, S + Sb, S + S * (0.49 * S + 0.9 * Sb) / ((0.9 - 2 * 0.7) * S - Sb))
            St = np.maximum(St, 1e-12)
            r = np.minimum(nt / (St * kap**2 * d**2), 10.0)
            g = r + cw2 * (r**6 - r)
            fw = g * ((1 + cw3**6) / (g**6 + cw3**6)) ** (1 / 6)
            dn = ddy(nt, y)
            prod = np.where(pos, cb1 * St * nt, cb1 * S * nt)
            dest_coef = np.where(pos, cw1 * fw * nt / d**2, -cw1 * nt / d**2)
            fn = np.where(pos, 1.0, (16 + chi**3) / (16 - chi**3))
            Gam = (nu + fn * nt) / sig
            rhs = nt / dt + prod + cb2 / sig * dn**2
            a = 1 / dt + np.maximum(dest_coef, 0)
            rhs = rhs - np.minimum(dest_coef, 0) * nt
            ab, b = diffusion_matrix(Gam, y, a, rhs, 0.0)
            new = self.relax * solve_banded((1, 1), ab, b) + (1 - self.relax) * nt
            res = np.abs(new - nt).max() / max(np.abs(new).max(), 1e-30)
            nt = new
            if res < 1e-10 and it > 50:
                break
        chi = nt / nu
        nut = np.where(nt > 0, nt * chi**3 / (chi**3 + cv1**3), 0.0)
        return nut, dict(iterations=it + 1, residual=res, kappa_model=0.41)

    # ------------------------------------------------------------ k-omega family
    def _komega(self, iters, kind):
        y, nu = self.y, self.nu
        bstar = 0.09
        k = np.full_like(y, 0.5)
        k[0] = 0
        y1 = y[1]
        w = np.maximum(np.sqrt(k) / (0.3 * np.maximum(y, y1)), 1.0)
        dt = self.dt or 1.0
        kap = 0.41
        for it in range(iters):
            dk, dw = ddy(k, y), ddy(w, y)
            if kind in ("BSL", "SST"):
                s1 = (0.5 if kind == "BSL" else 0.85, 0.5, 0.075)
                s2 = (1.0, 0.856, 0.0828)
                CD = np.maximum(2 * s2[1] / w * dk * dw, 1e-20)
                yy = np.maximum(y, 1e-12)
                arg1 = np.minimum(
                    np.maximum(np.sqrt(np.maximum(k, 0)) / (bstar * w * yy), 500 * nu / (yy**2 * w)),
                    4 * s2[1] * k / (CD * yy**2),
                )
                F1 = np.tanh(arg1**4)
                sk = F1 * s1[0] + (1 - F1) * s2[0]
                sw = F1 * s1[1] + (1 - F1) * s2[1]
                beta = F1 * s1[2] + (1 - F1) * s2[2]
                g1 = s1[2] / bstar - s1[1] * kap**2 / np.sqrt(bstar)
                g2 = s2[2] / bstar - s2[1] * kap**2 / np.sqrt(bstar)
                gam = F1 * g1 + (1 - F1) * g2
                cross = 2 * (1 - F1) * s2[1] / w * dk * dw
                if kind == "SST":
                    arg2 = np.maximum(2 * np.sqrt(np.maximum(k, 0)) / (bstar * w * yy), 500 * nu / (yy**2 * w))
                    F2 = np.tanh(arg2**2)
                    _, dUdy0 = self.velocity(k / w)
                    nut = 0.31 * k / np.maximum(0.31 * w, np.abs(dUdy0) * F2)
                else:
                    nut = k / w
            elif kind == "Wilcox1988":
                sk, sw, beta, gam, cross = 0.5, 0.5, 3 / 40, 5 / 9, 0.0
                nut = k / w
            else:  # Wilcox2006
                sk, sw, beta, gam = 0.6, 0.5, 0.0708, 13 / 25
                cross = np.where(dk * dw > 0, 0.125 / w * dk * dw, 0.0)
                _, dUdy0 = self.velocity(k / w)
                wt = np.maximum(w, 7 / 8 * np.abs(dUdy0) / np.sqrt(bstar))
                nut = k / wt
            nut = np.maximum(nut, 0)
            nut[0] = 0
            U, dUdy = self.velocity(nut)
            P = nut * dUdy**2
            if kind == "SST":
                P = np.minimum(P, 10 * bstar * k * w)
            # k equation
            ab, b = diffusion_matrix(nu + sk * nut, y, 1 / dt + bstar * w, k / dt + P, 0.0)
            kn = np.maximum(solve_banded((1, 1), ab, b), 1e-14)
            kn[0] = 0
            # omega equation, production gamma * P / nut (= gamma S^2)
            Pw = gam * dUdy**2
            if kind == "SST":
                Pw = gam * P / np.maximum(nut, 1e-30)
            wwall = 60 * nu / ((0.075 if kind in ("BSL", "SST") else beta) * y1**2)
            rhs = w / dt + Pw + np.maximum(cross, 0)
            a = 1 / dt + beta * w + np.maximum(-cross, 0) / w
            ab, b = diffusion_matrix(nu + sw * nut, y, a, rhs, wwall)
            wn = np.maximum(solve_banded((1, 1), ab, b), 1e-10)
            res = max(np.abs(kn - k).max() / kn.max(), np.abs(wn - w).max() / wn.max())
            k, w = kn, wn
            if res < 1e-10 and it > 50:
                break
        if kind == "Wilcox1988":
            kap_m = np.sqrt(np.sqrt(bstar) * (3 / 40 / bstar - 5 / 9) / 0.5)
        elif kind == "Wilcox2006":
            kap_m = np.sqrt(np.sqrt(bstar) * (0.0708 / bstar - 13 / 25) / 0.5)
        else:
            kap_m = 0.41
        return nut, dict(iterations=it + 1, residual=res, kappa_model=float(kap_m))

    # ------------------------------------------------------------ low-Re k-epsilon
    def _keps(self, iters, kind):
        y, nu = self.y, self.nu
        k = np.full_like(y, 0.5)
        k[0] = 0
        e = np.full_like(y, 0.5)
        e[0] = 0
        dt = self.dt or 1.0
        Cmu, s_k, s_e = 0.09, 1.0, 1.3
        C1, C2 = (1.44, 1.92) if kind == "LaunderSharma" else (1.35, 1.8)
        ystar = np.maximum(y, 1e-12)
        for it in range(iters):
            kp = np.maximum(k, 1e-14)
            ep = np.maximum(e, 1e-14)
            Rt = kp**2 / (nu * ep)
            if kind == "LaunderSharma":
                fmu = np.exp(-3.4 / (1 + Rt / 50) ** 2)
                f2 = 1 - 0.3 * np.exp(-(Rt**2))
            else:
                yplus = ystar / nu
                fmu = 1 - np.exp(-0.0115 * yplus)
                f2 = 1 - 0.22 * np.exp(-((Rt / 6) ** 2))
            nut = Cmu * fmu * kp**2 / ep
            nut[0] = 0
            U, dUdy = self.velocity(nut)
            P = nut * dUdy**2
            if kind == "LaunderSharma":
                D = 2 * nu * ddy(np.sqrt(kp), y) ** 2
                E = 2 * nu * nut * ddy(dUdy, y) ** 2
                ak = 1 / dt + ep / kp
                rk = k / dt + P - D
                ae = 1 / dt + C2 * f2 * ep / kp
                re = e / dt + C1 * ep / kp * P + E
            else:
                yplus = ystar / nu
                ak = 1 / dt + ep / kp + 2 * nu / ystar**2
                rk = k / dt + P
                ae = 1 / dt + C2 * f2 * ep / kp + 2 * nu / ystar**2 * np.exp(-0.5 * yplus)
                re = e / dt + C1 * ep / kp * P
            ab, b = diffusion_matrix(nu + nut / s_k, y, ak, rk, 0.0)
            kn = np.maximum(self.relax * solve_banded((1, 1), ab, b) + (1 - self.relax) * k, 0)
            kn[0] = 0
            ab, b = diffusion_matrix(nu + nut / s_e, y, ae, re, 0.0)
            en = np.maximum(self.relax * solve_banded((1, 1), ab, b) + (1 - self.relax) * e, 0)
            en[0] = 0
            res = max(np.abs(kn - k).max() / max(kn.max(), 1e-30), np.abs(en - e).max() / max(en.max(), 1e-30))
            k, e = kn, en
            if res < 1e-10 and it > 50:
                break
        kap_m = float(np.sqrt((C2 - C1) * s_e * np.sqrt(Cmu)))
        return nut, dict(iterations=it + 1, residual=res, kappa_model=kap_m)

    def solve(self, iters=20000):
        t0 = _time.perf_counter()
        if self.laminar:
            nut, info = np.zeros_like(self.y), dict(iterations=0, residual=0.0, kappa_model=None)
        elif self.model in ("SA", "SA-neg"):
            nut, info = self._sa(iters, self.model == "SA-neg")
        elif self.model in ("Wilcox1988", "Wilcox2006", "BSL", "SST"):
            nut, info = self._komega(iters, self.model)
        else:
            nut, info = self._keps(iters, self.model)
        U, dUdy = self.velocity(nut)
        Ub = float(np.trapezoid(U, self.y))
        tau_total = (self.nu + nut) * dUdy
        return dict(
            U=U,
            nut=nut,
            y=self.y,
            U_bulk=Ub,
            runtime=_time.perf_counter() - t0,
            stress_balance_error=float(np.abs(tau_total - (1 - self.y)).max()),
            stable=bool(np.all(np.isfinite(U))),
            **info,
        )


def log_slope_kappa(sol, Re_tau):
    yp = sol["y"] * Re_tau
    sel = (yp > 50) & (yp < 0.15 * Re_tau)
    slope = np.polyfit(np.log(yp[sel]), sol["U"][sel], 1)[0]
    return 1.0 / slope


def rans_verify(model, Re_tau=395.0):
    out = {}
    sols = [Channel(model, Re_tau, n).solve() for n in (64, 128, 256)]
    Ub = [s["U_bulk"] for s in sols]
    e1, e2 = abs(Ub[0] - Ub[1]), abs(Ub[1] - Ub[2])
    out["U_bulk"] = Ub
    out["order"] = float(np.log(e1 / e2) / np.log(2)) if e2 > 0 else float("inf")
    out["converged_residual"] = max(s["residual"] for s in sols)
    out["stress_balance_error"] = max(s["stress_balance_error"] for s in sols)
    lam = Channel(model, Re_tau, 128, laminar=True).solve()
    y = lam["y"]
    out["laminar_limit_error"] = float(np.abs(lam["U"] - Re_tau * (y - y * y / 2)).max() / (Re_tau / 2))
    sa = model in ("SA", "SA-neg")
    hc = Channel(model, 2000.0, 256, dt=0.2 if sa else 0.02)
    hc.relax = 0.1 if sa else min(hc.relax, 0.5)
    hi = hc.solve(30000)
    out["high_re_residual"] = hi["residual"]
    kap = log_slope_kappa(hi, 2000.0)
    out["kappa_effective"] = float(kap)
    out["kappa_model"] = sols[-1]["kappa_model"]
    out["kappa_rel_error"] = abs(kap - sols[-1]["kappa_model"]) / sols[-1]["kappa_model"]
    out["stable"] = all(s["stable"] for s in sols)
    out["runtime"] = sum(s["runtime"] for s in sols)
    out["nut_nonnegative"] = bool(all((s["nut"] >= -1e-14).all() for s in sols))
    return out
