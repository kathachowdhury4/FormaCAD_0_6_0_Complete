"""Non-Newtonian and viscoelastic flow.

Closes G024: generalised-Newtonian viscosity laws (power law, Carreau-Yasuda, Cross, Bingham with Papanastasiou
regularisation, Herschel-Bulkley) used in a fully developed pipe-flow FV solver (Picard iteration on the apparent
viscosity) and an Oldroyd-B / Giesekus upper-convected constitutive integrator for general velocity gradients.
Verification: power-law pipe profile and flow rate (closed form), Buckingham-Reiner Bingham flow rate,
Oldroyd-B start-up of shear (analytic shear stress and first normal-stress difference), Giesekus steady shear
reducing to Oldroyd-B for alpha=0.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


def power_law(gd, K=1.0, n=0.5):
    return K * np.maximum(gd, 1e-12) ** (n - 1)


def carreau_yasuda(gd, mu0=1.0, mu_inf=0.0, lam=1.0, n=0.5, a=2.0):
    return mu_inf + (mu0 - mu_inf) * (1 + (lam * gd) ** a) ** ((n - 1) / a)


def cross(gd, mu0=1.0, mu_inf=0.0, lam=1.0, n=0.5):
    return mu_inf + (mu0 - mu_inf) / (1 + (lam * gd) ** (1 - n))


def bingham_papanastasiou(gd, tau_y=1.0, mu_p=1.0, m=1e4):
    gd = np.maximum(gd, 1e-14)
    return mu_p + tau_y * (1 - np.exp(-m * gd)) / gd


def herschel_bulkley(gd, tau_y=1.0, K=1.0, n=0.5, m=1e4):
    gd = np.maximum(gd, 1e-14)
    return K * gd ** (n - 1) + tau_y * (1 - np.exp(-m * gd)) / gd


def pipe_flow(visc, R=1.0, G=1.0, n=400, iters=500, tol=1e-10, relax=0.7):
    """Fully developed laminar pipe flow  (1/r) d/dr (r mu(|du/dr|) du/dr) = -G ; FV on cell centres, Picard."""
    rf = np.linspace(0, R, n + 1)
    rc = 0.5 * (rf[1:] + rf[:-1])
    dr = R / n
    u = G * (R * R - rc * rc) / 4
    muf = np.ones(n + 1)
    for it in range(iters):
        du = np.zeros(n + 1)
        du[1:-1] = np.diff(u) / dr
        du[-1] = (0 - u[-1]) / (dr / 2)
        mu_new = visc(np.abs(du))
        muf = relax * mu_new + (1 - relax) * muf if it else mu_new
        a = rf[1:-1] * muf[1:-1] / dr  # interior faces
        aw = np.concatenate([[0], a])
        ae = np.concatenate([a, [rf[-1] * muf[-1] / (dr / 2)]])
        A = diags([-a, aw + ae, -a], [-1, 0, 1], format="csc")
        un = spsolve(A, G * rc * dr)
        if np.abs(un - u).max() < tol * np.abs(un).max():
            u = un
            break
        u = un
    Q = float(np.sum(2 * np.pi * rc * u * dr))
    return rc, u, Q


def power_law_pipe_exact(r, R=1.0, G=1.0, K=1.0, n=0.5):
    u = n / (n + 1) * (G / (2 * K)) ** (1 / n) * (R ** (1 + 1 / n) - r ** (1 + 1 / n))
    Q = np.pi * n / (3 * n + 1) * (G / (2 * K)) ** (1 / n) * R ** (3 + 1 / n)
    return u, Q


def buckingham_reiner_Q(R=1.0, G=1.0, mu_p=1.0, tau_y=0.1):
    tw = G * R / 2
    phi = tau_y / tw
    return np.pi * R**4 * G / (8 * mu_p) * (1 - 4 / 3 * phi + phi**4 / 3) if phi < 1 else 0.0


class UpperConvected:
    """Polymer stress tau_p evolution for a prescribed velocity gradient L(t) (L_ij = du_i/dx_j):
    tau + lam * UCD(tau) + alpha lam/eta_p tau.tau = 2 eta_p D,  UCD(tau) = dtau/dt - L tau - tau L^T.
    alpha = 0 -> Oldroyd-B (with solvent viscosity added separately), alpha > 0 -> Giesekus."""

    def __init__(self, eta_p=1.0, lam=1.0, alpha=0.0):
        self.eta, self.lam, self.alpha = eta_p, lam, alpha

    def rhs(self, t, y, Lfun):
        T = y.reshape(3, 3)
        L = Lfun(t)
        D = 0.5 * (L + L.T)
        dT = L @ T + T @ L.T + (2 * self.eta * D - T - self.alpha * self.lam / self.eta * T @ T) / self.lam
        return dT.ravel()

    def integrate(self, Lfun, t_end, t_eval=None):
        return solve_ivp(
            self.rhs, (0, t_end), np.zeros(9), args=(Lfun,), method="LSODA", rtol=1e-10, atol=1e-12, t_eval=t_eval
        )


def verify() -> dict:
    out = {}
    rc, u, Q = pipe_flow(lambda g: power_law(g, 1.0, 0.5))
    ue, Qe = power_law_pipe_exact(rc)
    out["powerlaw_u_relerr"] = float(np.abs(u - ue).max() / ue.max())
    out["powerlaw_Q_relerr"] = abs(Q - Qe) / Qe
    rc, u, Q = pipe_flow(lambda g: bingham_papanastasiou(g, 0.1, 1.0, 1e5), n=800)
    Qb = buckingham_reiner_Q(tau_y=0.1)
    out["bingham_Q_relerr"] = abs(Q - Qb) / Qb
    rc, u, Q = pipe_flow(lambda g: carreau_yasuda(g, 1.0, 1.0))
    out["carreau_newtonian_limit_Q_relerr"] = abs(Q - np.pi / 8) / (np.pi / 8)
    gd, lam, eta = 2.0, 0.7, 1.3
    L = np.zeros((3, 3))
    L[0, 1] = gd
    ts = np.linspace(0.1, 3.0, 12)
    s = UpperConvected(eta, lam).integrate(lambda t: L, 3.0, ts)
    txy = s.y[1]
    N1 = s.y[0] - s.y[4]
    txy_ex = eta * gd * (1 - np.exp(-ts / lam))
    N1_ex = 2 * eta * lam * gd**2 * (1 - np.exp(-ts / lam) * (1 + ts / lam))
    out["oldroydB_txy_err"] = float(np.abs(txy - txy_ex).max())
    out["oldroydB_N1_err"] = float(np.abs(N1 - N1_ex).max())
    sg = UpperConvected(eta, lam, 0.0).integrate(lambda t: L, 30.0)
    out["giesekus0_steady_N1"] = [float(sg.y[0, -1] - sg.y[4, -1]), 2 * eta * lam * gd**2]
    sg2 = UpperConvected(eta, lam, 0.3).integrate(lambda t: L, 30.0)
    out["giesekus_shear_thinning"] = bool(sg2.y[1, -1] < eta * gd)
    out["pass"] = (
        out["powerlaw_u_relerr"] < 2e-3
        and out["powerlaw_Q_relerr"] < 2e-3
        and out["bingham_Q_relerr"] < 0.01
        and out["carreau_newtonian_limit_Q_relerr"] < 1e-4
        and out["oldroydB_txy_err"] < 1e-7
        and out["oldroydB_N1_err"] < 1e-7
        and abs(out["giesekus0_steady_N1"][0] - out["giesekus0_steady_N1"][1]) < 1e-6
        and out["giesekus_shear_thinning"]
    )
    return out
