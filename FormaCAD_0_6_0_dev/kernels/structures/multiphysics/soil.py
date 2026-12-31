"""Selected source functions from user library civil/analysis_more.py.
No industry qualification implied.
"""

from __future__ import annotations
import math
import numpy as np


def biot_1d(H=10.0, n=100, E_oed=10e6, k=1e-8, gw=9.81e3, q=100e3, t_end=None, nt=2000):
    """Top drained, bottom impermeable; unknowns u (settlement, at nodes) and p (pore pressure, at cells).
    Equilibrium: d(sigma')/dz = dp/dz with sigma' = E_oed du/dz, top total stress -q; flow: d(eps_v)/dt = (k/gw) d2p/dz2."""
    cv = k * E_oed / gw
    t_end = t_end or 0.8 * H * H / cv
    dz = H / n
    dt = t_end / nt
    (np.arange(n) + 0.5) * dz
    p = np.full(n, q)
    eps = np.zeros(n)
    # sigma' = q - p in 1-D (total stress uniform); eps = sigma'/E_oed; flow equation for p
    a = k / gw * E_oed * dt / dz**2
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = 1 + 2 * a
        if i > 0:
            A[i, i - 1] = -a
        if i < n - 1:
            A[i, i + 1] = -a
    A[0, 0] = 1 + 3 * a  # drained top (p = 0 at z = 0, half cell)
    A[n - 1, n - 1] = 1 + a  # impermeable bottom
    hist = []
    for s in range(nt):
        p = np.linalg.solve(A, p)
        eps = (q - p) / E_oed
        settle = float(np.sum(eps) * dz)
        hist.append(((s + 1) * dt, settle))
    return np.array(hist), cv, q * H / E_oed


def terzaghi_U(Tv, terms=300):
    m = np.arange(terms)
    M = math.pi * (2 * m + 1) / 2
    return 1 - float(np.sum(2 / M**2 * np.exp(-(M**2) * Tv)))


def column_shortening(n_storeys=30, h=3.5, A=0.64, E28=34e9, P_floor=800e3, cycle=7.0, phi_u=2.0, t_obs=3650.0):
    """Level j cast at t_j = j cycle; each floor load P applied when the floor above is cast. Shortening of the column
    segment j due to every load placed after its casting: elastic + creep (ACI-type phi(t, t0) with loading-age factor)."""
    tc = np.arange(n_storeys) * cycle
    phi = lambda dt, t0: phi_u * 1.25 * t0**-0.118 * dt**0.6 / (10 + dt**0.6) if dt > 0 else 0.0
    E = lambda t: E28 * math.sqrt(t / (4 + 0.85 * t)) if t > 0 else E28 * 1e-3
    el = np.zeros(n_storeys)
    cr = np.zeros(n_storeys)
    for j in range(n_storeys):
        for i in range(j + 1, n_storeys):  # load from floor i applied at its casting time
            t0 = tc[i] - tc[j]
            d = P_floor * h / (A * E(t0))
            el[j] += d
            cr[j] += d * phi(t_obs - tc[i], t0)
    return el, cr


def map_wind_pressures(cp_grid, xg, zg, panels, q_ref):
    """Overlap-weighted (conservative) average of a gridded Cp field over rectangular panels (x0, x1, z0, z1)."""
    forces = []
    np.diff(xg)
    np.diff(zg)
    for x0, x1, z0, z1 in panels:
        wx = np.clip(np.minimum(xg[1:], x1) - np.maximum(xg[:-1], x0), 0, None)
        wz = np.clip(np.minimum(zg[1:], z1) - np.maximum(zg[:-1], z0), 0, None)
        area = (x1 - x0) * (z1 - z0)
        cp = float(wz @ cp_grid @ wx) / area
        forces.append((cp, q_ref * cp * area, 0.5 * (z0 + z1)))
    return forces


def lining_interaction(p0, r, t, E_g, nu_g, E_l, nu_l):
    """K0 = 1, lining installed before loading (no relaxation): ground hole convergence u = (1+nu_g) r (p0 - ps) / E_g,
    thin ring u = ps r^2 (1 - nu_l^2) / (E_l t)  ->  ps."""
    cg = (1 + nu_g) * r / E_g
    cl = r * r * (1 - nu_l**2) / (E_l * t)
    ps = p0 * cg / (cg + cl)
    return ps, ps * r
