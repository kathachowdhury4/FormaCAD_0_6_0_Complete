"""Built-in 3D conjugate-heat-transfer solver for cold-plate / heat-sink type assets.

3D finite-volume conduction in the base plate (Lx x Ly x t from the client's Geometry sheet) with the heat load
applied over the component footprint on the bottom face, and the top face cooled by coolant flowing along x
through the fin channels. The convective coefficient comes from the channel flow (laminar Nu = 7.54 / Gnielinski,
blended), with fin efficiency; the coolant temperature rises along x by energy balance and is coupled to the
plate in one monolithic sparse linear system. Outputs the hotspot temperature and the coolant outlet temperature.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spl

from kernels.engineering.flow_core.errors import ConvergenceError, InputDataError


@dataclass
class ColdPlate:
    Lx: float
    Ly: float
    t: float
    k_solid: float
    n_channels: int
    gap: float
    fin_t: float
    fin_h: float
    rho_f: float = 998.0
    mu_f: float = 1.0e-3
    cp_f: float = 4180.0
    k_f: float = 0.6
    footprint: tuple[float, float] = (0.4, 0.6)  # fraction of Lx, Ly covered by the heat source (centred)


def channel_h(p: ColdPlate, flow_m3s: float) -> tuple[float, float]:
    """Convective coefficient in one channel and the effective plate conductance per unit plate area."""
    a_ch = p.gap * p.fin_h
    u = flow_m3s / (p.n_channels * a_ch)
    dh = 2 * p.gap * p.fin_h / (p.gap + p.fin_h)
    re = p.rho_f * u * dh / p.mu_f
    pr = p.mu_f * p.cp_f / p.k_f
    nu_lam = 7.54
    if re > 3000:
        f = (0.79 * math.log(re) - 1.64) ** -2
        nu_t = (f / 8) * (re - 1000) * pr / (1 + 12.7 * math.sqrt(f / 8) * (pr ** (2 / 3) - 1))
    else:
        f = (0.79 * math.log(3000) - 1.64) ** -2
        nu_t = (f / 8) * 2000 * pr / (1 + 12.7 * math.sqrt(f / 8) * (pr ** (2 / 3) - 1))
    w = min(max((re - 2300) / 700, 0.0), 1.0)
    nu = (1 - w) * nu_lam + w * nu_t
    h = nu * p.k_f / dh
    m = math.sqrt(2 * h / (p.k_solid * p.fin_t))
    eta = math.tanh(m * p.fin_h) / (m * p.fin_h)
    wetted_per_width = p.n_channels * (p.gap + 2 * eta * p.fin_h)
    return h, h * wetted_per_width / p.Ly


def solve_plate(
    p: ColdPlate,
    Q: float,
    Tin: float,
    flow_m3s: float,
    n: tuple[int, int, int] = (32, 16, 8),
    h_eff: float | None = None,
) -> dict[str, float]:
    if min(p.Lx, p.Ly, p.t, flow_m3s) <= 0 or Q < 0:
        raise InputDataError("cold plate needs positive dimensions, flow and heat load")
    nx, ny, nz = n
    dx, dy, dz = p.Lx / nx, p.Ly / ny, p.t / nz
    if h_eff is None:
        _, h_eff = channel_h(p, flow_m3s)
    N = nx * ny * nz
    idx = lambda i, j, k: i + nx * (j + ny * k)  # noqa: E731
    rows, cols, vals = [], [], []
    diag = np.zeros(N)
    for di, dj, dk, area, d in ((1, 0, 0, dy * dz, dx), (0, 1, 0, dx * dz, dy), (0, 0, 1, dx * dy, dz)):
        g = p.k_solid * area / d
        I, J, K = np.meshgrid(np.arange(nx - di), np.arange(ny - dj), np.arange(nz - dk), indexing="ij")
        a = idx(I, J, K).ravel()
        b = idx(I + di, J + dj, K + dk).ravel()
        rows += [a, b, a, b]
        cols += [b, a, a, b]
        vals += [np.full(a.size, -g), np.full(a.size, -g), np.full(a.size, g), np.full(a.size, g)]
    xc = (np.arange(nx) + 0.5) * dx
    yc = (np.arange(ny) + 0.5) * dy
    fx, fy = p.footprint
    src = (np.abs(xc[:, None] - p.Lx / 2) <= fx * p.Lx / 2 + 1e-12) & (
        np.abs(yc[None, :] - p.Ly / 2) <= fy * p.Ly / 2 + 1e-12
    )
    area_src = src.sum() * dx * dy
    b_src = np.zeros(N)
    I, J = np.nonzero(src)
    b_src[idx(I, J, 0)] = Q / area_src * dx * dy
    G = 1.0 / (1.0 / h_eff + 0.5 * dz / p.k_solid) * dx * dy  # top-face conductance cell -> coolant
    top = np.array([[idx(i, j, nz - 1) for j in range(ny)] for i in range(nx)])
    diag[top.ravel()] += G
    mcp = p.rho_f * flow_m3s * p.cp_f
    # Monolithic linear system in [T (N cells), Tc (nx coolant slabs)]; no fixed-point iteration needed.
    # Plate: ... + G (T_top - Tc_i) = source.   Coolant slab i (midpoint of the slab energy balance):
    #   mcp Tc_i - sum_{l<i} q_l - q_i / 2 = mcp Tin,   q_l = sum_j G (T_top(l, j) - Tc_l)
    tr, tc_, tv = [], [], []
    for i in range(nx):
        for j in range(ny):
            tr.append(top[i, j])
            tc_.append(N + i)
            tv.append(-G)
    cr, cc, cv = [], [], []
    for i in range(nx):
        cr.append(N + i)
        cc.append(N + i)
        cv.append(mcp + 0.5 * G * ny)
        for l_ in range(i + 1):
            w = 0.5 if l_ == i else 1.0
            for j in range(ny):
                cr.append(N + i)
                cc.append(top[l_, j])
                cv.append(-w * G)
            if l_ < i:
                cr.append(N + i)
                cc.append(N + l_)
                cv.append(w * G * ny)
    R_ = np.concatenate(rows + [np.arange(N), np.array(tr), np.array(cr)])
    C_ = np.concatenate(cols + [np.arange(N), np.array(tc_), np.array(cc)])
    V_ = np.concatenate(vals + [diag, np.array(tv), np.array(cv)])
    A = sps.coo_matrix((V_, (R_, C_)), shape=(N + nx, N + nx)).tocsc()
    b = np.concatenate([b_src, np.full(nx, mcp * Tin)])
    try:
        sol = spl.spsolve(A, b)
    except (RuntimeError, ValueError) as e:
        raise ConvergenceError("cold-plate linear solve failed", context={"error": repr(e)}) from e
    if not np.all(np.isfinite(sol)):
        raise ConvergenceError("cold-plate solution not finite")
    T, Tc = sol[:N], sol[N:]
    q_col = (G * (T[top] - Tc[:, None])).sum(axis=1)
    # hotspot on the heated (bottom) surface: cell centre + flux * dz/(2k) (exact for the linear profile)
    bottom = T[idx(*np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij"), 0)]
    q_b = np.where(src, Q / area_src, 0.0)
    T_surface = bottom + q_b * dz / (2 * p.k_solid)
    return {
        "T_hot": float(max(T.max(), T_surface.max())),
        "T_out": float(Tin + q_col.sum() / mcp),
        "Q_to_coolant": float(q_col.sum()),
        "h_eff": float(h_eff),
    }


def verify_cold_plate() -> dict[str, float]:
    """Exact 1D limit, global energy balance and grid convergence (values, not pass/fail)."""
    p = ColdPlate(0.3, 0.1, 0.01, 167.0, 20, 0.004, 0.0015, 0.03, footprint=(1.0, 1.0))
    h = 5000.0
    flow = 1.0  # huge flow: coolant temperature rise negligible (Q / (rho cp V) ~ 1e-6 K)
    r = solve_plate(p, 3000.0, 20.0, flow, n=(16, 8, 8), h_eff=h)
    q2 = 3000.0 / (p.Lx * p.Ly)
    nx = 16
    exact = 20.0 + 3000.0 / (998 * flow * 4180) * (1 - 0.5 / nx) + q2 * (1 / h + p.t / p.k_solid)
    p2 = ColdPlate(0.3, 0.1, 0.01, 167.0, 20, 0.004, 0.0015, 0.03)
    rb = solve_plate(p2, 3000.0, 20.0, 2e-4, n=(24, 12, 6))
    # smooth problem (uniform heating, coolant warming along x) for the order of accuracy
    hots = [solve_plate(p, 3000.0, 20.0, 2e-5, n=(10 * m, 5 * m, 2 * m))["T_hot"] for m in (1, 2, 4)]
    p_obs = math.log2(abs(hots[0] - hots[1]) / abs(hots[1] - hots[2]))
    return {
        "analytic_1d_error": abs(r["T_hot"] - exact) / (exact - 20.0),
        "energy_balance_error": abs(rb["Q_to_coolant"] - 3000.0) / 3000.0,
        "grid_convergence_order": p_obs,
    }
