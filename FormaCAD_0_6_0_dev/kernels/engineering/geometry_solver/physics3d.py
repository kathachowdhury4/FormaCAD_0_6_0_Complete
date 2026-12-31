"""Physics modules on a converged 3D flow field (Flow3D): conservative steady scalar transport (heat, gas holdup
with drift-flux slip, mixture fraction, NO, CO) and Lagrangian particle tracking (deposition, erosion)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spl

from kernels.engineering.flow_core.errors import ConvergenceError
from kernels.engineering.field_models.wave2_ext import oka_erosion

from kernels.engineering.geometry_solver.flow3d import Flow3D


@dataclass
class ScalarResult:
    phi: np.ndarray
    outflow: float  # sum over outlet faces of F phi
    inflow: float  # sum over inlet faces of F phi_in
    wall_out: float  # flux leaving through permeable walls (drift-flux degassing) or fixed-value walls
    source: float  # integral of the volumetric source


def transport(
    f: Flow3D,
    gamma: np.ndarray | float,
    source: np.ndarray | None,
    inlet: np.ndarray | float,
    slip_z: float = 0.0,
    top_permeable: bool = False,
    fixed: list | None = None,
    linear_sink: np.ndarray | None = None,
) -> ScalarResult:
    """Steady upwind finite-volume transport: div(F phi) - div(Gamma grad phi) = S - k phi.
    F = face velocity (+ slip_z on z-faces for a dispersed phase). Inlet Dirichlet, outlet outflow, lateral walls
    no-flux (the top wall can let the dispersed phase leave). fixed = [(mask, value), ...] imposes cell values."""
    g = f.grid
    nx, ny, nz = g.n
    N = nx * ny * nz
    cid = np.arange(N).reshape(g.n)
    gam = np.broadcast_to(np.asarray(gamma, float), g.n)
    rows, cols, vals = [], [], []
    b = np.zeros(N)
    diag = np.zeros(N)
    vol = float(np.prod(g.h))
    if source is not None:
        b += np.asarray(source).ravel() * vol
    if linear_sink is not None:
        diag += np.asarray(linear_sink).ravel() * vol
    inl = np.broadcast_to(np.asarray(inlet, float), (ny, nz))
    inflow = outflow = wall_out = 0.0
    for c in range(3):
        area = vol / g.h[c]
        F = f.u[c] * area
        if c == 2 and slip_z:
            F = F + slip_z * area * (np.arange(nz + 1)[None, None, :] > 0) * (np.arange(nz + 1)[None, None, :] < nz)
        # interior faces between cell lo and hi along c
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        mid = [slice(None)] * 3
        lo[c], hi[c], mid[c] = slice(0, -1), slice(1, None), slice(1, -1)
        Fi = F[tuple(mid)].ravel()
        cl = cid[tuple(lo)].ravel()
        ch = cid[tuple(hi)].ravel()
        D = (
            (2 * gam[tuple(lo)] * gam[tuple(hi)] / np.maximum(gam[tuple(lo)] + gam[tuple(hi)], 1e-300)).ravel()
            * area
            / g.h[c]
        )
        # upwind convection + diffusion, assembled for both cells
        fp, fn = np.maximum(Fi, 0), np.maximum(-Fi, 0)
        np.add.at(diag, cl, fp + D)
        np.add.at(diag, ch, fn + D)
        rows += [cl, ch]
        cols += [ch, cl]
        vals += [-(fn + D), -(fp + D)]
        if c == 0:
            Fin = F[0].ravel()
            c0 = cid[0].ravel()
            Din = 2 * gam[0].ravel() * area / g.h[0]
            np.add.at(diag, c0, Din)
            b[c0] += (np.maximum(Fin, 0) + Din) * inl.ravel()
            inflow = float((np.maximum(Fin, 0) * inl.ravel()).sum())
            Fout = F[-1].ravel()
            cL = cid[-1].ravel()
            np.add.at(diag, cL, Fout)  # net outlet flux, both signs (re-entering fluid carries phi_P)
            out_cells = cL
            out_flux = Fout
        if c == 2 and slip_z and top_permeable:
            ctop = cid[:, :, -1].ravel()
            np.add.at(diag, ctop, slip_z * area)
            top_cells = ctop
    A0 = sps.coo_matrix(
        (np.concatenate(vals + [diag]), (np.concatenate(rows + [np.arange(N)]), np.concatenate(cols + [np.arange(N)]))),
        shape=(N, N),
    ).tocsr()
    b0 = b.copy()
    if fixed:
        for mask, value in fixed:
            m = np.asarray(mask).ravel()
            diag[m] += 1e12
            b[m] += 1e12 * value
    A = sps.coo_matrix(
        (np.concatenate(vals + [diag]), (np.concatenate(rows + [np.arange(N)]), np.concatenate(cols + [np.arange(N)]))),
        shape=(N, N),
    ).tocsc()
    try:
        phi = spl.spsolve(A, b)
    except (RuntimeError, ValueError) as e:
        raise ConvergenceError("scalar transport solve failed", context={"error": repr(e)}) from e
    outflow = float((out_flux * phi[out_cells]).sum())
    if slip_z and top_permeable:
        wall_out = float((slip_z * (vol / g.h[2]) * phi[top_cells]).sum())
    din = 2 * gam[0].ravel() * (vol / g.h[0]) / g.h[0]
    inflow_total = inflow + float((din * (inl.ravel() - phi[cid[0].ravel()])).sum())
    S_tot = float(np.asarray(source).sum() * vol) if source is not None else 0.0
    if linear_sink is not None:
        S_tot -= float((np.asarray(linear_sink).ravel() * phi).sum() * vol)
    if fixed:  # heat/species supplied by fixed-value cells: residual of the un-penalised equations there
        res = A0 @ phi - b0
        for mask, _ in fixed:
            S_tot += float(res[np.asarray(mask).ravel()].sum())
    return ScalarResult(phi.reshape(g.n), outflow, inflow_total, wall_out, S_tot)


def balance_error(r: ScalarResult) -> float:
    """Global conservation residual: in + sources - out - wall, relative to the largest term."""
    scale = max(abs(r.inflow), abs(r.outflow), abs(r.source), abs(r.wall_out), 1e-30)
    return abs(r.inflow + r.source - r.outflow - r.wall_out) / scale


# ---- reacting: Burke-Schumann flame sheet + thermal NO + CO burnout ------------------------------------------------
R = 8.314462618


def burke_schumann_T(Z: np.ndarray, Z_st: float, T_air: float, T_fuel: float, dT_st: float) -> np.ndarray:
    T_lean = T_air + (T_fuel - T_air) * Z + dT_st * Z / Z_st
    T_rich = T_air + (T_fuel - T_air) * Z + dT_st * (1 - Z) / (1 - Z_st)
    return np.where(Z <= Z_st, T_lean, T_rich)


def thermal_no_rate(T: np.ndarray, X_O2: float = 0.04, X_N2: float = 0.75, P: float = 101325.0) -> np.ndarray:
    """Initial thermal-NO formation rate 2 k1f [O][N2] (equilibrium O), kg NO / m3 / s."""
    c = P / (R * T)
    k1f = 1.8e8 * np.exp(-38370 / T)
    O = 3.97e5 * T**-0.5 * np.sqrt(X_O2 * c) * np.exp(-31090 / T)
    return 2 * k1f * O * X_N2 * c * 0.030


# ---- Lagrangian particles ------------------------------------------------------------------------------------------
def interp_velocity(f: Flow3D, x: np.ndarray) -> np.ndarray:
    """Trilinear interpolation of each staggered velocity component to points x (k, 3)."""
    g = f.grid
    out = np.zeros_like(x)
    for c in range(3):
        a = f.u[c]
        # coordinates of the c-component nodes: faces along c, centres along the others
        idx = []
        w = []
        for d in range(3):
            s = x[:, d] / g.h[d] - (0.0 if d == c else 0.5)
            s = np.clip(s, 0, a.shape[d] - 1 - 1e-9)
            i0 = np.floor(s).astype(int)
            idx.append(i0)
            w.append(s - i0)
        acc = np.zeros(len(x))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    ww = (w[0] if dx else 1 - w[0]) * (w[1] if dy else 1 - w[1]) * (w[2] if dz else 1 - w[2])
                    acc += (
                        ww
                        * a[
                            np.minimum(idx[0] + dx, a.shape[0] - 1),
                            np.minimum(idx[1] + dy, a.shape[1] - 1),
                            np.minimum(idx[2] + dz, a.shape[2] - 1),
                        ]
                    )
        out[:, c] = acc
    return out


def schiller_naumann_tau(d: float, rho_p: float, mu: float, re: np.ndarray) -> np.ndarray:
    return rho_p * d * d / (18 * mu) / (1 + 0.15 * np.maximum(re, 0) ** 0.687)


def track_particles(
    f: Flow3D,
    d: float,
    rho_p: float,
    rho_f: float,
    mu: float,
    n: int = 400,
    gravity: float = 9.81,
    hv_gpa: float = 1.5,
    seed: int = 0,
    max_steps: int = 4000,
) -> dict:
    """Inject n particles uniformly over the inlet with the local fluid velocity and track them (Schiller-Naumann
    drag + gravity, -z). Impacts on solids or walls deposit the particle and add Oka erosion at that wall cell."""
    g = f.grid
    rng = np.random.default_rng(seed)
    x = np.column_stack([np.full(n, 1e-6), rng.uniform(0.05, 0.95, n) * g.L[1], rng.uniform(0.05, 0.95, n) * g.L[2]])
    v = interp_velocity(f, x)
    alive = np.ones(n, bool)
    state = np.zeros(n, int)  # 0 in flight, 1 deposited, 2 escaped
    erosion = np.zeros(g.n)
    imp_speed, imp_angle = [], []
    dt = 0.25 * min(g.h) / max(f.U_in, 1e-9)
    for _ in range(max_steps):
        if not alive.any():
            break
        ia = np.nonzero(alive)[0]
        uf = interp_velocity(f, x[ia])
        slip = uf - v[ia]
        re = rho_f * np.linalg.norm(slip, axis=1) * d / mu
        tau = schiller_naumann_tau(d, rho_p, mu, re)
        e = np.exp(-dt / tau)
        vg = np.array([0.0, 0.0, -gravity * (1 - rho_f / rho_p)])
        vt = uf + vg[None, :] * tau[:, None]  # terminal-velocity-relative relaxation (exact for frozen uf)
        v_new = vt + (v[ia] - vt) * e[:, None]
        x_new = x[ia] + vt * dt + (v[ia] - vt) * (tau * (1 - e))[:, None]
        cell = np.floor(x_new / np.array(g.h)).astype(int)
        esc = cell[:, 0] >= g.n[0]
        out_wall = (
            (cell[:, 1] < 0) | (cell[:, 1] >= g.n[1]) | (cell[:, 2] < 0) | (cell[:, 2] >= g.n[2]) | (cell[:, 0] < 0)
        )
        cc = np.clip(cell, 0, np.array(g.n) - 1)
        hit_solid = g.solid[cc[:, 0], cc[:, 1], cc[:, 2]] & ~esc
        hit = (out_wall | hit_solid) & ~esc
        for k in np.nonzero(hit)[0]:
            vel = v_new[k]
            sp = float(np.linalg.norm(vel))
            # impact angle against the face crossed (approximated by the dominant velocity component)
            normal = np.argmax(np.abs(vel))
            ang = math.asin(min(abs(vel[normal]) / max(sp, 1e-12), 1.0))
            imp_speed.append(sp)
            imp_angle.append(ang)
            ce = np.clip(np.floor(x[ia[k]] / np.array(g.h)).astype(int), 0, np.array(g.n) - 1)
            erosion[tuple(ce)] += oka_erosion(sp, ang, d * 1e6, hv_gpa)  # mm3 per kg of impacting particles
        state[ia[hit]] = 1
        state[ia[esc]] = 2
        alive[ia[hit | esc]] = False
        keep = ~(hit | esc)
        x[ia[keep]] = x_new[keep]
        v[ia[keep]] = v_new[keep]
    return {
        "deposited": int((state == 1).sum()),
        "escaped": int((state == 2).sum()),
        "suspended": int((state == 0).sum()),
        "injected": n,
        "erosion_cells": erosion,
        "impact_speed": np.array(imp_speed),
        "impact_angle": np.array(imp_angle),
    }
