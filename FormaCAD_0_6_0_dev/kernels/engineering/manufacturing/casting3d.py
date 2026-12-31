"""3-D casting simulation on a voxel grid: mould filling, solidification and shrinkage-porosity prediction (gap item 4).

Filling: gravity filling from the gate at the flow rate given by the sprue (Bernoulli with discharge coefficient). The
metal front advances to the lowest reachable empty cells first (hydrostatic filling order), which gives the fill time
of every cell. Metal loses heat to the mould while the cavity fills, so late-filled cells start cooler.

Solidification: explicit 3-D enthalpy method for metal and sand mould, with latent heat released linearly between
liquidus and solidus, and an interface heat-transfer coefficient between metal and mould. Per cell it records the
solidification time, the thermal gradient G and the cooling rate R at the solidus.

Defects
    Niyama criterion Ny = G / sqrt(R) (K^0.5 s^0.5 / mm); cells below the threshold are flagged as shrinkage-porosity
    risk. Isolated liquid pockets are regions of liquid cut off from the feeder; the volumetric shrinkage of each
    pocket (beta x pocket volume) becomes macro-shrinkage. Hot spots are the last cells to freeze.

Traditional:  Chvorinov's rule t = B (V/A)^n with n = 2, and the riser-modulus check (riser modulus >= 1.2 x casting).
Upgraded:     the 3-D fields above, which locate defects instead of giving one freeze time.
"""

from __future__ import annotations

import heapq
import math

import numpy as np
from scipy import ndimage


class CastingError(ValueError):
    pass


ALLOYS = {
    "A356": {
        "rho": 2685.0,
        "k": 150.0,
        "cp": 1000.0,
        "L": 389e3,
        "Tl": 615.0,
        "Ts": 555.0,
        "beta": 0.065,
        "niyama_crit": 0.3,
    },
    "steel_1025": {
        "rho": 7400.0,
        "k": 30.0,
        "cp": 750.0,
        "L": 272e3,
        "Tl": 1510.0,
        "Ts": 1460.0,
        "beta": 0.04,
        "niyama_crit": 1.0,
    },
    "grey_iron": {
        "rho": 7000.0,
        "k": 40.0,
        "cp": 750.0,
        "L": 230e3,
        "Tl": 1200.0,
        "Ts": 1150.0,
        "beta": 0.01,
        "niyama_crit": 0.8,
    },
}
SAND = {"rho": 1600.0, "k": 0.6, "cp": 1050.0}


def chvorinov_B(alloy: dict, mould: dict, T_pour: float, T0: float = 25.0) -> float:
    """Analytic mould constant for a sand mould (Flemings): B = (pi/4) [rho_m (L + cp dT_super) / (Tm - T0)]^2 / (k rho c)_mould."""
    Tm = 0.5 * (alloy["Tl"] + alloy["Ts"])
    Lp = alloy["L"] + alloy["cp"] * max(0.0, T_pour - Tm)
    return math.pi / 4 * (alloy["rho"] * Lp / (Tm - T0)) ** 2 / (mould["k"] * mould["rho"] * mould["cp"])


def chvorinov_time(V: float, A: float, B: float) -> float:
    return B * (V / A) ** 2


def fill_order(cavity: np.ndarray, gate: tuple, dx: float, flow_m3_s: float) -> np.ndarray:
    """Fill time of each cavity cell: lowest reachable cells first (z = axis 2, up), constant volumetric flow."""
    t = np.full(cavity.shape, np.nan)
    if not cavity[gate]:
        raise CastingError("the gate must be inside the cavity")
    seen = np.zeros_like(cavity, bool)
    pq = [(gate[2], 0, gate)]
    seen[gate] = True
    cell_v = dx**3
    n = 0
    k = 0
    nb = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    while pq:
        z, _, c = heapq.heappop(pq)
        n += 1
        t[c] = n * cell_v / flow_m3_s
        for d in nb:
            q = (c[0] + d[0], c[1] + d[1], c[2] + d[2])
            if all(0 <= q[i] < cavity.shape[i] for i in range(3)) and cavity[q] and not seen[q]:
                seen[q] = True
                k += 1
                heapq.heappush(pq, (q[2], k, q))
    return t


def sprue_flow(A_choke: float, height: float, Cd: float = 0.8) -> float:
    return Cd * A_choke * math.sqrt(2 * 9.81 * height)


def simulate(
    cavity: np.ndarray,
    dx: float,
    alloy: str = "A356",
    T_pour: float = 700.0,
    T_mould: float = 25.0,
    gate: tuple | None = None,
    flow_m3_s: float | None = None,
    h_int: float = 1500.0,
    mould_cells: int = 4,
    feeder: np.ndarray | None = None,
    t_max: float = 3600.0,
    report_every: int = 0,
) -> dict:
    """cavity: boolean voxels of casting (+ risers). feeder: boolean voxels of the riser(s) within the cavity."""
    al = ALLOYS[alloy]
    pad = mould_cells
    cav = np.pad(cavity, pad)
    fed = np.pad(feeder, pad) if feeder is not None else np.zeros_like(cav)
    nx, ny, nz = cav.shape
    # properties per cell
    rho = np.where(cav, al["rho"], SAND["rho"])
    k = np.where(cav, al["k"], SAND["k"])
    cp = np.where(cav, al["cp"], SAND["cp"])
    # filling: initial metal temperature reduced by heat loss during fill (lumped: dT = h A t / (rho c V) at the cell surface)
    T = np.full(cav.shape, float(T_mould))
    if gate is None:
        zz = np.argwhere(cavity)
        top = zz[zz[:, 2] == zz[:, 2].max()][0]
        gate = tuple(top)
    gate_p = tuple(g + pad for g in gate)
    q = flow_m3_s or sprue_flow((2 * dx) ** 2, 0.2)
    tf = fill_order(cav, gate_p, dx, q)
    fill_time = float(np.nanmax(tf))
    loss = h_int * 6 * dx**2 * np.nan_to_num(tf) / (al["rho"] * al["cp"] * dx**3) * (T_pour - T_mould) * 0.15
    T[cav] = np.maximum(al["Tl"] + 5.0, T_pour - loss[cav])

    # enthalpy formulation for metal: H = cp T + L f_l
    def fl_of_T(Tm):
        return np.clip((Tm - al["Ts"]) / (al["Tl"] - al["Ts"]), 0, 1)

    H = np.where(cav, al["cp"] * T + al["L"] * fl_of_T(T), cp * T)

    # face conductances (series resistances; metal-mould interface uses h_int)
    def face_g(axis):
        k1 = k
        k2 = np.roll(k, -1, axis)
        m1 = cav
        m2 = np.roll(cav, -1, axis)
        g = 1.0 / (dx / (2 * k1) + dx / (2 * k2))
        iface = m1 != m2
        g = np.where(iface, 1.0 / (dx / (2 * k1) + dx / (2 * k2) + 1.0 / h_int), g)
        sl = [slice(None)] * 3
        sl[axis] = -1
        g[tuple(sl)] = 0.0
        return g * dx**2

    G = [face_g(a) for a in range(3)]
    C = rho * dx**3
    alpha_max = max(al["k"] / (al["rho"] * al["cp"]), SAND["k"] / (SAND["rho"] * SAND["cp"]))
    dt = 0.15 * dx**2 / alpha_max
    t_sol = np.full(cav.shape, np.nan)
    grad_at = np.full(cav.shape, np.nan)
    rate_at = np.full(cav.shape, np.nan)
    T_prev = T.copy()
    pockets = []
    shrink_flag = np.zeros(cav.shape, bool)
    t = 0.0
    step = 0
    cav & (T > al["Ts"])
    while t < t_max:
        flux = np.zeros_like(T)
        for a in range(3):
            dT = np.roll(T, -1, a) - T
            f = G[a] * dT
            flux += f
            flux -= np.roll(f, 1, a)
        H += dt * flux / C
        # recover temperature
        Tm_new = np.where(
            H < al["cp"] * al["Ts"],
            H / al["cp"],
            np.where(
                H > al["cp"] * al["Tl"] + al["L"],
                (H - al["L"]) / al["cp"],
                al["Ts"] + (H - al["cp"] * al["Ts"]) / (al["cp"] + al["L"] / (al["Tl"] - al["Ts"])),
            ),
        )
        T_new = np.where(cav, Tm_new, H / cp)
        t += dt
        step += 1
        just = cav & np.isnan(t_sol) & (T_new <= al["Ts"])
        if just.any():
            g = np.sqrt(sum(((np.roll(T_new, -1, a) - np.roll(T_new, 1, a)) / (2 * dx)) ** 2 for a in range(3)))
            t_sol[just] = t
            grad_at[just] = g[just] / 1000.0  # K/mm
            rate_at[just] = np.maximum((T_prev[just] - T_new[just]) / dt, 1e-6)
        liquid = cav & (T_new > al["Ts"])
        if step % 20 == 0 and liquid.any():
            lab, n = ndimage.label(liquid)
            for i in range(1, n + 1):
                reg = lab == i
                if not (reg & fed).any() and not (reg & shrink_flag).any():
                    vol = float(reg.sum()) * dx**3
                    pockets.append(
                        {"time_s": t, "cells": int(reg.sum()), "volume_m3": vol, "shrinkage_m3": al["beta"] * vol}
                    )
                    shrink_flag |= reg
        T_prev, T = T, T_new
        if not liquid.any():
            break
    inner = (slice(pad, -pad),) * 3
    ny_field = grad_at / np.sqrt(rate_at)
    cav_in = cavity
    ts = t_sol[inner]
    nyc = ny_field[inner]
    risk = cav_in & (nyc < al["niyama_crit"])
    if feeder is not None:
        risk &= ~feeder
    hot = cav_in & (ts >= np.nanpercentile(ts[cav_in], 98))
    return {
        "fill_time_s": fill_time,
        "solidification_time_s": float(np.nanmax(ts[cav_in])),
        "t_sol": ts,
        "niyama": nyc,
        "porosity_risk_cells": int(risk.sum()),
        "porosity_risk_fraction": float(risk.sum() / cav_in.sum()),
        "hot_spot_cells": np.argwhere(hot),
        "isolated_pockets": pockets,
        "macro_shrinkage_m3": float(sum(p["shrinkage_m3"] for p in pockets)),
        "dt": dt,
        "steps": step,
    }


def plate_with_riser(nx=24, ny=16, nz=3, riser=(8, 8, 10), riser_at=(2, 4)):
    cav = np.zeros((nx, ny, nz + riser[2]), bool)
    cav[:, :, :nz] = True
    fd = np.zeros_like(cav)
    x0, y0 = riser_at
    cav[x0 : x0 + riser[0], y0 : y0 + riser[1], nz : nz + riser[2]] = True
    fd[x0 : x0 + riser[0], y0 : y0 + riser[1], nz : nz + riser[2]] = True
    return cav, fd


def verify() -> dict:
    out = {}
    al = ALLOYS["A356"]
    # 1) Chvorinov check: a thick slab (large in x, y; 30 mm thick) freezes in about B (V/A)^2 with V/A = half thickness
    dx = 0.005
    slab = np.ones((10, 10, 6), bool)
    r = simulate(slab, dx, "A356", T_pour=640.0, mould_cells=6, h_int=1e5, t_max=4000)
    B = chvorinov_B(al, SAND, 640.0)
    # periodic-like slab approximated by a finite block: compare with the block's own modulus V/A
    V = slab.sum() * dx**3
    A = 2 * (10 * 10 + 10 * 6 + 10 * 6) * dx**2
    out["sim_solid_time"] = r["solidification_time_s"]
    out["chvorinov_time"] = chvorinov_time(V, A, B)
    out["chvorinov_ratio"] = out["sim_solid_time"] / out["chvorinov_time"]
    # 2) plate with a riser: the riser should hold the last liquid and the plate far from it shows porosity risk
    cav, fd = plate_with_riser()
    plate_mod = (24 * 16 * 3) / (2 * 24 * 16 + 2 * (24 * 3 + 16 * 3))
    riser_mod = (8 * 8 * 10) / (8 * 8 + 4 * 8 * 10)
    out["modulus_ratio_traditional"] = riser_mod / plate_mod
    r2 = simulate(cav, 0.005, "A356", T_pour=700.0, feeder=fd, mould_cells=3, t_max=4000)
    hs = r2["hot_spot_cells"]
    out["hot_spot_in_riser_share"] = float(np.mean([fd[tuple(c)] for c in hs]))
    out["fill_time_s"] = r2["fill_time_s"]
    out["porosity_risk_fraction"] = r2["porosity_risk_fraction"]
    out["isolated_pockets"] = len(r2["isolated_pockets"])
    out["pass"] = 0.5 < out["chvorinov_ratio"] < 1.6 and out["hot_spot_in_riser_share"] > 0.5 and r2["fill_time_s"] > 0
    return out
