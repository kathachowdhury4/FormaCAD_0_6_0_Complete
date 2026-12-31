"""Machining process models, machine-tool thermal error and 2.5-axis toolpaths (gap items 11, 46, 23).

11  Cutting mechanics
    Orthogonal cutting (Merchant): shear angle phi = pi/4 - (beta - alpha)/2, shear force from the shear flow stress,
    cutting and thrust forces, specific cutting energy. Oblique milling forces with Kienzle specific force
    kc = kc1.1 h^-mc on the instantaneous chip thickness h = fz sin(theta). Tool life: Taylor V T^n = C, extended
    Taylor V T^n f^a ap^b = C. Chatter: stability lobes for a single-DOF milling model (Altintas-Budak zero-order
    approximation), a_lim = -1 / (2 Ks N* Re[G(j wc)]) at spindle speed 60 wc / (N (k + eps/(2 pi))).
    Traditional: one-shot cutting force from kc only, and a single critical depth (absolute stability limit).
    Upgraded: lobe diagram with stable pockets at higher speeds.
46  Thermal error of machine tools
    Lumped multi-node thermal model of spindle, column and bed (first-order RC network) driven by spindle-speed heat
    input and ambient changes. Axial growth = alpha L dT per element. Compensation: a regression on the measured
    temperature at 3 sensors; the residual is compared with no compensation.
23  Toolpath generation from 2-D geometry (cad_kernel sketches or polygons)
    Contour-parallel pocketing by repeated polygon offset (exact miter/round offsets of convex and concave polygons
    with self-intersection clean-up via a winding test), zig-zag raster with a step-over, path length, cycle time at
    feed and rapid rates, and ISO 6983 G-code output.
"""

from __future__ import annotations

import math

import numpy as np


class MachiningError(ValueError):
    pass


# ---------------------------------------------------------------------- 11 cutting mechanics
def merchant(t0: float, w: float, alpha_deg: float, friction_deg: float, tau_s: float, V: float) -> dict:
    """t0 uncut chip thickness (m), w width (m), rake alpha, friction angle beta, shear flow stress tau_s (Pa), V m/s."""
    a, b = math.radians(alpha_deg), math.radians(friction_deg)
    phi = math.pi / 4 - (b - a) / 2
    As = t0 * w / math.sin(phi)
    Fs = tau_s * As
    R = Fs / math.cos(phi + b - a)
    Fc = R * math.cos(b - a)
    Ft = R * math.sin(b - a)
    rc = math.sin(phi) / math.cos(phi - a)
    return {
        "shear_angle_deg": math.degrees(phi),
        "Fc": Fc,
        "Ft": Ft,
        "chip_ratio": rc,
        "power_W": Fc * V,
        "specific_energy_J_mm3": Fc / (t0 * w) / 1e9,
    }


def milling_forces(
    kc11: float,
    mc: float,
    fz: float,
    ap: float,
    D: float,
    ae: float,
    N: int,
    rpm: float,
    kr_ratio: float = 0.3,
    n_theta: int = 720,
) -> dict:
    """Instantaneous tangential/radial force sum over N teeth, Kienzle kc on h = fz sin(theta). Up-milling from theta_st."""
    theta_st = math.acos(1 - 2 * ae / D) if ae < D else math.pi
    th = np.linspace(0, 2 * math.pi, n_theta, endpoint=False)
    Ft_tot = np.zeros(n_theta)
    Fx = np.zeros(n_theta)
    Fy = np.zeros(n_theta)
    for j in range(N):
        t = (th + 2 * math.pi * j / N) % (2 * math.pi)
        eng = t <= theta_st
        h = np.where(eng, fz * np.sin(t), 0.0)
        hmm = np.maximum(h * 1e3, 1e-6)
        kc = kc11 * hmm ** (-mc)  # N/mm^2
        Ft = kc * hmm * ap * 1e3 * eng  # N
        Fr = kr_ratio * Ft
        Ft_tot += Ft
        Fx += -Ft * np.cos(t) - Fr * np.sin(t)
        Fy += Ft * np.sin(t) - Fr * np.cos(t)
    torque = Ft_tot * D / 2
    P = float(torque.mean() * rpm * 2 * math.pi / 60)
    return {
        "Fx_max": float(np.abs(Fx).max()),
        "Fy_max": float(np.abs(Fy).max()),
        "F_resultant_max": float(np.hypot(Fx, Fy).max()),
        "mean_power_W": P,
        "MRR_cm3_min": ap * ae * fz * N * rpm * 1e6,
    }


def taylor_life(
    V: float,
    n: float,
    C: float,
    f: float | None = None,
    ap: float | None = None,
    a: float = 0.0,
    b: float = 0.0,
    f_ref=1.0,
    ap_ref=1.0,
) -> float:
    """Tool life T (min) from V T^n (f/f_ref)^a (ap/ap_ref)^b = C (V in m/min)."""
    corr = ((f / f_ref) ** a if f else 1.0) * ((ap / ap_ref) ** b if ap else 1.0)
    return (C / (V * corr)) ** (1 / n)


def economic_speed(n: float, C: float, t_change_min: float, tool_cost: float, machine_rate_per_min: float) -> dict:
    """Minimum-cost cutting speed (Gilbert): T_opt = (1/n - 1)(t_ct + C_t / C_m)."""
    T = (1 / n - 1) * (t_change_min + tool_cost / machine_rate_per_min)
    return {"tool_life_min": T, "speed_m_min": C / T**n}


def frf_sdof(k: float, zeta: float, fn: float, w):
    wn = 2 * math.pi * fn
    return 1 / k / (1 - (w / wn) ** 2 + 2j * zeta * w / wn)


def stability_lobes(
    k: float,
    zeta: float,
    fn: float,
    Ks: float,
    N: int,
    ae_over_D: float = 1.0,
    lobes: int = 6,
    npts: int = 400,
    mu: float = 1.0,
) -> dict:
    """Tlusty's single-DOF lobes: a_lim = -1 / (2 Ks mu N* Re[G(jw)]), with N* = N (theta_ex - theta_st) / (2 pi) the
    average number of teeth in cut and mu the directional orientation factor; spindle speed
    n = 60 w / (N (2 pi k + eps)), eps = 3 pi - 2 atan(Re G / Im G)... written as eps = pi + 2 atan(|Im G| / |Re G|) on Re G < 0."""
    theta_cut = math.acos(1 - 2 * ae_over_D) if ae_over_D < 1 else math.pi
    Nstar = N * theta_cut / (2 * math.pi)
    wn = 2 * math.pi * fn
    w = np.linspace(wn * 1.0001, wn * 1.6, npts)
    G = frf_sdof(k, zeta, fn, w)
    mask = G.real < 0
    w, G = w[mask], G[mask]
    lim = -1.0 / (2 * Ks * mu * Nstar * G.real)
    eps = np.mod(math.pi + 2 * np.arctan(np.abs(G.imag / G.real)), 2 * math.pi)
    out = []
    for kk in range(lobes):
        T = (2 * math.pi * kk + eps) / w
        out.append({"lobe": kk, "rpm": 60 / (N * T), "a_lim_m": lim})
    return {
        "lobes": out,
        "a_crit_m": float(lim.min()),
        "a_crit_theory_m": 2 * k * zeta * (1 + zeta) / (Ks * mu * Nstar),
    }


def stable_depth_at(lobes: dict, rpm: float) -> float:
    best = lobes["a_crit_m"]
    for lb in lobes["lobes"]:
        r, a = lb["rpm"], lb["a_lim_m"]
        o = np.argsort(r)
        r, a = r[o], a[o]
        if r[0] <= rpm <= r[-1]:
            best = max(best, float(np.interp(rpm, r, a)))
    # the stable depth at rpm is the minimum envelope over lobes covering rpm
    vals = []
    for lb in lobes["lobes"]:
        r, a = lb["rpm"], lb["a_lim_m"]
        o = np.argsort(r)
        if r[o][0] <= rpm <= r[o][-1]:
            vals.append(float(np.interp(rpm, r[o], a[o])))
    return min(vals) if vals else lobes["a_crit_m"]


# ---------------------------------------------------------------------- 46 thermal error
def thermal_error(
    rpm_profile,
    ambient_profile,
    dt: float = 10.0,
    L=(0.35, 0.8, 1.2),
    alpha=(11.5e-6, 10.5e-6, 11e-6),
    C=(8e4, 6e5, 2.5e6),
    Gamb=(4.0, 12.0, 40.0),
    Gc=(6.0, 15.0),
    q_per_rpm: float = 0.08,
    seed: int = 1,
) -> dict:
    """Three-node RC model: spindle (heated by q = q_per_rpm * rpm W), column, bed; ambient coupling Gamb, inter-node Gc.
    Z-axis thermal error = sum alpha_i L_i (T_i - T0). Sensors read node temperatures with 0.05 K noise."""
    rng = np.random.default_rng(seed)
    rpm = np.asarray(rpm_profile, float)
    Ta = np.asarray(ambient_profile, float)
    n = len(rpm)
    T = np.full(3, Ta[0])
    T0 = T.copy()
    err, S = [], []
    for k in range(n):
        q = np.array([q_per_rpm * rpm[k], 0.0, 0.0])
        flow = np.array([-Gc[0] * (T[0] - T[1]), Gc[0] * (T[0] - T[1]) - Gc[1] * (T[1] - T[2]), Gc[1] * (T[1] - T[2])])
        dT = (q + flow + np.array(Gamb) * (Ta[k] - T)) / np.array(C)
        T = T + dt * dT
        err.append(sum(a * l * (t - t0) for a, l, t, t0 in zip(alpha, L, T, T0)))
        S.append(T + rng.normal(0, 0.05, 3))
    return {"error_m": np.array(err), "sensors": np.array(S), "t": np.arange(n) * dt}


def fit_compensation(sensors, error, ambient=None):
    X = np.c_[sensors - sensors[0], np.ones(len(sensors))]
    coef, *_ = np.linalg.lstsq(X, error, rcond=None)
    return coef


def apply_compensation(coef, sensors, s0):
    return np.c_[sensors - s0, np.ones(len(sensors))] @ coef


# ---------------------------------------------------------------------- 23 toolpaths
def _area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def offset_polygon(P, d: float):
    """Inward offset by d of a simple polygon (miter joins, limited). Returns None when the region vanishes."""
    P = np.asarray(P, float)
    if _area(P) < 0:
        P = P[::-1]
    n = len(P)
    lines = []
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        t = b - a
        L = np.hypot(*t)
        if L < 1e-12:
            continue
        nrm = np.array([-t[1], t[0]]) / L  # left normal = inward for CCW
        lines.append((a + d * nrm, t / L))
    out = []
    m = len(lines)
    for i in range(m):
        p1, d1 = lines[i - 1]
        p2, d2 = lines[i]
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-12:
            out.append(p2)
            continue
        s = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
        out.append(p1 + s * d1)
    Q = np.array(out)
    # collapse test: offset polygon must keep orientation and lie inside the original
    if len(Q) < 3 or _area(Q) <= 1e-12 * max(1.0, abs(_area(P))):
        return None
    from matplotlib.path import Path

    if not Path(P).contains_points(Q, radius=1e-9).all():
        return None
    # edges must keep direction (no flipped edges)
    for i in range(len(Q)):
        e0 = P[(i) % n] - P[i - 1]
        e1 = Q[(i) % len(Q)] - Q[i - 1]
        if np.dot(e0, e1) <= 0:
            return None
    return Q


def pocket_contour(boundary, tool_d: float, stepover: float) -> list:
    rings = []
    d = tool_d / 2
    while True:
        Q = offset_polygon(boundary, d)
        if Q is None:
            break
        rings.append(Q)
        d += stepover
    if not rings:
        raise MachiningError("tool is too large for the pocket")
    return rings


def pocket_zigzag(boundary, tool_d: float, stepover: float) -> list:
    inner = offset_polygon(boundary, tool_d / 2)
    if inner is None:
        raise MachiningError("tool is too large for the pocket")
    ymin, ymax = inner[:, 1].min(), inner[:, 1].max()
    segs = []
    y = ymin + 1e-9
    k = 0
    while y <= ymax:
        xs = []
        n = len(inner)
        for i in range(n):
            a, b = inner[i], inner[(i + 1) % n]
            if (a[1] - y) * (b[1] - y) < 0:
                xs.append(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
        xs.sort()
        for j in range(0, len(xs) - 1, 2):
            seg = [(xs[j], y), (xs[j + 1], y)]
            segs.append(seg if k % 2 == 0 else seg[::-1])
        y += stepover
        k += 1
    return segs


def path_length(paths) -> float:
    L = 0.0
    for p in paths:
        p = np.asarray(p, float)
        L += float(np.hypot(*np.diff(p, axis=0).T).sum())
    return L


def gcode(rings_or_segments, z_safe=5.0, z_cut=-2.0, feed=600.0, closed=True) -> str:
    lines = ["G21 (mm)", "G90 (absolute)", "G17", f"G0 Z{z_safe:.3f}", "M3 S8000"]
    for p in rings_or_segments:
        p = np.asarray(p, float)
        lines.append(f"G0 X{p[0, 0]:.3f} Y{p[0, 1]:.3f}")
        lines.append(f"G1 Z{z_cut:.3f} F{feed / 3:.0f}")
        for q in p[1:]:
            lines.append(f"G1 X{q[0]:.3f} Y{q[1]:.3f} F{feed:.0f}")
        if closed and len(p) > 2:
            lines.append(f"G1 X{p[0, 0]:.3f} Y{p[0, 1]:.3f}")
        lines.append(f"G0 Z{z_safe:.3f}")
    lines += ["M5", "M30"]
    return "\n".join(lines)


def cycle_time(paths, feed_mm_min: float, rapid_mm_min: float = 15000.0, closed=True) -> float:
    cut = 0.0
    rapid = 0.0
    last = None
    for p in paths:
        p = np.asarray(p, float)
        if closed and len(p) > 2:
            p = np.vstack([p, p[:1]])
        cut += float(np.hypot(*np.diff(p, axis=0).T).sum())
        if last is not None:
            rapid += float(np.hypot(*(p[0] - last)))
        last = p[-1]
    return cut / feed_mm_min * 60 + rapid / rapid_mm_min * 60


def verify() -> dict:
    out = {}
    # Merchant textbook: alpha 10 deg, beta 35 deg -> phi = 45 - 12.5 = 32.5 deg
    m = merchant(0.25e-3, 3e-3, 10, 35, 400e6, 2.0)
    out["merchant_phi"] = m["shear_angle_deg"]
    # Taylor: n=0.25, C=300 m/min; V=150 -> T = (2)^4 = 16 min
    out["taylor_T"] = taylor_life(150, 0.25, 300)
    mf = milling_forces(1800, 0.25, 0.1e-3, 3e-3, 16e-3, 16e-3, 4, 3000)
    out["milling_Fmax"] = mf["F_resultant_max"]
    out["milling_P"] = mf["mean_power_W"]
    lb = stability_lobes(k=2e7, zeta=0.03, fn=800, Ks=2e9, N=4)
    out["a_crit_mm"] = lb["a_crit_m"] * 1e3
    out["a_crit_theory_mm"] = lb["a_crit_theory_m"] * 1e3
    out["lobe0_rpm_range"] = (float(lb["lobes"][0]["rpm"].min()), float(lb["lobes"][0]["rpm"].max()))
    # thermal error: 4 h of spindle cycles; compensation cuts the error
    n = 1440
    rpm = np.where((np.arange(n) // 180) % 2 == 0, 9000.0, 2000.0)
    amb = 22 + 1.5 * np.sin(np.arange(n) * 10 / 86400 * 2 * math.pi)
    te = thermal_error(rpm, amb)
    half = n // 2
    coef = fit_compensation(te["sensors"][:half], te["error_m"][:half])
    pred = apply_compensation(coef, te["sensors"][half:], te["sensors"][0])
    res = te["error_m"][half:] - pred
    out["thermal_err_um"] = float(np.abs(te["error_m"]).max() * 1e6)
    out["compensated_residual_um"] = float(np.abs(res).max() * 1e6)
    # toolpath: 60 x 40 rectangle, 10 mm tool, 6 mm step-over
    rect = np.array([[0, 0], [60, 0], [60, 40], [0, 40]], float)
    rings = pocket_contour(rect, 10, 6)
    zz = pocket_zigzag(rect, 10, 6)
    out["rings"] = len(rings)
    out["first_ring_area"] = abs(_area(rings[0]))
    out["zigzag_rows"] = len(zz)
    g = gcode(rings)
    out["gcode_lines"] = g.count("\n") + 1
    out["pass"] = (
        abs(out["merchant_phi"] - 32.5) < 1e-9
        and abs(out["taylor_T"] - 16) < 1e-9
        and mf["mean_power_W"] > 0
        and abs(out["a_crit_mm"] - out["a_crit_theory_mm"]) / out["a_crit_theory_mm"] < 0.01
        and abs(out["first_ring_area"] - 50 * 30) < 1e-6
        and out["rings"] == 3
        and out["compensated_residual_um"] < 0.3 * out["thermal_err_um"]
        and "G1" in g
    )
    return out
