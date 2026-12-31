"""Electronics and data-centre engineering (closes G507, G508, G509, G511, G512, G513, G514, G515; G510 partial).

tline_fdtd / bounce_diagram     lossless transmission line step response (FDTD telegrapher vs lattice diagram)
pdn_impedance                   target impedance; VRM + bulk + MLCC decoupling network |Z(f)| and resonances
dm_radiated_emission            differential-mode loop emission estimate (small loop, far field, ground reflection)
cold_plate                      laminar developing-flow channel: Nusselt, fin efficiency, thermal resistance
ups_chain_availability          power chain availability (series / redundant N+1) from MTBF/MTTR
pue_forecast                    PUE regression on outdoor temperature and IT load
crac_failure_transient          room air + mass temperature rise after cooling loss (two-node RC), time to limit
derate_check                    component derating rules (voltage, power, junction temperature)
dcim_import                     rack inventory CSV -> heat-load map (partial: file import only)
"""

from __future__ import annotations

import csv
import io
import math

import numpy as np


def tline_fdtd(Z0, td, Rs, RL, Vs=1.0, n=400, t_end_td=8.0):
    L = Z0 * td
    C = td / Z0
    dz = 1.0 / n
    dt = 0.99 * dz * math.sqrt(L * C)
    V = np.zeros(n + 1)
    I = np.zeros(n)
    out = []
    t = 0.0
    while t < t_end_td * td:
        I -= dt / (L * dz) * (V[1:] - V[:-1])
        V[1:-1] -= dt / (C * dz) * (I[1:] - I[:-1])
        # source end: Vs - V0 = Rs * I_in ; load end: V_n = RL * I_out  (half-cell lumped capacitance)
        V[0] = ((C * dz / 2 / dt) * V[0] + (Vs / Rs) - I[0]) / (C * dz / 2 / dt + 1 / Rs)
        V[-1] = ((C * dz / 2 / dt) * V[-1] + I[-1]) / (C * dz / 2 / dt + (1 / RL if RL < 1e12 else 0.0))
        t += dt
        out.append((t, V[-1]))
    return np.array(out)


def bounce_diagram(Z0, td, Rs, RL, Vs, t):
    gs = (Rs - Z0) / (Rs + Z0)
    gl = (RL - Z0) / (RL + Z0) if RL < 1e12 else 1.0
    v1 = Vs * Z0 / (Z0 + Rs)
    V = 0.0
    k = 0
    while (2 * k + 1) * td <= t:
        V += v1 * (gs * gl) ** k * (1 + gl)
        k += 1
    return V


def pdn_impedance(f, R_vrm=1e-3, L_vrm=50e-9, bulk=(470e-6, 10e-3, 5e-9), mlcc=(10e-6, 2e-3, 0.5e-9), n_mlcc=20):
    w = 2 * math.pi * np.asarray(f)
    Zv = R_vrm + 1j * w * L_vrm
    zc = lambda C, esr, esl: esr + 1j * w * esl + 1 / (1j * w * C)
    Y = 1 / Zv + 1 / zc(*bulk) + n_mlcc / zc(*mlcc)
    return np.abs(1 / Y)


def target_impedance(V, ripple, I_step):
    return V * ripple / I_step


def dm_radiated_emission(f, area, I, r=3.0, ground_reflection=True):
    """Small loop far-field: |E| = 1.316e-14 f^2 A I / r (V/m); x2 with ground reflection."""
    E = 1.316e-14 * f * f * area * I / r * (2 if ground_reflection else 1)
    return 20 * math.log10(E / 1e-6)


def cold_plate(n_ch, w, h, L, Q_lpm, q_watts, k_f=0.6, rho=998.0, mu=1e-3, cp=4180.0, k_s=390.0, t_fin=0.5e-3):
    Dh = 2 * w * h / (w + h)
    A_ch = w * h
    V = Q_lpm / 60000 / (n_ch * A_ch)
    Re = rho * V * Dh / mu
    Pr = mu * cp / k_f
    Gz = Re * Pr * Dh / L
    Nu = 3.66 + 0.0668 * Gz / (1 + 0.04 * Gz ** (2 / 3))
    hconv = Nu * k_f / Dh
    m = math.sqrt(2 * hconv / (k_s * t_fin))
    eta = math.tanh(m * h) / (m * h)
    A_eff = n_ch * L * (w + 2 * eta * h)
    R_conv = 1 / (hconv * A_eff)
    dT_fluid = q_watts / (rho * Q_lpm / 60000 * cp)
    return {"Re": Re, "Nu": Nu, "h": hconv, "fin_eff": eta, "R_conv": R_conv, "dT_fluid": dT_fluid}


def availability(mtbf, mttr):
    return mtbf / (mtbf + mttr)


def ups_chain_availability(units, redundancy=None):
    """units: [(name, mtbf_h, mttr_h)] in series; redundancy: {name: (n_required, n_installed)}."""
    A = 1.0
    for name, mtbf, mttr in units:
        a = availability(mtbf, mttr)
        if redundancy and name in redundancy:
            k, n = redundancy[name]
            a = sum(math.comb(n, j) * a**j * (1 - a) ** (n - j) for j in range(k, n + 1))
        A *= a
    return A


def pue_forecast(T_out, it_kw, pue):
    X = np.c_[np.ones(len(T_out)), T_out, 1 / np.asarray(it_kw)]
    b = np.linalg.lstsq(X, pue, rcond=None)[0]
    return b, lambda T, it: b[0] + b[1] * T + b[2] / it


def crac_failure_transient(Q_it=200e3, C_air=2.5e6, C_mass=6e7, hA=4e4, T0=24.0, limit=35.0, dt=1.0, t_end=3600.0):
    Ta = Tm = T0
    t = 0.0
    hit = None
    hist = []
    while t < t_end:
        Ta += dt / C_air * (Q_it - hA * (Ta - Tm))
        Tm += dt / C_mass * hA * (Ta - Tm)
        t += dt
        hist.append(Ta)
        if hit is None and Ta >= limit:
            hit = t
    return hit, np.array(hist)


def crac_closed_form(Q, Ca, Cm, hA, T0, t):
    """Exact two-node solution: total heat (Ca+Cm) dTbar = Q dt; difference decays at rate hA (1/Ca + 1/Cm)."""
    lam = hA * (1 / Ca + 1 / Cm)
    Ctot = Ca + Cm
    Tbar = T0 + Q * t / Ctot  # capacity-weighted mean
    dss = Q * Cm / (hA * Ctot)
    diff = dss * (1 - np.exp(-lam * t))
    return Tbar + Cm / Ctot * diff


RULES = {"capacitor_voltage": 0.8, "resistor_power": 0.5, "semiconductor_tj_margin_C": 25.0, "connector_current": 0.75}


def derate_check(parts):
    out = []
    for p in parts:
        if p["type"] == "capacitor":
            ok = p["V_applied"] <= RULES["capacitor_voltage"] * p["V_rated"]
        elif p["type"] == "resistor":
            ok = p["P_applied"] <= RULES["resistor_power"] * p["P_rated"]
        elif p["type"] == "semiconductor":
            ok = p["Tj"] <= p["Tj_max"] - RULES["semiconductor_tj_margin_C"]
        else:
            ok = p["I_applied"] <= RULES["connector_current"] * p["I_rated"]
        out.append((p["ref"], ok))
    return out


def dcim_import(text):
    rows = list(csv.DictReader(io.StringIO(text)))
    load = {}
    for r in rows:
        load[(r["row"], int(r["rack"]))] = load.get((r["row"], int(r["rack"])), 0.0) + float(r["kw"])
    return load


def verify() -> dict:
    out = {}
    Z0, td = 50.0, 1e-9
    for Rs, RL in ((25.0, 1e15), (50.0, 100.0)):
        w = tline_fdtd(Z0, td, Rs, RL)
        ts = [2.5, 4.5, 6.5]
        sim = [float(np.interp(t * td, w[:, 0], w[:, 1])) for t in ts]
        ex = [bounce_diagram(Z0, td, Rs, RL, 1.0, t * td) for t in ts]
        out[f"tline_Rs{Rs}_RL{RL:.0e}"] = (np.round(sim, 4).tolist(), np.round(ex, 4).tolist())
    f = np.logspace(3, 9, 6000)
    Z = pdn_impedance(f)
    out["pdn"] = {"Zmin": float(Z.min()), "Z_target": target_impedance(1.0, 0.03, 10.0)}
    w0 = 1 / math.sqrt(0.5e-9 * 10e-6) / (2 * math.pi)
    out["mlcc_srf"] = (float(f[np.argmin(np.abs(f - w0))]), w0)
    e1, e2 = dm_radiated_emission(100e6, 1e-4, 0.01), dm_radiated_emission(200e6, 1e-4, 0.01)
    out["emc_doubling_db"] = e2 - e1
    cp = cold_plate(30, 0.5e-3, 3e-3, 0.06, 1.5, 400.0)
    out["cold_plate"] = cp
    a = availability(1e5, 8)
    A_single = ups_chain_availability([("ups", 1e5, 8), ("pdu", 5e5, 4)])
    A_red = ups_chain_availability([("ups", 1e5, 8), ("pdu", 5e5, 4)], {"ups": (1, 2)})
    out["ups"] = (A_single, A_red, (1 - (1 - a) ** 2) * availability(5e5, 4))
    rng = np.random.default_rng(0)
    T = rng.uniform(0, 35, 200)
    it = rng.uniform(300, 900, 200)
    pue = 1.15 + 0.006 * T + 40 / it + rng.normal(0, 0.005, 200)
    b, fpue = pue_forecast(T, it, pue)
    out["pue_coef"] = b.round(4).tolist()
    hit, hist = crac_failure_transient()
    tt = np.arange(1, len(hist) + 1) * 1.0
    cf = crac_closed_form(200e3, 2.5e6, 6e7, 4e4, 24.0, tt)
    out["crac"] = (hit, float(np.abs(hist - cf).max()))
    out["derate"] = derate_check(
        [
            {"ref": "C1", "type": "capacitor", "V_applied": 12, "V_rated": 16},
            {"ref": "R7", "type": "resistor", "P_applied": 0.3, "P_rated": 0.5},
            {"ref": "Q2", "type": "semiconductor", "Tj": 110, "Tj_max": 150},
        ]
    )
    dc = dcim_import("row,rack,device,kw\nA,1,srv1,0.5\nA,1,srv2,0.7\nB,4,sw,0.3\n")
    out["dcim"] = {f"{k[0]}{k[1]}": v for k, v in dc.items()}
    ok_t = all(np.allclose(v[0], v[1], atol=0.02) for k, v in out.items() if k.startswith("tline"))
    out["pass"] = bool(
        ok_t
        and abs(out["mlcc_srf"][0] / w0 - 1) < 0.01
        and abs(out["emc_doubling_db"] - 20 * math.log10(4)) < 1e-9
        and cp["Re"] < 2300
        and 0 < cp["fin_eff"] < 1
        and abs(A_red - out["ups"][2]) < 1e-15
        and A_red > A_single
        and np.allclose(b, [1.15, 0.006, 40], rtol=0.05)
        and out["crac"][1] < 0.05
        and [x[1] for x in out["derate"]] == [True, False, True]
        and abs(dc[("A", 1)] - 1.2) < 1e-12
    )
    return out
