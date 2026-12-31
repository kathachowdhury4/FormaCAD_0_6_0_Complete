"""Casting process design and solidification: feeding, gating, cooling, microstructure, properties and cost.

riser_design       modulus method (Chvorinov), riser modulus >= 1.2 casting modulus, cylindrical riser H/D, volume
                   feeding check with shrinkage, neck design
gating             choke area by Bernoulli (sprue height, pour time, discharge coefficient), gating ratios
                   (pressurised / unpressurised), sprue taper, runner and ingate areas, gate velocity check
                   (critical ~0.5 m/s for Al)
pouring_time       empirical pour-time rules by mass and section (grey iron, steel, aluminium)
feeding_distance   end-effect and riser-effect feeding distances for steel plates and bars (thickness based)
cooling_curve      lumped / Newtonian cooling with latent heat release over the freezing range (thermal-arrest
                   curve), liquidus / solidus detection, local solidification time
mould_types        sand, permanent mould, die, investment: interface heat-transfer coefficient, Chvorinov constant,
                   achievable tolerance / finish
yield_             casting yield (casting mass / poured mass)
sdas               secondary dendrite arm spacing from local solidification time (lambda2 = a t^n)
properties_from_sdas  UTS and elongation from SDAS (A356-type correlations)
chill_effect       chill effect on local modulus and solidification time (heat-capacity / diffusivity ratio)
insulation_effect  exothermic / insulating sleeve modulus extension factor
optimise_riser     minimum riser volume satisfying modulus and volume-feeding constraints (SLSQP)
casting_cost       cost via the DFMA casting model
solidify_1d        1-D enthalpy solidification across a plate in a sand mould (numerical hot-spot reference)
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize

MOULDS = {
    "sand": {"h": 600.0, "B": 2.0, "tol_mm": 0.8, "Ra_um": 12.5, "b_mould": 1500.0},
    "permanent": {"h": 2500.0, "B": 0.5, "tol_mm": 0.4, "Ra_um": 3.2, "b_mould": 15000.0},
    "die": {"h": 8000.0, "B": 0.1, "tol_mm": 0.1, "Ra_um": 1.6, "b_mould": 25000.0},
    "investment": {"h": 800.0, "B": 1.5, "tol_mm": 0.15, "Ra_um": 1.6, "b_mould": 1200.0},
}
SHRINK = {"steel": 0.03, "al": 0.06, "grey_iron": 0.0, "ductile_iron": 0.02, "bronze": 0.05}


def modulus(volume, area):
    return volume / area


def chvorinov(M, B=2.0, n=2.0):
    """Solidification time (min) t = B M^n, M in cm."""
    return B * M**n


def riser_design(V_cast_cm3, A_cast_cm2, alloy="steel", HD=1.5, factor=1.2) -> dict:
    Mc = modulus(V_cast_cm3, A_cast_cm2)
    Mr = factor * Mc
    # cylinder, top open-to-air counted as cooling surface, bottom in contact (not cooling): M = D H / (2 H + D/2 ... )
    # M = V / A with V = pi D^2 H / 4, A = pi D H + pi D^2 / 4 (top only)
    D = Mr * (4 * HD + 1) / HD  # from M = D H / (4 H + D) with H = HD D
    H = HD * D
    Vr = math.pi * D * D * H / 4
    beta = SHRINK[alloy]
    eff = 0.14 if alloy == "steel" else 0.2  # usable feed metal fraction of a plain riser
    feed_ok = eff * Vr >= beta * (V_cast_cm3 + Vr)
    neck = {"D_neck": 0.6 * D, "M_neck": 1.1 * Mc}
    return {
        "M_casting": Mc,
        "M_riser": Mr,
        "D": D,
        "H": H,
        "V_riser": Vr,
        "volume_feeding_ok": feed_ok,
        "neck": neck,
        "t_cast_min": chvorinov(Mc),
        "t_riser_min": chvorinov(Mr),
    }


def gating(mass_kg, rho=7000.0, h_sprue=0.25, pour_s=None, Cd=0.8, ratio=(1, 2, 2), alloy="grey_iron") -> dict:
    t = pour_s or pouring_time(mass_kg, alloy)
    Q = mass_kg / rho / t
    v = Cd * math.sqrt(2 * 9.81 * h_sprue)
    A_choke = Q / v
    A_sprue_base = A_choke * ratio[0]
    A_runner = A_choke * ratio[1]
    A_gate = A_choke * ratio[2]
    A_top = A_sprue_base * math.sqrt(h_sprue / 0.05)  # taper: continuity with 50 mm head in the basin
    v_gate = Q / A_gate
    crit = 0.5 if alloy == "al" else 1.0
    return {
        "pour_time_s": t,
        "flow_m3s": Q,
        "choke_mm2": A_choke * 1e6,
        "sprue_top_mm2": A_top * 1e6,
        "runner_mm2": A_runner * 1e6,
        "gate_mm2": A_gate * 1e6,
        "gate_velocity": v_gate,
        "gate_velocity_ok": v_gate <= crit,
        "pressurised": ratio[2] < ratio[0],
    }


def pouring_time(mass_kg, alloy="grey_iron", section_mm=20.0):
    if alloy == "grey_iron":
        return (1.41 + section_mm / 14.59) * math.sqrt(mass_kg)
    if alloy == "steel":
        return (2.4335 - 0.3953 * math.log10(mass_kg)) * math.sqrt(mass_kg)
    return 0.6 * math.sqrt(mass_kg) + 2.0  # light alloys: fast, bottom-gated


def feeding_distance(T_mm, shape="plate") -> dict:
    """Steel feeding distances (Bishop-Pellini type): plate end effect 2.5T, riser effect 2T (total 4.5T);
    bar end 2.5T? (here sqrt form for bars: 6 sqrt(T) riser effect)."""
    if shape == "plate":
        return {
            "end_effect": 2.5 * T_mm,
            "riser_effect": 2.0 * T_mm,
            "total": 4.5 * T_mm,
            "max_riser_spacing": 4.0 * T_mm,
        }
    return {
        "end_effect": 2.5 * T_mm,
        "riser_effect": 6.0 * math.sqrt(T_mm),
        "total": 2.5 * T_mm + 6.0 * math.sqrt(T_mm),
        "max_riser_spacing": 12 * math.sqrt(T_mm),
    }


def cooling_curve(
    M_m=0.01,
    mould="sand",
    T_pour=720.0,
    TL=615.0,
    TS=555.0,
    T0=25.0,
    rho=2400.0,
    cp=1100.0,
    L=3.9e5,
    dt=0.05,
    tmax=3000.0,
) -> dict:
    """Lumped casting (volume/area = M) losing heat by h(T - T0); latent heat released linearly between TL and TS
    (equivalent specific heat). Returns the curve, arrest plateau and local solidification time."""
    h = MOULDS[mould]["h"]
    t, T, ts, out = 0.0, T_pour, {}, []
    while t < tmax and T > T0 + 50:
        ceq = cp + (L / (TL - TS) if TS < T <= TL else 0.0)
        T -= h * (T - T0) / (rho * ceq * M_m) * dt
        if "liquidus" not in ts and T <= TL:
            ts["liquidus"] = t
        if "solidus" not in ts and T <= TS:
            ts["solidus"] = t
        out.append((t, T))
        t += dt
    arr = np.array(out)
    return {
        "t": arr[:, 0],
        "T": arr[:, 1],
        "t_liquidus": ts.get("liquidus"),
        "t_solidus": ts.get("solidus"),
        "local_solidification_time": (ts.get("solidus", np.nan) - ts.get("liquidus", np.nan)),
    }


def mould_types():
    return MOULDS


def yield_(casting_kg, risers_kg, gating_kg):
    return casting_kg / (casting_kg + risers_kg + gating_kg)


def sdas(t_local_s, a=10.0, n=1 / 3):
    """lambda2 (um) = a t^n (A356: a ~ 10, n ~ 1/3)."""
    return a * t_local_s**n


def properties_from_sdas(l2_um) -> dict:
    """A356-T6 type: UTS = 345 - 1.5 lambda2 (MPa), elongation = 18 - 0.25 lambda2 (%)."""
    return {"UTS": max(345 - 1.5 * l2_um, 120.0), "elongation": max(18 - 0.25 * l2_um, 0.5)}


def chill_effect(M_cm, b_chill=37000.0, b_sand=1500.0, contact_fraction=0.3):
    """Effective solidification time with a fraction of the surface chilled: heat extraction scales with the mould
    heat diffusivity b = sqrt(k rho c); time scales with (sum of b A)^-2."""
    eff = (1 - contact_fraction) + contact_fraction * b_chill / b_sand
    return {"t_ratio": 1 / eff**2, "M_effective": M_cm / eff}


def insulation_effect(M_riser, sleeve="insulating"):
    return M_riser * {"none": 1.0, "insulating": 1.3, "exothermic": 1.45}[sleeve]


def optimise_riser(V_cast_cm3, A_cast_cm2, alloy="steel", sleeve="none") -> dict:
    Mc = V_cast_cm3 / A_cast_cm2
    beta = SHRINK[alloy]
    eff = {"none": 0.14, "insulating": 0.33, "exothermic": 0.4}[sleeve]
    mfac = {"none": 1.0, "insulating": 1.3, "exothermic": 1.45}[sleeve]

    def vol(x):
        D, H = x
        return math.pi * D * D * H / 4

    def mod(x):
        D, H = x
        return mfac * (math.pi * D * D * H / 4) / (math.pi * D * H + math.pi * D * D / 4)

    cons = [
        {"type": "ineq", "fun": lambda x: mod(x) - 1.2 * Mc},
        {"type": "ineq", "fun": lambda x: eff * vol(x) - beta * (V_cast_cm3 + vol(x))},
        {"type": "ineq", "fun": lambda x: 2.0 * x[0] - x[1]},
        {"type": "ineq", "fun": lambda x: x[1] - 0.5 * x[0]},
    ]
    r = optimize.minimize(vol, [10 * Mc, 15 * Mc], constraints=cons, bounds=[(0.5, 500), (0.5, 500)], method="SLSQP")
    return {
        "D": r.x[0],
        "H": r.x[1],
        "V_riser": vol(r.x),
        "M_riser": mod(r.x),
        "M_casting": Mc,
        "success": bool(r.success),
    }


def casting_cost(mass_kg, process="sand", volume=5000, region="India"):
    from kernels.engineering.manufacturing.dfma_ext import cost_casting

    return cost_casting(mass_kg, process, volume, region=region)


def solidify_1d(
    thickness_m=0.03,
    mould="sand",
    T_pour=1600.0,
    Tm=1500.0,
    dT=40.0,
    k=30.0,
    rho=7000.0,
    cp=700.0,
    L=2.7e5,
    k_m=0.6,
    rho_m=1500.0,
    cp_m=1100.0,
    nx=30,
    nm=40,
    mould_depth=0.08,
) -> dict:
    """1-D enthalpy method: half plate (symmetry at x=0) + sand mould. Returns the solidification time of the
    centreline (numerical reference for Chvorinov)."""
    xc = np.linspace(0, thickness_m / 2, nx)
    xm = np.linspace(0, mould_depth, nm)
    dxc, dxm = xc[1] - xc[0], xm[1] - xm[0]
    Tc = np.full(nx, T_pour)
    Tmld = np.full(nm, 25.0)

    def H_of_T(T):
        return rho * (cp * T + L * np.clip((T - (Tm - dT)) / dT, 0, 1))

    def T_of_H(H):
        Ts, Tl = Tm - dT, Tm
        Hs, Hl = rho * cp * Ts, rho * (cp * Tl + L)
        return np.where(H < Hs, H / (rho * cp), np.where(H > Hl, (H / rho - L) / cp, Ts + (H - Hs) / (Hl - Hs) * dT))

    Hc = H_of_T(Tc)
    am = k_m / (rho_m * cp_m)
    dt = 0.4 * min(dxc**2 * rho * cp / k, dxm**2 / am)
    t = 0.0
    while Tc[0] > Tm - dT and t < 1e5:
        # interface temperature by flux continuity
        Ti = (k / dxc * Tc[-1] + k_m / dxm * Tmld[1]) / (k / dxc + k_m / dxm)
        Text = np.r_[Tc[1], Tc, Ti]  # symmetry ghost at x=0
        flux = k * (Text[2:] - 2 * Text[1:-1] + Text[:-2]) / dxc**2
        flux[-1] = k * (Ti - 2 * Tc[-1] + Tc[-2]) / dxc**2
        Hc += dt * flux
        Tc = T_of_H(Hc)
        Tmld[0] = Ti
        Tmld[1:-1] += am * dt / dxm**2 * (Tmld[2:] - 2 * Tmld[1:-1] + Tmld[:-2])
        t += dt
    return {"t_solid_s": t, "modulus_cm": thickness_m / 2 * 100}


def verify() -> dict:
    out = {}
    rd = riser_design(24 * 16 * 3, 2 * (24 * 16 + 24 * 3 + 16 * 3))
    out["riser_mod_ratio"] = rd["M_riser"] / rd["M_casting"]
    D, H = rd["D"], rd["H"]
    out["riser_mod_check"] = (math.pi * D * D * H / 4) / (math.pi * D * H + math.pi * D * D / 4) / rd["M_riser"]
    g = gating(50, h_sprue=0.25, alloy="grey_iron")
    out["choke_mm2"] = g["choke_mm2"]
    out["pour_grey"] = pouring_time(50, "grey_iron", 20)
    cc = cooling_curve()
    out["lst"] = cc["local_solidification_time"]
    l2 = sdas(cc["local_solidification_time"])
    out["sdas"] = l2
    out["props"] = properties_from_sdas(l2)
    ch = chill_effect(1.0)
    out["chill_ratio"] = ch["t_ratio"]
    op = optimise_riser(1152, 1056, "steel")
    op_s = optimise_riser(1152, 1056, "steel", "exothermic")
    out["riser_vol"] = op["V_riser"]
    out["riser_vol_sleeved"] = op_s["V_riser"]
    s1 = solidify_1d(0.02)
    s2 = solidify_1d(0.04)
    out["chvorinov_exponent"] = math.log(s2["t_solid_s"] / s1["t_solid_s"]) / math.log(2)
    out["yield"] = yield_(10, 4, 1.5)
    out["fd"] = feeding_distance(25)["total"]
    out["pass"] = (
        abs(out["riser_mod_ratio"] - 1.2) < 1e-12
        and abs(out["riser_mod_check"] - 1) < 1e-9
        and 100 < out["choke_mm2"] < 2000
        and out["lst"] > 0
        and out["props"]["UTS"] < 345
        and out["chill_ratio"] < 0.2
        and op["success"]
        and op_s["V_riser"] < op["V_riser"]
        and 1.6 < out["chvorinov_exponent"] < 2.2
        and abs(out["yield"] - 10 / 15.5) < 1e-12
        and out["fd"] == 112.5
    )
    return out


# ---------------------------------------------------------------- model upgrades (casting)
def _plate_time(c, method):
    T = c["T"]
    if method == "chvorinov_const":  # single textbook constant B = 2 min/cm^2
        return 60 * chvorinov(T / 2 * 100, 2.0)
    if method == "chvorinov_cal":  # Chvorinov with B from the mould and metal thermal properties
        k_m, rho_m, cp_m = 0.6, 1500.0, 1100.0
        rho, L, cp = 7000.0, 2.7e5, 700.0
        dTs = 1500.0 - 25.0
        dTp = 100.0
        B = (math.pi / 4) * (rho * (L + cp * dTp) / (dTs)) ** 2 / (k_m * rho_m * cp_m)
        return B * (T / 2) ** 2
    return solidify_1d(T)["t_solid_s"]


def _register_upgrades():
    from kernels.engineering.civil.upgrades import Upgrade, register

    cases = [{"T": t} for t in (0.01, 0.02, 0.03, 0.05, 0.08)]
    register(
        Upgrade(
            "CAST-U1",
            "Casting simulation",
            "solidification time of a steel plate in a sand mould",
            lambda c: _plate_time(c, "chvorinov_const"),
            lambda c: _plate_time(c, "chvorinov_cal"),
            lambda c: _plate_time(c, "fd"),
            cases,
            "s",
            "Chvorinov with a handbook constant",
            "Chvorinov constant derived from mould diffusivity, latent heat and superheat",
            "The mould constant depends on the sand's heat diffusivity and the metal's latent heat and superheat; deriving it "
            "removes the handbook bias. Reference: 1-D enthalpy solidification with conduction into the mould.",
        )
    )
    gc = [{"mass": m, "h": h, "alloy": a} for m in (20.0, 80.0) for h in (0.15, 0.3) for a in ("grey_iron", "steel")]

    def ref_choke(c):  # reference: unsteady sprue draining with friction factor integrated over the pour (numerical)
        t = pouring_time(c["mass"], c["alloy"])
        V = c["mass"] / 7000.0
        # basin head falls as the mould fills bottom-up: effective head h_eff = h - h_cast * fill fraction (h_cast = 0.1 m)
        f = np.linspace(0, 1, 2001)
        v = 0.8 * np.sqrt(2 * 9.81 * np.maximum(c["h"] - 0.1 * f, 1e-4))
        return V / t / np.mean(v) * 1e6

    register(
        Upgrade(
            "CAST-U2",
            "Casting simulation",
            "choke area for a bottom-gated mould",
            lambda c: gating(c["mass"], h_sprue=c["h"], alloy=c["alloy"])["choke_mm2"],
            lambda c: gating(c["mass"], h_sprue=c["h"] - 0.1 / 2, alloy=c["alloy"])["choke_mm2"],
            ref_choke,
            gc,
            "mm^2",
            "constant sprue head",
            "effective head for bottom gating (h - c/2 rule)",
            "With bottom gating the head falls as metal rises in the mould; the effective-head rule corrects the choke size. "
            "Reference: flow integrated over the fill with the falling head.",
        )
    )


_register_upgrades()
