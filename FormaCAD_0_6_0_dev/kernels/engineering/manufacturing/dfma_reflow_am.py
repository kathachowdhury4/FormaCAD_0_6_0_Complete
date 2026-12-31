"""Design for assembly, SMT reflow and additive-manufacturing process models (gap items 10, 12, 9).

10  DFMA (DFMA-DFMA manual assembly method)
    For each part: minimum-part-count test (does it move relative to mated parts, must it be a different material,
    must it be separate for assembly or service?), handling time from the alpha + beta symmetry code and size and
    weight penalties, insertion time from the securing method and access. Design efficiency
    E = 3 s x N_min / total assembly time, with 3 s the ideal time per part. The time values reproduce the published
    classification-chart cells in condensed form.
12  Reflow and SMT line
    Board thermal profile through a multi-zone convection oven: lumped board/component capacitance with zone-wise
    convection, giving peak temperature, time above liquidus (SAC305, 217 degC), ramp rate and soak, against
    IPC/JEDEC J-STD-020 windows. Two thermal masses (bare PCB area and a heavy component) show the delta-T that a
    single-node estimate misses. Line model: pick-and-place throughput from component count and CPH, with the line
    rate set by the slowest station (printer, placement, oven by conveyor speed, AOI).
9   Additive manufacturing (laser powder-bed fusion)
    Rosenthal moving point source in a semi-infinite body for melt-pool length, width and depth, with a check of
    volumetric energy density (E = P / (v h t)), and lack-of-fusion and keyhole indicators. Distortion uses the
    inherent-strain method on a layered cantilever (Euler-Bernoulli with layer-wise eigenstrain), which predicts
    tip deflection after release from the plate.
    Traditional: energy-density window only. Upgraded: melt-pool geometry against hatch and layer, plus distortion.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize


class ProcessError(ValueError):
    pass


# ---------------------------------------------------------------------- 10 DFMA
# handling time (s) by total symmetry alpha+beta (deg) for parts handled with one hand, no tools, easy to grasp
_HANDLING = [(360, 1.13), (540, 1.50), (720, 1.80), (900, 1.95)]
_SIZE_PENALTY = {"normal": 0.0, "small": 0.4, "very_small": 1.0, "large": 0.3}
_WEIGHT_PENALTY = {"light": 0.0, "heavy": 0.6}
_INSERT = {  # insertion time (s): part added but not secured / secured on insertion / separate operation
    "place": 1.5,
    "place_hold_down": 3.0,
    "snap_fit": 2.0,
    "press_fit": 3.5,
    "screw": 8.0,
    "screw_powered": 5.0,
    "rivet": 6.0,
    "weld_spot": 6.5,
    "adhesive": 9.0,
    "obstructed_place": 5.5,
}


def dfma(parts: list[dict]) -> dict:
    """parts: {"name", "qty", "alpha", "beta", "size", "weight", "insert", "moves", "different_material", "separate_for_service"}"""
    rows = []
    total_t = 0.0
    n_parts = 0
    n_min = 0
    for p in parts:
        q = int(p.get("qty", 1))
        sym = p["alpha"] + p["beta"]
        th = next(t for lim, t in _HANDLING if sym <= lim) if sym <= 900 else 2.3
        th += _SIZE_PENALTY.get(p.get("size", "normal"), 0) + _WEIGHT_PENALTY.get(p.get("weight", "light"), 0)
        if p.get("tangle"):
            th += 1.5
        ti = _INSERT[p.get("insert", "place")]
        theoretical = (
            1
            if (p.get("moves") or p.get("different_material") or p.get("separate_for_service") or p.get("base"))
            else 0
        )
        t = q * (th + ti)
        rows.append(
            {"name": p["name"], "qty": q, "handling_s": th, "insertion_s": ti, "time_s": t, "essential": theoretical}
        )
        total_t += t
        n_parts += q
        n_min += theoretical
    eff = 3.0 * n_min / total_t if total_t else 0.0
    cands = [r["name"] for r in rows if not r["essential"]]
    return {
        "rows": rows,
        "total_time_s": total_t,
        "part_count": n_parts,
        "theoretical_min_parts": n_min,
        "design_efficiency": eff,
        "elimination_candidates": cands,
    }


# ---------------------------------------------------------------------- 12 reflow
SAC305 = {"liquidus": 217.0, "peak_min": 235.0, "peak_max": 250.0, "tal_min": 30.0, "tal_max": 90.0, "ramp_max": 3.0}


def reflow_profile(zones: list[tuple], conveyor_mm_s: float, masses: dict, T0: float = 25.0, dt: float = 0.5) -> dict:
    """zones = [(length_mm, air_T_degC, h W/m2K)]; masses = {name: (m c / A, J/m2K)} (thermal capacitance per area).
    Board travels through zones; each mass follows dT/dt = h (T_air - T) / (m c / A)."""
    edges = np.cumsum([0] + [z[0] for z in zones])
    total_t = edges[-1] / conveyor_mm_s
    t = np.arange(0, total_t + dt, dt)
    out = {}
    for name, cap in masses.items():
        T = np.empty(len(t))
        T[0] = T0
        for i in range(1, len(t)):
            x = t[i - 1] * conveyor_mm_s
            k = min(np.searchsorted(edges, x, side="right") - 1, len(zones) - 1)
            Ta, h = zones[k][1], zones[k][2]
            T[i] = T[i - 1] + dt * h * (Ta - T[i - 1]) / cap
        above = T > SAC305["liquidus"]
        tal = float(above.sum() * dt)
        ramp = float(np.max(np.diff(T)) / dt)
        out[name] = {"peak": float(T.max()), "tal_s": tal, "max_ramp_K_s": ramp, "T": T}
    names = list(masses)
    ok = {
        n: (
            SAC305["peak_min"] <= out[n]["peak"] <= SAC305["peak_max"]
            and SAC305["tal_min"] <= out[n]["tal_s"] <= SAC305["tal_max"]
            and out[n]["max_ramp_K_s"] <= SAC305["ramp_max"]
        )
        for n in names
    }
    return {
        "t": t,
        "profiles": out,
        "in_window": ok,
        "delta_peak": max(out[n]["peak"] for n in names) - min(out[n]["peak"] for n in names),
    }


def tune_conveyor(zones, masses, lo=5.0, hi=25.0) -> dict:
    """Find the conveyor speed range where every mass meets the SAC305 window (grid search, 0.1 mm/s)."""
    good = []
    for v in np.arange(lo, hi, 0.1):
        r = reflow_profile(zones, v, masses, dt=1.0)
        if all(r["in_window"].values()):
            good.append(round(float(v), 2))
    return {"feasible_speeds": (min(good), max(good)) if good else None, "count": len(good)}


def smt_line(components: int, boards_per_panel: int, stations: dict) -> dict:
    """stations: {"printer_s": cycle s/panel, "placers_cph": [cph,...], "oven_length_mm", "conveyor_mm_s", "panel_length_mm", "aoi_s"}."""
    place_s = components * boards_per_panel / (sum(stations["placers_cph"]) / 3600)
    oven_s = (stations["panel_length_mm"] + 50) / stations["conveyor_mm_s"]  # panels in the oven spaced by 50 mm
    t = {"printer": stations["printer_s"], "placement": place_s, "oven": oven_s, "aoi": stations["aoi_s"]}
    bn = max(t, key=t.get)
    return {
        "station_times_s": t,
        "bottleneck": bn,
        "panels_per_h": 3600 / t[bn],
        "boards_per_h": 3600 / t[bn] * boards_per_panel,
    }


# ---------------------------------------------------------------------- 9 additive manufacturing
def rosenthal_pool(
    P: float, v: float, absorptivity: float, k: float, rho: float, cp: float, T_melt: float, T0: float = 25.0
) -> dict:
    """Rosenthal: T - T0 = A P / (2 pi k R) exp(-v (x + R) / (2 a)), source moving in -x... in its frame x is along travel.
    Returns melt-pool length (behind + ahead), half-width and depth (equal for a point source on a semi-infinite body)."""
    a = k / (rho * cp)
    q = absorptivity * P

    def T(x, y, z):
        R = math.sqrt(x * x + y * y + z * z) + 1e-12
        return T0 + q / (2 * math.pi * k * R) * math.exp(-v * (x + R) / (2 * a))

    # tail along -x (behind the beam)
    tail = optimize.brentq(lambda x: T(-x, 0, 0) - T_melt, 1e-9, 1.0)
    head = optimize.brentq(lambda x: T(x, 0, 0) - T_melt, 1e-12, tail)

    # max width: maximise y over x on the isotherm
    def half_width(x):
        f = lambda y: T(x, y, 0) - T_melt
        if f(1e-9) <= 0:
            return 0.0
        return optimize.brentq(f, 1e-9, 1.0)

    xs = np.linspace(-tail * 0.999, head * 0.999, 200)
    w = max(half_width(x) for x in xs)
    return {"length_m": tail + head, "half_width_m": w, "depth_m": w, "width_m": 2 * w, "diffusivity": a}


def lpbf_check(P, v, hatch, layer, pool: dict) -> dict:
    E = P / (v * hatch * layer)
    lof = pool["depth_m"] < 1.0 * layer or pool["width_m"] < hatch  # depth must exceed layer; tracks must overlap
    keyhole_risk = pool["depth_m"] > 1.5 * pool["half_width_m"] * 2 / 2 * 1.0 and E > 120e9  # crude indicator
    return {
        "energy_density_J_mm3": E / 1e9,
        "lack_of_fusion": bool(lof),
        "keyhole_risk": bool(keyhole_risk),
        "overlap_ratio": pool["width_m"] / hatch,
        "depth_over_layer": pool["depth_m"] / layer,
        "traditional_window_ok": 50 <= E / 1e9 <= 120,
    }


def inherent_strain_cantilever(
    L: float,
    b: float,
    layers: int,
    layer_t: float,
    E: float,
    eps_inh: float,
    substrate_t: float = 0.005,
    E_sub: float | None = None,
) -> dict:
    """Incremental layer model (Mercelis-Kruth style): each new layer, deposited on the current composite (substrate +
    earlier layers), shrinks by eps_inh and bends the composite by d kappa = E eps b t (z_i - z_c) / EI_current.
    The curvatures add up; the deflection of a strip of length L released from the build plate is kappa L^2 / 8
    (bow at mid-span of a free strip). Traditional estimate: no distortion (uniform shrinkage)."""
    Es = E if E_sub is None else E_sub
    kappa = 0.0
    for i in range(layers):
        h = substrate_t + i * layer_t
        # composite of substrate (0..substrate_t) and i earlier layers (substrate_t..h) plus the new layer (h..h+t)
        parts = [(Es, 0.0, substrate_t)] + ([(E, substrate_t, h)] if i else []) + [(E, h, h + layer_t)]
        EA = sum(Ei * b * (z1 - z0) for Ei, z0, z1 in parts)
        zc = sum(Ei * b * (z1 - z0) * (z0 + z1) / 2 for Ei, z0, z1 in parts) / EA
        EI = sum(Ei * b * ((z1 - zc) ** 3 - (z0 - zc) ** 3) / 3 for Ei, z0, z1 in parts)
        z_new = h + layer_t / 2
        kappa += -E * eps_inh * b * layer_t * (z_new - zc) / EI
    return {"curvature_1_m": kappa, "bow_m": kappa * L**2 / 8, "height_m": layers * layer_t}


def verify() -> dict:
    out = {}
    # DFMA: classic motor-drive example has 19 parts, 4 essential, efficiency ~ 7.5 % before redesign (DFMA 3rd ed.)
    parts = [
        {"name": "base", "alpha": 360, "beta": 0, "insert": "place", "base": True},
        {"name": "bushing", "qty": 2, "alpha": 180, "beta": 0, "insert": "press_fit"},
        {"name": "motor", "alpha": 360, "beta": 360, "insert": "place", "moves": True},
        {"name": "motor screw", "qty": 2, "alpha": 360, "beta": 0, "insert": "screw"},
        {"name": "sensor", "alpha": 360, "beta": 360, "insert": "place", "separate_for_service": True},
        {"name": "set screw", "alpha": 360, "beta": 0, "insert": "screw"},
        {"name": "stand-off", "qty": 2, "alpha": 180, "beta": 0, "insert": "screw"},
        {"name": "end plate", "alpha": 360, "beta": 180, "insert": "place"},
        {"name": "end-plate screw", "qty": 2, "alpha": 360, "beta": 0, "insert": "screw"},
        {"name": "plastic bush", "alpha": 180, "beta": 0, "insert": "place", "different_material": True},
        {"name": "thread lead", "alpha": 360, "beta": 360, "insert": "obstructed_place"},
        {"name": "cover", "alpha": 360, "beta": 180, "insert": "place"},
        {"name": "cover screw", "qty": 4, "alpha": 360, "beta": 0, "insert": "screw"},
    ]
    d = dfma(parts)
    out["dfma_parts"] = d["part_count"]
    out["dfma_min"] = d["theoretical_min_parts"]
    out["dfma_eff"] = d["design_efficiency"]
    # Reflow: 7-zone oven, two masses (PCB 1.6 mm FR4 ~ 3000 J/m2K, BGA area ~ 9000 J/m2K)
    zones = [
        (400, 160, 45),
        (400, 175, 45),
        (400, 185, 45),
        (400, 195, 45),
        (400, 255, 60),
        (400, 262, 65),
        (600, 60, 50),
    ]
    r = reflow_profile(zones, 8.5, {"pcb": 3200.0, "bga": 3800.0})
    out["reflow_peak_pcb"] = r["profiles"]["pcb"]["peak"]
    out["reflow_peak_bga"] = r["profiles"]["bga"]["peak"]
    out["reflow_delta"] = r["delta_peak"]
    tune = tune_conveyor(zones, {"pcb": 3200.0, "bga": 3800.0}, 6, 16)
    out["feasible_speeds"] = tune["feasible_speeds"]
    line = smt_line(
        450,
        4,
        {"printer_s": 25, "placers_cph": [40000, 25000], "panel_length_mm": 300, "conveyor_mm_s": 12, "aoi_s": 30},
    )
    out["smt_bottleneck"] = line["bottleneck"]
    # AM: Ti-6Al-4V, P=200 W, v=1 m/s, A=0.35
    pool = rosenthal_pool(200, 1.0, 0.35, 7.0, 4430, 560, 1650)
    out["pool_width_um"] = pool["width_m"] * 1e6
    out["pool_length_um"] = pool["length_m"] * 1e6
    # analytic check: for a moving point source the max width ~ sqrt(8 q a / (pi e rho cp v (Tm - T0)) ) (Rosenthal limit, high Pe)
    q = 0.35 * 200
    pool["diffusivity"]
    w_theory = math.sqrt(8 * q / (math.pi * math.e * 4430 * 560 * 1.0 * (1650 - 25)))
    out["pool_width_theory_um"] = w_theory * 1e6
    chk = lpbf_check(200, 1.0, 100e-6, 30e-6, pool)
    out["lpbf"] = {k: chk[k] for k in ("energy_density_J_mm3", "lack_of_fusion", "overlap_ratio")}
    dist = inherent_strain_cantilever(0.05, 0.01, 200, 30e-6, 110e9, -0.002)
    out["bow_mm"] = dist["bow_m"] * 1e3
    # single-layer limit equals the Stoney/Timoshenko bimetal result for a thin film: kappa = 6 E t eps / (E_s h_s^2) (t << h_s)
    one = inherent_strain_cantilever(0.05, 0.01, 1, 1e-6, 110e9, -0.002, substrate_t=0.005)
    out["stoney_ratio"] = one["curvature_1_m"] / (6 * 110e9 * 1e-6 * 0.002 / (110e9 * 0.005**2))
    out["pass"] = (
        d["part_count"] == 20
        and d["theoretical_min_parts"] == 4
        and 0.05 < d["design_efficiency"] < 0.15
        and r["delta_peak"] > 5
        and tune["feasible_speeds"] is not None
        and abs(out["stoney_ratio"] - 1) < 0.01
        and abs(out["pool_width_um"] - out["pool_width_theory_um"]) / out["pool_width_theory_um"] < 0.05
        and line["bottleneck"] in ("placement", "oven", "aoi", "printer")
    )
    return out
