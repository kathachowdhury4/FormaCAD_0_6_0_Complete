"""Catalogue of engineering solvers: one entry per client-case role, naming the module, the entry functions and the
self-checks that exercise them. client_cases.run uses solvers_for_role() to mark a role SOLVER (built-in solver)
instead of PROXY/GAP."""

from __future__ import annotations

import importlib

S = "structures"
F = "fatigue"
T = "thermal"
D = "dynamics"
R = "reliability"
C = "control"
O = "operations"

SOLVERS: dict[str, dict] = {
    "static_stress": {
        "module": S,
        "functions": ["utilisation", "rect_section"],
        "method": "von Mises utilisation of N+M+V",
    },
    "deflection": {
        "module": S,
        "functions": ["beam_deflection", "fe_beam_deflection"],
        "method": "Hermite beam FE / closed form",
    },
    "buckling": {"module": S, "functions": ["buckling_load_factor"], "method": "Euler-Johnson column"},
    "joint_strength": {
        "module": S,
        "functions": ["bolt_utilisation", "weld_utilisation"],
        "method": "bolt tension/slip, fillet weld",
    },
    "fatigue": {
        "module": F,
        "functions": ["rainflow", "miner_damage", "basquin_life"],
        "method": "rainflow + Goodman + Miner",
    },
    "thermal_fatigue": {
        "module": F,
        "functions": ["coffin_manson_life", "rainflow"],
        "method": "Coffin-Manson-Basquin strain-life",
    },
    "creep": {
        "module": F,
        "functions": ["larson_miller_rupture", "creep_life_consumed", "norton_strain"],
        "method": "Larson-Miller + Robinson time fraction",
    },
    "heat_conduction": {"module": T, "functions": ["conduction_2d"], "method": "2D finite-volume conduction"},
    "thermal_stress": {
        "module": T,
        "functions": ["restrained_thermal_stress", "gradient_bow", "bimetal_curvature"],
        "method": "restrained / gradient / bimetal thermo-elasticity",
    },
    "modal": {
        "module": D,
        "functions": ["beam_modes", "separation_margin"],
        "method": "FE beam generalized eigenproblem",
    },
    "forced_vibration": {
        "module": D,
        "functions": ["sdof_harmonic_peak", "miles_grms"],
        "method": "harmonic SDOF + Miles random",
    },
    "shock": {"module": D, "functions": ["half_sine_srs"], "method": "SDOF shock response spectrum (RK4)"},
    "rotordynamics": {"module": D, "functions": ["jeffcott"], "method": "Jeffcott rotor unbalance response"},
    "flow_induced_vibration": {
        "module": D,
        "functions": ["vortex_shedding", "separation_margin"],
        "method": "Strouhal shedding vs natural frequencies",
    },
    "reliability_survival": {"module": R, "functions": ["weibull_mle"], "method": "censored Weibull MLE"},
    "weibull_rul": {
        "module": R,
        "functions": ["weibull_mle", "weibull_conditional_rul"],
        "method": "conditional Weibull RUL",
    },
    "availability_markov": {
        "module": R,
        "functions": ["markov_availability", "k_out_of_n_repairable"],
        "method": "CTMC steady state",
    },
    "wear": {"module": R, "functions": ["archard_wear_depth"], "method": "Archard wear"},
    "corrosion": {
        "module": R,
        "functions": ["corrosion_loss", "remaining_capacity", "time_to_min_thickness"],
        "method": "power-law corrosion + residual capacity",
    },
    "insulation_ageing": {
        "module": R,
        "functions": ["arrhenius_life", "consumed_life"],
        "method": "Arrhenius / 10-K rule",
    },
    "control_loop": {"module": C, "functions": ["fit_fopdt", "simc_pi", "simulate_loop"], "method": "FOPDT + SIMC PI"},
    "transport_delay": {"module": C, "functions": ["simulate_loop"], "method": "Smith predictor on FOPDT"},
    "building_thermal": {"module": C, "functions": ["building_rc"], "method": "1R1C zone with PI HVAC"},
    "state_estimation": {"module": C, "functions": ["kalman", "ekf_soc"], "method": "Kalman / EKF"},
    "battery_electrothermal": {
        "module": C,
        "functions": ["battery_ecm", "ekf_soc"],
        "method": "1-RC ECM + lumped thermal",
    },
    "queueing": {"module": O, "functions": ["erlang_c", "servers_for_target", "des_queue"], "method": "Erlang-C + DES"},
    "tolerance_stackup": {"module": O, "functions": ["tolerance_stack"], "method": "WC / RSS / Monte Carlo"},
    "process_capability": {"module": O, "functions": ["capability", "drift_rate"], "method": "Cp/Cpk + drift"},
    "pv_yield": {"module": O, "functions": ["pv_yield"], "method": "PVWatts-style yield"},
    "optimisation": {"module": O, "functions": ["size_beam_min_mass"], "method": "SLSQP constrained sizing"},
}


def solvers_for_role(role: str) -> dict | None:
    return SOLVERS.get(role)


def load(role: str) -> object:
    return importlib.import_module(f"kernels.engineering.engineering_solvers.{SOLVERS[role]['module']}")


def verify_all() -> dict:
    out = {}
    for mod in sorted({v["module"] for v in SOLVERS.values()}):
        m = importlib.import_module(f"kernels.engineering.engineering_solvers.{mod}")
        for fn in {f for v in SOLVERS.values() if v["module"] == mod for f in v["functions"]}:
            assert hasattr(m, fn), f"{mod}.{fn} missing"
        out[mod] = {k: v for k, v in m.verify().items() if not k.startswith("_")}
    return out
