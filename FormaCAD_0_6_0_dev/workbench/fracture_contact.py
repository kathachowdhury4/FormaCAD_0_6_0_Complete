"""Stateful component-scale friction and fracture constitutive models (SI).

These are offline material/interface laws. They do not discover contact pairs,
propagate a mesh crack front, or qualify a physical component.
"""

from __future__ import annotations
import math
import numpy as np
from .core import number, vector, require


def frictional_interface(normal_stiffness_n_m, tangential_stiffness_n_m, friction, relative_motion_m):
    """Penalty normal contact and isotropic Coulomb tangential return mapping.

    Coordinates are (signed normal gap, tangent 1, tangent 2) in a fixed local
    basis. Positive gap opens the interface. Results are forces on the moving
    side. Slip is reset on opening; dissipated elastic energy on release is
    reported separately rather than mistaken for frictional work.
    """
    kn = number(normal_stiffness_n_m, "normal penalty", 1, 1e15)
    kt = number(tangential_stiffness_n_m, "tangent penalty", 1, 1e15)
    mu = number(friction, "Coulomb coefficient", 0, 5)
    require(isinstance(relative_motion_m, list) and 1 <= len(relative_motion_m) <= 20000, "Motion history size")
    rows = []
    p = None
    prior_elastic = np.zeros(2)
    diss = 0.0
    released = 0.0
    for r in relative_motion_m:
        g, x, y = vector(r, 3, "local relative motion", -1e4, 1e4)
        u = np.array([x, y])
        normal = kn * max(0, -g)
        cap = mu * normal
        if g >= 0:
            released += 0.5 * kt * float(prior_elastic @ prior_elastic)
            p = None
            elastic = np.zeros(2)
            slip = np.zeros(2)
            state = "open"
        else:
            if p is None:
                p = u.copy()  # establish a new, initially unstressed contact
            trial = u - p
            trial_force = kt * float(np.linalg.norm(trial))
            if trial_force > cap:
                elastic = trial * (cap / trial_force)
                slip = trial - elastic
                p += slip
                diss += cap * float(np.linalg.norm(slip))
                state = "sliding"
            else:
                elastic = trial
                slip = np.zeros(2)
                state = "sticking"
        prior_elastic = elastic.copy()
        t = -kt * elastic
        rows.append(
            {
                "gap_m": g,
                "normal_force_N": normal,
                "tangential_force_N": t,
                "state": state,
                "slip_increment_m": slip,
                "friction_dissipation_J": diss,
                "released_tangential_energy_J": released,
                "stored_energy_J": 0.5 * kt * float(elastic @ elastic) + 0.5 * kn * min(g, 0) ** 2,
                "coulomb_excess_N": max(0.0, float(np.linalg.norm(t)) - cap),
            }
        )
    return {
        "history": rows,
        "max_coulomb_excess_N": max(r["coulomb_excess_N"] for r in rows),
        "scope": "fixed-plane prescribed-motion penalty contact with two tangential directions; no contact search or equilibrium coupling",
        "release_authorized": False,
    }


def cohesive_interface(
    stiffness_pa_m, peak_traction_pa, fracture_energy_j_m2, separation_history_m, compression_stiffness_pa_m=None
):
    """Isotropic effective-separation bilinear cohesive law, irreversible damage.

    Tensile opening and two shear components share one scalar damage variable.
    Normal compression is undamaged and excluded from damage evolution.
    Dissipation is the exact monotone envelope work less stored energy.
    """
    k = number(stiffness_pa_m, "cohesive stiffness", 1, 1e20)
    t = number(peak_traction_pa, "peak traction", 1, 1e12)
    gc = number(fracture_energy_j_m2, "fracture energy", 1e-8, 1e10)
    kc = (
        k
        if compression_stiffness_pa_m is None
        else number(compression_stiffness_pa_m, "compression stiffness", 1, 1e20)
    )
    d0 = t / k
    df = 2 * gc / t
    require(df > d0 * (1 + 1e-8), "Fracture energy too low for a softening branch")
    require(
        isinstance(separation_history_m, list) and 1 <= len(separation_history_m) <= 20000, "Separation history count"
    )
    maximum = 0.0
    rows = []
    for r in separation_history_m:
        g, a, b = vector(r, 3, "interface separation", -1e4, 1e4)
        effective = np.array([max(g, 0), a, b])
        d = float(np.linalg.norm(effective))
        maximum = max(maximum, d)
        if maximum <= d0:
            damage = 0.0
            diss = 0.0
        elif maximum >= df:
            damage = 1.0
            diss = gc
        else:
            damage = 1 - (t * (df - maximum) / (df - d0)) / (k * maximum)
            # Integral of the descending envelope minus recoverable elastic energy.
            m = maximum - d0
            work = 0.5 * t * d0 + t * m - 0.5 * t * m * m / (df - d0)
            diss = max(0.0, work - 0.5 * (1 - damage) * k * maximum**2)
        traction = (1 - damage) * k * effective
        traction[0] += kc * min(g, 0)
        rows.append(
            {
                "traction_pa": traction,
                "damage": damage,
                "effective_separation_m": d,
                "max_effective_separation_m": maximum,
                "dissipation_J_m2": diss,
                "stored_energy_J_m2": 0.5 * (1 - damage) * k * d * d + 0.5 * kc * min(g, 0) ** 2,
            }
        )
    return {
        "damage_onset_m": d0,
        "complete_failure_m": df,
        "history": rows,
        "scope": "material-point isotropic bilinear cohesive law; no mesh crack front or mode-dependent mixed-mode toughness",
    }


def paris_crack_life(
    initial_crack_m,
    maximum_crack_m,
    stress_range_pa,
    maximum_stress_pa,
    geometry_factor,
    C,
    m,
    fracture_toughness_pa_sqrt_m,
    threshold_pa_sqrt_m=0,
):
    """Constant-amplitude Paris growth with constant geometry factor.

    C is in SI units for da/dN=C*(Delta K)^m; crack length target or K_IC
    stops the integration. Threshold arrest assumes no other growth mechanism.
    """
    a0 = number(initial_crack_m, "initial crack", 1e-9, 1e3)
    at = number(maximum_crack_m, "target crack", a0, 1e3)
    ds = number(stress_range_pa, "stress range", 1, 1e12)
    smax = number(maximum_stress_pa, "maximum stress", 1, 1e12)
    require(ds <= smax, "Only nonnegative stress cycles supported")
    y = number(geometry_factor, "constant geometry factor", 0.01, 100)
    c = number(C, "Paris coefficient", 1e-100, 1e10)
    exponent = number(m, "Paris exponent", 0.1, 10)
    kic = number(fracture_toughness_pa_sqrt_m, "fracture toughness", 1, 1e12)
    threshold = number(threshold_pa_sqrt_m, "threshold", 0, 1e12)
    kmax = y * smax * math.sqrt(math.pi * a0)
    dk = y * ds * math.sqrt(math.pi * a0)
    critical = (kic / (y * smax)) ** 2 / math.pi
    scope = {
        "scope": "constant-amplitude LEFM Paris model, constant geometry factor; no variable amplitude, closure or crack-front tracking",
        "release_authorized": False,
    }
    if kmax >= kic:
        return {
            "status": "initial_fracture_limit",
            "cycles": 0.0,
            "final_crack_m": a0,
            "critical_crack_m": critical,
            **scope,
        }
    if at == a0:
        return {"status": "target_reached", "cycles": 0.0, "final_crack_m": a0, "critical_crack_m": critical, **scope}
    if dk <= threshold:
        return {
            "status": "threshold_arrest",
            "cycles": None,
            "final_crack_m": a0,
            "critical_crack_m": critical,
            **scope,
        }
    end = min(at, critical)
    p = 1 - exponent / 2
    ratio = math.log(end / a0)
    # Stable evaluation at the logarithmic m=2 limit.
    integral = ratio if abs(p) < 1e-12 else math.exp(p * math.log(a0)) * math.expm1(p * ratio) / p
    coefficient = c * (y * ds * math.sqrt(math.pi)) ** exponent
    cycles = integral / coefficient
    require(math.isfinite(cycles) and cycles >= 0, "Paris life outside numerical range")
    return {
        "status": "fracture_limit" if critical <= at else "target_reached",
        "cycles": cycles,
        "final_crack_m": end,
        "critical_crack_m": critical,
        "initial_delta_K_pa_sqrt_m": dk,
        "final_Kmax_pa_sqrt_m": y * smax * math.sqrt(math.pi * end),
        **scope,
    }
