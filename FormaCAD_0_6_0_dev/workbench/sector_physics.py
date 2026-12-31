"""Bounded deterministic engineering screens in SI units.

These analytical models expose assumptions and residuals, not design-code
acceptance or release authorization. Material allowables must be supplied.
"""

from __future__ import annotations
import math
import numpy as np
from .core import number, vector, require


def positive(x, label):
    return number(x, label, 1e-15, 1e16)


def result(values, assumptions):
    return {
        **values,
        "assumptions": assumptions,
        "qualification": "analytical screening only",
        "release_authorized": False,
    }


def laminate(plies, loads):
    """Classical laminate theory; membrane loads N/m and moments N."""
    require(isinstance(plies, list) and 1 <= len(plies) <= 200, "Ply count")
    t = [positive(p["thickness_m"], "ply thickness") for p in plies]
    z = -sum(t) / 2
    A = np.zeros((3, 3))
    B = A.copy()
    D = A.copy()
    layers = []
    for p, th in zip(plies, t):
        e1 = positive(p["E1_pa"], "E1")
        e2 = positive(p["E2_pa"], "E2")
        g = positive(p["G12_pa"], "G12")
        v = number(p["nu12"], "nu12", -0.99, 0.99)
        require(1 - v * v * e2 / e1 > 1e-10, "Nonpositive orthotropic stiffness")
        den = 1 - v * v * e2 / e1
        q11 = e1 / den
        q22 = e2 / den
        q12 = v * e2 / den
        a = math.radians(number(p["angle_deg"], "angle", -360, 360))
        m = math.cos(a)
        n = math.sin(a)
        m2 = m * m
        n2 = n * n
        x = m2 * n2
        q16 = (q11 - q12 - 2 * g) * m * m * m * n - (q22 - q12 - 2 * g) * m * n * n * n
        q26 = (q11 - q12 - 2 * g) * m * n * n * n - (q22 - q12 - 2 * g) * m * m * m * n
        q = np.array(
            [
                [
                    q11 * m2 * m2 + 2 * (q12 + 2 * g) * x + q22 * n2 * n2,
                    (q11 + q22 - 4 * g) * x + q12 * (m2 * m2 + n2 * n2),
                    q16,
                ],
                [
                    (q11 + q22 - 4 * g) * x + q12 * (m2 * m2 + n2 * n2),
                    q11 * n2 * n2 + 2 * (q12 + 2 * g) * x + q22 * m2 * m2,
                    q26,
                ],
                [q16, q26, (q11 + q22 - 2 * q12 - 2 * g) * x + g * (m2 * m2 + n2 * n2)],
            ]
        )
        zz = z + th
        A += q * (zz - z)
        B += q * (zz**2 - z**2) / 2
        D += q * (zz**3 - z**3) / 3
        layers.append((q, z, zz))
        z = zz
    L = np.array(vector(loads, 6, "laminate load", -1e14, 1e14))
    K = np.block([[A, B], [B, D]])
    # Scale curvatures by thickness for a dimensionally balanced solve.
    scale = np.diag([1, 1, 1, 1 / sum(t), 1 / sum(t), 1 / sum(t)])
    Ks = scale @ K @ scale
    require(np.linalg.cond(Ks) < 1e12, "Ill-conditioned laminate stiffness")
    u = scale @ np.linalg.solve(Ks, scale @ L)
    stresses = [
        {"bottom_global_pa": q @ (u[:3] + lo * u[3:]), "top_global_pa": q @ (u[:3] + hi * u[3:])}
        for q, lo, hi in layers
    ]
    return result(
        {
            "A": A,
            "B": B,
            "D": D,
            "midplane_strain": u[:3],
            "curvature_per_m": u[3:],
            "ply_stress": stresses,
            "relative_residual": float(
                np.linalg.norm(Ks @ np.linalg.solve(Ks, scale @ L) - scale @ L) / max(np.linalg.norm(scale @ L), 1.0)
            ),
        },
        "linear elastic, perfectly bonded thin laminate; no failure or delamination certification",
    )


def plate_buckling(E_pa, nu, thickness_m, length_m, width_m, compressive_stress_pa):
    E = positive(E_pa, "E")
    v = number(nu, "nu", -0.99, 0.499)
    t = positive(thickness_m, "thickness")
    a = positive(length_m, "length")
    b = positive(width_m, "width")
    require(t / min(a, b) <= 0.05, "Thin-plate applicability limit")
    stress = positive(compressive_stress_pa, "stress")
    D = E * t**3 / (12 * (1 - v * v))
    ratio = a / b
    require(ratio <= 10000, "Aspect ratio outside mode search scope")
    candidates = {1, max(1, math.floor(ratio)), max(1, math.ceil(ratio))}
    m = min(candidates, key=lambda i: (i / ratio + ratio / i) ** 2)
    critical = math.pi**2 * D / (b * b * t) * (m / ratio + ratio / m) ** 2
    return result(
        {"critical_stress_pa": critical, "mode": [m, 1], "elastic_load_ratio": critical / stress},
        "simply supported isotropic rectangular thin plate, uniaxial compression, linear elastic bifurcation",
    )


def fatigue(blocks, sn_curve):
    require(isinstance(sn_curve, list) and 2 <= len(sn_curve) <= 200, "S-N curve points")
    curve = sorted((positive(p[0], "stress amplitude"), positive(p[1], "cycles")) for p in sn_curve)
    require(all(a[0] < b[0] and a[1] > b[1] for a, b in zip(curve, curve[1:])), "S-N curve must decrease strictly")
    require(isinstance(blocks, list) and 1 <= len(blocks) <= 10000, "Load block count")
    x = np.log([p[0] for p in curve])
    y = np.log([p[1] for p in curve])
    rows = []
    for row in blocks:
        s = positive(row["amplitude_pa"], "amplitude")
        n = positive(row["cycles"], "cycles")
        require(curve[0][0] <= s <= curve[-1][0], "Stress outside measured S-N curve")
        life = math.exp(float(np.interp(math.log(s), x, y)))
        rows.append({"cycles": n, "life_cycles": life, "damage": n / life})
    return result(
        {"damage": sum(r["damage"] for r in rows), "blocks": rows},
        "Miner linear accumulated damage, user-supplied applicable S-N curve; no extrapolation, mean-stress or sequence correction",
    )


def contact_spheres(radius1_m, radius2_m, E1_pa, E2_pa, nu1, nu2, load_n):
    r1 = positive(radius1_m, "R1")
    r2 = positive(radius2_m, "R2")
    e1 = positive(E1_pa, "E1")
    e2 = positive(E2_pa, "E2")
    v1 = number(nu1, "nu1", -0.99, 0.499)
    v2 = number(nu2, "nu2", -0.99, 0.499)
    f = positive(load_n, "load")
    R = 1 / (1 / r1 + 1 / r2)
    E = 1 / ((1 - v1 * v1) / e1 + (1 - v2 * v2) / e2)
    a = (3 * f * R / (4 * E)) ** (1 / 3)
    require(a / min(r1, r2) <= 0.1, "Small Hertz contact patch assumption violated")
    return result(
        {"contact_radius_m": a, "peak_pressure_pa": 3 * f / (2 * math.pi * a * a), "approach_m": a * a / R},
        "frictionless normal elastic contact of convex spheres, small contact patch; not a yield or wear check",
    )


def heat_wall(layers, area_m2, hot_k, cold_k, h_hot, h_cold):
    area = positive(area_m2, "area")
    hot = positive(hot_k, "hot temperature")
    cold = positive(cold_k, "cold temperature")
    require(isinstance(layers, list) and 1 <= len(layers) <= 100, "Thermal layer count")
    resist = (
        [1 / (positive(h_hot, "hot coefficient") * area)]
        + [
            positive(p["thickness_m"], "thickness") / (positive(p["conductivity_w_mk"], "conductivity") * area)
            for p in layers
        ]
        + [1 / (positive(h_cold, "cold coefficient") * area)]
    )
    q = (hot - cold) / sum(resist)
    temps = [hot]
    for r in resist:
        temps.append(temps[-1] - q * r)
    return result(
        {
            "heat_rate_w": q,
            "interface_temperatures_k": temps,
            "resistance_k_w": sum(resist),
            "closure_k": abs(temps[-1] - cold),
        },
        "steady 1D thermal resistance, fixed properties, no radiation or internal generation",
    )


def pipe_flow(length_m, diameter_m, roughness_m, density_kg_m3, viscosity_pa_s, flow_m3_s, minor_loss_k=0):
    L = positive(length_m, "L")
    D = positive(diameter_m, "D")
    eps = number(roughness_m, "roughness", 0, D * 0.05)
    rho = positive(density_kg_m3, "density")
    mu = positive(viscosity_pa_s, "dynamic viscosity")
    Q = positive(flow_m3_s, "flow")
    v = Q / (math.pi * D * D / 4)
    Re = rho * v * D / mu
    require(Re <= 2300 or Re >= 4000, "Transitional flow unsupported")
    if Re <= 2300:
        f = 64 / Re
        residual = 0.0
        regime = "laminar"
    else:
        x = 1 / math.sqrt(0.02)
        for _ in range(100):
            new = -2 * math.log10(eps / (3.7 * D) + 2.51 * x / Re)
            if abs(new - x) < 1e-12:
                x = new
                break
            x = new
        residual = abs(x + 2 * math.log10(eps / (3.7 * D) + 2.51 * x / Re))
        require(residual < 1e-9, "Colebrook iteration not converged")
        f = 1 / (x * x)
        regime = "turbulent"
    dp = (f * L / D + number(minor_loss_k, "minor K", 0, 1e6)) * rho * v * v / 2
    return result(
        {
            "reynolds": Re,
            "regime": regime,
            "darcy_friction_factor": f,
            "pressure_drop_pa": dp,
            "hydraulic_power_w": dp * Q,
            "colebrook_residual": residual,
        },
        "steady fully developed single-phase incompressible Newtonian pipe flow; excludes cavitation, compressibility and entrance effects",
    )


def thermal_expansion(length_m, alpha_per_k, delta_k, E_pa, restraint_fraction=0):
    L = positive(length_m, "length")
    alpha = number(alpha_per_k, "alpha", -1e-3, 1e-3)
    dt = number(delta_k, "temperature change", -10000, 10000)
    E = positive(E_pa, "E")
    r = number(restraint_fraction, "restraint", 0, 1)
    strain = alpha * dt
    require(abs(strain) <= 0.02, "Small-strain thermal response exceeded")
    return result(
        {"free_change_m": L * strain, "restrained_change_m": L * strain * (1 - r), "stress_pa": -E * strain * r},
        "uniform temperature and uniaxial linear elasticity, prescribed fraction of free expansion prevented",
    )


def oscillator(mass_kg, stiffness_n_m, damping_ns_m, force_n, frequencies_hz):
    m = positive(mass_kg, "mass")
    k = positive(stiffness_n_m, "stiffness")
    c = positive(damping_ns_m, "damping")
    F = number(force_n, "harmonic force", 0, 1e12)
    require(isinstance(frequencies_hz, list) and 1 <= len(frequencies_hz) <= 5000, "Frequency count")
    rows = []
    for raw in frequencies_hz:
        f = number(raw, "frequency", 0, 1e7)
        w = 2 * math.pi * f
        rows.append(
            {
                "frequency_hz": f,
                "displacement_amplitude_m": F / math.hypot(k - m * w * w, c * w),
                "phase_lag_rad": math.atan2(c * w, k - m * w * w),
            }
        )
    return result(
        {
            "natural_frequency_hz": math.sqrt(k / m) / (2 * math.pi),
            "damping_ratio": c / (2 * math.sqrt(k * m)),
            "response": rows,
        },
        "linear single-degree-of-freedom steady harmonic response; excludes nonlinear and multi-mode effects",
    )


def creep_norton(stress_pa, temperature_k, duration_s, A_per_s_pa_n, exponent, activation_j_mol):
    """Constant-stress Norton–Arrhenius steady creep; not rupture prediction."""
    stress = positive(stress_pa, "stress")
    temp = positive(temperature_k, "temperature")
    duration = positive(duration_s, "duration")
    A = positive(A_per_s_pa_n, "creep coefficient")
    n = number(exponent, "stress exponent", 0, 20)
    Q = number(activation_j_mol, "activation energy", 0, 1e7)
    log_rate = math.log(A) + n * math.log(stress) - Q / (8.314462618 * temp)
    require(log_rate + math.log(duration) < math.log(0.1), "Creep strain outside model scope")
    rate = math.exp(log_rate)
    return result(
        {"steady_creep_rate_per_s": rate, "accumulated_creep_strain": rate * duration},
        "constant uniaxial stress and temperature, secondary creep, no rupture or primary/tertiary creep",
    )


def cstr_species(volume_m3, flow_m3_s, inlet_mol_m3, first_order_rate_per_s):
    """Ideal continuously stirred first-order steady material balance."""
    V = positive(volume_m3, "volume")
    Q = positive(flow_m3_s, "flow")
    C = number(inlet_mol_m3, "inlet concentration", 0, 1e8)
    k = number(first_order_rate_per_s, "rate", 0, 1e8)
    tau = V / Q
    out = C / (1 + k * tau)
    return result(
        {
            "residence_time_s": tau,
            "outlet_mol_m3": out,
            "conversion_fraction": k * tau / (1 + k * tau),
            "reacted_mol_s": k * V * out,
            "mass_balance_residual_mol_s": abs(Q * (C - out) - k * V * out),
        },
        "ideal perfectly mixed constant-volume first-order isothermal reactor; not an actual bioprocess model",
    )


def optical_paraxial(elements, input_height_mm, input_angle_rad):
    """Paraxial ray transfer through free-space drifts and ideal thin lenses."""
    require(isinstance(elements, list) and 1 <= len(elements) <= 200, "Optical element count")
    y = number(input_height_mm, "ray height")
    theta = number(input_angle_rad, "ray angle", -0.1, 0.1)
    total = np.eye(2)
    rows = []
    ray = np.array([y, theta])
    for e in elements:
        if e["kind"] == "drift":
            M = np.array([[1, number(e["length_mm"], "drift length", 0, 1e6)], [0, 1]])
        elif e["kind"] == "lens":
            f = number(e["focal_length_mm"], "focal length", -1e6, 1e6)
            require(abs(f) >= 0.001, "Zero focal length")
            M = np.array([[1, 0], [-1 / f, 1]])
        else:
            raise ValueError("Unsupported optical element")
        ray = M @ ray
        total = M @ total
        require(abs(ray[1]) <= 0.1, "Paraxial angular scope exceeded")
        rows.append({"height_mm": ray[0], "angle_rad": ray[1]})
    return result(
        {"transfer_matrix": total, "trace": rows, "determinant_error": abs(np.linalg.det(total) - 1)},
        "ideal first-order geometrical optics, no aberration, diffraction or wavefront qualification",
    )


def springback_beam(E_pa, yield_pa, width_m, thickness_m, curvature_per_m):
    """Elastic-perfectly-plastic rectangular strip in pure bending, unloaded elastically."""
    E = positive(E_pa, "E")
    sy = positive(yield_pa, "yield")
    b = positive(width_m, "width")
    t = positive(thickness_m, "thickness")
    kap = number(curvature_per_m, "curvature", -1e6, 1e6)
    require(abs(kap) * t / 2 <= 0.05, "Small-strain bending scope exceeded")
    c = t / 2
    I = b * t**3 / 12
    k = abs(kap)
    sign = 1 if kap >= 0 else -1
    if k == 0:
        moment = 0.0
    else:
        y = min(c, sy / (E * k))
        moment = 2 * b * (E * k * y**3 / 3 + sy * (c * c - y * y) / 2)
    rem = max(0, k - moment / (E * I))
    return result(
        {
            "moment_nm": sign * moment,
            "unloaded_curvature_per_m": sign * rem,
            "elastic_recovery_per_m": sign * (k - rem),
            "first_yield_curvature_per_m": sy / (E * c),
        },
        "rectangular strip, plane sections, symmetric ideal elastic-perfectly-plastic pure bending; no hardening, tooling or anisotropic forming",
    )


def moisture_strain(dimensions_m, coefficients_per_fraction, moisture_change):
    """Orthotropic free hygroscopic expansion in local material axes."""
    L = np.array(vector(dimensions_m, 3, "dimensions", 1e-9, 1e5))
    beta = np.array(vector(coefficients_per_fraction, 3, "expansion coefficient", -10, 10))
    dm = number(moisture_change, "moisture fraction change", -1, 1)
    strain = beta * dm
    require(np.max(np.abs(strain)) <= 0.05, "Small-strain moisture scope exceeded")
    return result(
        {"free_strain": strain, "dimension_changes_m": L * strain, "final_dimensions_m": L * (1 + strain)},
        "uniform moisture change, local orthotropic axes, free strain only; no diffusion or restrained swelling stresses",
    )
