"""Bounded JSON adapters for the physics kernels; results are research evidence."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, integer, vector
from kernels.structures.engine import plain
from kernels.structures.multiphysics import soil, ssi, heat, acoustics, coupled, fracture, mechanics


def cfd_biot_consolidation(
    H: "float | int",
    E_oed: "float | int",
    permeability: "float | int",
    water_unit_weight: "float | int",
    pressure: "float | int",
    duration: "float | int",
    n: "int" = 40,
    steps: "int" = 200,
) -> "_sl_typing.Any":
    H = num(H, "H", 0.01, 1000)
    E = num(E_oed, "E", 1e3, 1e13)
    k = num(permeability, "permeability", 1e-14, 1)
    gw = num(water_unit_weight, "water unit weight", 1, 1e6)
    q = num(pressure, "pressure", 1, 1e10)
    t = num(duration, "duration", 0.001, 1e12)
    n = integer(n, "cells", 3, 100)
    steps = integer(steps, "steps", 10, 1500)
    h, cv, ultimate = soil.biot_1d(H, n, E, k, gw, q, t, steps)
    exact = soil.terzaghi_U(cv * t / H**2) * ultimate
    return plain(
        {
            "history": h,
            "consolidation_coefficient": cv,
            "ultimate_settlement_m": ultimate,
            "numeric_final_m": h[-1, 1],
            "analytical_final_m": exact,
            "absolute_error_m": abs(h[-1, 1] - exact),
            "scope": "One-dimensional top drained, bottom impermeable consolidation",
        }
    )


def cfd_column_shortening(
    storeys: "int",
    height: "float | int",
    area: "float | int",
    E28: "float | int",
    floor_load: "float | int",
    cycle_days: "float | int",
    creep_coefficient: "float | int",
    observation_days: "float | int",
) -> "_sl_typing.Any":
    n = integer(storeys, "storeys", 2, 200)
    h = num(height, "height", 0.1, 100)
    A = num(area, "area", 0.001, 100)
    E = num(E28, "E28", 1e6, 1e13)
    p = num(floor_load, "floor load", 0, 1e10)
    cy = num(cycle_days, "cycle days", 0.1, 1000)
    phi = num(creep_coefficient, "creep", 0, 20)
    t = num(observation_days, "observation", cy * (n - 1), 1e6)
    el, cr = soil.column_shortening(n, h, A, E, p, cy, phi, t)
    return plain(
        {
            "elastic_segment_m": el,
            "creep_segment_m": cr,
            "total_segment_m": el + cr,
            "total_shortening_m": sum(el + cr),
            "scope": "Staged elastic plus empirical creep, not code qualification",
        }
    )


def cfd_wind_panel_mapping(
    cp_grid: "_sl_typing.Any",
    x_edges: "_sl_typing.Any",
    z_edges: "_sl_typing.Any",
    panels: "_sl_typing.Any",
    q_ref: "float | int",
) -> "_sl_typing.Any":
    x = np.array(x_edges, float)
    z = np.array(z_edges, float)
    cp = np.array(cp_grid, float)
    require(
        x.ndim == z.ndim == 1
        and 2 <= len(x) <= 200
        and 2 <= len(z) <= 200
        and np.isfinite(x).all()
        and np.isfinite(z).all()
        and np.all(np.diff(x) > 0)
        and np.all(np.diff(z) > 0),
        "Increasing grid edges",
    )
    require(
        cp.shape == (len(z) - 1, len(x) - 1) and np.isfinite(cp).all() and 1 <= len(panels) <= 400,
        "Pressure grid and panels",
    )
    q = num(q_ref, "reference dynamic pressure", 0, 1e9)
    for p in panels:
        require(
            len(p) == 4 and x[0] <= p[0] < p[1] <= x[-1] and z[0] <= p[2] < p[3] <= z[-1],
            "Panel outside grid or invalid",
        )
    rows = soil.map_wind_pressures(cp, x, z, panels, q)
    return plain(
        {
            "panels": [{"cp_average": a, "force_N": b, "height_m": c} for a, b, c in rows],
            "sum_force_N": sum(r[1] for r in rows),
            "overturning_Nm": sum(r[1] * r[2] for r in rows),
            "scope": "One-way mapping, not two-way FSI; overlapping panels are independently evaluated",
        }
    )


def cfd_soil_structure_interaction(
    G: "float | int",
    nu: "float | int",
    radius: "float | int",
    mass: "float | int",
    stiffness: "float | int",
    height: "float | int",
    density: "float | int" = 1900,
    embedment: "float | int" = 0.0,
    dimensionless_frequency: "float | int" = 0.5,
) -> "_sl_typing.Any":
    G = num(G, "soil shear modulus", 1e3, 1e13)
    nu = num(nu, "Poisson", 0, 0.499)
    R = num(radius, "radius", 0.01, 1000)
    m = num(mass, "mass", 1, 1e12)
    k = num(stiffness, "stiffness", 1, 1e15)
    h = num(height, "height", 0.01, 1000)
    rho = num(density, "density", 1, 1e5)
    D = num(embedment, "embedment", 0, R)
    a0 = num(dimensionless_frequency, "dimensionless frequency", 0, 10)
    st = ssi.circular_footing_stiffness(G, nu, R, D)
    t, t0 = ssi.flexible_base_period(m, k, h, st["Kh"], st["Kr"])
    tm = ssi.ssi_modal(m, k, h, st["Kh"], st["Kr"], m_f=m * 1e-9, I_f=m * h * h * 1e-9)
    return plain(
        {
            "stiffness": st,
            "fixed_period_s": t0,
            "flexible_period_s": t,
            "independent_eigen_period_s": tm,
            "period_difference_s": abs(t - tm),
            "surface_impedance": {d: ssi.impedance(a0, d, G, nu, R, rho) for d in ("h", "v", "r")},
            "scope": "Rigid circular foundation, approximate elastic half-space impedance",
        }
    )


def cfd_tunnel_lining(
    pressure: "float | int",
    radius: "float | int",
    thickness: "float | int",
    ground_E: "float | int",
    ground_nu: "float | int",
    lining_E: "float | int",
    lining_nu: "float | int",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    p = num(pressure, "pressure", 0, 1e10)
    r = num(radius, "radius", 0.01, 1000)
    t = num(thickness, "thickness", 0.001, 0.2 * r)
    Eg = num(ground_E, "ground E", 1e3, 1e13)
    El = num(lining_E, "lining E", 1e3, 1e13)
    ng = num(ground_nu, "ground nu", 0, 0.499)
    nl = num(lining_nu, "lining nu", 0, 0.499)
    ps, N = soil.lining_interaction(p, r, t, Eg, ng, El, nl)
    return {
        "interface_pressure_pa": ps,
        "hoop_force_N_per_m": N,
        "scope": "Uniform axisymmetric elastic ground and thin ring",
    }


def cfd_enclosure_radiation(
    view_factors: "_sl_typing.Any",
    areas: "_sl_typing.Any",
    emissivity: "_sl_typing.Any",
    temperature_K: "_sl_typing.Any",
) -> "_sl_typing.Any":
    F = np.asarray(view_factors, float)
    n = len(areas)
    require(
        2 <= n <= 100
        and F.shape == (n, n)
        and np.isfinite(F).all()
        and np.all((F >= 0) & (F <= 1))
        and np.allclose(F.sum(1), 1, atol=1e-8),
        "Closed enclosure view factors",
    )
    A = np.array(vector(areas, n, "areas", 1e-6, 1e7))
    eps = np.array(vector(emissivity, n, "emissivity", 0.0001, 1))
    T = np.array(vector(temperature_K, n, "temperature", 1, 4000))
    require(np.allclose(A[:, None] * F, (A[:, None] * F).T, rtol=1e-7, atol=1e-9), "View factor reciprocity")
    return plain(
        {
            **heat.radiosity(F, A, eps, T=T),
            "scope": "Grey diffuse closed enclosure with prescribed temperatures",
        }
    )


def cfd_stefan_phase_change(
    length: "float | int",
    cells: "int",
    duration: "float | int",
    conductivity: "float | int",
    density: "float | int",
    heat_capacity: "float | int",
    latent_heat: "float | int",
    melt_temperature: "float | int",
    wall_temperature: "float | int",
) -> "_sl_typing.Any":
    L = num(length, "length", 0.001, 100)
    n = integer(cells, "cells", 10, 500)
    t = num(duration, "duration", 0.001, 1e9)
    k = num(conductivity, "conductivity", 1e-6, 1e6)
    rho = num(density, "density", 1, 1e5)
    c = num(heat_capacity, "heat capacity", 1, 1e7)
    lf = num(latent_heat, "latent heat", 1, 1e9)
    Tm = num(melt_temperature, "melt", 1, 3000)
    Tw = num(wall_temperature, "wall", Tm + 1e-5, 4000)
    require(t / (0.2 * (L / n) ** 2 / (k / (rho * c))) <= 100000, "Phase-change work budget")
    return plain(
        {
            **heat.stefan_1d(L, n, t, k, rho, c, lf, Tm, Tw, Tm),
            "scope": "One-dimensional enthalpy melting; analytical comparison assumes semi-infinite domain",
        }
    )


def cfd_room_acoustic_modes(
    length: "float | int",
    width: "float | int",
    sound_speed: "float | int" = 343,
    nx: "int" = 24,
    ny: "int" = 20,
    mode_count: "int" = 6,
) -> "_sl_typing.Any":
    L = num(length, "length", 0.1, 1000)
    W = num(width, "width", 0.1, 1000)
    c = num(sound_speed, "speed", 1, 3000)
    nx = integer(nx, "nx", 3, 80)
    ny = integer(ny, "ny", 3, 80)
    k = integer(mode_count, "modes", 2, 8)
    require(0.2 <= L / W <= 5, "Benchmark aspect ratio")
    return plain(
        {
            **acoustics.room_modes(L, W, c, nx, ny, k),
            "scope": "2D rigid acoustic cavity, not full structural-acoustic coupling",
        }
    )


def cfd_thermoelastic_bar(
    length: "float | int",
    area: "float | int",
    E: "float | int",
    alpha: "float | int",
    delta_T: "float | int",
    element_count: "int" = 20,
    clamped_left: "bool" = True,
    clamped_right: "bool" = True,
) -> "_sl_typing.Any":
    L = num(length, "length", 0.001, 1000)
    A = num(area, "area", 1e-8, 1000)
    E = num(E, "E", 1e3, 1e15)
    a = num(alpha, "thermal expansion", -1e-3, 1e-3)
    n = integer(element_count, "elements", 1, 200)
    require(type(clamped_left) is bool and type(clamped_right) is bool, "Fixity flags")
    d = (
        vector(delta_T, n, "element temperature change", -2000, 2000)
        if isinstance(delta_T, list)
        else num(delta_T, "temperature change", -2000, 2000)
    )
    return plain(
        {
            **coupled.thermoelastic_bar(L, A, E, a, d, n, (clamped_left, clamped_right)),
            "scope": "Linear 1D thermoelastic rod",
        }
    )


def cfd_piezo_stack(
    layers: "int",
    d33: "float | int",
    voltage: "float | int",
    area: "float | int",
    thickness: "float | int",
    compliance: "float | int",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    n = integer(layers, "layers", 1, 10000)
    d = num(d33, "d33", -1e-5, 1e-5)
    v = num(voltage, "voltage", -1e6, 1e6)
    A = num(area, "area", 1e-12, 100)
    t = num(thickness, "thickness", 1e-9, 1)
    s = num(compliance, "compliance", 1e-17, 1e-5)
    return {
        **coupled.piezo_stack_static(n, d, v, A, t, s),
        "scope": "Linear stack stroke/blocked force; not device qualification",
    }


def cfd_fracture_screen(
    stress: "float | int",
    crack_depth: "float | int",
    width: "float | int",
    toughness: "float | int",
    reference_stress: "float | int",
    yield_stress: "float | int",
    ultimate_stress: "float | int",
    geometry: "str" = "edge",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    s = num(stress, "tension", 1, 1e10)
    W = num(width, "width", 1e-6, 100)
    a = num(crack_depth, "depth", 1e-9, 0.49 * W)
    Kmat = num(toughness, "toughness", 1, 1e12)
    sr = num(reference_stress, "reference stress", 0, 1e10)
    fy = num(yield_stress, "yield", 1, 1e10)
    fu = num(ultimate_stress, "ultimate", fy, 1e10)
    require(geometry in ("edge", "centre"), "Known crack geometry")
    K = (fracture.k_edge_crack if geometry == "edge" else fracture.k_centre_crack)(s, a, W)
    return {
        "K_I_Pa_sqrt_m": K,
        **fracture.fad_option1(K, Kmat, sr, fy, fu),
        "scope": "Selected CFD fracture screening relation; not accepted code compliance",
    }


def cfd_creep_damage(
    stress: "float | int", A: "float | int", exponent: "float | int", times: "_sl_typing.Any"
) -> "_sl_typing.Any":
    s = num(stress, "stress", 1, 1e10)
    a = num(A, "coefficient", 1e-300, 1e10)
    r = num(exponent, "exponent", 0.01, 20)
    require(isinstance(times, list) and 1 <= len(times) <= 1000, "Time samples")
    t = np.array(vector(times, len(times), "times", 0, 1e15))
    tr = fracture.kachanov_rupture(s, a, r)
    require(np.isfinite(tr) and tr > 0, "Invalid rupture time")
    return plain(
        {
            "rupture_time_s": tr,
            "damage": fracture.kachanov_history(s, a, r, t),
            "scope": "Constant stress scalar creep damage; calibrated material coefficients required",
        }
    )


def cfd_continuous_beam(
    spans: "_sl_typing.Any", EI: "float | int", loads: "_sl_typing.Any", settlements: "_sl_typing.Any" = None
) -> "_sl_typing.Any":
    require(
        isinstance(spans, list) and 1 <= len(spans) <= 50 and isinstance(loads, list) and len(loads) <= 200,
        "Span and load budget",
    )
    sp = vector(spans, len(spans), "length", 0.01, 1000)
    EI = num(EI, "EI", 1, 1e17)
    for l in loads:
        require(
            isinstance(l, list)
            and len(l) in (3, 4)
            and type(l[0]) is int
            and 0 <= l[0] < len(sp)
            and l[1] in ("udl", "point"),
            "Invalid load",
        )
        num(l[2], "load", -1e12, 1e12)
        require(
            (l[1] == "udl" and len(l) == 3) or (l[1] == "point" and len(l) == 4 and 0 <= l[3] <= sp[l[0]]),
            "Invalid load position",
        )
    st = None if settlements is None else vector(settlements, len(sp) + 1, "settlement", -10, 10)
    return plain(
        {
            **mechanics.continuous_beam(sp, EI, loads, st),
            "scope": "Uniform Euler-Bernoulli multi-span beam, prescribed supports",
        }
    )


def cfd_large_deflection_cantilever(
    force: "float | int", length: "float | int", EI: "float | int"
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    P = num(force, "positive tip force", 1e-6, 1e9)
    L = num(length, "length", 0.001, 1000)
    EI = num(EI, "EI", 1, 1e17)
    require(P * L * L / EI <= 3, "Bounded primary elastica branch")
    return {
        **mechanics.elastica_cantilever(P, L, EI),
        "scope": "Planar inextensible primary-branch elastica, tip force",
    }
