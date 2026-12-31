"""Multi-material mechanical demand checks with engineer-selected resistance factors.
No embedded proprietary or jurisdiction-specific design tables."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import num, require
from kernels.structures.engine import plain


def masonry_wall(
    width: "float | int",
    thickness: "float | int",
    height: "float | int",
    compression: "float | int",
    moment: "float | int",
    shear: "float | int",
    compressive_design_stress: "float | int",
    shear_design_stress: "float | int",
    E: "float | int",
    effective_length_factor: "float | int" = 1.0,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    b = num(width, "loaded wall length", 1e-5, 1e4)
    t = num(thickness, "wall thickness", 1e-5, 100)
    h = num(height, "effective unsupported height", 1e-5, 1e4)
    N = num(compression, "compression", 1e-5, 1e15)
    M = num(moment, "out of plane moment")
    V = num(shear, "shear")
    fc = num(compressive_design_stress, "compression stress limit", 1, 1e11)
    fv = num(shear_design_stress, "shear limit", 1, 1e11)
    E = num(E, "E", 1e3, 1e13)
    K = num(effective_length_factor, "effective length factor", 0.05, 10)
    e = abs(M / N)
    require(e < t / 2, "Resultant outside wall thickness")
    # Linear compression-only stress block over full or partial section.
    a = t if e <= t / 6 else 3 * (t / 2 - e)
    sigma = N / (b * t) + 6 * abs(M) / (b * t * t) if e <= t / 6 else 2 * N / (b * a)
    Pcr = np.pi**2 * E * b * t**3 / 12 / (K * h) ** 2
    return {
        "compression_zone_m": a,
        "max_compression_pa": sigma,
        "compression_ratio": sigma / fc,
        "mean_shear_pa": abs(V) / (b * a),
        "shear_ratio": abs(V) / (b * a * fv),
        "elastic_euler_N": Pcr,
        "buckling_screen": N / Pcr,
        "scope": "Unreinforced no-tension rectangular wall, elastic Euler gross-section upper bound; no mortar joint, slenderness reduction or seismic code approval.",
    }


def timber_member(
    area: "float | int",
    section_modulus: "float | int",
    weak_inertia: "float | int",
    E_parallel: "float | int",
    effective_length: "float | int",
    axial_force: "float | int",
    moment: "float | int",
    shear: "float | int",
    design_bending: "float | int",
    design_compression: "float | int",
    design_tension: "float | int",
    design_shear: "float | int",
    shear_area: "float | int",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    A = num(area, "A", 1e-12, 1e6)
    S = num(section_modulus, "S", 1e-12, 1e6)
    I = num(weak_inertia, "I", 1e-15, 1e6)
    E = num(E_parallel, "grain E", 1e3, 1e13)
    L = num(effective_length, "effective length", 1e-5, 1e5)
    N = num(axial_force, "tension positive")
    M = num(moment, "moment")
    V = num(shear, "shear")
    fb = num(design_bending, "bending", 1, 1e11)
    fc = num(design_compression, "compression", 1, 1e11)
    ft = num(design_tension, "tension", 1, 1e11)
    fv = num(design_shear, "shear", 1, 1e11)
    As = num(shear_area, "effective shear area", 1e-12, A)
    euler = np.pi**2 * E * I / L**2
    axial = N / (A * ft) if N >= 0 else -N / min(A * fc, euler)
    bend = abs(M) / (S * fb)
    return {
        "axial_screen": axial,
        "flexure_screen": bend,
        "shear_screen": abs(V) / (As * fv),
        "linear_interaction_screen": axial + bend,
        "elastic_euler_N": euler,
        "scope": "Grain-direction basic mechanical screens with supplied design stresses; no duration, moisture, lateral stability or connection code provisions.",
    }


def fastener_bearing(
    diameter: "float | int",
    member_thickness: "float | int",
    bearing_design_stress: "float | int",
    fastener_shear_resistance: "float | int",
    count: "int",
    force: "float | int",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    d = num(diameter, "diameter", 1e-6, 1)
    t = num(member_thickness, "thickness", 1e-6, 10)
    f = num(bearing_design_stress, "bearing stress", 1, 1e12)
    s = num(fastener_shear_resistance, "fastener shear", 1e-6, 1e12)
    from kernels.structures.schema import integer

    n = integer(count, "fasteners", 1, 10000)
    V = abs(num(force, "force"))
    single = min(d * t * f, s)
    return {
        "single_bearing_N": d * t * f,
        "single_fastener_shear_N": s,
        "equal_share_group_screen_N": n * single,
        "ratio": V / (n * single),
        "scope": "Projected bearing and supplied fastener shear, equal sharing only; not Johansen yield modes, splitting, group action or code connection design.",
    }


def aluminium_section(
    area: "float | int",
    net_area: "float | int",
    section_modulus: "float | int",
    shear_area: "float | int",
    E: "float | int",
    proof_stress: "float | int",
    tensile_strength: "float | int",
    heat_affected_fraction: "float | int",
    heat_affected_reduction: "float | int",
    axial_force: "float | int",
    moment: "float | int",
    shear: "float | int",
    elastic_buckling_force: "float | int" = None,
) -> "_sl_typing.Any":
    A = num(area, "area", 1e-12, 1e6)
    An = num(net_area, "net area", 1e-12, A)
    S = num(section_modulus, "section modulus", 1e-12, 1e6)
    Av = num(shear_area, "shear area", 1e-12, A)
    num(E, "E", 1e3, 1e13)
    fy = num(proof_stress, "proof stress", 1, 1e12)
    fu = num(tensile_strength, "ultimate stress", fy, 1e12)
    w = num(heat_affected_fraction, "HAZ area fraction", 0, 1)
    r = num(heat_affected_reduction, "HAZ reduction", 1e-4, 1)
    N = num(axial_force, "axial")
    M = num(moment, "moment")
    V = num(shear, "shear")
    fbar = fy * ((1 - w) + w * r)
    axcap = (
        min(A * fbar, An * fu)
        if N >= 0
        else (
            min(A * fbar, num(elastic_buckling_force, "elastic buckling", 1, 1e15))
            if elastic_buckling_force is not None
            else A * fbar
        )
    )
    return plain(
        {
            "area_weighted_proof_stress_pa": fbar,
            "axial_screen": abs(N) / axcap,
            "elastic_flexure_screen": abs(M) / (S * fy * r),
            "shear_screen": abs(V) / (Av * fbar / np.sqrt(3)),
            "scope": "Simplified supplied HAZ reduction and elastic stress screening; no national aluminium local/lateral buckling or weld design.",
        }
    )


def reinforcement_strip(
    moment_per_width: "float | int",
    width: "float | int",
    lever_arm: "float | int",
    steel_design_stress: "float | int",
    min_ratio: "float | int",
    max_ratio: "float | int",
    concrete_depth: "float | int",
    bar_diameters: "_sl_typing.Any",
    spacing_min: "float | int",
    spacing_max: "float | int",
) -> "_sl_typing.Any":
    m = abs(num(moment_per_width, "moment per width"))
    w = num(width, "strip width", 1e-5, 100)
    z = num(lever_arm, "lever arm", 1e-5, 100)
    fy = num(steel_design_stress, "design stress", 1, 1e12)
    h = num(concrete_depth, "depth", z, 100)
    r0 = num(min_ratio, "minimum ratio", 0, 0.2)
    r1 = num(max_ratio, "maximum ratio", r0, 0.5, True)
    lo = num(spacing_min, "min spacing", 1e-5, 100)
    hi = num(spacing_max, "max spacing", lo, 100, True)
    As = max(m * w / (z * fy), r0 * w * h)
    require(As <= r1 * w * h, "Required reinforcement exceeds user-supplied maximum ratio")
    require(isinstance(bar_diameters, list) and 1 <= len(bar_diameters) <= 100, "Bar options required")
    options = []
    for d0 in bar_diameters:
        d = num(d0, "bar diameter", 1e-5, 1)
        a = np.pi * d * d / 4
        need = max(2, int(np.ceil(As / a)), int(np.ceil(w / hi)) + 1)
        spacing = w / (need - 1)
        if lo <= spacing <= hi and need * a <= r1 * w * h:
            options.append({"diameter_m": d, "bar_count": need, "spacing_m": spacing, "provided_area_m2": need * a})
    return plain(
        {
            "required_area_m2": As,
            "options": sorted(options, key=lambda r: r["provided_area_m2"]),
            "scope": "One-way moment equilibrium, explicit minimum/maximum ratios and spacing assumptions. Excludes cover, anchorage, crack control and slab code design.",
        }
    )
