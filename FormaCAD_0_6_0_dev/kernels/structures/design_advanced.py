"""Independent design mechanics. Explicit material resistances and assumptions.
These routines are not substitutes for jurisdiction-specific limit-state design."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import num, require, vector, items
from kernels.structures.engine import plain


def steel_stability(
    E: "float | int",
    G: "float | int",
    Iweak: "float | int",
    J: "float | int",
    Cw: "float | int",
    L: "float | int",
    section_modulus: "float | int",
    fy: "float | int",
    moment: "float | int" = 0.0,
    moment_gradient: "float | int" = 1.0,
    compression: "float | int" = 0.0,
    area: "float | int" = None,
    buckling_reduction: "float | int" = 1.0,
) -> "_sl_typing.Any":
    E = num(E, "E", 1e3, 1e14)
    G = num(G, "G", 1e3, 1e14)
    I = num(Iweak, "weak inertia", 1e-15, 1e8)
    J = num(J, "torsional constant", 1e-15, 1e8)
    Cw = num(Cw, "warping constant", 0, 1e12)
    L = num(L, "unbraced length", 1e-4, 1e5)
    S = num(section_modulus, "modulus", 1e-12, 1e8)
    fy = num(fy, "yield stress", 1, 1e12)
    C1 = num(moment_gradient, "moment factor", 0.1, 5)
    M = num(moment, "moment")
    N = num(compression, "compression", 0, 1e15)
    chi = num(buckling_reduction, "user reduction", 1e-6, 1)
    Pcr = np.pi**2 * E * I / L**2
    Mcr = C1 * np.sqrt(Pcr * (G * J + np.pi**2 * E * Cw / L**2))
    My = fy * S
    capacity = chi * min(My, Mcr)
    axial = Pcr if area is None else min(Pcr, fy * num(area, "area", 1e-12, 1e5))
    return plain(
        {
            "elastic_critical_moment_Nm": Mcr,
            "section_yield_moment_Nm": My,
            "elastic_euler_force_N": Pcr,
            "dimensionless_ltb_slenderness": np.sqrt(My / Mcr),
            "bending_screen_ratio": abs(M) / capacity,
            "compression_screen_ratio": N / (axial * chi),
            "linear_interaction_screen": abs(M) / capacity + N / (axial * chi),
            "moment_amplification": 1 / (1 - N / Pcr) if N < Pcr else None,
            "scope": "Doubly symmetric prismatic beam, fork-supported uniform section, load through shear centre; elastic LTB and supplied reduction only.",
        }
    )


def plate_local_buckling(
    width: "float | int",
    thickness: "float | int",
    E: "float | int",
    nu: "float | int",
    fy: "float | int",
    buckling_coefficient: "float | int",
    applied_stress: "float | int" = 0.0,
) -> "_sl_typing.Any":
    b = num(width, "clear flat width", 1e-6, 1e4)
    t = num(thickness, "thickness", 1e-7, b)
    E = num(E, "E", 1e3, 1e14)
    nu = num(nu, "nu", -0.95, 0.49)
    fy = num(fy, "yield", 1, 1e12)
    k = num(buckling_coefficient, "plate coefficient", 0.01, 100)
    p = num(applied_stress, "compression", 0, 1e12)
    sig = k * np.pi**2 * E / (12 * (1 - nu**2)) * (t / b) ** 2
    lam = np.sqrt(fy / sig)
    return plain(
        {
            "plate_slenderness": b / t,
            "elastic_critical_stress_pa": sig,
            "normalized_slenderness": lam,
            "elastic_buckling_before_yield": sig < fy,
            "elastic_screen_ratio": p / min(sig, fy),
            "scope": "Uniform compression flat plate elastic bifurcation. Coefficient must reflect edge and stress conditions; no effective-width or code classification claim.",
        }
    )


def shear_torsion_truss(
    shear: "float | int",
    torsion: "float | int",
    web_width: "float | int",
    effective_depth: "float | int",
    lever_arm: "float | int",
    closed_area: "float | int",
    closed_perimeter: "float | int",
    steel_design_stress: "float | int",
    concrete_strut_limit: "float | int",
    angle_deg: "float | int" = 45.0,
    concrete_shear_resistance: "float | int" = 0.0,
) -> "_sl_typing.Any":
    V = abs(num(shear, "V"))
    T = abs(num(torsion, "T"))
    b = num(web_width, "web", 1e-5, 1e3)
    d = num(effective_depth, "depth", 1e-5, 1e3)
    z = num(lever_arm, "lever", 1e-5, d)
    Ak = num(closed_area, "enclosed area", 1e-8, 1e5)
    u = num(closed_perimeter, "perimeter", 1e-5, 1e5)
    fy = num(steel_design_stress, "design steel stress", 1, 1e12)
    fc = num(concrete_strut_limit, "user compression strut limit", 1, 1e12)
    a = num(angle_deg, "strut angle", 15, 75) * np.pi / 180
    Vc = num(concrete_shear_resistance, "provided concrete shear resistance", 0, 1e15)
    cot = 1 / np.tan(a)
    tan = np.tan(a)
    shear_rate = max(0, V - Vc) / (z * fy * cot)
    torsion_rate = T / (2 * Ak * fy * cot)
    teff = Ak / u
    strut_V = V * (cot + tan) / (b * z)
    strut_T = T * (cot + tan) / (2 * Ak * teff)
    return plain(
        {
            "shear_stirrup_total_leg_area_per_spacing_m": shear_rate,
            "torsion_single_leg_area_per_spacing_m": torsion_rate,
            "two_leg_combined_area_per_spacing_m": shear_rate + 2 * torsion_rate,
            "torsion_longitudinal_steel_area_m2": T * u * cot / (2 * Ak * fy),
            "combined_strut_stress_pa": strut_V + strut_T,
            "strut_screen_ratio": (strut_V + strut_T) / fc,
            "scope": "Space-truss equilibrium with supplied effective section and material resistances; no code minima, anchorage or ductile detailing.",
        }
    )


def cracked_section(
    width: "float | int",
    height: "float | int",
    depth: "float | int",
    steel_area: "float | int",
    concrete_E: "float | int",
    steel_E: "float | int",
    moment: "float | int",
    tensile_strength: "float | int",
    steel_stress_limit: "float | int" = None,
) -> "_sl_typing.Any":
    b = num(width, "width", 1e-5, 1e3)
    h = num(height, "height", 1e-5, 1e3)
    d = num(depth, "effective depth", 1e-5, h)
    As = num(steel_area, "steel area", 1e-10, b * h * 0.2)
    Ec = num(concrete_E, "concrete E", 1e4, 1e13)
    Es = num(steel_E, "steel E", 1e4, 1e14)
    M = abs(num(moment, "sagging moment"))
    fr = num(tensile_strength, "tensile strength", 1, 1e11)
    n = Es / Ec
    x = (-n * As + np.sqrt((n * As) ** 2 + 2 * b * n * As * d)) / b
    Ig = b * h**3 / 12
    Icr = b * x**3 / 3 + n * As * (d - x) ** 2
    Mcr = fr * Ig / (h / 2)
    # Explicit interpolation rule, not a jurisdiction claim.
    ratio = min(1, Mcr / max(M, 1e-30))
    Ieff = min(Ig, ratio**3 * Ig + (1 - ratio**3) * Icr)
    stress = n * M * (d - x) / Icr if M > Mcr else n * M * max(0, d - h / 2) / Ig
    return plain(
        {
            "neutral_axis_m": x,
            "gross_I_m4": Ig,
            "cracked_I_m4": Icr,
            "effective_I_m4": Ieff,
            "cracking_moment_Nm": Mcr,
            "steel_stress_pa": stress,
            "effective_curvature_per_m": M / (Ec * Ieff),
            "steel_stress_screen": (
                None if steel_stress_limit is None else stress / num(steel_stress_limit, "steel stress limit", 1, 1e12)
            ),
            "scope": "Singly reinforced rectangle, elastic transformed section, optional interpolation after cracking; no creep/shrinkage, bond slip or code deflection compliance.",
        }
    )


def crack_opening(
    crack_spacing: "float | int",
    steel_strain: "float | int",
    concrete_mean_strain: "float | int",
    limit: "float | int" = None,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    s = num(crack_spacing, "effective crack spacing", 1e-6, 10)
    es = num(steel_strain, "steel mean strain", -1, 1)
    ec = num(concrete_mean_strain, "concrete mean strain", -1, 1)
    w = s * max(0, es - ec)
    return {
        "opening_m": w,
        "limit_ratio": None if limit is None else w / num(limit, "user opening limit", 1e-9, 1),
        "scope": "Kinematic strain difference; crack spacing supplied from a separate verified bond law.",
    }


def punching_perimeter(
    perimeter: "_sl_typing.Any",
    effective_depth: "float | int",
    vertical_force: "float | int",
    moment_x: "float | int" = 0.0,
    moment_y: "float | int" = 0.0,
    shear_resistance: "float | int" = None,
) -> "_sl_typing.Any":
    # Integrate a polygonal control perimeter and solve a linear shear flow field.
    P = np.array([vector(p, 2, "perimeter point") for p in items(perimeter, "perimeter", 100, 3)])
    d = num(effective_depth, "effective depth", 1e-5, 1e3)
    V = num(vertical_force, "vertical")
    Mx = num(moment_x, "Mx")
    My = num(moment_y, "My")
    H = np.zeros((3, 3))
    segments = []
    for a, b in zip(P, np.roll(P, -1, axis=0), strict=False):
        L = np.linalg.norm(b - a)
        require(L > 1e-9, "Zero length perimeter edge")
        segments.append(L)
        for t, w in ((0.2113248654, 0.5), (0.7886751346, 0.5)):
            x, y = (1 - t) * a + t * b
            q = np.array([1, y, -x])
            H += w * L * np.outer(q, q)
    require(np.linalg.matrix_rank(H) == 3, "Degenerate control perimeter")
    coeff = np.linalg.solve(H, [V, Mx, My])
    flows = np.column_stack([np.ones(len(P)), P[:, 1], -P[:, 0]]) @ coeff
    stress = flows / d
    maximum = np.max(abs(stress))
    return plain(
        {
            "length_m": sum(segments),
            "mean_stress_pa": V / (sum(segments) * d),
            "vertex_stress_pa": stress,
            "maximum_absolute_stress_pa": maximum,
            "moment_transfer_residual": H @ coeff - [V, Mx, My],
            "capacity_screen": (
                None
                if shear_resistance is None
                else maximum / num(shear_resistance, "supplied shear resistance", 1, 1e12)
            ),
            "scope": "Linear perimeter shear flow with full moment transfer; not code punching perimeter selection or moment-transfer factors.",
        }
    )


def prestressed_section(
    area: "float | int",
    inertia: "float | int",
    top_distance: "float | int",
    bottom_distance: "float | int",
    prestress: "float | int",
    eccentricity: "float | int",
    external_axial: "float | int",
    external_moment: "float | int",
    compression_limit: "float | int" = None,
    tension_limit: "float | int" = None,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    A = num(area, "area", 1e-10, 1e5)
    I = num(inertia, "I", 1e-15, 1e10)
    ct = num(top_distance, "top", 1e-6, 1e4)
    cb = num(bottom_distance, "bottom", 1e-6, 1e4)
    P = num(prestress, "compression prestress", 0, 1e15)
    e = num(eccentricity, "signed eccentricity", -cb, ct)
    N = num(external_axial, "external tension positive")
    M = num(external_moment, "external moment")
    axial = N - P
    m = M - P * e
    top = axial / A + m * ct / I
    bottom = axial / A - m * cb / I
    return {
        "top_stress_pa": top,
        "bottom_stress_pa": bottom,
        "net_axial_N": axial,
        "net_moment_Nm": m,
        "compression_screen": (
            None if compression_limit is None else max(0, -min(top, bottom)) / num(compression_limit, "limit", 1, 1e12)
        ),
        "tension_screen": (
            None if tension_limit is None else max(0, top, bottom) / num(tension_limit, "limit", 1, 1e12)
        ),
        "scope": "Uncracked elastic section; tension positive, positive moment increases top tension; no ultimate or transfer-length code check.",
    }
