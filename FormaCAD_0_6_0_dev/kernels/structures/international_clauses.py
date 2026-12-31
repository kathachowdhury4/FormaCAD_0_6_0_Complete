"""Selected versioned formulae; intentionally not complete code conformance."""

import typing as _sl_typing

import math
from kernels.structures.schema import require, num

IS456 = "IS 456:2000 cl. 38.1, Annex G"
IS800 = "IS 800:2007 cl. 6.2, 6.3.1, 7.1.2.1"
EC3 = "EN 1993-1-1:2005 cl. 6.3.1.1–6.3.1.2"
EC2 = "EN 1992-1-1:2004 cl. 3.1.7, 6.1"


def _finish(
    edition: "_sl_typing.Any",
    clause: "_sl_typing.Any",
    capacity: "_sl_typing.Any",
    demand: "_sl_typing.Any",
    details: "_sl_typing.Any",
    excluded: "_sl_typing.Any",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    return {
        "edition": edition,
        "clause": clause,
        "resistance": capacity,
        "demand": demand,
        "utilization": demand / capacity,
        "status": "exceeded" if demand > capacity else "within_selected_clause",
        "excluded_checks": excluded,
        **details,
        "scope": "Restricted edition-specific strength computation; not complete design-code compliance. Independent review of applicability and design actions is required.",
    }


def _chi(lam: "_sl_typing.Any", alpha: "_sl_typing.Any") -> "_sl_typing.Any":
    if lam <= 0.2:
        return 1.0
    phi = 0.5 * (1 + alpha * (lam - 0.2) + lam * lam)
    return min(1.0, 1 / (phi + math.sqrt(max(0.0, phi * phi - lam * lam))))


def _compression(
    A: "_sl_typing.Any",
    fy: "_sl_typing.Any",
    E: "_sl_typing.Any",
    ry: "_sl_typing.Any",
    rz: "_sl_typing.Any",
    Ly: "_sl_typing.Any",
    Lz: "_sl_typing.Any",
    curves: "_sl_typing.Any",
    curve_y: "_sl_typing.Any",
    curve_z: "_sl_typing.Any",
    gamma: "_sl_typing.Any",
) -> "tuple[_sl_typing.Any, ...]":
    require(curve_y in curves and curve_z in curves, "Explicit supported buckling curves required")
    rows = []
    for axis, r, L, c in (("y", ry, Ly, curve_y), ("z", rz, Lz, curve_z)):
        r = num(r, "radius", 1e-6, 100)
        L = num(L, "effective length", 1e-5, 1e5)
        ncr = math.pi**2 * E * A * (r / L) ** 2
        lam = math.sqrt(A * fy / ncr)
        chi = _chi(lam, curves[c])
        rows.append(
            {
                "axis": axis,
                "curve": c,
                "elastic_critical_force_N": ncr,
                "relative_slenderness": lam,
                "reduction": chi,
                "resistance_N": chi * A * fy / gamma,
            }
        )
    return min(a["resistance_N"] for a in rows), rows


def is800_2007_compression(
    area: "float | int",
    Fy: "float | int",
    E: "float | int",
    r_y: "_sl_typing.Any",
    r_z: "_sl_typing.Any",
    L_y: "_sl_typing.Any",
    L_z: "_sl_typing.Any",
    curve_y: "_sl_typing.Any",
    curve_z: "_sl_typing.Any",
    compression_force: "float | int",
    non_slender_confirmed: "_sl_typing.Any",
    torsional_buckling_excluded: "_sl_typing.Any",
) -> "_sl_typing.Any":
    require(
        non_slender_confirmed is True and torsional_buckling_excluded is True,
        "Nonslender section and exclusion of torsional buckling must be independently confirmed",
    )
    A = num(area, "area", 1e-10, 1e3)
    fy = num(Fy, "Fy", 1e6, 1e9)
    E = num(E, "E", 1e10, 1e12)
    N = num(compression_force, "compression force", 0, 1e15)
    cap, rows = _compression(
        A, fy, E, r_y, r_z, L_y, L_z, {"a": 0.21, "b": 0.34, "c": 0.49, "d": 0.76}, curve_y, curve_z, 1.1
    )
    return _finish(
        "IS 800:2007",
        "7.1.2.1",
        cap,
        N,
        {"axes": rows, "unit": "N", "gamma_m0": 1.1},
        [
            "Section classification and buckling curve selection",
            "Local, torsional and flexural-torsional buckling",
            "Combined loading",
            "System stability and detailing",
        ],
    )


def is800_2007_plate_tension(
    gross_area: "float | int",
    net_area: "float | int",
    Fy: "float | int",
    Fu: "float | int",
    tension_force: "float | int",
    plate_confirmed: "_sl_typing.Any",
) -> "_sl_typing.Any":
    require(plate_confirmed is True, "Only plate tension branch supported")
    A = num(gross_area, "gross area", 1e-10, 1e3)
    An = num(net_area, "net area", 1e-10, A)
    fy = num(Fy, "Fy", 1e6, 1e9)
    fu = num(Fu, "Fu", fy, 2e9)
    N = num(tension_force, "tension force", 0, 1e15)
    y = A * fy / 1.1
    r = 0.9 * An * fu / 1.25
    return _finish(
        "IS 800:2007",
        "6.2 / 6.3.1",
        min(y, r),
        N,
        {"yield_resistance_N": y, "rupture_resistance_N": r, "unit": "N"},
        ["Block shear", "Connection strength", "Shear lag of other shapes", "Combined loading and fatigue"],
    )


def ec3_2005_compression(
    area: "float | int",
    Fy: "float | int",
    E: "float | int",
    r_y: "_sl_typing.Any",
    r_z: "_sl_typing.Any",
    L_y: "_sl_typing.Any",
    L_z: "_sl_typing.Any",
    curve_y: "_sl_typing.Any",
    curve_z: "_sl_typing.Any",
    gamma_M1: "float | int",
    compression_force: "float | int",
    section_class: "_sl_typing.Any",
    torsional_buckling_excluded: "_sl_typing.Any",
) -> "_sl_typing.Any":
    require(
        type(section_class) is int and section_class in (1, 2, 3) and torsional_buckling_excluded is True,
        "Class 1–3 and exclusion of critical torsional mode required",
    )
    A = num(area, "area", 1e-10, 1e3)
    fy = num(Fy, "Fy", 1e6, 1e9)
    E = num(E, "E", 1e10, 1e12)
    g = num(gamma_M1, "National Annex gamma_M1", 0.5, 3)
    N = num(compression_force, "compression force", 0, 1e15)
    cap, rows = _compression(
        A,
        fy,
        E,
        r_y,
        r_z,
        L_y,
        L_z,
        {"a0": 0.13, "a": 0.21, "b": 0.34, "c": 0.49, "d": 0.76},
        curve_y,
        curve_z,
        g,
    )
    return _finish(
        "EN 1993-1-1:2005",
        "6.3.1",
        cap,
        N,
        {"axes": rows, "unit": "N", "gamma_M1": g},
        [
            "National Annex verification",
            "Section classification and curve selection",
            "Torsional and local buckling",
            "Interaction and connections",
        ],
    )


def is456_2000_flexure(
    width: "float | int",
    effective_depth: "float | int",
    steel_area: "float | int",
    fck: "float | int",
    Fy: "float | int",
    factored_moment: "float | int",
) -> "_sl_typing.Any":
    b = num(width, "width", 0.01, 100)
    d = num(effective_depth, "depth", 0.01, 100)
    A = num(steel_area, "steel area", 1e-9, 0.1 * b * d)
    fc = num(fck, "cube strength", 20e6, 55e6)
    fy = num(Fy, "Fy", 250e6, 500e6)
    M = num(factored_moment, "positive factored moment", 0, 1e15)
    require(fy in (250e6, 415e6, 500e6), "Supported grade: Fe250, Fe415, Fe500")
    limit = {250e6: 0.53, 415e6: 0.48, 500e6: 0.46}[fy]
    x = 0.87 * fy * A / (0.36 * fc * b)
    require(x / d <= limit + 1e-12, "Outside singly reinforced limiting neutral-axis depth")
    cap = 0.87 * fy * A * (d - 0.42 * x)
    return _finish(
        "IS 456:2000",
        "38.1 / Annex G",
        cap,
        M,
        {"neutral_axis_m": x, "limiting_neutral_axis_m": limit * d, "unit": "Nm"},
        [
            "Minimum and maximum reinforcement",
            "Shear, torsion, anchorage",
            "Serviceability",
            "Ductile detailing and load combinations",
        ],
    )


def ec2_2004_flexure(
    width: "float | int",
    effective_depth: "float | int",
    steel_area: "float | int",
    fck: "float | int",
    Fyk: "float | int",
    Es: "float | int",
    alpha_cc: "float | int",
    gamma_c: "float | int",
    gamma_s: "float | int",
    neutral_axis_ratio_limit: "float | int",
    factored_moment: "float | int",
) -> "_sl_typing.Any":
    b = num(width, "width", 0.01, 100)
    d = num(effective_depth, "depth", 0.01, 100)
    A = num(steel_area, "steel area", 1e-9, 0.1 * b * d)
    fc = num(fck, "cylinder strength", 20e6, 50e6)
    fy = num(Fyk, "Fyk", 400e6, 600e6)
    es = num(Es, "Es", 150e9, 250e9)
    ac = num(alpha_cc, "alpha_cc", 0.5, 1.0)
    gc = num(gamma_c, "gamma_c", 1, 3)
    gs = num(gamma_s, "gamma_s", 1, 3)
    lim = num(neutral_axis_ratio_limit, "supplied ductility limit", 0.01, 0.8)
    M = num(factored_moment, "positive factored moment", 0, 1e15)
    fcd = ac * fc / gc
    fyd = fy / gs
    x = A * fyd / (0.8 * b * fcd)
    strain = 0.0035 * (d - x) / x
    require(x / d <= lim and strain >= fyd / es, "Outside yielding and supplied ductility branch")
    return _finish(
        "EN 1992-1-1:2004",
        "3.1.7 / 6.1",
        A * fyd * (d - 0.4 * x),
        M,
        {"neutral_axis_m": x, "steel_strain": strain, "fcd_pa": fcd, "fyd_pa": fyd, "unit": "Nm"},
        [
            "National Annex verification",
            "Reinforcement detailing/minima",
            "Shear, torsion, axial force",
            "Serviceability and seismic design",
        ],
    )
