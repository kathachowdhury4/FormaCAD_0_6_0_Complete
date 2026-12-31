"""Restricted, versioned steel/concrete strength calculation clauses.
Implementation does not certify full standard compliance or project design.
AISC 360-16 D2/E1/E3; ACI 318-19 21.2.2 and 22.2.2.4, SI interpretation.
"""

import typing as _sl_typing

import math
from kernels.structures.schema import require, num

AISC_SOURCE = "https://www.aisc.org/globalassets/aisc/publications/standards/a360-16-spec-and-commentary_march-2021.pdf"
ACI_SOURCE = "ACI 318-19 Sections 21.2.2 and 22.2.2.4"


def aisc360_16_axial(
    area_gross: "float | int",
    area_effective_net: "float | int",
    Fy: "float | int",
    Fu: "float | int",
    E: "float | int",
    r_y: "float | int",
    r_z: "float | int",
    Lc_y: "float | int",
    Lc_z: "float | int",
    axial_force: "float | int",
    method: "_sl_typing.Any",
    non_slender_confirmed: "_sl_typing.Any",
    torsional_buckling_excluded: "_sl_typing.Any",
) -> "_sl_typing.Any":
    A = num(area_gross, "gross area", 1e-10, 1e3)
    Ae = num(area_effective_net, "effective net area", 1e-10, A)
    fy = num(Fy, "Fy", 1e6, 1e9)
    fu = num(Fu, "Fu", fy, 2e9)
    E = num(E, "E", 1e10, 1e12)
    ry = num(r_y, "radius y", 1e-5, 100)
    rz = num(r_z, "radius z", 1e-5, 100)
    ly = num(Lc_y, "effective length y", 1e-4, 1e4)
    lz = num(Lc_z, "effective length z", 1e-4, 1e4)
    N = num(axial_force, "signed axial force")
    require(method in ("LRFD", "ASD"), "Load basis must explicitly be LRFD or ASD")
    require(
        type(non_slender_confirmed) is bool and type(torsional_buckling_excluded) is bool,
        "Applicability flags must be booleans",
    )
    tension_yield = A * fy
    tension_rupture = Ae * fu
    result = {
        "edition": "ANSI/AISC 360-16",
        "source": AISC_SOURCE,
        "method": method,
        "axial_force_N": N,
        "excluded_checks": [
            "Connection and block shear strength",
            "Combined forces and flexure",
            "Fatigue",
            "System stability analysis and load combination verification",
        ],
    }
    if N >= 0:
        cap = min(
            tension_yield * (0.9 if method == "LRFD" else 1 / 1.67),
            tension_rupture * (0.75 if method == "LRFD" else 1 / 2.0),
        )
        result.update(
            clause="D2",
            nominal_yield_N=tension_yield,
            nominal_rupture_N=tension_rupture,
            resistance_N=cap,
            utilization=N / cap,
        )
    else:
        require(
            non_slender_confirmed and torsional_buckling_excluded,
            "E3 requires independent nonslender classification and exclusion of torsional/flexural-torsional governing limit state",
        )
        vals = []
        for axis, L, r in (("y", ly, ry), ("z", lz, rz)):
            slender = L / r
            Fe = math.pi**2 * E / slender**2
            ratio = fy / Fe
            stress = fy * 0.658**ratio if ratio <= 2.25 else 0.877 * Fe
            vals.append(
                {
                    "axis": axis,
                    "slenderness": slender,
                    "elastic_stress_pa": Fe,
                    "critical_stress_pa": stress,
                    "clause": "E3-2" if ratio <= 2.25 else "E3-3",
                    "nominal_N": A * stress,
                }
            )
        cap = min(v["nominal_N"] for v in vals) * (0.9 if method == "LRFD" else 1 / 1.67)
        result.update(clause="E3", axes=vals, resistance_N=cap, utilization=-N / cap)
        result["excluded_checks"] += [
            "Local slender-element reduction",
            "Torsional and flexural-torsional buckling",
        ]
    result.update(
        status="exceeded" if result["utilization"] > 1 else "within_selected_clause",
        scope="Selected edition axial-only resistance calculation. User confirms applicability, effective lengths and load basis. No full steel code compliance or certification.",
    )
    return result


def aci318_19_rectangular_flexure(
    width: "float | int",
    effective_depth: "float | int",
    steel_area: "float | int",
    fc: "float | int",
    Fy: "float | int",
    Es: "float | int",
    factored_moment: "float | int",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    b = num(width, "width", 0.01, 100)
    d = num(effective_depth, "effective depth", 0.01, 100)
    A = num(steel_area, "single-layer tension steel area", 1e-9, b * d * 0.1)
    fc = num(fc, "concrete cylinder strength", 17e6, 100e6)
    fy = num(Fy, "reinforcement yield", 200e6, 690e6)
    es = num(Es, "reinforcement E", 150e9, 250e9)
    M = num(factored_moment, "positive factored moment", 0, 1e15)
    beta = max(0.65, min(0.85, 0.85 - 0.05 * (fc / 1e6 - 28) / 7))
    a = A * fy / (0.85 * fc * b)
    c = a / beta
    require(c < d, "Section outside singly reinforced tension-controlled branch")
    strain = 0.003 * (d - c) / c
    threshold = fy / es + 0.003
    require(
        strain >= threshold,
        "Section not tension controlled; other strength reduction and strain compatibility checks required",
    )
    nominal = A * fy * (d - a / 2)
    available = 0.9 * nominal
    return {
        "edition": "ACI 318-19",
        "source": ACI_SOURCE,
        "beta1": beta,
        "stress_block_depth_m": a,
        "neutral_axis_m": c,
        "tension_strain": strain,
        "tension_control_threshold": threshold,
        "nominal_moment_Nm": nominal,
        "factored_resistance_Nm": available,
        "utilization": M / available,
        "status": "exceeded" if M > available else "within_selected_clause",
        "excluded_checks": [
            "Minimum longitudinal steel",
            "Shear and torsion",
            "Anchorage and detailing",
            "Serviceability",
            "Axial force",
            "Seismic ductility and load combinations",
        ],
        "scope": "Single-layer singly reinforced rectangular nonprestressed section, positive flexure, tension-controlled branch, specified cylindrical concrete strength. Partial strength calculation only.",
    }
