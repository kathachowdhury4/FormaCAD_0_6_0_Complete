"""Unilateral uniaxial crack/crush damage with fracture-energy regularized tension.
History-dependent degradation, unloading/reloading through damaged origin."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, vector
from kernels.structures.engine import plain


def concrete_cycle(
    strains: "_sl_typing.Any",
    E: "float | int",
    ft: "float | int",
    fc: "float | int",
    tensile_fracture_energy: "float | int",
    characteristic_length: "float | int",
    peak_compression_strain: "float | int",
    ultimate_compression_strain: "float | int",
) -> "_sl_typing.Any":
    E = num(E, "E", 1e5, 1e13)
    ft = num(ft, "tensile strength", 1, 1e10)
    fc = num(fc, "compressive strength", ft, 1e11)
    gf = num(tensile_fracture_energy, "fracture energy J/m²", 1e-5, 1e6)
    L = num(characteristic_length, "crack band size", 1e-6, 100)
    ep = num(peak_compression_strain, "compression peak", 1e-6, 0.05)
    eu = num(ultimate_compression_strain, "compression ultimate", ep, 0.2, True)
    require(E * ep >= fc, "Peak compression strain incompatible with initial modulus")
    require(isinstance(strains, list) and 1 <= len(strains) <= 10000, "Strain path required")
    ee = vector(strains, len(strains), "strain", -0.2, 0.2)
    e0 = ft / E
    ef = e0 + gf / (ft * L)
    kt = kc = 0.0
    dt = dc = 0.0
    rows = []
    _previous = 0.0
    _stored = 0.0
    damage_diss = 0.0

    def tensile(e: "_sl_typing.Any") -> "_sl_typing.Any":
        return E * e if e <= e0 else ft * np.exp(-(e - e0) / (ef - e0))

    def compression(e: "_sl_typing.Any") -> "_sl_typing.Any":
        if e <= ep:
            # Rational curve with exact initial slope and peak value.
            r = e / ep
            n = E * ep / fc
            if abs(n - 1) < 1e-8:
                return E * e
            return fc * n * r / (n - 1 + r**n) if n >= 2 else min(E * e, fc)
        return fc * max(0, (eu - e) / (eu - ep))

    for e in ee:
        odt, odc = dt, dc
        if e >= 0:
            kt = max(kt, e)
            dt = max(dt, 0.0 if kt == 0 else 1 - tensile(kt) / (E * kt))
            d = dt
        else:
            kc = max(kc, -e)
            dc = max(dc, 0.0 if kc == 0 else 1 - compression(kc) / (E * kc))
            d = dc
        d = float(np.clip(d, 0, 1))
        stress = (1 - d) * E * e
        # Incremental damage dissipation at held strain; not total path work integral.
        damage_diss += 0.5 * E * e * e * (max(0, dt - odt) if e >= 0 else max(0, dc - odc))
        rows.append(
            {
                "strain": e,
                "stress_pa": stress,
                "tension_damage": dt,
                "compression_damage": dc,
                "secant_modulus_pa": (1 - d) * E,
                "stored_energy_density_J_m3": 0.5 * stress * e,
                "incremental_damage_dissipation_J_m3": damage_diss,
            }
        )
    return plain(
        {
            "history": rows,
            "cracking_strain": e0,
            "softening_characteristic_strain": ef - e0,
            "scope": "Uniaxial unilateral scalar damage and exponential tension softening calibrated by crack-band size; no multiaxial failure, plastic strain or code design.",
        }
    )
