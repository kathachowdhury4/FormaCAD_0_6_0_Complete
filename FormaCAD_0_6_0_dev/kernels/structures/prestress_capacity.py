"""Bonded prestressed concrete strain compatibility and moment-curvature path."""

import typing as _sl_typing

import numpy as np
from scipy.optimize import brentq
from kernels.structures.schema import require, num, integer, vector, items
from kernels.structures.engine import plain


def prestressed_capacity(
    width: "float | int",
    depth: "float | int",
    concrete_strength: "float | int",
    peak_compression_strain: "float | int",
    ultimate_compression_strain: "float | int",
    bars: "_sl_typing.Any",
    tendons: "_sl_typing.Any",
    target_axial: "float | int",
    curvatures: "_sl_typing.Any",
    subdivisions: "int" = 200,
) -> "_sl_typing.Any":
    b = num(width, "width", 1e-5, 100)
    h = num(depth, "depth", 1e-5, 100)
    fc = num(concrete_strength, "concrete strength", 1, 1e12)
    ep = num(peak_compression_strain, "peak strain", 1e-6, 0.1)
    eu = num(ultimate_compression_strain, "ultimate strain", ep, 0.2, True)
    N = num(target_axial, "target axial")
    n = integer(subdivisions, "concrete strips", 20, 4000)
    z = (np.arange(n) + 0.5) * h / n - h / 2
    A = b * h / n
    steel = []
    for kind, rows in (("reinforcement", bars), ("prestress", tendons)):
        for p in items(rows, kind, 500):
            zz = num(p["z"], "steel z", -h / 2, h / 2)
            aa = num(p["area"], "area", 1e-10, b * h)
            E = num(p["E"], "steel E", 1e4, 1e13)
            fy = num(p["fy"], "yield", 1, 1e12)
            fu = num(p.get("fu", fy), "ultimate", fy, 1e12)
            hard = num(p.get("hardening", 0.0), "hardening", 0, E)
            pre = num(p.get("prestrain", 0.0), "prestress prestrain", 0, 0.05) if kind == "prestress" else 0.0
            lim = num(p["ultimate_strain"], "steel ultimate strain", fy / E, 0.2, True)
            require(pre < lim, "Prestress exceeds strain limit")
            steel.append((kind, zz, aa, E, fy, fu, hard, pre, lim))
    require(steel and any(r[0] == "prestress" for r in steel), "Prestressing tendon required")
    require(sum(r[2] for r in steel) < 0.2 * b * h, "Excessive reinforcement area")

    def concrete(e: "_sl_typing.Any") -> "_sl_typing.Any":
        x = np.maximum(-e, 0)
        return -fc * np.where(x <= ep, 2 * x / ep - (x / ep) ** 2, 1.0)

    def eval0(e: "_sl_typing.Any", k: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        eps = e + k * z
        sig = concrete(eps)
        ax = A * sig.sum()
        M = A * (z @ sig)
        rows = []
        for kind, zz, aa, E, fy, fu, H, pre, lim in steel:
            es = e + k * zz + pre
            ss = np.sign(es) * min(fu, fy + H * max(0, abs(es) - fy / E)) if abs(es) > fy / E else E * es
            # Net steel contribution replaces displaced concrete at this point.
            net = aa * (ss - float(concrete(e + k * zz)))
            ax += net
            M += net * zz
            rows.append(
                {
                    "kind": kind,
                    "z_m": zz,
                    "strain": es,
                    "stress_pa": ss,
                    "force_N": aa * ss,
                    "strain_ratio": abs(es) / lim,
                }
            )
        return ax, M, rows

    require(isinstance(curvatures, list) and 1 <= len(curvatures) <= 1000, "Curvature history")
    rows = []
    for k in vector(curvatures, len(curvatures), "curvature", -10, 10):
        low = -eu + abs(k) * h / 2
        high = 0.2 - abs(k) * h / 2
        for kind, zz, aa, E, fy, fu, H, pre, lim in steel:
            low = max(low, -lim - k * zz - pre)
            high = min(high, lim - k * zz - pre)
        if low >= high:
            rows.append({"curvature_per_m": k, "status": "strain_limit_no_solution"})
            continue
        a, _, _ = eval0(low, k)
        c, _, _ = eval0(high, k)
        if not a <= N <= c:
            rows.append({"curvature_per_m": k, "status": "axial_equilibrium_not_within_strain_limits"})
            continue
        e = brentq(lambda e, *, k=k: eval0(e, k)[0] - N, low, high, xtol=1e-13)
        ax, m, ss = eval0(e, k)
        require(abs(ax - N) < 1e-6 * max(1.0, abs(N), fc * b * h), "Prestress section axial equilibrium")
        rows.append(
            {
                "curvature_per_m": k,
                "status": "equilibrium",
                "axial_strain": e,
                "axial_N": ax,
                "moment_Nm": m,
                "concrete_extreme_strains": [e - k * h / 2, e + k * h / 2],
                "steel": ss,
                "axial_residual_N": ax - N,
            }
        )
    good = [r for r in rows if r["status"] == "equilibrium"]
    require(good, "No feasible strain states")
    return plain(
        {
            "path": rows,
            "max_abs_sampled_moment": max(good, key=lambda r: abs(r["moment_Nm"])),
            "scope": "Bonded prestress with supplied effective tendon prestrain, compression parabola-plateau concrete and capped bilinear steel, monotonic section strain compatibility. Sampled curvature states only; not design-code ultimate resistance, unbonded tendon or construction loss calculation.",
        }
    )
