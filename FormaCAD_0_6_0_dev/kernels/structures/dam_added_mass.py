"""Flexural wall with user-defined depth-dependent hydrodynamic added mass."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.schema import require, num, integer
from kernels.structures.engine import plain


def dam_added_mass(
    height: "float | int",
    thickness: "float | int",
    width: "float | int",
    E: "float | int",
    solid_density: "float | int",
    water_depth: "float | int",
    water_density: "float | int",
    added_mass_coefficient: "float | int",
    ground_acceleration: "float | int" = 0.0,
    elements: "int" = 40,
    mode_count: "int" = 4,
) -> "_sl_typing.Any":
    H = num(height, "height", 0.01, 1000)
    t = num(thickness, "thickness", 1e-4, 100)
    b = num(width, "width", 1e-4, 1000)
    E = num(E, "E", 1e4, 1e13)
    rho = num(solid_density, "solid density", 1, 1e6)
    hw = num(water_depth, "water depth", 0, H)
    rw = num(water_density, "water density", 0, 1e6)
    C = num(added_mass_coefficient, "added mass coefficient", 0, 10)
    acc = num(ground_acceleration, "base acceleration")
    n = integer(elements, "elements", 4, 200)
    m = integer(mode_count, "modes", 1, 20)
    require(m < 2 * n, "Too many modes")
    l = H / n
    EI = E * b * t**3 / 12
    K = np.zeros((2 * (n + 1),) * 2)
    Md = K.copy()
    Ma = K.copy()
    Fa = np.zeros(len(K))
    Fd = Fa.copy()
    gx, gw = np.polynomial.legendre.leggauss(6)
    ke = (
        EI
        / l**3
        * np.array(
            [
                [12, 6 * l, -12, 6 * l],
                [6 * l, 4 * l * l, -6 * l, 2 * l * l],
                [-12, -6 * l, 12, -6 * l],
                [6 * l, 2 * l * l, -6 * l, 4 * l * l],
            ]
        )
    )
    total = 0.0
    for i in range(n):
        ix = np.arange(2 * i, 2 * i + 4)
        K[np.ix_(ix, ix)] += ke
        # Split at waterline; integrate the square-root profile on wetted interval.
        cuts = sorted(set([0.0, 1.0, float(np.clip((hw - i * l) / l, 0, 1))]))
        for a, c in zip(cuts, cuts[1:], strict=False):
            for x, w in zip(gx, gw, strict=False):
                u = a + (c - a) * (x + 1) / 2
                z = (i + u) * l
                N = np.array(
                    [
                        1 - 3 * u * u + 2 * u**3,
                        l * (u - 2 * u * u + u**3),
                        3 * u * u - 2 * u**3,
                        l * (-u * u + u**3),
                    ]
                )
                dv = w * l * (c - a) / 2
                dry = rho * b * t
                wet = C * rw * b * np.sqrt(hw * max(0, hw - z))
                Md[np.ix_(ix, ix)] += dry * np.outer(N, N) * dv
                Ma[np.ix_(ix, ix)] += wet * np.outer(N, N) * dv
                Fa[ix] -= acc * wet * N * dv
                Fd[ix] -= acc * dry * N * dv
                total += wet * dv
    free = np.arange(2, len(K))
    Kf = K[np.ix_(free, free)]
    md = Md[np.ix_(free, free)]
    mw = md + Ma[np.ix_(free, free)]
    dry, _ = linalg.eigh(Kf, md, subset_by_index=[0, m - 1])
    wet, vs = linalg.eigh(Kf, mw, subset_by_index=[0, m - 1])
    require(min(wet) > 0, "Modal instability")
    u = np.zeros(len(K))
    u[free] = linalg.solve(Kf, (Fd + Fa)[free], assume_a="pos")
    reaction = K @ u - Fd - Fa
    modes = []
    for v in vs.T:
        z = np.zeros(len(K))
        z[free] = v
        z /= max(1e-20, np.max(abs(z[::2])))
        modes.append(z[::2])
    return plain(
        {
            "height_stations_m": np.linspace(0, H, n + 1),
            "dry_frequencies_hz": np.sqrt(dry) / (2 * np.pi),
            "wet_frequencies_hz": np.sqrt(wet) / (2 * np.pi),
            "wet_mode_shapes": modes,
            "added_mass_kg": total,
            "analytic_added_mass_kg": 2 / 3 * C * rw * b * hw**2,
            "pseudo_static_displacement_m": u[::2],
            "base_reaction_N": reaction[0],
            "base_moment_Nm": reaction[1],
            "scope": "Elastic prismatic wall cantilever with prescribed square-root hydrodynamic mass distribution and quasi-static base inertia. No compressible fluid domain, reservoir radiation, nonlinear dam-foundation coupling or seismic certification.",
        }
    )
