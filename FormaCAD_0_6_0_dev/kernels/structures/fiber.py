"""Discretized fiber sections. Explicit constitutive input; no code safety factors.
Cyclic steel via return mapping, optional monotonic compression-only parabola
with cutoff (unregularized section material, not continuum damage)."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, vector, items, integer
from kernels.structures.nonlinear import law
from kernels.structures.engine import plain


class Fibers:
    def __init__(self, fibers: "_sl_typing.Any") -> "None":
        self.rows = []
        for f in items(fibers, "fibers", 10000, 1):
            A = num(f["area"], "area", 1e-12, 1e4)
            y = num(f["y"], "y", -100, 100)
            z = num(f["z"], "z", -100, 100)
            mat = f["material"]
            typ = mat.get("type", "steel")
            require(typ in ("steel", "compression_parabola", "elastic"), "Material type")
            E = num(mat["E"], "E", 1e3, 1e13)
            if typ == "steel":
                p = (
                    num(mat["fy"], "yield", 1, 1e12),
                    num(mat.get("Hiso", 0), "Hiso", 0, 1e13),
                    num(mat.get("Hkin", 0), "Hkin", 0, 1e13),
                )
            elif typ == "compression_parabola":
                p = (
                    num(mat["fc"], "compressive strength", 1, 1e12),
                    num(mat["peak_strain"], "peak strain", 1e-7, 0.1),
                    num(mat["ultimate_strain"], "ultimate strain", 1e-6, 0.2),
                )
                require(p[2] > p[1], "Ultimate strain must exceed peak")
            else:
                p = ()
            self.rows.append((A, np.array([1, z, -y]), typ, E, p))

    def initial(self) -> "list[_sl_typing.Any]":
        return [(0.0, 0.0) for r in self.rows]

    def response(self, deformation: "_sl_typing.Any", state: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        f = np.zeros(3)
        k = np.zeros((3, 3))
        updated = []
        rows = []
        for (A, b, typ, E, p), st in zip(self.rows, state, strict=False):
            e = b @ deformation
            require(abs(e) < 0.2, "Section strain range exceeded")
            if typ == "steel":
                s, t, new = law(e, E, *p, st)
            elif typ == "elastic":
                s, t, new = E * e, E, st
            else:
                fc, peak, ult = p
                x = -e
                if x <= 0:
                    s = t = 0.0
                elif x <= peak:
                    s = -fc * (2 * x / peak - (x / peak) ** 2)
                    t = 2 * fc / peak * (1 - x / peak)
                elif x <= ult:
                    s = -fc * (ult - x) / (ult - peak)
                    t = -fc / (ult - peak)
                else:
                    s = t = 0.0
                new = st
            f += A * s * b
            k += A * t * np.outer(b, b)
            updated.append(new)
            rows.append([e, s])
        return f, k, updated, rows


def fiber_history(fibers: "_sl_typing.Any", history: "_sl_typing.Any") -> "_sl_typing.Any":
    sy = Fibers(fibers)
    st = sy.initial()
    out = []
    for r in items(history, "section deformation history", 2000, 1):
        q = np.array(vector(r, 3, "axial strain, ky, kz", -10, 10))
        f, k, st, rows = sy.response(q, st)
        out.append({"generalized_strains": q, "resultants_N_Nm": f, "tangent": k, "fiber_strain_stress": rows})
    return plain(
        {
            "history": out,
            "scope": "Discrete fibers, prescribed generalized strains. Steel path-dependent, compression parabola memoryless. No reinforced concrete design approval.",
        }
    )


def interaction_surface(
    fibers: "_sl_typing.Any",
    ultimate_compression: "float | int",
    ultimate_tension: "float | int",
    angles: "int" = 36,
    strain_steps: "int" = 40,
) -> "_sl_typing.Any":
    sy = Fibers(fibers)
    ec = num(ultimate_compression, "compression limit", 1e-6, 0.1)
    et = num(ultimate_tension, "tension limit", 1e-6, 0.1)
    n = integer(angles, "angles", 4, 180)
    m = integer(strain_steps, "strain steps", 4, 150)
    P = np.array([r[1][1:] for r in sy.rows])
    rows = []
    for angle in np.linspace(0, 2 * np.pi, n, endpoint=False):
        axis = np.array([np.cos(angle), np.sin(angle)])
        x = P @ axis
        span = x.max() - x.min()
        require(span > 1e-8, "Fibers do not span section")
        for alpha in np.linspace(0, 1, m):
            # Sample two strain-limited edges in deformation space; do not assert convex capacity envelope.
            for emin, emax in [(-ec, -ec + alpha * (ec + et)), (-ec + alpha * (ec + et), et)]:
                k = (emax - emin) / span
                q = np.r_[emin - k * x.min(), k * axis]
                f, _, _, _ = sy.response(q, sy.initial())
                rows.append({"angle_rad": angle, "strain": q, "resultants_N_Nm": f})
    return plain(
        {
            "points": rows,
            "scope": "Sampled strain-compatible biaxial resultant points from user-supplied material laws and strain limits; not factored code capacity or convex design envelope",
        }
    )
