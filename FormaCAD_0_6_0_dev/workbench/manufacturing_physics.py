"""Constant-direction multimode chatter and transient cutting heat balance."""

import math
import numpy as np
from scipy.linalg import solve_banded
from .core import require, number, integer, vector


def multimode_chatter(
    modes, directional_cutting_matrix, teeth, frequency_range_hz, frequency_samples=200, lobe_count=8
):
    require(1 <= len(modes) <= 30, "Modal count")
    dim = len(modes[0]["direction"])
    require(dim in (2, 3), "Direction dimension")
    C = np.array([vector(r, dim, "cutting matrix N/mm2", -1e12, 1e12) for r in directional_cutting_matrix])
    require(C.shape == (dim, dim), "Cutting matrix dimensions")
    data = []
    for m in modes:
        u = np.array(vector(m["direction"], dim, "modal direction", -1e3, 1e3))
        norm = np.linalg.norm(u)
        require(norm > 0, "Zero modal direction")
        data.append(
            (
                number(m["frequency_hz"], "frequency", 0.01, 1e6),
                number(m["damping_ratio"], "damping", 1e-5, 0.99),
                number(m["stiffness_n_mm"], "stiffness", 1e-6, 1e12),
                np.outer(u, u) / norm**2,
            )
        )
    Z = integer(teeth, "teeth", 1, 100)
    n = integer(frequency_samples, "samples", 20, 2000)
    L = integer(lobe_count, "lobes", 1, 40)
    lo, hi = vector(frequency_range_hz, 2, "frequency bounds", 0.01, 1e6)
    require(hi > lo, "Frequency range")
    rows = []
    for f in np.linspace(lo, hi, n):
        H = np.zeros((dim, dim), complex)
        for fn, z, k, A in data:
            r = f / fn
            H += A / (k * complex(1 - r * r, 2 * z * r))
        eigen = np.linalg.eigvals(H @ C)
        for value in eigen:
            if value.real >= -1e-15:
                continue
            depth = -1 / (2 * value.real)
            unit = 1 + 1 / (depth * value)
            phase = (-np.angle(unit)) % (2 * math.pi)
            for l in range(L):
                T = (phase + 2 * math.pi * l) / (2 * math.pi * f)
                if T <= 1e-12:
                    continue
                residual = abs(1 + depth * value * (1 - np.exp(-2j * math.pi * f * T)))
                rows.append(
                    {
                        "frequency_hz": float(f),
                        "lobe": l,
                        "rpm": float(60 / (Z * T)),
                        "depth_mm": float(depth),
                        "characteristic_residual": float(residual),
                    }
                )
    return {
        "points": rows,
        "sample_count": len(rows),
        "max_characteristic_residual": max((r["characteristic_residual"] for r in rows), default=0.0),
        "scope": "sampled multimode constant directional delay model; not time-periodic milling or certified operating envelope",
        "release_authorized": False,
    }


def cutting_heat_slabs(
    force_n, speed_m_s, contact_area_m2, tool_fraction, tool, workpiece, dt_s, steps, ambient_K=293.15
):
    power = number(force_n, "cutting force", 0, 1e9) * number(speed_m_s, "cutting speed", 0, 1e5)
    area = number(contact_area_m2, "contact area", 1e-12, 1e3)
    frac = number(tool_fraction, "tool heat fraction", 0, 1)
    dt = number(dt_s, "time step", 1e-8, 1e5)
    count = integer(steps, "steps", 1, 5000)
    T0 = number(ambient_K, "ambient temperature", 1, 5000)

    def slab(p, share):
        n = integer(p["cells"], "thermal cells", 2, 500)
        length = number(p["length_m"], "length", 1e-7, 100)
        k = number(p["conductivity"], "conductivity", 1e-6, 1e6)
        c = number(p["volumetric_capacity"], "heat capacity", 1, 1e10)
        h = number(p.get("convection", 0), "convection", 0, 1e8)
        dx = length / n
        cap = c * area * dx
        conduct = k * area / dx
        # Effective conductance of half-cell and ambient convection in series.
        loss = area / (dx / (2 * k) + 1 / h) if h else 0.0
        diag = np.full(n, cap / dt + 2 * conduct)
        diag[0] -= conduct
        diag[-1] += loss - conduct
        band = np.zeros((3, n))
        band[1] = diag
        band[0, 1:] = -conduct
        band[2, :-1] = -conduct
        theta = np.zeros(n)
        rejected = 0.0
        history = []
        for step in range(count):
            rhs = cap / dt * theta
            rhs[0] += power * share
            theta = solve_banded((1, 1), band, rhs)
            rejected += dt * loss * theta[-1]
            history.append(float(T0 + theta[0]))
        supplied = power * share * count * dt
        stored = float(cap * theta.sum())
        return {
            "temperature_K": theta + T0,
            "surface_cell_history_K": history,
            "input_J": supplied,
            "stored_J": stored,
            "ambient_loss_J": float(rejected),
            "energy_residual_J": float(supplied - stored - rejected),
        }

    return {
        "tool": slab(tool, frac),
        "workpiece": slab(workpiece, 1 - frac),
        "cutting_power_W": power,
        "scope": "1D implicit finite-volume two independent slabs, supplied partition; no chip evolution or coupled contact calibration",
        "release_authorized": False,
    }
