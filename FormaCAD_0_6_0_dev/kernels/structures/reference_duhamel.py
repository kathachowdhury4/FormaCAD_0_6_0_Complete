"""Unmodified duhamel function extracted from user CFDE civil/dynamics.py;
module wrapper avoids unrelated upgrade-registration side effects."""

import math
import numpy as np


def duhamel(p, dt, m, k, z=0.05) -> np.ndarray:
    """Exact piecewise-linear recurrence (Chopra Table 5.2.1)."""
    wn = math.sqrt(k / m)
    wd = wn * math.sqrt(1 - z * z)
    e = math.exp(-z * wn * dt)
    s, c = math.sin(wd * dt), math.cos(wd * dt)
    A = e * (z / math.sqrt(1 - z * z) * s + c)
    B = e * s / wd
    C = (
        1
        / k
        * (
            2 * z / (wn * dt)
            + e * (((1 - 2 * z * z) / (wd * dt) - z / math.sqrt(1 - z * z)) * s - (1 + 2 * z / (wn * dt)) * c)
        )
    )
    D = 1 / k * (1 - 2 * z / (wn * dt) + e * ((2 * z * z - 1) / (wd * dt) * s + 2 * z / (wn * dt) * c))
    A2 = -e * (wn / math.sqrt(1 - z * z) * s)
    B2 = e * (c - z / math.sqrt(1 - z * z) * s)
    C2 = 1 / k * (-1 / dt + e * ((wn / math.sqrt(1 - z * z) + z / (dt * math.sqrt(1 - z * z))) * s + 1 / dt * c))
    D2 = 1 / (k * dt) * (1 - e * (z / math.sqrt(1 - z * z) * s + c))
    u = np.zeros(len(p))
    v = np.zeros(len(p))
    for i in range(len(p) - 1):
        u[i + 1] = A * u[i] + B * v[i] + C * p[i] + D * p[i + 1]
        v[i + 1] = A2 * u[i] + B2 * v[i] + C2 * p[i] + D2 * p[i + 1]
    return u
