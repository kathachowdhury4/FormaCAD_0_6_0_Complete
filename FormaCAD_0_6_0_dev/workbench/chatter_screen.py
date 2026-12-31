"""Single-mode regenerative machining stability boundary (offline screen)."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, integer


def regenerative_lobes(
    natural_frequency_hz,
    damping_ratio,
    modal_stiffness_n_mm,
    cutting_coefficient_n_mm2,
    teeth,
    frequency_samples=300,
    lobe_count=8,
    max_frequency_ratio=2.0,
    rpm_range=(100, 100000),
):
    """Scalar delayed cutting model with constant directional gain.

    Characteristic equation 1 + Kc*a*H(iω)*(1-exp(-iωT)) = 0.
    Marginal depth = -1/(2 Kc Re H) for Re H<0; phase is recovered from
    exp(-iωT)=1+1/(Kc*a*H). Samples map marginal depths to spindle speeds.
    Not a guarantee of stability between sampled curves or for real milling.
    """
    fn = number(natural_frequency_hz, "natural frequency", 0.01, 1e6)
    zeta = number(damping_ratio, "damping ratio", 1e-5, 0.99)
    k = number(modal_stiffness_n_mm, "modal stiffness", 1e-6, 1e12)
    kc = number(cutting_coefficient_n_mm2, "cutting coefficient", 1e-6, 1e12)
    Z = integer(teeth, "teeth", 1, 100)
    n = integer(frequency_samples, "frequency count", 20, 2000)
    lobes = integer(lobe_count, "lobe count", 1, 40)
    upper = number(max_frequency_ratio, "maximum frequency ratio", 1.001, 10)
    from .core import vector

    rlo, rhi = vector(rpm_range, 2, "RPM range", 0.01, 1e7)
    require(rlo < rhi, "RPM range")
    curves = [[] for _ in range(lobes)]
    for ratio in np.linspace(1 + 1e-5, upper, n):
        H = 1 / (k * complex(1 - ratio**2, 2 * zeta * ratio))
        depth = -1 / (2 * kc * H.real)
        unit = 1 + 1 / (kc * depth * H)
        phase = (-math.atan2(unit.imag, unit.real)) % (2 * math.pi)
        for l in range(lobes):
            delay = (phase + 2 * math.pi * l) / (2 * math.pi * fn * ratio)
            if delay <= 0:
                continue
            rpm = 60 / (Z * delay)
            if rlo <= rpm <= rhi:
                char = 1 + kc * depth * H * (1 - np.exp(-1j * 2 * math.pi * fn * ratio * delay))
                curves[l].append(
                    {
                        "rpm": rpm,
                        "critical_depth_mm": depth,
                        "chatter_frequency_hz": fn * ratio,
                        "characteristic_residual": abs(char),
                    }
                )
    all_rows = [r for c in curves for r in c]
    # Minimum scalar threshold across all frequencies follows Re(H) minimum
    # at frequency ratio sqrt(1+2*zeta); valid for the same scalar model.
    minimum = 2 * k * zeta * (1 + zeta) / kc
    return {
        "lobes": [{"index": i, "points": c} for i, c in enumerate(curves) if c],
        "sample_count": len(all_rows),
        "scalar_minimum_critical_depth_mm": minimum,
        "max_characteristic_residual": max([r["characteristic_residual"] for r in all_rows] or [0.0]),
        "scope": "single-mode constant-gain regenerative delay boundary, sampled frequencies; no multiaxis periodic milling dynamics, measured calibration or machine authorization",
        "release_authorized": False,
    }
