"""Milling force coefficients from measurements, and feed limits along a path."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, integer, vector, digest

NAMES = ("ktc", "krc", "kac", "kte", "kre", "kae")


def _basis(c):
    """Mean force (feed x, normal y, axial z) per unit coefficient; helix averages out over a full pitch."""
    N = integer(c["flutes"], "flutes", 1, 60)
    b = number(c["axial_depth_mm"], "axial depth", 1e-3, 500)
    fz = number(c["feed_per_tooth_mm"], "feed per tooth", 1e-4, 5)
    p0, p1 = (math.radians(x) for x in vector(c["engagement_deg"], 2, "engagement", 0, 180))
    require(p0 < p1, "Engagement range")
    x, w = np.polynomial.legendre.leggauss(24)
    p = (p1 - p0) / 2 * x + (p0 + p1) / 2
    w = w * (p1 - p0) / 2 * N * b / (2 * math.pi)
    s, co = np.sin(p), np.cos(p)
    h = fz * s
    B = np.zeros((3, 6))
    for k, g in ((0, h), (3, np.ones_like(h))):
        B[0, k] = -(w * g * co).sum()
        B[0, k + 1] = -(w * g * s).sum()
        B[1, k] = (w * g * s).sum()
        B[1, k + 1] = -(w * g * co).sum()
        B[2, k + 2] = (w * g).sum()
    return B


def calibrate_forces(tests, holdout_fraction=0.25, seed=0, max_condition=1e4):
    """Least squares for cutting and edge coefficients with held-out tests and error limits."""
    require(isinstance(tests, list) and 6 <= len(tests) <= 5000, "At least six tests are needed")
    B = np.array([_basis(t) for t in tests])
    Y = np.array([vector(t["mean_force_N"], 3, "mean force", -1e6, 1e6) for t in tests])
    n = len(tests)
    k = max(2, round(n * number(holdout_fraction, "holdout", 0.1, 0.5)))
    order = np.random.default_rng(integer(seed, "seed", 0, 2**31)).permutation(n)
    ho, tr = order[:k], order[k:]
    fit = lambda i: np.linalg.lstsq(B[i].reshape(-1, 6), Y[i].reshape(-1), rcond=None)[0]
    A = B[tr].reshape(-1, 6)
    S = np.linalg.norm(A, axis=0)
    require(np.all(S > 0), "Tests do not excite every coefficient")
    cond = float(np.linalg.cond(A / S))
    if cond > max_condition:
        return {
            "status": "not_identifiable",
            "condition": cond,
            "advice": "use at least three different feeds per tooth",
        }
    c = fit(tr)
    res = Y[tr] - B[tr] @ c
    dof = max(1, res.size - 6)
    cov = np.linalg.inv(A.T @ A) * (res**2).sum() / dof
    sd = np.sqrt(np.diag(cov))
    err = Y[ho] - B[ho] @ c
    scale = np.sqrt((Y[ho] ** 2).mean())
    full = fit(np.arange(n))
    rng = lambda f: [float(min(f(t) for t in tests)), float(max(f(t) for t in tests))]
    return {
        "status": "calibrated",
        "coefficients": dict(zip(NAMES, map(float, full))),
        "standard_error": dict(zip(NAMES, map(float, sd))),
        "condition": cond,
        "holdout_tests": int(k),
        "holdout_error_ratio": float(np.sqrt((err**2).mean()) / scale),
        "fit_error_N": float(np.sqrt((res**2).mean())),
        "valid_range": {
            "feed_per_tooth_mm": rng(lambda t: t["feed_per_tooth_mm"]),
            "axial_depth_mm": rng(lambda t: t["axial_depth_mm"]),
            "cutting_speed_m_min": rng(lambda t: number(t["cutting_speed_m_min"], "cutting speed", 0.1, 1e4)),
            "engagement_span_deg": rng(lambda t: t["engagement_deg"][1] - t["engagement_deg"][0]),
        },
        "tests_sha256": digest(tests),
        "flutes": tests[0]["flutes"],
    }


def cut_state(
    coefficients, feed_per_tooth_mm, axial_depth_mm, engagement_deg, flutes, diameter_mm, rpm, helix_deg=30, steps=360
):
    """Forces over one turn with helix lag; peak, mean, torque and power."""
    c = [coefficients[k] for k in NAMES]
    D = diameter_mm
    p0, p1 = (math.radians(x) for x in engagement_deg)
    nz = max(4, min(60, math.ceil(axial_depth_mm / (D * 0.02))))
    z = (np.arange(nz) + 0.5) * axial_depth_mm / nz
    dz = axial_depth_mm / nz
    t = np.arange(steps) * 2 * math.pi / steps
    p = (
        t[:, None, None]
        + 2 * math.pi * np.arange(flutes)[None, :, None] / flutes
        - 2 * math.tan(math.radians(helix_deg)) / D * z[None, None]
    ) % (2 * math.pi)
    on = (p >= p0) & (p <= p1)
    h = feed_per_tooth_mm * np.sin(p)
    Ft = (c[0] * h + c[3]) * dz * on
    Fr = (c[1] * h + c[4]) * dz * on
    Fa = (c[2] * h + c[5]) * dz * on
    Fx = (-Ft * np.cos(p) - Fr * np.sin(p)).sum((1, 2))
    Fy = (Ft * np.sin(p) - Fr * np.cos(p)).sum((1, 2))
    T = Ft.sum((1, 2)) * D / 2000
    return {
        "peak_xy_N": float(np.hypot(Fx, Fy).max()),
        "peak_y_N": float(np.abs(Fy).max()),
        "mean_N": [float(Fx.mean()), float(Fy.mean()), float(Fa.sum((1, 2)).mean())],
        "mean_torque_Nm": float(T.mean()),
        "peak_torque_Nm": float(T.max()),
        "power_kW": float(T.mean() * 2 * math.pi * rpm / 60000),
    }


def tool_deflection(force_N, sections, young_GPa, holder_stiffness_N_um=None):
    """Tip deflection and highest bending stress of a stepped round cantilever, load at the tip."""
    E = young_GPa * 1e3
    x = 0.0
    d = 0.0
    s = 0.0
    for q in sections:
        L, D = number(q["length_mm"], "length", 0.01, 2000), number(q["diameter_mm"], "diameter", 0.05, 1000)
        I = math.pi * D**4 / 64
        d += force_N * ((x + L) ** 3 - x**3) / (3 * E * I)
        x += L
        s = max(s, force_N * x * D / 2 / I)
    return d + (force_N / holder_stiffness_N_um / 1000 if holder_stiffness_N_um else 0), s


def chip_temperature(
    calibration, state_kte, fz, vc_m_min, density, heat_capacity, conductivity, shear_angle_deg=30, rake_deg=5
):
    """Mean shear plane temperature rise (moving heat source with Boothroyd's partition)."""
    kt, kr = calibration["ktc"], calibration["krc"]
    v = vc_m_min / 60
    ph, a = math.radians(shear_angle_deg), math.radians(rake_deg)
    h = fz / 1000
    fs = (kt * math.cos(ph) - kr * math.sin(ph)) * 1e6 * h
    vs = v * math.cos(a) / math.cos(ph - a)
    qs = max(fs * vs, 0)
    R = density * heat_capacity * v * h / conductivity
    0.15 * math.log(27.5 / (R * math.tan(ph))) if R * math.tan(ph) <= 27.5 else 0
    beta = min(
        1,
        max(
            0,
            0.5 - 0.35 * math.log10(max(R * math.tan(ph), 1e-9))
            if 0.04 <= R * math.tan(ph) <= 10
            else 0.3 - 0.15 * math.log10(R * math.tan(ph))
            if R * math.tan(ph) > 10
            else 1,
        ),
    )
    return qs * (1 - beta) / (density * heat_capacity * v * h)


def feed_schedule(calibration, segments, tool, rpm, limits, material=None, max_holdout_error=0.15, min_feed_ratio=0.2):
    """Highest calibrated feed for every path segment within force, deflection, stress, power, torque and heat limits.

    segments: length_mm, axial_depth_mm, engagement_deg [start,end]. Segments outside the calibrated range are refused.
    """
    require(calibration.get("status") == "calibrated", "A successful calibration is needed")
    require(calibration["holdout_error_ratio"] <= max_holdout_error, "Held-out error is too large for use")
    R = calibration["valid_range"]
    N = integer(tool["flutes"], "flutes", 1, 60)
    D = number(tool["diameter_mm"], "diameter", 0.05, 1000)
    rpm = number(rpm, "rpm", 1, 1e6)
    vc = math.pi * D * rpm / 1000
    C = calibration["coefficients"]
    out = []
    keys = {"force_N", "deflection_mm", "stress_MPa", "power_kW", "torque_Nm", "temperature_K"}
    require(set(limits) <= keys and limits, "Unknown limit")
    inr = lambda v, k: R[k][0] * (1 - 1e-3) <= v <= R[k][1] * (1 + 1e-3)
    margin = 1 + calibration["holdout_error_ratio"]

    def judge(fz, s):
        q = cut_state(C, fz, s["axial_depth_mm"], s["engagement_deg"], N, D, rpm, tool.get("helix_deg", 30))
        F = q["peak_xy_N"] * margin
        d, st = tool_deflection(F, tool["sections"], tool.get("young_GPa", 600), tool.get("holder_stiffness_N_um"))
        v = {
            "force_N": F,
            "deflection_mm": d,
            "stress_MPa": st,
            "power_kW": q["power_kW"] * margin,
            "torque_Nm": q["peak_torque_Nm"] * margin,
        }
        if "temperature_K" in limits:
            require(material, "Material data needed for the heat limit")
            v["temperature_K"] = chip_temperature(
                C,
                None,
                fz,
                vc,
                material["density_kg_m3"],
                material["heat_capacity_J_kgK"],
                material["conductivity_W_mK"],
                material.get("shear_angle_deg", 30),
                material.get("rake_deg", 5),
            )
        return v

    for i, s in enumerate(segments):
        span = s["engagement_deg"][1] - s["engagement_deg"][0]
        why = []
        if span > 0 and not inr(vc, "cutting_speed_m_min"):
            why.append("cutting speed")
        if span > 0 and not inr(s["axial_depth_mm"], "axial_depth_mm"):
            why.append("axial depth")
        if span > R["engagement_span_deg"][1] * (1 + 1e-9):
            why.append("engagement")
        lo, hi = R["feed_per_tooth_mm"]
        if why:
            out.append({"segment": i, "status": "outside_calibration", "quantities": why})
            continue
        if span <= 0:
            out.append({"segment": i, "status": "air", "feed_mm_min": None})
            continue
        ok = lambda v: all(v[k] <= limits[k] for k in limits)
        if not ok(judge(lo, s)):
            v = judge(lo, s)
            out.append(
                {
                    "segment": i,
                    "status": "no_safe_feed",
                    "governs": max(limits, key=lambda k: v[k] / limits[k]),
                    "values": v,
                }
            )
            continue
        a, b = lo, hi
        if ok(judge(hi, s)):
            a = hi
        else:
            for _ in range(30):
                m = (a + b) / 2
                if ok(judge(m, s)):
                    a = m
                else:
                    b = m
        v = judge(a, s)
        out.append(
            {
                "segment": i,
                "status": "planned",
                "feed_per_tooth_mm": a,
                "feed_mm_min": a * N * rpm,
                "governs": max(limits, key=lambda k: v[k] / limits[k]) if a < hi else "calibrated feed range",
                "values": v,
                "time_s": s.get("length_mm", 0) / (a * N * rpm) * 60,
            }
        )
    return {
        "segments": out,
        "usable": all(q["status"] in ("planned", "air") for q in out),
        "cutting_time_s": sum(q.get("time_s", 0) for q in out),
        "cutting_speed_m_min": vc,
        "margin_from_holdout": margin,
        "qualified_for_machine": False,
        "scope": "measured coefficients inside their tested range only; chatter and wear are checked by separate workflows",
    }
