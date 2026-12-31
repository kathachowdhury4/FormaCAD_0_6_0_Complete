"""MEMS process emulation and device physics: process decks, CMP, metrology, variation, actuators and sensors."""

from __future__ import annotations

import math

import numpy as np

EPS0 = 8.854e-12


def process_deck(steps: list, z0=None, nx=200, width=100e-6) -> dict:
    """2-D cross-section emulation. steps: dicts {op: deposit|etch|pattern|planarise, ...}. Profile = top surface
    height per column plus a material stack per column."""
    x = np.linspace(0, width, nx)
    top = np.zeros(nx) if z0 is None else np.array(z0, float)
    stack = [[] for _ in range(nx)]
    mask = np.zeros(nx, bool)
    log = []
    for s in steps:
        op = s["op"]
        if op == "pattern":
            mask = np.zeros(nx, bool)
            for a, b in s["open"]:
                mask |= (x >= a) & (x <= b)
        elif op == "deposit":
            t = s["t"]
            conf = s.get("conformality", 1.0)
            slope = np.abs(np.gradient(top, x))
            dt = t * (conf + (1 - conf) / np.sqrt(1 + slope**2))
            top = top + dt
            for i in range(nx):
                stack[i].append((s["material"], float(dt[i])))
        elif op == "etch":
            depth = s["depth"]
            sel = s.get("selectivity", {})
            for i in np.where(mask)[0]:
                rem = depth
                while rem > 1e-15 and stack[i]:
                    mat, th = stack[i][-1]
                    if mat in s.get("stop_on", []):
                        break
                    r = 1.0 / sel.get(mat, 1.0)
                    take = min(th, rem * r)
                    stack[i][-1] = (mat, th - take)
                    top[i] -= take
                    rem -= take / r
                    if stack[i][-1][1] <= 1e-15:
                        stack[i].pop()
            if s.get("isotropic"):
                k = max(1, int(depth / (x[1] - x[0])))
                grown = mask.copy()
                for _ in range(k):
                    grown |= np.roll(grown, 1) | np.roll(grown, -1)
                mask = grown
        elif op == "planarise":
            top = cmp(top, x, s.get("removal", 0.5e-6))["profile"]
        log.append((op, float(top.max()), float(top.min())))
    return {"x": x, "top": top, "stack": stack, "log": log}


def cmp(profile, x, removal, pattern_density=None, length=50e-6) -> dict:
    """Preston-type CMP with effective pattern density (planarisation length filter): local removal rate
    ~ 1 / rho_eff for raised areas."""
    p = np.asarray(profile, float)
    dx = x[1] - x[0]
    raised = p > np.median(p)
    rho = pattern_density if pattern_density is not None else raised.astype(float)
    w = max(1, int(length / dx))
    ker = np.ones(w) / w
    rho_eff = np.clip(np.convolve(rho, ker, mode="same"), 0.05, 1.0)
    rate = np.where(raised, 1 / rho_eff, 0.2)
    out = p - removal * rate / rate.max()
    return {"profile": out, "step_height_before": float(np.ptp(p)), "step_height_after": float(np.ptp(out))}


def metrology(profile, x, noise=2e-9, seed=0) -> dict:
    """Virtual profilometer / ellipsometer: step height, line width (half-height), roughness."""
    rng = np.random.default_rng(seed)
    m = np.asarray(profile) + rng.normal(0, noise, len(profile))
    half = (m.max() + m.min()) / 2
    above = m > half
    edges = np.where(np.diff(above.astype(int)) != 0)[0]
    cd = float(x[edges[1]] - x[edges[0]]) if len(edges) >= 2 else 0.0
    return {
        "step_height": float(np.percentile(m, 95) - np.percentile(m, 5)),
        "critical_dimension": cd,
        "Rq": float(np.std(m - np.convolve(m, np.ones(9) / 9, "same"))),
    }


def variation(fn, nominal: dict, sigma: dict, n=2000, seed=0, spec=None) -> dict:
    rng = np.random.default_rng(seed)
    vals = np.array(
        [fn(**{k: v + (rng.normal(0, sigma[k]) if k in sigma else 0) for k, v in nominal.items()}) for _ in range(n)]
    )
    out = {"mean": float(vals.mean()), "std": float(vals.std()), "samples": vals}
    if spec:
        out["yield"] = float(np.mean((vals >= spec[0]) & (vals <= spec[1])))
    return out


def pull_in(k, A, g0) -> dict:
    V = math.sqrt(8 * k * g0**3 / (27 * EPS0 * A))
    return {"V_pi": V, "x_pi": g0 / 3}


def static_deflection(V, k, A, g0) -> float:
    """Stable root of k x = eps A V^2 / (2 (g0 - x)^2) below pull-in (Newton)."""
    x = 0.0
    for _ in range(100):
        f = k * x - EPS0 * A * V * V / (2 * (g0 - x) ** 2)
        df = k - EPS0 * A * V * V / (g0 - x) ** 3
        x -= f / df
    return x


def resonator(E, rho, L, w, t, bc="clamped-clamped", mode=1, stress=0.0) -> float:
    lam = {"clamped-clamped": [4.730, 7.853, 10.996], "cantilever": [1.875, 4.694, 7.855]}[bc][mode - 1]
    I = w * t**3 / 12
    A = w * t
    f0 = lam**2 / (2 * math.pi * L * L) * math.sqrt(E * I / (rho * A))
    return f0 * math.sqrt(1 + 0.2949 * stress * L * L / (E * t * t)) if bc == "clamped-clamped" else f0


def squeeze_film(mu, L, w, g, p_a=101325.0, f=None) -> dict:
    """Rectangular plate squeeze-film damping (Blech): c = 96 mu L w^3 / (pi^4 g^3) * correction(beta); squeeze number."""
    beta = w / L
    corr = 1 - 0.6 * beta
    c = 0.42 * mu * L * w**3 / g**3 * corr
    out = {"c": c}
    if f:
        sigma = 12 * mu * w * w * 2 * math.pi * f / (p_a * g * g)
        out["squeeze_number"] = sigma
    return out


def thermal_actuator(L, gap_hot_cold, alpha, dT, E=160e9) -> float:
    """U-shaped (hot-arm/cold-arm) actuator tip deflection, beam-theory estimate: delta = 3 alpha dT L^2 / (4 g)."""
    return 3 * alpha * dT * L * L / (4 * gap_hot_cold)


def capacitance(A, g, fringe=True, w=None) -> float:
    C = EPS0 * A / g
    if fringe and w:
        C *= 1 + g / (math.pi * w) * (1 + math.log(2 * math.pi * w / g))  # Palmer correction
    return C


def piezoresistor(stress_l, stress_t, pi_l=71.8e-11, pi_t=-66.3e-11, R0=5e3) -> dict:
    dR = R0 * (pi_l * stress_l + pi_t * stress_t)
    return {"dR": dR, "dR_R": dR / R0}


def yield_analysis(fn, nominal, sigma, spec, n=5000):
    return variation(fn, nominal, sigma, n=n, spec=spec)["yield"]


def verify() -> dict:
    out = {}
    deck = process_deck(
        [
            {"op": "deposit", "material": "oxide", "t": 1e-6},
            {"op": "pattern", "open": [(40e-6, 60e-6)]},
            {"op": "etch", "depth": 1e-6, "stop_on": []},
            {"op": "deposit", "material": "poly", "t": 0.5e-6, "conformality": 0.7},
        ]
    )
    out["trench_depth"] = float(deck["top"].max() - deck["top"][100])
    c = cmp(np.r_[np.zeros(50), np.full(50, 1e-6), np.zeros(100)], np.linspace(0, 100e-6, 200), 0.8e-6)
    out["cmp_reduction"] = c["step_height_after"] / c["step_height_before"]
    pi = pull_in(1.0, (100e-6) ** 2, 2e-6)
    out["V_pi"] = pi["V_pi"]
    x = static_deflection(0.99 * pi["V_pi"], 1.0, (100e-6) ** 2, 2e-6)
    out["x_near_pi"] = x / 2e-6
    out["f_cc"] = resonator(160e9, 2330, 200e-6, 10e-6, 2e-6)
    out["C"] = capacitance((100e-6) ** 2, 2e-6)
    v = variation(lambda g, k: pull_in(k, 1e-8, g)["V_pi"], {"g": 2e-6, "k": 1.0}, {"g": 0.05e-6}, n=500, spec=(5, 7))
    out["yield"] = v["yield"]
    pr = piezoresistor(10e6, 0)
    out["dR_R"] = pr["dR_R"]
    out["pass"] = (
        abs(out["trench_depth"] - 1e-6) < 2e-7
        and out["cmp_reduction"] < 0.8
        and abs(out["x_near_pi"] - 1 / 3) < 0.1
        and abs(out["V_pi"] - math.sqrt(8 * 1.0 * 8e-18 / (27 * EPS0 * 1e-8))) < 1e-9
        and 1e5 < out["f_cc"] < 1e7
        and abs(out["C"] - EPS0 * 1e-8 / 2e-6) < 1e-20
        and 0 <= out["yield"] <= 1
        and abs(out["dR_R"] - 71.8e-11 * 10e6) < 1e-12
    )
    return out


def _register_upgrades():
    from kernels.engineering.civil.upgrades import Upgrade, register

    def ref_c(c):  # 2-D conformal-map reference (parallel strip over ground, Palmer exact form with both edges)
        return (
            EPS0
            * c["w"]
            / c["g"]
            * (1 + c["g"] / (math.pi * c["w"]) + c["g"] / (math.pi * c["w"]) * math.log(2 * math.pi * c["w"] / c["g"]))
        )

    cases = [{"w": w, "g": g} for w in (5e-6, 20e-6, 100e-6) for g in (1e-6, 2e-6, 4e-6)]
    register(
        Upgrade(
            "MEMS-U1",
            "MEMS process and device",
            "capacitance per unit length of a parallel-plate electrode",
            lambda c: EPS0 * c["w"] / c["g"],
            lambda c: (
                EPS0
                * c["w"]
                / c["g"]
                * (1 + c["g"] / (math.pi * c["w"]) * (1 + math.log(2 * math.pi * c["w"] / c["g"])))
            ),
            ref_c,
            cases,
            "F/m",
            "parallel plate (no fringing)",
            "fringe-field corrected capacitance",
            "Narrow electrodes with comparable gaps have strong fringing fields.",
        )
    )

    def ref_f(c):  # reference: FD eigenvalue of the stressed Euler beam (clamped-clamped)
        n = 200
        L = c["L"]
        h = L / (n + 1)
        E, rho, w, t, S = 160e9, 2330.0, 10e-6, 2e-6, c["stress"]
        I, A = w * t**3 / 12, w * t
        D4 = (
            np.diag(np.full(n, 6.0))
            + np.diag(np.full(n - 1, -4.0), 1)
            + np.diag(np.full(n - 1, -4.0), -1)
            + np.diag(np.ones(n - 2), 2)
            + np.diag(np.ones(n - 2), -2)
        )
        D4[0, 0] = D4[-1, -1] = 7.0
        D2 = np.diag(np.full(n, 2.0)) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)
        K = E * I / h**4 * D4 + S * A / h**2 * D2
        return math.sqrt(np.linalg.eigvalsh(K / (rho * A))[0]) / (2 * math.pi)

    rc = [{"L": L, "stress": s} for L in (150e-6, 300e-6) for s in (0.0, 20e6, 80e6)]
    register(
        Upgrade(
            "MEMS-U2",
            "MEMS process and device",
            "resonant frequency of a stressed clamped-clamped beam",
            lambda c: resonator(160e9, 2330, c["L"], 10e-6, 2e-6),
            lambda c: resonator(160e9, 2330, c["L"], 10e-6, 2e-6, stress=c["stress"]),
            ref_f,
            rc,
            "Hz",
            "stress-free beam formula",
            "residual-stress corrected frequency",
            "Residual film stress stiffens the beam. Reference: finite-difference eigenvalue of the beam with axial load.",
        )
    )


_register_upgrades()
