"""Problem-type setups for the built-in 3D solver and extraction of each client's quantity of interest.

Each supported problem type gets a reduced 3D geometry from the client's key dimensions (or the client's CAD,
voxelised, when supplied), operating conditions from the client's test runs, the physics modules the selected
model chain calls for, and the quantity of interest computed from the 3D fields. Every modelling assumption is
returned with the result. Problem types that need unsteady physics or inputs the clients did not supply are
reported as not applicable, with the reason.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from kernels.engineering.flow_core.errors import CFDError

from kernels.engineering.geometry_solver.case_spec import CaseSpec, find_input
from kernels.engineering.geometry_solver.flow3d import Flow3D, Grid3D, body_force, mean_pressure, solve_flow
from kernels.engineering.geometry_solver.physics3d import burke_schumann_T, thermal_no_rate, track_particles, transport

NOT_APPLICABLE = {
    "free-surface sloshing": "free-surface (VOF) unsteady flow: use the prepared open-source finite-volume CFD interFoam case",
    "aero-elastic": "needs the structure's stiffness and mass (not supplied); CFD-FS-01 runs once they are given",
    "aerodynamic noise": "needs unsteady surface pressure (scale-resolving run): use the prepared open-source finite-volume CFD LES case",
    "cavitation": "needs the pump/propeller geometry and a cavitation model on a rotating frame",
    "thermal comfort": "PMV needs clothing, metabolic rate and humidity (not supplied)",
    "flame stability": "blow-off is an unsteady flame-chemistry event: use the prepared open-source finite-volume CFD LES case",
    "particle collection": "needs the swirling cyclone geometry (supply CAD; the reduced geometry has no swirl)",
    "fluidisation": "bubbling beds need an unsteady two-fluid model",
}


@dataclass
class QoIResult:
    status: str  # SOLVED / NOT_APPLICABLE / FAILED
    predictions: list[float] = field(default_factory=list)
    measured: list[float] = field(default_factory=list)
    mape_pct: float | None = None
    assumptions: list[str] = field(default_factory=list)
    reason: str = ""
    checks: dict = field(default_factory=dict)


def _num(spec: CaseSpec, *names: str, default: float | None = None) -> float | None:
    for n in names:
        v = spec.properties.get(n)
        if isinstance(v, float):
            return v
        if n in spec.geometry:
            return float(spec.geometry[n])
    return default


def _fluid(spec: CaseSpec) -> tuple[float, float]:
    rho = _num(spec, "Density", default=1.2)
    mu = _num(spec, "Dynamic_Viscosity", default=1.8e-5)
    return rho, mu


def _box(n_stream: int, L: float, W: float, H: float) -> tuple[int, int, int]:
    """Cells per direction for a box, roughly isotropic, at the requested streamwise resolution."""
    h = L / n_stream
    return n_stream, max(6, min(16, round(W / h))), max(6, min(16, round(H / h)))


def _external(spec: CaseSpec, U: float, res: int, solid_mask: np.ndarray | None) -> tuple[Flow3D, float, list[str]]:
    Lb = spec.length_scale()
    Wb, Hb = spec.cross_section()
    cad = spec.cad
    if cad is not None:
        lo, hi = cad.bbox
        Lb, Wb, Hb = (float(v) for v in (hi - lo))
    span = 3 * max(Wb, Hb, 0.3 * Lb)
    L = 6 * Lb
    n = (res, max(8, res // 2), max(8, res // 2))
    g = Grid3D((L, span, span), n)
    if solid_mask is not None and solid_mask.shape == n:
        g.solid = solid_mask
        a = ["body from the supplied solid mask"]
    elif cad is not None:
        from kernels.engineering.geometry_solver.cad import CadMesh, frontal_area, voxelize

        lo, hi = cad.bbox
        centre = np.array([2.0 * Lb, span / 2, span / 2])
        shifted = CadMesh(cad.triangles - (lo + hi) / 2 + centre, cad.source)
        g.solid = voxelize(shifted, np.zeros(3), g.h, n)
        a = [f"body from the client's CAD ({spec.cad_note}), voxelised"]
        return (
            Flow3D(g, _fluid(spec)[1] / _fluid(spec)[0], U, walls="slip", turbulence=True),
            frontal_area(cad),
            a + [f"coarse screening grid {n[0]}x{n[1]}x{n[2]}, mixing-length turbulence, slip far field"],
        )
    else:
        x = (np.arange(n[0]) + 0.5) * g.h[0]
        y = (np.arange(n[1]) + 0.5) * g.h[1] - span / 2
        z = (np.arange(n[2]) + 0.5) * g.h[2] - span / 2
        g.solid = (
            (x[:, None, None] > 1.5 * Lb)
            & (x[:, None, None] < 2.5 * Lb)
            & (np.abs(y)[None, :, None] < max(Wb / 2, g.h[1]))
            & (np.abs(z)[None, None, :] < max(Hb / 2, g.h[2]))
        )
        a = [f"body reduced to a {Lb:.3g} x {Wb:.3g} x {Hb:.3g} m block (no CAD supplied)"]
    rho, mu = _fluid(spec)
    f = Flow3D(g, mu / rho, U, walls="slip", turbulence=True)
    return f, Wb * Hb, a + [f"coarse screening grid {n[0]}x{n[1]}x{n[2]}, mixing-length turbulence, slip far field"]


def _internal(spec: CaseSpec, U: float, res: int, obstacle: float = 0.0) -> tuple[Flow3D, list[str]]:
    W, H = spec.cross_section()
    L = max(spec.length_scale(), 4 * max(W, H))
    L = min(L, 12 * max(W, H))
    n = _box(res, L, W, H)
    g = Grid3D((L, W, H), n)
    a = [f"internal duct {L:.3g} x {W:.3g} x {H:.3g} m, grid {n[0]}x{n[1]}x{n[2]}"]
    if obstacle:
        i0 = n[0] // 3
        g.solid[i0 : i0 + max(1, n[0] // 12), :, : max(1, int(round(obstacle * n[2])))] = True
        a.append(f"generic internal component: {100 * obstacle:.0f}% blockage plate (no CAD supplied)")
    rho, mu = _fluid(spec)
    return Flow3D(g, mu / rho, U, walls="noslip", turbulence=True), a


def _pick_runs(spec: CaseSpec, k: int = 3) -> list[dict]:
    runs = sorted(spec.runs, key=lambda r: [v for kk, v in r.items() if not kk.startswith("_")][0])
    if len(runs) <= k:
        return runs
    return [runs[0], runs[len(runs) // 2], runs[-1]]


# ---- per-group predictors ------------------------------------------------------------------------------------------
def _aero(spec: CaseSpec, run: dict, res: int, solid: np.ndarray | None, kind: str) -> tuple[float, list[str]]:
    U = find_input(run, r"velocity") or 10.0
    rho, _ = _fluid(spec)
    if kind in ("drag", "wind"):
        f, aref, a = _external(spec, U, res, solid)
        solve_flow(f)
        if kind == "drag":
            return float(body_force(f)[0] / (0.5 * U * U * aref)), a  # kinematic force / (q/rho A)
        g = f.grid
        front = np.argmax(g.solid.any(axis=(1, 2)))
        p_face = f.p[max(front - 1, 0)][~g.solid[max(front - 1, 0)]]
        p_ref = mean_pressure(f, 0)
        return float(rho * (p_face.max() - p_ref + 0.5 * U * U) / 1000.0), a + ["peak = stagnation-face pressure"]
    f, a = _internal(spec, U, res, obstacle=0.5)
    solve_flow(f)
    if kind == "loss":
        return float((mean_pressure(f, 0) - mean_pressure(f, f.grid.n[0] - 1)) / (0.5 * U * U)), a
    u_out = f.u[0][-1]
    return float(u_out.std() / max(u_out.mean(), 1e-12) * 100), a + ["non-uniformity = std/mean of outlet velocity"]


def _multiphase(spec: CaseSpec, run: dict, res: int, kind: str) -> tuple[float, list[str]]:
    W, H = spec.cross_section()
    A = W * H
    ql = (find_input(run, r"liquid_flow") or 50.0) / 3600
    qg_std = (find_input(run, r"gas_flow") or 100.0) / 3600
    P = max(find_input(run, r"pressure_bar") or 1.0, 0.1)
    qg = qg_std / P
    alpha_in = qg / (ql + qg)
    U = (ql + qg) / A
    rho_l, mu_l = _fluid(spec)
    rho_g = _num(spec, "Second_Phase_Density", "Second_Phase_Density_or_Conductivity", default=1.2 * P)
    slip, d_b = 0.25, 0.004
    a = [
        f"drift-flux slip velocity {slip} m/s and bubble size {1000 * d_b:.0f} mm assumed (not supplied)",
        f"gas expanded to operating pressure {P:.3g} bar",
    ]
    f, aa = _internal(spec, U, res)
    f.nu = mu_l / rho_l
    solve_flow(f)
    top = kind == "separation"
    r = transport(f, mu_l / rho_l + f.nut, None, alpha_in, slip_z=slip, top_permeable=top)
    if kind == "separation":
        return float(100 * r.wall_out / max(r.inflow, 1e-30)), a + aa + ["efficiency = gas leaving via the top"]
    alpha = float(np.clip(r.phi, 0, 1).mean())
    if kind == "kla":
        kl = 2 * math.sqrt(2e-9 * slip / (math.pi * d_b))
        return float(3600 * 6 * alpha / d_b * kl), a + aa + ["k_L from Higbie penetration theory, D = 2e-9 m2/s"]
    rho_m = alpha * rho_g + (1 - alpha) * rho_l
    dp = (mean_pressure(f, 0) - mean_pressure(f, f.grid.n[0] - 1)) * rho_m
    incl = math.radians(_num(spec, "Inclination", default=0.0) or 0.0)
    dp += rho_m * 9.81 * f.grid.L[0] * math.sin(incl)
    return float(dp / 1000), a + aa + ["two-phase dp = mixture-density friction + gravity head"]


def _thermal(spec: CaseSpec, run: dict, res: int, kind: str) -> tuple[float, list[str]]:
    Q = find_input(run, r"heat_load") or 1000.0
    Tin = find_input(run, r"coolant_inlet") or 20.0
    lpm = find_input(run, r"coolant_flow") or 10.0
    rho, mu = _fluid(spec)
    gas = rho < 10
    cp = 1005.0 if gas else 4180.0
    k_f = 0.026 if gas else 0.6
    W, H = spec.cross_section()
    U = lpm / 60000 / (W * H)
    f, a = _internal(spec, U, res)
    solve_flow(f)
    g = f.grid
    alpha = k_f / (rho * cp)
    gam = alpha + f.nut / 0.9
    src = np.zeros(g.n)
    vol = float(np.prod(g.h))
    a.append(f"coolant cp {cp:.0f} J/kg K assumed")
    if kind in ("hx", "solar"):
        src[:, :, -1] = Q / (rho * cp) / (g.n[0] * g.n[1] * vol)  # heat input along the heated (top) wall
        r = transport(f, gam, src, Tin)
        T = r.phi
        if kind == "solar":
            q2 = Q / (g.L[0] * g.L[1])
            return float(T[:, :, -1].max() + q2 * g.h[2] / (2 * k_f)), a + ["receiver flux uniform on the top wall"]
        T_out = r.outflow / max(r.inflow / Tin, 1e-30) if Tin else float(T[-1].mean())
        Tw = float(T[:, :, -1].mean() + Q / (g.L[0] * g.L[1]) * g.h[2] / (2 * k_f))
        return float((T_out - Tin) / max(Tw - Tin, 1e-9)), a + ["effectiveness = (T_out - T_in)/(T_wall - T_in)"]
    # room / enclosure: heat source block on the floor
    i0, j0 = g.n[0] // 2, g.n[1] // 2
    src[i0 - 1 : i0 + 1, j0 - 1 : j0 + 1, 0:2] = Q / (rho * cp) / (8 * vol)
    T = transport(f, gam, src, Tin).phi
    fl = T[~g.solid]
    return float(np.percentile(fl, 95) - np.percentile(fl, 5)), a + [
        "non-uniformity = 95th - 5th percentile of T",
        "buoyancy not coupled in the screening run",
    ]


F_ST, LHV_CH4, LHV_CO = 0.0584, 50.0e6, 10.1e6


def _reacting(spec: CaseSpec, run: dict, res: int, kind: str) -> tuple[float, list[str]]:
    phi = find_input(run, r"equivalence") or 0.8
    T_air = (find_input(run, r"air_inlet") or 25.0) + 273.15
    mf = find_input(run, r"fuel_flow") or 0.5
    D, H = spec.cross_section()
    A = D * H
    m_air = mf / (phi * F_ST)
    rho_air = 101325 / (287 * T_air)
    U = m_air / rho_air / A
    f, a = _internal(spec, U, res)
    f.nu = 1.8e-5 / rho_air
    solve_flow(f)
    g = f.grid
    Zst = F_ST / (1 + F_ST)
    Zmix = mf / (mf + m_air)
    # central fuel patch whose area fraction gives the mean inlet mixture fraction
    yy, zz = np.meshgrid(
        (np.arange(g.n[1]) + 0.5) / g.n[1] - 0.5, (np.arange(g.n[2]) + 0.5) / g.n[2] - 0.5, indexing="ij"
    )
    rr = np.sqrt(yy**2 + zz**2)
    order_ = np.argsort(rr.ravel())
    inlet = np.zeros(g.n[1] * g.n[2])
    k = max(1, int(round(Zmix * inlet.size)))
    inlet[order_[:k]] = Zmix * inlet.size / k
    inlet = inlet.reshape(g.n[1], g.n[2])
    gam = 2e-5 / rho_air + f.nut / 0.7
    Z = np.clip(transport(f, gam, None, inlet).phi, 0, 1)
    T = burke_schumann_T(Z, Zst, T_air, 300.0, 1950.0)
    a += ["methane surrogate fuel, Burke-Schumann flame sheet (fast chemistry)", "spray assumed pre-evaporated"]
    vol_flow_N = (m_air + mf) / 1.29
    if kind == "nox":
        wno = thermal_no_rate(T)
        r = transport(f, gam, wno / rho_air, 0.0)
        m_no = r.outflow * rho_air  # kg/s of NO
        return float(m_no * 1e6 * (46 / 30) / vol_flow_N), a + ["thermal NO only, reported as NO2"]
    k_co = 2.2e8 * np.exp(-12000 / T)  # global CO burnout (assumed constants)
    flame = np.abs(Z - Zst) < 0.5 * Zst
    s_co = np.where(flame, 0.05 * mf * (28 / 16) / (rho_air * max(flame.sum(), 1) * float(np.prod(g.h))), 0.0)
    r = transport(f, gam, s_co, 0.0, linear_sink=k_co)
    m_co = r.outflow * rho_air
    a.append("CO: 5% of fuel carbon to CO at the flame, global first-order burnout (assumed constants)")
    if kind == "co":
        return float(m_co / 28 / ((m_air + mf) / 0.029) * 1e6), a
    unburnt = max(0.0, (Z[-1].mean() - Zst) / (1 - Zst)) * (m_air + mf)
    eff = 100 * (1 - (m_co * LHV_CO + unburnt * LHV_CH4) / (mf * LHV_CH4))
    return float(eff), a + ["efficiency = 1 - (CO + unburnt fuel) heating value / fuel heating value"]


def _particle(spec: CaseSpec, run: dict, res: int, kind: str) -> tuple[float, list[str]]:
    U = find_input(run, r"carrier_velocity|velocity") or 10.0
    d = (find_input(run, r"d50|particle_size") or 50.0) * 1e-6
    loading = find_input(run, r"solids_loading") or 0.1
    rho, mu = _fluid(spec)
    rho_p = _num(spec, "Particle_Density", "Second_Phase_Density_or_Conductivity", default=2650.0)
    hv = _num(spec, "Wall_Material_Hardness", default=1.5)
    if hv and hv > 50:  # Vickers number given -> GPa
        hv = hv * 0.0098
    f, a = _internal(spec, U, res, obstacle=0.5)
    solve_flow(f)
    p = track_particles(f, d, rho_p, rho, mu, n=300, hv_gpa=hv or 1.5)
    a.append("particles injected uniformly at the inlet at the median size d50 (monodisperse)")
    if kind == "deposition":
        return float(100 * p["deposited"] / p["injected"]), a
    g = f.grid
    mdot_p = loading * rho * U * g.L[1] * g.L[2]
    vol_rate = p["erosion_cells"].max() * mdot_p / p["injected"]  # mm3/s at the worst wall cell
    face = 1e6 * g.h[0] * g.h[1]
    return float(vol_rate / face * 3.156e7), a + ["Oka erosion at the worst impacted wall cell, steel wall"]


KINDS: dict[str, tuple[Callable, str]] = {
    "external aerodynamics": (_aero, "drag"),
    "aerodynamics and cooling drag": (_aero, "drag"),
    "wind loading": (_aero, "wind"),
    "pressure loss": (_aero, "loss"),
    "flow uniformity": (_aero, "uniform"),
    "phase separation": (_multiphase, "separation"),
    "gas–liquid separation": (_multiphase, "separation"),
    "gas–liquid mass transfer": (_multiphase, "kla"),
    "multiphase pressure drop": (_multiphase, "dp"),
    "two-phase flow and heat loss": (_multiphase, "dp"),
    "thermal performance": (_thermal, "hx"),
    "heat-exchanger performance": (_thermal, "hx"),
    "temperature uniformity": (_thermal, "room"),
    "air distribution and thermal comfort": (_thermal, "room"),
    "concentrated-solar heating": (_thermal, "solar"),
    "nox": (_reacting, "nox"),
    "co emissions": (_reacting, "co"),
    "burnout and co": (_reacting, "co"),
    "combustion efficiency": (_reacting, "eff"),
    "spray combustion": (_reacting, "eff"),
    "particle deposition": (_particle, "deposition"),
    "erosion": (_particle, "erosion"),
}


def predictor_for(problem_type: str) -> tuple[Callable | None, str, str]:
    p = problem_type.lower()
    for key, why in NOT_APPLICABLE.items():
        if key in p:
            return None, "", why
    for key, (fn, kind) in KINDS.items():
        if p.startswith(key) or key in p:
            return fn, kind, ""
    return None, "", "no built-in 3D setup for this problem type"


def solve_qoi(spec: CaseSpec, res: int = 24, solid: np.ndarray | None = None) -> QoIResult:
    fn, kind, why = predictor_for(spec.problem_type)
    if fn is None:
        return QoIResult("NOT_APPLICABLE", reason=why)
    out = QoIResult("SOLVED")
    for run in _pick_runs(spec):
        try:
            if fn is _aero:
                val, a = fn(spec, run, res, solid, kind)
            else:
                val, a = fn(spec, run, res, kind)
        except (CFDError, ValueError, ZeroDivisionError, FloatingPointError) as e:
            return QoIResult("FAILED", reason=repr(e))
        out.predictions.append(float(val))
        out.measured.append(float(run["_qoi"]))
        out.assumptions = a
    p, m = np.array(out.predictions), np.array(out.measured)
    out.mape_pct = float(np.mean(np.abs(p - m) / np.maximum(np.abs(m), 1e-9)) * 100)
    return out
