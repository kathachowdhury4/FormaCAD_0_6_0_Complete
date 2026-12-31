"""Six independent nonlinear structural and coupled-physics solution workflows."""

from __future__ import annotations

import logging
import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.linalg import solve
from scipy.optimize import root
from kernels.structures.engine import plain
from kernels.structures.nonlinear import Truss
from kernels.structures.schema import require, num, integer, vector, items, ModelError

LOG = logging.getLogger(__name__)


def _history(values: list[float], label: str, max_count: int = 200) -> list[float]:
    """Validate a bounded numerical path."""
    return vector(values, len(items(values, label, max_count, 1)), label, -1e12, 1e12)


def hyperelastic_tube(
    inner_radius: float,
    outer_radius: float,
    length: float,
    mu: float,
    lame_lambda: float,
    inner_displacements: list[float],
    elements: int = 24,
) -> dict:
    """Axisymmetric finite-strain compressible neo-Hookean plane-strain tube.

    Inner radial displacement prescribed, outer surface traction free,
    axial stretch fixed to one. Reference radius integration and consistent
    principal-stretch material tangent. No buckling or non-axisymmetric mode.
    """
    a = num(inner_radius, "inner radius", 1e-6, 1e4)
    b = num(outer_radius, "outer radius", a, 1e4, strict=True)
    L = num(length, "length", 1e-6, 1e4)
    mu = num(mu, "shear modulus", 1, 1e14)
    la = num(lame_lambda, "Lame lambda", 0, 1e15)
    ne = integer(elements, "elements", 2, 150)
    path = _history(inner_displacements, "radial displacements")
    require(ne * len(path) <= 20000, "Tube mesh-step budget")
    r = np.linspace(a, b, ne + 1)
    u = np.zeros(ne + 1)
    gauss = np.array([-1 / np.sqrt(3), 1 / np.sqrt(3)])
    history = []

    def assemble(x: np.ndarray) -> tuple:
        F = np.zeros(ne + 1)
        K = np.zeros((ne + 1, ne + 1))
        W = 0.0
        stress = []
        minJ = np.inf
        for i in range(ne):
            h = r[i + 1] - r[i]
            B = np.array([-1.0, 1.0]) / h
            for g in gauss:
                N = np.array([(1 - g) / 2, (1 + g) / 2])
                R = N @ r[i : i + 2]
                lr = 1 + B @ x[i : i + 2]
                lt = 1 + N @ x[i : i + 2] / R
                require(lr > 1e-6 and lt > 1e-6, "Inverted radial or hoop stretch")
                j = lr * lt
                c = la * np.log(j) - mu
                lam = np.array([lr, lt])
                P = mu * lam + c / lam
                D = np.array([[mu + (la - c) / lr**2, la / j], [la / j, mu + (la - c) / lt**2]])
                G = np.stack([B, N / R])
                w = 2 * np.pi * R * L * h / 2
                F[i : i + 2] += w * G.T @ P
                K[i : i + 2, i : i + 2] += w * G.T @ D @ G
                W += w * (mu / 2 * (lr * lr + lt * lt - 2) - mu * np.log(j) + la / 2 * np.log(j) ** 2)
                stress.append([R, P[0] * lr / j, P[1] * lt / j, c / j])
                minJ = min(minJ, j)
        return F, K, W, stress, float(minJ)

    for target in path:
        require(target > -a, "Inner radius collapse")
        trial = u.copy() + (target - u[0])
        trial[0] = target
        for iteration in range(50):
            F, K, W, s, j = assemble(trial)
            scale = max(1.0, abs(F[0]), np.linalg.norm(F))
            res = np.linalg.norm(F[1:]) / scale
            if res < 1e-9:
                break
            try:
                dx = solve(K[1:, 1:], -F[1:], assume_a="sym")
            except np.linalg.LinAlgError as exc:
                raise ModelError("Tube tangent singular") from exc
            for k in range(15):
                v = trial.copy()
                v[1:] += dx * 2.0 ** (-k)
                try:
                    ff, *_ = assemble(v)
                except ModelError:
                    continue
                if np.linalg.norm(ff[1:]) < np.linalg.norm(F[1:]):
                    trial = v
                    break
            else:
                raise ModelError("Hyperelastic tube line search failed: refine displacement increments")
        else:
            raise ModelError("Hyperelastic tube failed to converge")
        u = trial
        # Internal generalized force at constrained inner radius; positive
        # means an outward applied traction on the solid inner boundary.
        history.append(
            {
                "inner_displacement_m": target,
                "radial_displacements_m": u.copy(),
                "inner_nominal_outward_traction_pa": F[0] / (2 * np.pi * a * L),
                "inner_current_outward_traction_pa": F[0] / (2 * np.pi * (a + target) * L),
                "strain_energy_J": W,
                "minimum_J": j,
                "relative_residual": res,
                "gauss_cauchy_stress_R_rr_tt_zz": s,
            }
        )
    LOG.info("Hyperelastic tube converged %d steps", len(history))
    return plain(
        {
            "reference_radii_m": r,
            "history": history,
            "scope": "Axisymmetric compressible neo-Hookean plane strain; displacement-controlled inner surface, free outer surface",
        }
    )


def planar_elastica(
    length: float,
    EI: float,
    tip_force: list[float],
    tip_moment: float,
    increments: int = 12,
    stations: int = 51,
) -> dict:
    """Geometrically exact inextensible planar cantilever elastica BVP.

    theta'=M/EI, M'=Fx sin(theta)-Fy cos(theta), x'=cos(theta), y'=sin(theta).
    Continuation from the undeformed branch; this does not enumerate branches.
    """
    L = num(length, "length", 1e-6, 1e5)
    EI = num(EI, "bending rigidity", 1e-5, 1e16)
    Fx, Fy = vector(tip_force, 2, "global dead force", -1e12, 1e12)
    T = num(tip_moment, "tip moment", -1e15, 1e15)
    n = integer(stations, "stations", 11, 500)
    nstep = integer(increments, "load increments", 1, 100)
    s = np.linspace(0, L, n)
    # Scale moment by EI/L and arc length by L for a well-scaled BVP.
    xi = s / L
    y = np.array([xi, np.zeros(n), np.zeros(n), np.zeros(n)])
    history = []
    for factor in np.linspace(1 / nstep, 1, nstep):
        fx = factor * Fx * L**2 / EI
        fy = factor * Fy * L**2 / EI
        t = factor * T * L / EI

        def fun(x: np.ndarray, v: np.ndarray) -> np.ndarray:
            return np.vstack([np.cos(v[2]), np.sin(v[2]), v[3], fx * np.sin(v[2]) - fy * np.cos(v[2])])

        def bc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.array([a[0], a[1], a[2], b[3] - t])

        sol = solve_bvp(fun, bc, xi, y, tol=1e-8, max_nodes=5000)
        require(sol.success and np.max(sol.rms_residuals) < 1e-6, "Elastica BVP nonconvergence")
        y = sol.sol(xi)
        history.append(
            {
                "load_factor": factor,
                "tip_xy_m": L * y[:2, -1],
                "tip_rotation_rad": y[2, -1],
                "base_moment_Nm": EI / L * y[3, 0],
                "max_collocation_residual": max(sol.rms_residuals),
            }
        )
    return plain(
        {
            "s_m": s,
            "xy_m": L * y[:2].T,
            "rotation_rad": y[2],
            "moment_Nm": EI / L * y[3],
            "history": history,
            "scope": "Planar inextensible elastica with dead tip force and moment, continuation of one equilibrium branch",
        }
    )


def cohesive_bar_path(
    area: float,
    bulk_length: float,
    young_modulus: float,
    interface_stiffness: float,
    peak_traction: float,
    fracture_energy: float,
    openings_m: list[float],
) -> dict:
    """Irreversible bilinear mode-I cohesive interface in series with an elastic bar.

    Crack-opening control captures snap-back; compression is an undamaged
    penalty contact branch. The result is an equilibrium path, not crack initiation prediction.
    """
    A = num(area, "area", 1e-12, 1e5)
    L = num(bulk_length, "bulk length", 1e-8, 1e5)
    E = num(young_modulus, "Young modulus", 1, 1e15)
    k = num(interface_stiffness, "traction/opening stiffness", 1, 1e18)
    t0 = num(peak_traction, "peak traction", 1, 1e12)
    gc = num(fracture_energy, "fracture energy per area", 1e-8, 1e12)
    d0 = t0 / k
    df = 2 * gc / t0
    require(df > d0, "Fracture energy too small for specified elastic stiffness")
    path = _history(openings_m, "crack openings", 10000)
    maximum = 0.0
    out = []
    for d in path:
        maximum = max(maximum, d)
        damage = 0.0 if maximum <= d0 else min(1.0, df * (maximum - d0) / (maximum * (df - d0)))
        traction = k * d * (1 - damage) if d >= 0 else k * d
        force = A * traction
        bulk = traction * L / E
        # Area of monotonic envelope minus recoverable energy at historic maximum.
        m = min(maximum, df)
        work = 0.5 * k * m * m if m <= d0 else 0.5 * t0 * d0 + t0 * (m - d0) - 0.5 * t0 * (m - d0) ** 2 / (df - d0)
        recoverable = 0.5 * (1 - damage) * k * maximum**2
        diss = max(0.0, work - recoverable)
        out.append(
            {
                "opening_m": d,
                "total_displacement_m": d + bulk,
                "force_N": force,
                "traction_pa": traction,
                "damage": damage,
                "dissipated_energy_J": A * diss,
                "equilibrium_residual_N": force - A * E * bulk / L,
            }
        )
    return plain(
        {
            "peak_opening_m": d0,
            "failure_opening_m": df,
            "history": out,
            "scope": "Opening-controlled mode-I bilinear cohesive zone in series with elastic bar, unilateral compression contact",
        }
    )


def explicit_nonlinear_truss(
    project: dict, masses: dict, dt: float, load_factors: list[float], initial_velocities: dict | None = None
) -> dict:
    """Conditionally stable explicit velocity-Verlet finite displacement truss dynamics.

    Existing elastoplastic/contact constitutive state is committed at each
    explicit step. Tangent-based local stability estimate is checked each step.
    """
    sy = Truss(project)
    h = num(dt, "time step", 1e-8, 10)
    path = _history(load_factors, "load factors", 10001)
    require(len(path) >= 2 and len(path) * len(sy.bars) <= 200000, "Explicit integration budget")
    require(isinstance(masses, dict) and set(masses) == set(sy.ids), "Mass for every node required")
    m = np.repeat([num(masses[k], "nodal mass", 1e-8, 1e12) for k in sy.ids], 3)
    u = np.zeros(sy.N)
    v = np.zeros(sy.N)
    if initial_velocities is not None:
        require(
            isinstance(initial_velocities, dict) and set(initial_velocities) <= set(sy.ids),
            "Unknown initial velocity node",
        )
        for node, values in initial_velocities.items():
            i = sy.ix[node]
            v[3 * i : 3 * i + 3] = vector(values, 3, "initial velocity", -1e4, 1e4)
        require(not np.any(v[sy.fix]), "Restrained initial velocity")
    f = sy.free
    st = [(0.0, 0.0) for _ in sy.bars]
    history = []
    old_force = path[0] * sy.F
    work = 0.0
    for i, fac in enumerate(path):
        F, K, new, rows, spr, energy = sy.evaluate(u, st)
        # Gershgorin upper bound on largest absolute scaled tangent eigenvalue;
        # negative tangent can represent physical instability, not numerical stability.
        d = 1 / np.sqrt(m[f])
        lam = float(np.max(np.sum(abs(K[np.ix_(f, f)] * d[:, None] * d[None, :]), axis=1)))
        safe = 2 / np.sqrt(lam) if lam > 0 else None
        require(safe is None or h <= 0.8 * safe, "Explicit timestep exceeds conservative local tangent bound")
        a = np.zeros(sy.N)
        a[f] = (fac * sy.F - F)[f] / m[f]
        if i:
            v[f] += h / 2 * a[f]
        reaction = (F - fac * sy.F)[sy.fix]
        history.append(
            {
                "time_s": i * h,
                "displacements_m": u.reshape(-1, 3).copy(),
                "velocities_m_s": v.reshape(-1, 3).copy(),
                "strain_energy_J": energy,
                "kinetic_energy_J": 0.5 * np.dot(m, v * v),
                "input_work_J": work,
                "local_timestep_limit_s": safe,
                "bars": rows,
                "support_reaction_N": reaction,
            }
        )
        st = new
        if i == len(path) - 1:
            break
        v[f] += h / 2 * a[f]
        du = h * v
        u += du
        new_force = path[i + 1] * sy.F
        work += 0.5 * (old_force + new_force) @ du
        old_force = new_force
    LOG.info("Explicit truss history: %d samples", len(history))
    return plain(
        {
            "nodes": sy.ids,
            "history": history,
            "scope": "Explicit lumped-mass velocity-Verlet, nonlinear bars and unilateral support springs; local tangent stability estimate is not a rigorous global guarantee",
        }
    )


def nonlinear_consolidation(
    depth: float,
    diffusivity: float,
    initial_pressure: float,
    pressure_sensitivity: float,
    dt: float,
    steps: int,
    cells: int = 40,
    bottom_drained: bool = False,
) -> dict:
    """Implicit conservative finite-volume 1D nonlinear pore-pressure diffusion.

    D(p)=D0 exp(sensitivity*p/p0). Top zero excess pressure, bottom optionally
    drained. Constant storage; not a full coupled Biot displacement formulation.
    """
    L = num(depth, "drainage depth", 1e-6, 1e5)
    D = num(diffusivity, "reference diffusivity", 1e-15, 1e6)
    p0 = num(initial_pressure, "initial excess pressure", 1e-6, 1e12)
    sens = num(pressure_sensitivity, "log diffusivity sensitivity", -10, 10)
    h = num(dt, "time step", 1e-9, 1e12)
    n = integer(cells, "cells", 4, 250)
    count = integer(steps, "steps", 1, 1000)
    require(type(bottom_drained) is bool and n * count <= 100000, "Drainage setting or work budget")
    dx = L / n
    z = np.ones(n)
    history = [
        {
            "time_s": 0.0,
            "pressure_pa": p0 * z.copy(),
            "degree_consolidation": 0.0,
            "relative_mass_balance": 0.0,
        }
    ]
    for step in range(1, count + 1):
        old = z.copy()

        def flux(q: np.ndarray) -> np.ndarray:
            face = np.empty(n + 1)
            face[0] = -D * np.exp(sens * q[0] / 2) * q[0] / (dx / 2)
            face[1:n] = -D * np.exp(np.clip(sens * (q[:-1] + q[1:]) / 2, -50, 50)) * (q[1:] - q[:-1]) / dx
            face[n] = D * np.exp(sens * q[-1] / 2) * q[-1] / (dx / 2) if bottom_drained else 0.0
            return face

        def residual(q: np.ndarray) -> np.ndarray:
            f = flux(q)
            return q - old + h / dx * (f[1:] - f[:-1])

        sol = root(residual, old, method="hybr", options={"xtol": 1e-10})
        z = sol.x
        err = np.linalg.norm(residual(z), np.inf)
        require(err < 1e-8 and np.min(z) >= -1e-9 and np.max(z) <= 1 + 1e-9, "Nonlinear consolidation step failed")
        f = flux(z)
        balance = abs(dx * np.sum(z - old) + h * (f[-1] - f[0])) / L
        require(balance < 1e-8, "Consolidation mass balance failed")
        history.append(
            {
                "time_s": step * h,
                "pressure_pa": p0 * z.copy(),
                "degree_consolidation": 1 - float(np.mean(z)),
                "relative_mass_balance": balance,
                "max_discrete_residual": err,
            }
        )
    return plain(
        {
            "cell_depth_m": (np.arange(n) + 0.5) * dx,
            "history": history,
            "scope": "Nonlinear pressure-dependent diffusivity, constant storage, 1D drainage; no effective-stress deformation coupling",
        }
    )


def hertz_impact(
    mass: float,
    contact_coefficient: float,
    impact_velocity: float,
    damping_coefficient: float = 0.0,
    samples: int = 201,
) -> dict:
    """Unilateral Hertz contact impact: compression force k*d^1.5 with damping.

    Damping proportional to sqrt(indentation)*velocity; clipped force during
    unloading prevents adhesion. Integrates until contact separation, or fails.
    """
    m = num(mass, "effective mass", 1e-8, 1e12)
    k = num(contact_coefficient, "Hertz coefficient", 1e-5, 1e20)
    v0 = num(impact_velocity, "approach speed", 1e-8, 1e5)
    c = num(damping_coefficient, "contact damping", 0, 1e20)
    n = integer(samples, "samples", 21, 2000)
    dmax = (5 * m * v0 * v0 / (4 * k)) ** 0.4
    ts = dmax / v0
    damp = c * np.sqrt(dmax) / (k * dmax**1.5 / v0)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        x, v = y
        f = max(0.0, max(x, 0.0) ** 1.5 + damp * np.sqrt(max(x, 0.0)) * v)
        return np.array([v, -1.25 * f])

    def separate(t: float, y: np.ndarray) -> float:
        return float(y[0])

    separate.direction = -1
    separate.terminal = True
    sol = solve_ivp(rhs, [0, 100], [0.0, 1.0], events=separate, rtol=1e-9, atol=1e-11, dense_output=True, max_step=0.02)
    require(sol.success and len(sol.t_events[0]) == 1, "Impact separation not resolved")
    t = np.linspace(0, sol.t_events[0][0], n)
    d, v = sol.sol(t)
    force = k * dmax**1.5 * np.maximum(0, np.maximum(d, 0) ** 1.5 + damp * np.sqrt(np.maximum(d, 0)) * v)
    e = -float(v[-1])
    require(-1e-7 <= e <= 1 + 1e-7, "Impact restitution outside passive range")
    return plain(
        {
            "time_s": t * ts,
            "indentation_m": d * dmax,
            "velocity_m_s": v * v0,
            "contact_force_N": force,
            "coefficient_of_restitution": e,
            "peak_indentation_m": max(d) * dmax,
            "energy_loss_J": 0.5 * m * v0 * v0 * (1 - e * e),
            "scope": "Single effective mass against rigid Hertz contact, compressive only; no distributed stress wave or fracture",
        }
    )
