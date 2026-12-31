"""Bounded nonlinear structural/thermal solvers with explicit residuals.

The solvers are component numerical models; no independent qualification,
design certification or fabrication authorization follows from convergence.
"""

from __future__ import annotations
import math
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.linalg import eig
from .core import require, number, integer, vector, InputError


def nonlinear_truss_transient(
    nodes,
    elements,
    masses_kg,
    fixed,
    loads,
    dt,
    steps,
    initial_displacement=None,
    initial_velocity=None,
    mass_damping=0,
    rtol=1e-8,
    max_newton=25,
    output_stride=1,
):
    """3D geometrically nonlinear axial truss, implicit Newmark Newton iteration.

    Engineering axial strain and exact current direction produce the consistent
    material/geometric tangent. Lumped nodal masses, axial elasticity and
    zero displacement restraints are assumed; bending and contact excluded.
    """
    require(isinstance(nodes, list) and 2 <= len(nodes) <= 500, "Node count")
    X = np.array([vector(p, 3, "reference position", -1e5, 1e5) for p in nodes])
    n = len(X)
    nd = 3 * n
    require(isinstance(elements, list) and 1 <= len(elements) <= 2000, "Element count")
    props = []
    for e in elements:
        i = integer(e["a"], "element node", 0, n - 1)
        j = integer(e["b"], "element node", 0, n - 1)
        L = np.linalg.norm(X[j] - X[i])
        require(i != j and L > 1e-9, "Degenerate element")
        E = number(e["E_pa"], "elastic modulus", 1.0, 1e14)
        A = number(e["area_m2"], "area", 1e-12, 1e6)
        ids = np.r_[np.arange(3 * i, 3 * i + 3), np.arange(3 * j, 3 * j + 3)]
        props.append((i, j, L, E * A, ids))
    mass = np.repeat(vector(masses_kg, n, "nodal mass", 1e-9, 1e12), 3)
    require(isinstance(fixed, list) and 1 <= len(fixed) <= nd, "Fixed DOF count")
    bc = []
    for r in fixed:
        bc.append(3 * integer(r["node"], "node", 0, n - 1) + integer(r["component"], "component", 0, 2))
    require(len(set(bc)) == len(bc), "Duplicate constraint")
    free = np.setdiff1d(np.arange(nd), bc)
    require(len(free) > 0, "No free degrees")
    count = integer(steps, "steps", 1, 2000)
    h = number(dt, "time step", 1e-8, 1e3)
    iterations = integer(max_newton, "Newton iterations", 1, 50)
    stride = integer(output_stride, "output stride", 1, count)
    require(
        count * len(elements) * iterations <= 5_000_000 and (count // stride + 2) * nd <= 1_000_000,
        "Transient work/output budget",
    )
    tolerance = number(rtol, "residual tolerance", 1e-12, 1e-3)
    damping = number(mass_damping, "mass damping", 0, 1e6) * mass[free]
    m = mass[free]

    def state(raw, label):
        if raw is None:
            return np.zeros(len(free))
        require(isinstance(raw, list) and len(raw) == n, "Initial state shape")
        v = np.array([vector(p, 3, label, -1e5, 1e5) for p in raw]).ravel()
        require(np.all(v[bc] == 0), "Initial state violates supports")
        return v[free]

    u = state(initial_displacement, "initial displacement")
    v = state(initial_velocity, "initial velocity")
    require(isinstance(loads, list) and len(loads) <= 2000, "Load history count")
    loads_parsed = []
    for load in loads:
        dof = 3 * integer(load["node"], "load node", 0, n - 1) + integer(load["component"], "component", 0, 2)
        pairs = load["history"]
        require(isinstance(pairs, list) and 1 <= len(pairs) <= 2000, "Load samples")
        t, f = np.array([vector(pair, 2, "load sample", -1e15, 1e15) for pair in pairs]).T
        require(t[0] == 0 and np.all(np.diff(t) > 0), "Load history must begin at zero and increase")
        loads_parsed.append((dof, t, f))

    def force(t):
        out = np.zeros(nd)
        for dof, time, values in loads_parsed:
            out[dof] += np.interp(t, time, values)
        return out[free]

    def internal(q, need_tangent=True):
        full = np.zeros(nd)
        full[free] = q
        x = X + full.reshape(n, 3)
        f = np.zeros(nd)
        energy = 0.0
        data = []
        rows = []
        cols = []
        strains = []
        for i, j, L, EA, ids in props:
            d = x[j] - x[i]
            l = float(np.linalg.norm(d))
            require(l > 1e-9 * L, "Collapsed truss element")
            direction = d / l
            strain = (l - L) / L
            N = EA * strain
            p = N * direction
            f[ids] += np.r_[-p, p]
            energy += 0.5 * EA * L * strain**2
            strains.append(strain)
            if need_tangent:
                P = np.outer(direction, direction)
                K = EA / L * P + N / l * (np.eye(3) - P)
                local = np.block([[K, -K], [-K, K]])
                rows.extend(np.repeat(ids, 6))
                cols.extend(np.tile(ids, 6))
                data.extend(local.ravel())
        matrix = (
            sparse.coo_matrix((data, (rows, cols)), shape=(nd, nd)).tocsr()[free, :][:, free] if need_tangent else None
        )
        return f[free], matrix, energy, strains

    f0, _, e0, _ = internal(u, False)
    a = (force(0) - f0 - damping * v) / m
    energy0 = e0 + 0.5 * float(m @ (v * v))
    work = 0.0
    loss = 0.0
    history = []
    max_res = 0.0
    max_iter = 0

    def record(t):
        _, _, energy, strains = internal(u, False)
        full = np.zeros(nd)
        full[free] = u
        kinetic = 0.5 * float(m @ (v * v))
        history.append(
            {
                "time_s": t,
                "displacement_m": full.reshape(n, 3),
                "strain": strains,
                "kinetic_energy_J": kinetic,
                "strain_energy_J": energy,
                "energy_balance_error_J": energy + kinetic - energy0 - work + loss,
            }
        )

    record(0.0)
    for k in range(1, count + 1):
        prediction = u + h * v + h * h * a / 4
        vpred = v + h * a / 2
        ext = force(k * h)
        scale = max(1.0, np.linalg.norm(ext), np.linalg.norm(force((k - 1) * h)), np.linalg.norm(m * a))
        q = prediction.copy()

        def residual(z, tangent):
            fi, K, _, _ = internal(z, tangent)
            an = 4 / h**2 * (z - prediction)
            vn = vpred + h / 2 * an
            r = m * an + damping * vn + fi - ext
            if tangent:
                K = K + sparse.diags(4 * m / h**2 + 2 * damping / h)
            return r, K, an, vn

        converged = False
        for iteration in range(iterations + 1):
            r, K, an, vn = residual(q, True)
            norm = float(np.linalg.norm(r))
            if norm <= tolerance * scale:
                converged = True
                break
            if iteration == iterations:
                break
            dq = spsolve(K, -r)
            require(np.all(np.isfinite(dq)), "Singular nonlinear tangent")
            accepted = False
            for j in range(12):
                trial = q + dq * 2 ** (-j)
                try:
                    rn, _, _, _ = residual(trial, False)
                except InputError:
                    continue
                if np.linalg.norm(rn) < norm:
                    q = trial
                    accepted = True
                    break
            if not accepted:
                break
        if not converged:
            return {
                "converged": False,
                "completed_steps": k - 1,
                "failed_step": k,
                "history": history,
                "reason": "Newton equilibrium failed; reduce time step or revise model",
                "qualified": False,
                "release_authorized": False,
            }
        work += 0.5 * float((force((k - 1) * h) + ext) @ (q - u))
        loss += h * float(damping @ (((vn + v) / 2) ** 2))
        u, v, a = q, vn, an
        max_res = max(max_res, norm)
        max_iter = max(max_iter, iteration)
        if k % stride == 0 or k == count:
            record(k * h)
    return {
        "converged": True,
        "completed_steps": count,
        "history": history,
        "max_equilibrium_residual_N": max_res,
        "max_newton_iterations": max_iter,
        "qualified": False,
        "release_authorized": False,
        "scope": "Geometrically nonlinear 3D axial truss dynamics, elastic material and nodal masses; fixed step, no bending/contact or commercial qualification.",
    }


def radiating_slab(
    length_m,
    cells,
    conductivity_w_mk,
    volumetric_capacity,
    initial_K,
    ambient_K,
    film_w_m2k,
    emissivity,
    dt,
    steps,
    volumetric_source=0,
    max_newton=25,
):
    """Implicit finite-volume 1D transient conduction with radiative/convective ends.

    Boundary flux is evaluated at end-cell temperatures, a first-order boundary
    approximation. Interior fluxes cancel exactly in the inventory balance.
    """
    L = number(length_m, "length", 1e-6, 1e4)
    n = integer(cells, "cells", 3, 1000)
    dx = L / n
    k = number(conductivity_w_mk, "conductivity", 1e-8, 1e6)
    cap = number(volumetric_capacity, "volumetric capacity", 1e-3, 1e12)
    old = np.array(vector(initial_K, n, "initial temperature", 1.0, 5000))
    ambient = np.array(vector(ambient_K, 2, "ambient temperatures", 1.0, 5000))
    film = np.array(vector(film_w_m2k, 2, "film coefficients", 0, 1e6))
    emiss = np.array(vector(emissivity, 2, "emissivity", 0, 1))
    step = number(dt, "step", 1e-8, 1e8)
    count = integer(steps, "steps", 1, 5000)
    iters = integer(max_newton, "Newton budget", 1, 50)
    source = number(volumetric_source, "source W/m³", -1e12, 1e12)
    require(n * count * iters <= 5_000_000, "Space-time Newton budget")
    sigma = 5.670374419e-8
    conductance = k / dx
    capacity = cap * dx
    diag = np.full(n, 2 * conductance)
    diag[[0, -1]] = conductance
    K = sparse.diags([-np.full(n - 1, conductance), diag, -np.full(n - 1, conductance)], [-1, 0, 1], format="csr")

    def boundary(T):
        ends = T[[0, -1]]
        return film * (ends - ambient) + emiss * sigma * (ends**4 - ambient**4), film + 4 * emiss * sigma * ends**3

    initial_energy = capacity * old.sum()
    work = 0.0
    history = []
    max_error = 0.0
    for j in range(count):
        q = old.copy()
        rhs = capacity / step * old + source * dx

        def residual(T):
            flux, dflux = boundary(T)
            r = capacity / step * T + K @ T - rhs
            r[[0, -1]] += flux
            derivative = np.full(n, capacity / step)
            derivative[[0, -1]] += dflux
            return r, K + sparse.diags(derivative), flux

        converged = False
        for i in range(iters + 1):
            r, J, flux = residual(q)
            norm = np.linalg.norm(r)
            # Scale by actual heat changes and fluxes, not large absolute Kelvin inventory.
            scale = max(
                1.0,
                np.linalg.norm(K @ q),
                np.linalg.norm(flux),
                abs(source) * dx * math.sqrt(n),
                np.linalg.norm(capacity / step * (q - old)),
            )
            if norm <= 1e-8 * scale:
                converged = True
                break
            if i == iters:
                break
            dq = spsolve(J, -r)
            for m in range(12):
                candidate = q + dq * 2 ** (-m)
                if (
                    np.all(candidate > 0)
                    and np.all(candidate <= 5000)
                    and np.linalg.norm(residual(candidate)[0]) < norm
                ):
                    q = candidate
                    break
            else:
                break
        if not converged:
            return {
                "converged": False,
                "completed_steps": j,
                "temperature_K": old,
                "qualified": False,
                "release_authorized": False,
            }
        work += step * (source * L - float(flux.sum()))
        err = float(capacity * q.sum() - initial_energy - work)
        max_error = max(max_error, abs(err))
        old = q
        history.append({"time_s": (j + 1) * step, "boundary_flux_out_w_m2": flux, "energy_error_J_m2": err})
    return {
        "converged": True,
        "temperature_K": old,
        "x_m": (np.arange(n) + 0.5) * dx,
        "history": history,
        "max_energy_balance_error_J_m2": max_error,
        "qualified": False,
        "release_authorized": False,
        "scope": "Cell-centered slab with nonlinear radiation at end-cell temperature and convection; constant material properties, no 3D conjugate flow.",
    }


def gyroscopic_modes(mass, stiffness, damping, gyroscopic, spin_rad_s):
    """Quadratic eigenproblem M λ²+(C+ΩG)λ+K=0 via generalized state matrix."""
    require(isinstance(mass, list) and 1 <= len(mass) <= 100, "Matrix size")
    n = len(mass)

    def mat(raw, label):
        require(isinstance(raw, list) and len(raw) == n, "Square matrix")
        return np.array([vector(row, n, label, -1e12, 1e12) for row in raw])

    M, K, C, G = mat(mass, "mass"), mat(stiffness, "stiffness"), mat(damping, "damping"), mat(gyroscopic, "gyroscopic")
    for A, label in ((M, "mass"), (K, "stiffness"), (C, "damping")):
        require(np.allclose(A, A.T, rtol=1e-10, atol=1e-10), "Symmetric " + label + " required")
    require(np.allclose(G, -G.T, rtol=1e-10, atol=1e-10), "Skew gyroscopic matrix required")
    require(np.linalg.eigvalsh(M).min() > 0, "Positive definite mass required")
    omega = number(spin_rad_s, "spin", -1e6, 1e6)
    D = C + omega * G
    Z = np.zeros((n, n))
    I = np.eye(n)
    A = np.block([[Z, I], [-K, -D]])
    B = np.block([[I, Z], [Z, M]])
    values, vectors = eig(A, B)
    require(np.all(np.isfinite(values)), "Eigenproblem returned infinite mode")
    rows = []
    for lam, vec in zip(values, vectors.T):
        x = vec[:n]
        norm = np.linalg.norm(x)
        require(norm > 1e-15, "Invalid displacement eigenvector")
        x = x / norm
        r = (lam**2 * M + lam * D + K) @ x
        scale = (abs(lam) ** 2 * np.linalg.norm(M) + abs(lam) * np.linalg.norm(D) + np.linalg.norm(K)) * np.linalg.norm(
            x
        )
        rows.append(
            {
                "eigenvalue": {"real": float(lam.real), "imag": float(lam.imag)},
                "damped_frequency_hz": abs(float(lam.imag)) / (2 * math.pi),
                "normalized_residual": float(np.linalg.norm(r) / max(scale, 1e-30)),
            }
        )
    return {
        "modes": rows,
        "max_real_eigenvalue_per_s": float(np.max(values.real)),
        "unstable_mode_detected": bool(np.max(values.real) > 1e-8),
        "qualified": False,
        "release_authorized": False,
        "scope": "User-supplied finite-dimensional linear gyroscopic model; no rotor finite-element, bearing or experimental qualification.",
    }
