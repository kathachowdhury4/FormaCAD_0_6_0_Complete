"""Reduced-order engineering solvers with conservation and residual diagnostics.

These routines are numerical component models, not qualified design checks.
They do not emit machine commands or authorize product release.
"""

from __future__ import annotations

import math
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve, factorized
from scipy.integrate import solve_ivp

from .core import number, integer, require, vector


def _positive(value, label, upper=1e12):
    return number(value, label, 1e-15, upper)


def _grid(length, cells, steps, dt):
    length = _positive(length, "length")
    n = integer(cells, "cells", 3, 2000)
    steps = integer(steps, "steps", 1, 10000)
    dt = _positive(dt, "time step")
    require(n * steps <= 2_000_000, "Space-time work budget")
    return length, n, steps, dt, length / n


def _report(**result):
    return {**result, "qualified": False, "release_authorized": False}


def periodic_transport(length, cells, steps, dt, velocity, diffusivity, initial):
    """Implicit upwind advection and centered diffusion in a periodic channel."""
    L, n, steps, dt, h = _grid(length, cells, steps, dt)
    v = number(velocity, "velocity", -1e9, 1e9)
    d = number(diffusivity, "diffusivity", 0, 1e9)
    u = np.array(vector(initial, n, "initial concentration", 0, 1e12))
    a = max(v, 0) / h + d / h**2
    b = max(-v, 0) / h + d / h**2
    A = sparse.diags(
        [np.full(n - 1, -dt * a), np.full(n, 1 + dt * (a + b)), np.full(n - 1, -dt * b)], [-1, 0, 1], format="lil"
    )
    A[0, -1] = -dt * a
    A[-1, 0] = -dt * b
    solve = factorized(A.tocsc())
    mass0 = h * u.sum()
    max_residual = 0.0
    for _ in range(steps):
        old = u
        u = solve(old)
        max_residual = max(max_residual, float(np.max(np.abs(A @ u - old))))
    return _report(
        x=(np.arange(n) + 0.5) * h,
        concentration=u,
        mass_initial=mass0,
        mass_final=h * u.sum(),
        mass_error=h * u.sum() - mass0,
        minimum=float(u.min()),
        max_linear_residual=max_residual,
        scope="Periodic one-dimensional conservative convection–diffusion; first-order time/upwind space.",
    )


def heat_slab(length, cells, steps, dt, diffusivity, initial, boundary):
    """Crank–Nicolson conduction with fixed end temperatures."""
    L, n, steps, dt, h = _grid(length, cells, steps, dt)
    a = _positive(diffusivity, "thermal diffusivity")
    left, right = vector(boundary, 2, "temperature", 0, 1e6)
    u = np.array(vector(initial, n - 1, "interior temperature", 0, 1e6))
    r = a * dt / h**2
    # CN can oscillate for large r; enforce a monotonicity sufficient condition.
    require(r <= 1, "Crank–Nicolson positivity screen requires alpha*dt/h^2 <= 1")
    D = sparse.diags([np.ones(n - 2), -2 * np.ones(n - 1), np.ones(n - 2)], [-1, 0, 1], format="csc")
    I = sparse.eye(n - 1, format="csc")
    A = I - r / 2 * D
    B = I + r / 2 * D
    rhs_boundary = np.zeros(n - 1)
    rhs_boundary[0] += r * left
    rhs_boundary[-1] += r * right
    solve = factorized(A)
    error = 0.0
    for _ in range(steps):
        rhs = B @ u + rhs_boundary
        u = solve(rhs)
        error = max(error, float(np.max(np.abs(A @ u - rhs))))
    return _report(
        x=np.linspace(0, L, n + 1),
        temperature=np.r_[left, u, right],
        fourier_number=r,
        max_linear_residual=error,
        scope="One-dimensional homogeneous slab, prescribed constant boundary temperature.",
    )


def reaction_diffusion(length, cells, final_time, diffusivity, rate, initial, capacity=1.0):
    """Periodic Fisher–KPP transport with stiff implicit BDF time integration."""
    L = _positive(length, "length")
    n = integer(cells, "cells", 3, 400)
    t = _positive(final_time, "time", 1e6)
    D = number(diffusivity, "diffusivity", 0, 1e6)
    k = number(rate, "reaction rate", 0, 1e6)
    cap = _positive(capacity, "capacity")
    u0 = np.array(vector(initial, n, "concentration", 0, cap))
    h = L / n
    Lap = sparse.diags([np.ones(n - 1), -2 * np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="lil")
    Lap[0, -1] = Lap[-1, 0] = 1
    Lap = Lap.tocsr() / h**2
    calls = 0

    def rhs(_, u):
        nonlocal calls
        calls += 1
        require(calls <= 100000, "Reaction integration evaluation budget")
        return D * (Lap @ u) + k * u * (1 - u / cap)

    def jac(_, u):
        return D * Lap + sparse.diags(k * (1 - 2 * u / cap))

    out = solve_ivp(rhs, (0, t), u0, method="BDF", jac=jac, rtol=1e-8, atol=1e-10, t_eval=[t])
    require(out.success, "Reaction-diffusion integration failed")
    u = out.y[:, -1]
    return _report(
        x=(np.arange(n) + 0.5) * h,
        concentration=u,
        total_initial=h * u0.sum(),
        total_final=h * u.sum(),
        min_concentration=float(u.min()),
        max_concentration=float(u.max()),
        evaluations=calls,
        bounds_screen=bool(u.min() >= -1e-7 and u.max() <= cap + 1e-7),
        scope="Periodic scalar logistic reaction diffusion, not arbitrary chemical network.",
    )


def elliptic_rectangle(width, height, nx, ny, diffusivity, source, boundary=0):
    """Sparse second-order rectangular Dirichlet Poisson solver."""
    W = _positive(width, "width")
    H = _positive(height, "height")
    nx = integer(nx, "x subdivisions", 3, 250)
    ny = integer(ny, "y subdivisions", 3, 250)
    require((nx - 1) * (ny - 1) <= 30000, "Poisson degree-of-freedom budget")
    k = _positive(diffusivity, "diffusion")
    f = number(source, "source", -1e12, 1e12)
    b = number(boundary, "boundary", -1e12, 1e12)
    hx = W / nx
    hy = H / ny

    def lap(n, h):
        return sparse.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], format="csr") / h**2

    A = (
        k
        * (sparse.kron(sparse.eye(ny - 1), lap(nx - 1, hx)) + sparse.kron(lap(ny - 1, hy), sparse.eye(nx - 1))).tocsr()
    )
    rhs = np.full((ny - 1, nx - 1), f)
    rhs[:, 0] += k * b / hx**2
    rhs[:, -1] += k * b / hx**2
    rhs[0, :] += k * b / hy**2
    rhs[-1, :] += k * b / hy**2
    q = rhs.ravel()
    u = spsolve(A, q)
    require(np.all(np.isfinite(u)), "Poisson solve failed")
    field = np.full((ny + 1, nx + 1), b)
    field[1:-1, 1:-1] = u.reshape(ny - 1, nx - 1)
    return _report(
        x=np.linspace(0, W, nx + 1),
        y=np.linspace(0, H, ny + 1),
        field=field,
        relative_residual=float(np.linalg.norm(A @ u - q) / max(1.0, np.linalg.norm(q))),
        peak=float(field.max()),
        unknowns=len(u),
        scope="Constant coefficient rectangle with uniform Dirichlet boundary and source.",
    )


def darcy_series(length, area, viscosity, permeabilities, inlet_pressure, outlet_pressure):
    """Conservative one-dimensional finite-volume porous pressure and flux."""
    L = _positive(length, "length")
    A = _positive(area, "area")
    mu = _positive(viscosity, "viscosity")
    require(isinstance(permeabilities, list) and 1 <= len(permeabilities) <= 10000, "Layer count")
    k = np.array([_positive(x, "permeability") for x in permeabilities])
    h = L / len(k)
    pin = number(inlet_pressure, "inlet pressure", -1e12, 1e12)
    pout = number(outlet_pressure, "outlet pressure", -1e12, 1e12)
    resist = mu * h / (A * k)
    flow = (pin - pout) / resist.sum()
    pressure = pin - flow * np.r_[0, np.cumsum(resist)]
    return _report(
        x=np.linspace(0, L, len(k) + 1),
        pressure=pressure,
        flow_m3_s=float(flow),
        interface_flow_m3_s=np.full(len(k) + 1, flow),
        outlet_residual_pa=float(pressure[-1] - pout),
        scope="Incompressible single-phase series porous layers, no transverse flow or saturation.",
    )


def spherical_diffusion(radius, cells, steps, dt, diffusivity, initial, surface_flux=0):
    """Spherical solid-particle diffusion, conservative radial finite volumes.

    Positive surface_flux adds concentration inventory per surface area/time.
    """
    R, n, steps, dt, h = _grid(radius, cells, steps, dt)
    D = _positive(diffusivity, "diffusivity")
    influx = number(surface_flux, "surface flux", -1e12, 1e12)
    u = np.array(vector(initial, n, "initial concentration", 0, 1e12))
    edges = np.linspace(0, R, n + 1)
    volume = 4 * math.pi / 3 * np.diff(edges**3)
    area = 4 * math.pi * edges**2
    conductance = D * area[1:-1] / h
    lower = conductance / volume[1:]
    upper = conductance / volume[:-1]
    diagonal = np.r_[upper, 0] + np.r_[0, lower]
    A = sparse.diags([-dt * lower, 1 + dt * diagonal, -dt * upper], [-1, 0, 1], format="csc")
    solve = factorized(A)
    initial_inventory = float(volume @ u)
    source = np.zeros(n)
    source[-1] = dt * area[-1] * influx / volume[-1]
    for _ in range(steps):
        u = solve(u + source)
        require(u.min() >= -1e-9, "Negative concentration; reduce extraction or time step")
    expected = initial_inventory + steps * dt * area[-1] * influx
    return _report(
        radius=(edges[:-1] + edges[1:]) / 2,
        concentration=u,
        initial_inventory=initial_inventory,
        final_inventory=float(volume @ u),
        expected_inventory=expected,
        conservation_error=float(volume @ u - expected),
        scope="Spherical homogeneous diffusion particle; no full battery electrochemistry.",
    )


def cantilever_beam(length, E, I, elements, tip_force, uniform_load=0):
    """Euler–Bernoulli Hermite beam FEM with consistent distributed loading."""
    L = _positive(length, "length")
    E = _positive(E, "Young modulus")
    I = _positive(I, "second moment")
    n = integer(elements, "elements", 1, 2000)
    P = number(tip_force, "tip force", -1e12, 1e12)
    q = number(uniform_load, "distributed load", -1e12, 1e12)
    h = L / n
    Kloc = (
        E
        * I
        / h**3
        * np.array(
            [
                [12, 6 * h, -12, 6 * h],
                [6 * h, 4 * h * h, -6 * h, 2 * h * h],
                [-12, -6 * h, 12, -6 * h],
                [6 * h, 2 * h * h, -6 * h, 4 * h * h],
            ]
        )
    )
    Floc = q * h / 2 * np.array([1, h / 6, 1, -h / 6])
    rows = []
    cols = []
    values = []
    force = np.zeros(2 * (n + 1))
    for e in range(n):
        dofs = np.arange(2 * e, 2 * e + 4)
        rows.extend(np.repeat(dofs, 4))
        cols.extend(np.tile(dofs, 4))
        values.extend(Kloc.ravel())
        force[dofs] += Floc
    force[-2] += P
    K = sparse.coo_matrix((values, (rows, cols)), shape=(len(force), len(force))).tocsr()
    u = np.r_[0.0, 0.0, spsolve(K[2:, 2:], force[2:])]
    residual = K @ u - force
    reference = P * L**3 / (3 * E * I) + q * L**4 / (8 * E * I)
    return _report(
        x=np.linspace(0, L, n + 1),
        deflection=u[::2],
        rotation=u[1::2],
        tip_deflection=float(u[-2]),
        analytic_tip_reference=reference,
        fixed_reaction=residual[:2],
        free_residual=float(np.linalg.norm(residual[2:])),
        scope="Small-displacement uniform cantilever; no shear deformation, plasticity or 3D contacts.",
    )


def acoustic_duct(length, sound_speed, density, cells, mode_count=5):
    """Closed rigid-ended 1D acoustic pressure eigenmodes."""
    from scipy.linalg import eigh_tridiagonal

    L = _positive(length, "length")
    c = _positive(sound_speed, "sound speed")
    rho = _positive(density, "density")
    n = integer(cells, "cells", 4, 10000)
    m = integer(mode_count, "mode count", 1, min(n - 1, 100))
    h = L / n
    diag = np.full(n, 2.0)
    diag[0] = diag[-1] = 1.0
    lam, vec = eigh_tridiagonal(diag, -np.ones(n - 1), select="i", select_range=(1, m))
    freq = c * np.sqrt(np.maximum(lam, 0)) / (2 * math.pi * h)
    return _report(
        x=(np.arange(n) + 0.5) * h,
        frequency_hz=freq,
        analytic_frequency_hz=np.arange(1, m + 1) * c / (2 * L),
        characteristic_impedance=rho * c,
        pressure_modes=vec.T,
        scope="Rigid closed homogeneous straight duct, zero mode omitted, no radiation or viscothermal loss.",
    )
