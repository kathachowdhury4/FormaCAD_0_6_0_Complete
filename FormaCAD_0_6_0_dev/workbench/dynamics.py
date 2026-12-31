"""Linear transient solid dynamics using consistent matrices and Newmark integration."""

from __future__ import annotations
import numpy as np
from scipy.sparse.linalg import factorized
from .fea import mesh_tets, _sparse, _ids, _material, _fixed
from .core import require, number, integer, vector, InputError


def transient(
    nodes,
    elements,
    E,
    nu,
    density,
    fixed,
    loads,
    dt,
    steps,
    rayleigh_mass=0,
    rayleigh_stiffness=0,
    initial_displacement=None,
    initial_velocity=None,
    output_stride=1,
):
    """Average-acceleration Newmark, piecewise-linear nodal force histories.

    Constraints must remain homogeneous. This is linear inertial analysis,
    not finite-rotation or contact dynamics.
    """
    x, tets = mesh_tets(nodes, elements)
    n = len(x)
    nd = 3 * n
    count = integer(steps, "step count", 1, 5000)
    h = number(dt, "step size s", 1e-10, 1e6)
    stride = integer(output_stride, "output stride", 1, count)
    require((count // stride + 2) * nd <= 2_000_000, "Output history budget")
    rho = number(density, "density kg/m3", 1e-6, 1e8)
    D, _, _ = _material(E, nu)
    k = _sparse(((_ids(t), t.volume * t.B.T @ D @ t.B) for t in tets), nd)
    # Consistent linear tetrahedral mass: M_ii=2*rho V/20, M_ij=rho V/20.
    pattern = np.kron(np.ones((4, 4)) + np.eye(4), np.eye(3))
    m = _sparse(((_ids(t), rho * t.volume / 20 * pattern) for t in tets), nd)
    c = number(rayleigh_mass, "mass damping", 0, 1e6) * m + number(rayleigh_stiffness, "stiffness damping", 0, 1e6) * k
    bc = _fixed(fixed, n, 3)
    require(all(v == 0 for v in bc.values()), "Only zero dynamic restraints supported")
    constrained = np.array(sorted(bc))
    free = np.setdiff1d(np.arange(nd), constrained)
    require(len(free) > 0, "No dynamic DOF")
    mf = m[free, :][:, free].tocsc()
    kf = k[free, :][:, free].tocsc()
    cf = c[free, :][:, free].tocsc()
    u0 = (
        np.zeros(nd)
        if initial_displacement is None
        else np.asarray([vector(v, 3, "initial displacement", -1e3, 1e3) for v in initial_displacement]).ravel()
    )
    v0 = (
        np.zeros(nd)
        if initial_velocity is None
        else np.asarray([vector(v, 3, "initial velocity", -1e5, 1e5) for v in initial_velocity]).ravel()
    )
    require(
        len(u0) == len(v0) == nd and np.all(u0[constrained] == 0) and np.all(v0[constrained] == 0),
        "Initial state violates constraint or mesh size",
    )
    histories = []
    require(isinstance(loads, list) and len(loads) <= 5000, "Force history count")
    for load in loads:
        dof = 3 * integer(load["node"], "load node", 0, n - 1) + integer(load["component"], "component", 0, 2)
        pairs = load["history"]
        require(isinstance(pairs, list) and 1 <= len(pairs) <= 5000, "Force history sample count")
        t, f = np.array([vector(p, 2, "force history", -1e15, 1e15) for p in pairs]).T
        require(t[0] == 0 and np.all(np.diff(t) > 0), "Force history starts at zero and increases")
        histories.append((dof, t, f))

    def force(time):
        f = np.zeros(nd)
        for dof, t, v in histories:
            f[dof] += np.interp(time, t, v)
        return f[free]

    u = u0[free].copy()
    v = v0[free].copy()
    try:
        msolve = factorized(mf)
        a = msolve(force(0) - cf @ v - kf @ u)
        effective = (kf + 2 / h * cf + 4 / h**2 * mf).tocsc()
        solver = factorized(effective)
    except (RuntimeError, ValueError) as exc:
        raise InputError("Dynamic factorization failed") from exc
    history = []
    work = 0.0
    dissipation = 0.0
    max_residual = 0.0
    energy0 = 0.5 * float(v @ mf @ v + u @ kf @ u)

    def record(t):
        p = np.zeros(nd)
        p[free] = u
        e = 0.5 * float(v @ mf @ v + u @ kf @ u)
        history.append(
            {
                "time_s": t,
                "displacement_m": p.reshape(n, 3).tolist(),
                "total_mechanical_energy_J": e,
                "external_work_J": work,
                "damping_loss_J": dissipation,
                "energy_balance_error_J": e - energy0 - work + dissipation,
            }
        )

    record(0.0)
    for i in range(1, count + 1):
        prior_f = force((i - 1) * h)
        f = force(i * h)
        rhs = f + mf @ (4 / h**2 * u + 4 / h * v + a) + cf @ (2 / h * u + v)
        un = solver(rhs)
        an = 4 / h**2 * (un - u) - 4 / h * v - a
        vn = v + h / 2 * (a + an)
        require(
            np.all(np.isfinite(un)) and np.all(np.isfinite(vn)) and np.all(np.isfinite(an)),
            "Failed dynamic integration",
        )
        work += 0.5 * float((prior_f + f) @ (un - u))
        avg = (vn + v) / 2
        dissipation += h * float(avg @ cf @ avg)
        residual = mf @ an + cf @ vn + kf @ un - f
        max_residual = max(max_residual, float(np.linalg.norm(residual)))
        u, v, a = un, vn, an
        if i % stride == 0 or i == count:
            record(i * h)
    return {
        "history": history,
        "max_equilibrium_residual_N": max_residual,
        "method": "Newmark average acceleration, consistent mass, linear tetra4",
        "qualified": False,
    }
