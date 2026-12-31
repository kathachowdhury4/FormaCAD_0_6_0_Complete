"""Reference-coordinate von Karman frame: energy-consistent axial/bending coupling.
Restricted to small rotations and elastic, prismatic 3D frame members."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.engine import System, plain
from kernels.structures.advanced_frame import shapes
from kernels.structures.second_order import get_case
from kernels.structures.schema import require, integer, num


def _operators(sy: "_sl_typing.Any") -> "_sl_typing.Any":
    ops = []
    for e in sy.elements:
        b = np.zeros(12)
        b[[0, 6]] = [-1, 1]
        a = e.material["E"] * e.section["A"] / e.L
        g = np.zeros((12, 12))
        for x, w in zip(*np.polynomial.legendre.leggauss(3), strict=False):
            s = shapes((x + 1) / 2, e.L)[4:6]
            g += w * e.L / 2 * s.T @ s
        ops.append((e, b, a, g, e.k - a * np.outer(b, b)))
    return ops


def _state(sy: "_sl_typing.Any", ops: "_sl_typing.Any", u: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
    r = np.zeros_like(u)
    K = np.zeros_like(sy.K)
    energy = 0.0
    axial = []
    slope = 0.0
    for e, b, a, g, k in ops:
        q = e.T @ u[e.dofs]
        d = b + g @ q
        strain = b @ q + 0.5 * q @ g @ q
        N = a * strain
        f = k @ q + N * d
        kt = k + a * np.outer(d, d) + N * g
        r[e.dofs] += e.T.T @ f
        K[np.ix_(e.dofs, e.dofs)] += e.T.T @ kt @ e.T
        energy += 0.5 * q @ k @ q + 0.5 * a * strain**2
        axial.append({"member": e.id, "axial_force_N": N, "extension_m": strain})
        slope = max(slope, max(np.linalg.norm(shapes(t, e.L)[4:6] @ q) for t in np.linspace(0, 1, 7)))
    return r, K, energy, axial, slope


def direct_frame(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    steps: "int" = 20,
    iterations: "int" = 35,
    tolerance: "float | int" = 1e-8,
) -> "_sl_typing.Any":
    sy = System(model)
    require(
        all(e.kind == "frame" for e in sy.elements) and 0 < len(sy.free) <= 500,
        "Active elastic frame-only model required",
    )
    steps = integer(steps, "steps", 1, 100)
    iterations = integer(iterations, "iterations", 2, 80)
    tolerance = num(tolerance, "tolerance", 1e-10, 1e-4)
    # Thermal strains need a distinct nonlinear reference strain formulation.
    require(not any(c["thermal"] for c in sy.model["cases"]), "Thermal strains not supported by this formulation")
    F, _, qs = get_case(sy, case)
    require(all(abs(q[0]) < 1e-9 for q in qs), "Distributed axial load needs a subdivided formulation")
    idx = sy.free
    D = sy.D
    u = np.zeros(len(sy.K))
    ops = _operators(sy)
    history = []
    scale = max(1.0, np.linalg.norm(D * F[idx]))
    for lam in np.linspace(1 / steps, 1, steps):
        for it in range(iterations):
            r, K, U, axial, slope = _state(sy, ops, u)
            res = lam * F - r
            error = np.linalg.norm(D * res[idx]) / scale
            if error <= tolerance:
                break
            ks = D[:, None] * K[np.ix_(idx, idx)] * D[None, :]
            try:
                du = D * linalg.solve(ks, D * res[idx], assume_a="sym")
            except linalg.LinAlgError as ex:
                raise ValueError("Singular equilibrium tangent") from ex
            accepted = False
            for j in range(15):
                trial = u.copy()
                trial[idx] += 2.0 ** (-j) * du
                rr, _, _, _, sl = _state(sy, ops, trial)
                if sl < 0.15 and np.linalg.norm(D * (lam * F - rr)[idx]) < np.linalg.norm(D * res[idx]):
                    u = trial
                    accepted = True
                    break
            require(accepted, "Newton line search failed or small-slope validity exceeded")
        else:
            raise ValueError("Load step did not converge")
        eig = linalg.eigvalsh(D[:, None] * K[np.ix_(idx, idx)] * D[None, :])
        require(eig[0] > 1e-10, "Loss of stable equilibrium; use continuation/postbuckling solver")
        history.append(
            {
                "load_factor": lam,
                "iterations": it + 1,
                "scaled_residual": error,
                "strain_energy_J": U,
                "min_scaled_tangent_eigenvalue": eig[0],
                "max_slope": slope,
            }
        )
    first, _ = sy.solve_vector(F)
    return plain(
        {
            "nodes": [
                {
                    "id": n,
                    "nonlinear": u[6 * i : 6 * i + 6],
                    "linear": first[6 * i : 6 * i + 6],
                    "reaction": (r - F)[6 * i : 6 * i + 6],
                }
                for i, n in enumerate(sy.ids)
            ],
            "members": axial,
            "history": history,
            "scope": "Elastic reference-coordinate von Karman beam; updated axial force, consistent tangent; no material yielding or large rotation.",
        }
    )


def transient_direct_frame(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    dt: "float | int",
    load_factors: "_sl_typing.Any",
    rayleigh_alpha: "float | int" = 0.0,
    rayleigh_beta: "float | int" = 0.0,
    iterations: "int" = 25,
    tolerance: "float | int" = 1e-8,
) -> "_sl_typing.Any":
    """Implicit average-acceleration Newmark with consistent nonlinear tangent."""
    sy = System(model)
    require(
        all(e.kind == "frame" for e in sy.elements) and 0 < len(sy.free) <= 250,
        "Active frame-only model required",
    )
    dt = num(dt, "time step", 1e-6, 100.0)
    alpha = num(rayleigh_alpha, "alpha", 0, 1e4)
    beta = num(rayleigh_beta, "beta", 0, 1e4)
    iterations = integer(iterations, "iterations", 2, 60)
    tolerance = num(tolerance, "tolerance", 1e-10, 1e-4)
    require(isinstance(load_factors, list) and 2 <= len(load_factors) <= 1000, "2–1000 load ordinates required")
    factors = [num(f, "load factor", -1000, 1000) for f in load_factors]
    require(not any(c["thermal"] for c in sy.model["cases"]), "Thermal reference strain not supported")
    F, _, qs = get_case(sy, case)
    require(all(abs(q[0]) < 1e-9 for q in qs), "Distributed axial force not supported")
    f = sy.free
    D = sy.D
    M = sy.M[np.ix_(f, f)]
    C = alpha * M + beta * sy.Kf
    require(linalg.eigvalsh(M)[0] > 0, "Positive mass matrix required")
    ops = _operators(sy)
    u = np.zeros(len(sy.K))
    v = np.zeros(len(f))
    a = linalg.solve(M, factors[0] * F[f], assume_a="pos")

    def row(
        i: "_sl_typing.Any",
        r: "_sl_typing.Any",
        U: "_sl_typing.Any",
        err: "_sl_typing.Any",
        sl: "_sl_typing.Any",
    ) -> "dict[_sl_typing.Any, _sl_typing.Any]":
        return {
            "t_s": i * dt,
            "load_factor": factors[i],
            "u": u.reshape(-1, 6),
            "kinetic_J": 0.5 * v @ M @ v,
            "strain_energy_J": U,
            "residual": err,
            "max_slope": sl,
        }

    hist = [row(0, np.zeros_like(u), 0.0, 0.0, 0.0)]
    damping_work = 0.0
    for i, fac in enumerate(factors[1:], 1):
        up = u[f] + dt * v + 0.25 * dt**2 * a
        vp = v + 0.5 * dt * a
        trial = u.copy()
        trial[f] = up
        scale = max(1.0, np.linalg.norm(D * (fac * F[f])), np.linalg.norm(D * (M @ (4 / dt**2 * (up - u[f])))))

        def residual(
            z: "_sl_typing.Any", *, fac: "_sl_typing.Any" = fac, up: "_sl_typing.Any" = up, vp: "_sl_typing.Any" = vp
        ) -> "tuple[_sl_typing.Any, ...]":
            r, K, U, _, sl = _state(sy, ops, z)
            acc = 4 / dt**2 * (z[f] - up)
            vel = vp + 0.5 * dt * acc
            return fac * F[f] - r[f] - M @ acc - C @ vel, K, U, sl, acc, vel

        for _it in range(iterations):
            res, K, U, sl, acc, vel = residual(trial)
            err = np.linalg.norm(D * res) / scale
            if err <= tolerance:
                break
            Kf = K[np.ix_(f, f)] + 4 / dt**2 * M + 2 / dt * C
            ks = D[:, None] * Kf * D[None, :]
            du = D * linalg.solve(ks, D * res, assume_a="sym")
            for j in range(15):
                q = trial.copy()
                q[f] += du / 2**j
                rr, _, _, slope, _, _ = residual(q)
                if slope < 0.15 and np.linalg.norm(D * rr) < np.linalg.norm(D * res):
                    trial = q
                    break
            else:
                raise ValueError("Dynamic Newton line search failed")
        else:
            raise ValueError("Nonlinear Newmark step did not converge")
        require(sl < 0.15, "Small slope validity exceeded")
        damping_work += dt * 0.5 * (v @ C @ v + vel @ C @ vel)
        u = trial
        v = vel
        a = acc
        h = row(i, res, U, err, sl)
        h["dissipated_energy_J"] = damping_work
        hist.append(h)
    return plain(
        {
            "node_ids": sy.ids,
            "history": hist,
            "scope": "Implicit nonlinear elastic reference-coordinate response, average-acceleration Newmark; no contact, plasticity or large rotation.",
        }
    )
