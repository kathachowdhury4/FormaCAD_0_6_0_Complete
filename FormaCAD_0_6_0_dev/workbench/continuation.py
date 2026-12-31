"""Pseudo-arclength continuation for geometrically nonlinear 3D elastic trusses."""

from __future__ import annotations
import numpy as np
from .core import require, number, integer, vector, InputError


def truss_arclength(
    nodes,
    elements,
    fixed,
    reference_loads,
    displacement_scale_m,
    step_size=0.04,
    steps=40,
    min_step=0.0001,
    residual_tolerance=1e-8,
    max_newton=20,
):
    """Trace equilibrium through limit points with dimensionless continuation.

    Uses exact current bar lengths and directions, engineering axial strain,
    consistent geometric stiffness and tangent-plane pseudo arc length.
    Loads are proportional to one prescribed force pattern.
    """
    require(isinstance(nodes, list) and 2 <= len(nodes) <= 40, "Node count")
    X = np.array([vector(p, 3, "reference node", -1e5, 1e5) for p in nodes])
    n = len(X)
    nd = 3 * n
    require(isinstance(elements, list) and 1 <= len(elements) <= 200, "Bar count")
    bars = []
    for e in elements:
        a = integer(e["a"], "bar start", 0, n - 1)
        b = integer(e["b"], "bar end", 0, n - 1)
        ell = float(np.linalg.norm(X[b] - X[a]))
        require(ell > 1e-8, "Zero length bar")
        EA = number(e["E_pa"], "Young modulus", 1, 1e13) * number(e["area_m2"], "bar area", 1e-12, 1e4)
        bars.append((a, b, ell, EA))
    require(isinstance(fixed, list) and len(fixed) <= nd, "Restraint count")
    locked = {
        3 * integer(r["node"], "fixed node", 0, n - 1) + integer(r["component"], "component", 0, 2) for r in fixed
    }
    free = np.array([i for i in range(nd) if i not in locked])
    require(0 < len(free) <= 90, "Free DOF count")
    require(isinstance(reference_loads, list) and 1 <= len(reference_loads) <= n, "Load count")
    F = np.zeros((n, 3))
    for row in reference_loads:
        F[integer(row["node"], "load node", 0, n - 1)] += vector(row["force_N"], 3, "reference force", -1e15, 1e15)
    F = F.ravel()[free]
    force_scale = float(np.linalg.norm(F))
    require(force_scale > 0, "Reference load has no free component")
    L = number(displacement_scale_m, "displacement scale", 1e-9, 1e5)
    f = F / force_scale
    h0 = number(step_size, "arc step", 1e-5, 1)
    hmin = number(min_step, "minimum arc step", 1e-8, h0)
    count = integer(steps, "continuation steps", 1, 300)
    tol = number(residual_tolerance, "residual tolerance", 1e-12, 1e-4)
    iters = integer(max_newton, "Newton limit", 3, 80)
    require(count * iters * len(free) ** 2 * len(bars) <= 2_000_000_000, "Continuation work budget")
    I = np.eye(3)
    nf = len(free)

    def evaluate(z):
        u = np.zeros(nd)
        u[free] = z[:-1] * L
        Y = X + u.reshape(n, 3)
        internal = np.zeros(nd)
        K = np.zeros((nd, nd))
        strains = []
        for a, b, l0, ea in bars:
            d = Y[b] - Y[a]
            ell = float(np.linalg.norm(d))
            if ell <= 1e-10 * l0:
                raise FloatingPointError("Collapsed bar")
            direction = d / ell
            strain = ell / l0 - 1
            N = ea * strain
            P = np.outer(direction, direction)
            tangent = ea / l0 * P + N / ell * (I - P)
            ia = slice(3 * a, 3 * a + 3)
            ib = slice(3 * b, 3 * b + 3)
            internal[ia] -= N * direction
            internal[ib] += N * direction
            K[ia, ia] += tangent
            K[ib, ib] += tangent
            K[ia, ib] -= tangent
            K[ib, ia] -= tangent
            strains.append(strain)
        r = internal[free] / force_scale - z[-1] * f
        J = np.column_stack((K[np.ix_(free, free)] * L / force_scale, -f))
        return r, J, u, strains

    def tangent(z, previous):
        _, J, _, _ = evaluate(z)
        A = np.vstack((J, previous))
        t = np.linalg.solve(A, np.r_[np.zeros(nf), 1.0])
        norm = np.linalg.norm(t)
        require(np.isfinite(norm) and norm > 0, "Invalid continuation tangent")
        return t / norm

    def row(z, iterations, arc):
        r, J, u, strain = evaluate(z)
        return {
            "load_factor": float(z[-1]),
            "displacement_m": u.reshape(n, 3),
            "bar_strain": strain,
            "scaled_residual": float(np.linalg.norm(r, ord=np.inf)),
            "arc_step": arc,
            "iterations": iterations,
            "minimum_scaled_tangent_eigenvalue": float(np.linalg.eigvalsh(J[:, :nf])[0]),
        }

    z = np.zeros(nf + 1)
    seed = np.r_[np.zeros(nf), 1.0]
    try:
        t = tangent(z, seed)
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        raise InputError("Initial configuration is singular") from exc
    history = [row(z, 0, 0.0)]
    h = h0
    failure = None
    turns = []
    for _ in range(count):
        accepted = False
        while h >= hmin * (1 - 1e-12):
            trial = z + h * t

            def equations(q):
                r, J, _, _ = evaluate(q)
                return np.r_[r, t @ (q - z) - h], np.vstack((J, t))

            try:
                for iteration in range(1, iters + 1):
                    r, A = equations(trial)
                    error = float(np.linalg.norm(r, ord=np.inf))
                    if error <= tol:
                        nt = tangent(trial, t)
                        accepted = True
                        break
                    delta = np.linalg.solve(A, -r)
                    # Monotone residual decrease at this fixed continuation plane.
                    for ls in range(10):
                        candidate = trial + delta * (0.5**ls)
                        try:
                            new_r, _ = equations(candidate)
                        except FloatingPointError:
                            continue
                        if np.linalg.norm(new_r, ord=np.inf) < error:
                            trial = candidate
                            break
                    else:
                        break
            except (np.linalg.LinAlgError, FloatingPointError):
                pass
            if accepted:
                break
            h *= 0.5
        if not accepted:
            failure = "corrector_or_minimum_step_exhausted"
            break
        if np.sign(nt[-1]) != np.sign(t[-1]):
            turns.append(len(history))
        z = trial
        t = nt
        history.append(row(z, iteration, h))
        h = min(h0, h * 1.4) if iteration <= 5 else max(hmin, h * 0.8)
    return {
        "history": history,
        "completed": failure is None,
        "failure": failure,
        "limit_turn_indices": turns,
        "max_scaled_equilibrium_residual": max(r["scaled_residual"] for r in history),
        "scope": "elastic axial 3D truss proportional-load pseudo-arclength; no frame bending, shell/solid coupling or bifurcation branch switching",
        "release_authorized": False,
    }
