"""Geometrically nonlinear flat Mindlin plate with von Karman membrane strain.

Five DOFs per node (u,v,w,theta_x,theta_y); theta are slope-like rotations.
Full integration Q4; thin-plate shear/membrane locking remains possible.
"""

from __future__ import annotations
import numpy as np
from .core import require, number, integer


def _q4(xi, eta):
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    N = (1 + signs[:, 0] * xi) * (1 + signs[:, 1] * eta) / 4
    d = np.column_stack((signs[:, 0] * (1 + signs[:, 1] * eta), signs[:, 1] * (1 + signs[:, 0] * xi))) / 4
    return N, d


def nonlinear_clamped_plate(
    length_m,
    width_m,
    thickness_m,
    E_pa,
    nu,
    pressure_pa,
    nx=4,
    ny=4,
    steps=10,
    residual_tolerance=1e-8,
    max_iterations=30,
):
    L = number(length_m, "length", 1e-5, 1e4)
    W = number(width_m, "width", 1e-5, 1e4)
    t = number(thickness_m, "thickness", 1e-7, min(L, W))
    E = number(E_pa, "Young modulus", 1, 1e13)
    v = number(nu, "Poisson ratio", -0.49, 0.49)
    p = number(pressure_pa, "pressure", -1e12, 1e12)
    nx = integer(nx, "x elements", 2, 12)
    ny = integer(ny, "y elements", 2, 12)
    count = integer(steps, "load steps", 1, 80)
    tol = number(residual_tolerance, "relative equilibrium tolerance", 1e-12, 1e-4)
    limit = integer(max_iterations, "Newton limit", 2, 60)
    require(nx * ny * count * limit <= 150000, "Nonlinear plate work budget")
    X = np.array([[L * i / nx, W * j / ny] for j in range(ny + 1) for i in range(nx + 1)])
    nd = len(X) * 5
    fixed = np.array(
        [
            5 * (j * (nx + 1) + i) + k
            for j in range(ny + 1)
            for i in range(nx + 1)
            if i in (0, nx) or j in (0, ny)
            for k in range(5)
        ]
    )
    free = np.setdiff1d(np.arange(nd), fixed)
    D = E / (1 - v * v) * np.array([[1, v, 0], [v, 1, 0], [0, 0, (1 - v) / 2]])
    Dm = t * D
    Db = t**3 / 12 * D
    Ds = np.eye(2) * (5 / 6) * E * t / (2 * (1 + v))
    F = np.zeros(nd)
    records = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            nodes = [a, a + 1, a + nx + 2, a + nx + 1]
            ix = np.array([5 * k + d for k in nodes for d in range(5)])
            for xi in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
                for eta in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
                    N, d = _q4(xi, eta)
                    jac = X[nodes].T @ d
                    g = d @ np.linalg.inv(jac)
                    weight = float(np.linalg.det(jac))
                    Bm = np.zeros((3, 20))
                    Bb = np.zeros((3, 20))
                    Bs = np.zeros((2, 20))
                    G = np.zeros((2, 20))
                    for k, ((gx, gy), shape) in enumerate(zip(g, N)):
                        c = 5 * k
                        Bm[:, c : c + 2] = [[gx, 0], [0, gy], [gy, gx]]
                        Bb[:, c + 3 : c + 5] = [[gx, 0], [0, gy], [gy, gx]]
                        G[:, c + 2] = [gx, gy]
                        Bs[:, c + 2] = [gx, gy]
                        Bs[:, c + 3 : c + 5] = -shape * np.eye(2)
                        F[ix[c + 2]] += p * shape * weight
                    records.append((ix, Bm, Bb, Bs, G, weight))

    def evaluate(u):
        k = np.zeros((nd, nd))
        f = np.zeros(nd)
        energy = 0.0
        max_slope = 0.0
        for ix, Bm, Bb, Bs, G, w in records:
            a = u[ix]
            gx, gy = G @ a
            max_slope = max(max_slope, float(np.hypot(gx, gy)))
            eps = Bm @ a + np.array([gx * gx / 2, gy * gy / 2, gx * gy])
            curv = Bb @ a
            shear = Bs @ a
            B = Bm + np.array([[gx, 0], [0, gy], [gy, gx]]) @ G
            stress = Dm @ eps
            moment = Db @ curv
            traction = Ds @ shear
            geo = np.array([[stress[0], stress[2]], [stress[2], stress[1]]])
            f[ix] += w * (B.T @ stress + Bb.T @ moment + Bs.T @ traction)
            k[np.ix_(ix, ix)] += w * (B.T @ Dm @ B + G.T @ geo @ G + Bb.T @ Db @ Bb + Bs.T @ Ds @ Bs)
            energy += 0.5 * w * (eps @ stress + curv @ moment + shear @ traction)
        return f, k, float(energy), max_slope

    u = np.zeros(nd)
    history = []
    scale = max(1.0, float(np.linalg.norm(F)))
    level = 0.0
    for step in range(1, count + 1):
        load = step / count
        trial = u.copy()
        accepted = False
        for iteration in range(1, limit + 1):
            internal, K, energy, slope = evaluate(trial)
            r = (internal - load * F)[free]
            err = float(np.linalg.norm(r))
            if err <= tol * scale:
                accepted = True
                break
            try:
                delta = np.linalg.solve(K[np.ix_(free, free)], -r)
            except np.linalg.LinAlgError:
                break
            for ls in range(12):
                q = trial.copy()
                q[free] += delta * 0.5**ls
                if np.linalg.norm((evaluate(q)[0] - load * F)[free]) < err:
                    trial = q
                    break
            else:
                break
        if not accepted:
            break
        u = trial
        level = load
        history.append(
            {
                "load_factor": load,
                "max_transverse_displacement_m": float(np.max(abs(u[2::5]))),
                "strain_energy_J": energy,
                "equilibrium_residual_N": err,
                "max_slope": slope,
                "iterations": iteration,
            }
        )
    internal, K, energy, slope = evaluate(u)
    return {
        "converged": level == 1.0,
        "achieved_load_factor": level,
        "nodes_m": X,
        "displacements_and_rotations": u.reshape(-1, 5),
        "history": history,
        "total_applied_transverse_force_N": float(level * F[2::5].sum()),
        "total_reaction_transverse_force_N": float((internal - level * F)[2::5].sum()),
        "scope": "flat fully clamped Q4 Mindlin/von Karman moderate-rotation plate, dead pressure; full integration may lock for thin plates; no curved shell or finite rotation theory",
        "release_authorized": False,
    }
