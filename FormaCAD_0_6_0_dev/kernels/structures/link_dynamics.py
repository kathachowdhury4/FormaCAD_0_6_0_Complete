"""Implicit dynamics of scalar translational mass/link networks (SI).

Each node has one translational degree of freedom. Links can connect any
two masses, or a mass to the moving reference ground. The model is not a
general geometrically nonlinear 3D frame solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import eigh, solve

from kernels.structures.engine import plain
from kernels.structures.schema import index_hash, integer, num, obj, require, vector


@dataclass(frozen=True)
class Network:
    mass: np.ndarray
    incidence: np.ndarray
    stiffness: np.ndarray
    yield_force: np.ndarray
    hardening: np.ndarray
    ground_links: np.ndarray


def parse_network(masses: list[float], links: list[dict[str, Any]]) -> Network:
    require(isinstance(masses, list) and 1 <= len(masses) <= 24, "Mass count 1–24")
    n = len(masses)
    mass = np.array(vector(masses, n, "mass kg", 0.001, 1e10))
    require(isinstance(links, list) and 1 <= len(links) <= 100, "Link count 1–100")
    B = np.zeros((len(links), n))
    k, fy, H, ground = [], [], [], []
    for r, link in enumerate(links):
        obj(link, ("i", "j", "stiffness", "yield_force", "hardening"), ("i", "j", "stiffness"), "link")
        i = integer(link["i"], "link i", -1, n - 1)
        j = integer(link["j"], "link j", 0, n - 1)
        require(i != j, "Link endpoints coincide")
        B[r, j] = 1
        if i >= 0:
            B[r, i] = -1
        k.append(num(link["stiffness"], "stiffness N/m", 1, 1e14))
        f = link.get("yield_force")
        fy.append(np.inf if f is None else num(f, "yield N", 1e-6, 1e14))
        H.append(num(link.get("hardening", 0), "kinematic hardening N/m", 0, 1e14))
        ground.append(i == -1)
    K = B.T @ (np.array(k)[:, None] * B)
    eig = eigh(K, np.diag(mass), eigvals_only=True)
    require(eig[0] > max(1e-12, eig[-1] * 1e-13), "Unanchored or ill-conditioned elastic network")
    return Network(mass, B, np.array(k), np.array(fy), np.array(H), np.array(ground))


def link_history(
    masses: list[float],
    links: list[dict[str, Any]],
    acceleration: list[float],
    dt: float,
    alpha: float = 0.0,
    beta: float = 0.0,
    max_iterations: int = 40,
    tolerance: float = 1e-9,
) -> dict[str, Any]:
    """Uniform base excitation, average-acceleration Newmark and return mapping.

    Relative displacements and velocities start at zero. Trial plastic state
    is committed only after equilibrium convergence. Rayleigh damping uses
    initial elastic stiffness, not the changing tangent.
    """
    net = parse_network(masses, links)
    require(isinstance(acceleration, list) and 2 <= len(acceleration) <= 6000, "Record length 2–6000")
    ag = np.array(vector(acceleration, len(acceleration), "ground acceleration m/s²", -1000, 1000))
    dt = num(dt, "dt s", 1e-5, 2)
    alpha = num(alpha, "mass damping", 0, 1000)
    beta = num(beta, "stiffness damping", 0, 1000)
    max_iterations = integer(max_iterations, "iterations", 2, 100)
    tolerance = num(tolerance, "relative tolerance", 1e-12, 1e-5)
    B, k, fy, H = net.incidence, net.stiffness, net.yield_force, net.hardening
    M = np.diag(net.mass)
    K = B.T @ (k[:, None] * B)
    C = alpha * M + beta * K
    u = np.zeros(len(masses))
    v = u.copy()
    a = -ag[0] * np.ones_like(u)
    plastic = np.zeros(len(k))
    work = diss = visc = 0.0
    history = []

    def state(x: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        trial = k * (B @ x - p)
        eta = trial - H * p
        gamma = np.maximum(np.abs(eta) - fy, 0) / (k + H)
        new_p = p + gamma * np.sign(eta)
        q = k * (B @ x - new_p)
        tangent = np.where(gamma > 0, k * H / (k + H), k)
        return q, tangent, new_p, gamma

    def record(step: int, q: np.ndarray, residuals: list[float]) -> None:
        strain_energy = 0.5 * (np.dot(k, (B @ u - plastic) ** 2) + np.dot(H, plastic**2))
        kinetic = 0.5 * np.dot(net.mass, v**2)
        # Support resultant includes the initial-stiffness proportional damping
        # contribution; mass-proportional damping is an inertial reference term.
        base = np.sum(q[net.ground_links]) + beta * np.sum((k * (B @ v))[net.ground_links])
        history.append(
            {
                "time_s": step * dt,
                "displacement_m": u.copy(),
                "velocity_m_s": v.copy(),
                "absolute_acceleration_m_s2": a + ag[step],
                "link_deformation_m": B @ u,
                "link_force_N": q.copy(),
                "plastic_deformation_m": plastic.copy(),
                "base_link_reaction_N": base,
                "iteration_relative_residuals": residuals,
                "input_work_J": work,
                "kinetic_energy_J": kinetic,
                "stored_energy_J": strain_energy,
                "plastic_dissipation_J": diss,
                "viscous_dissipation_J": visc,
                "energy_balance_error_J": work - kinetic - strain_energy - diss - visc,
            }
        )

    record(0, np.zeros(len(k)), [0.0])
    for step in range(1, len(ag)):
        up = u + dt * v + dt**2 * a / 4
        vp = v + dt * a / 2
        F = -net.mass * ag[step]
        x = up.copy()
        residuals = []
        for _ in range(max_iterations):
            q, tangent, p_new, gamma = state(x, plastic)
            an = 4 * (x - up) / dt**2
            vn = vp + dt * an / 2
            residual = F - M @ an - C @ vn - B.T @ q
            scale = max(1.0, np.linalg.norm(F), np.linalg.norm(M @ an), np.linalg.norm(B.T @ q))
            err = float(np.linalg.norm(residual) / scale)
            residuals.append(err)
            if err <= tolerance:
                break
            jac = B.T @ (tangent[:, None] * B) + 4 * M / dt**2 + 2 * C / dt
            x += solve(jac, residual, assume_a="pos")
        else:
            raise ValueError(f"Nonlinear equilibrium failed at sample {step}; no partial acceptance")
        work += float((-net.mass * (ag[step - 1] + ag[step]) / 2) @ (x - u))
        vv = (v + vn) / 2
        visc += float(dt * (vv @ C @ vv))
        yielded = np.isfinite(fy)
        diss += float(fy[yielded] @ gamma[yielded])
        u, v, a, plastic = x, vn, an, p_new
        record(step, q, residuals)
    peak_u = np.max(np.abs([row["displacement_m"] for row in history]), axis=0)
    peak_q = np.max(np.abs([row["link_force_N"] for row in history]), axis=0)
    return plain(
        {
            "input_sha256": index_hash(
                {
                    "masses": masses,
                    "links": links,
                    "acceleration": acceleration,
                    "dt": dt,
                    "alpha": alpha,
                    "beta": beta,
                    "max_iterations": max_iterations,
                    "tolerance": tolerance,
                }
            ),
            "history": history,
            "peak_displacement_m": peak_u,
            "peak_link_force_N": peak_q,
            "max_equilibrium_residual": max(row["iteration_relative_residuals"][-1] for row in history),
            "plastic_dissipation_J": diss,
            "max_energy_balance_error_J": max(abs(row["energy_balance_error_J"]) for row in history),
            "scope": "Scalar translational network, uniform base excitation, kinematic plasticity; no full 3D nonlinear frame qualification.",
        }
    )
