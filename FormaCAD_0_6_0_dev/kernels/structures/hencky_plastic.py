"""Objective material-frame logarithmic-strain J2 inelasticity for T4 solids."""

from __future__ import annotations
import numpy as np
from kernels.structures.j2_plastic import update, constitutive
from kernels.structures.nonlinear_mixed import _gradient
from kernels.structures.schema import require, num, vector
from kernels.structures.engine import plain

SQ = np.sqrt(2.0)


def mandel(A: np.ndarray) -> np.ndarray:
    """Symmetric tensor to orthonormal Mandel coordinates."""
    return np.array([A[0, 0], A[1, 1], A[2, 2], SQ * A[0, 1], SQ * A[1, 2], SQ * A[2, 0]])


def tensor(v: np.ndarray) -> np.ndarray:
    """Inverse Mandel mapping."""
    x, y, z, a, b, c = v
    return np.array([[x, a / SQ, c / SQ], [a / SQ, y, b / SQ], [c / SQ, b / SQ, z]])


def hencky_response(F: np.ndarray, ep: np.ndarray, alpha: float, material: tuple) -> tuple:
    """Additive right-Hencky J2 return, objective under spatial rotation.

    P is the exact chain-rule derivative from the work-conjugate logarithmic
    stress. This is a material-frame logarithmic constitutive approximation,
    NOT general multiplicative plasticity for noncoaxial large shear.
    """
    J = float(np.linalg.det(F))
    require(J > 1e-7, "Inverted plastic deformation")
    c, Q = np.linalg.eigh(F.T @ F)
    require(np.min(c) > 1e-10 and np.max(c) < 1e10, "Logarithmic strain range")
    log = np.log(c)
    e = mandel((Q * (0.5 * log)) @ Q.T)
    s, D, new, a = update(e, ep, alpha, *material)
    C = constitutive(*material)[2]
    ee = e - new
    energy = 0.5 * ee @ C @ ee + 0.5 * material[3] * a * a
    # Frechet derivative of log(C): divided differences, repeated-root limit.
    diff = c[:, None] - c[None, :]
    near = abs(diff) < 1e-8 * np.maximum(c[:, None], c[None, :])
    L = np.empty((3, 3))
    L[near] = (2 / (c[:, None] + c[None, :]))[near]
    logs = log[:, None] - log[None, :]
    np.divide(logs, diff, out=L, where=~near)
    P = F @ Q @ (L * (Q.T @ tensor(s) @ Q)) @ Q.T
    return P, new, a, float(energy), J


def plastic_tet(X: np.ndarray, x: np.ndarray, state: tuple, material: tuple, tangent: bool = True) -> tuple:
    """Constant-strain tetrahedron with trial-state force and numerical tangent."""
    G = _gradient(X)
    V = float(np.linalg.det(X[1:] - X[0]) / 6)
    require(V > 1e-15, "Nonpositive reference tetra volume")
    F = x.T @ G
    ep, alpha = state
    P, new, a, W, J = hencky_response(F, ep, alpha, material)
    fint = (G @ P.T).ravel() * V
    K = None
    if tangent:
        A = np.empty((3, 3, 3, 3))
        h = 1e-6 * max(1.0, np.linalg.norm(F))
        for i in range(3):
            for j in range(3):
                d = np.zeros((3, 3))
                d[i, j] = h
                A[:, :, i, j] = (
                    hencky_response(F + d, ep, alpha, material)[0] - hencky_response(F - d, ep, alpha, material)[0]
                ) / (2 * h)
        K = np.einsum("aJ,iJkL,bL->aibk", G, A, G).reshape(12, 12) * V
    return fint, K, (new, a), W * V, J, V


def hencky_material_path(deformations: list, E: float, nu: float, yield_stress: float, hardening: float = 0.0) -> dict:
    """Finite rotation and uniaxial/shear history of logarithmic J2 material."""
    mat = (
        num(E, "E", 1, 1e15),
        num(nu, "nu", -0.9, 0.499),
        num(yield_stress, "yield stress", 1e-8, 1e15),
        num(hardening, "hardening", 0, 1e15),
    )
    require(isinstance(deformations, list) and 1 <= len(deformations) <= 1000, "Deformation history size")
    ep = np.zeros(6)
    alpha = 0.0
    history = []
    for row in deformations:
        F = np.array([vector(v, 3, "deformation row", -1e5, 1e5) for v in row])
        require(F.shape == (3, 3), "3x3 deformation gradient")
        P, ep, alpha, W, J = hencky_response(F, ep, alpha, mat)
        history.append(
            {
                "first_piola_Pa": P,
                "cauchy_Pa": P @ F.T / J,
                "equivalent_plastic_strain": alpha,
                "plastic_log_strain_mandel": ep.copy(),
                "stored_energy_density_J_m3": W,
                "J": J,
            }
        )
    return plain(
        {
            "history": history,
            "scope": "Objective material-frame additive logarithmic J2; not general multiplicative finite plasticity",
        }
    )
