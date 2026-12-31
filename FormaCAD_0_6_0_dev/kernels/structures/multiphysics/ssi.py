"""Selected source functions from user library civil/ssi.py.
No industry qualification implied.
"""

from __future__ import annotations
import math
import numpy as np
from scipy.linalg import eigh


def circular_footing_stiffness(G, nu, R, D=0.0):
    Kv = 4 * G * R / (1 - nu)
    Kh = 8 * G * R / (2 - nu)
    Kr = 8 * G * R**3 / (3 * (1 - nu))
    Kt = 16 * G * R**3 / 3
    e = D / R
    return {"Kv": Kv * (1 + 0.54 * e), "Kh": Kh * (1 + 2 * e / 3), "Kr": Kr * (1 + 2 * e), "Kt": Kt * (1 + 2.67 * e)}


def impedance(a0, mode, G, nu, R, rho):
    """Cone-model frequency dependence: k(a0) = K (1 - beta a0^2) style factors with radiation dashpots."""
    st = circular_footing_stiffness(G, nu, R)
    Vs = math.sqrt(G / rho)
    Vs * math.sqrt(2 * (1 - nu) / (1 - 2 * nu))
    Vla = min(3.4 * Vs / (math.pi * (1 - nu)), 2 * Vs)
    if mode == "h":
        return st["Kh"], rho * Vs * math.pi * R * R
    if mode == "v":
        return st["Kv"], rho * Vla * math.pi * R * R
    I = math.pi * R**4 / 4
    kr = st["Kr"] * (1 - 0.2 * a0**2 / (1 + a0**2))
    c = rho * Vla * I * a0**2 / (1 + a0**2)
    return kr, c


def flexible_base_period(m, k, h, Kh, Kr):
    T = 2 * math.pi * math.sqrt(m / k)
    return T * math.sqrt(1 + k / Kh + k * h * h / Kr), T


def ssi_modal(m, k, h, Kh, Kr, m_f=1e-9, I_f=1e-9):
    """DOFs: structure relative displacement u, base sway x, base rocking th (massless foundation by default)."""
    M = np.diag([m, m_f, I_f])
    M[0, 1] = M[1, 0] = 0
    # total displacement of mass = u + x + h th ; write in coordinates q = [u_t, x, th] with u_t total
    K = np.array([[k, -k, -k * h], [-k, k + Kh, k * h], [-k * h, k * h, k * h * h + Kr]])
    w2 = eigh(K, M, eigvals_only=True)
    return 2 * math.pi / math.sqrt(w2.min())


def effective_damping(T_tilde, T, zeta_s, zeta_f=0.0):
    r = T / T_tilde
    return zeta_f + zeta_s * r**3


def boussinesq_rigid_punch_settlement(P, R, G, nu, n=4000):
    """Settlement at the centre of a rigid punch from its contact pressure p(r) = P / (2 pi R sqrt(R^2 - r^2))."""
    # point-load surface settlement w = P (1 - nu) / (2 pi G r); integrate over rings (substitution r = R sin t)
    t = (np.arange(n) + 0.5) * (math.pi / 2) / n
    r = R * np.sin(t)
    dr = R * np.cos(t) * (math.pi / 2) / n
    p = P / (2 * math.pi * R * np.sqrt(R * R - r * r))
    return float(np.sum(p * 2 * math.pi * r * dr * (1 - nu) / (2 * math.pi * G * r)))
