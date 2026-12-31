"""Selected source functions from user library eng_cae/fracture_fatigue.py.
No industry qualification implied.
"""

from __future__ import annotations
import math
import numpy as np


def k_centre_crack(sigma: float, a: float, W: float) -> float:
    """Through crack 2a in a plate of width W (Feddersen secant correction)."""
    return sigma * math.sqrt(math.pi * a) * math.sqrt(1 / math.cos(math.pi * a / W))


def k_edge_crack(sigma: float, a: float, W: float) -> float:
    """Single edge crack depth a in a plate of width W under tension (Gross-Brown, a/W <= 0.6)."""
    r = a / W
    Y = 1.12 - 0.231 * r + 10.55 * r**2 - 21.72 * r**3 + 30.39 * r**4
    return Y * sigma * math.sqrt(math.pi * a)


def k_surface_crack(sigma: float, a: float, c: float, t: float, W: float, phi: float = math.pi / 2) -> float:
    """Newman-Raju (1981) semi-elliptical surface crack, depth a, half-length c, plate thickness t, width W; tension.
    phi = pi/2 deepest point, phi = 0 surface point. Valid a/c <= 1, a/t < 0.8."""
    ac, at = a / c, a / t
    Q = 1 + 1.464 * ac**1.65
    M1 = 1.13 - 0.09 * ac
    M2 = -0.54 + 0.89 / (0.2 + ac)
    M3 = 0.5 - 1 / (0.65 + ac) + 14 * (1 - ac) ** 24
    g = 1 + (0.1 + 0.35 * at**2) * (1 - math.sin(phi)) ** 2
    fphi = (ac**2 * math.cos(phi) ** 2 + math.sin(phi) ** 2) ** 0.25
    fw = math.sqrt(1 / math.cos(math.pi * c / W * math.sqrt(at)))
    F = (M1 + M2 * at**2 + M3 * at**4) * g * fphi * fw
    return sigma * math.sqrt(math.pi * a / Q) * F


def fad_option1(K_I: float, K_mat: float, sigma_ref: float, sigma_y: float, sigma_u: float) -> dict:
    """BS 7910 / R6 Option 1 failure assessment diagram: Kr vs Lr, f(Lr) = (1 + Lr^2/2)^-1/2 (0.3 + 0.7 e^{-0.6 Lr^6})."""
    Kr, Lr = K_I / K_mat, sigma_ref / sigma_y
    Lr_max = 0.5 * (sigma_y + sigma_u) / sigma_y
    f = (1 + 0.5 * Lr**2) ** -0.5 * (0.3 + 0.7 * math.exp(-0.6 * Lr**6)) if Lr <= Lr_max else 0.0
    return {
        "Kr": Kr,
        "Lr": Lr,
        "f_Lr": f,
        "acceptable": Kr <= f and Lr <= Lr_max,
        "reserve_factor": f / Kr if Kr > 0 else float("inf"),
    }


def kachanov_rupture(sigma: float, A: float, r: float, k: float = 0.0) -> float:
    """Kachanov-Rabotnov: Ddot = A (sigma/(1-D))^r / (1-D)^k -> t_R = 1 / ((r + k + 1) A sigma^r)."""
    return 1.0 / ((r + k + 1) * A * sigma**r)


def kachanov_history(sigma: float, A: float, r: float, t: np.ndarray) -> np.ndarray:
    tR = kachanov_rupture(sigma, A, r)
    return 1 - np.clip(1 - t / tR, 0, None) ** (1 / (r + 1))


def _normals(n_theta: int = 18, n_phi: int = 36) -> np.ndarray:
    out = []
    for th in np.linspace(0, np.pi / 2, n_theta + 1):
        for ph in np.linspace(0, np.pi, n_phi, endpoint=False) if th > 0 else [0.0]:
            out.append([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
    return np.array(out)


def _plane_signals(T: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normal stress history and shear-vector history on plane n for a tensor history T (nt, 3, 3)."""
    tvec = np.einsum("kij,j->ki", T, n)
    sn = tvec @ n
    tau = tvec - sn[:, None] * n
    return sn, tau


def _shear_amplitude(tau: np.ndarray) -> float:
    """Minimum circumscribed circle radius approximated by half the max chord (longest projection)."""
    best = 0.0
    for ang in np.linspace(0, np.pi, 36, endpoint=False):
        # project onto in-plane directions
        u, s, vt = np.linalg.svd(tau - tau.mean(0), full_matrices=False)
        d = vt[0] * math.cos(ang) + (vt[1] if len(vt) > 1 else 0) * math.sin(ang)
        pr = tau @ d
        best = max(best, 0.5 * (pr.max() - pr.min()))
    return best


def findley(T: np.ndarray, k: float) -> dict:
    """Findley: max over planes of tau_a + k sigma_n,max."""
    best = (-np.inf, None)
    for n in _normals():
        sn, tau = _plane_signals(T, n)
        val = _shear_amplitude(tau) + k * sn.max()
        if val > best[0]:
            best = (val, n)
    return {"damage_parameter": float(best[0]), "critical_plane": best[1].tolist()}


def fatemi_socie(E_tensor: np.ndarray, S_tensor: np.ndarray, sy: float, kfs: float = 1.0) -> dict:
    best = (-np.inf, None)
    for n in _normals():
        _, gam = _plane_signals(E_tensor, n)
        sn, _ = _plane_signals(S_tensor, n)
        val = 2 * _shear_amplitude(gam) * (1 + kfs * sn.max() / sy)
        if val > best[0]:
            best = (val, n)
    return {"damage_parameter": float(best[0]), "critical_plane": best[1].tolist()}


def dang_van(S: np.ndarray, a: float, b: float) -> dict:
    """Dang Van: max over time and planes of tau(t) + a p(t) <= b (mesoscopic shear after the deviatoric mean is
    removed; mean approximated by the centre of the deviatoric path)."""
    p = np.trace(S, axis1=1, axis2=2) / 3
    dev = S - p[:, None, None] * np.eye(3)
    dev_c = dev - 0.5 * (dev.max(0) + dev.min(0))
    worst = 0.0
    for n in _normals(9, 18):
        _, tau = _plane_signals(dev_c, n)
        worst = max(worst, float((np.linalg.norm(tau, axis=1) + a * p).max()))
    return {"dang_van_max": worst, "limit_b": b, "safe": worst <= b, "factor": b / worst if worst > 0 else float("inf")}
