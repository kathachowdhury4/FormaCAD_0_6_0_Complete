"""Selected source functions from user library civil/advanced_analysis.py.
No industry qualification implied.
"""

from __future__ import annotations
import math
import numpy as np
from scipy import integrate, optimize


def continuous_beam(spans, EI, loads, settlements=None) -> dict:
    """Direct stiffness on rotations + vertical DOFs; supports at span ends (pinned); loads: list of
    (span_index, 'udl', w) or (span_index, 'point', P, a). Returns support reactions and moments."""
    n = len(spans) + 1
    ndof = 2 * n
    K = np.zeros((ndof, ndof))
    F = np.zeros(ndof)
    for i, L in enumerate(spans):
        k = (
            EI
            / L**3
            * np.array(
                [
                    [12, 6 * L, -12, 6 * L],
                    [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                    [-12, -6 * L, 12, -6 * L],
                    [6 * L, 2 * L * L, -6 * L, 4 * L * L],
                ]
            )
        )
        d = [2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3]
        K[np.ix_(d, d)] += k
        for ld in loads:
            if ld[0] != i:
                continue
            if ld[1] == "udl":
                w = ld[2]
                fe = np.array([w * L / 2, w * L * L / 12, w * L / 2, -w * L * L / 12])
            else:
                P, a = ld[2], ld[3]
                b = L - a
                fe = np.array(
                    [
                        P * b * b * (3 * a + b) / L**3,
                        P * a * b * b / L**2,
                        P * a * a * (a + 3 * b) / L**3,
                        -P * a * a * b / L**2,
                    ]
                )
            F[d] -= fe
    U = np.zeros(ndof)
    fixed = [2 * j for j in range(n)]
    for j, s in enumerate(settlements or [0] * n):
        U[2 * j] = s
    free = [d for d in range(ndof) if d not in fixed]
    U[free] = np.linalg.solve(K[np.ix_(free, free)], F[free] - K[np.ix_(free, fixed)] @ U[fixed])
    R = K @ U - F
    M_sup = []
    for i, L in enumerate(spans):
        k = (
            EI
            / L**3
            * np.array(
                [
                    [12, 6 * L, -12, 6 * L],
                    [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                    [-12, -6 * L, 12, -6 * L],
                    [6 * L, 2 * L * L, -6 * L, 4 * L * L],
                ]
            )
        )
        d = [2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3]
        fe = np.zeros(4)
        for ld in loads:
            if ld[0] != i:
                continue
            if ld[1] == "udl":
                w = ld[2]
                fe += np.array([w * L / 2, w * L * L / 12, w * L / 2, -w * L * L / 12])
            else:
                P, a = ld[2], ld[3]
                b = L - a
                fe += np.array(
                    [
                        P * b * b * (3 * a + b) / L**3,
                        P * a * b * b / L**2,
                        P * a * a * (a + 3 * b) / L**3,
                        -P * a * a * b / L**2,
                    ]
                )
        f = k @ U[d] + fe
        M_sup.append((f[1], -f[3]))
    return {"reactions": R[0::2], "rotations": U[1::2], "end_moments": M_sup}


def three_hinged_arch(L, h, w) -> dict:
    H = w * L * L / (8 * h)
    V = w * L / 2
    return {"H": H, "V": V, "M_max": 0.0}


def two_hinged_parabolic(L, h, P, a, EI=1.0) -> float:
    """Horizontal thrust under a point load (secant-variation assumption, axial ignored): H = 5 P a (L^3 - 2 L a^2 + a^3) / (8 h L^3)."""
    return 5 * P * a * (L**3 - 2 * L * a * a + a**3) / (8 * h * L**3)


def influence_line_reaction(spans, EI, support, n_pts=200) -> dict:
    xs = np.linspace(0, sum(spans), n_pts)
    IL = []
    edges = np.r_[0, np.cumsum(spans)]
    for x in xs:
        i = min(np.searchsorted(edges, x, side="right") - 1, len(spans) - 1)
        a = x - edges[i]
        r = continuous_beam(spans, EI, [(i, "point", 1.0, min(max(a, 1e-9), spans[i] - 1e-9))])
        IL.append(r["reactions"][support])
    return {"x": xs, "IL": np.array(IL)}


def beam_on_foundation(P, k, EI, x=0.0) -> dict:
    beta = (k / (4 * EI)) ** 0.25
    w = P * beta / (2 * k) * math.exp(-beta * abs(x)) * (math.cos(beta * x) + math.sin(beta * abs(x)))
    return {"beta": beta, "w": w, "M0": P / (4 * beta)}


def elastica_cantilever(P, L, EI) -> dict:
    """Large deflection of a tip-loaded cantilever: solve EI theta'' = -P cos(theta) (shooting); returns tip
    horizontal shortening and vertical deflection."""

    def shoot(t0):
        sol = integrate.solve_ivp(
            lambda s, y: [y[1], -P / EI * math.cos(y[0])], [0, L], [0.0, t0], rtol=1e-10, atol=1e-12
        )
        return sol.y[1, -1]

    k0 = optimize.brentq(shoot, 0.0, 50 * P * L / EI + 1.0)
    sol = integrate.solve_ivp(
        lambda s, y: [y[1], -P / EI * math.cos(y[0]), math.cos(y[0]), math.sin(y[0])],
        [0, L],
        [0.0, k0, 0.0, 0.0],
        rtol=1e-10,
        atol=1e-12,
    )
    return {"tip_vertical": sol.y[3, -1], "tip_horizontal": sol.y[2, -1], "linear": P * L**3 / (3 * EI)}
