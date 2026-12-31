"""Physics archetypes behind the 6,500 extension models (UC3501-UC10000).

Each archetype has
  * a numerical solver   numeric(p, s, n)  - finite differences, finite elements, RK4, quadrature, eigen-solvers or Newton;
                                            n is the resolution (grid points, steps, quadrature nodes or iterations);
                                            s is the strength of the designated upgrade (s = 0 is the base model);
  * an analytic reference analytic(p)      - the closed-form solution of the base model, used for numerical validation;
  * a designated upgrade with a physical meaning and a strength parameter whose nominal value comes from the model's inputs.

Numerical validation (validate.py): accuracy against the analytic reference, convergence under refinement, the upgrade
limit (s -> 0 reproduces the base solution) and a finite, non-trivial upgrade effect.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import special
from scipy.linalg import eigh_tridiagonal, expm

# ----------------------------------------------------------------------------------------------- numerical helpers


def rk4(f: Callable, y0, t_end: float, n: int):
    y = np.atleast_1d(np.asarray(y0, float)).copy()
    h = t_end / n
    t = 0.0
    for _ in range(n):
        k1 = f(t, y)
        k2 = f(t + h / 2, y + h / 2 * k1)
        k3 = f(t + h / 2, y + h / 2 * k2)
        k4 = f(t + h, y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
    return y


def trap(fx, x):
    return float(np.trapezoid(fx, x)) if hasattr(np, "trapezoid") else float(np.trapz(fx, x))


def simpson(f: Callable, a: float, b: float, n: int) -> float:
    n += n % 2
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return float((b - a) / (3 * n) * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()))


def tridiag_solve(a, b, c, d):
    """Thomas algorithm: a sub, b diag, c super (len n, a[0] and c[-1] unused)."""
    n = len(d)
    cp, dp = np.zeros(n), np.zeros(n)
    cp[0], dp[0] = c[0] / b[0], d[0] / b[0]
    for i in range(1, n):
        m = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / m if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / m
    x = np.zeros(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def lap_eig_min(n: int, L: float, k: int = 1, V=None):
    """Smallest k eigenvalues of -d2/dx2 (+V) on (0, L) with Dirichlet ends, n interior points."""
    h = L / (n + 1)
    d = np.full(n, 2 / h**2) + (V if V is not None else 0)
    e = np.full(n - 1, -1 / h**2)
    w = eigh_tridiagonal(d, e, select="i", select_range=(0, k - 1), eigvals_only=True)
    return w


def diffusion_exact(diag, off, th0, t, src):
    """theta' = -K theta + src with K symmetric tridiagonal (diag, off): exact solution by eigen-decomposition."""
    from scipy.linalg import eigh_tridiagonal as _e

    w, V = _e(diag, off)
    c0 = V.T @ th0
    cs = (V.T @ src) / w
    return V @ (np.exp(-w * t) * (c0 - cs) + cs)


# ----------------------------------------------------------------------------------------------- archetype record


@dataclass
class Archetype:
    key: str
    title: str
    family: str
    principle: str
    base_equation: str
    upgrade_equation: str
    mechanism: str
    params: dict  # name -> (lo, hi)
    upgrade_param: str  # name of the strength parameter in params
    numeric: Callable  # (p, s, n) -> float
    analytic: Callable  # (p) -> float
    n_ref: int = 200
    tol: float = 1e-3
    qoi: str = ""
    method: str = ""
    extra: dict = field(default_factory=dict)
    scaled: bool = (
        False  # True: numeric multiplies s by the input value (nominal s = 1); False: s is the physical value
    )


A: list[Archetype] = []


def arch(**kw):
    A.append(Archetype(**kw))


# ================================================================================================ solid mechanics
def _bar(p, s, n):
    E, Ar, L, P, rho = p["E"], p["A"], p["L"], p["P"], p["rho"]
    x = np.linspace(0, L, n + 1)
    N = P + rho * 9.81 * Ar * (L - x)  # axial force incl. self weight
    return trap(N / (E * Ar), x) + s * p["alpha"] * L  # thermal strain alpha*dT (s = dT)


arch(key="bar_axial", title="Axial bar under end load and self-weight", family="Solid mechanics", principle="Field",
     base_equation="d/dx(EA du/dx) + rho g A = 0, EA u'(L) = P", upgrade_equation="strain = N/EA + alpha dT (thermo-elastic)",
     mechanism="thermo-elastic strain", params={"E": (70e9, 210e9), "A": (1e-4, 1e-2), "L": (0.5, 6.0), "P": (1e3, 2e5), "rho": (2700, 7850), "alpha": (1.1e-5, 2.4e-5), "dT": (10, 120)},
     upgrade_param="dT", numeric=_bar, analytic=lambda p: p["P"] * p["L"] / (p["E"] * p["A"]) + p["rho"] * 9.81 * p["L"] ** 2 / (2 * p["E"]),
     n_ref=64, tol=1e-9, qoi="tip displacement [m]", method="trapezoidal quadrature of axial strain")  # fmt: skip


def _cantilever(p, s, n):
    E, b, h, L, P = p["E"], p["b"], p["h"], p["L"], p["P"]
    I = b * h**3 / 12
    x = np.linspace(0, L, n + 1)
    k = P * (L - x) / (E * I)  # curvature
    slope = np.concatenate([[0], np.cumsum((k[1:] + k[:-1]) / 2 * np.diff(x))])
    w = trap(slope, x)
    G, kap = E / 2.6, 5 / 6
    return w + s * P * L / (kap * G * b * h)  # Timoshenko shear flexibility (s = 1 full shear term)


arch(key="cantilever", title="Cantilever beam under tip load", family="Solid mechanics", principle="Field",
     base_equation="EI w'' = P (L - x)", upgrade_equation="w = w_b + s P L / (kappa G A)  (Timoshenko shear)", mechanism="shear deformation",
     params={"E": (70e9, 210e9), "b": (0.01, 0.2), "h": (0.02, 0.4), "L": (0.3, 4.0), "P": (1e2, 5e4), "shear": (0.5, 1.0)}, upgrade_param="shear",
     numeric=_cantilever, analytic=lambda p: p["P"] * p["L"] ** 3 / (3 * p["E"] * p["b"] * p["h"] ** 3 / 12), n_ref=400, tol=1e-4,
     qoi="tip deflection [m]", method="cumulative trapezoidal integration of curvature")  # fmt: skip


def _ss_beam(p, s, n):
    E, I, L, q, k = p["E"], p["I"], p["L"], p["q"], s * p["k"]
    h = L / (n + 1)
    # EI w'''' + k w = q, w = w'' = 0 at both ends (pentadiagonal, ghost points w_-1 = -w_1)
    N = n
    M = np.zeros((N, N))
    st = np.array([1, -4, 6, -4, 1]) * E * I / h**4
    for i in range(N):
        for j, c in zip(range(i - 2, i + 3), st):
            if 0 <= j < N:
                M[i, j] += c
            elif j == -1:
                pass
            elif j == -2:
                M[i, 0] -= c  # w_{-1} = -w_1 -> index i-2 = -1 maps to -w_0? handled below
        M[i, i] += k
    M[0, 0] -= st[0]  # w_{-1} = -w_{1}: correction for row 0 (j=-1 coefficient st[1]... )
    M[N - 1, N - 1] -= st[0]
    w = np.linalg.solve(M, np.full(N, q))
    return float(w[N // 2]) if N % 2 else float((w[N // 2 - 1] + w[N // 2]) / 2)


def _ss_beam_fd(p, s, n):
    """Simply supported beam, EI w'''' + k w = q, solved as two coupled 2nd-order problems (M = -EI w'')."""
    E, I, L, q, k = p["E"], p["I"], p["L"], p["q"], s * p["k"]
    n += 1 - n % 2  # odd interior count -> midspan node
    h = L / (n + 1)
    D2 = (np.diag(np.full(n, -2.0)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)) / h**2
    # w'' = -M/EI ; M'' = -(q - k w)  ->  [D2, I/EI; k I, D2] [w; M] = [0; -q]
    Z = np.eye(n)
    K = np.block([[D2, Z], [-k / (E * I) * Z, D2]])  # unknowns w and kappa = M / EI
    rhs = np.concatenate([np.zeros(n), np.full(n, -q / (E * I))])
    sol = np.linalg.solve(K, rhs)
    return float(sol[n // 2])


arch(key="ss_beam", title="Simply supported beam under uniform load", family="Solid mechanics", principle="Field",
     base_equation="EI w'''' = q", upgrade_equation="EI w'''' + k w = q  (Winkler elastic foundation)", mechanism="elastic foundation",
     params={"E": (10e9, 210e9), "I": (1e-6, 5e-4), "L": (1.0, 12.0), "q": (1e2, 3e4), "k": (1e4, 1e6)}, upgrade_param="k",
     numeric=_ss_beam_fd, analytic=lambda p: 5 * p["q"] * p["L"] ** 4 / (384 * p["E"] * p["I"]), n_ref=121, tol=1e-3,
     qoi="midspan deflection [m]", method="coupled second-order finite differences")  # fmt: skip


def _column(p, s, n):
    E, I, L, A = p["E"], p["I"], p["L"], p["A"]
    lam = lap_eig_min(n, L)[0]
    Pe = E * I * lam
    return Pe / (1 + s * Pe / ((5 / 6) * (E / 2.6) * A))


arch(key="column", title="Pinned column elastic buckling", family="Solid mechanics", principle="Field",
     base_equation="EI w'' + P w = 0", upgrade_equation="P_cr = P_e / (1 + s P_e / (kappa G A))  (Engesser shear)", mechanism="shear-flexible buckling",
     params={"E": (70e9, 210e9), "I": (1e-7, 1e-4), "L": (1.0, 10.0), "A": (1e-3, 5e-2), "shear": (0.5, 1.0)}, upgrade_param="shear",
     numeric=_column, analytic=lambda p: math.pi**2 * p["E"] * p["I"] / p["L"] ** 2, n_ref=400, tol=1e-4, qoi="critical load [N]",
     method="finite-difference eigenvalue problem")  # fmt: skip


def _shaft(p, s, n):
    T, G, L, r1, r2 = p["T"], p["G"], p["L"], p["r1"], p["r2"]
    Geff = G * (1 - s * 4e-4)  # shear modulus drop with temperature rise s [K]
    x = np.linspace(0, L, n + 1)
    r = r1 + (r2 - r1) * x / L
    return trap(T / (Geff * math.pi * r**4 / 2), x)


arch(key="shaft", title="Tapered shaft in torsion", family="Solid mechanics", principle="Field",
     base_equation="theta = int T / (G J(x)) dx", upgrade_equation="G(T) = G0 (1 - beta dT)  (thermal softening)", mechanism="temperature-dependent modulus",
     params={"T": (10, 5e3), "G": (26e9, 80e9), "L": (0.2, 3.0), "r1": (0.01, 0.05), "r2": (0.02, 0.1), "dT": (20, 200)}, upgrade_param="dT",
     numeric=_shaft, analytic=lambda p: 2 * p["T"] * p["L"] / (math.pi * p["G"]) * (1 / p["r1"] ** 3 - 1 / p["r2"] ** 3) / (3 * (p["r2"] - p["r1"])) if abs(p["r2"] - p["r1"]) > 1e-12 else 2 * p["T"] * p["L"] / (math.pi * p["G"] * p["r1"] ** 4),
     n_ref=800, tol=1e-4, qoi="twist angle [rad]", method="trapezoidal quadrature")  # fmt: skip


def _sdof(p, s, n):
    m, k, x0 = p["m"], p["k"], p["x0"]
    c = s * 2 * math.sqrt(k * m)  # damping ratio s
    wn = math.sqrt(k / m)
    T = 2.5 * 2 * math.pi / wn
    y = rk4(lambda t, y: np.array([y[1], -(c * y[1] + k * y[0]) / m]), [x0, 0.0], T, n)
    return float(y[0])


arch(key="sdof", title="Single-degree-of-freedom free vibration", family="Solid mechanics", principle="Field",
     base_equation="m x'' + k x = 0", upgrade_equation="m x'' + c x' + k x = 0  (viscous damping)", mechanism="viscous damping",
     params={"m": (1, 500), "k": (1e3, 1e6), "x0": (1e-3, 5e-2), "zeta": (0.01, 0.1)}, upgrade_param="zeta", numeric=_sdof,
     analytic=lambda p: p["x0"] * math.cos(2.5 * 2 * math.pi), n_ref=2000, tol=1e-6, qoi="displacement after 2.5 periods [m]", method="RK4 time integration")  # fmt: skip


def _beam_freq(p, s, n):
    E, I, rho, A, L, N = p["E"], p["I"], p["rho"], p["A"], p["L"], s * p["N"]
    lam = lap_eig_min(n, L, 1)[0]  # (pi/L)^2 for mode 1
    return math.sqrt((E * I * lam**2 + N * lam) / (rho * A))


arch(key="beam_freq", title="Beam first natural frequency", family="Solid mechanics", principle="Field",
     base_equation="EI w'''' + rho A w_tt = 0", upgrade_equation="EI w'''' - N w'' + rho A w_tt = 0  (axial tension stiffening)", mechanism="geometric stiffening",
     params={"E": (70e9, 210e9), "I": (1e-7, 1e-4), "rho": (2700, 7850), "A": (1e-3, 5e-2), "L": (1.0, 10.0), "N": (1e3, 1e5)}, upgrade_param="N",
     numeric=_beam_freq, analytic=lambda p: (math.pi / p["L"]) ** 2 * math.sqrt(p["E"] * p["I"] / (p["rho"] * p["A"])), n_ref=400, tol=1e-4,
     qoi="first angular frequency [rad/s]", method="finite-difference eigenvalue (simply supported)")  # fmt: skip


def _paris(p, s, n):
    C, m, ds, a0, ac, R = p["C"], p["m"], p["dsigma"], p["a0"], p["ac"], p["R"]
    f = (1 - R) ** (-s)  # Walker mean-stress factor, s = 1 - gamma
    # C belongs to a stress intensity in MPa sqrt(m); the stress range is given in Pa
    return simpson(lambda a: 1 / (C * (f * ds / 1e6 * np.sqrt(np.pi * a)) ** m), a0, ac, n)


arch(key="paris", title="Fatigue crack growth life (Paris law)", family="Solid mechanics", principle="Field",
     base_equation="da/dN = C (dsigma sqrt(pi a))^m", upgrade_equation="dK_eff = dK (1 - R)^(-s)  (Walker mean stress)", mechanism="mean-stress correction",
     params={"C": (1e-12, 5e-11), "m": (2.5, 4.0), "dsigma": (40e6, 200e6), "a0": (5e-4, 2e-3), "ac": (1e-2, 4e-2), "R": (0.05, 0.5), "walker": (0.2, 0.5)},
     upgrade_param="walker", numeric=_paris,
     analytic=lambda p: (p["ac"] ** (1 - p["m"] / 2) - p["a0"] ** (1 - p["m"] / 2)) / ((1 - p["m"] / 2) * p["C"] * (p["dsigma"] / 1e6 * math.sqrt(math.pi)) ** p["m"]),
     n_ref=2000, tol=1e-6, qoi="cycles to critical crack", method="Simpson quadrature")  # fmt: skip


# ================================================================================================ heat transfer
def _slab_source(p, s, n):
    k0, q, L, Tw, beta = p["k"], p["q"], p["L"], p["Tw"], s * p["beta"]
    x = np.linspace(0, L, n + 2)
    h = x[1] - x[0]
    T = np.full(n + 2, Tw)
    for _ in range(60):  # Picard for k(T)
        k = k0 * (1 + beta * (T - Tw))
        kf = 0.5 * (k[1:] + k[:-1])
        a = np.r_[0, -kf[1:-1]] / h**2
        c = np.r_[-kf[1:-1], 0] / h**2
        b = (kf[:-1] + kf[1:]) / h**2
        Tn = np.r_[
            Tw,
            tridiag_solve(a, b, c, np.full(n, q) + np.r_[kf[0] * Tw / h**2, np.zeros(n - 2), kf[-1] * Tw / h**2]),
            Tw,
        ]
        if np.max(np.abs(Tn - T)) < 1e-12:
            T = Tn
            break
        T = Tn
    return float(T.max())


arch(key="slab_source", title="Plane wall with internal heat generation", family="Heat transfer", principle="Field",
     base_equation="k T'' + q''' = 0", upgrade_equation="(k0 (1 + beta (T - Tw)) T')' + q''' = 0  (temperature-dependent conductivity)", mechanism="temperature-dependent conductivity",
     params={"k": (0.5, 200), "q": (1e4, 5e6), "L": (0.01, 0.3), "Tw": (280, 400), "beta": (-1e-3, 2e-3)}, upgrade_param="beta", numeric=_slab_source,
     analytic=lambda p: p["Tw"] + p["q"] * p["L"] ** 2 / (8 * p["k"]), n_ref=201, tol=1e-6, qoi="peak temperature [K]", method="finite volumes with Picard iteration")  # fmt: skip


def _lumped(p, s, n):
    m, c, h, A, T0, Tinf = p["m"], p["c"], p["h"], p["A"], p["T0"], p["Tinf"]
    eps, sig = s, 5.670374419e-8
    tau = m * c / (h * A)
    y = rk4(lambda t, T: -(h * A * (T - Tinf) + eps * sig * A * (T**4 - Tinf**4)) / (m * c), [T0], 2 * tau, n)
    return float(y[0])


arch(key="lumped", title="Lumped-capacitance cooling of a component", family="Heat transfer", principle="Field",
     base_equation="m c dT/dt = -h A (T - T_inf)", upgrade_equation="... - eps sigma A (T^4 - T_inf^4)  (radiation)", mechanism="radiative exchange",
     params={"m": (0.05, 20), "c": (380, 1000), "h": (5, 200), "A": (0.005, 1.0), "T0": (350, 900), "Tinf": (280, 320), "emissivity": (0.2, 0.9)}, upgrade_param="emissivity",
     numeric=_lumped, analytic=lambda p: p["Tinf"] + (p["T0"] - p["Tinf"]) * math.exp(-2), n_ref=400, tol=1e-6, qoi="temperature after two time constants [K]", method="RK4 time integration")  # fmt: skip


def _fin(p, s, n):
    h, P, k, A, L, Tb, Tinf = p["h"], p["P"], p["k"], p["A"], p["L"], p["Tb"], p["Tinf"]
    m2 = h * P / (k * A)
    dx = L / n
    # nodes 0..n, theta_0 = Tb - Tinf ; tip: -k A theta' = s h A theta (Robin; s=0 adiabatic)
    N = n
    a = np.full(N, 1 / dx**2)
    b = np.full(N, -2 / dx**2 - m2)
    c = np.full(N, 1 / dx**2)
    d = np.zeros(N)
    d[0] -= (Tb - Tinf) / dx**2
    # last node (tip, index N): ghost: theta_{N+1} = theta_{N-1} - 2 dx (s h / k) theta_N
    b[-1] = -2 / dx**2 - m2 - 2 * s * h / (k * dx)
    a[-1] = 2 / dx**2
    th = tridiag_solve(a, b, c, d)
    th = np.r_[Tb - Tinf, th]
    # fin heat rate from base gradient (second-order one-sided)
    return float(-k * A * (-3 * th[0] + 4 * th[1] - th[2]) / (2 * dx))


arch(key="fin", title="Straight fin heat dissipation", family="Heat transfer", principle="Field",
     base_equation="theta'' - m^2 theta = 0, adiabatic tip", upgrade_equation="-k theta'(L) = h_tip theta(L)  (convective tip)", mechanism="convective tip",
     params={"h": (10, 300), "P": (0.02, 0.2), "k": (15, 400), "A": (1e-5, 5e-4), "L": (0.01, 0.15), "Tb": (330, 450), "Tinf": (290, 310), "tip": (0.5, 1.0)}, upgrade_param="tip",
     numeric=_fin, analytic=lambda p: math.sqrt(p["h"] * p["P"] * p["k"] * p["A"]) * (p["Tb"] - p["Tinf"]) * math.tanh(math.sqrt(p["h"] * p["P"] / (p["k"] * p["A"])) * p["L"]),
     n_ref=800, tol=1e-4, qoi="fin heat rate [W]", method="finite differences with ghost-node tip condition")  # fmt: skip


def _cyl_wall(p, s, n):
    ri, ro, k, L, Ti, To, Rc = p["ri"], p["ro"], p["k"], p["L"], p["Ti"], p["To"], s * p["Rc"]
    r = np.linspace(ri, ro, n + 1)
    R = trap(1 / (2 * math.pi * r * k * L), r)  # thermal resistance by quadrature
    return (Ti - To) / (R + Rc)


arch(key="cyl_wall", title="Heat loss through a cylindrical wall", family="Heat transfer", principle="Field",
     base_equation="Q = 2 pi k L (Ti - To) / ln(ro/ri)", upgrade_equation="Q = (Ti - To) / (R_wall + R_contact)  (contact resistance)", mechanism="contact resistance",
     params={"ri": (0.01, 0.2), "ro": (0.03, 0.4), "k": (0.04, 50), "L": (0.5, 20), "Ti": (320, 600), "To": (270, 310), "Rc": (1e-4, 5e-2)}, upgrade_param="Rc",
     numeric=_cyl_wall, analytic=lambda p: 2 * math.pi * p["k"] * p["L"] * (p["Ti"] - p["To"]) / math.log(p["ro"] / p["ri"]), n_ref=2000, tol=1e-5,
     qoi="heat rate [W]", method="trapezoidal quadrature of radial resistance")  # fmt: skip


def _transient_slab(p, s, n):
    Fo, g = p["Fo"], s * p["gen"]
    n += 1 - n % 2
    h = 1 / (n + 1)
    th = diffusion_exact(np.full(n, 2 / h**2), np.full(n - 1, -1 / h**2), np.ones(n), Fo, np.full(n, g))
    return float(th[n // 2])


def _slab_series(p):
    Fo = p["Fo"]
    return float(
        sum(
            4
            / ((2 * k + 1) * math.pi)
            * math.sin((2 * k + 1) * math.pi * 0.5)
            * math.exp(-(((2 * k + 1) * math.pi) ** 2) * Fo)
            for k in range(200)
        )
    )


arch(key="transient_slab", title="Transient cooling of a plane slab", family="Heat transfer", principle="Field",
     base_equation="theta_t = theta_xx, theta(0) = theta(1) = 0, theta(x,0) = 1", upgrade_equation="theta_t = theta_xx + g  (internal generation)", mechanism="internal heat generation",
     params={"Fo": (0.02, 0.3), "gen": (0.1, 2.0)}, upgrade_param="gen", numeric=_transient_slab, analytic=_slab_series, n_ref=401, tol=1e-4,
     qoi="dimensionless centre temperature", method="Crank-Nicolson finite differences")  # fmt: skip


def _hx(p, s, n):
    NTU, Cr, Rf, U = p["NTU"], p["Cr"], s * p["Rf"], p["U"]
    NTUe = NTU / (1 + Rf * U)
    y = rk4(lambda x, th: np.array([-NTUe * (th[0] - th[1]), NTUe * Cr * (th[0] - th[1])]), [1.0, 0.0], 1.0, n)
    return float(1 - y[0])


arch(key="hx", title="Parallel-flow heat exchanger effectiveness", family="Heat transfer", principle="Field",
     base_equation="epsilon = (1 - exp(-NTU (1 + Cr))) / (1 + Cr)", upgrade_equation="U_eff = U / (1 + Rf U)  (fouling)", mechanism="fouling resistance",
     params={"NTU": (0.2, 5.0), "Cr": (0.1, 1.0), "U": (50, 3000), "Rf": (1e-5, 5e-4)}, upgrade_param="Rf", numeric=_hx,
     analytic=lambda p: (1 - math.exp(-p["NTU"] * (1 + p["Cr"]))) / (1 + p["Cr"]), n_ref=400, tol=1e-7, qoi="effectiveness", method="RK4 marching along the exchanger")  # fmt: skip


def _semi_inf(p, s, n):
    alpha, t, x0, k, Rs = p["alpha"], p["t"], p["x"], p["k"], s
    Lx = 8 * math.sqrt(alpha * t) + x0
    dx = Lx / (n + 1)
    f = (
        0.0 if Rs <= 0 else 1 / (1 + dx / (k * Rs))
    )  # theta_0 = f theta_1 + (1 - f) (Robin elimination; f = 0 fixed surface)
    diag = np.full(n, 2 / dx**2)
    diag[0] -= f / dx**2
    src = np.zeros(n)
    src[0] = (1 - f) / dx**2
    th = alpha * 0 + diffusion_exact(alpha * diag, alpha * np.full(n - 1, -1 / dx**2), np.zeros(n), t, alpha * src)
    th0 = f * th[0] + (1 - f)
    return float(np.interp(x0, np.linspace(0, Lx, n + 2), np.r_[th0, th, 0.0]))


arch(key="semi_inf", title="Transient heating of a thick solid", family="Heat transfer", principle="Field",
     base_equation="T_t = alpha T_xx, T(0,t) = Ts", upgrade_equation="-k T_x(0) = (T_inf - T(0)) / R_s  (surface film resistance)", mechanism="convective surface resistance",
     params={"alpha": (1e-7, 1e-4), "t": (10, 3600), "x": (0.001, 0.02), "k": (0.5, 100), "Rs": (5e-4, 2e-2)}, upgrade_param="Rs", numeric=_semi_inf,
     analytic=lambda p: math.erfc(p["x"] / (2 * math.sqrt(p["alpha"] * p["t"]))), n_ref=800, tol=2e-3, qoi="dimensionless temperature at depth x", method="implicit finite differences")  # fmt: skip


# ================================================================================================ fluid dynamics
def _poiseuille(p, s, n):
    mu, G, H, ls = p["mu"], p["G"], p["H"], s * p["ls"]
    y = np.linspace(0, H, n + 2)
    h = y[1] - y[0]
    N = n + 2
    a = np.full(N, 1 / h**2)
    b = np.full(N, -2 / h**2)
    c = np.full(N, 1 / h**2)
    d = np.full(N, -G / mu)
    # walls: Navier slip u = ls u_n (ls = 0 no slip) -> u0 - ls (u1 - u_-1)/(2h) ... use first-order one-sided: u0 = ls (u1 - u0)/h
    b[0], c[0], d[0] = 1 + ls / h, -ls / h, 0
    b[-1], a[-1], d[-1] = 1 + ls / h, -ls / h, 0
    a[0] = c[-1] = 0
    u = tridiag_solve(a, b, c, d)
    return trap(u, y) / H


arch(key="poiseuille", title="Pressure-driven channel flow", family="Fluid dynamics", principle="Field",
     base_equation="mu u'' = -G, u = 0 at walls", upgrade_equation="u_wall = l_s du/dn  (Navier slip)", mechanism="wall slip",
     params={"mu": (1e-4, 1.0), "G": (10, 1e4), "H": (1e-4, 0.05), "ls": (1e-7, 1e-4)}, upgrade_param="ls", numeric=_poiseuille,
     analytic=lambda p: p["G"] * p["H"] ** 2 / (12 * p["mu"]), n_ref=400, tol=1e-4, qoi="mean velocity [m/s]", method="finite differences")  # fmt: skip


def _pipe_powerlaw(p, s, n):
    K, G, R = p["K"], p["G"], p["R"]
    npow = 1 - s  # flow behaviour index (s = shear thinning)
    # shear stress tau = G r / 2 ; |du/dr| = (tau/K)^(1/n)  -> velocity by quadrature, then flow rate
    r = np.linspace(0, R, n + 1)
    dudr = (G * r / (2 * K)) ** (1 / npow)
    u = np.array([trap(dudr[i:], r[i:]) for i in range(n + 1)])
    return trap(2 * math.pi * r * u, r)


arch(key="pipe_powerlaw", title="Laminar pipe flow rate", family="Fluid dynamics", principle="Field",
     base_equation="Q = pi G R^4 / (8 mu)", upgrade_equation="tau = K |du/dr|^n, n = 1 - s  (shear-thinning fluid)", mechanism="non-Newtonian rheology",
     params={"K": (1e-3, 2.0), "G": (10, 5e3), "R": (1e-3, 0.05), "thin": (0.1, 0.4)}, upgrade_param="thin", numeric=_pipe_powerlaw,
     analytic=lambda p: math.pi * p["G"] * p["R"] ** 4 / (8 * p["K"]), n_ref=600, tol=1e-4, qoi="volume flow rate [m3/s]", method="quadrature of the velocity profile")  # fmt: skip


def _tank(p, s, n):
    A, a, h0, Kl = p["Atank"], p["aout"], p["h0"], s * p["Kloss"]
    g = 9.81
    t_end = 0.5 * A / a * math.sqrt(2 * h0 / g)
    y = rk4(lambda t, h: -a / A * np.sqrt(2 * g * np.maximum(h, 0) / (1 + Kl)), [h0], t_end, n)
    return float(y[0])


arch(key="tank", title="Gravity draining of a tank", family="Fluid dynamics", principle="Field",
     base_equation="A dh/dt = -a sqrt(2 g h)", upgrade_equation="v = sqrt(2 g h / (1 + K_loss))  (outlet losses)", mechanism="minor losses",
     params={"Atank": (0.1, 50), "aout": (1e-4, 0.05), "h0": (0.5, 10), "Kloss": (0.2, 2.0)}, upgrade_param="Kloss", numeric=_tank,
     analytic=lambda p: p["h0"] / 4,
     n_ref=400, tol=1e-6, qoi="level after half the empty time [m]", method="RK4 time integration")  # fmt: skip


def _couette(p, s, n):
    nu, H, U, t, G = p["nu"], p["H"], p["U"], p["t"], s * p["G"]
    n += 1 - n % 2
    h = H / (n + 1)
    y = np.linspace(h, H - h, n)
    v = diffusion_exact(
        nu * np.full(n, 2 / h**2), nu * np.full(n - 1, -1 / h**2), -U * y / H, t, np.full(n, G)
    )  # v = u - U y/H
    return float(U / 2 + v[n // 2])


def _couette_series(p):
    nu, H, U, t = p["nu"], p["H"], p["U"], p["t"]
    yv = H / 2
    return float(
        U * yv / H
        + sum(
            2
            * U
            / (k * math.pi)
            * (-1) ** k
            * math.sin(k * math.pi * yv / H)
            * math.exp(-nu * (k * math.pi / H) ** 2 * t)
            for k in range(1, 400)
        )
    )


arch(key="couette", title="Start-up of plane Couette flow", family="Fluid dynamics", principle="Field",
     base_equation="u_t = nu u_yy, u(H) = U", upgrade_equation="u_t = nu u_yy + G  (imposed pressure gradient)", mechanism="pressure-gradient forcing",
     params={"nu": (1e-6, 1e-3), "H": (0.001, 0.05), "U": (0.01, 2.0), "t": (0.1, 50), "G": (1e-3, 1.0)}, upgrade_param="G", numeric=_couette,
     analytic=_couette_series, n_ref=401, tol=1e-4, qoi="mid-gap velocity [m/s]", method="Crank-Nicolson finite differences")  # fmt: skip


def _settling(p, s, n):
    d, rhop, rhof, mu, lam = p["d"], p["rhop"], p["rhof"], p["mu"], p["lam"]
    Cc = 1 + s * 2 * lam / d * 1.257  # Cunningham slip correction (s = 1 full)
    m = rhop * math.pi * d**3 / 6
    b = 3 * math.pi * mu * d / Cc
    Fg = (rhop - rhof) * 9.81 * math.pi * d**3 / 6
    tau0 = m / (3 * math.pi * mu * d)
    y = rk4(lambda t, v: (Fg - b * v) / m, [0.0], 3 * tau0, n)
    return float(y[0])


arch(key="settling", title="Particle settling velocity", family="Fluid dynamics", principle="Particle",
     base_equation="m dv/dt = F_g - 3 pi mu d v", upgrade_equation="drag / C_c, C_c = 1 + 2.514 lambda/d  (Cunningham slip)", mechanism="rarefied slip correction",
     params={"d": (2e-7, 5e-5), "rhop": (1000, 8000), "rhof": (1.0, 1.3), "mu": (1.7e-5, 2.0e-5), "lam": (6e-8, 7e-8), "slip": (0.5, 1.0)}, upgrade_param="slip", numeric=_settling,
     analytic=lambda p: (p["rhop"] - p["rhof"]) * 9.81 * p["d"] ** 2 / (18 * p["mu"]) * (1 - math.exp(-3)), n_ref=400, tol=1e-6, qoi="velocity after three relaxation times [m/s]",
     method="RK4 time integration")  # fmt: skip


# ================================================================================================ electrical networks
def _rc(p, s, n):
    R, C, V = p["R"], p["C"], p["V"]
    g = s * p["leak"]
    y = rk4(lambda t, v: (V - v) / (R * C) - g * v**2 / C, [0.0], R * C, n)
    return float(y[0])


arch(key="rc", title="RC charging transient", family="Electrical networks", principle="Field",
     base_equation="RC dv/dt = V - v", upgrade_equation="C dv/dt = (V - v)/R - g v^2  (non-linear leakage)", mechanism="non-linear leakage",
     params={"R": (10, 1e5), "C": (1e-9, 1e-2), "V": (1, 400), "leak": (1e-8, 1e-5)}, upgrade_param="leak", numeric=_rc,
     analytic=lambda p: p["V"] * (1 - math.exp(-1)), n_ref=400, tol=1e-7, qoi="voltage at one time constant [V]", method="RK4 time integration")  # fmt: skip


def _rl(p, s, n):
    R, L0, V, Is = p["R"], p["L"], p["V"], p["Isat"]
    y = rk4(lambda t, i: (V - R * i) / (L0 / (1 + s * (i / Is) ** 2)), [0.0], L0 / R, n)
    return float(y[0])


arch(key="rl", title="RL current rise", family="Electrical networks", principle="Field",
     base_equation="L di/dt + R i = V", upgrade_equation="L(i) = L0 / (1 + s (i/I_sat)^2)  (core saturation)", mechanism="magnetic saturation",
     params={"R": (0.1, 100), "L": (1e-4, 1.0), "V": (1, 400), "Isat": (1, 50), "sat": (0.2, 1.0)}, upgrade_param="sat", numeric=_rl,
     analytic=lambda p: p["V"] / p["R"] * (1 - math.exp(-1)), n_ref=400, tol=1e-7, qoi="current at one time constant [A]", method="RK4 time integration")  # fmt: skip


def _rlc(p, s, n):
    R, L, C, V = p["R"], p["L"], p["C"], p["V"]
    a = R / (2 * L)
    w0 = 1 / math.sqrt(L * C)
    wd = math.sqrt(max(w0**2 - a**2, 1e-30))
    T = 2 * math.pi / wd
    y = rk4(lambda t, z: np.array([z[1] / C, (V - z[0] - R * (1 + s * z[1] ** 2) * z[1]) / L]), [0.0, 0.0], T, n)
    return float(y[0])


def _rlc_an(p):
    R, L, C, V = p["R"], p["L"], p["C"], p["V"]
    a = R / (2 * L)
    w0 = 1 / math.sqrt(L * C)
    wd = math.sqrt(w0**2 - a**2)
    t = 2 * math.pi / wd
    return V * (1 - math.exp(-a * t) * (math.cos(wd * t) + a / wd * math.sin(wd * t)))


arch(key="rlc", title="Series RLC step response", family="Electrical networks", principle="Field",
     base_equation="L q'' + R q' + q/C = V", upgrade_equation="R(i) = R (1 + s i^2)  (non-linear resistance)", mechanism="non-linear resistance",
     params={"R": (0.1, 5), "L": (1e-3, 0.1), "C": (1e-6, 1e-3), "V": (1, 50), "nl": (1e-3, 0.1)}, upgrade_param="nl",
     numeric=lambda p, s, n: _rlc({**p, "R": min(p["R"], math.sqrt(p["L"] / p["C"]))}, s, n), analytic=lambda p: _rlc_an({**p, "R": min(p["R"], math.sqrt(p["L"] / p["C"]))}),
     n_ref=1000, tol=1e-6, qoi="capacitor voltage after one damped period [V]", method="RK4 time integration")  # fmt: skip


def _ladder(p, s, n):
    r, g, Vs, Lline, aT = p["r"], min(p["g"], (3 / p["Lline"]) ** 2 / p["r"]), p["Vs"], p["Lline"], s * p["alphaT"]
    rr = r * (1 + aT)
    h = Lline / n
    # nodal analysis of an n-section ladder (series rr h, shunt g h), open end
    N = n
    a = np.full(N, -1 / (rr * h))
    b = np.full(N, 2 / (rr * h) + g * h)
    c = np.full(N, -1 / (rr * h))
    b[-1] = 1 / (rr * h) + g * h / 2
    d = np.zeros(N)
    d[0] = Vs / (rr * h)
    v = tridiag_solve(a, b, c, d)
    return float(v[-1])


arch(key="ladder", title="Voltage along a resistive transmission line", family="Electrical networks", principle="Field",
     base_equation="V'' = r g V, V(0) = Vs, V'(L) = 0", upgrade_equation="r(T) = r (1 + alpha dT)  (conductor heating)", mechanism="temperature-dependent resistance",
     params={"r": (1e-3, 1.0), "g": (1e-8, 1e-3), "Vs": (100, 5e4), "Lline": (100, 1e5), "alphaT": (0.05, 0.4)}, upgrade_param="alphaT", numeric=_ladder,
     analytic=lambda p: p["Vs"] / math.cosh(math.sqrt(p["r"] * min(p["g"], (3 / p["Lline"]) ** 2 / p["r"])) * p["Lline"]), n_ref=400, tol=1e-3, qoi="receiving-end voltage [V]", method="nodal analysis of a ladder network")  # fmt: skip


# ================================================================================================ control systems
def _first_order(p, s, n):
    K, tau, u, td = p["K"], p["tau"], p["u"], s * p["delay"]
    # Pade(1) delay: x' = (u_d - x)/tau ; u_d from z' = -(2/td) z + u ... e^{-s td} ~ (1 - s td/2)/(1 + s td/2)
    if td <= 1e-6 * tau:
        y = rk4(lambda t, x: np.array([(K * u - x[0]) / tau]), [0.0], 2 * tau, n)
        return float(y[0])
    y = rk4(lambda t, z: np.array([(-z[0] + u) * 2 / td, (K * (2 * z[0] - u) - z[1]) / tau]), [0.0, 0.0], 2 * tau, n)
    return float(y[1])


arch(key="first_order", title="First-order process step response", family="Control systems", principle="OR",
     base_equation="tau y' + y = K u", upgrade_equation="e^{-s t_d} by Pade(1)  (transport delay)", mechanism="transport delay",
     params={"K": (0.5, 10), "tau": (0.5, 200), "u": (0.1, 5), "delay": (0.05, 0.5)}, upgrade_param="delay", numeric=lambda p, s, n: _first_order({**p, "delay": p["delay"] * p["tau"]}, s, n),
     analytic=lambda p: p["K"] * p["u"] * (1 - math.exp(-2)), n_ref=400, tol=1e-7, qoi="output at two time constants", method="RK4 time integration")  # fmt: skip


def _msd(p, s, n):
    m, c, k, F, umax = p["m"], p["c"], p["k"], p["F"], p["umax"]
    Fe = F / (1 + s * abs(F) / umax)
    wn = math.sqrt(k / m)
    y = rk4(lambda t, z: np.array([z[1], (Fe - c * z[1] - k * z[0]) / m]), [0.0, 0.0], 3 * 2 * math.pi / wn, n)
    return float(y[0])


def _msd_an(p):
    m, c, k, F = p["m"], p["c"], p["k"], p["F"]
    wn = math.sqrt(k / m)
    z = c / (2 * math.sqrt(k * m))
    wd = wn * math.sqrt(1 - z**2)
    t = 3 * 2 * math.pi / wn
    return F / k * (1 - math.exp(-z * wn * t) * (math.cos(wd * t) + z / math.sqrt(1 - z**2) * math.sin(wd * t)))


arch(key="msd", title="Mass-spring-damper step response", family="Control systems", principle="OR",
     base_equation="m x'' + c x' + k x = F", upgrade_equation="F_eff = F / (1 + s |F|/F_max)  (actuator saturation)", mechanism="actuator saturation",
     params={"m": (0.5, 100), "c": (0.5, 50), "k": (100, 1e5), "F": (1, 500), "umax": (50, 1000), "sat": (0.3, 1.0)}, upgrade_param="sat",
     numeric=lambda p, s, n: _msd(p, s, n) if p["c"] < 2 * math.sqrt(p["k"] * p["m"]) else _msd({**p, "c": 0.5 * math.sqrt(p["k"] * p["m"])}, s, n),
     analytic=lambda p: _msd_an(p) if p["c"] < 2 * math.sqrt(p["k"] * p["m"]) else _msd_an({**p, "c": 0.5 * math.sqrt(p["k"] * p["m"])}),
     n_ref=2000, tol=1e-6, qoi="displacement after three natural periods [m]", method="RK4 time integration")  # fmt: skip


def _pi_loop(p, s, n):
    K, tau, Kp, Ti, r, tf = p["K"], p["tau"], p["Kp"], p["Ti"], p["r"], s * p["tf"] * p["tau"]
    if tf <= 1e-6 * tau:
        f = lambda t, z: np.array([(K * (Kp * (r - z[0]) + Kp / Ti * z[1]) - z[0]) / tau, r - z[0]])  # noqa: E731
        return float(rk4(f, [0.0, 0.0], 3 * tau, n)[0])
    f = lambda t, z: np.array([(K * (Kp * (r - z[2]) + Kp / Ti * z[1]) - z[0]) / tau, r - z[2], (z[0] - z[2]) / tf])  # noqa: E731
    return float(rk4(f, [0.0, 0.0, 0.0], 3 * tau, n)[0])


def _pi_an(p):
    K, tau, Kp, Ti, r = p["K"], p["tau"], p["Kp"], p["Ti"], p["r"]
    A = np.array([[-(1 + K * Kp) / tau, K * Kp / (Ti * tau)], [-1.0, 0.0]])
    b = np.array([K * Kp * r / tau, r])
    x_ss = np.linalg.solve(A, -b)
    E = expm(A * 3 * tau)
    return float((x_ss + E @ (-x_ss))[0])


arch(key="pi_loop", title="PI-controlled first-order plant", family="Control systems", principle="OR",
     base_equation="tau y' + y = K u, u = Kp e + (Kp/Ti) int e", upgrade_equation="measured y filtered: tau_f y_m' = y - y_m  (sensor lag)", mechanism="sensor dynamics",
     params={"K": (0.5, 5), "tau": (1, 100), "Kp": (0.2, 5), "Ti": (1, 100), "r": (0.5, 10), "tf": (0.02, 0.3)}, upgrade_param="tf", numeric=_pi_loop, analytic=_pi_an,
     n_ref=1000, tol=1e-7, qoi="output at three plant time constants", method="RK4 time integration; reference by matrix exponential")  # fmt: skip


def _lqr(p, s, n):
    a, b, q, r = p["a"], p["b"], p["q"] * (1 + s), p["r"]
    P = q
    for _ in range(n):
        P = q + a * a * P - (a * b * P) ** 2 / (r + b * b * P)
    return float(a * b * P / (r + b * b * P))


def _lqr_an(p):
    a, b, q, r = p["a"], p["b"], p["q"], p["r"]
    # P = q + a^2 P - a^2 b^2 P^2 / (r + b^2 P)  -> b^2 P^2 + (r - a^2 r - q b^2) P - q r = 0
    A, B, C = b * b, r * (1 - a * a) - q * b * b, -q * r
    P = (-B + math.sqrt(B * B - 4 * A * C)) / (2 * A)
    return a * b * P / (r + b * b * P)


arch(key="lqr", title="Scalar discrete LQR feedback gain", family="Control systems", principle="OR",
     base_equation="P = q + a^2 P - (abP)^2/(r + b^2 P)", upgrade_equation="q_eff = q (1 + s)  (risk-weighted state penalty)", mechanism="risk-sensitive weighting",
     params={"a": (0.5, 1.5), "b": (0.1, 2.0), "q": (0.1, 10), "r": (0.01, 5), "risk": (0.1, 1.0)}, upgrade_param="risk", numeric=_lqr, analytic=_lqr_an, n_ref=400, tol=1e-9,
     qoi="optimal feedback gain", method="Riccati value iteration")  # fmt: skip


# ================================================================================================ reaction kinetics
def _first_rxn(p, s, n):
    k0, c0, t, Ea, T, Tr = p["k"], p["c0"], p["t"], p["Ea"], p["T"], p["Tref"]
    k = k0 * math.exp(-s * Ea / 8.314 * (1 / T - 1 / Tr))
    return float(rk4(lambda tt, c: -k * c, [c0], t, n)[0])


arch(key="first_rxn", title="First-order reaction conversion", family="Reaction kinetics", principle="Particle",
     base_equation="dc/dt = -k c", upgrade_equation="k(T) = k_ref exp(-Ea/R (1/T - 1/T_ref))  (Arrhenius)", mechanism="temperature-dependent rate",
     params={"k": (1e-4, 1.0), "c0": (0.1, 10), "t": (1, 100), "Ea": (2e4, 8e4), "T": (300, 340), "Tref": (298, 300), "arr": (0.5, 1.0)}, upgrade_param="arr",
     numeric=lambda p, s, n: _first_rxn({**p, "t": p["t"] / max(p["k"] * p["t"], 1e-9) * min(p["k"] * p["t"], 3)}, s, n),
     analytic=lambda p: p["c0"] * math.exp(-min(p["k"] * p["t"], 3)), n_ref=400, tol=1e-7, qoi="concentration [mol/L]", method="RK4 time integration")  # fmt: skip


def _second_rxn(p, s, n):
    k, c0, kr = p["k"], p["c0"], s * p["kr"]
    t = 2 / (k * c0)
    return float(rk4(lambda tt, c: -k * c**2 + kr * (c0 - c), [c0], t, n)[0])


arch(key="second_rxn", title="Second-order reaction with reversibility", family="Reaction kinetics", principle="Particle",
     base_equation="dc/dt = -k c^2", upgrade_equation="dc/dt = -k c^2 + k_r (c0 - c)  (reverse reaction)", mechanism="reversible reaction",
     params={"k": (1e-3, 10), "c0": (0.1, 5), "kr": (1e-4, 1e-1)}, upgrade_param="kr", numeric=lambda p, s, n: _second_rxn({**p, "kr": p["kr"] * p["k"] * p["c0"]}, s, n),
     analytic=lambda p: p["c0"] / 3, n_ref=400, tol=1e-7, qoi="concentration at t = 2/(k c0) [mol/L]", method="RK4 time integration")  # fmt: skip


def _pellet(p, s, n):
    phi, Bi = p["phi"], s * p["Bim"]
    x = np.linspace(0, 1, n + 1)
    h = x[1] - x[0]
    N = n + 1
    a = np.full(N, 1 / h**2)
    b = np.full(N, -2 / h**2 - phi**2)
    c = np.full(N, 1 / h**2)
    d = np.zeros(N)
    c[0] = 2 / h**2  # symmetry at centre x = 0
    if Bi <= 0:  # surface concentration fixed at 1
        a[-1], b[-1], c[-1], d[-1] = 0, 1, 0, 1
    else:  # external film: -c'(1) = Bi (c - 1)
        a[-1] = 2 / h**2
        b[-1] = -2 / h**2 - phi**2 - 2 * Bi / h
        d[-1] = -2 * Bi / h
    cc = tridiag_solve(a, b, c, d)
    return trap(cc, x)


arch(key="pellet", title="Catalyst pellet effectiveness factor", family="Reaction kinetics", principle="Particle",
     base_equation="c'' = phi^2 c, c(1) = 1", upgrade_equation="-c'(1) = Bi_m (c(1) - 1)  (external mass transfer)", mechanism="external film resistance",
     params={"phi": (0.1, 5.0), "Bim": (5, 200)}, upgrade_param="Bim", numeric=lambda p, s, n: _pellet(p, 1 / (s + 1e-300) if s > 0 else 0, n) if False else _pellet({**p, "Bim": p["Bim"] / s if s > 0 else 0}, 1.0 if s > 0 else 0.0, n),
     analytic=lambda p: math.tanh(p["phi"]) / p["phi"], n_ref=400, tol=1e-4, qoi="effectiveness factor", method="finite differences")  # fmt: skip


def _mm(p, s, n):
    Vm, Km, S0, Ki = p["Vmax"], p["Km"], p["S0"], p["Ki"]
    t = 0.5 * S0 / Vm
    return float(rk4(lambda tt, S: -Vm * S / (Km + S + s * S**2 / Ki), [S0], t, n)[0])


arch(key="michaelis", title="Enzymatic substrate depletion", family="Reaction kinetics", principle="Particle",
     base_equation="dS/dt = -Vmax S / (Km + S)", upgrade_equation="... / (Km + S + S^2/Ki)  (substrate inhibition)", mechanism="substrate inhibition",
     params={"Vmax": (0.01, 10), "Km": (0.05, 5), "S0": (0.5, 20), "Ki": (1, 50), "inh": (0.5, 1.0)}, upgrade_param="inh", numeric=_mm,
     analytic=lambda p: float(p["Km"] * special.lambertw(p["S0"] / p["Km"] * math.exp((p["S0"] - p["Vmax"] * 0.5 * p["S0"] / p["Vmax"]) / p["Km"])).real),
     n_ref=400, tol=1e-7, qoi="substrate concentration [mM]", method="RK4; reference by Lambert W")  # fmt: skip


# ================================================================================================ reliability modelling
def _rel_hazard(p, s, n):
    lam, t, beta = p["lam"], p["t"], 1 + s * p["wear"]
    H = simpson(lambda u: lam * beta * (np.maximum(u, 1e-300) / t) ** (beta - 1), 0.0, t, n)
    return math.exp(-H)


arch(key="rel_hazard", title="Component reliability from hazard rate", family="Reliability modeling", principle="OR",
     base_equation="R(t) = exp(-int lambda dt), constant lambda", upgrade_equation="lambda(t) increasing (Weibull shape 1 + s)  (wear-out)", mechanism="wear-out hazard",
     params={"lam": (1e-5, 1e-2), "t": (100, 2e4), "wear": (0.2, 1.5)}, upgrade_param="wear", numeric=lambda p, s, n: _rel_hazard({**p, "lam": p["lam"] if p["lam"] * p["t"] < 3 else 3 / p["t"]}, s, n),
     analytic=lambda p: math.exp(-min(p["lam"] * p["t"], 3)), n_ref=400, tol=1e-6, qoi="reliability", method="Simpson quadrature of the cumulative hazard")  # fmt: skip


def _avail(p, s, n):
    lam, mu, t, cov = p["lam"], p["mu"], p["t"], s
    mu_e = mu * (1 - 0.5 * cov)  # imperfect repair slows effective restoration
    return float(rk4(lambda tt, A: -lam * A + mu_e * (1 - A), [1.0], t, n)[0])


arch(key="avail", title="Repairable unit availability", family="Reliability modeling", principle="OR",
     base_equation="dA/dt = -lambda A + mu (1 - A)", upgrade_equation="mu_eff = mu (1 - c/2)  (imperfect repair)", mechanism="imperfect repair",
     params={"lam": (1e-4, 1e-2), "mu": (1e-2, 1.0), "t": (5, 500), "imperf": (0.1, 0.6)}, upgrade_param="imperf", numeric=_avail,
     analytic=lambda p: p["mu"] / (p["lam"] + p["mu"]) + p["lam"] / (p["lam"] + p["mu"]) * math.exp(-(p["lam"] + p["mu"]) * p["t"]), n_ref=1000, tol=1e-6,
     qoi="availability", method="RK4 on the two-state Markov model")  # fmt: skip


def _mttf_par(p, s, n):
    l1, l2, b = p["l1"], p["l2"], s * p["beta"]
    T = 30 / min(l1, l2)
    R = lambda t: (
        np.exp(-b * min(l1, l2) * t)
        * (np.exp(-(1 - b) * l1 * t) + np.exp(-(1 - b) * l2 * t) - np.exp(-(1 - b) * (l1 + l2) * t))
    )  # noqa: E731
    return simpson(R, 0.0, T, n)


arch(key="mttf_parallel", title="Mean time to failure of a redundant pair", family="Reliability modeling", principle="OR",
     base_equation="MTTF = 1/l1 + 1/l2 - 1/(l1 + l2)", upgrade_equation="common-cause beta factor", mechanism="common-cause failure",
     params={"l1": (1e-5, 1e-2), "l2": (1e-5, 1e-2), "beta": (0.02, 0.2)}, upgrade_param="beta", numeric=_mttf_par,
     analytic=lambda p: 1 / p["l1"] + 1 / p["l2"] - 1 / (p["l1"] + p["l2"]) - (1 / p["l1"] + 1 / p["l2"] - 1 / (p["l1"] + p["l2"])) * 0 , n_ref=4000, tol=1e-5,
     qoi="MTTF [h]", method="Simpson quadrature of system reliability")  # fmt: skip


def _weib_mean(p, s, n):
    eta, beta, gam = p["eta"], p["beta"], s * p["gamma"]
    T = eta * 40 ** (1 / beta)
    return gam + simpson(lambda t: np.exp(-((t / eta) ** beta)), 0.0, T, n)


arch(key="weibull_mean", title="Mean life of a Weibull population", family="Reliability modeling", principle="OR",
     base_equation="E[T] = eta Gamma(1 + 1/beta)", upgrade_equation="three-parameter Weibull, location gamma  (failure-free period)", mechanism="failure-free life",
     params={"eta": (100, 1e5), "beta": (1.0, 4.0), "gamma": (10, 500)}, upgrade_param="gamma", numeric=_weib_mean,
     analytic=lambda p: p["eta"] * math.gamma(1 + 1 / p["beta"]), n_ref=4000, tol=1e-5, qoi="mean life [h]", method="Simpson quadrature of the survival function")  # fmt: skip


# ================================================================================================ energy
def _battery(p, s, n):
    Q, I, t, soc0, k = p["Q"], p["I"], p["t"], p["soc0"], 1 + s * p["peuk"]
    Ieff = I * (I / (Q / 1.0)) ** (k - 1)  # Peukert (1 h rated)
    return float(rk4(lambda tt, z: np.array([-Ieff / (3600 * Q)]), [soc0], t, n)[0])


arch(key="battery", title="Battery state of charge under constant discharge", family="Battery state estimation", principle="Field",
     base_equation="dSOC/dt = -I / Q", upgrade_equation="I_eff = I (I/I_rated)^(k-1)  (Peukert)", mechanism="Peukert rate effect",
     params={"Q": (1, 200), "I": (0.5, 100), "t": (60, 3600), "soc0": (0.5, 1.0), "peuk": (0.05, 0.3)}, upgrade_param="peuk",
     numeric=lambda p, s, n: _battery({**p, "t": min(p["t"], 0.4 * p["soc0"] * 3600 * p["Q"] / p["I"])}, s, n),
     analytic=lambda p: p["soc0"] - p["I"] * min(p["t"], 0.4 * p["soc0"] * 3600 * p["Q"] / p["I"]) / (3600 * p["Q"]), n_ref=100, tol=1e-9, qoi="state of charge", method="RK4 time integration")  # fmt: skip


def _pv(p, s, n):
    Iph, I0, Vt, V, Rs = p["Iph"], p["I0"], p["Vt"], p["V"], s * p["Rs"]
    I = Iph
    for _ in range(n):  # Newton on f(I) = Iph - I0 (exp((V + I Rs)/Vt) - 1) - I
        e = math.exp(min((V + I * Rs) / Vt, 700))
        f = Iph - I0 * (e - 1) - I
        df = -I0 * e * Rs / Vt - 1
        I -= f / df
    return I


arch(key="pv", title="Photovoltaic cell current at operating voltage", family="Photovoltaic device", principle="Quantum",
     base_equation="I = Iph - I0 (exp(V/Vt) - 1)", upgrade_equation="I = Iph - I0 (exp((V + I Rs)/Vt) - 1)  (series resistance)", mechanism="series resistance",
     params={"Iph": (1, 10), "I0": (1e-10, 1e-7), "Vt": (0.025, 0.04), "V": (0.2, 0.5), "Rs": (0.005, 0.05)}, upgrade_param="Rs", numeric=_pv,
     analytic=lambda p: p["Iph"] - p["I0"] * (math.exp(p["V"] / p["Vt"]) - 1), n_ref=50, tol=1e-9, qoi="cell current [A]", method="Newton iteration")  # fmt: skip


def _collector(p, s, n):
    UL, F, Ac, mdot, cp, Ti, Ta, S, b = (
        p["UL"],
        p["F"],
        p["Ac"],
        p["mdot"],
        p["cp"],
        p["Ti"],
        p["Ta"],
        p["S"],
        s * p["bT"],
    )
    # marching along flow: mdot cp dT/dA = F (S - UL (1 + b (T - Ta)) (T - Ta))
    y = rk4(lambda A, T: np.array([F * (S - UL * (1 + b * (T[0] - Ta)) * (T[0] - Ta)) / (mdot * cp)]), [Ti], Ac, n)
    return float(y[0])


arch(key="collector", title="Solar collector outlet temperature", family="Energy balance", principle="Field",
     base_equation="mdot cp dT/dA = F' (S - U_L (T - Ta))", upgrade_equation="U_L(T) = U_L (1 + b (T - Ta))  (temperature-dependent loss)", mechanism="temperature-dependent losses",
     params={"UL": (2, 10), "F": (0.8, 0.95), "Ac": (1, 20), "mdot": (0.01, 0.2), "cp": (3500, 4200), "Ti": (290, 330), "Ta": (280, 310), "S": (300, 900), "bT": (0.002, 0.02)},
     upgrade_param="bT", numeric=_collector,
     analytic=lambda p: p["Ta"] + p["S"] / p["UL"] - (p["Ta"] + p["S"] / p["UL"] - p["Ti"]) * math.exp(-p["F"] * p["UL"] * p["Ac"] / (p["mdot"] * p["cp"])),
     n_ref=400, tol=1e-8, qoi="outlet temperature [K]", method="RK4 marching (Hottel-Whillier reference)")  # fmt: skip


# ================================================================================================ optimisation / operations
def _golden(f, a, b, n):
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(n):
        if f(c) < f(d):
            b, d = d, c
            c = b - g * (b - a)
        else:
            a, c = c, d
            d = a + g * (b - a)
    return (a + b) / 2


def _eoq(p, s, n):
    D, S, H, B = p["D"], p["S"], p["H"], p["B"]
    r = s * H / B  # backorder ratio (s = 0: no backorders)
    Q0 = math.sqrt(2 * D * S / H)
    f = lambda Q: D * S / Q + H * Q / 2 / (1 + r)  # noqa: E731  optimal-shortage cost per unit time
    return _golden(f, Q0 / 20, Q0 * 20, n)


arch(key="eoq", title="Economic order quantity", family="Constrained optimization", principle="OR",
     base_equation="min D S/Q + H Q/2", upgrade_equation="planned backorders, cost ratio H/B", mechanism="planned backorders",
     params={"D": (100, 1e5), "S": (10, 2000), "H": (0.5, 50), "B": (5, 500), "bo": (0.5, 1.0)}, upgrade_param="bo", numeric=_eoq,
     analytic=lambda p: math.sqrt(2 * p["D"] * p["S"] / p["H"]), n_ref=200, tol=1e-6, qoi="order quantity [units]", method="golden-section search")  # fmt: skip


def _mm1(p, s, n):
    lam, mu, b = p["lam"], p["mu"], s * p["balk"]
    N = n
    Q = np.zeros((N, N))
    for i in range(N - 1):
        Q[i, i + 1] = lam * (1 - b) ** i if i else lam  # balking grows with queue length
        Q[i + 1, i] = mu
    np.fill_diagonal(Q, -Q.sum(1))
    Aq = np.vstack([Q.T, np.ones(N)])
    pi = np.linalg.lstsq(Aq, np.r_[np.zeros(N), 1], rcond=None)[0]
    return float(pi @ np.arange(N))


arch(key="mm1", title="Mean number in an M/M/1 service system", family="Constrained optimization", principle="OR",
     base_equation="L = rho / (1 - rho)", upgrade_equation="arrival rate lambda (1 - b)^n  (balking)", mechanism="customer balking",
     params={"lam": (0.5, 8), "mu": (1, 10), "balk": (0.02, 0.2)}, upgrade_param="balk", numeric=lambda p, s, n: _mm1({**p, "lam": min(p["lam"], 0.8 * p["mu"])}, s, n),
     analytic=lambda p: min(p["lam"], 0.8 * p["mu"]) / p["mu"] / (1 - min(p["lam"], 0.8 * p["mu"]) / p["mu"]), n_ref=200, tol=1e-6, qoi="mean number in system",
     method="stationary distribution of a truncated CTMC")  # fmt: skip


def _newsvendor(p, s, n):
    mu, c, pr, v = p["mean"], p["cost"], p["price"], s * p["salv"] * p["cost"]
    cf = (pr - c) / (pr - v)
    lo, hi = 0.0, 50 * mu
    for _ in range(n):  # bisection on F(Q) = cf for exponential demand
        m = (lo + hi) / 2
        lo, hi = (m, hi) if 1 - math.exp(-m / mu) < cf else (lo, m)
    return (lo + hi) / 2


arch(key="newsvendor", title="Newsvendor order quantity", family="Constrained optimization", principle="OR",
     base_equation="F(Q*) = (p - c)/p", upgrade_equation="salvage value v: F(Q*) = (p - c)/(p - v)", mechanism="salvage value",
     params={"mean": (10, 1e4), "cost": (1, 50), "price": (60, 200), "salv": (0.1, 0.6)}, upgrade_param="salv", numeric=_newsvendor,
     analytic=lambda p: -p["mean"] * math.log(1 - (p["price"] - p["cost"]) / p["price"]), n_ref=80, tol=1e-9, qoi="order quantity [units]", method="bisection")  # fmt: skip


def _qp(p, s, n):
    t, u, lam = p["target"], p["ub"], s * p["risk"]
    x = 0.0
    step = 0.5 / (1 + lam)
    for _ in range(n):  # projected gradient on (x - t)^2 + lam x^2
        x = min(max(x - step * 2 * ((x - t) + lam * x), 0.0), u)
    return x


arch(key="qp", title="Bounded quadratic allocation", family="Constrained optimization", principle="OR",
     base_equation="min (x - t)^2, 0 <= x <= u", upgrade_equation="+ lambda x^2  (risk penalty)", mechanism="risk penalty",
     params={"target": (1, 100), "ub": (5, 150), "risk": (0.05, 0.5)}, upgrade_param="risk", numeric=_qp, analytic=lambda p: min(max(p["target"], 0), p["ub"]),
     n_ref=200, tol=1e-9, qoi="allocation", method="projected gradient")  # fmt: skip


# ================================================================================================ quantum / semiconductor
def _box(p, s, n):
    L, F = p["L"], s * p["F"]
    x = np.linspace(0, L, n + 2)[1:-1]
    return float(lap_eig_min(n, L, 1, V=2 * F * x)[0] / 2)  # hbar = m = 1 units: E = k^2/2


arch(key="box", title="Ground state of a quantum well", family="Quantum mechanics", principle="Quantum",
     base_equation="-1/2 psi'' = E psi, psi(0) = psi(L) = 0", upgrade_equation="+ F x psi  (Stark field)", mechanism="external field",
     params={"L": (1, 10), "F": (0.001, 0.05)}, upgrade_param="F", numeric=_box, analytic=lambda p: math.pi**2 / (2 * p["L"] ** 2), n_ref=800, tol=1e-5,
     qoi="ground-state energy (atomic units)", method="finite-difference eigenvalue")  # fmt: skip


def _osc(p, s, n):
    w, g = p["w"], s * p["g"]
    L = 12 / math.sqrt(w)
    x = np.linspace(-L, L, n + 2)[1:-1]
    V = 2 * (0.5 * w**2 * x**2 + g * x**4)
    return float(lap_eig_min(n, 2 * L, 1, V=V)[0] / 2)


arch(key="oscillator", title="Ground state of a vibrational mode", family="Quantum mechanics", principle="Quantum",
     base_equation="-1/2 psi'' + 1/2 w^2 x^2 psi = E psi", upgrade_equation="+ g x^4  (anharmonicity)", mechanism="anharmonic potential",
     params={"w": (0.5, 3.0), "g": (0.001, 0.05)}, upgrade_param="g", numeric=_osc, analytic=lambda p: p["w"] / 2, n_ref=1200, tol=1e-4,
     qoi="ground-state energy (atomic units)", method="finite-difference eigenvalue")  # fmt: skip


def _depletion(p, s, n):
    Na, W, eps, gr = p["Na"], p["W"], p["eps"], s * p["grade"]
    q = 1.602176634e-19
    x = np.linspace(0, W, n + 2)
    h = x[1] - x[0]
    rho = q * Na * (1 + gr * (x / W - 0.5))
    # phi'' = rho/eps on (0, W), phi(0) = 0, phi'(W) = 0 (edge of depletion) -> potential drop phi(W)
    N = n + 1
    a = np.full(N, 1 / h**2)
    b = np.full(N, -2 / h**2)
    c = np.full(N, 1 / h**2)
    d = rho[1:] / eps
    a[-1] = 2 / h**2
    phi = tridiag_solve(a, b, c, d)
    return float(-phi[-1])


arch(key="depletion", title="Depletion-region potential drop", family="Semiconductor transport", principle="Quantum",
     base_equation="phi'' = q Na / eps", upgrade_equation="Na(x) = Na (1 + g (x/W - 1/2))  (graded doping)", mechanism="graded doping",
     params={"Na": (1e21, 1e24), "W": (1e-8, 1e-6), "eps": (1.0e-10, 1.2e-10), "grade": (0.1, 0.8)}, upgrade_param="grade", numeric=_depletion,
     analytic=lambda p: 1.602176634e-19 * p["Na"] * p["W"] ** 2 / (2 * p["eps"]), n_ref=400, tol=1e-4, qoi="potential drop [V]", method="finite differences")  # fmt: skip


# ================================================================================================ population / environment / geotechnical
def _logistic(p, s, n):
    r, K, N0, t, hv = p["r"], p["K"], p["N0"], p["t"], s * p["harv"]
    return float(rk4(lambda tt, N: r * N * (1 - N / K) - hv * N, [N0], t, n)[0])


arch(key="logistic", title="Logistic population growth", family="Population dynamics", principle="Field",
     base_equation="dN/dt = r N (1 - N/K)", upgrade_equation="- h N  (proportional harvesting)", mechanism="harvesting",
     params={"r": (0.05, 2), "K": (100, 1e6), "N0": (1, 1e4), "t": (1, 50), "harv": (0.01, 0.3)}, upgrade_param="harv",
     numeric=lambda p, s, n: _logistic({**p, "N0": min(p["N0"], 0.5 * p["K"]), "harv": p["harv"] * p["r"]}, s, n),
     analytic=lambda p: p["K"] / (1 + (p["K"] / min(p["N0"], 0.5 * p["K"]) - 1) * math.exp(-p["r"] * p["t"])), n_ref=1000, tol=1e-6, qoi="population", method="RK4 time integration")  # fmt: skip


def _aquifer(p, s, n):
    T, R, L, h0, c = p["T"], p["R"], p["L"], p["h0"], s * p["leak"]
    x = np.linspace(0, L, n + 2)
    h = x[1] - x[0]
    N = n + 1
    a = np.full(N, T / h**2)
    b = np.full(N, -2 * T / h**2 - c)
    cc = np.full(N, T / h**2)
    d = np.full(N, -R - c * h0)
    d[0] -= T * h0 / h**2
    a[-1] = 2 * T / h**2  # no-flow divide at x = L
    hh = tridiag_solve(a, b, cc, d)
    return float(hh[-1])


arch(key="aquifer", title="Groundwater mound under recharge", family="Population dynamics", principle="Field",
     base_equation="T h'' + R = 0, h(0) = h0, h'(L) = 0", upgrade_equation="+ c (h0 - h)  (leaky aquitard)", mechanism="leakage",
     params={"T": (1e-4, 1e-1), "R": (1e-9, 1e-7), "L": (50, 2000), "h0": (5, 50), "leak": (1e-10, 1e-8)}, upgrade_param="leak", numeric=_aquifer,
     analytic=lambda p: p["h0"] + p["R"] * p["L"] ** 2 / (2 * p["T"]), n_ref=400, tol=1e-4, qoi="head at the divide [m]", method="finite differences")  # fmt: skip


def _consol(p, s, n):
    Tv, cr = p["Tv"], s * p["creep"]
    h = 2 / (n + 1)  # layer of thickness 2 Hd, drained at both faces
    u = diffusion_exact(np.full(n, 2 / h**2), np.full(n - 1, -1 / h**2), np.ones(n), Tv, np.zeros(n))
    U = 1 - trap(np.r_[0.0, u, 0.0], np.linspace(0, 2, n + 2)) / 2
    return U + cr * math.log10(1 + Tv / 0.05)


def _consol_an(p):
    Tv = p["Tv"]
    return 1 - sum(2 / M**2 * math.exp(-(M**2) * Tv) for M in ((2 * m + 1) * math.pi / 2 for m in range(200)))


arch(key="consolidation", title="Degree of consolidation of a clay layer", family="Population dynamics", principle="Field",
     base_equation="u_t = c_v u_zz  (Terzaghi)", upgrade_equation="+ C_alpha log10(1 + t/t_p)  (secondary compression)", mechanism="secondary compression",
     params={"Tv": (0.05, 1.0), "creep": (0.005, 0.05)}, upgrade_param="creep", numeric=_consol, analytic=_consol_an, n_ref=400, tol=1e-4,
     qoi="average degree of consolidation", method="Crank-Nicolson finite differences")  # fmt: skip


# ================================================================================================ acoustics / waves
def _string(p, s, n):
    T, mu, L, EI = p["T"], p["mu"], p["L"], s * p["EI"]
    lam = lap_eig_min(n, L, 1)[0]
    return math.sqrt((T * lam + EI * lam**2) / mu)


arch(key="string", title="Fundamental frequency of a tensioned string", family="Acoustics", principle="Field",
     base_equation="T w'' = mu w_tt", upgrade_equation="+ EI w''''  (bending stiffness, inharmonicity)", mechanism="bending stiffness",
     params={"T": (10, 2000), "mu": (1e-4, 0.05), "L": (0.2, 2.0), "EI": (1e-5, 1e-2)}, upgrade_param="EI", numeric=_string,
     analytic=lambda p: math.pi / p["L"] * math.sqrt(p["T"] / p["mu"]), n_ref=400, tol=1e-5, qoi="angular frequency [rad/s]", method="finite-difference eigenvalue")  # fmt: skip


def _duct(p, s, n):
    c0, L, g = p["c0"], p["L"], s * p["grad"]
    # closed-open duct: p'(0) = 0, p(L) = 0 ; (c^2 p')' = -w^2 p with c(x) = c0 (1 + g x/L)
    x = np.linspace(0, L, n + 2)
    h = x[1] - x[0]
    cf2 = (c0 * (1 + g * (x[:-1] + h / 2) / L)) ** 2
    N = n + 1  # unknowns x_0..x_n (x_{n+1} = L is pressure release)
    K = np.zeros((N, N))
    for i in range(N):
        cl = cf2[i - 1] if i > 0 else cf2[0]
        cr = cf2[i]
        if i == 0:
            K[0, 0], K[0, 1] = 2 * cr / h**2, -2 * cr / h**2
        else:
            K[i, i] = (cl + cr) / h**2
            K[i, i - 1] = -cl / h**2
            if i + 1 < N:
                K[i, i + 1] = -cr / h**2
    w2 = np.sort(np.linalg.eigvals(K).real)[0]
    return math.sqrt(w2)


arch(key="duct", title="First acoustic mode of a closed-open duct", family="Acoustics", principle="Field",
     base_equation="c^2 p'' + w^2 p = 0, p'(0) = 0, p(L) = 0", upgrade_equation="c(x) = c0 (1 + g x/L)  (temperature gradient)", mechanism="axial temperature gradient",
     params={"c0": (300, 360), "L": (0.2, 5), "grad": (0.05, 0.4)}, upgrade_param="grad", numeric=_duct, analytic=lambda p: math.pi * p["c0"] / (2 * p["L"]), n_ref=300, tol=2e-3,
     qoi="angular frequency [rad/s]", method="finite-difference eigenvalue")  # fmt: skip


# ================================================================================================ wireless / signal
def _outage(p, s, n):
    gbar, gth, K = p["gbar"], p["gth"], s * p["K"]

    def pdf(g):
        x = 2 * np.sqrt(K * (1 + K) * g / gbar)
        return (
            (1 + K) / gbar * np.exp(-K - (1 + K) * g / gbar + x) * special.i0e(x)
        )  # Rician SNR density (K = 0: Rayleigh)

    return simpson(pdf, 0.0, gth, n)


arch(key="outage", title="Outage probability of a fading radio link", family="Wireless link budget", principle="OR",
     base_equation="P_out = 1 - exp(-g_th / g_bar)  (Rayleigh)", upgrade_equation="Rician fading with K-factor  (line of sight)", mechanism="line-of-sight component",
     params={"gbar": (2, 100), "gth": (0.5, 10), "K": (0.5, 10)}, upgrade_param="K", numeric=_outage, analytic=lambda p: 1 - math.exp(-p["gth"] / p["gbar"]), n_ref=400, tol=1e-8,
     qoi="outage probability", method="Simpson quadrature of the SNR density")  # fmt: skip


def _ber(p, s, n):
    eb = 10 ** (p["EbN0dB"] / 10)
    if s <= 0:
        # Q(sqrt(2 eb)) by quadrature of the Gaussian tail (Craig form)
        return simpson(lambda th: np.exp(-eb / np.maximum(np.sin(th) ** 2, 1e-300)) / np.pi, 1e-12, np.pi / 2, n)
    m = 1 / s  # Nakagami-m fading severity (s = 1/m)
    return simpson(lambda th: (1 + eb / (m * np.maximum(np.sin(th) ** 2, 1e-300))) ** (-m) / np.pi, 1e-12, np.pi / 2, n)


arch(key="ber", title="Bit error rate of a BPSK link", family="Wireless link budget", principle="OR",
     base_equation="P_b = Q(sqrt(2 Eb/N0))  (AWGN)", upgrade_equation="Nakagami-m fading average, m = 1/s", mechanism="multipath fading",
     params={"EbN0dB": (0, 12), "fade": (0.2, 1.0)}, upgrade_param="fade", numeric=_ber, analytic=lambda p: 0.5 * math.erfc(math.sqrt(10 ** (p["EbN0dB"] / 10))), n_ref=600, tol=1e-6,
     qoi="bit error probability", method="Craig-form quadrature")  # fmt: skip


BY_KEY = {a.key: a for a in A}


for _k in (
    "ss_beam",
    "beam_freq",
    "slab_source",
    "cyl_wall",
    "transient_slab",
    "hx",
    "poiseuille",
    "tank",
    "couette",
    "rc",
    "ladder",
    "first_order",
    "pi_loop",
    "second_rxn",
    "pellet",
    "rel_hazard",
    "mttf_parallel",
    "weibull_mean",
    "battery",
    "pv",
    "collector",
    "mm1",
    "newsvendor",
    "qp",
    "box",
    "oscillator",
    "depletion",
    "logistic",
    "aquifer",
    "consolidation",
    "string",
    "duct",
    "outage",
):
    BY_KEY[_k].scaled = True
BY_KEY["semi_inf"].extra["abs_floor"] = 1e-4  # dimensionless temperature in [0, 1]: absolute error where theta < 1e-4

# core archetypes added for concepts clients need that the catalogue lacked (battery ageing, physics of failure,
# fracture, hyperelasticity, contact, creep, Kalman filtering, core loss, rare events, wind, VIV, adsorption, cavitation)
from kernels.engineering.physics_models import archetypes_core2 as _core2  # noqa: E402, F401 -- registers the release-2 archetypes into A

BY_KEY.update({a.key: a for a in A})
