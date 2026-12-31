"""Core archetypes added for concepts that clients need and the prize record names, but the catalogue lacked.

Same contract as engineering_models_ext.archetypes: numeric(p, s, n) solves the model at resolution n with the
designated upgrade at strength s (s = 0 is the base model); analytic(p) is the closed-form solution of the base model;
validate.py checks accuracy, convergence, the upgrade limit and a finite upgrade effect.

  battery_fade        SEI growth (parabolic) capacity fade                   + Arrhenius temperature acceleration
  thermal_runaway     lumped cell cooling                                    + autocatalytic Arrhenius heat release
  autocatalysis       logistic autocatalytic conversion (A + B -> 2B)        + second-order (Soai-type) amplification
  arrhenius_life      Weibull mean life at an Arrhenius-accelerated scale    + Peck humidity acceleration
  coffin_manson       plastic strain-life (Coffin-Manson)                    + elastic Basquin term (total strain-life)
  igbt_cycling        IGBT junction temperature swing, RC thermal network    + Arrhenius mean-temperature life factor
  electromigration    Black's MTTF                                           + Joule self-heating of the line
  j_integral          crack-tip K by weight-function quadrature -> J_el      + Ramberg-Osgood plastic J (EPRI)
  hyperelastic        neo-Hookean uniaxial nominal stress                    + Mooney-Rivlin second invariant
  kalman              steady-state Kalman error variance (Riccati)           + slow drift state (augmented filter)
  hertz_contact       Hertz sphere-on-flat approach (Newton)                 + Archard wear depth
  bolt_creep          bolt preload relaxation by Norton creep                + primary (time-hardening) creep
  perry_column        Euler critical load (FD eigenvalue)                    + Perry-Robertson initial imperfection
  core_loss           Steinmetz loss from the iGSE time integral             + classical eddy-current loss
  rare_event          normal tail probability by importance sampling         + heavy-tail (Student-t) mixture
  homogenization      laminate effective transverse modulus (FD, Reuss)      + Halpin-Tsai reinforcement
  bem_rotor           actuator-disk power coefficient (momentum, Newton)     + wake-rotation (Glauert) loss
  viv_response        SDOF response to vortex-shedding lift (RK4)            + lock-in lift amplification
  ou_process          Ornstein-Uhlenbeck stationary std (moment ODE)         + multiplicative noise
  wavelet_energy      Haar wavelet energy of a sampled tone (Parseval)       + soft-threshold denoising
  langmuir            adsorption kinetics to equilibrium (Langmuir)          + Sips heterogeneity
  cavitation_collapse Rayleigh bubble collapse time (Rayleigh-Plesset)       + surface tension
"""

from __future__ import annotations

import math

import numpy as np
from scipy import special

from kernels.engineering.physics_models.archetypes import arch, rk4, simpson, trap

R_GAS, K_B_EV = 8.314462618, 8.617333262e-5


# ================================================================================================ batteries / kinetics
def _battery_fade(p, s, n):
    D0, Ea, T0, d0, t, k = p["D0"], p["Ea"], p["T0"], p["delta0"], p["t"], p["k_cap"]
    D = D0 * math.exp(-Ea / R_GAS * (1 / (T0 + s) - 1 / T0))  # Arrhenius acceleration at T0 + s
    y = rk4(lambda _t, y: np.array([2 * D]), [d0**2], t, n)[0]  # parabolic growth: d(delta^2)/dt = 2 D
    return max(0.0, 100.0 * (1 - k * (math.sqrt(y) - d0)))  # capacity retention [%]


arch(key="battery_fade", title="Lithium-ion capacity fade by SEI growth", family="Battery state estimation", principle="Field",
     base_equation="d(delta)/dt = D / delta  (solved as d(delta^2)/dt = 2D), Q = Q0 (1 - k (delta - delta0))", upgrade_equation="D = D0 exp(-Ea/R (1/(T0+dT) - 1/T0))",
     mechanism="Arrhenius temperature acceleration of SEI growth", params={"D0": (1e-21, 1e-20), "Ea": (2e4, 6e4), "T0": (288, 308), "delta0": (2e-9, 5e-9),
     "t": (1e6, 1e8), "k_cap": (5e4, 2e5), "dT": (5, 30)}, upgrade_param="dT", numeric=_battery_fade,
     analytic=lambda p: 100.0 * (1 - p["k_cap"] * (math.sqrt(p["delta0"] ** 2 + 2 * p["D0"] * p["t"]) - p["delta0"])),
     n_ref=400, tol=1e-6, qoi="capacity retention [%]", method="RK4 on the SEI growth law")  # fmt: skip


def _runaway(p, s, n):
    C, h, Ta, T0, t, A, E = p["C"], p["hA"], p["Ta"], p["T0"], p["t"], p["A"], p["Ea"]
    return float(
        rk4(lambda _t, y: np.array([(s * A * math.exp(-E / (R_GAS * y[0])) - h * (y[0] - Ta)) / C]), [T0], t, n)[0]
    )


arch(key="thermal_runaway", title="Cell thermal runaway onset (Semenov self-heating)", family="Reaction kinetics", principle="Field",
     base_equation="C dT/dt = -hA (T - Ta)", upgrade_equation="C dT/dt = s A exp(-Ea/RT) - hA (T - Ta)  (autocatalytic heat release)",
     mechanism="exothermic decomposition (autocatalytic)", params={"C": (50, 400), "hA": (0.05, 2.0), "Ta": (290, 320), "T0": (330, 380), "t": (200, 3000),
     "A": (1e9, 1e11), "Ea": (8e4, 1.2e5), "gain": (0.5, 1.0)}, upgrade_param="gain", numeric=_runaway,
     analytic=lambda p: p["Ta"] + (p["T0"] - p["Ta"]) * math.exp(-p["hA"] * p["t"] / p["C"]), n_ref=400, tol=1e-7,
     qoi="cell temperature [K]", method="RK4 on the lumped energy balance")  # fmt: skip


def _autocat(p, s, n):
    k, x0, t = p["k"], p["x0"], p["t"]
    return float(rk4(lambda _t, y: np.array([k * (1 - y[0]) * (y[0] + s * y[0] ** 2)]), [x0], t, n)[0])


arch(key="autocatalysis", title="Autocatalytic conversion (asymmetric amplification)", family="Reaction kinetics", principle="Field",
     base_equation="dx/dt = k x (1 - x)", upgrade_equation="dx/dt = k (1 - x)(x + s x^2)  (quadratic + cubic autocatalysis, A + 2B -> 3B, Gray-Scott)",
     mechanism="cubic autocatalysis (Gray-Scott)", params={"k": (0.01, 0.5), "x0": (0.01, 0.1), "t": (5, 60), "order2": (0.2, 1.0)}, upgrade_param="order2",
     numeric=_autocat, analytic=lambda p: 1 / (1 + (1 / p["x0"] - 1) * math.exp(-p["k"] * p["t"])), n_ref=400, tol=1e-7,
     qoi="conversion fraction", method="RK4", extra={"abs_floor": 1e-6})  # fmt: skip


# ================================================================================================ reliability (physics of failure)
def _arr_life(p, s, n):
    eta0, beta, Ea, T, T0, RH, RH0 = p["eta0"], p["beta"], p["Ea_eV"], p["T"], p["T0"], p["RH"], p["RH0"]
    af = math.exp(Ea / K_B_EV * (1 / T - 1 / T0)) * (RH / RH0) ** (-s)  # Arrhenius x Peck (s = humidity exponent)
    eta = eta0 * af
    return simpson(lambda t: np.exp(-((t / eta) ** beta)), 0.0, 30 * eta, n)


arch(key="arrhenius_life", title="Physics-of-failure mean life (Arrhenius-Weibull)", family="Reliability modeling", principle="Statistics",
     base_equation="E[T] = Int R(t) dt, R = exp(-(t/eta)^beta), eta = eta0 exp(Ea/k (1/T - 1/T0))", upgrade_equation="eta x (RH/RH0)^(-n)  (Peck humidity model)",
     mechanism="humidity acceleration (Peck)", params={"eta0": (1e4, 1e6), "beta": (1.2, 4.0), "Ea_eV": (0.3, 1.0), "T": (300, 360), "T0": (330, 360),
     "RH": (30, 90), "RH0": (85, 85.0001), "peck_n": (2.0, 3.0)}, upgrade_param="peck_n", numeric=_arr_life,
     analytic=lambda p: p["eta0"] * math.exp(p["Ea_eV"] / K_B_EV * (1 / p["T"] - 1 / p["T0"])) * special.gamma(1 + 1 / p["beta"]), n_ref=4000, tol=1e-6,
     qoi="mean life [h]", method="Simpson quadrature of the reliability function")  # fmt: skip


def _coffin(p, s, n):
    de, ef, c, sf, E, b = p["deps"], p["eps_f"], p["c"], p["sig_f"], p["E"], p["b"]
    x = math.log(0.5 * (de / (2 * ef)) ** (1 / c) * 2)  # log(2N) initial guess from the plastic term
    for _ in range(n):  # Newton on log(2N)
        f = ef * math.exp(c * x) + s * sf / E * math.exp(b * x) - de / 2
        df = c * ef * math.exp(c * x) + s * b * sf / E * math.exp(b * x)
        dx = f / df
        x -= dx
        if abs(dx) < 1e-15:
            break
    return 0.5 * math.exp(x)


arch(key="coffin_manson", title="Thermal-cycling fatigue life (Coffin-Manson)", family="Reliability modeling", principle="Statistics",
     base_equation="deps/2 = eps_f (2N)^c", upgrade_equation="deps/2 = eps_f (2N)^c + s (sig_f/E)(2N)^b  (Basquin elastic term)",
     mechanism="total strain-life (elastic + plastic)", params={"deps": (0.002, 0.02), "eps_f": (0.2, 0.6), "c": (-0.7, -0.5), "sig_f": (5e8, 1.2e9),
     "E": (1e11, 2.1e11), "b": (-0.12, -0.06), "elastic": (0.5, 1.0)}, upgrade_param="elastic", numeric=_coffin,
     analytic=lambda p: 0.5 * (p["deps"] / (2 * p["eps_f"])) ** (1 / p["c"]), n_ref=60, tol=1e-10, qoi="cycles to failure", method="Newton iteration")  # fmt: skip


def _igbt(p, s, n):
    P, R1, R2, t1, t2, ton, Ta, A, alpha, Ea = (
        p["P"],
        p["R1"],
        p["R2"],
        p["tau1"],
        p["tau2"],
        p["t_on"],
        p["Ta"],
        p["A"],
        p["alpha"],
        p["Ea_eV"],
    )
    C1, C2 = t1 / R1, t2 / R2
    T = rk4(lambda _t, y: np.array([(P - y[0] / R1) / C1, (P - y[1] / R2) / C2]), [0.0, 0.0], ton, n)  # Foster network
    dTj = float(T[0] + T[1])
    Tm = Ta + dTj / 2
    return A * dTj ** (-alpha) * math.exp(s * Ea / (K_B_EV * Tm))  # LESIT: N = A dTj^-alpha exp(Ea / k Tm)


def _igbt_an(p):
    dTj = p["P"] * (p["R1"] * (1 - math.exp(-p["t_on"] / p["tau1"])) + p["R2"] * (1 - math.exp(-p["t_on"] / p["tau2"])))
    return p["A"] * dTj ** (-p["alpha"])


arch(key="igbt_cycling", title="IGBT power-cycling life (junction temperature swing)", family="Electrical networks", principle="Field",
     base_equation="Foster RC network Tj(t); N = A dTj^-alpha", upgrade_equation="N x exp(Ea / (k Tm))  (LESIT mean-temperature factor)",
     mechanism="Arrhenius mean junction temperature", params={"P": (50, 400), "R1": (0.02, 0.1), "R2": (0.05, 0.3), "tau1": (0.01, 0.1), "tau2": (0.5, 3.0),
     "t_on": (0.5, 5.0), "Ta": (300, 340), "A": (1e5, 1e7), "alpha": (4.5, 5.5), "Ea_eV": (0.06, 0.1), "lesit": (0.8, 1.0)}, upgrade_param="lesit",
     numeric=_igbt, analytic=_igbt_an, n_ref=2000, tol=1e-7, qoi="life index (relative, not a number of cycles)", method="RK4 on the Foster thermal network")  # fmt: skip


def _em(p, s, n):
    A, J, nn, Ea, Ta, rho, Rth = p["A"], p["J"], p["n_exp"], p["Ea_eV"], p["Ta"], p["rho_w"], p["Rth"]
    T = Ta
    for _ in range(n):  # fixed point T = Ta + s Rth rho J^2 (Joule self-heating, rho rising 0.4 %/K)
        Tn = Ta + s * Rth * rho * (1 + 0.004 * (T - Ta)) * J**2
        if abs(Tn - T) < 1e-13:
            T = Tn
            break
        T = Tn
    return A * J ** (-nn) * math.exp(Ea / (K_B_EV * T))


arch(key="electromigration", title="Interconnect electromigration MTTF (Black's equation)", family="Reliability modeling", principle="Statistics",
     base_equation="MTTF = A J^-n exp(Ea / k T)", upgrade_equation="T = Ta + Rth rho(T) J^2  (Joule self-heating)", mechanism="Joule self-heating of the line",
     params={"A": (1e10, 1e12), "J": (1e9, 5e10), "n_exp": (1.5, 2.0), "Ea_eV": (0.7, 0.9), "Ta": (330, 380), "rho_w": (2e-8, 3e-8), "Rth": (1e-14, 5e-14),
     "joule": (0.5, 1.0)}, upgrade_param="joule", numeric=_em, analytic=lambda p: p["A"] * p["J"] ** (-p["n_exp"]) * math.exp(p["Ea_eV"] / (K_B_EV * p["Ta"])),
     n_ref=200, tol=1e-12, qoi="median time to failure [h]", method="fixed-point iteration")  # fmt: skip


# ================================================================================================ solid mechanics
def _j_integral(p, s, n):
    sig, a, E, nu, s0, alpha, nh, h1 = p["sigma"], p["a"], p["E"], p["nu"], p["sigma0"], p["alpha"], p["n_ro"], p["h1"]
    # weight function for a centre crack in an infinite plate, x = a sin(theta) removes the singularity
    K = 2 * math.sqrt(a / math.pi) * simpson(lambda th: np.full_like(th, sig), 0.0, math.pi / 2, n)
    Ep = E / (1 - nu**2)
    eps0 = s0 / E
    return K**2 / Ep + s * alpha * s0 * eps0 * a * h1 * (sig / s0) ** (nh + 1)


arch(key="j_integral", title="Elastic-plastic crack driving force (J-integral)", family="Solid mechanics", principle="Field",
     base_equation="K = 2 sqrt(a/pi) Int sigma / sqrt(a^2 - x^2) dx, J = K^2 / E'", upgrade_equation="J = J_el + alpha sigma0 eps0 a h1 (sigma/sigma0)^(n+1)  (EPRI)",
     mechanism="Ramberg-Osgood plasticity", params={"sigma": (5e7, 3e8), "a": (1e-3, 5e-2), "E": (7e10, 2.1e11), "nu": (0.28, 0.33), "sigma0": (2.5e8, 5e8),
     "alpha": (1.0, 3.0), "n_ro": (5, 10), "h1": (1.0, 4.0), "plastic": (0.5, 1.0)}, upgrade_param="plastic", numeric=_j_integral,
     analytic=lambda p: (p["sigma"] * math.sqrt(math.pi * p["a"])) ** 2 * (1 - p["nu"] ** 2) / p["E"], n_ref=64, tol=1e-10,
     qoi="J [J/m^2]", method="weight-function quadrature")  # fmt: skip


def _hyper(p, s, n):
    mu, lam = p["mu"], p["stretch"]
    c10 = mu / 2

    def W(l1):  # incompressible uniaxial: I1 = l^2 + 2/l, I2 = 2 l + 1/l^2
        return c10 * (l1**2 + 2 / l1 - 3) + s * c10 * (2 * l1 + 1 / l1**2 - 3)

    h = 1e-2 / n
    return (W(lam + h) - W(lam - h)) / (2 * h)  # nominal stress P = dW/d(lambda)


arch(key="hyperelastic", title="Elastomer seal uniaxial stress (neo-Hookean)", family="Solid mechanics", principle="Field",
     base_equation="P = dW/d(lambda), W = C10 (I1 - 3)", upgrade_equation="W += s C10 (I2 - 3)  (Mooney-Rivlin)", mechanism="second-invariant stiffening",
     params={"mu": (3e5, 3e6), "stretch": (1.1, 3.0), "c01_ratio": (0.1, 0.5)}, upgrade_param="c01_ratio", numeric=_hyper,
     analytic=lambda p: p["mu"] * (p["stretch"] - p["stretch"] ** -2), n_ref=50, tol=1e-6, qoi="nominal stress [Pa]", method="central-difference strain-energy derivative")  # fmt: skip


def _hertz(p, s, n):
    P, R, E1, E2, nu, K, H, L = p["P"], p["R"], p["E1"], p["E2"], p["nu"], p["K_w"], p["H"], p["L"]
    Es = 1 / ((1 - nu**2) / E1 + (1 - nu**2) / E2)
    d = (P / (4 / 3 * Es * math.sqrt(R))) ** (2 / 3) * 1.3
    for _ in range(n):  # Newton on P = 4/3 E* sqrt(R) d^1.5
        f = 4 / 3 * Es * math.sqrt(R) * d**1.5 - P
        d -= f / (2 * Es * math.sqrt(R) * d**0.5)
    a = math.sqrt(R * d)
    wear = s * K * P * L / (H * math.pi * a**2)  # Archard: worn depth = K P L / (H A_contact)
    return d + wear


arch(key="hertz_contact", title="Ball-on-race contact approach with wear (Hertz-Archard)", family="Solid mechanics", principle="Field",
     base_equation="P = 4/3 E* sqrt(R) delta^(3/2)", upgrade_equation="delta += K P L / (H pi a^2)  (Archard wear)", mechanism="sliding wear",
     params={"P": (10, 5e3), "R": (2e-3, 2e-2), "E1": (2e11, 2.1e11), "E2": (2e11, 2.1e11), "nu": (0.28, 0.3), "K_w": (1e-8, 1e-6), "H": (6e9, 8e9),
     "L": (1, 1e3), "wear": (0.5, 1.0)}, upgrade_param="wear", numeric=_hertz,
     analytic=lambda p: (p["P"] / (4 / 3 * (1 / ((1 - p["nu"] ** 2) / p["E1"] + (1 - p["nu"] ** 2) / p["E2"])) * math.sqrt(p["R"]))) ** (2 / 3),
     n_ref=40, tol=1e-12, qoi="approach [m]", method="Newton iteration")  # fmt: skip


def _bolt_creep(p, s, n):
    E, er, nn, s0, t, tp = p["E"], p["eps_ref"], p["n_c"], p["sigma0"], p["t"], p["t_p"]

    def f(tt, y):  # stress relaxation at fixed total strain, Norton rate eps_ref (sigma/sigma0)^n, primary transient
        return np.array([-E * er * (max(y[0], 0.0) / s0) ** nn * (1.0 + s * math.exp(-tt / tp))])

    return float(rk4(f, [s0], t, n)[0])


arch(key="bolt_creep", title="Bolted joint preload relaxation by creep (Norton)", family="Solid mechanics", principle="Field",
     base_equation="d(sigma)/dt = -E eps_ref (sigma/sigma0)^n  (fixed total strain)", upgrade_equation="x (1 + s exp(-t/t_p))  (McVetty / Garofalo primary creep: eps = eps_p (1 - e^(-t/t_p)) + eps_s t, s = eps_p / (t_p eps_s))",
     mechanism="primary creep (McVetty-Garofalo)", params={"E": (1.5e11, 2.1e11), "eps_ref": (1e-12, 1e-10), "n_c": (3.0, 5.0), "sigma0": (2e8, 6e8), "t": (1e5, 1e7),
     "t_p": (1e4, 1e5), "primary": (0.5, 1.0)}, upgrade_param="primary", numeric=_bolt_creep,
     analytic=lambda p: p["sigma0"] * (1 + (p["n_c"] - 1) * p["E"] * p["eps_ref"] * p["t"] / p["sigma0"]) ** (1 / (1 - p["n_c"])), n_ref=2000, tol=1e-7,
     qoi="remaining bolt stress [Pa]", method="RK4 on the relaxation ODE")  # fmt: skip


def _perry(p, s, n):
    E, I, L, A, fy = p["E"], p["I"], p["L"], p["A"], p["fy"]  # s = eta, the imperfection factor
    h = L / (n + 1)
    Pe = E * I * (4 / h**2) * math.sin(math.pi / (2 * (n + 1))) ** 2  # lowest eigenvalue of -d2/dx2 (FD), pinned ends
    if s == 0:
        return Pe
    se = Pe / A
    e = s  # Perry-Robertson imperfection factor
    m = 0.5 * (fy + (1 + e) * se)
    return (m - math.sqrt(m * m - fy * se)) * A  # slender range: e -> 0 recovers the Euler load


arch(key="perry_column", title="Steel column collapse load (Euler / Perry-Robertson)", family="Solid mechanics", principle="Field",
     base_equation="-EI w'' = P w  (lowest FD eigenvalue)", upgrade_equation="sigma_c from Perry-Robertson with imperfection eta", mechanism="initial out-of-straightness",
     params={"E": (2e11, 2.1e11), "I": (1e-7, 1e-6), "L": (4.0, 8.0), "A": (5e-3, 1e-2), "fy": (2.35e8, 3.55e8), "eta": (0.1, 0.5)}, upgrade_param="eta",
     numeric=_perry, analytic=lambda p: math.pi**2 * p["E"] * p["I"] / p["L"] ** 2, n_ref=4000, tol=1e-6, qoi="collapse load [N]", method="finite-difference eigenvalue")  # fmt: skip


def _homog(p, s, n):
    Ef, Em, vf = p["Ef"], p["Em"], p["vf"]
    x = (np.arange(n) + 0.5) / n
    E = np.where(x < vf, Ef, Em)  # layered unit cell, series loading: harmonic mean of the cell compliance
    Er = 1.0 / np.mean(1.0 / E)
    if s == 0:
        return float(Er)
    xi = s  # Halpin-Tsai geometry factor; xi -> 0 recovers the series (Reuss) bound
    eta = (Ef / Em - 1) / (Ef / Em + xi)
    ht = Em * (1 + xi * eta * vf) / (1 - eta * vf)
    reuss = 1.0 / (vf / Ef + (1 - vf) / Em)
    return float(Er * ht / reuss)  # Halpin-Tsai reinforcement factor applied to the computed cell modulus


def _homog_an(p):
    return 1.0 / (p["vf"] / p["Ef"] + (1 - p["vf"]) / p["Em"])


arch(key="homogenization", title="Composite laminate transverse modulus (homogenisation)", family="Solid mechanics", principle="Field",
     base_equation="E_T = 1 / (vf/Ef + (1 - vf)/Em)  (series / Reuss)", upgrade_equation="Halpin-Tsai E_T = Em (1 + xi eta vf) / (1 - eta vf)", mechanism="fibre reinforcement geometry (Halpin-Tsai)",
     params={"Ef": (7e10, 2.3e11), "Em": (2.5e9, 4e9), "vf": (0.3, 0.65), "xi": (1.0, 2.0)}, upgrade_param="xi", numeric=_homog, analytic=_homog_an,
     n_ref=100000, tol=1e-4, qoi="transverse modulus [Pa]", method="cell average of the layered compliance")  # fmt: skip


# ================================================================================================ electrical / magnetic
def _core_loss(p, s, n):
    k, a, b, f, B, ke = p["k_s"], p["alpha"], p["beta"], p["f"], p["B"], p["k_e"]
    ki = k / (
        (2 * math.pi) ** (a - 1) * simpson(lambda th: np.abs(np.cos(th)) ** a * 2 ** (b - a), 0, 2 * math.pi, 2000)
    )
    T = 1 / f
    t = np.linspace(0, T, n + 1)
    dBdt = np.abs(2 * math.pi * f * B * np.cos(2 * math.pi * f * t))
    P = ki * trap(dBdt**a * (2 * B) ** (b - a), t) / T
    return P + s * ke * f**2 * B**2


arch(key="core_loss", title="Magnetic core loss (Steinmetz / iGSE)", family="Electrical networks", principle="Field",
     base_equation="P = (1/T) Int k_i |dB/dt|^alpha (dB)^(beta-alpha) dt", upgrade_equation="+ s k_e f^2 B^2  (classical eddy-current loss)", mechanism="eddy-current loss",
     params={"k_s": (1.0, 20.0), "alpha": (1.2, 1.8), "beta": (2.2, 2.8), "f": (1e3, 1e5), "B": (0.05, 0.3), "k_e": (1e-5, 1e-3), "eddy": (0.5, 1.0)},
     upgrade_param="eddy", numeric=_core_loss, analytic=lambda p: p["k_s"] * p["f"] ** p["alpha"] * p["B"] ** p["beta"], n_ref=20000, tol=1e-4,
     qoi="loss density [W/m^3]", method="trapezoidal time integral (iGSE)")  # fmt: skip


# ================================================================================================ state estimation
def _kalman(p, s, n):
    Q, R, Qd = p["Q"], p["R"], p["Qd"]
    F = np.array([[1.0, s], [0.0, 1.0]])  # the drift enters the state with weight s; s = 0 decouples it exactly
    H = np.array([[1.0, 0.0]])
    Qm = np.diag([Q, Qd])
    P = np.diag([R, 10 * Qd])
    for _ in range(n):  # Riccati recursion: update then predict (prior covariance)
        S = (H @ P @ H.T)[0, 0] + R
        Kg = P @ H.T / S
        P = (np.eye(2) - Kg @ H) @ P
        P = F @ P @ F.T + Qm
    return math.sqrt(P[0, 0])


arch(key="kalman", title="State-of-charge estimation error (steady-state Kalman filter)", family="Battery state estimation", principle="Statistics",
     base_equation="P = P - P^2/(P + R) + Q  ->  P = (Q + sqrt(Q^2 + 4 Q R)) / 2", upgrade_equation="augmented drift state: x_k+1 = x_k + s b_k, b random walk Qd  (bias tracking)",
     mechanism="sensor-bias drift state", params={"Q": (1e-6, 1e-3), "R": (1e-4, 1e-2), "Qd": (1e-8, 1e-6), "drift": (0.5, 1.0)}, upgrade_param="drift",
     numeric=_kalman, analytic=lambda p: math.sqrt((p["Q"] + math.sqrt(p["Q"] ** 2 + 4 * p["Q"] * p["R"])) / 2), n_ref=4000, tol=1e-6,
     qoi="prior estimation std", method="matrix Riccati recursion")  # fmt: skip


# ================================================================================================ statistics / reliability methods
def _rare(p, s, n):
    beta = p["beta"]
    u = (np.arange(n) + 0.5) / n  # stratified (deterministic) samples of the shifted proposal N(beta, 1)
    z = beta + special.ndtri(u)
    w = np.exp(-beta * z + beta**2 / 2)  # likelihood ratio phi(z) / phi(z - beta)
    pn = float(np.mean((z > beta) * w))
    if s == 0:
        return pn
    return (
        pn * float(special.stdtr(1.0 / s, -beta)) / float(special.ndtr(-beta))
    )  # Student-t load, nu = 1/s (nu -> inf: normal)


arch(key="rare_event", title="Rare-event failure probability (importance sampling)", family="Reliability modeling", principle="Statistics",
     base_equation="P_f = P(Z > beta) by importance sampling around the design point", upgrade_equation="Student-t load with nu = 1/s degrees of freedom (s -> 0: normal)",
     mechanism="heavy-tailed load uncertainty", params={"beta": (3.0, 6.0), "inv_nu": (0.05, 0.25)}, upgrade_param="inv_nu", numeric=_rare,
     analytic=lambda p: float(special.ndtr(-p["beta"])), n_ref=200000, tol=1e-3, qoi="probability of failure", method="stratified importance sampling",
     extra={"abs_floor": 1e-12})  # fmt: skip


def _ou(p, s, n):
    th, sg, t = p["theta"], p["sigma"], p["t"]
    g2 = s * th  # multiplicative noise intensity gamma^2 (stable while gamma^2 < 2 theta)
    v = rk4(lambda _t, y: np.array([-(2 * th - g2) * y[0] + sg**2]), [0.0], t, n)[
        0
    ]  # Ito: dVar/dt = -(2 theta - gamma^2) Var + sigma^2
    return math.sqrt(max(v, 0.0))


arch(key="ou_process", title="Sensor drift / random load (Ornstein-Uhlenbeck, Langevin)", family="Statistical learning", principle="Statistics",
     base_equation="dX = -theta X dt + sigma dW;  dVar/dt = -2 theta Var + sigma^2", upgrade_equation="dX = -theta X dt + sigma dW + gamma X dW, gamma^2 = s theta  (multiplicative noise, Ito moment equation)",
     mechanism="multiplicative (state-dependent) noise", params={"theta": (0.1, 2.0), "sigma": (0.01, 1.0), "t": (5, 50), "mult": (0.2, 0.8)}, upgrade_param="mult",
     numeric=_ou, analytic=lambda p: math.sqrt(p["sigma"] ** 2 / (2 * p["theta"]) * (1 - math.exp(-2 * p["theta"] * p["t"]))), n_ref=2000, tol=1e-8,
     qoi="standard deviation", method="RK4 on the variance moment equation")  # fmt: skip


def _wavelet(p, s, n):
    A, f, noise = p["A"], p["f"], p["noise"]
    N = 2 ** int(round(math.log2(max(n, 8))))
    t = np.arange(N) / N
    x = A * np.sin(2 * math.pi * round(f) * t)  # tone with an integer number of periods
    c, details = x.astype(float), []
    while len(c) > 1:  # orthonormal Haar transform
        a, d = (c[0::2] + c[1::2]) / math.sqrt(2), (c[0::2] - c[1::2]) / math.sqrt(2)
        details.append(d)
        c = a
    coef = np.concatenate([c] + details[::-1])
    thr = s * noise * math.sqrt(2 * math.log(N))
    coef = np.sign(coef) * np.maximum(np.abs(coef) - thr, 0.0)  # soft threshold
    return float(np.sum(coef**2) / N)


arch(key="wavelet_energy", title="Vibration signal energy (Haar wavelet, Parseval)", family="Statistical learning", principle="Statistics",
     base_equation="E = sum of squared orthonormal Haar coefficients / N = mean(x^2)", upgrade_equation="soft-threshold denoising at s sigma sqrt(2 ln N)",
     mechanism="wavelet denoising", params={"A": (0.1, 10.0), "f": (1, 16), "noise": (0.01, 0.2), "thresh": (0.5, 1.0)}, upgrade_param="thresh",
     numeric=_wavelet, analytic=lambda p: p["A"] ** 2 / 2, n_ref=4096, tol=1e-9, qoi="mean signal power", method="fast Haar wavelet transform")  # fmt: skip


# ================================================================================================ energy / fluids / process
def _bem(p, s, n):
    CT = p["CT"]
    a = 0.2
    for _ in range(40):  # Newton on CT = 4 a (1 - a)
        a -= (4 * a * (1 - a) - CT) / (4 - 8 * a)
    if s == 0:
        return 4 * a * (1 - a) ** 2
    lam = 1.0 / s  # tip-speed ratio
    x = np.linspace(0.0, lam, n + 1)  # local speed ratio
    with np.errstate(divide="ignore", invalid="ignore"):
        c = a * (1 - a) / x**2
        ap = 2 * c / (1 + np.sqrt(1 + 4 * c))  # root of a'(1 + a') = c, rationalised (no cancellation at large x)
    ap[0] = 0.0
    f = ap * (1 - a) * x**3
    return float(8 / lam**2 * simpson_samples(f, x))  # Cp = 8/lambda^2 Int a'(1 - a) x^3 dx  (Manwell eq. 3.71)


arch(key="bem_rotor", title="Wind-turbine rotor power coefficient (momentum theory)", family="Fluid dynamics", principle="Field",
     base_equation="CT = 4a(1-a), Cp = 4a(1-a)^2", upgrade_equation="Cp = 8/lambda^2 Int a'(1-a) x^3 dx, a'(1+a') x^2 = a(1-a), s = 1/lambda  (wake rotation)",
     mechanism="wake rotation (annulus angular momentum)", params={"CT": (0.5, 0.88), "inv_tsr": (0.1, 0.33)}, upgrade_param="inv_tsr", numeric=_bem,
     analytic=lambda p: (lambda a: 4 * a * (1 - a) ** 2)((1 - math.sqrt(1 - p["CT"])) / 2), n_ref=4000, tol=1e-12, qoi="power coefficient", method="Newton iteration; Simpson quadrature over the annuli")  # fmt: skip


def _viv(p, s, n):
    m, k, zeta, rho, U, D, L, CL, St = p["m"], p["k"], p["zeta"], p["rho"], p["U"], p["D"], p["L"], p["CL"], p["St"]
    c = 2 * zeta * m * math.sqrt(k / m)  # structural damping (in vacuo)
    m = m + s * rho * math.pi * D**2 / 4 * L  # potential-flow added mass, Ca = s (Ca = 1 for a circular cylinder)
    wn = math.sqrt(k / m)
    w = 2 * math.pi * St * U / D
    F = 0.5 * rho * U**2 * D * L * CL
    T = 2 * math.pi / w
    nper = max(40, math.ceil(30 / (zeta * wn) / T))  # long enough for the start-up transient to decay below 1e-13
    y = rk4(
        lambda t, y: np.array([y[1], (F * math.sin(w * t) - c * y[1] - k * y[0]) / m]), [0.0, 0.0], nper * T, n * nper
    )
    return math.sqrt(y[0] ** 2 + (y[1] / w) ** 2)  # harmonic amplitude from the end-of-period state


def _viv_an(p):
    m, k, zeta = p["m"], p["k"], p["zeta"]
    wn = math.sqrt(k / m)
    w = 2 * math.pi * p["St"] * p["U"] / p["D"]
    F = 0.5 * p["rho"] * p["U"] ** 2 * p["D"] * p["L"] * p["CL"]
    r = w / wn
    return F / k / math.sqrt((1 - r**2) ** 2 + (2 * zeta * r) ** 2)


arch(key="viv_response", title="Vortex-induced vibration amplitude of a cylinder", family="Solid mechanics", principle="Field",
     base_equation="m x'' + c x' + k x = 1/2 rho U^2 D L CL sin(2 pi St U t / D)", upgrade_equation="m -> m + Ca rho pi D^2 L / 4, Ca = s  (potential-flow added mass)", mechanism="fluid added mass",
     params={"m": (50, 500), "k": (1e4, 1e6), "zeta": (0.2, 0.4), "rho": (1.2, 1025), "U": (0.5, 5.0), "D": (0.1, 1.0), "L": (1.0, 10.0), "CL": (0.3, 0.8),
     "St": (0.18, 0.22), "Ca": (0.8, 1.0)}, upgrade_param="Ca", numeric=_viv, analytic=_viv_an, n_ref=200, tol=1e-4,
     qoi="displacement amplitude [m]", method="RK4 to steady state")  # fmt: skip


def _langmuir(p, s, n):
    qm, K, pr, ka, nt = p["qm"], p["K"], p["P"], p["ka"], p["n_tau"]
    kd = ka / K
    t = nt / (ka * pr + kd)  # duration in kinetic time constants of the base model
    pe = pr ** (1.0 / (1.0 + s))  # Sips: P -> P^(1/n), n = 1 + s
    return float(rk4(lambda _t, y: np.array([ka * pe * (qm - y[0]) - kd * y[0]]), [0.0], t, n)[0])


arch(key="langmuir", title="Adsorbent uptake (Langmuir kinetics to equilibrium)", family="Reaction kinetics", principle="Field",
     base_equation="dq/dt = ka P (qm - q) - kd q  ->  q = qm K P / (1 + K P)", upgrade_equation="P -> P^(1/(1+s))  (Sips surface heterogeneity)", mechanism="surface heterogeneity",
     params={"qm": (1.0, 8.0), "K": (0.01, 2.0), "P": (0.1, 10.0), "ka": (0.5, 5.0), "n_tau": (3.0, 8.0), "het": (0.2, 1.0)}, upgrade_param="het",
     numeric=_langmuir, analytic=lambda p: p["qm"] * p["K"] * p["P"] / (1 + p["K"] * p["P"]) * (1 - math.exp(-p["n_tau"])),
     n_ref=4000, tol=1e-8, qoi="uptake [mol/kg]", method="RK4")  # fmt: skip


def _cavitation(p, s, n):
    R0, rho, dp, sig = p["R0"], p["rho"], p["dp"], p["sigma"]
    # energy integral of Rayleigh-Plesset: Rdot^2 = 2 dp/(3 rho)(x^-3 - 1) + s 2 sigma/(rho R0)(x^-3 - x^-1), x = R/R0;
    # t_c = R0 Int_0^1 dx / |Rdot|, with x = 1 - u^2 removing the square-root singularity at x = 1
    u = np.linspace(0.0, 1.0, n + 1)
    x = np.maximum(1 - u**2, 1e-12)
    e = 2 * dp / (3 * rho) * (x**-3 - 1) + s * 2 * sig / (rho * R0) * (x**-3 - 1 / x)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(u > 0, 2 * u * R0 / np.sqrt(np.maximum(e, 1e-300)), 0.0)
    g[-1] = 0.0  # x -> 0: Rdot -> infinity
    g[0] = (
        2 * R0 / math.sqrt(2 * dp / rho + s * 4 * sig / (rho * R0))
    )  # limit u -> 0 (e ~ (2 dp/rho + 4 s sigma/(rho R0)) u^2)
    return simpson_samples(g, u)


def simpson_samples(y, x):
    m = len(y) - 1
    if m % 2:
        return float(np.trapezoid(y, x)) if hasattr(np, "trapezoid") else float(np.trapz(y, x))
    h = (x[-1] - x[0]) / m
    return float(h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()))


arch(key="cavitation_collapse", title="Cavitation bubble collapse time (Rayleigh-Plesset)", family="Fluid dynamics", principle="Field",
     base_equation="R R'' + 3/2 R'^2 = -dp / rho  ->  t_c = 0.9147 R0 sqrt(rho / dp)", upgrade_equation="+ 2 sigma / (rho R)  (surface tension)", mechanism="surface tension",
     params={"R0": (1e-4, 2e-3), "rho": (950, 1050), "dp": (2e4, 2e5), "sigma": (0.05, 0.075), "st": (0.5, 1.0)}, upgrade_param="st", numeric=_cavitation,
     analytic=lambda p: 0.914681 * p["R0"] * math.sqrt(p["rho"] / p["dp"]), n_ref=2000, tol=1e-6, qoi="collapse time [s]", method="quadrature of the energy integral")  # fmt: skip


CORE2_KEYS = ("battery_fade", "thermal_runaway", "autocatalysis", "arrhenius_life", "coffin_manson", "igbt_cycling", "electromigration", "j_integral",
              "hyperelastic", "hertz_contact", "bolt_creep", "perry_column", "homogenization", "core_loss", "rare_event", "ou_process",
              "wavelet_energy", "bem_rotor", "viv_response", "langmuir", "cavitation_collapse", "kalman")  # fmt: skip
