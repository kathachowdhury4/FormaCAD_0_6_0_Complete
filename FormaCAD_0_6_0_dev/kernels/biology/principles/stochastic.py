"""Stochastic variation: intrinsic molecular noise and extrinsic parameter noise.

Intrinsic noise (the reaction network behind an archetype, density-dependent scaling with system size Omega):
  every reaction r has a rate law w_r(y) in the archetype's own units and a stoichiometry nu_r (+-1 per event);
  molecule counts X = Omega y / u (u = unit scale), propensity a_r(X) = (Omega / u) w_r(u X / Omega).
  As Omega -> infinity the counts follow the ODE (Kurtz); noise strength scales as 1 / sqrt(Omega).

  ssa_direct       Gillespie (1977) direct method, exact
  tau_leap         explicit Poisson tau-leaping with the Cao-Gillespie-Petzold (2006) step bound (eps, g = 2)
                   and step halving on negative counts; vectorised over an ensemble of paths
  cle              chemical Langevin equation (Gillespie 2000), Euler-Maruyama, counts truncated at 0

Extrinsic noise (any archetype): one parameter fluctuates, q(t) = q exp(s sigma eta(t) - (s sigma)^2 / 2),
  with eta an Ornstein-Uhlenbeck process of unit stationary variance and correlation time tau_c (exact OU update);
  the state equations are advanced with RK4 between noise updates (sde_extrinsic).

Exact references used by the tests and validation:
  pure death (pk1_iv)            X(T) ~ Binomial(X0, exp(-k T))
  linear networks                ensemble mean obeys the ODE exactly
  two-stage gene expression      protein Fano factor = 1 + kp / (dm + dp) at stationarity
  telegraph promoter             mRNA Fano factor = 1 + km koff / ((kon + koff)(kon + koff + dm))
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Callable

import numpy as np

from kernels.biology.errors import BudgetExceededError, InputError, NotFoundError
from kernels.biology.principles.showcase import ARCH


@dataclass
class Network:
    key: str
    species: list
    nu: np.ndarray  # reactions x species
    rates: Callable  # rates(y, p) -> array (R, ...) ; y has shape (N, ...) in the archetype's units
    unit: Callable = lambda p: 1.0
    names: tuple = ()

    def drift(self, y, p):
        return self.nu.T @ self.rates(np.asarray(y, float), p)


def _net(key, species, reactions, unit=lambda p: 1.0):
    names = tuple(r[0] for r in reactions)
    nu = np.array([r[1] for r in reactions], float)
    fs = [r[2] for r in reactions]

    def rates(y, p):
        return np.array([np.broadcast_to(np.asarray(f(y, p), float), np.shape(y[0])) for f in fs])

    return Network(key, species, nu, rates, unit, names)


def _pos(x):
    return np.maximum(x, 0.0)


NETWORKS: dict[str, Network] = {}


def _reg(n: Network):
    NETWORKS[n.key] = n


_reg(_net("pk1_iv", ["C"], [("elimination", [-1], lambda y, p: p["k"] * y[0])], unit=lambda p: p["C0"]))
_reg(_net("pk2", ["C1", "C2"], [("elimination", [-1, 0], lambda y, p: p["k10"] * y[0]),
                                ("distribution", [-1, 1], lambda y, p: p["k12"] * y[0]),
                                ("redistribution", [1, -1], lambda y, p: p["k21"] * y[1])], unit=lambda p: p["C0"]))  # fmt: skip
_reg(
    _net(
        "mm_elim",
        ["C"],
        [("saturable elimination", [-1], lambda y, p: p["Vmax"] * _pos(y[0]) / (p["Km"] + _pos(y[0])))],
        unit=lambda p: p["C0"],
    )
)
_reg(
    _net(
        "enzyme_inhib",
        ["S"],
        [("catalysis", [-1], lambda y, p: p["Vmax"] * _pos(y[0]) / (p["Km"] * (1 + p["I"] / p["Ki"]) + _pos(y[0])))],
        unit=lambda p: p["S0"],
    )
)
_reg(
    _net(
        "chain",
        ["A", "B", "C"],
        [("A->B", [-1, 1, 0], lambda y, p: p["k1"] * y[0]), ("B->C", [0, -1, 1], lambda y, p: p["k2"] * y[1])],
        unit=lambda p: p["A0"],
    )
)
_reg(_net("gene_expr", ["mRNA", "protein"], [("transcription", [1, 0], lambda y, p: p["km"] + 0 * y[0]),
                                             ("mRNA decay", [-1, 0], lambda y, p: p["dm"] * y[0]),
                                             ("translation", [0, 1], lambda y, p: p["kp"] * y[0]),
                                             ("protein decay", [0, -1], lambda y, p: p["dp"] * y[1])], unit=lambda p: 1.0))  # fmt: skip
_reg(_net("toggle", ["u", "v"], [("u synthesis", [1, 0], lambda y, p: p["a1"] / (1 + _pos(y[1]) ** p["n"])), ("u decay", [-1, 0], lambda y, p: y[0]),
                                 ("v synthesis", [0, 1], lambda y, p: p["a2"] / (1 + _pos(y[0]) ** p["n"])), ("v decay", [0, -1], lambda y, p: y[1])]))  # fmt: skip
_reg(_net("goodwin", ["mRNA", "protein", "repressor"], [
    ("transcription", [1, 0, 0], lambda y, p: p["a"] / (1 + _pos(y[2]) ** p["n"])), ("mRNA decay", [-1, 0, 0], lambda y, p: p["b"] * y[0]),
    ("translation", [0, 1, 0], lambda y, p: y[0]), ("protein decay", [0, -1, 0], lambda y, p: p["b"] * y[1]),
    ("repressor formation", [0, 0, 1], lambda y, p: y[1]), ("repressor decay", [0, 0, -1], lambda y, p: p["b"] * y[2])]))  # fmt: skip
_reg(
    _net(
        "logistic",
        ["N"],
        [
            ("birth", [1], lambda y, p: p["r"] * y[0]),
            ("crowding death", [-1], lambda y, p: p["r"] * y[0] ** 2 / p["K"]),
        ],
        unit=lambda p: p["K"],
    )
)
_reg(_net("resistance", ["S", "R"], [("S division", [1, 0], lambda y, p: p["g"] * y[0]), ("S kill", [-1, 0], lambda y, p: p["d"] * y[0]),
                                     ("R division", [0, 1], lambda y, p: p["g"] * y[1])], unit=lambda p: p["R0f"] * p["S0"]))  # fmt: skip
_reg(_net("sir", ["S", "I", "R"], [("infection", [-1, 1, 0], lambda y, p: p["beta"] * _pos(y[0]) * _pos(y[1])),
                                   ("recovery", [0, -1, 1], lambda y, p: p["gamma"] * y[1])]))  # fmt: skip
_reg(_net("seir", ["S", "E", "I", "R"], [("infection", [-1, 1, 0, 0], lambda y, p: p["beta"] * _pos(y[0]) * _pos(y[2])),
                                         ("onset", [0, -1, 1, 0], lambda y, p: p["sigma"] * y[1]), ("recovery", [0, 0, -1, 1], lambda y, p: p["gamma"] * y[2])]))  # fmt: skip
_reg(_net("lotka", ["prey", "predator"], [("prey birth", [1, 0], lambda y, p: p["a"] * y[0]), ("predation", [-1, 0], lambda y, p: p["b"] * y[0] * y[1]),
                                         ("predator birth", [0, 1], lambda y, p: p["dl"] * p["b"] * y[0] * y[1]), ("predator death", [0, -1], lambda y, p: p["g"] * y[1])],
                                         unit=lambda p: p["a"] / p["b"]))  # fmt: skip
_reg(_net("competition", ["species1", "species2"], [
    ("1 birth", [1, 0], lambda y, p: p["r1"] * y[0]), ("1 crowding", [-1, 0], lambda y, p: p["r1"] * y[0] * (y[0] + p["a12"] * y[1]) / p["K1"]),
    ("2 birth", [0, 1], lambda y, p: p["r2"] * y[1]), ("2 crowding", [0, -1], lambda y, p: p["r2"] * y[1] * (y[1] + p["a21"] * y[0]) / p["K2"])],
    unit=lambda p: max(p["K1"], p["K2"])))  # fmt: skip
_reg(_net("binding", ["Complex"], [("association", [1], lambda y, p: p["kon"] * p["L"] * (p["R0"] - y[0])), ("dissociation", [-1], lambda y, p: p["koff"] * y[0])],
          unit=lambda p: p["R0"]))  # fmt: skip
_reg(_net("calcium", ["Ca_cyt", "Ca_store"], [
    ("influx", [1, 0], lambda y, p: p["v0"] + 0 * y[0]),
    ("CICR release", [1, -1], lambda y, p: p["v1"] * _pos(y[0]) ** 2 / (p["K1"] ** 2 + _pos(y[0]) ** 2) * _pos(y[1])),
    ("SERCA uptake", [-1, 1], lambda y, p: p["v2"] * _pos(y[0]) ** 2 / (p["K2"] ** 2 + _pos(y[0]) ** 2)),
    ("efflux", [-1, 0], lambda y, p: p["k"] * y[0])]))  # fmt: skip
_reg(_net("carbon_pool", ["C"], [("assimilation", [1], lambda y, p: p["Pmax"] * p["I"] / (p["I"] + p["Ik"]) + 0 * y[0]), ("respiration", [-1], lambda y, p: p["r"] * y[0])],
          unit=lambda p: p["Pmax"] * p["I"] / (p["I"] + p["Ik"]) / p["r"]))  # fmt: skip
_reg(_net("nfkb", ["NFkB_nuclear", "IkB"], [
    ("import", [1, 0], lambda y, p: p["kin"] * _pos(1 - y[0]) / (1 + p["kinh"] * _pos(y[1]))), ("export", [-1, 0], lambda y, p: p["kout"] * y[0]),
    ("IkB synthesis", [0, 1], lambda y, p: p["ks"] * y[0] ** 2), ("IkB degradation", [0, -1], lambda y, p: p["kd"] * y[1])]))  # fmt: skip
_reg(_net("telegraph_gene", ["promoter_on", "mRNA", "protein"], [
    ("promoter on", [1, 0, 0], lambda y, p: p["kon"] * _pos(1 - y[0])), ("promoter off", [-1, 0, 0], lambda y, p: p["koff"] * y[0]),
    ("transcription", [0, 1, 0], lambda y, p: p["km"] * y[0]), ("mRNA decay", [0, -1, 0], lambda y, p: p["dm"] * y[1]),
    ("translation", [0, 0, 1], lambda y, p: p["kp"] * y[1]), ("protein decay", [0, 0, -1], lambda y, p: p["dp"] * y[2])]))  # fmt: skip
_reg(_net("cascade", ["KKK_p", "KK_p", "K_p"], [
    ("KKK activation", [1, 0, 0], lambda y, p: p["k1"] * _pos(1 - y[0])), ("KKK deactivation", [-1, 0, 0], lambda y, p: p["k2"] * y[0]),
    ("KK activation", [0, 1, 0], lambda y, p: p["k3"] * _pos(y[0]) * _pos(1 - y[1])), ("KK deactivation", [0, -1, 0], lambda y, p: p["k4"] * y[1]),
    ("K activation", [0, 0, 1], lambda y, p: p["k5"] * _pos(y[1]) * _pos(1 - y[2])), ("K deactivation", [0, 0, -1], lambda y, p: p["k6"] * y[2])]))  # fmt: skip

LINEAR = {
    "pk1_iv",
    "pk2",
    "chain",
    "gene_expr",
    "binding",
    "carbon_pool",
    "telegraph_gene",
}  # propensities affine in the state -> mean = ODE


def drift_consistency(key: str, p: dict, npts: int = 50) -> float:
    """max difference between sum_r nu_r w_r(y) and the archetype ODE (strength 0) along the base path, relative to
    the largest individual reaction flux |nu_r w_r| (not to |f|, which vanishes at equilibrium where fluxes cancel)."""
    from kernels.biology.principles.operators import base_trajectory

    a, net = ARCH[key], NETWORKS[key]
    _, Y = base_trajectory(a, p, npts)
    err = 0.0
    for y in Y:
        f = a.rhs(0.0, y, p, 0.0)
        d = net.drift(y, p)
        flux = float(np.max(np.abs(net.nu * net.rates(np.asarray(y, float), p)[:, None])))
        err = max(err, float(np.max(np.abs(d - f)) / max(flux, float(np.max(np.abs(f))), 1e-12)))
    return err


def network(key: str) -> Network:
    try:
        return NETWORKS[key]
    except KeyError:
        raise NotFoundError(f"no reaction network for archetype {key!r}; available: {sorted(NETWORKS)}") from None


def _check(key: str, omega: float, n_paths: int | None = None, T: float | None = None) -> tuple:
    """Validate common inputs of the stochastic solvers; returns (archetype, network)."""
    net = network(key)
    if not (isinstance(omega, (int, float)) and math.isfinite(omega) and omega > 0):
        raise InputError(f"system size omega must be a positive finite number, got {omega!r}")
    if n_paths is not None and (int(n_paths) != n_paths or n_paths < 1):
        raise InputError(f"n_paths must be a positive integer, got {n_paths!r}")
    if T is not None and not (math.isfinite(T) and T > 0):
        raise InputError(f"horizon T must be positive and finite, got {T!r}")
    return ARCH[key], net


def _counts0(net, a, p, omega):
    u = net.unit(p)
    return np.rint(np.asarray(a.y0(p), float) * omega / u), u


def _props(net, X, p, omega, u):
    return np.maximum(net.rates(X * u / omega, p) * (omega / u), 0.0)


def ssa_direct(
    key: str, p: dict, omega: float, T: float | None = None, rng=None, t_eval=None, max_events: int = 5_000_000
) -> dict:
    """One exact Gillespie path. Returns counts at t_eval (default: [T]) and in archetype units."""
    a, net = _check(key, omega, T=T)
    rng = np.random.default_rng(rng)
    T = float(a.T(p)) if T is None else float(T)
    te = np.array([T]) if t_eval is None else np.asarray(t_eval, float)
    X, u = _counts0(net, a, p, omega)
    t, k, out, ev = 0.0, 0, np.empty((len(te), len(X))), 0
    while k < len(te):
        A = _props(net, X[:, None], p, omega, u)[:, 0]
        a0 = A.sum()
        dt = rng.exponential(1 / a0) if a0 > 0 else np.inf
        while k < len(te) and t + dt > te[k]:
            out[k] = X
            k += 1
        if k == len(te):
            break
        t += dt
        r = np.searchsorted(np.cumsum(A), rng.random() * a0)
        X = X + net.nu[min(r, len(A) - 1)]
        ev += 1
        if ev > max_events:
            raise BudgetExceededError(
                f"SSA event limit {max_events} reached; use tau_leap or cle", context={"archetype": key, "t": t}
            )
    return {"t": te, "counts": out, "y": out * u / omega, "events": ev}


def tau_leap(
    key: str,
    p: dict,
    omega: float,
    n_paths: int = 200,
    T: float | None = None,
    eps: float = 0.03,
    seed=None,
    max_steps: int = 200_000,
) -> dict:
    """Adaptive explicit tau-leaping for an ensemble; each path keeps its own time and step."""
    a, net = _check(key, omega, n_paths, T)
    if not 0 < eps < 1:
        raise InputError(f"tau-leaping tolerance eps must be in (0, 1), got {eps!r}")
    rng = np.random.default_rng(seed)
    T = float(a.T(p)) if T is None else float(T)
    X0, u = _counts0(net, a, p, omega)
    X = np.repeat(X0[:, None], n_paths, axis=1)
    t = np.zeros(n_paths)
    nu = net.nu  # R x N
    steps, rejected = 0, 0
    while (t < T).any():
        act = t < T
        Xa = X[:, act]
        A = _props(net, Xa, p, omega, u)  # R x m
        mu = nu.T @ A
        sig2 = (nu.T**2) @ A
        bound = np.maximum(eps * Xa / 2.0, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            tau = np.minimum(
                np.where(mu != 0, bound / np.abs(mu), np.inf), np.where(sig2 > 0, bound**2 / sig2, np.inf)
            ).min(axis=0)
        tau = np.minimum(np.minimum(tau, T - t[act]), T / 50)
        tau = np.where(np.isfinite(tau), tau, T - t[act])
        for _ in range(30):
            K = rng.poisson(A * tau)
            Xn = Xa + nu.T @ K
            bad = (Xn < 0).any(axis=0)
            if not bad.any():
                break
            rejected += int(bad.sum())
            tau = np.where(bad, tau / 2, tau)
            Xn = np.where(bad, Xa, Xn)
        Xn = np.maximum(Xn, 0)
        X[:, act] = Xn
        t[act] += tau
        steps += 1
        if steps > max_steps:
            raise BudgetExceededError(f"tau-leaping step limit {max_steps} reached", context={"archetype": key})
    return {"counts": X.T, "y": X.T * u / omega, "steps": steps, "rejected": rejected, "T": T}


def cle(
    key: str, p: dict, omega: float, n_paths: int = 200, T: float | None = None, n_steps: int = 4000, seed=None
) -> dict:
    """Chemical Langevin equation, Euler-Maruyama, ensemble-vectorised."""
    a, net = _check(key, omega, n_paths, T)
    if n_steps < 1:
        raise InputError(f"n_steps must be >= 1, got {n_steps!r}")
    rng = np.random.default_rng(seed)
    T = float(a.T(p)) if T is None else float(T)
    X0, u = _counts0(net, a, p, omega)
    X = np.repeat(X0[:, None], n_paths, axis=1)
    h = T / n_steps
    for _ in range(n_steps):
        A = _props(net, X, p, omega, u)
        dW = rng.standard_normal(A.shape) * math.sqrt(h)
        X = np.maximum(X + net.nu.T @ (A * h + np.sqrt(A) * dW), 0.0)
    return {"counts": X.T, "y": X.T * u / omega, "T": T}


def implicit_tau_leap(
    key: str,
    p: dict,
    omega: float,
    n_paths: int = 100,
    T: float | None = None,
    tau: float | None = None,
    seed=None,
    newton_iter: int = 20,
) -> dict:
    """Implicit tau-leaping with rounding (Rathinam, Petzold, Cao and Gillespie 2003), for stiff networks where explicit
    leaps must be tiny. Each step solves Z = X + nu^T (tau a(Z) - tau a(X) + K), K ~ Poisson(tau a(X)), by Newton's
    method, then fires N = round(K + tau (a(Z) - a(X))) reactions (clipped so no count goes negative)."""
    a, net = _check(key, omega, n_paths, T)
    rng = np.random.default_rng(seed)
    T = float(a.T(p)) if T is None else float(T)
    tau = T / 200 if tau is None else float(tau)
    if not 0 < tau <= T:
        raise InputError(f"tau must be in (0, T], got {tau!r}")
    X0, u = _counts0(net, a, p, omega)
    nu = net.nu
    N = len(X0)

    def props(x):
        return _props(net, x[:, None], p, omega, u)[:, 0]

    out = np.empty((n_paths, N))
    steps = int(np.ceil(T / tau))
    for k in range(n_paths):
        X = X0.astype(float).copy()
        for st in range(steps):
            h = min(tau, T - st * tau)
            aX = props(X)
            K = rng.poisson(aX * h)
            Z = X + nu.T @ K
            for _ in range(newton_iter):
                aZ = props(Z)
                G = Z - X - nu.T @ (h * (aZ - aX) + K)
                J = np.empty((len(aZ), N))
                for j in range(N):
                    dz = 1e-6 * max(abs(Z[j]), 1.0)
                    Zp = Z.copy()
                    Zp[j] += dz
                    J[:, j] = (props(Zp) - aZ) / dz
                step = np.linalg.solve(np.eye(N) - h * nu.T @ J, -G)
                Z = Z + step
                if np.max(np.abs(step)) < 1e-8 * max(1.0, float(np.max(np.abs(Z)))):
                    break
            fires = np.maximum(np.rint(K + h * (props(np.maximum(Z, 0)) - aX)), 0)
            X = np.maximum(X + nu.T @ fires, 0)
        out[k] = X
    return {"counts": out, "y": out * u / omega, "steps": steps, "tau": tau, "T": T}


# Strategy registry: one interface, interchangeable approximate solvers; 'ssa' (exact) is looped per path.
METHODS: dict[str, Callable[..., dict]] = {"tau_leap": tau_leap, "implicit_tau_leap": implicit_tau_leap, "cle": cle}


def simulate_ensemble(
    key: str, p: dict, omega: float, method: str = "tau_leap", n_paths: int = 200, seed=None, **kw
) -> dict:
    """Facade over the stochastic solvers: method 'ssa' (exact), 'tau_leap' or 'cle'. Returns {'y': paths x species, 'method'}."""
    if method == "ssa":
        _check(key, omega, n_paths)
        seeds = np.random.default_rng(seed).integers(0, 2**31, size=n_paths)
        return {"y": np.array([ssa_direct(key, p, omega, rng=int(r), **kw)["y"][-1] for r in seeds]), "method": "ssa"}
    try:
        fn = METHODS[method]
    except KeyError:
        raise InputError(f"unknown stochastic method {method!r}; choose 'ssa' or one of {sorted(METHODS)}") from None
    return dict(fn(key, p, omega, n_paths=n_paths, seed=seed, **kw), method=method)


def ensemble_stats(y_obs: np.ndarray) -> dict:
    y = np.asarray(y_obs, float)
    if y.size == 0:
        raise InputError("ensemble is empty")
    m = float(y.mean())
    sd = float(y.std(ddof=1)) if len(y) > 1 else 0.0
    return {"mean": m, "sd": sd, "se": sd / math.sqrt(max(len(y), 1)), "cv": sd / abs(m) if m else float("inf"),
            "q05": float(np.quantile(y, 0.05)), "q95": float(np.quantile(y, 0.95)), "n": len(y)}  # fmt: skip


# ------------------------------------------------------------------------------------------- telegraph promoter
def telegraph_ssa(kon, koff, km, dm, kp, dp, T, n_paths=300, seed=None, protein=True):
    """Exact SSA of promoter OFF<->ON, transcription when ON, mRNA decay, translation, protein decay
    (protein=False drops the protein reactions; promoter and mRNA statistics are unchanged)."""
    if not protein:
        kp = dp = 0.0
    rng = np.random.default_rng(seed)
    nu = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    out = np.empty((n_paths, 3))
    for i in range(n_paths):
        g, m, pr, t = 0, 0, 0, 0.0
        while True:
            A = np.array([kon * (1 - g), koff * g, km * g, dm * m, kp * m, dp * pr], float)
            a0 = A.sum()
            t += rng.exponential(1 / a0)
            if t > T:
                break
            r = np.searchsorted(np.cumsum(A), rng.random() * a0)
            g, m, pr = np.array([g, m, pr]) + nu[min(r, 5)]
        out[i] = (g, m, pr)
    return out


def telegraph_moments(kon, koff, km, dm, kp, dp) -> dict:
    """Stationary mean of mRNA and protein and the exact mRNA Fano factor (Peccoud and Ycart 1995)."""
    f_on = kon / (kon + koff)
    mm = km * f_on / dm
    return {
        "mRNA_mean": mm,
        "protein_mean": mm * kp / dp,
        "mRNA_fano": 1 + km * koff / ((kon + koff) * (kon + koff + dm)),
    }


# ------------------------------------------------------------------------------------------- extrinsic noise
def sde_extrinsic(
    key: str,
    p: dict,
    param: str,
    sigma: float,
    tau_c: float,
    s: float = 1.0,
    n_paths: int = 64,
    n_steps: int | None = None,
    seed=None,
    T: float | None = None,
) -> dict:
    """Archetype ODE with one parameter driven by lognormal OU noise; returns the observable at T for each path."""
    if key not in ARCH:
        raise NotFoundError(f"unknown archetype {key!r}")
    if param not in p:
        raise InputError(f"parameter {param!r} is not an input of {key!r}")
    if sigma < 0 or tau_c <= 0 or n_paths < 1:
        raise InputError(f"need sigma >= 0, tau_c > 0 and n_paths >= 1 (got {sigma}, {tau_c}, {n_paths})")
    rng = np.random.default_rng(seed)
    a = ARCH[key]
    T = float(a.T(p)) if T is None else float(T)
    n = a.steps(p) if n_steps is None else int(n_steps)
    h = T / n
    rho = math.exp(-h / tau_c)
    sd = math.sqrt(1 - rho * rho)
    y = np.repeat(np.asarray(a.y0(p), float)[None, :], n_paths, axis=0)
    eta = rng.standard_normal(n_paths)
    eta_var = []
    ss = s * sigma
    for k in range(n):
        t = k * h
        for j in range(n_paths):
            pj = dict(p, **{param: p[param] * math.exp(ss * eta[j] - ss * ss / 2)})
            yj = y[j]
            k1 = a.rhs(t, yj, pj, 0.0)
            k2 = a.rhs(t + h / 2, yj + h / 2 * k1, pj, 0.0)
            k3 = a.rhs(t + h / 2, yj + h / 2 * k2, pj, 0.0)
            k4 = a.rhs(t + h, yj + h * k3, pj, 0.0)
            y[j] = yj + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        eta = rho * eta + sd * rng.standard_normal(n_paths)
        if k % max(1, n // 50) == 0:
            eta_var.append(float(np.var(eta)))
    return {"y": y, "obs": y[:, a.obs], "eta_var": float(np.mean(eta_var)), "T": T}
