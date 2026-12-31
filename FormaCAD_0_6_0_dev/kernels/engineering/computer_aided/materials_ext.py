"""Hyperelastic and advanced material models: Neo-Hookean, Mooney-Rivlin, Ogden, Yeoh, Arruda-Boyce; curve fitting
to uniaxial / biaxial / shear test data; stability checks; viscoelastic Prony series."""

from __future__ import annotations

import numpy as np
from scipy import optimize


def stress_uniaxial(model, params, lam):
    """Nominal (engineering) stress in incompressible uniaxial tension."""
    lam = np.asarray(lam, float)
    if model == "neo_hookean":
        (mu,) = params
        return mu * (lam - lam**-2)
    if model == "mooney_rivlin":
        C10, C01 = params
        return 2 * (lam - lam**-2) * (C10 + C01 / lam)
    if model == "yeoh":
        C10, C20, C30 = params
        I1 = lam**2 + 2 / lam
        return 2 * (lam - lam**-2) * (C10 + 2 * C20 * (I1 - 3) + 3 * C30 * (I1 - 3) ** 2)
    if model == "ogden":
        mus, alphas = params[::2], params[1::2]
        return sum(m * (lam ** (a - 1) - lam ** (-a / 2 - 1)) for m, a in zip(mus, alphas))
    if model == "arruda_boyce":
        mu, lm = params
        I1 = lam**2 + 2 / lam
        C = [0.5, 1 / 20, 11 / 1050, 19 / 7000, 519 / 673750]
        dW = mu * sum(i * c / lm ** (2 * i - 2) * I1 ** (i - 1) for i, c in enumerate(C, 1))
        return 2 * (lam - lam**-2) * dW
    raise ValueError(model)


def stress_equibiaxial(model, params, lam):
    lam = np.asarray(lam, float)
    if model == "mooney_rivlin":
        C10, C01 = params
        return 2 * (lam - lam**-5) * (C10 + C01 * lam**2)
    if model == "neo_hookean":
        (mu,) = params
        return mu * (lam - lam**-5)
    raise ValueError(model)


def mooney_rivlin(C10, C01, lam):
    return stress_uniaxial("mooney_rivlin", (C10, C01), lam)


def fit(model, lam_u, P_u, lam_b=None, P_b=None, p0=None) -> dict:
    p0 = (
        p0
        or {
            "neo_hookean": [1e6],
            "mooney_rivlin": [0.5e6, 0.1e6],
            "yeoh": [0.5e6, -1e4, 1e3],
            "ogden": [1e6, 2.0, -1e4, -2.0],
            "arruda_boyce": [1e6, 3.0],
        }[model]
    )

    def res(p):
        r = (stress_uniaxial(model, p, lam_u) - P_u) / np.max(np.abs(P_u))
        if lam_b is not None:
            r = np.r_[r, (stress_equibiaxial(model, p, lam_b) - P_b) / np.max(np.abs(P_b))]
        return r

    s = optimize.least_squares(res, p0)
    return {"params": s.x, "rms": float(np.sqrt(np.mean(s.fun**2)))}


def drucker_stable(model, params, lam=np.linspace(0.3, 6, 200)):
    P = stress_uniaxial(model, params, lam)
    return bool(np.all(np.diff(P) > 0))


def prony_relaxation(t, E_inf, Ei, taui):
    return E_inf + sum(e * np.exp(-np.asarray(t) / tau) for e, tau in zip(Ei, taui))


def treloar_like(n=15, seed=0):
    """Synthetic rubber uniaxial data with upturn (Ogden 3-term with Treloar-like parameters + 2% noise)."""
    lam = np.linspace(1.05, 7.0, n)
    rng = np.random.default_rng(seed)
    P = stress_uniaxial("ogden", (0.63e6, 1.3, 0.0012e6, 5.0, -0.01e6, -2.0), lam)
    return lam, P * (1 + rng.normal(0, 0.02, n))


def verify() -> dict:
    out = {}
    lam = np.linspace(1, 3, 20)
    P = mooney_rivlin(0.3e6, 0.05e6, lam)
    f = fit("mooney_rivlin", lam, P)
    out["mr_params"] = f["params"].tolist()
    lt, Pt = treloar_like()
    fo = fit("ogden", lt, Pt, p0=[0.6e6, 1.3, 0.001e6, 5.0])
    fm = fit("mooney_rivlin", lt, Pt)
    out.update(ogden_rms=fo["rms"], mr_rms=fm["rms"])
    out["neo_small_strain_E"] = float((stress_uniaxial("neo_hookean", (1e6,), 1.0001) / 1e-4) / 3e6)
    out["pass"] = (
        np.allclose(f["params"], [0.3e6, 0.05e6], rtol=1e-6)
        and fo["rms"] < fm["rms"]
        and abs(out["neo_small_strain_E"] - 1) < 1e-3
    )
    return out


def _register_upgrades():
    from kernels.engineering.civil.upgrades import Upgrade, register

    lt, Pt = treloar_like(25, 1)
    true = lambda l: float(stress_uniaxial("ogden", (0.63e6, 1.3, 0.0012e6, 5.0, -0.01e6, -2.0), l))
    fm = fit("mooney_rivlin", lt[lt < 2.5], Pt[lt < 2.5])["params"]
    fo = fit("ogden", lt, Pt, p0=[0.6e6, 1.3, 0.001e6, 5.0, -0.01e6, -2.0])["params"]
    cases = [{"lam": l} for l in (1.5, 2.5, 4.0, 5.5, 6.5)]
    register(
        Upgrade(
            "HYPER-U1",
            "Hyperelastic materials",
            "nominal stress of rubber in uniaxial tension",
            lambda c: float(stress_uniaxial("mooney_rivlin", fm, c["lam"])),
            lambda c: float(stress_uniaxial("ogden", fo, c["lam"])),
            lambda c: true(c["lam"]),
            cases,
            "Pa",
            "two-term Mooney-Rivlin fitted to small-strain data",
            "three-term Ogden fitted to full-range data",
            "Mooney-Rivlin cannot capture the large-stretch upturn; Ogden fits the full range. Reference: the material's true response.",
        )
    )


_register_upgrades()
